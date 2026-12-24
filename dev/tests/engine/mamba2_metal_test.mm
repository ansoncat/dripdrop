// The Mamba-2 mixer (ops::Mamba2, kernels/shared/mamba2.metal) against an
// fp64 reference written from llama.cpp's build_mamba2_layer and its CPU
// ssm_scan, on a compiled geometry of 8 groups of 64-row heads: 128 heads
// (Nemotron 3.5 Bolt's), or 64 (Lightning's, mamba2-h64), with random weights, packed rows, states and
// carries: two lanes on layer 1 of a two-layer cell. A first decode step folds
// no pending rows; a second folds 0, 3 or 8 of the first's rows from its tape.
// Checked: the gated rows y, the state and convolution carry the step
// commits, the tape, and the grouped RMS norm. The reference without the D
// skip, and with the norm before the gate, must disagree with the kernels, so
// the checks can fail. A prefill step of a lane's rows from its own state
// views computes the decode's bits.
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/GDN.h"
#include "metal/abi/Mamba2.h"
#include "metal/abi/VerifyTree.h"
#include "ops/LaneTable.hpp"
#include "ops/Mamba2.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace splash;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using test::bf16ToFloat;
using test::floatToBf16;

#ifndef MAMBA2_TEST_HEADS
#define MAMBA2_TEST_HEADS 128
#endif
constexpr uint32_t kGroups = 8, kHeads = MAMBA2_TEST_HEADS, kP = 64, kN = 128;
constexpr ops::Mamba2Shape kShape{kGroups, kHeads, kP, kN};
constexpr uint32_t kXWidth = kHeads * kP, kConv = kXWidth + 2 * kGroups * kN;
// The grouped norm's width: 1024 at 128 heads, 512 at 64.
constexpr uint32_t kNormWidth = kXWidth / kGroups;
constexpr uint32_t kPacked = 2 * kXWidth + 2 * kGroups * kN + kHeads, kXbc = kXWidth, kDt = kPacked - kHeads;
constexpr uint32_t kRows = SPLASH_TARGET_VERIFY_ROWS, kTaps = SPLASH_GDN_CONVOLUTION_TAPS, kCarried = kTaps - 1;
constexpr uint32_t kLanes = 2, kLayers = 2, kLayer = 1, kBxWidth = kGroups * kN + kXWidth;
constexpr double kEpsilon = 1e-5;
const uint64_t kTapeBytes = mamba2_tape_layer_bytes(kConv, kBxWidth, kHeads);
// A cell of two layers: the convolution carries, then the recurrent states.
constexpr uint64_t kConvLayerBytes = uint64_t{kCarried} * kConv * 2;
constexpr uint64_t kRecurrentLayerBytes = uint64_t{kHeads} * kP * kN * 4;
constexpr uint64_t kConvBytes = kLayers * kConvLayerBytes, kCellBytes = kConvBytes + kLayers * kRecurrentLayerBytes;
constexpr ops::GdnStateStrides kStrides{kConvLayerBytes, kRecurrentLayerBytes, kConvBytes, ops::GdnStateFormat::Float32};

int failures = 0;
void check(bool ok, const std::string &what) {
  if (!ok && failures++ < 12) std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

class Random final {
public:
  explicit Random(uint64_t seed) : state_(seed) {}
  float unit() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>((state_ >> 40) & 0xFFFFFF) / 8388608.0F - 1.0F;
  }

private:
  uint64_t state_;
};

struct Weights {
  std::vector<float> conv, bias, a, dtBias, d, norm;
};

// Weights of the layer's ranges: taps and bias of the convolution, A < 0,
// a dt bias, D and norm weights about 1.
Weights randomWeights(Random &random) {
  Weights w{std::vector<float>(kConv * kTaps), std::vector<float>(kConv), std::vector<float>(kHeads),
            std::vector<float>(kHeads), std::vector<float>(kHeads), std::vector<float>(kXWidth)};
  for (float &v : w.conv) v = random.unit() * 0.6F;
  for (float &v : w.bias) v = random.unit() * 0.2F;
  for (float &v : w.a) v = -std::exp(random.unit() * 2.0F);
  for (float &v : w.dtBias) v = random.unit() * 2.0F;
  for (float &v : w.d) v = random.unit();
  for (float &v : w.norm) v = 1.0F + 0.3F * random.unit();
  return w;
}

double silu(double v) { return v / (1.0 + std::exp(-v)); }
double softplus(double v) { return v > 20.0 ? v : std::log1p(std::exp(v)); }

// One lane's conv input rows in order (the carried rows, then each step's
// x B C), as doubles of their bf16 values, and its state.
struct LaneReference {
  std::vector<std::vector<double>> inputs;
  std::vector<double> state; // [head][row][column]
};

// What a step computes for one lane: its rows' x, B, C, softplus(dt), decay
// and gated outputs y, from the lane's inputs before the step.
struct StepReference {
  std::vector<double> x, b, c, dt, decay, y, yNoSkip;
};

StepReference referenceStep(const Weights &w, const LaneReference &lane, const uint16_t *packed) {
  StepReference step;
  step.x.resize(kRows * kXWidth);
  step.b.resize(kRows * kGroups * kN);
  step.c.resize(kRows * kGroups * kN);
  step.dt.resize(kRows * kHeads);
  step.decay.resize(kRows * kHeads);
  step.y.resize(kRows * kXWidth);
  step.yNoSkip.resize(kRows * kXWidth);
  const size_t before = lane.inputs.size();
  std::vector<double> state = lane.state;
  for (uint32_t t = 0; t < kRows; ++t) {
    const uint16_t *row = packed + t * kPacked;
    std::vector<double> xbc(kConv);
    for (uint32_t ch = 0; ch < kConv; ++ch) {
      double sum = 0.0;
      for (uint32_t tap = 0; tap < kTaps; ++tap) {
        const size_t position = before - kCarried + t + tap; // in lane.inputs then this step's rows
        const double in = position < before ? lane.inputs[position][ch]
                                            : double(bf16ToFloat(packed[(position - before) * kPacked + kXbc + ch]));
        sum += in * double(w.conv[ch * kTaps + tap]);
      }
      xbc[ch] = silu(sum + double(w.bias[ch]));
    }
    for (uint32_t i = 0; i < kXWidth; ++i) step.x[t * kXWidth + i] = xbc[i];
    for (uint32_t i = 0; i < kGroups * kN; ++i) {
      step.b[t * kGroups * kN + i] = xbc[kXWidth + i];
      step.c[t * kGroups * kN + i] = xbc[kXWidth + kGroups * kN + i];
    }
    for (uint32_t h = 0; h < kHeads; ++h) {
      const double dt = softplus(double(bf16ToFloat(row[kDt + h])) + double(w.dtBias[h]));
      const double decay = std::exp(dt * double(w.a[h]));
      step.dt[t * kHeads + h] = dt;
      step.decay[t * kHeads + h] = decay;
      const uint32_t g = h / (kHeads / kGroups);
      for (uint32_t p = 0; p < kP; ++p) {
        const double xdt = step.x[t * kXWidth + h * kP + p] * dt;
        double sum = 0.0;
        for (uint32_t n = 0; n < kN; ++n) {
          double &s = state[(size_t(h) * kP + p) * kN + n];
          s = s * decay + step.b[t * kGroups * kN + g * kN + n] * xdt;
          sum += s * step.c[t * kGroups * kN + g * kN + n];
        }
        const double z = double(bf16ToFloat(row[h * kP + p]));
        step.y[t * kXWidth + h * kP + p] = (sum + step.x[t * kXWidth + h * kP + p] * double(w.d[h])) * silu(z);
        step.yNoSkip[t * kXWidth + h * kP + p] = sum * silu(z);
      }
    }
  }
  return step;
}

// The lane after `retained` of the step's rows.
void advance(const Weights &w, LaneReference &lane, const uint16_t *packed, const StepReference &step,
             uint32_t retained) {
  for (uint32_t t = 0; t < retained; ++t) {
    std::vector<double> row(kConv);
    for (uint32_t ch = 0; ch < kConv; ++ch) row[ch] = bf16ToFloat(packed[t * kPacked + kXbc + ch]);
    lane.inputs.push_back(row);
    for (uint32_t h = 0; h < kHeads; ++h) {
      const uint32_t g = h / (kHeads / kGroups);
      const double dt = step.dt[t * kHeads + h], decay = step.decay[t * kHeads + h];
      for (uint32_t p = 0; p < kP; ++p) {
        const double xdt = step.x[t * kXWidth + h * kP + p] * dt;
        for (uint32_t n = 0; n < kN; ++n) {
          double &s = lane.state[(size_t(h) * kP + p) * kN + n];
          s = s * decay + step.b[t * kGroups * kN + g * kN + n] * xdt;
        }
      }
    }
  }
  (void)w;
}

bool close(double got, double ref, double tolerance) { return std::fabs(got - ref) <= tolerance * (1.0 + std::fabs(ref)); }

struct Fixture {
  MetalBackend &backend;
  Weights weights;
  MetalBuffer convW, convB, a, dtBias, d, norm, packed, tape, y, hidden;
  std::vector<MetalBuffer> current, next;

  Fixture(MetalBackend &b, Weights w) : backend(b), weights(std::move(w)) {
    const auto upload = [&](const std::vector<float> &v) {
      MetalBuffer buffer = test::sharedBuffer(backend, v.size() * 4);
      std::memcpy(buffer.contents(), v.data(), v.size() * 4);
      return buffer;
    };
    convW = upload(weights.conv), convB = upload(weights.bias), a = upload(weights.a);
    dtBias = upload(weights.dtBias), d = upload(weights.d), norm = upload(weights.norm);
    packed = test::sharedBuffer(backend, uint64_t{kLanes} * kRows * kPacked * 2);
    tape = test::sharedBuffer(backend, 5 * kLayers * kTapeBytes);
    y = test::sharedBuffer(backend, uint64_t{kLanes} * kRows * kXWidth * 4);
    hidden = test::sharedBuffer(backend, uint64_t{kLanes} * kRows * kXWidth * 2);
    for (uint32_t l = 0; l < kLanes; ++l) {
      current.push_back(test::sharedBuffer(backend, kCellBytes));
      next.push_back(test::sharedBuffer(backend, kCellBytes));
    }
  }
  uint16_t *conv(const MetalBuffer &cell) const {
    return reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(cell.contents()) + kLayer * kConvLayerBytes);
  }
  float *state(const MetalBuffer &cell) const {
    return reinterpret_cast<float *>(static_cast<uint8_t *>(cell.contents()) + kConvBytes +
                                     kLayer * kRecurrentLayerBytes);
  }
  uint16_t *packedRows(uint32_t lane) const {
    return static_cast<uint16_t *>(packed.contents()) + uint64_t{laneRows[lane].first} * kPacked;
  }
  uint8_t *tapeAt(uint64_t offset) const { return static_cast<uint8_t *>(tape.contents()) + offset; }
  // Slot s of the tape, which holds a step of both layers.
  static uint64_t slot(uint32_t s) { return uint64_t{s} * kLayers * kTapeBytes; }
  static uint64_t layerTape(uint32_t s) { return slot(s) + kLayer * kTapeBytes; }
  ops::Mamba2Weights mamba2Weights() const { return {convW, convB, a, dtBias, d, norm}; }

  // Lane l's rows of the step, packed from row first (default: a verify
  // block's rows at l x kRows).
  std::array<SplashLaneRows, kLanes> laneRows{{{0, kRows}, {kRows, kRows}}};

  static std::vector<SplashTreeRow> chainTree(uint32_t rows) {
    std::vector<SplashTreeRow> out(rows);
    for (uint32_t r = 0; r < rows; ++r)
      out[r] = {(2u << r) - 1u, uint16_t(r ? r - 1 : SPLASH_TREE_ROOT), uint16_t(r)};
    return out;
  }

  void runPaths(const uint32_t pendingSlots[], const uint32_t stepSlots[], const uint32_t pendingPaths[],
                const std::vector<SplashTreeRow> &treeRows) {
    // Each lane's tapes are views of the tape's slots, a step of both layers
    // each, as a lane's cells hold them.
    std::vector<MetalBuffer> pendingTapes, stepTapes;
    for (uint32_t l = 0; l < kLanes; ++l) {
      pendingTapes.push_back(backend.view(tape, slot(pendingSlots[l]), kLayers * kTapeBytes));
      stepTapes.push_back(backend.view(tape, slot(stepSlots[l]), kLayers * kTapeBytes));
    }
    const MetalBuffer laneRows = test::sharedBuffer(backend, kLanes * sizeof(SplashLaneRows));
    std::memcpy(laneRows.contents(), this->laneRows.data(), sizeof(this->laneRows));
    uint32_t rows = 0;
    for (const SplashLaneRows &lane : this->laneRows) rows = std::max(rows, lane.first + lane.rows);
    rows = std::max(rows, kLanes);
    const MetalBuffer tree = test::sharedBuffer(backend, uint64_t{rows} * sizeof(SplashTreeRow));
    std::memcpy(tree.contents(), treeRows.data(), std::min<size_t>(treeRows.size(), rows) * sizeof(SplashTreeRow));
    CommandGraph graph;
    ops::Mamba2::addDecode(graph, packed, mamba2Weights(),
                           ops::laneTable({std::span<const MetalBuffer>(current), std::span<const MetalBuffer>(next),
                                           pendingTapes, stepTapes}),
                           std::span<const uint32_t>(pendingPaths, kLanes), laneRows, tree, rows, y, kShape, kLayer,
                           kStrides);
    ops::Mamba2::addGroupNorm(graph, y, norm, hidden, kEpsilon, kShape, kLanes * kRows);
    (void)backend.submitCommandAsync(graph.dispatches()).wait();
  }

  void run(const uint32_t pendingSlots[], const uint32_t stepSlots[], const uint32_t pendingRows[]) {
    uint32_t pendingPaths[kLanes]{};
    uint32_t rows = 0;
    for (uint32_t l = 0; l < kLanes; ++l) {
      pendingPaths[l] = (1u << pendingRows[l]) - 1u;
      rows = std::max(rows, this->laneRows[l].first + this->laneRows[l].rows);
    }
    std::vector<SplashTreeRow> treeRows(std::max(rows, kLanes));
    for (uint32_t l = 0; l < kLanes; ++l) {
      const auto chain = chainTree(this->laneRows[l].rows);
      std::copy(chain.begin(), chain.end(), treeRows.begin() + this->laneRows[l].first);
    }
    runPaths(pendingSlots, stepSlots, pendingPaths, treeRows);
  }
};

void fillPacked(Fixture &f, Random &random) {
  for (uint32_t l = 0; l < kLanes; ++l) {
    uint16_t *rows = f.packedRows(l);
    for (uint32_t t = 0; t < kRows; ++t)
      for (uint32_t c = 0; c < kPacked; ++c) {
        const float scale = c < kXWidth ? 2.0F : c < kDt ? 1.5F : 3.0F; // z, x B C, dt
        rows[t * kPacked + c] = floatToBf16(random.unit() * scale);
      }
  }
}

// Checks one lane's step against the reference: y and the grouped norm, the
// committed state and carry (`committed`, the lane after the pending rows),
// and the step's tape.
void checkStep(Fixture &f, uint32_t lane, const LaneReference &committed, const StepReference &step,
               uint32_t stepSlot, const std::string &name) {
  const uint64_t stepTape = Fixture::layerTape(stepSlot);
  const uint32_t first = f.laneRows[lane].first, rows = f.laneRows[lane].rows;
  const float *y = static_cast<const float *>(f.y.contents()) + uint64_t{first} * kXWidth;
  const uint16_t *hidden = static_cast<const uint16_t *>(f.hidden.contents()) + uint64_t{first} * kXWidth;
  double worst = 0.0;
  uint32_t skipAgrees = 0, normFirstAgrees = 0;
  for (uint32_t i = 0; i < rows * kXWidth; ++i) {
    worst = std::max(worst, std::fabs(y[i] - step.y[i]) / (1.0 + std::fabs(step.y[i])));
    check(close(y[i], step.y[i], 2e-4), name + " y[" + std::to_string(i) + "] " + std::to_string(y[i]) + " vs " +
                                            std::to_string(step.y[i]));
    skipAgrees += close(y[i], step.yNoSkip[i], 2e-4) && !close(step.y[i], step.yNoSkip[i], 2e-4);
  }
  // The grouped norm of the kernel's own y, and of y with the norm before the gate.
  for (uint32_t t = 0; t < rows; ++t)
    for (uint32_t g = 0; g < kGroups; ++g) {
      const uint32_t base = t * kXWidth + g * kNormWidth;
      double squares = 0.0, ungatedSquares = 0.0;
      for (uint32_t i = 0; i < kNormWidth; ++i) squares += double(y[base + i]) * y[base + i];
      const double inverse = 1.0 / std::sqrt(squares / kNormWidth + kEpsilon);
      std::vector<double> ungated(kNormWidth);
      for (uint32_t i = 0; i < kNormWidth; ++i) {
        const uint32_t column = g * kNormWidth + i;
        const double z = bf16ToFloat(f.packedRows(lane)[t * kPacked + column]);
        ungated[i] = step.y[base + i] / silu(z);
        ungatedSquares += ungated[i] * ungated[i];
      }
      const double ungatedInverse = 1.0 / std::sqrt(ungatedSquares / kNormWidth + kEpsilon);
      for (uint32_t i = 0; i < kNormWidth; ++i) {
        const double want = double(y[base + i]) * inverse * f.weights.norm[g * kNormWidth + i];
        const double got = bf16ToFloat(hidden[base + i]);
        check(std::fabs(got - want) <= std::ldexp(std::fabs(want), -8) + 1e-30,
              name + " norm[" + std::to_string(base + i) + "]");
        const double z = bf16ToFloat(f.packedRows(lane)[t * kPacked + g * kNormWidth + i]);
        const double normFirst = ungated[i] * ungatedInverse * f.weights.norm[g * kNormWidth + i] * silu(z);
        normFirstAgrees += std::fabs(got - normFirst) <= std::ldexp(std::fabs(normFirst), -8);
      }
    }
  check(skipAgrees < rows * kXWidth / 100, name + " the kernel's y also matches the reference without the D skip");
  check(normFirstAgrees < rows * kXWidth / 2, name + " the norm also matches with the norm before the gate");
  // The committed state and carry.
  const float *state = f.state(f.next[lane]);
  for (size_t i = 0; i < committed.state.size(); ++i)
    check(close(state[i], committed.state[i], 2e-5), name + " state[" + std::to_string(i) + "]");
  const uint16_t *carry = f.conv(f.next[lane]);
  for (uint32_t r = 0; r < kCarried; ++r)
    for (uint32_t ch = 0; ch < kConv; ++ch)
      check(bf16ToFloat(carry[r * kConv + ch]) == committed.inputs[committed.inputs.size() - kCarried + r][ch],
            name + " carry[" + std::to_string(r) + "][" + std::to_string(ch) + "]");
  // The tape: inputs as stored, B and x, decay and dt.
  const uint16_t *inputs = reinterpret_cast<const uint16_t *>(f.tapeAt(stepTape));
  const float *bx = reinterpret_cast<const float *>(f.tapeAt(stepTape + mamba2_tape_bx_offset(kConv)));
  const float *decay = reinterpret_cast<const float *>(f.tapeAt(stepTape + mamba2_tape_decay_offset(kConv, kBxWidth)));
  const float *dt = reinterpret_cast<const float *>(f.tapeAt(stepTape + mamba2_tape_dt_offset(kConv, kBxWidth, kHeads)));
  for (uint32_t t = 0; t < rows; ++t) {
    for (uint32_t ch = 0; ch < kConv; ++ch)
      check(inputs[t * kConv + ch] == f.packedRows(lane)[t * kPacked + kXbc + ch], name + " tape input");
    for (uint32_t i = 0; i < kGroups * kN; ++i)
      check(close(bx[t * kBxWidth + i], step.b[t * kGroups * kN + i], 1e-5), name + " tape B");
    for (uint32_t i = 0; i < kXWidth; ++i)
      check(close(bx[t * kBxWidth + kGroups * kN + i], step.x[t * kXWidth + i], 1e-5), name + " tape x");
    for (uint32_t h = 0; h < kHeads; ++h) {
      check(close(decay[t * kHeads + h], step.decay[t * kHeads + h], 1e-5), name + " tape decay");
      check(close(dt[t * kHeads + h], step.dt[t * kHeads + h], 1e-5), name + " tape dt");
    }
  }
  std::printf("%s lane %u: y within %.2e of the reference\n", name.c_str(), lane, worst);
}

// Lane `lane`'s first step again as a prefill step from views of its cells'
// layer: the same state, carry, tape and rows as the decode's.
void checkPrefillStep(Fixture &f, uint32_t lane) {
  const auto view = [&](const MetalBuffer &cell, uint64_t offset, uint64_t bytes) {
    return f.backend.view(cell, offset, bytes);
  };
  const MetalBuffer convOut = test::sharedBuffer(f.backend, kConvLayerBytes);
  const MetalBuffer stateOut = test::sharedBuffer(f.backend, kRecurrentLayerBytes);
  const MetalBuffer y = test::sharedBuffer(f.backend, uint64_t{kRows} * kXWidth * 4);
  const uint64_t stepTape = Fixture::layerTape(4);
  CommandGraph graph;
  ops::Mamba2::addPrefillStep(
      graph, view(f.packed, uint64_t{lane} * kRows * kPacked * 2, uint64_t{kRows} * kPacked * 2), f.mamba2Weights(),
      {view(f.current[lane], kLayer * kConvLayerBytes, kConvLayerBytes),
       view(f.current[lane], kConvBytes + kLayer * kRecurrentLayerBytes, kRecurrentLayerBytes), convOut, stateOut},
      f.tape, Fixture::layerTape(0), stepTape, 0, y, kShape);
  (void)f.backend.submitCommandAsync(graph.dispatches()).wait();
  check(!std::memcmp(y.contents(), static_cast<const float *>(f.y.contents()) + lane * kRows * kXWidth, y.sizeBytes()),
        "the prefill step's rows differ from the decode's");
  check(!std::memcmp(stateOut.contents(), f.state(f.next[lane]), kRecurrentLayerBytes) &&
            !std::memcmp(convOut.contents(), f.conv(f.next[lane]), kConvLayerBytes),
        "the prefill step's state differs from the decode's");
  check(!std::memcmp(f.tapeAt(stepTape), f.tapeAt(Fixture::layerTape(1 + lane)), kTapeBytes),
        "the prefill step's tape differs from the decode's");
  std::printf("prefill step: lane %u's decode bit for bit\n", lane);
}

// Lane `lane`'s first step again as prefill runs, for each scan width: one
// run of its rows into fresh cells, then runs of 1, 2 and the rest continuing
// in place in one copy of its cells (in = out); both bit for bit the decode's
// rows and the slices path's state after them.
void checkPrefillRun(Fixture &f, uint32_t lane) {
  const MetalBuffer inputs = test::sharedBuffer(f.backend, ops::Mamba2::prefillInputBytes(kShape, kRows));
  const MetalBuffer convOut = test::sharedBuffer(f.backend, kConvLayerBytes);
  const MetalBuffer stateOut = test::sharedBuffer(f.backend, kRecurrentLayerBytes);
  const MetalBuffer conv = test::sharedBuffer(f.backend, kConvLayerBytes);
  const MetalBuffer state = test::sharedBuffer(f.backend, kRecurrentLayerBytes);
  const MetalBuffer y = test::sharedBuffer(f.backend, uint64_t{kRows} * kXWidth * 4);
  const MetalBuffer convIn = f.backend.view(f.current[lane], kLayer * kConvLayerBytes, kConvLayerBytes);
  const MetalBuffer stateIn =
      f.backend.view(f.current[lane], kConvBytes + kLayer * kRecurrentLayerBytes, kRecurrentLayerBytes);
  const auto rowsOf = [&](const MetalBuffer &buffer, uint64_t base, uint32_t row, uint32_t rows, uint64_t width) {
    return f.backend.view(buffer, base + row * width, rows * width);
  };
  const uint64_t packedBase = uint64_t{lane} * kRows * kPacked * 2;
  const float *decodeY = static_cast<const float *>(f.y.contents()) + lane * kRows * kXWidth;
  // The decode's next state is the one before its rows (they wait on its
  // tape), so the state after them is the slices path's: a prefill step of
  // the rows, then a fold of them (tape slots 4, then 3, which the second
  // decode step rewrites).
  const MetalBuffer convMid = test::sharedBuffer(f.backend, kConvLayerBytes);
  const MetalBuffer stateMid = test::sharedBuffer(f.backend, kRecurrentLayerBytes);
  const MetalBuffer convEnd = test::sharedBuffer(f.backend, kConvLayerBytes);
  const MetalBuffer stateEnd = test::sharedBuffer(f.backend, kRecurrentLayerBytes);
  {
    const MetalBuffer packed = rowsOf(f.packed, packedBase, 0, kRows, kPacked * 2);
    CommandGraph slices;
    ops::Mamba2::addPrefillStep(slices, packed, f.mamba2Weights(), {convIn, stateIn, convMid, stateMid}, f.tape,
                                Fixture::layerTape(0), Fixture::layerTape(4), 0, y, kShape);
    ops::Mamba2::addPrefillStep(slices, packed, f.mamba2Weights(), {convMid, stateMid, convEnd, stateEnd}, f.tape,
                                Fixture::layerTape(4), Fixture::layerTape(3), kRows, y, kShape);
    (void)f.backend.submitCommandAsync(slices.dispatches()).wait();
  }
  for (const uint32_t stateRows : {8u, 16u, 32u, 64u}) {
    const std::string name = "prefill run (" + std::to_string(stateRows) + " state rows)";
    CommandGraph whole;
    ops::Mamba2::addPrefillRun(whole, rowsOf(f.packed, packedBase, 0, kRows, kPacked * 2), f.mamba2Weights(),
                               {convIn, stateIn, convOut, stateOut}, inputs, y, kRows, kShape, stateRows);
    (void)f.backend.submitCommandAsync(whole.dispatches()).wait();
    check(!std::memcmp(y.contents(), decodeY, y.sizeBytes()) &&
              !std::memcmp(stateOut.contents(), stateEnd.contents(), kRecurrentLayerBytes) &&
              !std::memcmp(convOut.contents(), convEnd.contents(), kConvLayerBytes),
          name + ": one run differs from the decode's");
    std::memcpy(conv.contents(), f.conv(f.current[lane]), kConvLayerBytes);
    std::memcpy(state.contents(), f.state(f.current[lane]), kRecurrentLayerBytes);
    std::memset(y.contents(), 0, y.sizeBytes());
    CommandGraph runs;
    for (const auto [row, rows] : {std::pair{0u, 1u}, {1u, 2u}, {3u, kRows - 3}})
      ops::Mamba2::addPrefillRun(runs, rowsOf(f.packed, packedBase, row, rows, kPacked * 2), f.mamba2Weights(),
                                 {conv, state, conv, state}, inputs, rowsOf(y, 0, row, rows, kXWidth * 4), rows,
                                 kShape, stateRows);
    (void)f.backend.submitCommandAsync(runs.dispatches()).wait();
    check(!std::memcmp(y.contents(), decodeY, y.sizeBytes()) &&
              !std::memcmp(state.contents(), stateEnd.contents(), kRecurrentLayerBytes) &&
              !std::memcmp(conv.contents(), convEnd.contents(), kConvLayerBytes),
          name + ": runs of 1, 2 and " + std::to_string(kRows - 3) + " in place differ from the decode's");
  }
  std::printf("prefill runs: lane %u's decode rows and slices state bit for bit, every scan width, in place\n", lane);
}

// A geometry the kernels do not compile is refused: 32 heads (Bolt's and
// Super's 128 and Lightning's 64 are compiled).
void checkRefusals(MetalBackend &backend) {
  const MetalBuffer buffer = test::sharedBuffer(backend, 1 << 20);
  CommandGraph graph;
  test::rejects([&] { ops::Mamba2::addGroupNorm(graph, buffer, buffer, buffer, kEpsilon, {8, 32, 64, 128}, 1); },
                "no Mamba-2 kernel for the geometry", "a geometry without kernels was accepted");
  check(graph.empty(), "a refused Mamba-2 dispatch was encoded");
}

// Two steps of both lanes from random states: the first with no pending
// rows, the second folding `retained` rows (lane 1 one fewer) of the first's;
// `shortLanes` packs the second step's lanes as a decode step of few draft
// rows does: 5 rows from row 0 and 3 from row 5.
void runCase(MetalBackend &backend, const Weights &weights, uint32_t retained, uint64_t seed,
             bool shortLanes = false) {
  Fixture f(backend, weights);
  Random random(seed);
  std::vector<LaneReference> lanes(kLanes);
  for (uint32_t l = 0; l < kLanes; ++l) {
    uint16_t *carry = f.conv(f.current[l]);
    lanes[l].inputs.assign(kCarried, std::vector<double>(kConv));
    for (uint32_t r = 0; r < kCarried; ++r)
      for (uint32_t ch = 0; ch < kConv; ++ch) {
        carry[r * kConv + ch] = floatToBf16(random.unit() * 1.5F);
        lanes[l].inputs[r][ch] = bf16ToFloat(carry[r * kConv + ch]);
      }
    float *state = f.state(f.current[l]);
    lanes[l].state.resize(size_t(kHeads) * kP * kN);
    for (size_t i = 0; i < lanes[l].state.size(); ++i) lanes[l].state[i] = state[i] = random.unit() * 0.5F;
  }
  // First step: no pending rows, tape slots 0 (pending, unread) and 1 + lane.
  fillPacked(f, random);
  const uint32_t none[kLanes] = {0, 0};
  const uint32_t first[kLanes] = {1, 2};
  const uint32_t zero[kLanes] = {0, 0};
  std::vector<StepReference> firstSteps;
  std::vector<std::vector<uint16_t>> firstPacked;
  for (uint32_t l = 0; l < kLanes; ++l) {
    firstSteps.push_back(referenceStep(weights, lanes[l], f.packedRows(l)));
    firstPacked.emplace_back(f.packedRows(l), f.packedRows(l) + kRows * kPacked);
  }
  f.run(none, first, zero);
  for (uint32_t l = 0; l < kLanes; ++l)
    checkStep(f, l, lanes[l], firstSteps[l], first[l], "first step (retained " + std::to_string(retained) + ")");
  checkPrefillStep(f, 1);
  checkPrefillRun(f, 1);
  // Second step: the first's next cells are current; fold `retained` rows
  // (lane 1 one fewer, so lanes differ) from the first's tape.
  std::swap(f.current, f.next);
  if (shortLanes) f.laneRows = {{{0, 5}, {5, 3}}};
  const uint32_t pending[kLanes] = {retained, retained ? retained - 1 : 0};
  for (uint32_t l = 0; l < kLanes; ++l) advance(weights, lanes[l], firstPacked[l].data(), firstSteps[l], pending[l]);
  fillPacked(f, random);
  std::vector<StepReference> secondSteps;
  for (uint32_t l = 0; l < kLanes; ++l) secondSteps.push_back(referenceStep(weights, lanes[l], f.packedRows(l)));
  const uint32_t second[kLanes] = {3, 0};
  f.run(first, second, pending);
  for (uint32_t l = 0; l < kLanes; ++l)
    checkStep(f, l, lanes[l], secondSteps[l], second[l],
              std::string(shortLanes ? "short lanes, " : "") + "second step, " + std::to_string(pending[l]) +
                  " pending rows");
}

// Builds SplashTreeRows from parent indices (SPLASH_TREE_ROOT for row 0).
std::vector<SplashTreeRow> makeTree(std::initializer_list<uint16_t> parents) {
  std::vector<SplashTreeRow> out;
  for (uint16_t parent : parents) {
    const uint32_t r = uint32_t(out.size());
    if (r == 0) {
      out.push_back({1u, SPLASH_TREE_ROOT, 0});
    } else {
      out.push_back({out[parent].ancestors | (1u << r), parent, uint16_t(out[parent].depth + 1)});
    }
  }
  return out;
}

// Verifies tree-aware Mamba-2 decode bitwise against standalone chains:
// 1. Mixed batch (lane 0: 7-row chain at row 0; lane 1: 16-row branching tree
//    at row 7): every tree node's y is bitwise identical to running a chain
//    along its root-to-node ancestor path.
// 2. Two consecutive verify cycles with non-contiguous pending paths ({0,2,5}
//    into a chain on lane 0, {0,2,5,11,15} into a branching tree on lane 1):
//    conv_state_out, state_out, and every live row's y are bitwise identical
//    to packing the accepted rows contiguously in cycle 1 and folding as a
//    prefix in cycle 2.
void checkTreeVerify(MetalBackend &backend, const Weights &weights) {
  Random random(4242);
  Fixture f(backend, weights);
  Fixture ref(backend, weights);
  for (uint32_t l = 0; l < kLanes; ++l) {
    uint16_t *carry = f.conv(f.current[l]);
    for (uint32_t i = 0; i < kCarried * kConv; ++i) carry[i] = floatToBf16(random.unit() * 1.5F);
    float *state = f.state(f.current[l]);
    for (size_t i = 0; i < size_t(kHeads) * kP * kN; ++i) state[i] = random.unit() * 0.5F;
    std::memcpy(ref.conv(ref.current[l]), carry, kConvLayerBytes);
    std::memcpy(ref.state(ref.current[l]), state, kRecurrentLayerBytes);
  }

  // Cycle 1: lane 0 is a 7-row branching tree at first=0 (path 0->2->5);
  // lane 1 is a 16-row branching tree at first=7 (path 0->2->5->11->15).
  f.laneRows = {{{0, 7}, {7, 16}}};
  const std::vector<SplashTreeRow> tree0 = makeTree({SPLASH_TREE_ROOT, 0, 0, 1, 1, 2, 2});
  const std::vector<SplashTreeRow> tree1 = makeTree(
      {SPLASH_TREE_ROOT, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 7, 8, 11});
  std::vector<SplashTreeRow> cycle1Tree(23);
  std::copy(tree0.begin(), tree0.end(), cycle1Tree.begin());
  std::copy(tree1.begin(), tree1.end(), cycle1Tree.begin() + 7);

  auto *packed = static_cast<uint16_t *>(f.packed.contents());
  for (uint32_t t = 0; t < 23; ++t)
    for (uint32_t c = 0; c < kPacked; ++c) {
      const float scale = c < kXWidth ? 2.0F : c < kDt ? 1.5F : 3.0F;
      packed[t * kPacked + c] = floatToBf16(random.unit() * scale);
    }
  const std::vector<uint16_t> cycle1Packed(packed, packed + size_t(23) * kPacked);

  const uint32_t none[kLanes] = {0, 0};
  const uint32_t step1[kLanes] = {1, 2};
  const uint32_t zeroPath[kLanes] = {0, 0};
  f.runPaths(none, step1, zeroPath, cycle1Tree);

  // Check every node of both lane 0 (7-row branching tree) and lane 1 (16-row
  // branching tree) bitwise against a standalone chain containing only that
  // node's ancestor rows.
  const std::array<const std::vector<SplashTreeRow> *, kLanes> trees = {&tree0, &tree1};
  for (uint32_t l = 0; l < kLanes; ++l) {
    const uint32_t firstRow = f.laneRows[l].first;
    const auto *treeY = static_cast<const float *>(f.y.contents()) + uint64_t{firstRow} * kXWidth;
    for (uint32_t node = 0; node < trees[l]->size(); ++node) {
      std::vector<uint32_t> path;
      for (uint32_t mask = (*trees[l])[node].ancestors; mask; mask &= mask - 1)
        path.push_back(uint32_t(__builtin_ctz(mask)));
      ref.laneRows = {{{0, uint32_t(path.size())}, {uint32_t(path.size()), 1}}};
      auto *rp = static_cast<uint16_t *>(ref.packed.contents());
      for (uint32_t d = 0; d < path.size(); ++d)
        std::memcpy(rp + size_t(d) * kPacked, cycle1Packed.data() + size_t(firstRow + path[d]) * kPacked, kPacked * 2);
      std::memcpy(rp + path.size() * kPacked, cycle1Packed.data(), kPacked * 2);
      std::memcpy(ref.conv(ref.current[0]), f.conv(f.current[l]), kConvLayerBytes);
      std::memcpy(ref.state(ref.current[0]), f.state(f.current[l]), kRecurrentLayerBytes);
      const uint32_t zeroRows[kLanes] = {0, 0};
      ref.run(none, step1, zeroRows);
      const auto *chainY = static_cast<const float *>(ref.y.contents()) + uint64_t{path.size() - 1} * kXWidth;
      check(!std::memcmp(treeY + uint64_t{node} * kXWidth, chainY, kXWidth * sizeof(float)),
            "tree verify cycle 1 lane " + std::to_string(l) + " node " + std::to_string(node) +
                " differs from standalone chain");
    }
  }

  // Cycle 2: fold non-contiguous pending paths {0,2,5} into a 5-row chain on
  // lane 0, and {0,2,5,11,15} into a 6-row branching tree on lane 1.
  std::swap(f.current, f.next);
  f.laneRows = {{{0, 5}, {5, 6}}};
  const std::vector<SplashTreeRow> cycle2Tree0 = Fixture::chainTree(5);
  const std::vector<SplashTreeRow> cycle2Tree1 = makeTree({SPLASH_TREE_ROOT, 0, 0, 1, 2, 4});
  std::vector<SplashTreeRow> cycle2Tree(11);
  std::copy(cycle2Tree0.begin(), cycle2Tree0.end(), cycle2Tree.begin());
  std::copy(cycle2Tree1.begin(), cycle2Tree1.end(), cycle2Tree.begin() + 5);

  for (uint32_t t = 0; t < 11; ++t)
    for (uint32_t c = 0; c < kPacked; ++c) {
      const float scale = c < kXWidth ? 2.0F : c < kDt ? 1.5F : 3.0F;
      packed[t * kPacked + c] = floatToBf16(random.unit() * scale);
    }
  const std::vector<uint16_t> cycle2Packed(packed, packed + size_t(11) * kPacked);

  const uint32_t pendingMasks[kLanes] = {(1u << 0) | (1u << 2) | (1u << 5),
                                         (1u << 0) | (1u << 2) | (1u << 5) | (1u << 11) | (1u << 15)};
  const uint32_t step2[kLanes] = {3, 0};
  f.runPaths(step1, step2, pendingMasks, cycle2Tree);

  // Reference: replay the accepted tokens contiguously in cycle 1, then fold as
  // contiguous prefixes in cycle 2.
  const std::array<std::vector<uint32_t>, kLanes> accepted = {
      {{0, 2, 5}, {0, 2, 5, 11, 15}}};
  const std::array<uint32_t, kLanes> cycle1Base = {0, 7};
  ref.laneRows = {{{0, uint32_t(accepted[0].size())},
                   {uint32_t(accepted[0].size()), uint32_t(accepted[1].size())}}};
  auto *rp = static_cast<uint16_t *>(ref.packed.contents());
  for (uint32_t l = 0; l < kLanes; ++l) {
    // f.next holds cycle 1's input (before cycle 2 overwrote it? No, f.current was swapped to f.next, so f.current is
    // cycle 1's state_out == cycle 1's state_in since cycle 1 had pending=0!).
    std::memcpy(ref.conv(ref.current[l]), f.conv(f.current[l]), kConvLayerBytes);
    std::memcpy(ref.state(ref.current[l]), f.state(f.current[l]), kRecurrentLayerBytes);
    for (uint32_t d = 0; d < accepted[l].size(); ++d)
      std::memcpy(rp + size_t(ref.laneRows[l].first + d) * kPacked,
                  cycle1Packed.data() + size_t(cycle1Base[l] + accepted[l][d]) * kPacked, kPacked * 2);
  }
  const uint32_t zeroRows[kLanes] = {0, 0};
  ref.run(none, step1, zeroRows);
  std::swap(ref.current, ref.next);
  ref.laneRows = f.laneRows;
  std::memcpy(rp, cycle2Packed.data(), cycle2Packed.size() * 2);
  const uint32_t refPendingMasks[kLanes] = {(1u << accepted[0].size()) - 1u, (1u << accepted[1].size()) - 1u};
  ref.runPaths(step1, step2, refPendingMasks, cycle2Tree);

  for (uint32_t l = 0; l < kLanes; ++l) {
    check(!std::memcmp(f.conv(f.next[l]), ref.conv(ref.next[l]), kConvLayerBytes),
          "tree verify cycle 2 lane " + std::to_string(l) + " conv_state_out differs");
    check(!std::memcmp(f.state(f.next[l]), ref.state(ref.next[l]), kRecurrentLayerBytes),
          "tree verify cycle 2 lane " + std::to_string(l) + " state_out differs");
    const uint64_t offset = uint64_t{f.laneRows[l].first} * kXWidth;
    const uint64_t bytes = uint64_t{f.laneRows[l].rows} * kXWidth * sizeof(float);
    check(!std::memcmp(static_cast<const float *>(f.y.contents()) + offset,
                       static_cast<const float *>(ref.y.contents()) + offset, bytes),
          "tree verify cycle 2 lane " + std::to_string(l) + " y differs");
  }
  std::printf("tree verify: 16-row branching tree and 2-cycle non-contiguous pending paths bit for bit ok\n");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: mamba2 METALLIB");
    Random random(7);
    const Weights weights = randomWeights(random);
    MetalBackend backend(argv[1]);
    checkRefusals(backend);
    for (const uint32_t retained : {0U, 3U, 8U, kRows}) runCase(backend, weights, retained, 1000 + retained);
    runCase(backend, weights, 3, 2003, true);
    checkTreeVerify(backend, weights);
  } catch (const std::exception &error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
  if (failures) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("Mamba-2 (%u heads): PASS\n", kHeads);
}
