#include "ops/Mamba2.hpp"

#include "metal/abi/Mamba2.h"
#include "metal/abi/VerifyTree.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace splash::ops {

namespace {

constexpr uint32_t kRows = SPLASH_TARGET_VERIFY_ROWS;

// The geometries the kernels compile (kernels/shared/mamba2.metal) and their
// name suffix: Nemotron 3.5 Bolt's (and Super's), Lightning's (and
// Cascade-3's).
struct CompiledMamba2 final {
  Mamba2Shape shape;
  std::string_view suffix;
};
constexpr std::array kCompiledMamba2{CompiledMamba2{{8, 128, 64, 128}, "_g8_h128"},
                                     CompiledMamba2{{8, 64, 64, 128}, "_g8_h64"}};

std::string_view suffixOf(const Mamba2Shape &shape) {
  const std::string_view suffix = shape.compiledSuffix();
  if (suffix.empty()) throw std::invalid_argument("no Mamba-2 kernel for the geometry");
  return suffix;
}

void requireWeights(const Mamba2Weights &w, const Mamba2Shape &shape) {
  const uint64_t heads = uint64_t{shape.heads} * 4;
  requireBytes(w.convolution, uint64_t{shape.convolutionDimension()} * SPLASH_GDN_CONVOLUTION_TAPS * 4,
               "Mamba-2 convolution weights");
  requireBytes(w.convolutionBias, uint64_t{shape.convolutionDimension()} * 4, "Mamba-2 convolution bias");
  requireBytes(w.a, heads, "Mamba-2 A");
  requireBytes(w.dtBias, heads, "Mamba-2 dt bias");
  requireBytes(w.d, heads, "Mamba-2 D");
}

} // namespace

std::string_view Mamba2Shape::compiledSuffix() const noexcept {
  for (const CompiledMamba2 &compiled : kCompiledMamba2)
    if (compiled.shape == *this) return compiled.suffix;
  return {};
}

uint64_t mamba2TapeLayerBytes(const Mamba2Shape &shape) {
  return mamba2_tape_layer_bytes(shape.convolutionDimension(), shape.groups * shape.stateDimension + shape.innerSize(),
                                 shape.heads);
}

void Mamba2::addDecode(metal::CommandGraph &graph, metal::MetalBuffer packed, const Mamba2Weights &weights,
                       const LaneTable &states, std::span<const uint32_t> pendingPaths,
                       metal::MetalBuffer laneRows, metal::MetalBuffer tree,
                       uint32_t rows, metal::MetalBuffer y, Mamba2Shape shape, uint32_t layer, GdnStateStrides state) {
  const std::string_view suffix = suffixOf(shape);
  const auto lanes = uint32_t(pendingPaths.size());
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH) throw std::invalid_argument("invalid Mamba-2 decode batch width");
  if (!state.valid() || state.format != GdnStateFormat::Float32)
    throw std::invalid_argument("Mamba-2 keeps its state in fp32");
  requireWeights(weights, shape);
  if (rows < lanes || rows > uint64_t{lanes} * kRows) throw std::invalid_argument("invalid Mamba-2 decode rows");
  requireBytes(packed, uint64_t{rows} * shape.packedWidth() * 2, "Mamba-2 packed rows");
  requireBytes(y, uint64_t{rows} * shape.innerSize() * 4, "Mamba-2 gated rows");
  requireBytes(laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "Mamba-2 lane rows");
  requireBytes(tree, uint64_t{rows} * sizeof(SplashTreeRow), "Mamba-2 tree rows");
  GDNDecodeBatchParams params{0, layer, state.convolutionLayerBytes, state.recurrentLayerBytes,
                              state.convolutionStateBytes, {}};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (pendingPaths[lane] >> kRows) throw std::invalid_argument("invalid Mamba-2 pending path");
    params.pending_path[lane] = pendingPaths[lane];
  }
  // Each lane's cells reach the end of layer `layer`'s state, and their tapes
  // the end of its tape.
  const uint64_t convolution = uint64_t{SPLASH_GDN_CONVOLUTION_TAPS - 1} * shape.convolutionDimension() * 2;
  const uint64_t recurrent = uint64_t{shape.innerSize()} * shape.stateDimension * 4;
  const uint64_t cellBytes = std::max(uint64_t{layer} * state.convolutionLayerBytes + convolution,
                                      state.convolutionStateBytes + uint64_t{layer} * state.recurrentLayerBytes +
                                          recurrent);
  const uint64_t tapeBytes = (uint64_t{layer} + 1) * mamba2TapeLayerBytes(shape);
  requireLaneTable(states, lanes,
                   {{cellBytes, "Mamba-2 current state"},
                    {cellBytes, "Mamba-2 next state"},
                    {tapeBytes, "Mamba-2 pending tape"},
                    {tapeBytes, "Mamba-2 step tape"}});
  graph.add("verify_mamba2" + std::string(suffix),
            {std::move(packed), weights.convolution, weights.convolutionBias, weights.a, weights.dtBias, weights.d,
             std::move(y), std::move(laneRows), std::move(tree)},
            params, {shape.heads, lanes, 1});
  graph.addresses(states, true);
}

void Mamba2::addPrefillStep(metal::CommandGraph &graph, metal::MetalBuffer packed, const Mamba2Weights &weights,
                            const Mamba2StepStates &states, metal::MetalBuffer tape, uint64_t pendingTape,
                            uint64_t stepTape, uint32_t pendingRows, metal::MetalBuffer y, Mamba2Shape shape) {
  const std::string_view suffix = suffixOf(shape);
  requireWeights(weights, shape);
  if (pendingRows > kRows) throw std::invalid_argument("invalid Mamba-2 prefill tape");
  requireBytes(packed, uint64_t{kRows} * shape.packedWidth() * 2, "Mamba-2 packed rows");
  requireBytes(y, uint64_t{kRows} * shape.innerSize() * 4, "Mamba-2 gated rows");
  const uint64_t convolution = uint64_t{SPLASH_GDN_CONVOLUTION_TAPS - 1} * shape.convolutionDimension() * 2;
  const uint64_t recurrent = uint64_t{shape.innerSize()} * shape.stateDimension * 4;
  requireBytes(states.convolutionIn, convolution, "Mamba-2 convolution state");
  requireBytes(states.convolutionOut, convolution, "Mamba-2 convolution state");
  requireBytes(states.recurrentIn, recurrent, "Mamba-2 recurrent state");
  requireBytes(states.recurrentOut, recurrent, "Mamba-2 recurrent state");
  const uint64_t tapeBytes = mamba2TapeLayerBytes(shape);
  requireBytes(tape, std::max(pendingTape, stepTape) + tapeBytes, "Mamba-2 tape");
  const Mamba2StepParams params{(1u << pendingRows) - 1u, 0, pendingTape, stepTape};
  graph.add("prefill_mamba2" + std::string(suffix),
            {std::move(packed), weights.convolution, weights.convolutionBias, states.convolutionIn,
             states.recurrentIn, states.convolutionOut, states.recurrentOut, std::move(tape), weights.a,
             weights.dtBias, weights.d, std::move(y)},
            params, {shape.heads, 1, 1});
}

uint64_t Mamba2::prefillInputBytes(Mamba2Shape shape, uint64_t rows) {
  return rows * mamba2_prefill_input_width(shape.groups, shape.stateDimension, shape.heads) * 4;
}

void Mamba2::addPrefillRun(metal::CommandGraph &graph, metal::MetalBuffer packed, const Mamba2Weights &weights,
                           const Mamba2StepStates &states, metal::MetalBuffer inputs, metal::MetalBuffer y,
                           uint32_t rows, Mamba2Shape shape, uint32_t stateRows) {
  const std::string_view suffix = suffixOf(shape);
  requireWeights(weights, shape);
  if (!rows) throw std::invalid_argument("invalid Mamba-2 prefill rows");
  if (stateRows % 8 || !stateRows || stateRows > 64 || (stateRows & (stateRows - 1)) || shape.headDimension % stateRows)
    throw std::invalid_argument("invalid Mamba-2 prefill scan rows");
  requireBytes(packed, uint64_t{rows} * shape.packedWidth() * 2, "Mamba-2 packed rows");
  requireBytes(y, uint64_t{rows} * shape.innerSize() * 4, "Mamba-2 gated rows");
  requireBytes(inputs, prefillInputBytes(shape, rows), "Mamba-2 prefill inputs");
  const uint64_t convolution = uint64_t{SPLASH_GDN_CONVOLUTION_TAPS - 1} * shape.convolutionDimension() * 2;
  const uint64_t recurrent = uint64_t{shape.innerSize()} * shape.stateDimension * 4;
  requireBytes(states.convolutionIn, convolution, "Mamba-2 convolution state");
  requireBytes(states.convolutionOut, convolution, "Mamba-2 convolution state");
  requireBytes(states.recurrentIn, recurrent, "Mamba-2 recurrent state");
  requireBytes(states.recurrentOut, recurrent, "Mamba-2 recurrent state");
  const Mamba2PrefillParams params{rows};
  graph.add("prefill_mamba2_prepare" + std::string(suffix),
            {packed, weights.convolution, weights.convolutionBias, states.convolutionIn, weights.a, weights.dtBias, y,
             inputs},
            params, {(uint64_t{shape.convolutionDimension()} + shape.heads + 255) / 256, rows, 1}, {256, 1, 1});
  graph.add("prefill_mamba2_scan_r" + std::to_string(stateRows / 8) + std::string(suffix),
            {std::move(packed), states.convolutionIn, states.convolutionOut, states.recurrentIn, states.recurrentOut,
             std::move(inputs), weights.d, std::move(y)},
            params, {uint64_t{shape.heads} * shape.headDimension / stateRows, 1, 1}, {256, 1, 1});
}

void Mamba2::addGroupNorm(metal::CommandGraph &graph, metal::MetalBuffer y, const metal::MetalBuffer &norm,
                          metal::MetalBuffer hidden, double epsilon, Mamba2Shape shape, uint32_t rows) {
  const std::string_view suffix = suffixOf(shape);
  if (!rows) throw std::invalid_argument("invalid Mamba-2 norm rows");
  requireBytes(y, uint64_t{rows} * shape.innerSize() * 4, "Mamba-2 gated rows");
  requireBytes(norm, uint64_t{shape.innerSize()} * 4, "Mamba-2 norm weights");
  requireBytes(hidden, uint64_t{rows} * shape.innerSize() * 2, "Mamba-2 normalized rows");
  graph.add("mamba2_group_norm" + std::string(suffix), {std::move(y), norm, std::move(hidden)},
            Mamba2NormParams{float(epsilon)}, {shape.groups, rows, 1});
}

} // namespace splash::ops
