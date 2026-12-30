#include "model/NemotronHTarget.hpp"

#include "model/ExpertStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/Mamba2.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/StateCodec.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <string_view>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace splash::model {

namespace {

constexpr uint32_t kVerifyRows = ExecutionLimits::targetVerifyRows;
// A prefill chunk's rows and the two slices a sequence's Mamba-2 rows run
// past its last row: the last slice's and the fold's (addPrefillMamba).
constexpr uint64_t kPrefillScratchRows = uint64_t{ExecutionLimits::prefillTokenBudget} + 2 * kVerifyRows;
constexpr uint64_t kAlignment = 256;

uint64_t alignUp(uint64_t bytes) { return (bytes + kAlignment - 1) / kAlignment * kAlignment; }

// A gated row's bytes: its BF16 values, or the Mamba-2 prefill's prepared
// inputs of the row (addPrefillMamba), which it holds before the grouped norm
// writes it, where those are wider (Lightning's 64 heads of an inner 4096).
uint64_t gatedRowBytes(const QwenTargetDimensions &g) {
  return std::max<uint64_t>(uint64_t{nemotronFamily(g).mambaInnerSize} * 2,
                            ops::Mamba2::prefillInputBytes(mamba2Shape(g), 1));
}

// The bytes of each tensor of rows the decode and prefill scratch hold for a
// target of `g`'s family, in order: packed, y, gated, latent, MoE latent,
// shared mid; a family without a latent holds none of the latent's.
std::array<uint64_t, 6> rowTensorBytes(const QwenTargetDimensions &g, uint64_t rows) {
  const NemotronHLayout &layout = nemotronFamily(g);
  return {rows * layout.mambaInProjectionRows * 2, rows * layout.mambaInnerSize * 4,
          rows * gatedRowBytes(g),                 rows * layout.moeLatentSize * 2,
          rows * layout.moeLatentSize * 2,         rows * layout.sharedIntermediateSize * 2};
}

// Where each Mamba-2 prefill scratch tensor (packed, y, gated) lives. Mamba-2
// and MoE layers are separate single-block layers and never overlap in time, so
// Mamba-2 prefill tensors alias the target arena's per-layer MoE scratch
// (expertIntermediate, groupedInput) whenever those buffers are large enough.
enum class MambaPrefillPool : uint8_t { Own, ExpertIntermediate, GroupedInput };

struct MambaPrefillSlice final {
  MambaPrefillPool pool = MambaPrefillPool::Own;
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

std::array<MambaPrefillSlice, 3> mambaPrefillPlacement(const QwenTargetGeometry &g) {
  const auto rows = rowTensorBytes(g, kPrefillScratchRows);
  const NemotronHLayout &layout = nemotronFamily(g);
  const uint64_t routes = g.ffnKind == QwenFfnKind::SparseMoe
                              ? uint64_t{ExecutionLimits::prefillTokenBudget} * g.expertsPerToken
                              : 0;
  const uint64_t interCap = routes * g.expertIntermediateSize * sizeof(uint16_t);
  // The routed rows' width: the latent's, else the target's own row.
  const uint64_t routed = layout.moeLatentSize ? layout.moeLatentSize : g.hiddenSize;
  const uint64_t inputCap = routes * routed * sizeof(uint16_t);
  uint64_t interUsed = 0, inputUsed = 0;
  std::array<MambaPrefillSlice, 3> result{};
  for (size_t i = 0; i < 3; ++i) {
    const uint64_t aligned = alignUp(rows[i]);
    if (interUsed + aligned <= interCap) {
      result[i] = {MambaPrefillPool::ExpertIntermediate, interUsed, rows[i]};
      interUsed += aligned;
    } else if (inputUsed + aligned <= inputCap) {
      result[i] = {MambaPrefillPool::GroupedInput, inputUsed, rows[i]};
      inputUsed += aligned;
    } else {
      result[i] = {MambaPrefillPool::Own, 0, rows[i]};
    }
  }
  return result;
}

// The decode scratch holds a step of the server's lanes, as the linears store
// it (QwenTargetGeometry::stepStorageRows), at most the fork's lanes.
std::vector<uint64_t> decodeTensorBytes(const QwenTargetGeometry &g) {
  if (!g.lanes || g.lanes > ExecutionLimits::forkFamilyLanes)
    throw std::invalid_argument("Nemotron-H serves at most 8 requests at once");
  const auto rows = rowTensorBytes(g, g.stepStorageRows());
  return {rows.begin(), rows.end()};
}

// The prefill scratch's: its unaliased rows', then two one-layer state cells
// (convolution, recurrent each) and a one-layer tape of two slots, then the
// latent rows of each chunk of a group past the first (the first's are the
// rows').
std::vector<uint64_t> prefillTensorBytes(const QwenTargetGeometry &g, uint32_t prefillChunks) {
  const auto rows = rowTensorBytes(g, kPrefillScratchRows);
  const auto mamba = mambaPrefillPlacement(g);
  std::vector<uint64_t> bytes;
  bytes.reserve(11 + prefillChunks);
  for (size_t i = 0; i < 3; ++i) bytes.push_back(mamba[i].pool == MambaPrefillPool::Own ? rows[i] : 0);
  bytes.insert(bytes.end(), rows.begin() + 3, rows.end());
  const ops::GdnStateStrides state = g.stateLayout.strides();
  for (int cell = 0; cell < 2; ++cell) bytes.insert(bytes.end(), {state.convolutionLayerBytes, state.recurrentLayerBytes});
  bytes.push_back(2 * mamba2TapeLayerBytes(g));
  for (uint32_t chunk = 1; chunk < prefillChunks; ++chunk) bytes.push_back(rows[3]);
  return bytes;
}

uint64_t totalBytes(const std::vector<uint64_t> &sizes) {
  uint64_t total = 0;
  for (const uint64_t bytes : sizes) total += alignUp(bytes);
  return total;
}

std::vector<metal::MetalBuffer> place(metal::MetalBackend &backend, const metal::MetalBuffer &buffer,
                                      const std::vector<uint64_t> &sizes) {
  std::vector<metal::MetalBuffer> views;
  uint64_t cursor = 0;
  for (const uint64_t bytes : sizes) {
    views.push_back(bytes ? backend.view(buffer, cursor, bytes) : metal::MetalBuffer{});
    cursor += alignUp(bytes);
  }
  return views;
}

} // namespace

NemotronHTarget::NemotronHTarget(const NemotronHWeights &weights, const QwenTargetGeometry &geometry,
                                 metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                 uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
  // ops::Mamba2 keeps the state in fp32, and its cached states are that
  // state (RuntimeResources' exactCachedStates).
  if (geometry_.stateLayout.format != ops::GdnStateFormat::Float32 || geometry_.stateLayout.cachedCodes)
    throw std::invalid_argument("Nemotron-H keeps its Mamba-2 state, cached states too, in fp32");
  if (!prefillChunks)
    throw std::invalid_argument("Nemotron-H prefills at least one chunk");
  requireSharedAttention();
  requireDraftRows(DraftReads::LayerOutputs, false);
  const std::vector<uint64_t> decodeSizes = decodeTensorBytes(geometry_), prefillSizes = prefillTensorBytes(geometry_, prefillChunks);
  decode_ = backend_.allocateBuffer(totalBytes(decodeSizes), metal::BufferStorage::Shared, "nemotron-h-decode-scratch");
  prefill_ =
      backend_.allocateBuffer(totalBytes(prefillSizes), metal::BufferStorage::Shared, "nemotron-h-prefill-scratch");
  const std::vector<metal::MetalBuffer> d = place(backend_, decode_, decodeSizes);
  decodeRows_ = {d[0], d[1], d[2], d[3], d[4], d[5]};
  const std::vector<metal::MetalBuffer> p = place(backend_, prefill_, prefillSizes);
  prefillRows_ = {p[0], p[1], p[2], p[3], p[4], p[5]};
  prefillStates_ = {{p[6], p[8]}, {p[7], p[9]}, p[10]};
  prefillLatents_ = {p[3]};
  prefillLatents_.insert(prefillLatents_.end(), p.begin() + 11, p.end());
}

QwenTargetScratchBytes NemotronHTarget::scratchBytes(const QwenTargetGeometry &geometry, uint32_t prefillChunks) {
  return {totalBytes(prefillTensorBytes(geometry, prefillChunks)), totalBytes(decodeTensorBytes(geometry))};
}

QwenTargetScratchBytes NemotronHTarget::allocatedScratchBytes() const noexcept {
  return {prefill_.sizeBytes(), decode_.sizeBytes()};
}

std::vector<metal::MetalBuffer> NemotronHTarget::addPrefill(metal::CommandGraph &graph,
                                                            std::span<const QwenTargetPrefillChunk> chunks,
                                                            const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                            QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  if (spilled.active()) throw std::logic_error("Nemotron-H attends no spilled K/V");
  std::vector<PrefillStep> steps = prefillSteps(graph, chunks, kv, spilled, layers, aneFfn);
  static const bool overlap = [] {
    const char *v = std::getenv("SPLASH_NEMOTRON_OVERLAP");
    return v && std::string_view(v) == "1";
  }();
  if (overlap && !steps.empty() && steps.front().decode) graph.overlap();
  for (PrefillStep &step : steps) planAttention(step);
  return addPrefillLayers(std::span(steps), *this, layers);
}

bool NemotronHTarget::attends(uint32_t index) const {
  return std::holds_alternative<QwenAttentionWeights>(weights_.layers[index].block);
}

const ops::BlockMoeWeights *NemotronHTarget::moe(uint32_t index) const {
  const auto *block = std::get_if<NemotronMoeWeights>(&weights_.layers[index].block);
  return block ? &block->experts : nullptr;
}

// A layer's block reads the RMS norm of its input rows and adds its output to
// them into the other buffer. The step's next Mamba-2 and attention layer are
// those of the layers before it: the shared loop counts every layer that does
// not attend a GDN layer, which an FFN-alone layer is not.
void NemotronHTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const auto before = [&]<class Block>(std::type_identity<Block>) {
    return static_cast<uint32_t>(std::count_if(weights_.layers.begin(), weights_.layers.begin() + index,
                                               [](const NemotronHLayerWeights &layer) {
                                                 return std::holds_alternative<Block>(layer.block);
                                               }));
  };
  step.gdnLayer = before(std::type_identity<NemotronMambaWeights>{});
  step.attentionLayer = before(std::type_identity<QwenAttentionWeights>{});
  const NemotronHLayerWeights &layer = weights_.layers[index];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const metal::MetalBuffer input = b.hidden[index & 1];
  ops::Normalization::addRms(step.graph, input, layer.norm, b.normalized, geometry_.hiddenSize, step.rows);
  std::visit([&](const auto &block) { addBlock(step, block, input, b.hidden[(index & 1) ^ 1]); }, layer.block);
}

// A MoE block's routed experts (its routing ran in addPrefillLayer); the
// shared loop calls it for MoE layers alone.
void NemotronHTarget::addPrefillExperts(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const metal::MetalBuffer output = b.hidden[(index & 1) ^ 1];
  if (const auto *block = std::get_if<NemotronMoeWeights>(&weights_.layers[index].block)) {
    ops::MoE::addRouted(step.graph, step.ffn, block->experts, *step.moe);
    if (block->latentUp.outputSize) addProjection(step, block->latentUp, rows(step).moeLatent, output, b.gdnOutput);
  }
}

// Every layer's end: the draft's captures of its output, a decode step's of
// every row.
void NemotronHTarget::addPrefillLayerEnd(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const metal::MetalBuffer output = b.hidden[(index & 1) ^ 1];
  if (step.decode) {
    if (const auto slot = geometry_.captureSlot(index))
      addCapture(step.graph, *slot, output, 0, step.decode->capturedTargetHidden, 0, step.rows);
    return;
  }
  forEachPrefillCapture(step, index, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t count) {
    addCapture(step.graph, slot, output, source, b.captured, destination, count);
  });
}

metal::MetalBuffer NemotronHTarget::addPrefillEnd(PrefillStep &step) const {
  const metal::MetalBuffer hidden = step.buffers.hidden[geometry_.layers & 1];
  if (const QwenTargetDecodeBuffers *d = step.decode)
    addNormalizedHead(step.graph, linear(step), weights_.finalNorm, hidden, d->finalHidden, d->logits, step.rows,
                      step.buffers.linearScratch, d->ranks);
  return hidden;
}

void NemotronHTarget::addProjection(PrefillStep &step, const ops::Projection &projection, metal::MetalBuffer input,
                                    metal::MetalBuffer output, metal::MetalBuffer residual) const {
  const ops::Linear &linear = this->linear(step);
  const ops::LinearPlan plan =
      linear.plan(projection, step.rows, residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None);
  linear.add(step.graph,
             {.input = std::move(input), .output = std::move(output), .residual = std::move(residual),
              .scratch = step.buffers.linearScratch},
             projection, plan);
}

void NemotronHTarget::addBlock(PrefillStep &step, const NemotronMambaWeights &block, metal::MetalBuffer input,
                               metal::MetalBuffer output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Rows &r = rows(step);
  metal::MetalBuffer packed = r.packed, y = r.y, gated = r.gated;
  if (!step.decode) {
    const auto placement = mambaPrefillPlacement(geometry_);
    const auto resolve = [&](const MambaPrefillSlice &s, const metal::MetalBuffer &own) {
      if (s.pool == MambaPrefillPool::ExpertIntermediate)
        return backend_.view(b.moe.expertIntermediate, s.offset, s.bytes);
      if (s.pool == MambaPrefillPool::GroupedInput)
        return backend_.view(b.moe.groupedInput, s.offset, s.bytes);
      return own;
    };
    packed = resolve(placement[0], r.packed);
    y = resolve(placement[1], r.y);
    gated = resolve(placement[2], r.gated);
  }
  const uint32_t layer = step.gdnLayer++;
  addProjection(step, block.in, b.normalized, packed);
  if (const QwenTargetDecodeBuffers *d = step.decode)
    ops::Mamba2::addDecode(step.graph, packed, block.mixer, d->gdnStates, d->gdnPendingPaths, b.laneRows, d->tree,
                           step.rows, y,
                           mamba2Shape(geometry_), layer, geometry_.stateLayout.strides());
  else
    for (const QwenTargetPrefillSequence &sequence : step.sequences)
      addPrefillMamba(step, block, layer, sequence, packed, y, gated);
  ops::Mamba2::addGroupNorm(step.graph, y, block.mixer.norm, gated, weights_.layout.rmsEpsilon,
                            mamba2Shape(geometry_), step.rows);
  addProjection(step, block.out, gated, std::move(output), std::move(input));
}

// A sequence's rows of layer `layer` in runs that end at each state it
// captures (ops::Mamba2::addPrefillRun): run k carries the state from the
// previous run's (the sequence's state in for the first) through its rows into
// the capture's views, the last one into the sequence's state out, which a
// state cached at the rows' end copies (exact: the state itself). A run's
// prepared inputs live in the gated rows, which the grouped norm writes after
// the scan. SPLASH_MAMBA2_PREFILL=slices runs the verify-block slices instead
// (addPrefillMambaSlices), SPLASH_MAMBA2_SCAN_ROWS the state rows of a scan
// threadgroup.
void NemotronHTarget::addPrefillMamba(PrefillStep &step, const NemotronMambaWeights &block, uint32_t layer,
                                      const QwenTargetPrefillSequence &sequence, const metal::MetalBuffer &packed,
                                      const metal::MetalBuffer &y, const metal::MetalBuffer &gated) const {
  static const bool slices = [] {
    const char *value = std::getenv("SPLASH_MAMBA2_PREFILL");
    return value && std::string_view(value) == "slices";
  }();
  static const uint32_t scanRows = [] {
    const char *value = std::getenv("SPLASH_MAMBA2_SCAN_ROWS");
    if (!value) return 64u;
    for (const uint32_t rows : {8u, 16u, 32u, 64u})
      if (std::string_view(value) == std::to_string(rows)) return rows;
    throw std::invalid_argument("SPLASH_MAMBA2_SCAN_ROWS must be 8, 16, 32 or 64");
  }();
  if (slices) return addPrefillMambaSlices(step, block, layer, sequence, packed, y);
  const NemotronHLayout &layout = weights_.layout;
  const ops::Mamba2Shape shape = mamba2Shape(geometry_);
  const uint64_t inputRowBytes = ops::Mamba2::prefillInputBytes(shape, 1);
  if (inputRowBytes > gatedRowBytes(geometry_))
    throw std::invalid_argument("Nemotron-H prefill inputs do not fit the gated rows");
  uint32_t begin = 0;
  metal::MetalBuffer convolution = sequence.convolutionIn[layer], recurrent = sequence.recurrentIn[layer];
  for (size_t k = 0; k <= sequence.stateCaptures.size(); ++k) {
    const QwenTargetStateCapture *capture = k < sequence.stateCaptures.size() ? &sequence.stateCaptures[k] : nullptr;
    const uint32_t end = capture ? capture->row : sequence.rows;
    if (end <= begin || end > sequence.rows)
      throw std::invalid_argument("Nemotron-H prefill state captures out of order");
    const metal::MetalBuffer convolutionOut = capture ? capture->convolution[layer] : sequence.convolutionOut[layer];
    const metal::MetalBuffer recurrentOut = capture ? capture->recurrent[layer] : sequence.recurrentOut[layer];
    const uint32_t row = sequence.rowBegin + begin, rows = end - begin;
    ops::Mamba2::addPrefillRun(step.graph, rowsOf<uint16_t>(packed, row, rows, layout.mambaInProjectionRows),
                               block.mixer, {convolution, recurrent, convolutionOut, recurrentOut},
                               backend_.view(gated, row * inputRowBytes, rows * inputRowBytes),
                               rowsOf<float>(y, row, rows, layout.mambaInnerSize), rows, shape, scanRows);
    convolution = convolutionOut, recurrent = recurrentOut;
    begin = end;
  }
  if (!sequence.endCodes.empty()) {
    const uint64_t bytes = uint64_t{shape.innerSize()} * shape.stateDimension * 4;
    ops::StateCodec::addCopy(step.graph, recurrent, sequence.endCodes[layer],
                             {1, shape.innerSize(), shape.stateDimension, bytes, bytes, ops::GdnStateFormat::Float32});
  }
}

// The verify-block slices (SPLASH_MAMBA2_PREFILL=slices): a sequence's rows of layer `layer`, in slices of up to a verify block's
// rows that end at each state it captures: slice k writes the state before
// its rows (after slice k - 1's, which it folds from the tape) into the next
// cell, a capture's views when its first row is the capture's, else the
// one-layer cell it does not read; a last dispatch folds the last slice into
// the sequence's state out, and again into the codes of a state cached at
// the rows' end (exact: the state itself). A slice runs a verify block's rows
// from its first, so the rows past it (the next slice's, which it writes
// again, or the scratch's past the chunk) are computed and dropped.
// ponytail: a verify block's rows a dispatch and a 2K-row scratch (~230 MB);
// a chunked scan kernel when prefill speed or memory matters.
void NemotronHTarget::addPrefillMambaSlices(PrefillStep &step, const NemotronMambaWeights &block, uint32_t layer,
                                            const QwenTargetPrefillSequence &sequence,
                                            const metal::MetalBuffer &packed, const metal::MetalBuffer &y) const {
  const PrefillStates &s = prefillStates_;
  const NemotronHLayout &layout = weights_.layout;
  std::vector<uint32_t> boundaries{0};
  for (const QwenTargetStateCapture &capture : sequence.stateCaptures) {
    if (capture.row <= boundaries.back() || capture.row >= sequence.rows)
      throw std::invalid_argument("Nemotron-H prefill state captures out of order");
    boundaries.push_back(capture.row);
  }
  boundaries.push_back(sequence.rows);
  struct Slice final {
    uint32_t begin, rows;
    const QwenTargetStateCapture *capture;  // whose state the slice writes
  };
  std::vector<Slice> slices;
  for (size_t b = 0; b + 1 < boundaries.size(); ++b)
    for (uint32_t row = boundaries[b]; row < boundaries[b + 1]; row += kVerifyRows)
      slices.push_back({row, std::min(kVerifyRows, boundaries[b + 1] - row),
                        row == boundaries[b] && b ? &sequence.stateCaptures[b - 1] : nullptr});
  const uint64_t tapeBytes = mamba2TapeLayerBytes(geometry_);
  metal::MetalBuffer convolution = sequence.convolutionIn[layer], recurrent = sequence.recurrentIn[layer];
  // The one-layer cell the state is in, 2 for none of them.
  uint32_t cell = 2;
  const auto run = [&](size_t k, uint32_t row, metal::MetalBuffer convolutionOut, metal::MetalBuffer recurrentOut) {
    ops::Mamba2::addPrefillStep(step.graph, rowsOf<uint16_t>(packed, row, kVerifyRows, layout.mambaInProjectionRows),
                                block.mixer, {convolution, recurrent, convolutionOut, recurrentOut}, s.tape,
                                (k + 1) % 2 * tapeBytes, k % 2 * tapeBytes, k ? slices[k - 1].rows : 0,
                                rowsOf<float>(y, row, kVerifyRows, layout.mambaInnerSize), mamba2Shape(geometry_));
  };
  for (size_t k = 0; k <= slices.size(); ++k) {
    const bool fold = k == slices.size();
    // The fold runs past the sequence's rows, whose outputs it drops.
    const uint32_t row = sequence.rowBegin + (fold ? sequence.rows : slices[k].begin);
    metal::MetalBuffer convolutionOut, recurrentOut;
    if (fold) {
      convolutionOut = sequence.convolutionOut[layer], recurrentOut = sequence.recurrentOut[layer];
      // The cached state's, its convolution rows the sequence's (above), into
      // a cell the fold does not read.
      if (!sequence.endCodes.empty()) run(k, row, s.convolution[cell == 0 ? 1 : 0], sequence.endCodes[layer]);
    } else if (const QwenTargetStateCapture *capture = slices[k].capture) {
      convolutionOut = capture->convolution[layer], recurrentOut = capture->recurrent[layer];
    } else {
      // The cell this slice does not read.
      cell = cell == 0 ? 1 : 0;
      convolutionOut = s.convolution[cell], recurrentOut = s.recurrent[cell];
    }
    run(k, row, convolutionOut, recurrentOut);
    if (fold || slices[k].capture) cell = 2;
    convolution = convolutionOut, recurrent = recurrentOut;
  }
}

void NemotronHTarget::addBlock(PrefillStep &step, const QwenAttentionWeights &block, metal::MetalBuffer input,
                               metal::MetalBuffer output) const {
  addPrefillMixer(step, block, {}, {std::move(output), std::move(input)});
}

// The router reads the normalized rows, the routed experts run in the latent
// of the block's down projection (ops::MoE, addPrefillExperts), and the shared
// expert reads the normalized rows: output = input + shared + latent up of the
// routed experts' sum. Without a latent the routed experts read the
// normalized rows and add their sum to input + shared into the output (the
// normalized and the mixer's output rows are a prefill group's chunk's own,
// targetGroupTensor). A decode step's lanes route their rows alone.
void NemotronHTarget::addBlock(PrefillStep &step, const NemotronMoeWeights &block, metal::MetalBuffer input,
                               metal::MetalBuffer output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Rows &r = rows(step);
  step.moe = operators_.moe(block.shape, geometry_.moeRouterFormat, step.rows,
                            step.decode ? ops::StepKind::Decode : ops::StepKind::Prefill);
  if (block.latentDown.outputSize) {
    addProjection(step, block.latentDown, b.normalized, latent(step));
    step.ffn = {.input = latent(step), .output = r.moeLatent, .scratch = b.moe, .routerInput = b.normalized};
  } else {
    step.ffn = {.input = b.normalized, .residual = b.gdnOutput, .output = std::move(output), .scratch = b.moe};
  }
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    step.ffn.lanes = d->step.lanes;
    step.ffn.laneRows = b.laneRows;
  }
  step.graph.pair(
      [&] { ops::MoE::addRouting(step.graph, step.ffn, block.experts, *step.moe); },
      [&] {
        addProjection(step, block.sharedUp, b.normalized, r.sharedMid);
        ops::MoE::addReluSquared(step.graph, r.sharedMid, uint64_t{step.rows} * block.sharedUp.outputSize);
        addProjection(step, block.sharedDown, r.sharedMid, b.gdnOutput, std::move(input));
      });
}

void NemotronHTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                   metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                   ops::LinearScratch scratch) const {
  addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden), std::move(logits), rows,
                    scratch);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const NemotronHLayout &, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t) {
  return NemotronHTarget::scratchBytes(geometry, prefillChunks);
}

} // namespace splash::model
