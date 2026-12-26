#include "DFlashDraft.hpp"
#include "Checked.hpp"
#include "DraftCheckpoint.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/LiLiCorr.h"
#include "ops/DSparkMarkov.hpp"
#include "ops/Embedding.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

void requireLayout(const DFlashDraftLayout &layout) {
  if (!layout.layers || !layout.hiddenSize || !layout.vocabularySize ||
      !layout.dynamicSize || !layout.qkvSize || !layout.attentionSize ||
      !layout.intermediateSize || !layout.attentionHeadDimension ||
      !(layout.rotaryTheta > 0.0F) || !(layout.rmsEpsilon > 0.0) ||
      !layout.targetLayerCount || !layout.selectorRank ||
      !layout.kvHeads) {
    throw WeightStoreError("DFlash draft layout contains a zero dimension");
  }
  if (layout.selectorRank != SPLASH_DRAFT_SELECTOR_RANK) {
    throw WeightStoreError("draft selector kernels are compiled for rank " +
                           std::to_string(SPLASH_DRAFT_SELECTOR_RANK));
  }
  // A Markov selector's draft is a Qwen3 DSpark's, the one without
  // convolutions; its rank feeds the float projection, eight columns a tile.
  if (layout.markov() != !layout.convolutions ||
      (layout.markov() && (!layout.markovRank || layout.markovRank % 8 || layout.maskToken >= layout.vocabularySize)))
    throw WeightStoreError("invalid DSpark Markov draft layout");
}

// The key and value rows of each layer's fused QKV projection, a view of its
// rows (ops::Projection::rows) without a copy.
std::vector<ops::Projection> contextKvRows(const metal::MetalBackend &backend,
                                           const DFlashDraftWeights &weights) {
  const DFlashDraftLayout &layout = weights.layout;
  std::vector<ops::Projection> result;
  result.reserve(weights.layers.size());
  for (const DFlashDraftLayerWeights &layer : weights.layers)
    result.push_back(layer.qkvProjection.rows(backend, {{layout.attentionSize, layout.contextKvSize()}}));
  return result;
}

} // namespace

DFlashDraftLayout draftLayout(uint32_t hiddenSize, uint32_t vocabularySize, uint32_t layers,
                              uint32_t intermediateSize, float rotaryTheta, std::span<const uint32_t> targetLayers,
                              DraftAttentionHeads heads, double rmsEpsilon) {
  constexpr uint32_t most = ExecutionLimits::maximumDraftTargetLayers;
  if (targetLayers.empty() || targetLayers.size() > most ||
      std::ranges::adjacent_find(targetLayers, std::ranges::greater_equal{}) != targetLayers.end())
    throw std::invalid_argument("a DFlash2 draft reads 1 to " + std::to_string(most) +
                                " target layers, ascending");
  if (!layers) throw std::invalid_argument("a DFlash2 draft has at least one layer");
  // BF16 projections load in groups of 64. DraftCheckpoint checks packed
  // projections against the wider Q4_K block when it plans their images.
  if (!intermediateSize || intermediateSize % 64)
    throw std::invalid_argument("a DFlash2 draft's intermediate size is a positive multiple of 64");
  if (!(rotaryTheta > 0)) throw std::invalid_argument("a DFlash2 draft's rotary theta is positive");
  if (!draft_heads_compiled(heads.query, heads.kv)) {
    std::vector<std::string> pairs;
#define SPLASH_DRAFT_HEADS_NAME(q, kv, suffix, kv_suffix) pairs.push_back(std::to_string(q) + " over " + std::to_string(kv));
    SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_HEADS_NAME)
#undef SPLASH_DRAFT_HEADS_NAME
    std::string compiled = pairs.front();
    for (size_t i = 1; i < pairs.size(); ++i) compiled += (i + 1 == pairs.size() ? " and " : ", ") + pairs[i];
    throw std::invalid_argument("a DFlash2 draft's attention has " + std::to_string(heads.query) + " query heads over " +
                                std::to_string(heads.kv) + " KV heads; the draft kernels are built for " + compiled);
  }
  DFlashDraftLayout layout{.layers = layers,
                           .hiddenSize = hiddenSize,
                           .vocabularySize = vocabularySize,
                           .dynamicSize = draft_dynamic_width(hiddenSize),
                           .qkvSize = draft_qkv_width(heads.query, heads.kv),
                           .attentionSize = draft_attention_width(heads.query),
                           .intermediateSize = intermediateSize,
                           .attentionHeadDimension = SPLASH_DRAFT_HEAD_DIMENSION,
                           .rotaryTheta = rotaryTheta,
                           .selectorRank = SPLASH_DRAFT_SELECTOR_RANK,
                           .kvHeads = heads.kv,
                           .causalAttention = heads.causal,
                           .rmsEpsilon = rmsEpsilon,
                           .targetLayerCount = static_cast<uint32_t>(targetLayers.size())};
  std::ranges::copy(targetLayers, layout.targetLayers.begin());
  requireLayout(layout);
  return layout;
}

DFlashDraftRing::DFlashDraftRing(
    metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
    DraftStateLayout layout, std::string_view label)
    : tracker_(std::move(tracker)), layers_(layout.layers) {
  if (!tracker_)
    throw std::invalid_argument("draft state allocation tracker is empty");
  if (!layout.ringBytes()) return; // No draft: an empty ring.
  const uint64_t before = backend.memoryStats().allocatedBytes;
  const metal::MetalBuffer base = backend.allocateBuffer(
      layout.ringBytes(), metal::BufferStorage::Shared, label);
  uint64_t cursor = 0;
  for (DFlashDraftRingLayer &layer : layers_) {
    layer.keys = backend.view(base, cursor, layout.tensorBytes());
    cursor += layout.tensorBytes();
    layer.values = backend.view(base, cursor, layout.tensorBytes());
    cursor += layout.tensorBytes();
  }
  if (layout.anchorBytes()) {
    layers_.front().anchor = backend.view(base, cursor, layout.anchorBytes());
    cursor += layout.anchorBytes();
  }
  if (cursor != layout.ringBytes())
    throw std::logic_error("draft ring accounting mismatch");
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  if (actualAllocatedBytes_ < layout.ringBytes())
    throw std::logic_error("draft ring allocation is below declared bytes");
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashDraftRing::~DFlashDraftRing() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashContextWindow::DFlashContextWindow(
    metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
    DraftStateLayout layout, std::string_view label)
    : tracker_(std::move(tracker)) {
  if (!tracker_)
    throw std::invalid_argument("draft state allocation tracker is empty");
  if (!layout.windowBytes()) return; // No draft: no window.
  const uint64_t before = backend.memoryStats().allocatedBytes;
  buffer_ = backend.allocateBuffer(layout.windowBytes(), metal::BufferStorage::Shared, label);
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  if (actualAllocatedBytes_ < layout.windowBytes())
    throw std::logic_error("context window allocation is below declared bytes");
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashContextWindow::~DFlashContextWindow() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashDraft::DFlashDraft(const DFlashDraftWeights &weights,
                         metal::MetalBackend &backend,
                         const ops::ExecutionPlans &operators,
                         const ops::Projection &head, ops::DraftVocabulary subset,
                         ops::LogitFinishValues finish, ops::StopTokens stopTokens,
                         ops::DraftVocabulary narrowSubset, uint32_t lanes)
    : weights_(weights), backend_(backend), operators_(operators),
      selector_(finish.tokens, stopTokens), finish_(finish), lanes_(lanes),
      contextKvProjections_(contextKvRows(backend, weights)) {
  if (head.outputSize != weights.layout.vocabularySize)
    throw std::invalid_argument("a draft's head is its vocabulary's");
  if (!finish.tokens || finish.tokens > head.outputSize || !(finish.softcap >= 0.0F) ||
      (finish.tokens != head.outputSize &&
       (subset != ops::DraftVocabulary{} || narrowSubset != ops::DraftVocabulary{})))
    throw std::invalid_argument("a draft's head finish holds its tokens, a padded head's over its whole vocabulary");
  constexpr ops::DraftVocabulary whole{};
  // The fork's LiLiCorr selector proposes from the whole vocabulary alone, in
  // one block of every lane in its own place (DraftSelector's runs).
  if (weights.lilicorr) {
    if (subset != whole || narrowSubset != whole)
      throw std::invalid_argument("a LiLiCorr draft proposes from its whole vocabulary");
    allocateLiLiCorr();
  }
  // A Markov selector's chain reads each lane's rows in its own place, of
  // the whole vocabulary (its bias's columns).
  if (weights.layout.markov()) {
    if (subset != whole || narrowSubset != whole)
      throw std::invalid_argument("a DSpark Markov draft proposes from its whole vocabulary");
    allocateMarkov();
  }
  if (narrowSubset != whole && (subset == whole || narrowSubset.leading > subset.leading ||
                                narrowSubset.trailing < subset.trailing))
    throw std::invalid_argument("a draft's narrower subset is a part of its subset");
  if (subset == whole) {
    vocabularies_.push_back({whole, whole.rows(finish.tokens), head});
    return;
  }
  // Each vocabulary's head is planned as the subset's, which refuses one of
  // more rows (Projection::plannedAs): the narrower subset's and the rows the
  // subset adds are a part of it (above), and the rows the whole vocabulary
  // adds are fewer where the subset holds more than half of the vocabulary,
  // as a Qwen draft's does (99,712 rows past its 148,608).
  for (const ops::DraftVocabulary tokens : {narrowSubset, subset, whole}) {
    if (tokens == whole && vocabularies_.empty()) continue;
    const std::array<ops::Projection::RowRange, 2> added =
        vocabularies_.empty() ? tokens.rows(head.outputSize) : tokens.rowsPast(vocabularies_.back().tokens);
    vocabularies_.push_back(
        {tokens, added, head.rows(backend, {added[0], added[1]}).plannedAs(subset.columns(head.outputSize))});
  }
}

bool DFlashDraft::proposesFrom(ops::DraftVocabulary vocabulary, std::span<const uint32_t> tokens, uint32_t anchor) {
  const auto holds = [&](uint32_t token) { return vocabulary.holds(token); };
  return holds(anchor) &&
         std::ranges::all_of(tokens.last(std::min<size_t>(tokens.size(), kVocabularyWindow - 1)), holds);
}

DFlashDraftStep DFlashDraft::step(std::span<const uint32_t> cacheLengths,
                                  std::span<const std::span<const uint32_t>> tokens,
                                  std::span<const ops::DraftTreeLane> lanes) const {
  DFlashDraftStep step{.cacheLengths = cacheLengths, .lanes = lanes};
  if (cacheLengths.size() != lanes.size() || tokens.size() != lanes.size() || lanes.size() > step.order.size())
    throw std::invalid_argument("a draft step's lanes, a batch's at most, each have a cache length, tokens and a tree");
  // The last of the vocabularies, the whole one, holds every token.
  std::array<size_t, ExecutionLimits::maximumBatchWidth> narrowest{};
  for (size_t lane = 0; lane < lanes.size(); ++lane)
    while (!proposesFrom(vocabularies_[narrowest[lane]].tokens, tokens[lane], lanes[lane].anchor)) ++narrowest[lane];
  uint32_t place = 0;
  for (size_t vocabulary = vocabularies_.size(); vocabulary-- > 0;) {
    for (size_t lane = 0; lane < lanes.size(); ++lane)
      if (narrowest[lane] == vocabulary) step.order[place++] = static_cast<uint8_t>(lane);
    step.holding[vocabulary] = place;
  }
  return step;
}

ops::DraftLogits DFlashDraft::logits(const DFlashDraftStep &step) const {
  ops::DraftLogits result;
  for (size_t place = 0; place < step.lanes.size(); ++place) result.places[step.order[place]] = static_cast<uint8_t>(place);
  uint64_t first = 0;
  for (size_t index = 0; index < vocabularies_.size() && step.holding[index]; ++index) {
    const Vocabulary &vocabulary = vocabularies_[index];
    result.add(vocabulary.added, vocabulary.head.outputSize, step.holding[index], first);
    first += logitFloats(step, index);
  }
  return result;
}

uint64_t DFlashDraft::logitFloats(const DFlashDraftStep &step, size_t index) const {
  const ops::Projection &head = vocabularies_[index].head;
  const uint32_t rows = step.holding[index] * ExecutionLimits::draftProposalTokens;
  return uint64_t{operators_.decodeLinear().headStorageRows(rows, head.shape())} * head.outputSize;
}

void DFlashDraft::addSelection(metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
                               const DFlashDraftStep &step, const metal::MetalBuffer &finalHidden,
                               const ops::EmbeddingWeights *tokenEmbedding,
                               std::span<const metal::MetalBuffer> anchorRows) const {
  switch (weights_.layout.selector) {
  case DraftSelectorKind::Codebooks:
    selector_.add(graph, buffers, {weights_.predecessorCodebook, weights_.successorCodebook}, logits(step),
                  step.lanes, operators_.draftSelectorShards(static_cast<uint32_t>(step.lanes.size())),
                  finish_.softcap);
    return;
  case DraftSelectorKind::Markov: {
    // Each lane's chain from its anchor over its proposal rows (the head's
    // draftProposalTokens a lane), then its tree of the chain (dspark_tree).
    const auto count = static_cast<uint32_t>(step.lanes.size());
    if (!count || count > lanes_ || step.holding[0] != count ||
        vocabularies_.front().head.outputSize != weights_.layout.vocabularySize ||
        !std::ranges::equal(std::span(step.order).first(count), std::views::iota(uint8_t{0}, uint8_t(count))))
      throw std::invalid_argument("invalid DSpark Markov selection batch");
    const MarkovScratch &s = *markov_;
    const DFlashDraftLayout &layout = weights_.layout;
    DSparkTreeParams trees{.lanes = count, .block = ExecutionLimits::draftProposalTokens};
    auto *previous = static_cast<uint32_t *>(s.previous.contents());
    for (uint32_t lane = 0; lane < count; ++lane) {
      const ops::DraftTreeLane &tree = step.lanes[lane];
      previous[lane] = tree.anchor;
      trees.anchor[lane] = tree.anchor;
      trees.depth[lane] = tree.depth;
      trees.chain[lane] = tree.children ? 0 : tree.chain;
      trees.slope[lane] = tree.calibration.slope;
      std::ranges::copy(tree.calibration.intercepts, trees.intercept[lane]);
    }
    const DSparkStepParams params{.lanes = count,
                                  .vocabulary = layout.vocabularySize,
                                  .hidden = layout.hiddenSize,
                                  .rank = layout.markovRank,
                                  .block = ExecutionLimits::draftProposalTokens,
                                  .position = 0,
                                  .lane_rows = ExecutionLimits::draftProposalTokens};
    const metal::MetalBuffer markov = backend_.view(s.markov, 0, uint64_t{count} * layout.markovRank * kBFloat16Bytes);
    const ops::DSparkStepBuffers chain{.logits = buffers.logits, .bias = s.bias, .markov = markov,
                                       .proposedTokens = s.proposals, .confidence = s.confidence,
                                       .previous = s.previous};
    ops::DSparkMarkov::addChain(graph, {s.previous, markov, s.bias},
                                {weights_.markovEmbedding, weights_.markovProjection}, params,
                                [&](const DSparkStepParams &at) { ops::DSparkMarkov::addArgmaxStep(graph, chain, at); });
    ops::DSparkMarkov::addTrees(graph,
                                {s.proposals, s.confidence, buffers.chainTokens, buffers.chainRates, buffers.treeTokens,
                                 buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.treeDraws,
                                 buffers.treeCaps},
                                trees);
    return;
  }
  case DraftSelectorKind::LiLiCorr:
    if (!tokenEmbedding) throw std::invalid_argument("a LiLiCorr draft's selection reads the target's token table");
    ops::LiLiCorr::add(graph, operators_.draftDecodeLinear(), selector_, buffers, *weights_.lilicorr, *lilicorr_,
                       {finalHidden, *tokenEmbedding, anchorRows}, logits(step), step.lanes,
                       weights_.layout.hiddenSize,
                       operators_.draftSelectorShards(static_cast<uint32_t>(step.lanes.size())));
    return;
  }
}

void DFlashDraft::addContextPrefill(
    metal::CommandGraph &graph, DFlashPrefillBuffers buffers, uint32_t rows,
    std::span<const DFlashPrefillSpan> spans,
    std::span<const DFlashWindowCapture> windowCaptures) const {
  if (!rows || rows > ExecutionLimits::prefillTokenBudget || spans.empty())
    throw std::invalid_argument("invalid draft context prefill");
  const DFlashDraftLayout &layout = weights_.layout;
  for (const DFlashPrefillSpan &span : spans) {
    if (span.ring.size() != layout.layers)
      throw std::invalid_argument("draft prefill ring layer mismatch");
  }
  operators_.draftLinear().addProjection(graph, buffers.capturedTargetHidden, weights_.contextProjection,
                                         buffers.projected, rows, buffers.linearScratch);
  ops::Normalization::addRms(graph, buffers.projected, weights_.hiddenNorm, buffers.hidden, layout.hiddenSize,
                             rows);
  const uint64_t rowBytes = uint64_t{layout.hiddenSize} * sizeof(uint16_t);
  const auto store = [&](uint32_t compactRow, uint32_t count, uint32_t startPosition,
                         const metal::MetalBuffer &window) {
    ops::DraftAttention::addWindowStore(graph,
                                        backend_.view(buffers.hidden, compactRow * rowBytes, count * rowBytes),
                                        window, count, startPosition, layout.hiddenSize);
  };
  for (const DFlashPrefillSpan &span : spans) {
    store(span.compactRow, span.rows, span.startPosition, span.window);
    if (weights_.lilicorr)
      ops::LiLiCorr::addStoreAnchor(graph, buffers.hidden, span.compactRow + span.rows - 1,
                                    span.ring.front().anchor, layout.hiddenSize);
  }
  // Only the window: a cached state keeps no rings.
  for (const DFlashWindowCapture &capture : windowCaptures)
    store(capture.compactRow, capture.rows, capture.startPosition, capture.window);
  addContextKv(graph, buffers, rows, spans);
}

void DFlashDraft::addContextRebuild(metal::CommandGraph &graph,
                                    DFlashPrefillBuffers buffers,
                                    const metal::MetalBuffer &window,
                                    std::span<const DFlashDraftRingLayer> ring,
                                    uint32_t rows, uint32_t startPosition) const {
  static_assert(ExecutionLimits::draftContextTokens <= ExecutionLimits::prefillTokenBudget,
                "a whole draft window passes through buffers of one prefill chunk's rows");
  const DFlashDraftLayout &layout = weights_.layout;
  if (!rows || rows > ExecutionLimits::draftContextTokens || ring.size() != layout.layers)
    throw std::invalid_argument("invalid draft context rebuild");
  ops::DraftAttention::addWindowLoad(graph, window, buffers.hidden, rows, startPosition,
                                     layout.hiddenSize);
  if (weights_.lilicorr)
    ops::LiLiCorr::addStoreAnchor(graph, buffers.hidden, rows - 1, ring.front().anchor, layout.hiddenSize);
  const DFlashPrefillSpan span{0, rows, startPosition, ring, window};
  addContextKv(graph, buffers, rows, {&span, 1});
}

void DFlashDraft::addContextKv(metal::CommandGraph &graph,
                               const DFlashPrefillBuffers &buffers, uint32_t rows,
                               std::span<const DFlashPrefillSpan> spans) const {
  const DFlashDraftLayout &layout = weights_.layout;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    operators_.draftLinear().addProjection(graph, buffers.hidden, contextKvProjections_[layer], buffers.contextKv,
                                           rows, buffers.linearScratch);
    for (const DFlashPrefillSpan &span : spans) {
      const uint64_t kvOffset =
          uint64_t{span.compactRow} * layout.contextKvSize() * sizeof(uint16_t);
      const uint64_t ropeOffset =
          uint64_t{span.compactRow} * (layout.attentionHeadDimension / 2) * sizeof(float);
      ops::DraftAttention::addContextPrefill(
          graph,
          backend_.view(buffers.contextKv, kvOffset,
                        uint64_t{span.rows} * layout.contextKvSize() *
                            sizeof(uint16_t)),
          weights_.layers[layer].keyNorm,
          backend_.view(buffers.ropeCos, ropeOffset,
                        uint64_t{span.rows} * (layout.attentionHeadDimension / 2) * sizeof(float)),
          backend_.view(buffers.ropeSin, ropeOffset,
                        uint64_t{span.rows} * (layout.attentionHeadDimension / 2) * sizeof(float)),
          span.ring[layer].keys, span.ring[layer].values, span.rows,
          span.startPosition, layout.attentionShape());
    }
  }
}

void DFlashDraft::addLayers(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers, uint32_t lanes,
                            const metal::MetalBuffer &lengths) const {
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth || buffers.rings.size() != weights_.layout.layers)
    throw std::invalid_argument("invalid draft decode batch");
  const DFlashDraftLayout &layout = weights_.layout;
  const uint32_t rows = lanes * ExecutionLimits::draftQueryRows;
  const auto attentionPlan =
      operators_.draftAttention(layout.attentionShape(), lanes);
  const ops::Linear &linear = operators_.draftLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;

  // A sublayer: `input` through `norm` and its dynamic convolution's
  // prepare into buffers.convolved, `body` of that into buffers.projected,
  // and the convolution's residual of it over `input` into `output`. A
  // draft without convolutions runs `body` of the norm's rows into `output`,
  // its last projection adding `input` (body's residual).
  const auto sublayer = [&](const metal::MetalBuffer &input, const ops::NormWeights &norm,
                            const ops::Projection &dynamic, const metal::MetalBuffer &convolution,
                            const metal::MetalBuffer &output, const auto &body) {
    if (!layout.convolutions) {
      ops::Normalization::addRms(graph, input, norm, buffers.normalized, layout.hiddenSize, rows);
      body(buffers.normalized, output, input);
      return;
    }
    const ops::LinearPlan dynamicPlan = linear.plan(dynamic, rows);
    const ops::PreparedInput normalized = ops::Normalization::addRms(
        graph, input, norm, buffers.normalized, layout.hiddenSize, rows, scratch, dynamicPlan.input());
    linear.add(graph,
               {.input = buffers.normalized, .output = buffers.dynamic, .scratch = scratch, .prepared = normalized},
               dynamic, dynamicPlan);
    ops::DraftAttention::addConvolution(graph, {buffers.normalized, buffers.dynamic, convolution, input,
                                                buffers.convolved},
                                        attentionPlan, ops::DraftConvolutionStage::Prepare);
    body(buffers.convolved, buffers.projected, metal::MetalBuffer{});
    ops::DraftAttention::addConvolution(graph, {buffers.projected, buffers.dynamic, convolution, input, output},
                                        attentionPlan, ops::DraftConvolutionStage::Residual);
  };

  // A sublayer's last projection of `input` into `output`, adding
  // `residual` where there is one.
  const auto last = [&](const metal::MetalBuffer &input, const ops::Projection &projection,
                        const metal::MetalBuffer &output, const metal::MetalBuffer &residual) {
    linear.add(graph, {.input = input, .output = output, .residual = residual, .scratch = scratch}, projection,
               linear.plan(projection, rows, residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None));
  };
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const uint32_t current = layer & 1;
    const uint32_t next = current ^ 1;
    const DFlashDraftLayerWeights &weights = weights_.layers[layer];
    sublayer(buffers.hidden[current], weights.inputNorm, weights.attentionDynamic, weights.attentionConvolution,
             buffers.residual,
             [&](const metal::MetalBuffer &input, const metal::MetalBuffer &output, const metal::MetalBuffer &residual) {
               linear.add(graph, {.input = input, .output = buffers.proposalQkv, .scratch = scratch},
                          weights.qkvProjection, linear.plan(weights.qkvProjection, rows));
               ops::DraftAttention::addPrepare(graph,
                                               {buffers.proposalQkv, buffers.attention, weights.queryNorm,
                                                weights.keyNorm, buffers.ropeCos, buffers.ropeSin, buffers.queryKeys,
                                                buffers.queryValues},
                                               attentionPlan);
               const ops::DraftDecodeAttentionBuffers attention{buffers.attention, buffers.rings[layer],
                                                                buffers.queryKeys, buffers.queryValues,
                                                                weights.sinks};
               ops::DraftAttention::addDecode(graph, attention, lengths, attentionPlan);
               last(buffers.attention, weights.outputProjection, output, residual);
             });
    sublayer(buffers.residual, weights.postAttentionNorm, weights.mlpDynamic, weights.mlpConvolution,
             buffers.hidden[next],
             [&](const metal::MetalBuffer &input, const metal::MetalBuffer &output, const metal::MetalBuffer &residual) {
               linear.addGateUp(graph, {.gate = &weights.gateProjection, .up = &weights.upProjection},
                                {.normalized = input, .gateScratch = buffers.gateScratch,
                                 .intermediate = buffers.intermediate, .scratch = scratch},
                                rows);
               last(buffers.intermediate, weights.downProjection, output, residual);
             });
  }
}

void DFlashDraft::addHead(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers,
                          const DFlashDraftStep &step) const {
  const DFlashDraftLayout &layout = weights_.layout;
  const ops::Linear &linear = operators_.draftLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;
  // The lanes' proposal rows, packed in the step's order: a lane's first
  // query row is its anchor's, whose logits nothing reads, so the head
  // computes none. Lanes that follow each other in the batch are one copy;
  // where every other lane's vocabulary is another, 64 lanes' rows of the 27B
  // take a copy a lane and 0.41 ms in place of 0.10 (32-core M5 Max).
  constexpr uint32_t queryRows = ExecutionLimits::draftQueryRows, proposals = ExecutionLimits::draftProposalTokens;
  static_assert(queryRows == proposals + 1);
  const uint32_t lanes = static_cast<uint32_t>(step.lanes.size()), rows = lanes * proposals;
  for (uint32_t place = 0, run = 0; place < lanes; place += run) {
    for (run = 1; place + run < lanes && step.order[place + run] == step.order[place] + run;) ++run;
    ops::RowCopy::add(graph, buffers.hidden[layout.layers & 1],
                      {.row = step.order[place], .stride = queryRows * layout.hiddenSize, .column = layout.hiddenSize},
                      buffers.normalized, {.row = place, .stride = proposals * layout.hiddenSize}, run,
                      proposals * layout.hiddenSize);
  }
  // The final norm feeds the shared vocabulary head and the selector, which
  // reuses whatever table the head leaves when the layouts match. The head is
  // the target's weights, so it runs on the target's plans of a decode step,
  // as its storage and scratch are sized (draftStepLanes,
  // DecodeArena::linearScratchSize): only the draft's own projections keep
  // bf16 activations. It runs in one plan or in passes, as the target's
  // head does (ops::Linear::addHead), whose passes leave no table.
  const ops::Linear &target = operators_.decodeLinear();
  ops::PreparedInput prepared = ops::Normalization::addRms(
      graph, buffers.normalized, weights_.finalNorm, buffers.finalHidden, layout.hiddenSize, rows, scratch,
      target.headInput(vocabularies_.front().head, rows));
  // The logits are left as the head writes them: the selector reads only its
  // tokens' columns of a padded head's rows (the constructor holds such a
  // head to its whole vocabulary: a view of the head holds whole tiles of its
  // rows, QUANT_TILE_ROWS, which need not end at its tokens), and the softcap
  // waits for the selector's edges (addSelection). A LiLiCorr selector reads
  // the final hidden rows themselves (no selector projection), and only its
  // tokens' columns of the logits (DraftTokenRun).
  uint64_t first = 0;
  for (size_t index = 0; index < vocabularies_.size() && step.holding[index]; ++index) {
    const uint64_t floats = logitFloats(step, index);
    prepared = target.addHead(graph, backend_,
                              {.input = buffers.finalHidden,
                               .output = backend_.view(buffers.logits, first * sizeof(float), floats * sizeof(float)),
                               .scratch = scratch, .prepared = prepared},
                              vocabularies_[index].head, step.holding[index] * proposals);
    first += floats;
    // The selector's rows follow the first block, which holds every lane's:
    // no later block has more, so a table one prepares holds the next one's.
    if (!index && weights_.layout.codebooks())
      prepared = linear.add(graph,
                            {.input = buffers.finalHidden, .output = buffers.selectorHidden, .scratch = scratch,
                             .prepared = prepared},
                            weights_.selectorProjection, linear.plan(weights_.selectorProjection, rows));
  }
}

void DFlashDraft::addMaskRows(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t lanes) const {
  if (!weights_.maskEmbedding) return;
  ops::Embedding::addDraftMaskRows(graph, weights_.maskEmbedding, std::move(rows), weights_.layout.hiddenSize,
                                   lanes);
}

void DFlashDraft::addContextCommit(
    metal::CommandGraph &graph, DFlashContextBuffers buffers,
    std::span<const uint32_t> startPositions, const ops::StepRows &step) const {
  const uint32_t lanes = static_cast<uint32_t>(startPositions.size());
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth || step.lanes != lanes ||
      buffers.rings.size() != weights_.layout.layers || (!buffers.windows.empty() && buffers.windows.size() != lanes))
    throw std::invalid_argument("invalid draft context batch");
  ops::requireStepRows(step);
  const DFlashDraftLayout &layout = weights_.layout;
  // The context projections run over the step's rows, on the draft's plans
  // of a decode step.
  const uint32_t rows = step.rows;
  const ops::Linear &linear = operators_.draftDecodeLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;
  linear.add(graph, {.input = buffers.capturedTargetHidden, .output = buffers.projected, .scratch = scratch},
             weights_.contextProjection, linear.plan(weights_.contextProjection, rows));
  // Every layer's key and value projection reads the same normalized rows,
  // prepared for the first layer's plan.
  ops::LinearPlan kvPlan = linear.plan(contextKvProjections_[0], rows);
  ops::PreparedInput hidden = ops::Normalization::addRms(
      graph, buffers.projected, weights_.hiddenNorm, buffers.hidden, layout.hiddenSize, rows,
      scratch, kvPlan.input());
  // A lane holds at most the cap's rows and the step's: a one-lane step of
  // 9 to 15 rows takes the cap of 16.
  for (uint32_t lane = 0; lane < buffers.windows.size(); ++lane)
    ops::DraftAttention::addWindowCommit(
        graph, buffers.hidden, buffers.windows[lane],
        backend_.view(buffers.retainedRows, lane * sizeof(uint32_t), sizeof(uint32_t)),
        backend_.view(buffers.laneRows, lane * sizeof(ops::LaneRows), sizeof(ops::LaneRows)), rows,
        std::min(step.laneCap, rows), startPositions[lane], layout.hiddenSize);

  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const ops::Projection &projection = contextKvProjections_[layer];
    if (layer) kvPlan = linear.plan(projection, rows);
    hidden = linear.add(graph,
                        {.input = buffers.hidden, .output = buffers.contextKv, .scratch = scratch,
                         .prepared = hidden},
                        projection, kvPlan);
    ops::DraftAttention::addContextCommit(
        graph, buffers.contextKv, weights_.layers[layer].keyNorm, buffers.ropeCos,
        buffers.ropeSin, buffers.rings[layer], buffers.retainedRows, buffers.laneRows,
        startPositions, step, layout.attentionShape());
  }
  // A lane's anchor row is its last retained context row.
  if (weights_.lilicorr)
    for (uint32_t lane = 0; lane < lanes; ++lane)
      ops::LiLiCorr::addStoreAcceptedAnchor(graph, buffers.hidden, buffers.retainedRows, buffers.laneRows, lane,
                                            buffers.anchors[lane], layout.hiddenSize);
}

namespace {

// The linear scratch a LiLiCorr selector's projections share.
ops::LinearScratchSize liLiCorrLinear(const ops::LiLiCorrWeights &weights, const ops::ExecutionPlans &operators,
                                      uint32_t lanes) {
  ops::LinearScratchSize size;
  for (const ops::Projection *p : weights.projections())
    size.include(operators.draftDecodeLinear().scratchSize(p->shape(), ops::LiLiCorr::maximumRows(lanes)));
  return size;
}

// A Markov selector's scratch of `lanes` lanes (DFlashDraft::MarkovScratch's
// order).
std::array<uint64_t, 5> markovBytes(const DFlashDraftLayout &layout, uint32_t lanes) {
  const uint64_t places = uint64_t{lanes} * SPLASH_DRAFT_PROPOSAL_TOKENS;
  return {uint64_t{lanes} * sizeof(uint32_t), uint64_t{lanes} * layout.markovRank * kBFloat16Bytes,
          uint64_t{lanes} * layout.vocabularySize * sizeof(float), places * sizeof(uint32_t), places * sizeof(float)};
}

} // namespace

uint64_t DFlashDraft::selectorBytes(const DFlashDraftWeights &weights, const ops::ExecutionPlans &operators,
                                    uint32_t lanes) {
  if (weights.layout.markov()) {
    uint64_t bytes = 0;
    for (uint64_t size : markovBytes(weights.layout, lanes)) bytes += alignUp(size);
    return bytes;
  }
  if (!weights.lilicorr) return 0;
  uint64_t bytes = 0;
  for (uint64_t size : ops::LiLiCorr::scratchBytes(weights.layout.hiddenSize, lanes)) bytes += alignUp(size);
  const ops::LinearScratchSize linear = liLiCorrLinear(*weights.lilicorr, operators, lanes);
  for (uint64_t size : {linear.input, linear.sums, linear.partials, linear.counters, linear.rotated})
    bytes += alignUp(size);
  return bytes;
}

uint64_t DFlashDraft::allocatedSelectorBytes() const noexcept {
  if (markov_) {
    uint64_t bytes = 0;
    for (const metal::MetalBuffer *buffer :
         {&markov_->previous, &markov_->markov, &markov_->bias, &markov_->proposals, &markov_->confidence})
      bytes += buffer->allocatedBytes();
    return bytes;
  }
  if (!lilicorr_) return 0;
  const ops::LiLiCorrScratch &s = *lilicorr_;
  uint64_t bytes = 0;
  for (const metal::MetalBuffer *buffer :
       {&s.lse, &s.ids, &s.features, &s.featureDown, &s.embedded, &s.token, &s.pass, &s.x, &s.normalized, &s.wide,
        &s.attention, &s.projected, &s.mlp, &s.anchorInput, &s.anchorProjected, &s.anchorState, &s.anchorRows,
        &s.anchorOut, &s.outHead, &s.inHead, &s.linear.input, &s.linear.sums, &s.linear.partials,
        &s.linear.counters, &s.linear.rotated})
    bytes += buffer->allocatedBytes();
  return bytes;
}

void DFlashDraft::allocateLiLiCorr() {
  const std::vector<uint64_t> bytes = ops::LiLiCorr::scratchBytes(weights_.layout.hiddenSize, lanes_);
  std::vector<metal::MetalBuffer> views;
  for (uint64_t size : bytes)
    views.push_back(backend_.allocateBuffer(alignUp(size), metal::BufferStorage::Shared, "lilicorr-scratch"));
  const ops::LinearScratchSize size = liLiCorrLinear(*weights_.lilicorr, operators_, lanes_);
  const auto optional = [&](uint64_t bytes) {
    return bytes ? backend_.allocateBuffer(alignUp(bytes), metal::BufferStorage::Shared, "lilicorr-linear")
                 : metal::MetalBuffer{};
  };
  lilicorr_ = ops::LiLiCorrScratch{views[0],  views[1],  views[2],  views[3],  views[4],  views[5],  views[6],
                                   views[7],  views[8],  views[9],  views[10], views[11], views[12], views[13],
                                   views[14], views[15], views[16], views[17], views[18], views[19],
                                   {optional(size.input), optional(size.sums), optional(size.partials),
                                    optional(size.counters), optional(size.rotated)}};
  // The plan charges these whole pages (selectorBytes), which Metal must
  // allocate no more than.
  if (allocatedSelectorBytes() != selectorBytes(weights_, operators_, lanes_))
    throw std::logic_error("LiLiCorr's scratch is not the memory plan's");
}

void DFlashDraft::allocateMarkov() {
  const std::array<uint64_t, 5> bytes = markovBytes(weights_.layout, lanes_);
  std::array<metal::MetalBuffer, 5> views;
  for (size_t i = 0; i < bytes.size(); ++i)
    views[i] = backend_.allocateBuffer(alignUp(bytes[i]), metal::BufferStorage::Shared, "dspark-markov");
  markov_ = MarkovScratch{views[0], views[1], views[2], views[3], views[4]};
  if (allocatedSelectorBytes() != selectorBytes(weights_, operators_, lanes_))
    throw std::logic_error("the Markov selector's scratch is not the memory plan's");
}

// A LiLiCorr selector's sections of model.bin, in DraftCheckpoint.cpp's
// order.
static ops::LiLiCorrWeights readLiLiCorr(WeightFile &file, uint32_t hidden) {
  constexpr uint32_t width = SPLASH_LILICORR_HIDDEN;
  const auto table = [&](uint64_t values, std::string_view label) {
    return file.section(values * kBFloat16Bytes, label);
  };
  ops::LiLiCorrWeights w;
  const auto linear = [&](ops::Projection &projection, metal::MetalBuffer &bias, uint32_t rows, uint32_t columns,
                          std::string_view label) {
    projection = readBlockProjection(file, rows, columns, label);
    bias = table(rows, label);
  };
  linear(w.tokenProjection, w.tokenBias, width, hidden, "lilicorr-token");
  linear(w.passProjection, w.passBias, width, hidden, "lilicorr-pass");
  linear(w.contextProjection, w.contextBias, width, hidden, "lilicorr-context");
  w.featureNormWeight = table(SPLASH_LILICORR_FEATURES, "lilicorr-feature-norm");
  w.featureNormBias = table(SPLASH_LILICORR_FEATURES, "lilicorr-feature-norm-bias");
  w.featureUp = table(uint64_t{width} * SPLASH_LILICORR_FEATURES, "lilicorr-feature-up");
  w.featureUpBias = table(width, "lilicorr-feature-up-bias");
  linear(w.featureDown, w.featureDownBias, width, width, "lilicorr-feature-down");
  w.slotEmbedding = table(uint64_t{SPLASH_DRAFT_PROPOSAL_TOKENS} * width, "lilicorr-slot-embedding");
  w.rankEmbedding = table(uint64_t{SPLASH_LILICORR_CANDIDATES} * width, "lilicorr-rank-embedding");
  w.attentionBias = table(uint64_t{SPLASH_LILICORR_HEADS} * SPLASH_LILICORR_NODES * SPLASH_LILICORR_NODES,
                          "lilicorr-attention-bias");
  for (uint32_t i = 0; i < SPLASH_LILICORR_LAYERS; ++i) {
    ops::LiLiCorrLayerWeights layer;
    layer.attentionNorm = readNorm(file, width, false, "lilicorr-attention-norm", SPLASH_RMS_EPSILON);
    linear(layer.inProjection, layer.inBias, 3 * width, width, "lilicorr-in");
    linear(layer.outProjection, layer.outBias, width, width, "lilicorr-out");
    layer.mlpNorm = readNorm(file, width, false, "lilicorr-mlp-norm", SPLASH_RMS_EPSILON);
    linear(layer.upProjection, layer.upBias, SPLASH_LILICORR_MLP, width, "lilicorr-up");
    linear(layer.downProjection, layer.downBias, width, SPLASH_LILICORR_MLP, "lilicorr-down");
    w.layers.push_back(std::move(layer));
  }
  w.outputNorm = readNorm(file, width, false, "lilicorr-output-norm", SPLASH_RMS_EPSILON);
  w.anchorNorm = readNorm(file, width, false, "lilicorr-anchor-norm", SPLASH_RMS_EPSILON);
  linear(w.factorProjection, w.factorBias, width, 3 * width, "lilicorr-factor");
  linear(w.outHead, w.outHeadBias, width, width, "lilicorr-out-head");
  linear(w.inHead, w.inHeadBias, width, width, "lilicorr-in-head");
  linear(w.anchorOutHead, w.anchorOutHeadBias, width, width, "lilicorr-anchor-out-head");
  return w;
}

// Reads a draft's images in their section order: each layer, then model.bin.
DFlashDraftWeights loadDFlashDraftWeights(metal::MetalBackend &backend,
                                          DraftCheckpointLoader &files,
                                          DFlashDraftLayout layout) {
  requireLayout(layout);
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  DFlashDraftWeights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);
  const uint64_t convolutionBytes = checkedMultiply<WeightStoreError>(
      checkedMultiply<WeightStoreError>(SPLASH_DRAFT_CONVOLUTION_STAGES * SPLASH_DRAFT_CONVOLUTION_TAPS,
                                        layout.hiddenSize, "draft convolution elements"),
      kBFloat16Bytes, "draft convolution bytes");
  const uint64_t headNormBytes = checkedMultiply<WeightStoreError>(
      layout.attentionHeadDimension, kBFloat16Bytes,
      "draft head norm bytes");

  // A norm's bf16 weights, of the draft's epsilon.
  const auto norm = [&](WeightFile &file, std::string_view label) {
    return readNorm(file, layout.hiddenSize, false, label, layout.rmsEpsilon);
  };
  for (uint32_t layerIndex = 0; layerIndex < layout.layers; ++layerIndex) {
    WeightFile file = files.layer(layerIndex);
    DFlashDraftLayerWeights layer;
    layer.inputNorm = norm(file, "input-norm");
    if (layout.convolutions) {
      layer.attentionConvolution = file.section(convolutionBytes, "attention-convolution");
      layer.attentionDynamic = readBlockProjection(file, layout.dynamicSize, layout.hiddenSize, "attention-dynamic");
    }
    layer.qkvProjection = readBlockProjection(
        file, layout.qkvSize, layout.hiddenSize, "qkv");
    layer.queryNorm = file.section(headNormBytes, "query-norm");
    layer.keyNorm = file.section(headNormBytes, "key-norm");
    if (layout.attentionSinks)
      layer.sinks = file.section(uint64_t{layout.attentionSize / layout.attentionHeadDimension} * kBFloat16Bytes,
                                 "attention-sinks");
    layer.outputProjection = readBlockProjection(
        file, layout.hiddenSize, layout.attentionSize,
        "attention-output");
    layer.postAttentionNorm = norm(file, "post-attention-norm");
    if (layout.convolutions) {
      layer.mlpConvolution = file.section(convolutionBytes, "mlp-convolution");
      layer.mlpDynamic = readBlockProjection(file, layout.dynamicSize, layout.hiddenSize, "mlp-dynamic");
    }
    layer.gateProjection = readBlockProjection(
        file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
    layer.upProjection = readBlockProjection(
        file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
    layer.downProjection = readBlockProjection(
        file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
    file.finish();
    result.files.push_back(file.record());
    result.layers.push_back(std::move(layer));
  }

  {
    WeightFile file = files.model();
    result.contextProjection = readBlockProjection(
        file, layout.hiddenSize, layout.targetHiddenSize(),
        "context-projection");
    result.hiddenNorm = norm(file, "hidden-norm");
    result.finalNorm = norm(file, "final-norm");
    if (layout.codebooks()) {
      result.selectorProjection = readBlockProjection(
          file, layout.selectorRank, layout.hiddenSize, "selector");
      const uint64_t codebookBytes = checkedMultiply<WeightStoreError>(
          checkedMultiply<WeightStoreError>(layout.vocabularySize,
                                            layout.selectorRank,
                                            "draft codebook elements"),
          kBFloat16Bytes, "draft codebook bytes");
      result.predecessorCodebook =
          file.section(codebookBytes, "predecessor-codebook");
      result.successorCodebook =
          file.section(codebookBytes, "successor-codebook");
    }
    if (files.hasMaskEmbedding())
      result.maskEmbedding = file.section(uint64_t{layout.hiddenSize} * kBFloat16Bytes, "mask-embedding");
    if (layout.lilicorr()) result.lilicorr = readLiLiCorr(file, layout.hiddenSize);
    if (layout.markov()) {
      const uint64_t markovBytes = checkedMultiply<WeightStoreError>(
          checkedMultiply<WeightStoreError>(layout.vocabularySize, layout.markovRank, "draft Markov elements"),
          kBFloat16Bytes, "draft Markov bytes");
      result.markovEmbedding = ops::EmbeddingWeights(
          layout.vocabularySize, layout.markovRank,
          ops::StoredRows(file.section(markovBytes, "markov-embedding"), GGUF_FMT_BF16));
      const uint32_t format = layout.markovQ8_0 ? GGUF_FMT_Q80 : GGUF_FMT_BF16;
      const uint64_t projectionBytes = checkedMultiply<WeightStoreError>(
          layout.vocabularySize, ops::QuantizedSegment::rowBytes(format, layout.markovRank), "draft Markov bytes");
      result.markovProjection = ops::QuantizedSegment::rows(format, layout.vocabularySize, layout.markovRank,
                                                            file.section(projectionBytes, "markov-projection"));
    }
    file.finish();
    result.files.push_back(file.record());
  }

  result.actualAllocatedBytes = metal::allocationDelta(
      allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

} // namespace splash::model
