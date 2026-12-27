#pragma once

#include "Model.hpp"
#include "StateLayout.hpp"
#include "WeightStore.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/DraftAttention.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/LiLiCorr.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Linear.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <array>
#include <optional>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {

struct DFlashDraftRingLayer final {
  // K is [head][ring_position][dimension].
  metal::MetalBuffer keys;
  // V is [head][dimension][ring_position].
  metal::MetalBuffer values;
  // A LiLiCorr draft's anchor (DraftStateLayout::anchorBytes), on its first
  // layer only.
  metal::MetalBuffer anchor;
};

// One allocation of a lane's or a cached state, which `tracker` counts while it lives.
class StateAllocation final {
public:
  StateAllocation(metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker, uint64_t bytes,
                  std::string_view label)
      : tracker_(std::move(tracker)),
        // The fork's models without a draft hold zero-byte rings and windows: no buffer.
        buffer_(bytes ? backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label) : metal::MetalBuffer{}) {
    tracker_->bytes.fetch_add(buffer_.allocatedBytes(), std::memory_order_relaxed);
  }
  ~StateAllocation() { tracker_->bytes.fetch_sub(buffer_.allocatedBytes(), std::memory_order_relaxed); }
  StateAllocation(const StateAllocation &) = delete;
  StateAllocation &operator=(const StateAllocation &) = delete;

  [[nodiscard]] const metal::MetalBuffer &buffer() const noexcept { return buffer_; }

private:
  std::shared_ptr<StateAllocationTracker> tracker_;
  metal::MetalBuffer buffer_;
};

// The drafts a model decodes with: DFlash2 drafts, and DeepSeek-V4.1-Flash's
// own block drafter DSpark (model/DSpark.hpp).
enum class DraftKind : uint8_t { DFlash2, DSpark };

// How a DFlash2 draft chooses its proposals from its rows' logits: by its
// candidate selector's codebooks, by a LiLiCorr network over each
// position's eight best candidates (LiLiCorrWeights, Bolt's), or by a DSpark
// Markov head's greedy chain (DFlashMarkovWeights, NVIDIA's Lightning
// DSpark: ops::DSparkMarkov), each position's argmax of its logits and the
// bias of the token before it.
enum class DraftSelectorKind : uint8_t { Codebooks, LiLiCorr, Markov };

// A lane's draft rings: every draft layer's keys and values of the last SPLASH_DRAFT_SLIDING_WINDOW positions.
class DFlashDraftRing final {
public:
  DFlashDraftRing(metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
                  DraftStateLayout layout, std::string_view label);

  [[nodiscard]] const std::vector<DFlashDraftRingLayer> &layers() const noexcept {
    return layers_;
  }

private:
  StateAllocation base_;
  std::vector<DFlashDraftRingLayer> layers_;
};

// The dimensions of a DFlash2 draft, from its checkpoint's config.json. A DSpark's (dsparkDraftLayout) states
// what the runtime sizes it by alone: its layers, the target's widths and vocabulary, its latent as its one KV
// head, the target layers it reads, its rotary base and its block; its DFlash2 sizes are zero.
struct DFlashDraftLayout final {
  DraftKind kind = DraftKind::DFlash2;
  uint32_t layers = 0;
  uint32_t hiddenSize = 0;
  uint32_t vocabularySize = 0;
  uint32_t dynamicSize = 0;
  uint32_t qkvSize = 0;
  uint32_t attentionSize = 0;
  uint32_t intermediateSize = 0;
  uint32_t attentionHeadDimension = 0;
  float rotaryTheta = 0.0F;
  uint32_t selectorRank = 0;
  uint32_t kvHeads = 0;
  // The positions a query row sees (sliding_window): the ring's window, or
  // 1024 for a LiLiCorr draft, whose attention also has a sink logit per
  // query head (attention_sink_bias).
  uint32_t slidingWindow = SPLASH_DRAFT_SLIDING_WINDOW;
  bool attentionSinks = false;
  DraftSelectorKind selector = DraftSelectorKind::Codebooks;
  // Whether a block row attends only the block rows up to its own
  // (is_causal), as Qwen4-35B-A3B's drafts were trained, or all of them, as
  // the other families' drafts were.
  bool causalAttention = false;
  // Whether its layers run a dynamic convolution before and after their
  // attention and MLP (DFlash2's); a Qwen3 DSpark's layers add their
  // sublayers' outputs to their inputs alone.
  bool convolutions = true;
  // A Markov selector's rank (DSparkMarkovHead), 0 for another's, and its
  // mask token, whose row of its token table is its mask embedding.
  uint32_t markovRank = 0;
  uint32_t maskToken = 0;
  // Whether its Markov head's projection (markov_w2) loads as the Q8_0 rows
  // of its BF16 ones (SPLASH_DSPARK_MARKOV_Q8=1): 53% of the bytes its seven
  // projections a cycle read, which bound them.
  bool markovQ8_0 = false;
  // Muse Glimmer's packed INT4 assistant stores the context, attention
  // and MLP projections as fractional_q4. Its convolutions and selector
  // keep their BF16 sources.
  bool fractionalQ4 = false;
  // The epsilon of its RMS norms, its target's draft epsilon
  // (QwenTargetDimensions::draftEpsilon) or, where its target lets it choose
  // (draftChoosesEpsilon), its config's: its layers' and its final norms',
  // which its weights carry to their kernels (ops::NormWeights::epsilon), and
  // its attention's q and k norms', which its attention's shape carries
  // (attentionShape).
  double rmsEpsilon = SPLASH_RMS_EPSILON;
  // The target layers whose rows the draft reads, ascending: the first targetLayerCount.
  std::array<uint32_t, ExecutionLimits::maximumDraftTargetLayers> targetLayers{};
  uint32_t targetLayerCount = 0;
  // A DSpark's block: its anchor's row and the noise rows after it, a
  // proposal each.
  uint32_t blockSize = 0;
  uint32_t longestBlock = SPLASH_DRAFT_QUERY_ROWS;

  // Whether the model has a draft. One installed without (--draft-model none)
  // has no layers and every size zero, and decodes one token a cycle.
  [[nodiscard]] constexpr bool present() const noexcept { return layers != 0; }
  [[nodiscard]] constexpr bool dflash() const noexcept { return present() && kind == DraftKind::DFlash2; }
  [[nodiscard]] constexpr bool dspark() const noexcept { return present() && kind == DraftKind::DSpark; }
  [[nodiscard]] constexpr bool codebooks() const noexcept { return selector == DraftSelectorKind::Codebooks; }
  [[nodiscard]] constexpr bool lilicorr() const noexcept { return selector == DraftSelectorKind::LiLiCorr; }
  [[nodiscard]] constexpr bool markov() const noexcept { return selector == DraftSelectorKind::Markov; }
  [[nodiscard]] constexpr DraftStateLayout stateLayout() const noexcept {
    if (!present()) return {};
    return {layers, kvHeads, attentionHeadDimension, hiddenSize, lilicorr() ? hiddenSize : 0};
  }
  [[nodiscard]] constexpr std::span<const uint32_t> targetLayerIds() const noexcept {
    return {targetLayers.data(), targetLayerCount};
  }
  [[nodiscard]] constexpr uint32_t targetHiddenSize() const noexcept { return hiddenSize * targetLayerCount; }
  [[nodiscard]] constexpr ops::DraftAttentionShape
  attentionShape(uint32_t block = SPLASH_DRAFT_QUERY_ROWS) const noexcept {
    return {hiddenSize, dynamicSize, qkvSize, attentionSize,
            attentionSize / attentionHeadDimension, kvHeads,
            attentionHeadDimension, causalAttention, slidingWindow, rmsEpsilon, block};
  }
  // The key and value columns of the fused QKV projection.
  [[nodiscard]] constexpr uint32_t contextKvSize() const noexcept {
    return qkvSize - attentionSize;
  }

  bool operator==(const DFlashDraftLayout &) const = default;
};

struct DraftAttentionHeads final {
  uint32_t query = SPLASH_DRAFT_QUERY_HEADS;
  uint32_t kv = SPLASH_DRAFT_KV_HEADS;
  bool causal = false;
  uint32_t longestBlock = SPLASH_DRAFT_QUERY_ROWS;
};

// The layout of a DFlash2 draft of a target of `hiddenSize` and
// `vocabularySize` with `layers` (at least one) layers of `intermediateSize`
// (a positive multiple of 64), rotary base `rotaryTheta` (positive), reading
// the target's layers `targetLayers` (ascending, 1 to
// ExecutionLimits::maximumDraftTargetLayers), with attention `heads` (a pair
// the kernels are built for) and norms of `rmsEpsilon` (1e-6 or 1e-5); its
// selector is the kernels'.
[[nodiscard]] DFlashDraftLayout draftLayout(uint32_t hiddenSize, uint32_t vocabularySize, uint32_t layers,
                                            uint32_t intermediateSize, float rotaryTheta,
                                            std::span<const uint32_t> targetLayers,
                                            DraftAttentionHeads heads, double rmsEpsilon);

struct DFlashDecodeBuffers final {
  ops::LinearScratch linearScratch{};
  std::array<metal::MetalBuffer, 2> hidden;
  metal::MetalBuffer normalized;
  metal::MetalBuffer dynamic;
  metal::MetalBuffer convolved;
  metal::MetalBuffer proposalQkv;
  metal::MetalBuffer attention;
  metal::MetalBuffer projected;
  metal::MetalBuffer residual;
  metal::MetalBuffer intermediate;
  metal::MetalBuffer finalHidden;
  metal::MetalBuffer logits;
  metal::MetalBuffer selectorHidden;
  metal::MetalBuffer queryKeys;
  metal::MetalBuffer queryValues;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer gateScratch;
  // A table a layer: one table of every layer's rings would pass the 512 addresses a table holds.
  std::vector<ops::LaneTable> rings;
};

struct DFlashContextBuffers final {
  ops::LinearScratch linearScratch{};
  metal::MetalBuffer capturedTargetHidden;
  metal::MetalBuffer projected;
  metal::MetalBuffer hidden;
  metal::MetalBuffer contextKv;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  // Each lane's mask of the rows it retained, and its rows of the step (SplashLaneRows).
  metal::MetalBuffer retainedRows;
  metal::MetalBuffer laneRows;
  std::vector<ops::LaneTable> rings;
  // A LiLiCorr draft's lanes' anchor rows (DFlashDraftRingLayer::anchor).
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> anchors{};
  // Each lane's context window, which keeps the rows the lane retained as
  // its rings do; none where decode leaves the windows behind
  // (Model::capturesInDecode).
  std::vector<metal::MetalBuffer> windows;
};

struct DFlashPrefillSpan final {
  uint32_t compactRow = 0;
  uint32_t rows = 0;
  uint32_t startPosition = 0;
  std::span<const DFlashDraftRingLayer> ring;
  metal::MetalBuffer window;
};

// Context rows below a state boundary inside a prefill command, also stored in the captured state's window.
struct DFlashWindowCapture final {
  uint32_t compactRow = 0;
  uint32_t rows = 0;
  uint32_t startPosition = 0;
  metal::MetalBuffer window;
};

struct DFlashPrefillBuffers final {
  metal::MetalBuffer capturedTargetHidden;
  ops::LinearScratch linearScratch;
  metal::MetalBuffer projected;
  metal::MetalBuffer hidden;
  metal::MetalBuffer contextKv;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
};

struct DFlashDraftLayerWeights final {
  ops::NormWeights inputNorm;
  metal::MetalBuffer attentionConvolution;
  ops::Projection attentionDynamic;
  ops::Projection qkvProjection;
  metal::MetalBuffer queryNorm;
  metal::MetalBuffer keyNorm;
  // bf16 [query heads], with attentionSinks.
  metal::MetalBuffer sinks;
  ops::Projection outputProjection;
  ops::NormWeights postAttentionNorm;
  metal::MetalBuffer mlpConvolution;
  ops::Projection mlpDynamic;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
};

struct DFlashDraftWeights final {
  DFlashDraftLayout layout;
  std::vector<DFlashDraftLayerWeights> layers;
  ops::Projection contextProjection;
  ops::NormWeights hiddenNorm;
  ops::NormWeights finalNorm;
  ops::Projection selectorProjection;
  metal::MetalBuffer predecessorCodebook;
  metal::MetalBuffer successorCodebook;
  // The mask token's BF16 embedding, or none.
  metal::MetalBuffer maskEmbedding;
  // A LiLiCorr draft's selector, in place of the projection and codebooks.
  std::optional<ops::LiLiCorrWeights> lilicorr;
  // A Markov selector's head (ops::DSparkMarkovHead): markov_w1's rows, bf16
  // [vocabulary][rank], and markov_w2's, BF16 float rows [vocabulary, rank]
  // (Q8_0 rows under DFlashDraftLayout::markovQ8_0).
  ops::EmbeddingWeights markovEmbedding;
  ops::QuantizedSegment markovProjection;
  std::vector<WeightFileRecord> files;
  uint64_t actualAllocatedBytes = 0;
};

class DraftCheckpointLoader;

[[nodiscard]] DFlashDraftWeights
loadDFlashDraftWeights(metal::MetalBackend &backend, DraftCheckpointLoader &files,
                       DFlashDraftLayout layout);

// A decode step: the lanes' order in the head, a wider vocabulary's first, and how many propose from each vocabulary or
// a wider one, the narrowest first.
struct DFlashDraftStep final {
  static constexpr uint32_t kVocabularies = 3;
  std::span<const ops::DraftTreeLane> lanes;
  std::array<uint8_t, ExecutionLimits::maximumBatchWidth> order{};
  std::array<uint32_t, kVocabularies> holding{};
};

// The draft layers and their proposal selection. A lane's logits cover the narrowest of the vocabularies its own text
// stays in; the lanes of a wider one also run the head rows it adds.
class DFlashDraft final {
public:
  // `longestBlock`: the most rows a lone lane's block drafts here, at most the layout's.
  DFlashDraft(const DFlashDraftWeights &weights, uint32_t longestBlock, metal::MetalBackend &backend,
               const ops::ExecutionPlans &operators, const ops::Projection &head,
               ops::DraftVocabulary subset, ops::LogitFinishValues finish, ops::StopTokens stopTokens,
               ops::DraftVocabulary narrowSubset = {}, uint32_t lanes = SPLASH_DEFAULT_LANES);

  static constexpr uint32_t kVocabularyWindow = 64;
  // Whether a lane's last kVocabularyWindow tokens, the tail of `tokens` and `anchor`, lie in `vocabulary`.
  [[nodiscard]] static bool proposesFrom(ops::DraftVocabulary vocabulary, std::span<const uint32_t> tokens,
                                         uint32_t anchor);
  // `tokens` are each lane's before its anchor.
  [[nodiscard]] DFlashDraftStep step(std::span<const std::span<const uint32_t>> tokens,
                                     std::span<const ops::DraftTreeLane> lanes) const;

  void addContextPrefill(metal::CommandGraph &graph,
                         DFlashPrefillBuffers buffers, uint32_t rows,
                         std::span<const DFlashPrefillSpan> spans,
                         std::span<const DFlashWindowCapture> windowCaptures) const;
  // Recomputes the rings of `rows` positions from the context window; the RoPE tables must hold those positions.
  void addContextRebuild(metal::CommandGraph &graph,
                         DFlashPrefillBuffers buffers,
                         const metal::MetalBuffer &window,
                         std::span<const DFlashDraftRingLayer> ring,
                         uint32_t rows, uint32_t startPosition) const;

  [[nodiscard]] uint32_t blockRows(uint32_t lanes) const noexcept {
    return operators_.draftBlockRows(longestBlock_, lanes);
  }
  // `lengths` holds each lane's cache length, written before the step runs; the last rows stay in buffers.hidden.
  void addLayers(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers, uint32_t lanes,
                 const metal::MetalBuffer &lengths) const;
  void addHead(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers, const DFlashDraftStep &step) const;
  // A LiLiCorr draft's selection also reads addHead's final hidden rows,
  // the target's token table and each lane's anchor row (ops::LiLiCorr).
  void addSelection(metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
                    const DFlashDraftStep &step, const metal::MetalBuffer &finalHidden = {},
                    const ops::EmbeddingWeights *tokenEmbedding = nullptr,
                    std::span<const metal::MetalBuffer> anchorRows = {}) const;
  [[nodiscard]] bool lilicorr() const noexcept { return weights_.lilicorr.has_value(); }
  // The bytes of a LiLiCorr or Markov selector's scratch (allocateLiLiCorr,
  // allocateMarkov) of the server's `lanes` for `weights`, each buffer's in
  // whole host pages; zero for the codebooks'. The memory plan charges them
  // to shared decode.
  [[nodiscard]] static uint64_t selectorBytes(const DFlashDraftWeights &weights, const ops::ExecutionPlans &operators,
                                              uint32_t lanes);
  // What allocateLiLiCorr or allocateMarkov allocated, as Metal counts it.
  [[nodiscard]] uint64_t allocatedSelectorBytes() const noexcept;
  // Sets each of `lanes` lanes' mask rows of the draft input `rows` (all but
  // its anchor's, row 0 of its draftQueryRows) to the mask embedding the
  // checkpoint ships; without one they keep the target table's row.
  void addMaskRows(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t lanes) const;

  // Writes each lane's retained context rows, in path order, to its rings and window; normalized rows stay in
  // buffers.hidden.
  void addContextCommit(metal::CommandGraph &graph,
                        DFlashContextBuffers buffers,
                        std::span<const uint32_t> startPositions,
                        const ops::StepRows &step) const;

private:
  void addContextKv(metal::CommandGraph &graph, const DFlashPrefillBuffers &buffers,
                    uint32_t rows, std::span<const DFlashPrefillSpan> spans) const;
  void allocateLiLiCorr();

  // The narrowest first; `added` are the head's rows of the tokens it adds to the one before it.
  struct Vocabulary final {
    ops::DraftVocabulary tokens;
    std::array<ops::Projection::RowRange, 2> added;
    ops::Projection head;
  };
  // Logits lie in a block a vocabulary, one after another; logitFloats is the size of vocabulary `index`'s.
  [[nodiscard]] ops::DraftLogits logits(const DFlashDraftStep &step) const;
  [[nodiscard]] uint64_t logitFloats(const DFlashDraftStep &step, size_t index) const;

  const DFlashDraftWeights &weights_;
  uint32_t longestBlock_;
  metal::MetalBackend &backend_;
  const ops::ExecutionPlans &operators_;
  ops::DraftSelector selector_;
  ops::LogitFinishValues finish_;
  // The server's lanes, which the LiLiCorr selector's scratch holds.
  uint32_t lanes_ = SPLASH_DEFAULT_LANES;
  // Their heads are planned as the subset's (ops::Projection::plannedAs),
  // whose arenas then hold them on every device: a draft whose vocabulary
  // adds more rows past its subset than the subset holds is refused at
  // construction.
  std::vector<Vocabulary> vocabularies_;
  // Each layer's key and value rows of its QKV projection, views of its planes.
  std::vector<ops::Projection> contextKvProjections_;
  // A LiLiCorr selector's scratch for the widest batch.
  std::optional<ops::LiLiCorrScratch> lilicorr_;
  // A Markov selector's chain for the widest batch (ops::DSparkChainBuffers
  // and DSparkStepBuffers): each lane's token before a step, its Markov
  // embedding and bias, and its proposals and their confidences.
  struct MarkovScratch final {
    metal::MetalBuffer previous;
    metal::MetalBuffer markov;
    metal::MetalBuffer bias;
    metal::MetalBuffer proposals;
    metal::MetalBuffer confidence;
  };
  std::optional<MarkovScratch> markov_;
  void allocateMarkov();
};

} // namespace splash::model
