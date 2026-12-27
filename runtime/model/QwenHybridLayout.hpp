#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "model/RopeScaling.hpp"
#include "model/StateLayout.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedKv.hpp"
#include "ops/RelativeAttention.hpp"
#include "ops/StopTokens.hpp"
#include "ops/Vision.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace splash::model {

enum class QwenFfnKind : uint8_t { Dense, SparseMoe };

// DeepSeek-V4.1's dimensions beyond the blocks the Qwen targets share
// (model/DeepSeek41.hpp), all zero for the Qwen families. Its layers attend
// through latents: queries from a low-rank latent of queryRank values, one
// latent per token that is its key and its value, and an output of
// outputGroups low-rank groups of outputRank values each. Past each layer's
// window, the layers of compressedLayers (a bit per layer, bit l for layer l)
// attend groups of compressed latents, of 2 tokens each on pairedLayers and
// of 1 on the others, which the compressor of the last of compressorLayers at
// or before the layer makes; the indexer of the last of indexerLayers at or
// before it selects indexerTopGroups of them, its indexerHeads heads of
// indexerHeadDimension values each scoring every group, and from
// candidateLayer on only among the candidateTopBlocks blocks of
// candidateBlockGroups groups that layer's scores rank highest. An Engram
// feeds each of engramLayers from a table of its own, engramHeads rows of
// engramHeadDimension values for each n-gram of 2 to engramNgram tokens. The
// residual is manifold hyper-connected (ops/ManifoldHyperConnection.hpp),
// its mixes balanced by sinkhornIterations; its norms take normEpsilon, its
// SwiGLUs clamp at swigluLimit, its routers scale their weights by
// routeScale, and its RoPE stretches by YaRN (RopeScaling's values, always
// on) beside its compressed latents' own base.
struct DeepSeek41Dimensions final {
  uint32_t queryRank = 0;
  uint32_t outputRank = 0;
  uint32_t outputGroups = 0;
  uint64_t compressedLayers = 0;
  uint64_t pairedLayers = 0;
  uint64_t compressorLayers = 0;
  uint64_t indexerLayers = 0;
  uint32_t indexerHeads = 0;
  uint32_t indexerHeadDimension = 0;
  uint32_t indexerTopGroups = 0;
  uint32_t candidateLayer = 0;
  uint32_t candidateBlockGroups = 0;
  uint32_t candidateTopBlocks = 0;
  uint64_t engramLayers = 0;
  uint32_t engramHeads = 0;
  uint32_t engramHeadDimension = 0;
  uint32_t engramNgram = 0;
  uint32_t engramPadToken = 0;
  uint32_t sinkhornIterations = 0;
  float hcEpsilon = 0.0F;
  float normEpsilon = 0.0F;
  float swigluLimit = 0.0F;
  float routeScale = 0.0F;
  float compressRopeTheta = 0.0F;
  float yarnFactor = 0.0F;
  uint32_t yarnOriginalContextTokens = 0;
  float yarnBetaFast = 0.0F;
  float yarnBetaSlow = 0.0F;

  // Whether a target is DeepSeek-V4.1's.
  [[nodiscard]] constexpr bool present() const noexcept { return queryRank != 0; }
  [[nodiscard]] static constexpr bool has(uint64_t layers, uint32_t layer) noexcept {
    return layer < 64 && (layers >> layer & 1);
  }
  // The width of the values its attention's output groups project: a
  // group's share of the heads' values.
  [[nodiscard]] constexpr uint32_t groupWidth(uint32_t attentionWidth) const noexcept {
    return outputGroups ? attentionWidth / outputGroups : 0;
  }
  // An Engram's gathered values and its key per stream plus value.
  [[nodiscard]] constexpr uint32_t engramWidth() const noexcept {
    return engramNgram ? (engramNgram - 1) * engramHeads * engramHeadDimension : 0;
  }
  bool operator==(const DeepSeek41Dimensions &) const = default;
};

// The tokens a DFlash2 draft of the Qwen families' vocabulary of 248,320
// proposes from while a lane's text stays in them: its first 148,288 tokens,
// those of English, code and Chinese (the rest of its scripts begin at
// 148,275), and its last 320, its chat, tool and thinking tokens (248,044 to
// 248,076); 59.8% of the vocabulary head's rows, whole 64-row tiles. Of the
// tokens Qwen3.8-27B and Qwen3.6-35B-A3B committed decoding agents, code and
// rewrites greedily, 99.98% lie in it; without its last tiles 1.0% would not,
// the agents' tool calls and turn ends, and a replay of the 27B's agent
// cycles puts what they would lose at 5.5% of their tokens.
inline constexpr ops::DraftVocabulary kQwenDraftVocabulary{148'288, 248'000};
// Without the CJK-only tokens, 95,724 to 148,274.
inline constexpr ops::DraftVocabulary kQwenNarrowDraftVocabulary{95'744, 248'000};

// The dimensions and tokens of a Qwen hybrid target: GDN layers, every
// fullAttentionPeriod-th layer an attention layer instead (every layer with
// a period of 1, a target without GDN), each followed by a dense FFN or a
// sparse MoE. A family's layout (QwenHybridLayout) sets them, and every view
// of a target reads them from there: the target loaders, the GGUF planner
// and the runtime's QwenTargetGeometry.
// The most context the fork serves Nemotron 3.5 Super, whose native window
// is 1,048,576 (servedContextLimit): the 1,010,000 it was validated at.
inline constexpr uint32_t kMaximumServedContextTokens = 1'010'000;

struct QwenTargetDimensions {
  // yarnContextTokens is zero for a family YaRN does not serve.
  uint32_t nativeContextTokens = 0;
  uint32_t yarnContextTokens = 0;
  uint32_t layers = 0;
  uint32_t hiddenSize = 0;
  uint32_t vocabularySize = 0;
  uint32_t packedGdnWidth = 0;
  uint32_t packedFullWidth = 0;
  uint32_t convolutionDimension = 0;
  uint32_t gdnKeyHeads = 0;
  uint32_t gdnValueHeads = 0;
  uint32_t gdnHeadDimension = 0;
  // sigmoid(z) rather than silu(z).
  bool gdnSigmoidGate = false;
  uint32_t attentionWidth = 0;
  uint32_t attentionQueryHeads = 0;
  uint32_t attentionKvHeads = 0;
  uint32_t attentionHeadDimension = 0;
  // Whether the q projection also holds an output gate per query head, taken through a sigmoid.
  bool attentionGate = true;
  // [q | gate] over all heads rather than [q_h | gate_h] for each.
  bool attentionGatesAfterQueries = false;
  bool attentionSinks = false;
  // The norm kernels take F32 weights only, so images widen bf16 norms.
  bool float32NormsOnly = false;
  // The mean multiplier of the q and k norms, by which safetensors::normStorage tells how a
  // checkpoint stores its norms.
  float attentionNormMean = 0.0F;
  uint32_t rotaryPairs = 0;
  float rotaryTheta = 0.0F;
  // Masks with bit a for the a-th attention layer: sliding layers read the slidingWindow keys that
  // end at their row, its own included; unrotated ones take no RoPE.
  uint32_t slidingWindow = 0;
  uint64_t slidingLayers = 0;
  uint64_t unrotatedLayers = 0;
  uint32_t fullAttentionPeriod = 0;
  // x * rsqrt(mean(x^2) + epsilon) * w, compiled into the norm kernels.
  double rmsEpsilon = SPLASH_RMS_EPSILON;
  // The fork's: its DFlash2 drafts' norms' epsilon where it is not
  // rmsEpsilon (0): Nemotron 3.5 Bolt's target's is 1e-5, its LiLiCorr
  // draft's 1e-6 (its release's config.json); Super's draft's is its target's.
  double draftRmsEpsilon = 0.0;
  [[nodiscard]] constexpr double draftEpsilon() const noexcept {
    return draftRmsEpsilon > 0.0 ? draftRmsEpsilon : rmsEpsilon;
  }
  // The fork's, for a family whose DFlash2 drafts come of several trainers
  // (Nemotron 3.5 Lightning's and Cascade-3's): its drafts' norms take the
  // epsilon their config states, 1e-6 or 1e-5, in place of draftEpsilon()
  // (Cascade-3's leventct draft's is 1e-5, its latencylabs draft's 1e-6).
  bool draftChoosesEpsilon = false;
  // And a draft of it trained over a window past the draft kernels' ring
  // (sliding_window past ExecutionLimits::draftContextTokens) or with
  // full-attention layers (latencylabs' last) runs every layer over the ring
  // alone: as trained while a lane's context fits the ring, from fewer keys
  // than it was trained on past it, which costs acceptance, never output.
  bool draftNarrowsWindows = false;
  // The token whose row a DFlash2 draft's mask rows read
  // (dflash_config.mask_token_id). A family whose vocabulary keeps none for
  // it (Flint's) names instead the tokens its drafts choose theirs among,
  // its reserved special tokens firstDraftMaskToken to lastDraftMaskToken:
  // maskToken is then its draft's (ModelDescriptor.mm describeSourceModel),
  // zero before a draft names one.
  uint32_t maskToken = 0;
  uint32_t firstDraftMaskToken = 0;
  uint32_t lastDraftMaskToken = 0;
  ops::StopTokens stopTokens{};
  // The tokens drafts propose from while a lane's text stays in them; empty for the whole
  // vocabulary.
  ops::DraftVocabulary draftVocabulary{};
  // A narrower subset, tried first; empty for none.
  ops::DraftVocabulary narrowDraftVocabulary{};
  // c tanh(l / c), zero for none. Head rows past vocabularyTokens (zero for all) are padding
  // nothing selects.
  float logitSoftcap = 0.0F;
  uint32_t vocabularyTokens = 0;
  bool draftSoftcap = true;
  // What the drafts read at a target layer id: the layer's output rows, its input rows, or the mix
  // of its streams the next layer's mixer reads.
  bool draftReadsLayerInputs = false;
  bool draftEmbeddingNorm = false;
  bool draftReadsNextMix = false;
  QwenFfnKind ffnKind = QwenFfnKind::Dense;
  // Without a post norm. False holds the residual stream in fp32 (residualElement).
  bool ffnEndsOnResidual = true;
  uint32_t intermediateSize = 0;
  // The shared expert is sharedExpertSlices routed experts wide, zero for none. expertSelectionBias
  // ranks by score plus bias. Softcaps are c tanh(x / c), zero for none.
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t expertIntermediateSize = 0;
  ops::MoeRouter moeRouter = ops::MoeRouter::Softmax;
  uint32_t sharedExpertSlices = 1;
  bool sharedExpertGate = true;
  bool expertSelectionBias = false;
  float expertRoutedScale = 1.0F;
  uint32_t expertGateSoftcap = 0;
  uint32_t expertUpSoftcap = 0;
  uint32_t leadingDenseLayers = 0;
  // The Qwen4 architecture's hyper-connections, QSA indexer and PLE n-gram embedding; zero for
  // none.
  uint32_t hyperConnections = 0;
  uint32_t hyperRank = 0;
  uint32_t indexerHeads = 0;
  uint32_t indexerHeadDimension = 0;
  uint32_t indexerTopBlocks = 0;
  uint32_t indexerBlockTokens = 0;
  uint32_t pleLayer = 0;
  uint32_t pleNgram = 0;
  uint32_t pleHeadsPerNgram = 0;
  uint32_t pleHeadDimension = 0;
  uint32_t pleConvolutionTaps = 0;
  // A target of single-block layers (Nemotron-H, model/NemotronH.hpp) names
  // its attention and recurrent layers by bit, layer i bit i % 64 of word
  // i / 64, in place of fullAttentionPeriod; its other layers are FFNs alone.
  // Its recurrent heads (Mamba-2's) hold recurrentHeadDimension rows of
  // gdnHeadDimension state columns. Zero for the hybrid's.
  std::array<uint64_t, 2> attentionMask{};
  std::array<uint64_t, 2> recurrentMask{};
  uint32_t recurrentHeadDimension = 0;
  // The most context it serves below its native window, zero for none (the
  // fork's Nemotron 3.5 Super, kMaximumServedContextTokens).
  uint32_t servedContextLimit = 0;
  // The activations its plans take where a start gives no --activations (ModelDescriptor::activations): auto's,
  // rounded to int8 where an int8-activation path takes them (ops::Int8Activations), or bf16 where the family's
  // layout sets it so, which states its reason there.
  ops::Int8Activations activations = ops::Int8Activations::On;
  DeepSeek41Dimensions deepseek{};
  bool int8EveryStep = false;
  // DeepSeek-V4.1 keeps INT8 and BF16 though its pages are BF16 (fixedKvFormat), so a start with the default
  // INT8 is not refused.
  kv::Formats kvFormats = kv::kElementFormats;
  // LoRA modules are the Qwen layers' projections; a family of other layers takes no adapter.
  bool loraAdapters = true;

  [[nodiscard]] constexpr bool singleBlockLayers() const noexcept {
    return (attentionMask[0] | attentionMask[1] | recurrentMask[0] | recurrentMask[1]) != 0;
  }
  [[nodiscard]] static constexpr bool maskHas(const std::array<uint64_t, 2> &mask, uint32_t layer) noexcept {
    return layer < 128 && (mask[layer / 64] >> (layer % 64) & 1U);
  }
  [[nodiscard]] constexpr bool
  isFullAttentionLayer(uint32_t layer) const noexcept {
    if (singleBlockLayers()) return maskHas(attentionMask, layer);
    return fullAttentionPeriod && (layer + 1) % fullAttentionPeriod == 0;
  }
  [[nodiscard]] constexpr bool isRecurrentLayer(uint32_t layer) const noexcept {
    if (singleBlockLayers()) return maskHas(recurrentMask, layer);
    return layer < layers && !isFullAttentionLayer(layer);
  }
  [[nodiscard]] constexpr uint32_t attentionLayersBefore(uint32_t layer) const noexcept {
    if (singleBlockLayers()) {
      uint32_t count = 0;
      for (uint32_t at = 0; at < layer; ++at) count += maskHas(attentionMask, at);
      return count;
    }
    return fullAttentionPeriod ? layer / fullAttentionPeriod : 0;
  }
  [[nodiscard]] constexpr uint32_t attentionLayerCount() const noexcept { return attentionLayersBefore(layers); }
  // The layers whose state is a GDN cell: a Qwen hybrid's non-attention
  // layers, Nemotron-H's Mamba-2 layers (recurrentMask; its FFN-only layers
  // hold none).
  [[nodiscard]] constexpr uint32_t gdnLayerCount() const noexcept {
    if (singleBlockLayers()) return std::popcount(recurrentMask[0]) + std::popcount(recurrentMask[1]);
    return layers - attentionLayerCount();
  }
  [[nodiscard]] constexpr uint32_t recurrentLayerCount() const noexcept { return gdnLayerCount(); }
  [[nodiscard]] constexpr bool draftChoosesMaskToken() const noexcept { return lastDraftMaskToken != 0; }
  [[nodiscard]] constexpr uint32_t tokens() const noexcept {
    return vocabularyTokens ? vocabularyTokens : vocabularySize;
  }
  [[nodiscard]] constexpr ops::LogitFinishValues logitFinish() const noexcept { return {logitSoftcap, tokens()}; }
  [[nodiscard]] constexpr bool finishesLogits() const noexcept {
    return logitSoftcap != 0.0F || tokens() != vocabularySize;
  }
  [[nodiscard]] constexpr ops::LogitFinishValues draftLogitFinish() const noexcept {
    return {draftSoftcap ? logitSoftcap : 0.0F, tokens()};
  }
  // With draftReadsLayerInputs the head's rows too; with draftReadsNextMix not the last layer,
  // which no mixer follows.
  [[nodiscard]] constexpr uint32_t draftReadableLayers() const noexcept {
    return layers + (draftReadsLayerInputs ? 1u : 0u) - (draftReadsNextMix ? 1u : 0u);
  }
  [[nodiscard]] constexpr bool isMoeLayer(uint32_t layer) const noexcept {
    return ffnKind == QwenFfnKind::SparseMoe && layer >= leadingDenseLayers;
  }
  [[nodiscard]] constexpr uint32_t moeBlock(uint32_t layer) const noexcept { return layer - leadingDenseLayers; }
  // The shape of the MoE blocks but for the formats of their expert weights,
  // which the loaded weights give (QwenTargetGeometry::moeShape), with
  // DeepSeek-V4.1's routing scale and SwiGLU clamp.
  [[nodiscard]] constexpr ops::MoeShape moeBlockShape() const noexcept {
    return {.hiddenSize = hiddenSize,
            .experts = experts,
            .expertsPerToken = expertsPerToken,
            .expertIntermediateSize = expertIntermediateSize,
            .router = moeRouter,
            .swigluLimit = deepseek.present() ? deepseek.swigluLimit : 0.0F,
            .sharedSlices = sharedExpertSlices,
            .sharedGate = sharedExpertGate,
            .selectionBias = deepseek.present() || expertSelectionBias,
            .routedScale = deepseek.present() ? deepseek.routeScale : expertRoutedScale,
            .gateSoftcap = expertGateSoftcap,
            .upSoftcap = expertUpSoftcap};
  }
  // Rounded, so that a factor taken as a context over the native window serves that context.
  [[nodiscard]] uint32_t servedContextTokens(const RopeScaling &scaling) const noexcept {
    if (!scaling.yarn())
      return servedContextLimit ? std::min(nativeContextTokens, servedContextLimit) : nativeContextTokens;
    return static_cast<uint32_t>(std::lround(nativeContextTokens * scaling.factor));
  }
  // The most context the target serves: YaRN's window, or the native one
  // for a family YaRN does not stretch (yarnContextTokens 0), at most its
  // servedContextLimit where it has one.
  [[nodiscard]] constexpr uint32_t maximumContextTokens() const noexcept {
    const uint32_t window = std::max(nativeContextTokens, yarnContextTokens);
    return servedContextLimit ? std::min(window, servedContextLimit) : window;
  }
  // fp32 where sublayers end in a post norm, whose sum rounds nowhere else.
  [[nodiscard]] constexpr ops::FloatOutput residualElement() const noexcept {
    return ffnEndsOnResidual ? ops::FloatOutput::BFloat16 : ops::FloatOutput::Float32;
  }
  [[nodiscard]] constexpr bool hyperConnected() const noexcept { return hyperConnections != 0; }
  [[nodiscard]] constexpr bool hasIndexer() const noexcept { return indexerHeads != 0; }
  [[nodiscard]] constexpr uint32_t streamWidth() const noexcept { return hyperConnections * hiddenSize; }
  [[nodiscard]] constexpr uint32_t pleHeads() const noexcept {
    return pleNgram ? (pleNgram - 1) * pleHeadsPerNgram : 0;
  }
  [[nodiscard]] constexpr uint32_t pleWidth() const noexcept { return pleHeads() * pleHeadDimension; }
  // In rows; the dilation is the n-gram size.
  [[nodiscard]] constexpr uint32_t pleHistory() const noexcept {
    return pleConvolutionTaps ? (pleConvolutionTaps - 1) * pleNgram : 0;
  }
  // bf16 rows of the streams.
  [[nodiscard]] constexpr uint64_t pleHistoryBytes() const noexcept {
    return uint64_t{pleHistory()} * streamWidth() * GdnStateLayout::bfloat16Bytes;
  }
  [[nodiscard]] constexpr uint32_t indexerTokens() const noexcept { return indexerTopBlocks * indexerBlockTokens; }
  // DeepSeek-V4.1's KV sources (its compressor layers): the attention
  // layers of its pages (QwenHybridLayout::kvLayout).
  [[nodiscard]] constexpr uint32_t deepseekKvSources() const noexcept {
    return static_cast<uint32_t>(std::popcount(deepseek.compressorLayers));
  }
  // A DeepSeek-V4.1 sequence's state beside its pages, a cell's auxiliary
  // bytes (gdnStateLayout): every layer's ring of its window's latents, bf16,
  // position p at place p % slidingWindow; then each paired KV source's open
  // group, the fp32 kv and gate projections of the first token of a group
  // whose second is to come.
  [[nodiscard]] constexpr uint64_t deepseekWindowBytes() const noexcept {
    return uint64_t{layers} * slidingWindow * attentionHeadDimension * GdnStateLayout::bfloat16Bytes;
  }
  [[nodiscard]] constexpr uint64_t deepseekOpenGroupBytes() const noexcept {
    return uint64_t{static_cast<uint32_t>(std::popcount(deepseek.compressorLayers & deepseek.pairedLayers))} * 2 *
           attentionHeadDimension * sizeof(float);
  }
  // The QSA indexer's pending keys in a state cell, after the PLE history:
  // per attention layer the raw keys (bf16) of the tokens of the block a
  // sequence has not completed, all but its last, which no page holds
  // (kv::Layout::indexDimension).
  [[nodiscard]] constexpr uint64_t indexerPendingBytes() const noexcept {
    return indexerBlockTokens ? uint64_t{attentionLayerCount()} * (indexerBlockTokens - 1) * indexerHeadDimension *
                                    GdnStateLayout::bfloat16Bytes
                              : 0;
  }
  bool operator==(const QwenTargetDimensions &) const = default;
};

// An architecture's layout type; each family is a value of it (model::kFamilies). flatConfig:
// config.json holds the text model's keys at its top level.
struct QwenHybridLayout : QwenTargetDimensions {
  static constexpr bool flatConfig = false;
  static constexpr std::array<std::string_view, 0> otherModelTypes{};
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Qwen;
  // Whether image rows take their tokens' positions rather than M-RoPE's (t, h, w).
  static constexpr bool sequentialImagePositions = false;

  // As install/families.py names it.
  std::string_view family;

  [[nodiscard]] constexpr std::array<ops::RelativeAttentionVariant, 0> relativeAttention() const noexcept {
    return {};
  }
  [[nodiscard]] constexpr bool messageGates() const noexcept { return false; }

  // The KV pages, which also hold a QSA indexer's pooled keys; a QSA target's
  // attention reads the blocks its indexer selects, in the value order that
  // reader takes. A sliding layer reads the slidingWindow - 1 keys before its
  // row's. DeepSeek-V4.1's hold each KV source's compressed groups instead: a
  // group's latent as the key of the place of the position that completes
  // it, its index key in that place's value, token-major, in BF16, which
  // holds their FP4 values exactly (fixedKvFormat).
  [[nodiscard]] constexpr kv::Layout kvLayout() const noexcept {
    if (deepseek.present())
      return {.attentionLayers = deepseekKvSources(),
              .kvHeads = 1,
              .headDimension = attentionHeadDimension,
              .format = kv::Format::BFloat16,
              .valuesTokenMajor = true};
    const kv::Reads reads = hasIndexer() ? kv::Reads::SelectedBlocks : kv::Reads::EveryPage;
    return {.attentionLayers = attentionLayerCount(),
            .kvHeads = attentionKvHeads,
            .headDimension = attentionHeadDimension,
            .indexDimension = indexerHeadDimension,
            .valuesTokenMajor = kv::valuesTokenMajorFor(reads),
            .windowTokens = slidingWindow ? slidingWindow - 1 : 0,
            .windowedLayers = slidingLayers,
            .reads = reads};
  }
  // The GDN layers' state and, after it in a cell, a PLE convolution's
  // history and the QSA indexer's pending keys; DeepSeek-V4.1's windows and
  // open groups alone.
  [[nodiscard]] constexpr GdnStateLayout gdnStateLayout() const noexcept {
    if (deepseek.present()) return {.auxiliaryBytes = deepseekWindowBytes() + deepseekOpenGroupBytes()};
    return {.layers = gdnLayerCount(),
            .convolutionHistory = gdnLayerCount() ? kGdnConvolutionTaps - 1 : 0,
            .convolutionChannels = convolutionDimension,
            .recurrentGroups = gdnValueHeads,
            .recurrentRows = recurrentHeadDimension ? recurrentHeadDimension : gdnHeadDimension,
            .recurrentColumns = gdnHeadDimension,
            .auxiliaryBytes = pleHistoryBytes() + indexerPendingBytes()};
  }
  // Whether its KV pages take the format kvLayout gives them rather than the
  // runtime's (--kv-format): DeepSeek-V4.1's BF16.
  [[nodiscard]] constexpr bool fixedKvFormat() const noexcept { return deepseek.present(); }
  bool operator==(const QwenHybridLayout &) const = default;
};

} // namespace splash::model
