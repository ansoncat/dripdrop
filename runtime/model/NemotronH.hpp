#pragma once

// Nemotron 3.5 Bolt and Super (GGUF architecture nemotron_h_moe, model type
// nemotron_h_moe_text): 88 layers of one block each, behind its own RMS norm,
// in the same order. Nemotron 3.5 Lightning and Nemotron-Labs Cascade-3
// (30B-A3B, one architecture) run 52 layers of the same blocks, 2688 wide:
// Mamba-2 of 64 heads, attention of 32 query heads, and a MoE whose routed
// experts (128, top-6 scaled by 2.5, 1856 wide) and shared expert (3712) read
// the hidden row itself, no latent.
//  - Mamba-2 (40): in projection to z | x B C | dt, a 4-tap causal
//    convolution with bias over x B C and SiLU, the selective scan of 128
//    heads of 64 rows over a 128-column state shared by 8 groups, a D skip,
//    and a norm of 8 groups gated by SiLU(z) before the out projection.
//  - NoPE attention (8): grouped-query attention without rotary positions,
//    q/k norms or an output gate.
//  - Latent MoE (40): the router (sigmoid, a selection bias, top-9 normalized
//    and scaled by 5) reads the hidden row; the routed experts (up and down,
//    ReLU squared, no gate) run in a 1024-wide latent between two dense
//    projections, and a shared expert of its own width (ReLU squared) reads
//    the hidden row. Each of Bolt's MoE layers has its own expert count and
//    width; Super's all route top-22 of 512 experts 2688 wide.
// The layer numbering is the GGUF's: a draft's target_layer_ids name these
// blocks. Its weights load from a GGUF only.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/Mamba2.h"
#include "metal/abi/RoPE.h"
#include "ops/Linear.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/Mamba2.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>
#include <variant>

namespace splash::model {

enum class NemotronBlock : uint8_t { Mamba, Attention, Moe };

// Bolt's blocks: M Mamba-2, A attention, E MoE.
inline constexpr std::string_view kBoltBlocks =
    "MEMEMEMAEMEMEMEMAEMEMEMEMAEMEMEMEMEMAEMEMEMEMEMAEMEMEMEMEMAEMEMEMEMEMAEMEMEMEMAEMEMEMEME";
inline constexpr uint32_t kBoltLayers = 88;
static_assert(kBoltBlocks.size() == kBoltLayers);

// Each MoE layer's routed experts and their width (0 elsewhere), as the
// GGUF's router shapes and expert_feed_forward_length state them.
inline constexpr std::array<uint16_t, kBoltLayers> kBoltExperts = {
    0,   240, 0, 240, 0, 240, 0, 0,   304, 0, 240, 0, 240, 0, 240, 0, 0,   304, 0, 304, 0, 432,
    0,   432, 0, 0,   240, 0, 432, 0, 304, 0, 304, 0, 432, 0, 0,   368, 0, 368, 0, 368, 0, 432,
    0,   368, 0, 0,   496, 0, 432, 0, 240, 0, 368, 0, 368, 0, 0,   304, 0, 240, 0, 240, 0, 240,
    0,   240, 0, 0,   368, 0, 368, 0, 432, 0, 432, 0, 0,   496, 0, 432, 0, 432, 0, 496, 0, 368};
inline constexpr std::array<uint16_t, kBoltLayers> kBoltExpertWidths = {
    0,    2048, 0, 1536, 0, 2048, 0, 0,    2304, 0, 2304, 0, 2048, 0, 2048, 0, 0,    2304, 0, 2048, 0, 2560,
    0,    2304, 0, 0,    2048, 0, 2304, 0, 2560, 0, 2304, 0, 2304, 0, 0,    2304, 0, 2048, 0, 2304, 0, 2560,
    0,    2560, 0, 0,    2560, 0, 2560, 0, 2304, 0, 2304, 0, 2560, 0, 0,    2048, 0, 2304, 0, 2304, 0, 2048,
    0,    2048, 0, 0,    2048, 0, 2304, 0, 2304, 0, 2560, 0, 0,    2560, 0, 2560, 0, 2560, 0, 2560, 0, 2560};

// Lightning's and Cascade-3's blocks (their configs' hybrid_override_pattern,
// * for attention there).
inline constexpr std::string_view kNemotron30bBlocks = "MEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMEMAEMEMEMEME";
static_assert(kNemotron30bBlocks.size() == 52);

constexpr NemotronBlock boltBlock(uint32_t layer) noexcept {
  return kBoltBlocks[layer] == 'M' ? NemotronBlock::Mamba
         : kBoltBlocks[layer] == 'A' ? NemotronBlock::Attention
                                     : NemotronBlock::Moe;
}

// The layers of `blocks` that are `block`'s.
constexpr std::array<uint64_t, 2> blockMask(std::string_view blocks, char block) noexcept {
  std::array<uint64_t, 2> mask{};
  for (uint32_t layer = 0; layer < blocks.size(); ++layer)
    if (blocks[layer] == block) mask[layer / 64] |= uint64_t{1} << (layer % 64);
  return mask;
}
constexpr std::array<uint64_t, 2> boltMask(char block) noexcept { return blockMask(kBoltBlocks, block); }

struct NemotronHLayout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "nemotron_h_moe_text";
  static constexpr std::string_view ggufArchitecture = "nemotron_h_moe";
  static constexpr bool loadsSafetensors = false;
  // Its tower is RADIO (ops::kRadioVisionLayout), not the Qwen one the
  // hybrid layout it extends names.
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Radio;

  // Its Mamba-2 state, whose cached states hold it as it runs: StateCodec's
  // codes are GDN layers'. Its cells' tapes are Mamba-2's (mamba2Shape: x B C
  // of the convolution, B and x, decay and dt).
  [[nodiscard]] constexpr GdnStateLayout gdnStateLayout() const noexcept {
    GdnStateLayout layout = QwenHybridLayout::gdnStateLayout();
    layout.cachedCodes = false;
    const uint32_t inner = gdnValueHeads * recurrentHeadDimension, groupStates = gdnKeyHeads * gdnHeadDimension;
    layout.mamba2TapeLayerBytes = mamba2_tape_layer_bytes(inner + 2 * groupStates, groupStates + inner, gdnValueHeads);
    return layout;
  }

  // Mamba-2: the in projection's rows (z | x B C | dt) and the inner width.
  uint32_t mambaInnerSize = 8192;
  uint32_t mambaInProjectionRows = 18560;
  // The MoE: the latent the routed experts run in (0 for none: they read the
  // hidden row), the shared expert's width and the routed weights' scale; the
  // most experts and the widest of any layer, which size the plans' scratch
  // (QwenTargetDimensions::experts and expertIntermediateSize hold them).
  uint32_t moeLatentSize = 1024;
  uint32_t sharedIntermediateSize = 5376;
  float routedScale = 5.0F;

  constexpr NemotronHLayout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .layers = kBoltLayers,
                          .hiddenSize = 4096,
                          .vocabularySize = 131072,
                          // q | k | v: 4096 + 2 * 2 heads * 128.
                          .packedFullWidth = 4608,
                          // x | B | C: 8192 + 2 * 8 groups * 128.
                          .convolutionDimension = 10240,
                          .gdnKeyHeads = 8,
                          .gdnValueHeads = 128,
                          .gdnHeadDimension = 128,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 32,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 128,
                          .attentionGate = false,
                          // NoPE (unrotatedLayers): the runtime builds RoPE
                          // tables of these for every step, which no
                          // Nemotron-H kernel reads.
                          .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                          .rotaryTheta = 10'000'000.0F,
                          // Every attention layer.
                          .unrotatedLayers = 0xFF,
                          // Its RMS norms' epsilon, 1e-5 (the Qwen families' is 1e-6).
                          .rmsEpsilon = SPLASH_RMS_EPSILON_E5,
                          .draftRmsEpsilon = SPLASH_RMS_EPSILON,
                          // <SPECIAL_990>, the LiLiCorr draft's mask token.
                          .maskToken = 990,
                          // <|im_end|>, </s>.
                          .stopTokens = {11, 2},
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .experts = 496,
                          .expertsPerToken = 9,
                          .expertIntermediateSize = 2560,
                          .attentionMask = boltMask('A'),
                          .recurrentMask = boltMask('M'),
                          .recurrentHeadDimension = 64,
                          // Its layers hold none of the Qwen projections a LoRA adapter updates.
                          .loraAdapters = false},
                         "Nemotron-3.5-Bolt"} {}
  // A family of the architecture.
  constexpr explicit NemotronHLayout(const QwenHybridLayout &family) : QwenHybridLayout(family) {}
  bool operator==(const NemotronHLayout &) const = default;

  // Its MoE blocks' shape, of the most experts and the widest of any layer:
  // its expert store's, which each layer's narrows to its own (this hides
  // QwenHybridLayout's, of the Qwen families' MoE).
  [[nodiscard]] constexpr ops::MoeShape moeBlockShape() const noexcept {
    return {.hiddenSize = moeLatentSize ? moeLatentSize : hiddenSize,
            .experts = experts,
            .expertsPerToken = expertsPerToken,
            .expertIntermediateSize = expertIntermediateSize,
            .router = ops::MoeRouter::SigmoidBiased,
            .sharedSlices = 0,
            .sharedGate = false,
            .activation = ops::MoeActivation::ReluSquared,
            // Without a latent the router reads the experts' own rows.
            .routerInputSize = moeLatentSize ? hiddenSize : 0,
            .routedScale = routedScale};
  }
  // A layer's block, as the target's masks name it: attention, Mamba-2, else
  // a MoE.
  [[nodiscard]] static constexpr NemotronBlock block(const QwenTargetDimensions &target, uint32_t layer) noexcept {
    return target.isFullAttentionLayer(layer) ? NemotronBlock::Attention
           : target.isRecurrentLayer(layer)   ? NemotronBlock::Mamba
                                              : NemotronBlock::Moe;
  }
  // A MoE layer's routed experts and their width, 0 elsewhere: Bolt's own
  // (kBoltExperts, kBoltExpertWidths), told apart by the experts a token
  // takes; any other family's every MoE layer has the target's.
  [[nodiscard]] static constexpr bool boltTables(const QwenTargetDimensions &target) noexcept {
    return target.expertsPerToken == 9;
  }
  [[nodiscard]] static constexpr uint32_t layerExperts(const QwenTargetDimensions &target, uint32_t layer) noexcept {
    if (block(target, layer) != NemotronBlock::Moe) return 0;
    return boltTables(target) ? kBoltExperts[layer] : target.experts;
  }
  [[nodiscard]] static constexpr uint32_t layerExpertWidth(const QwenTargetDimensions &target,
                                                           uint32_t layer) noexcept {
    if (block(target, layer) != NemotronBlock::Moe) return 0;
    return boltTables(target) ? kBoltExpertWidths[layer] : target.expertIntermediateSize;
  }
};

// Nemotron 3.5 Super: Bolt's blocks and widths but for its experts and a
// 1M-token window, served to kMaximumServedContextTokens.
inline constexpr NemotronHLayout kNemotronSuperLayout{[] {
  QwenHybridLayout family = NemotronHLayout{};
  family.nativeContextTokens = 1'048'576;
  family.servedContextLimit = kMaximumServedContextTokens;
  family.experts = 512;
  family.expertsPerToken = 22;
  family.expertIntermediateSize = 2688;
  family.family = "Nemotron-3.5-Super";
  // Its LiLiCorr draft's norms are of its target's 1e-5.
  family.draftRmsEpsilon = 0.0;
  return family;
}()};
static_assert(!NemotronHLayout::boltTables(kNemotronSuperLayout) && kNemotronSuperLayout.moeBlockShape().valid());
static_assert(kNemotronSuperLayout.maximumContextTokens() == kMaximumServedContextTokens);

// Nemotron 3.5 Lightning 30B-A3B: 52 layers 2688 wide, its MoE without a
// latent; served from its 262K window.
inline constexpr NemotronHLayout kNemotronLightningLayout{[] {
  QwenHybridLayout family = NemotronHLayout{};
  family.layers = static_cast<uint32_t>(kNemotron30bBlocks.size());
  family.hiddenSize = 2688;
  // x | B | C: 4096 + 2 * 8 groups * 128.
  family.convolutionDimension = 6144;
  family.gdnValueHeads = 64;
  family.experts = 128;
  family.expertsPerToken = 6;
  family.expertIntermediateSize = 1856;
  family.attentionMask = blockMask(kNemotron30bBlocks, 'A');
  family.recurrentMask = blockMask(kNemotron30bBlocks, 'M');
  family.family = "Nemotron-3.5-Lightning";
  NemotronHLayout layout{family};
  layout.mambaInnerSize = 4096;
  // z | x B C | dt: 4096 + 6144 + 64.
  layout.mambaInProjectionRows = 10304;
  layout.moeLatentSize = 0;
  layout.sharedIntermediateSize = 3712;
  layout.routedScale = 2.5F;
  // Its drafts' norms are of their own configs' epsilon, their windows
  // narrowed to the ring (QwenTargetDimensions::draftNarrowsWindows), and
  // each chooses its mask token among the reserved <SPECIAL_18> to
  // <SPECIAL_999> (Cascade-3's leventct DFlash2 draft <SPECIAL_18>, NVIDIA's
  // Lightning drafts and latencylabs' Cascade-3 draft <SPECIAL_990>).
  layout.draftRmsEpsilon = 0.0;
  layout.draftChoosesEpsilon = true;
  layout.draftNarrowsWindows = true;
  layout.maskToken = 0;
  layout.firstDraftMaskToken = 18;
  layout.lastDraftMaskToken = 999;
  return layout;
}()};
// Nemotron-Labs Cascade-3 30B-A3B: Lightning's blocks and widths,
// post-trained again from its base, with a 1M-token window served to
// kMaximumServedContextTokens.
inline constexpr NemotronHLayout kNemotronCascade3Layout{[] {
  NemotronHLayout layout = kNemotronLightningLayout;
  layout.nativeContextTokens = 1'048'576;
  layout.servedContextLimit = kMaximumServedContextTokens;
  layout.family = "Nemotron-Labs-Cascade-3";
  return layout;
}()};

// The family a target of `target`'s dimensions is of, which states the sizes
// its dimensions do not (the Mamba-2 inner width, the latent, the shared
// expert's width and the routed scale): Lightning's and Cascade-3's, of 52
// layers, else Bolt's and Super's.
inline constexpr NemotronHLayout kNemotronBoltLayout{};
[[nodiscard]] constexpr const NemotronHLayout &nemotronFamily(const QwenTargetDimensions &target) noexcept {
  return target.layers == kNemotronLightningLayout.layers ? kNemotronLightningLayout : kNemotronBoltLayout;
}
// Each pair shares the sizes nemotronFamily states, and the pairs' layers differ.
constexpr bool sameFamilySizes(const NemotronHLayout &a, const NemotronHLayout &b) {
  return a.layers == b.layers && a.mambaInnerSize == b.mambaInnerSize &&
         a.mambaInProjectionRows == b.mambaInProjectionRows && a.moeLatentSize == b.moeLatentSize &&
         a.sharedIntermediateSize == b.sharedIntermediateSize && a.routedScale == b.routedScale;
}
static_assert(sameFamilySizes(kNemotronBoltLayout, kNemotronSuperLayout) &&
              sameFamilySizes(kNemotronLightningLayout, kNemotronCascade3Layout) &&
              kNemotronBoltLayout.layers != kNemotronLightningLayout.layers);

static_assert(NemotronHLayout::boltTables(NemotronHLayout{}) && NemotronHLayout{}.moeBlockShape().valid());
static_assert(!NemotronHLayout::boltTables(kNemotronLightningLayout) &&
              kNemotronLightningLayout.moeBlockShape().valid() &&
              kNemotronLightningLayout.moeBlockShape().hiddenSize == 2688);
static_assert(kNemotronLightningLayout.attentionLayerCount() == 6 &&
              kNemotronLightningLayout.recurrentLayerCount() == 23);
static_assert(kNemotronCascade3Layout.maximumContextTokens() == kMaximumServedContextTokens);
static_assert(kNemotronLightningLayout.mambaInProjectionRows ==
              2 * kNemotronLightningLayout.mambaInnerSize +
                  2 * kNemotronLightningLayout.gdnKeyHeads * kNemotronLightningLayout.gdnHeadDimension +
                  kNemotronLightningLayout.gdnValueHeads);
static_assert(NemotronHLayout{}.attentionLayerCount() == 8 && NemotronHLayout{}.recurrentLayerCount() == 40);
static_assert(NemotronHLayout{}.gdnStateLayout().recurrentRows == 64 &&
                  NemotronHLayout{}.gdnStateLayout().recurrentColumns == 128,
              "a Mamba-2 head's state: 64 rows of the 128-column state");
static_assert(
    [] {
      for (uint32_t layer = 0; layer < kBoltLayers; ++layer)
        if ((boltBlock(layer) == NemotronBlock::Moe) != (kBoltExperts[layer] != 0) ||
            (kBoltExperts[layer] != 0) != (kBoltExpertWidths[layer] != 0) ||
            kBoltExperts[layer] > NemotronHLayout{}.experts ||
            kBoltExpertWidths[layer] > NemotronHLayout{}.expertIntermediateSize || kBoltExpertWidths[layer] % 64)
          return false;
      return true;
    }(),
    "every MoE layer, and only those, has experts of a whole 64-column width within the plans'");

// The Mamba-2 mixer of a target of `dimensions` (ops::Mamba2): its groups,
// heads of recurrentHeadDimension rows and gdnHeadDimension state columns.
[[nodiscard]] constexpr ops::Mamba2Shape mamba2Shape(const QwenTargetDimensions &dimensions) noexcept {
  return {dimensions.gdnKeyHeads, dimensions.gdnValueHeads, dimensions.recurrentHeadDimension,
          dimensions.gdnHeadDimension};
}

// A Mamba-2 block's weights, in file order after its norm: the packed in
// projection (z | x B C | dt), the mixer's F32 tensors and the out
// projection.
struct NemotronMambaWeights final {
  ops::Projection in;
  ops::Mamba2Weights mixer;
  ops::Projection out;
};

// A latent MoE block (ops::MoE of the layer's shape): the latent's down
// projection, the routed experts behind the router of the hidden rows and
// its selection bias, the latent's up projection and the shared expert's up
// and down, ReLU^2 between them.
struct NemotronMoeWeights final {
  ops::MoeShape shape;
  ops::BlockMoeWeights experts;
  ops::Projection latentDown;
  ops::Projection latentUp;
  ops::Projection sharedUp;
  ops::Projection sharedDown;
};

// Its attention blocks are the Qwen families' (q | k | v fused in that column
// order, no q/k norms, no gate).
struct NemotronHLayerWeights final {
  ops::NormWeights norm;
  std::variant<NemotronMambaWeights, QwenAttentionWeights, NemotronMoeWeights> block;
};

using NemotronHWeights = QwenTargetWeights<NemotronHLayout, NemotronHLayerWeights>;

struct SparseRowStoreOptions;

// A Mamba-2 layer's decode tape for a target of `dimensions`.
[[nodiscard]] inline uint64_t mamba2TapeLayerBytes(const QwenTargetDimensions &dimensions) {
  return ops::mamba2TapeLayerBytes(mamba2Shape(dimensions));
}

// Marks every MoE block's shape anyGridLookupExperts where any block's routed
// up or down experts decode by grid lookups (loadNemotronHWeights).
void markGridLookupExperts(std::vector<NemotronHLayerWeights> &layers);
// From a GGUF only (GgufTarget's NemotronHGguf plan).
[[nodiscard]] NemotronHWeights loadNemotronHWeights(metal::MetalBackend &backend, const NemotronHLayout &layout,
                                                    const QwenTargetFiles &files);
// The family's geometry: its blocks' projections and the layers its draft
// captures.
[[nodiscard]] QwenTargetGeometry qwenTargetGeometry(const NemotronHWeights &weights,
                                                    std::span<const uint32_t> captureLayers);
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const NemotronHWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const NemotronHLayout &layout);
// The decode scratch its blocks need beyond the runtime's arena
// (NemotronHTarget) and its prefill scratch.
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const NemotronHLayout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);

} // namespace splash::model
