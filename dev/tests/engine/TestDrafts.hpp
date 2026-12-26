#pragma once

#include "model/DFlashDraft.hpp"
#include "model/Flint.hpp"
#include "model/Inkling2Loop.hpp"
#include "model/MuseGlimmer.hpp"
#include "model/NemotronH.hpp"
#include "model/Qwen3_6Moe.hpp"
#include "model/Qwen3_8.hpp"
#include "model/Qwen4Exp.hpp"
#include "ops/Vision.hpp"

#include <array>
#include <cstdint>

namespace splash::test {

// The DFlash2 drafts the configs in dev/tests/fixtures/model-configs
// describe (model/ModelDescriptor.mm readDraftLayout): the released drafts
// of Qwen3.8-27B, Qwen3.6-35B-A3B and Qwen3.5-122B-A10B (Ornith-1.5-122B's,
// trained to fill a block of 16), one of made-up sizes for
// Qwen3.8-Flash-Next, Flint's test draft of one layer of random weights,
// whose mask token is Flint's first reserved token, Inkling-2-Mini's
// released draft, which reads the rows its applications 5, 23 and 41 read and
// its final norm's, id 48, Muse-Glimmer-1.5-30B's released draft, and
// Nemotron 3.5 Bolt's LiLiCorr draft as the installer converts it from its
// released GGUF (a window of 1024 with sink logits, and a LiLiCorr selector).
[[nodiscard]] inline model::DFlashDraftLayout qwen3_8Draft() {
  constexpr model::Qwen3_8Layout target;
  constexpr std::array<uint32_t, 5> targetLayers{5, 19, 33, 47, 61};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 5, 17408, 10'000'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}
[[nodiscard]] inline model::DFlashDraftLayout qwen3_6MoeDraft() {
  constexpr model::Qwen3_6MoeLayout target;
  constexpr std::array<uint32_t, 8> targetLayers{1, 6, 11, 16, 22, 27, 32, 37};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 6, 6144, 10'000'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}
[[nodiscard]] inline model::DFlashDraftLayout qwen3_5_122BDraft() {
  constexpr model::Qwen3_6MoeLayout target = model::kQwen3_5_122BLayout;
  constexpr std::array<uint32_t, 8> targetLayers{1, 7, 14, 20, 26, 32, 39, 45};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 6, 9216, 10'000'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}
[[nodiscard]] inline model::DFlashDraftLayout flashNextDraft() {
  constexpr model::Qwen4ExpLayout target;
  constexpr std::array<uint32_t, 4> targetLayers{3, 17, 31, 47};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 3, 5120, 1'000'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}
// RadixArk's released draft of Qwen4-35B-A3B
// (qwen4-35b-a3b/draft/config.json): 16 query heads over 2 KV heads, its
// block rows causal, reading the mixes the next layers' mixers read of the
// target's layers 19 to 35 by fours (draftReadsNextMix).
[[nodiscard]] inline model::DFlashDraftLayout qwen4_35bDraft() {
  constexpr model::Qwen4ExpLayout target = model::kQwen4_35BLayout;
  constexpr std::array<uint32_t, 5> targetLayers{19, 23, 27, 31, 35};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 5, 6144, 10'000'000.0F, targetLayers,
                            {.query = 16, .kv = 2, .causal = true}, target.rmsEpsilon);
}

[[nodiscard]] inline model::DFlashDraftLayout flintDraft() {
  constexpr model::FlintLayout target;
  constexpr std::array<uint32_t, 5> targetLayers{1, 12, 24, 35, 47};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 1, 6144, 10'000'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}

[[nodiscard]] inline model::DFlashDraftLayout inkling2Draft() {
  constexpr model::Inkling2LoopLayout target;
  constexpr std::array<uint32_t, 4> targetLayers{5, 23, 41, 48};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 5, 6912, 10'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}

[[nodiscard]] inline model::DFlashDraftLayout museGlimmerDraft() {
  constexpr model::MuseGlimmerLayout target;
  constexpr std::array<uint32_t, 5> targetLayers{1, 13, 25, 37, 49};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 5, 19968, 500'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}

[[nodiscard]] inline model::DFlashDraftLayout nemotronBoltDraft() {
  constexpr model::NemotronHLayout target;
  constexpr std::array<uint32_t, 6> targetLayers{1, 18, 35, 51, 68, 85};
  model::DFlashDraftLayout draft =
      model::draftLayout(target.hiddenSize, target.vocabularySize, 5, 12288, 10'000.0F, targetLayers, {},
                         target.draftEpsilon());
  draft.slidingWindow = 1024;
  draft.attentionSinks = true;
  draft.selector = model::DraftSelectorKind::LiLiCorr;
  return draft;
}

// Nemotron 3.5 Super's LiLiCorr draft as the installer converts it: no
// sinks, its 8192 window narrowed to the ring's (install/dflash_gguf.py).
[[nodiscard]] inline model::DFlashDraftLayout nemotronSuperDraft() {
  constexpr std::array<uint32_t, 5> targetLayers{1, 22, 43, 64, 85};
  model::DFlashDraftLayout draft = model::draftLayout(model::kNemotronSuperLayout.hiddenSize,
                                                      model::kNemotronSuperLayout.vocabularySize, 5, 12288,
                                                      1'000'000.0F, targetLayers, {},
                                                      model::kNemotronSuperLayout.draftEpsilon());
  draft.slidingWindow = model::ExecutionLimits::draftContextTokens;
  draft.selector = model::DraftSelectorKind::LiLiCorr;
  return draft;
}

// leventct's DFlash2 draft of Nemotron-Labs Cascade-3
// (nemotron-labs-cascade-3/draft/config.json): 32 query heads over 2 KV
// heads, causal, its target's norms (1e-5).
[[nodiscard]] inline model::DFlashDraftLayout nemotronCascade3Draft() {
  constexpr std::array<uint32_t, 5> targetLayers{20, 27, 34, 43, 49};
  return model::draftLayout(model::kNemotronCascade3Layout.hiddenSize,
                            model::kNemotronCascade3Layout.vocabularySize, 5, 7168, 10'000'000.0F, targetLayers,
                            {.query = 32, .kv = 2, .causal = true}, model::kNemotronCascade3Layout.draftEpsilon());
}

// latencylabs' DFlash2 draft of Nemotron-Labs Cascade-3
// (nemotron-labs-cascade-3/latencylabs-draft-config.json): 32 query heads
// over 2 KV heads seeing the whole block, its own norms (1e-6), and its
// 4,096-token window and full last layer narrowed to the ring.
[[nodiscard]] inline model::DFlashDraftLayout nemotronCascade3LatencyDraft() {
  constexpr std::array<uint32_t, 6> targetLayers{1, 5, 19, 29, 41, 51};
  return model::draftLayout(model::kNemotronCascade3Layout.hiddenSize,
                            model::kNemotronCascade3Layout.vocabularySize, 5, 4096, 10'000'000.0F, targetLayers,
                            {.query = 32, .kv = 2, .causal = false}, 1e-6);
}

// NVIDIA's Qwen3 DSpark draft of Nemotron 3.5 Lightning
// (nemotron-3.5-lightning/dspark-draft-config.json, its BF16 config without
// the NVFP4 quantization_config): 32 query heads over 2 KV heads, causal in
// its block and over a 1,024-token window with sinks, its own norms (1e-6),
// no convolutions, and a rank-512 Markov head over mask token 990.
[[nodiscard]] inline model::DFlashDraftLayout nemotronLightningDSparkDraft() {
  constexpr std::array<uint32_t, 6> targetLayers{1, 5, 19, 29, 41, 51};
  model::DFlashDraftLayout draft = model::draftLayout(
      model::kNemotronLightningLayout.hiddenSize, model::kNemotronLightningLayout.vocabularySize, 6, 6144, 10'000.0F,
      targetLayers, {.query = 32, .kv = 2, .causal = true}, 1e-6);
  draft.slidingWindow = 1024;
  draft.attentionSinks = true;
  draft.convolutions = false;
  draft.selector = model::DraftSelectorKind::Markov;
  draft.markovRank = 512;
  draft.maskToken = 990;
  return draft;
}

// The vision tower of Qwen3.8-27B, projecting into its hidden width.
[[nodiscard]] constexpr ops::VisionLayout qwen3_8Vision() {
  return {.outputHiddenSize = model::Qwen3_8Layout{}.hiddenSize};
}

} // namespace splash::test
