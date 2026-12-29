#pragma once

#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// The quantized type of an mmproj's matrices, but for its blocks' MLP down, whose rows of 4304 values are not whole
// blocks of 32.
inline constexpr uint32_t kQwenVisionFormats[] = {GGUF_FMT_Q80};

// The Qwen targets share one vision-tower architecture. Its language
// projection width belongs to VisionLayout, so its image is independent of a
// particular text model; the loader validated the width the family's layout
// states. Its weights as views of the image, written from `plan`
// (VisionLoader.cpp), in the image's order.
[[nodiscard]] ops::VisionWeights readQwenVision(WeightFile &file, const ops::VisionLayout &layout,
                                                const vision::Plan &plan);
// RADIO's (Nemotron 3.5), in the order VisionLoader.cpp plans them
// (planRadio): no patch or merger biases, the prefix tokens after the
// positions, the merger's RMS weight alone, and the video patch embedding
// last.
[[nodiscard]] ops::VisionWeights readRadioVision(WeightFile &file, const ops::VisionLayout &layout);

} // namespace splash::model
