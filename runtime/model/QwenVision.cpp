#include "model/QwenVision.hpp"
#include "Checked.hpp"

#include <string>
#include <utility>

namespace splash::model {
namespace {

// The fork's RADIO tower reads its sections in order (readRadioVision).
ops::DenseWeights readAffine(WeightFile &file, uint32_t outputSize,
                             uint32_t inputSize, std::string_view label) {
  return {
      file.section(checkedMultiply<WeightStoreError>(
                       checkedMultiply<WeightStoreError>(
                           outputSize, inputSize, "vision weight elements"),
                       kBFloat16Bytes, "vision weight bytes"),
                   label),
      file.section(checkedMultiply<WeightStoreError>(
                       outputSize, kBFloat16Bytes, "vision bias bytes"),
                   label),
  };
}

ops::LayerNormWeights readNorm(WeightFile &file, uint32_t width,
                               std::string_view label) {
  const uint64_t bytes = checkedMultiply<WeightStoreError>(
      width, kBFloat16Bytes, "vision norm bytes");
  return {file.section(bytes, label), file.section(bytes, label)};
}

// A bf16 tensor of rows x columns values.
metal::MetalBuffer readTensor(WeightFile &file, uint32_t rows, uint32_t columns, std::string_view label) {
  return file.section(checkedMultiply<WeightStoreError>(
                          checkedMultiply<WeightStoreError>(rows, columns, "vision tensor elements"), kBFloat16Bytes,
                          "vision tensor bytes"),
                      label);
}

} // namespace

ops::VisionWeights readRadioVision(WeightFile &file, const ops::VisionLayout &layout) {
  ops::VisionWeights tensors;
  tensors.layout = layout;
  tensors.blocks.reserve(layout.depth);
  tensors.patchEmbedding = {readTensor(file, layout.hiddenSize, layout.patchDimension, "patch-embed"), {}};
  tensors.positionTable =
      readTensor(file, layout.positionGridSide * layout.positionGridSide, layout.hiddenSize, "position-table");
  tensors.prefixTokens = readTensor(file, layout.prefixTokens, layout.hiddenSize, "prefix-tokens");
  for (uint32_t blockIndex = 0; blockIndex < layout.depth; ++blockIndex) {
    ops::VisionBlock block;
    block.norm1 = readNorm(file, layout.hiddenSize, "norm1");
    block.qkv = readAffine(file, 3 * layout.hiddenSize, layout.hiddenSize, "qkv");
    block.projection = readAffine(file, layout.hiddenSize, layout.hiddenSize, "proj");
    block.norm2 = readNorm(file, layout.hiddenSize, "norm2");
    block.upProjection = readAffine(file, layout.intermediateSize, layout.hiddenSize, "fc1");
    block.downProjection = readAffine(file, layout.hiddenSize, layout.intermediateSize, "fc2");
    tensors.blocks.push_back(std::move(block));
  }
  if (layout.finalNorm) tensors.finalNorm = readNorm(file, layout.hiddenSize, "final-norm");
  tensors.mergerNorm = {readTensor(file, layout.mergedHiddenSize, 1, "merger-norm"), {}};
  tensors.mergerUpProjection = {
      readTensor(file, layout.mergerIntermediateSize, layout.mergedHiddenSize, "merger-fc1"), {}};
  tensors.mergerDownProjection = {
      readTensor(file, layout.outputHiddenSize, layout.mergerIntermediateSize, "merger-fc2"), {}};
  tensors.videoPatchEmbedding = {readTensor(file, layout.hiddenSize, 2 * layout.patchDimension, "video-patch-embed"), {}};
  return tensors;
}

ops::VisionWeights readQwenVision(WeightFile &file, const ops::VisionLayout &layout, const vision::Plan &plan) {
  vision::ImageReader read(file, plan, layout.hiddenSize);
  ops::VisionWeights result;
  result.layout = layout;
  result.patchEmbedding =
      read.affine(layout.hiddenSize, layout.patchDimension, "patch-embed", "v.patch_embd.weight");
  result.positionTable =
      read.values(uint64_t{layout.positionGridSide} * layout.positionGridSide, layout.hiddenSize, "position-table");
  result.blocks.reserve(layout.depth);
  for (uint32_t index = 0; index < layout.depth; ++index) {
    const std::string name = "v.blk." + std::to_string(index) + ".";
    ops::VisionBlock block;
    block.norm1 = read.norm("norm1");
    block.qkv = read.affine(3 * layout.hiddenSize, layout.hiddenSize, "qkv", name + "attn_qkv.weight");
    block.projection = read.affine(layout.hiddenSize, layout.hiddenSize, "proj", name + "attn_out.weight");
    block.norm2 = read.norm("norm2");
    block.upProjection =
        read.affine(layout.paddedIntermediateSize, layout.hiddenSize, "fc1", name + "ffn_up.weight");
    block.downProjection =
        read.affine(layout.hiddenSize, layout.paddedIntermediateSize, "fc2", name + "ffn_down.weight");
    result.blocks.push_back(std::move(block));
  }
  result.mergerNorm = read.norm("merger-norm");
  result.mergerUpProjection =
      read.affine(layout.mergedHiddenSize, layout.mergedHiddenSize, "merger-fc1", "mm.0.weight");
  result.mergerDownProjection =
      read.affine(layout.outputHiddenSize, layout.mergedHiddenSize, "merger-fc2", "mm.2.weight");
  return result;
}

} // namespace splash::model
