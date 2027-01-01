#include "model/NemoChonk.hpp"

#include "model/QwenTargetLoader.hpp"

#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace splash::model {
namespace {

constexpr uint32_t kStreams = NemoChonkLayout::kStreams;

metal::MetalBuffer readFactors(WeightFile &file, uint32_t count, std::string_view label) {
  return file.section(count * kFloat32Bytes, label);
}

ops::LayerNormWeights readLayerNorm(WeightFile &file, uint32_t width, std::string_view label) {
  const metal::MetalBuffer weight = file.section(width * kBFloat16Bytes, label);
  return {weight, file.section(width * kBFloat16Bytes, label)};
}

NemoChonkDeltaWeights readDeltaProduct(WeightFile &file, const BlockTargetFormat &format,
                                       const NemoChonkLayout &layout) {
  const ops::DeltaProductShape &shape = layout.deltaProduct;
  NemoChonkDeltaWeights delta;
  delta.inputProjection = format.fused(file, shape.packedWidth, layout.hiddenSize,
                                       {{"delta-qkvz", shape.channels() + shape.outputWidth()}, "delta-beta-alpha"});
  delta.inputProjection.bf16Inputs = true;
  delta.rule.convolution =
      file.section(uint64_t{shape.channels()} * kGdnConvolutionTaps * kBFloat16Bytes, "delta-convolution");
  delta.rule.decay = file.section(shape.heads * kFloat32Bytes, "delta-decay");
  delta.rule.timeBias = file.section(shape.heads * kFloat32Bytes, "delta-time-bias");
  delta.rule.norm = format.norm(file, shape.outputWidth(), "delta-norm");
  delta.outputProjection = format.projection(file, layout.hiddenSize, shape.outputWidth(), "delta-output");
  delta.outputProjection.bf16Inputs = true;
  return delta;
}

NemoChonkAttentionWeights readAttention(WeightFile &file, const BlockTargetFormat &format,
                                        const NemoChonkLayout &layout) {
  const uint32_t packedWidth = layout.attention().packedWidth();
  NemoChonkAttentionWeights attention;
  attention.inputProjection = format.fused(file, packedWidth, layout.hiddenSize, {{"attn-qkv", packedWidth}});
  attention.inputProjection.int8BySegment = true;
  attention.indexer.queryNorm = readLayerNorm(file, layout.hiddenSize, "indexer-query-norm");
  attention.indexer.query = readFloatSegment(file, "indexer-query");
  attention.indexer.key = readFloatSegment(file, "indexer-key");
  attention.indexer.keyNorm = readLayerNorm(file, layout.indexerHeadDimension, "indexer-key-norm");
  attention.indexer.headWeights = readFloatSegment(file, "indexer-head-weights");
  attention.outputProjection = format.projection(file, layout.hiddenSize, layout.attentionWidth, "attention-output");
  return attention;
}

// A block's image, in its order (NemoChonkGguf.cpp).
NemoChonkLayerWeights readLayer(WeightFile &file, const BlockTargetFormat &format, const NemoChonkLayout &layout,
                                const MoeExperts &experts, uint32_t block) {
  const uint32_t hidden = layout.hiddenSize, latent = layout.sizes.latentSize;
  const bool mtp = block == layout.layers;
  NemoChonkLayerWeights layer;
  if (!mtp) layer.mixerRead = readFactors(file, kStreams, "mixer-read");
  layer.mixerNorm = format.norm(file, hidden, "mixer-norm");
  if (mtp || layout.isFullAttentionLayer(block)) layer.mixer = readAttention(file, format, layout);
  else layer.mixer = readDeltaProduct(file, format, layout);
  if (!mtp) layer.mixerWrite = readFactors(file, 2 * kStreams, "mixer-write");
  const bool mixes = mtp || layout.mixes(block);
  if (!mixes && !layout.dense(block)) return layer;
  if (!mtp) layer.ffnRead = readFactors(file, kStreams, "ffn-read");
  layer.ffnNorm = format.norm(file, hidden, "ffn-norm");
  if (!mtp) layer.ffnWrite = readFactors(file, 2 * kStreams, "ffn-write");
  const uint32_t width = mixes ? layout.expertIntermediateSize : layout.intermediateSize;
  NemoChonkFfnWeights &ffn = layer.ffn.emplace();
  ffn.up = format.projection(file, width, hidden, "ffn-up");
  ffn.down = format.projection(file, hidden, width, "ffn-down");
  if (!mixes) return layer;
  NemoChonkMixtureWeights &mixture = layer.mixture.emplace();
  if (!mtp) {
    mixture.read = readFactors(file, kStreams, "mixture-read");
    mixture.norm = format.norm(file, hidden, "mixture-norm");
  }
  mixture.latentDown = format.projection(file, latent, hidden, "latent-down");
  mixture.latentUp = format.projection(file, hidden, latent, "latent-up");
  mixture.latentDown.bf16Inputs = mixture.latentUp.bf16Inputs = true;
  mixture.routedNorm = format.norm(file, latent, "routed-norm");
  mixture.experts = readMoeBlock(file, layout, experts, mtp ? 0 : layout.moeBlock(block));
  return layer;
}

} // namespace

bool nemochonkMtp() noexcept { return nemochonkMtpDepth() != 0; }

uint32_t nemochonkMtpDepth() noexcept {
  const char *value = std::getenv("SPLASH_NEMOCHONK_MTP");
  if (!value || value[0] < '1' || value[0] > '9' || value[1]) return 0;
  return static_cast<uint32_t>(value[0] - '0');
}

void requireQwenLayout(const NemoChonkLayout &layout) {
  if (!layout.sizes.valid()) throw WeightStoreError("NemoChonk layout is inconsistent");
}

NemoChonkWeights loadTargetWeights(metal::MetalBackend &backend, NemoChonkLayout layout, const QwenTargetFiles &files) {
  return loadQwenTarget<NemoChonkWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &experts) {
        NemoChonkWeights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        for (uint32_t block = 0; block < layout.layers; ++block) {
          WeightFile file = loader.layer(block);
          result.layers.push_back(readLayer(file, format, layout, experts, block));
          result.files.push_back(file.finish());
        }
        readQwenTargetHead(result, layout, loader, format, [&](WeightFile &file) {
          result.headRead = readFactors(file, kStreams, "head-read");
        });
        if (std::optional<WeightFile> file = loader.image("mtp.bin")) {
          NemoChonkMtpWeights &mtp = result.mtp.emplace();
          const uint32_t hidden = layout.hiddenSize;
          mtp.tokenNorm = format.norm(*file, hidden, "mtp-token-norm");
          mtp.hiddenNorm = format.norm(*file, hidden, "mtp-hidden-norm");
          mtp.project = format.projection(*file, hidden, 2 * hidden, "mtp-project");
          mtp.block = readLayer(*file, format, layout, {.resident = residentExpertSlots(backend, layout.experts)},
                                layout.layers);
          mtp.headNorm = format.norm(*file, hidden, "mtp-head-norm");
          result.files.push_back(file->finish());
        }
        return result;
      });
}

} // namespace splash::model
