#include "model/DraftCheckpoint.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/LiLiCorr.h"
#include "model/DFlashDraft.hpp"
#include "model/GgufPreparation.hpp"
#include "model/SafetensorsImage.hpp"

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// Integers, which hold a quantization's codes, or 8-bit floats (F8_E4M3).
bool quantizedStorage(const std::string &dtype) {
  return dtype.starts_with('U') || dtype.starts_with('I') || dtype.starts_with("F8");
}

class Builder {
public:
  Builder(const SafetensorsCheckpoint &checkpoint, std::string name, uint32_t layer, uint32_t type,
          const gguf::PlanOptions &options)
      : checkpoint_(checkpoint), image_(std::move(name), layer, type, false, options.uniformQ4K) {}

  void stored(const std::string &name, const std::vector<uint64_t> &shape) {
    const SourceTensor &tensor = require(name, shape);
    const uint64_t rows = shape.front();
    image_.copy({name, ggml::kBF16, tensor.offset, rows, tensor.bytes / rows, {}, tensor.file});
  }

  // A tensor's BF16 rows as Q8_0 rows (gguf::Conversion::QuantizeQ8_0).
  void quantizedQ8_0(const std::string &name, const std::vector<uint64_t> &shape) {
    const SourceTensor &tensor = require(name, shape);
    image_.copy({name, ggml::kBF16, tensor.offset, shape[0], tensor.bytes / shape[0], {}, tensor.file},
                gguf::Conversion::QuantizeQ8_0);
  }

  // Row `row` of a [rows, width] tensor, as stored: a Qwen3 DSpark's mask
  // embedding, its token table's mask token row.
  void storedRow(const std::string &name, const std::vector<uint64_t> &shape, uint64_t row) {
    const SourceTensor &tensor = require(name, shape);
    if (shape.size() != 2 || row >= shape[0]) throw WeightStoreError("source tensor row is out of range: " + name);
    const uint64_t rowBytes = shape[1] * 2;
    image_.copy({name, ggml::kBF16, tensor.offset + row * rowBytes, 1, rowBytes, {}, tensor.file});
  }

  // A projection of `columns` inputs: its parts' rows in order, af4g64
  // planes of BF16 tensors, or with `fractionalQ4` Q4_K planes of packed INT4
  // modules (safetensors::fractionalQuantized), zero rows padding them to
  // whole plane tiles (a 2688-wide draft's 672 dynamic rows); a part stored
  // the other way is refused.
  void projection(std::initializer_list<std::pair<std::string, uint64_t>> parts, uint64_t columns,
                  bool fractionalQ4 = false) {
    const uint32_t id = fractionalQ4 ? GGUF_FMT_Q4K : GGUF_FMT_AF4G64;
    const QuantFormat &format = kQuantFormats[id];
    std::vector<gguf::TensorRows> sources;
    uint64_t rows = 0;
    for (const auto &[name, count] : parts) {
      if (fractionalQ4) {
        if (checkpoint_.find(name + ".weight"))
          throw WeightStoreError("expected a packed INT4 draft projection: " + name);
        sources.push_back(safetensors::fractionalQuantized(checkpoint_, name, count, columns));
      } else {
        if (checkpoint_.find(name + ".weight_packed") || checkpoint_.find(name + ".weight_scale") ||
            checkpoint_.find(name + ".weight_offset"))
          throw WeightStoreError("expected a BF16 draft projection: " + name);
        const SourceTensor &tensor = require(name + ".weight", {count, columns});
        sources.push_back({.name = name, .type = format.ggml_type, .offset = tensor.offset, .rows = count,
                           .rowBytes = ggufRowBytes(format, columns), .file = tensor.file,
                           .origin = gguf::RowOrigin::QuantizedFloat16, .fileType = ggml::kBF16,
                           .fileRowBytes = columns * 2});
      }
      rows += count;
    }
    gguf::Repack repack = image_.planes(id, gguf::tiledRows(rows), columns, parts.begin()->first);
    repack.sources = std::move(sources);
    image_.repack(std::move(repack));
  }

  [[nodiscard]] gguf::Image finish() { return image_.finish(); }

private:
  // A quantized draft holds no tensor of the release's to read, so its dtype gets a message of its own.
  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape) const {
    const SourceTensor &tensor = checkpoint_.require(name);
    if (tensor.dtype != "BF16")
      throw WeightStoreError("expected a BF16 draft tensor, but " + name + " is " + tensor.dtype +
                             (quantizedStorage(tensor.dtype) ? ", as a draft quantized before stores it" : ""));
    if (tensor.shape != shape) throw WeightStoreError("source tensor shape does not match: " + name);
    return tensor;
  }

  const SafetensorsCheckpoint &checkpoint_;
  gguf::ImageBuilder image_;
};

gguf::Image layerImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout, uint32_t layer,
                       const gguf::PlanOptions &options) {
  Builder b(checkpoint, "layer-" + std::to_string(layer) + ".bin", layer, 0, options);
  const std::string prefix = "layers." + std::to_string(layer) + ".";
  const std::string attention = prefix + "self_attn.";
  const uint64_t hidden = layout.hiddenSize, kv = uint64_t{layout.kvHeads} * layout.attentionHeadDimension;
  const auto convolution = [&](const std::string &name) {
    b.stored(name + ".base_kernel", {SPLASH_DRAFT_CONVOLUTION_STAGES, SPLASH_DRAFT_CONVOLUTION_TAPS, hidden});
    // The checkpoint's draft_dynamic_weights rows, which plane tiles pad to
    // the layout's (a 2688-wide draft's 672 to 704, draft_dynamic_width); a
    // checkpoint of other rows is refused, one of the padded rows held as is.
    const uint64_t weights = draft_dynamic_weights(layout.hiddenSize);
    const SourceTensor *stored = checkpoint.find(name + ".kernel_projection.weight");
    const uint64_t rows = stored && stored->shape.size() == 2 && stored->shape[0] == weights &&
                                  gguf::tiledRows(weights) == layout.dynamicSize
                              ? weights
                              : layout.dynamicSize;
    b.projection({{name + ".kernel_projection", rows}}, hidden);
  };
  b.stored(prefix + "input_layernorm.weight", {hidden});
  if (layout.convolutions) convolution(prefix + "attention_conv");
  b.projection({{attention + "q_proj", layout.attentionSize}, {attention + "k_proj", kv}, {attention + "v_proj", kv}},
               hidden, layout.fractionalQ4);
  b.stored(attention + "q_norm.weight", {layout.attentionHeadDimension});
  b.stored(attention + "k_norm.weight", {layout.attentionHeadDimension});
  // A Qwen3 DSpark names its sinks attention_sink_bias.
  if (layout.attentionSinks)
    b.stored(attention + (layout.markov() ? "attention_sink_bias" : "sinks"),
             {layout.attentionSize / layout.attentionHeadDimension});
  b.projection({{attention + "o_proj", hidden}}, layout.attentionSize, layout.fractionalQ4);
  b.stored(prefix + "post_attention_layernorm.weight", {hidden});
  if (layout.convolutions) convolution(prefix + "mlp_conv");
  b.projection({{prefix + "mlp.gate_proj", layout.intermediateSize}}, hidden, layout.fractionalQ4);
  b.projection({{prefix + "mlp.up_proj", layout.intermediateSize}}, hidden, layout.fractionalQ4);
  b.projection({{prefix + "mlp.down_proj", hidden}}, layout.intermediateSize, layout.fractionalQ4);
  return b.finish();
}

gguf::Image modelImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout,
                       const gguf::PlanOptions &options) {
  Builder b(checkpoint, "model.bin", layout.layers, 1, options);
  const std::string selector = "candidate_selector.";
  const uint64_t hidden = layout.hiddenSize;
  b.projection({{"fc", hidden}}, layout.targetHiddenSize(), layout.fractionalQ4);
  b.stored("hidden_norm.weight", {hidden});
  b.stored("norm.weight", {hidden});
  if (layout.codebooks()) {
    b.projection({{selector + "hidden_projection", layout.selectorRank}}, hidden);
    b.stored(selector + "predecessor_codebook", {layout.vocabularySize, layout.selectorRank});
    b.stored(selector + "successor_codebook", {layout.vocabularySize, layout.selectorRank});
  }
  if (checkpoint.find(kDraftMaskEmbedding)) b.stored(std::string(kDraftMaskEmbedding), {hidden});
  if (layout.markov()) {
    // Its mask embedding, its token table's one trained row (the others are
    // its target's: readDSparkDraftLayout), then its Markov head in
    // loadDFlashDraftWeights' order: markov_w1's rows, gathered, and
    // markov_w2's, multiplied unrounded (or as Q8_0 rows: markovQ8_0).
    if (checkpoint.find(kDraftMaskEmbedding))
      throw WeightStoreError("a Qwen3 DSpark's mask embedding is its token table's row");
    b.storedRow("embed_tokens.weight", {layout.vocabularySize, hidden}, layout.maskToken);
    b.stored("markov_head.markov_w1.weight", {layout.vocabularySize, layout.markovRank});
    if (layout.markovQ8_0)
      b.quantizedQ8_0("markov_head.markov_w2.weight", {layout.vocabularySize, layout.markovRank});
    else
      b.stored("markov_head.markov_w2.weight", {layout.vocabularySize, layout.markovRank});
  }
  if (layout.lilicorr()) {
    // In loadDFlashDraftWeights' order (readLiLiCorr).
    constexpr uint64_t width = SPLASH_LILICORR_HIDDEN;
    const auto linear = [&](const std::string &name, uint64_t rows, uint64_t columns) {
      b.projection({{"lilicorr." + name, rows}}, columns);
      b.stored("lilicorr." + name + ".bias", {rows});
    };
    linear("token_proj", width, hidden);
    linear("pass_proj", width, hidden);
    linear("context_proj", width, hidden);
    b.stored("lilicorr.feature_norm.weight", {SPLASH_LILICORR_FEATURES});
    b.stored("lilicorr.feature_norm.bias", {SPLASH_LILICORR_FEATURES});
    b.stored("lilicorr.feature_up.weight", {width, SPLASH_LILICORR_FEATURES});
    b.stored("lilicorr.feature_up.bias", {width});
    linear("feature_down", width, width);
    b.stored("lilicorr.slot_embedding", {SPLASH_DRAFT_PROPOSAL_TOKENS, width});
    b.stored("lilicorr.rank_embedding", {SPLASH_LILICORR_CANDIDATES, width});
    b.stored("lilicorr.attention_bias", {SPLASH_LILICORR_HEADS, SPLASH_LILICORR_NODES, SPLASH_LILICORR_NODES});
    for (uint32_t i = 0; i < SPLASH_LILICORR_LAYERS; ++i) {
      const std::string prefix = "layers." + std::to_string(i) + ".";
      b.stored("lilicorr." + prefix + "attn_norm", {width});
      linear(prefix + "in_proj", 3 * width, width);
      linear(prefix + "out_proj", width, width);
      b.stored("lilicorr." + prefix + "mlp_norm", {width});
      linear(prefix + "up", SPLASH_LILICORR_MLP, width);
      linear(prefix + "down", width, SPLASH_LILICORR_MLP);
    }
    b.stored("lilicorr.output_norm", {width});
    b.stored("lilicorr.anchor_norm", {width});
    linear("factor_proj", width, 3 * width);
    linear("out_head", width, width);
    linear("in_head", width, width);
    linear("anchor_out_head", width, width);
  }
  return b.finish();
}

} // namespace

std::vector<gguf::Image> planDraftImages(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout) {
  return gguf::planUniformQ4K(readingValues({}), [&](const gguf::PlanOptions &options) {
    std::vector<gguf::Image> images;
    for (uint32_t layer = 0; layer < layout.layers; ++layer)
      images.push_back(layerImage(checkpoint, layout, layer, options));
    images.push_back(modelImage(checkpoint, layout, options));
    return images;
  });
}

uint64_t draftImageBytes(const std::filesystem::path &directory, const DFlashDraftLayout &layout) {
  const SafetensorsCheckpoint checkpoint(directory);
  uint64_t bytes = 0;
  for (const gguf::Image &image : planDraftImages(checkpoint, layout)) bytes += image.bytes;
  return bytes;
}

DraftCheckpointLoader::DraftCheckpointLoader(metal::MetalBackend &backend, WeightImages &images,
                                             const std::filesystem::path &directory, const DFlashDraftLayout &layout)
    : backend_(backend), images_(images), planned_(std::make_shared<Planned>(directory)) {
  planned_->images = planDraftImages(planned_->checkpoint, layout);
  planned_->markov = layout.markov();
}

WeightFile DraftCheckpointLoader::open(size_t index) {
  return loadImage(backend_, images_, "draft/", {planned_, &planned_->images[index]},
                   [planned = planned_] { planned->checkpoint.checkUnchanged(); });
}

WeightFile DraftCheckpointLoader::layer(uint32_t index) {
  if (index >= planned_->images.size() - 1) throw WeightStoreError("draft layer is out of range");
  return open(index);
}

WeightFile DraftCheckpointLoader::model() { return open(planned_->images.size() - 1); }

bool DraftCheckpointLoader::hasMaskEmbedding() const noexcept {
  return planned_->markov || planned_->checkpoint.find(kDraftMaskEmbedding) != nullptr;
}

} // namespace splash::model
