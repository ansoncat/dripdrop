#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/DenseAttention.hpp"
#include "ops/DenseLinear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace splash::ops {

inline constexpr uint64_t kBf16Bytes = 2, kFloatBytes = 4;

// The fork adds Nemotron 3.5's RADIO (ops::Vision's own branch, on the fork's kernels).
enum class VisionTower : uint8_t { Qwen, Inkling, MuseGlimmer, Pixtral, Radio };

// A vision tower's geometry. The defaults are Qwen3.5's 27 blocks;
// outputHiddenSize, the width of the text model its merger projects into, is
// each family's, its target's hidden size (visionLayout), and a family's
// layout names its tower (QwenHybridLayout::visionTower; Nemotron's is
// kRadioVisionLayout). paddedPatchDimension is the patch embedding's input
// width as its image stores it, padded with zero columns to whole GEMM chunks
// of 128.
// projectorHiddenSize is the width between a projector's matrices where it
// has three (Muse Glimmer's), 0 for a merger of two. videoPool is the side of
// the average pool a tower that takes a video applies to each of its
// temporal groups' patch grids after its last LayerNorm, before the merge
// (Muse Glimmer's 2: video_compression_ratio 4; RADIO's 1, a tubelet of two
// frames into one grid's tokens), 0 for a tower of images alone.
struct VisionLayout final {
  VisionTower tower = VisionTower::Qwen;
  uint32_t depth = 27;
  uint32_t hiddenSize = 1152;
  uint32_t patchDimension = 1536;
  // With zero columns up to whole GEMM chunks.
  uint32_t paddedPatchDimension = 1536;
  uint32_t intermediateSize = 4304;
  uint32_t paddedIntermediateSize = 4352;
  uint32_t mergedHiddenSize = 4608;
  // The text model's hidden size.
  uint32_t outputHiddenSize = 0;
  uint32_t heads = 16;
  uint32_t headDimension = 72;
  // Of a learned table; 0 for a tower without one.
  uint32_t positionGridSide = 48;
  uint32_t patchSize = 16;
  uint32_t spatialMerge = 2;
  // Learned tokens the tower attends with the patches and drops before the
  // merger (RADIO's cls and registers).
  uint32_t prefixTokens = 0;
  // The merger's up-projection width.
  uint32_t mergerIntermediateSize = 4608;
  // RADIO's final LayerNorm (v.post_ln) on the residual before the merger
  // (Nemotron 3.5 Super's tower; Bolt's has none).
  bool finalNorm = false;
  uint32_t projectorHiddenSize = 0;
  // The side of the average pool over a video's patch grids; 0 for a tower of images alone.
  uint32_t videoPool = 0;
  // Whether a token of the text model's stands between two rows of an image's.
  bool rowBreaks = false;

  bool operator==(const VisionLayout &) const = default;
};

// RADIO (C-RADIO ViT-H/16): 32 blocks 1280 wide, 16 heads of 80, MLP 5120,
// single-frame 768-value patches, a 128x128 position table, 10 prefix tokens,
// and a merger of RMS norm, 5120 -> 20480, ReLU squared, -> output.
inline constexpr VisionLayout kRadioVisionLayout{.tower = VisionTower::Radio,
                                                 .depth = 32,
                                                 .hiddenSize = 1280,
                                                 .patchDimension = 768,
                                                 .paddedPatchDimension = 768,
                                                 .intermediateSize = 5120,
                                                 .paddedIntermediateSize = 5120,
                                                 .mergedHiddenSize = 5120,
                                                 .outputHiddenSize = 0,
                                                 .heads = 16,
                                                 .headDimension = 80,
                                                 .positionGridSide = 128,
                                                 .patchSize = 16,
                                                 .spatialMerge = 2,
                                                 .prefixTokens = 10,
                                                 .mergerIntermediateSize = 20480,
                                                 .videoPool = 1};
// Whether a layout is RADIO's, whatever text model it projects into.
[[nodiscard]] constexpr bool isRadioVision(VisionLayout layout) noexcept {
  layout.outputHiddenSize = 0;
  layout.finalNorm = false;
  return layout == kRadioVisionLayout;
}

// The Nemotron fork's names for the shared dense weights (DenseLinear.hpp,
// Normalization.hpp), which RADIO's own kernels read; its bias-free ones
// leave the bias empty.
using VisionAffine = DenseWeights;
using VisionNorm = LayerNormWeights;

// Inkling 2's tower (clip.vision.projector_type inkling2v): 23 blocks of
// width 1024, 16 heads of 64, an MLP of 4096, 20-pixel RGB patches (1200
// values, stored padded to 1280), a learned 32x32 position grid, and a 2x2
// merge into a projector whose hidden width is the merged one, 4096.
inline constexpr VisionLayout kInklingVisionLayout{.tower = VisionTower::Inkling,
                                                   .depth = 23,
                                                   .hiddenSize = 1024,
                                                   .patchDimension = 1200,
                                                   .paddedPatchDimension = 1280,
                                                   .intermediateSize = 4096,
                                                   .paddedIntermediateSize = 4096,
                                                   .mergedHiddenSize = 4096,
                                                   .heads = 16,
                                                   .headDimension = 64,
                                                   .positionGridSide = 32,
                                                   .patchSize = 20,
                                                   .spatialMerge = 2};

// The tower of clip.vision.projector_type muse-glimmer-1.5.
inline constexpr VisionLayout kMuseGlimmerVisionLayout{.tower = VisionTower::MuseGlimmer,
                                                       .depth = 50,
                                                       .hiddenSize = 1536,
                                                       .patchDimension = 1176,
                                                       .paddedPatchDimension = 1280,
                                                       .intermediateSize = 8960,
                                                       .paddedIntermediateSize = 8960,
                                                       .mergedHiddenSize = 6144,
                                                       .heads = 16,
                                                       .headDimension = 96,
                                                       .positionGridSide = 32,
                                                       .patchSize = 14,
                                                       .spatialMerge = 2,
                                                       .projectorHiddenSize = 4096,
                                                       .videoPool = 2};

// The tower of clip.projector_type pixtral with a patch merger. Its first projector matrix merges four patches.
inline constexpr VisionLayout kPixtralVisionLayout{.tower = VisionTower::Pixtral,
                                                   .depth = 30,
                                                   .hiddenSize = 2048,
                                                   .patchDimension = 588,
                                                   .paddedPatchDimension = 640,
                                                   .intermediateSize = 6144,
                                                   .paddedIntermediateSize = 6144,
                                                   .mergedHiddenSize = 8192,
                                                   .heads = 16,
                                                   .headDimension = 128,
                                                   .positionGridSide = 0,
                                                   .patchSize = 14,
                                                   .spatialMerge = 2,
                                                   .projectorHiddenSize = 2048,
                                                   .rowBreaks = true};

// Whether a Muse Glimmer block attends the whole image instead of each window.
[[nodiscard]] constexpr bool museGlimmerAttendsWhole(uint32_t block, uint32_t depth) noexcept {
  return (block + 1) % 4 == 0 || block == depth - 1;
}

[[nodiscard]] constexpr VisionLayout visionLayout(VisionTower tower, uint32_t outputHiddenSize) noexcept {
  VisionLayout layout = tower == VisionTower::Inkling       ? kInklingVisionLayout
                        : tower == VisionTower::MuseGlimmer ? kMuseGlimmerVisionLayout
                        : tower == VisionTower::Pixtral     ? kPixtralVisionLayout
                        : tower == VisionTower::Radio       ? kRadioVisionLayout
                                                            : VisionLayout{};
  layout.outputHiddenSize = outputHiddenSize;
  return layout;
}

// Whether the tower's kernels encode this layout, for a text model of any width; Muse Glimmer's take any depth and
// projector width.
[[nodiscard]] constexpr bool kernelsTake(const VisionLayout &layout) noexcept {
  VisionLayout kernels = visionLayout(layout.tower, layout.outputHiddenSize);
  if (layout.tower == VisionTower::MuseGlimmer && layout.depth && layout.projectorHiddenSize) {
    kernels.depth = layout.depth;
    kernels.projectorHiddenSize = layout.projectorHiddenSize;
  }
  // RADIO's kernels take its final norm or none (Super's or Bolt's tower).
  if (layout.tower == VisionTower::Radio) kernels.finalNorm = layout.finalNorm;
  return layout.outputHiddenSize && layout == kernels;
}

// bf16, or projections as their source quantizes them. The members with initializers belong to some towers alone:
// `values` where q and k are stored apart from v, `gateProjection` for a gated MLP. An RMS norm has no bias.
struct VisionBlock final {
  LayerNormWeights norm1;
  DenseWeights qkv;
  DenseWeights projection;
  LayerNormWeights norm2;
  DenseWeights upProjection;
  DenseWeights downProjection;
  DenseWeights values{};
  DenseWeights gateProjection{};
};

// A tower's weights, bf16 but for an Inkling projector's Q8_0 projections
// and a Muse Glimmer projector's Q4_1 and Q8_0 ones.
// Qwen's merger norms the blocks' output
// (mergerNorm). Inkling's prepends a class token, its embedding and its
// position as two rows (classToken), and norms the embeddings before the
// blocks (inputNorm); its merger projections have zero biases, as its patch
// embedding has, and its image stores them so. Muse Glimmer's norms the
// embeddings before the blocks and their output after them (inputNorm,
// mergerNorm), and its projector has a matrix between the merger's two
// (mergerHiddenProjection), all three with zero biases. RADIO's patch
// embedding and merger have no biases (their bias buffers stay empty), and
// its merger norm is an RMS weight per merged value (mergerNorm.weight, no
// bias).
struct VisionWeights final {
  VisionLayout layout;
  DenseWeights patchEmbedding;
  metal::MetalBuffer positionTable;
  std::vector<VisionBlock> blocks;
  VisionNorm mergerNorm;
  VisionNorm finalNorm = {}; // RADIO's, when its layout has one
  // RADIO's video patch embedding, two frames of patches wide (no bias).
  VisionAffine videoPatchEmbedding = {};
  VisionAffine mergerUpProjection;
  VisionAffine mergerDownProjection;
  metal::MetalBuffer prefixTokens = {};
  metal::MetalBuffer classToken{};
  // Norms the embeddings before the blocks.
  LayerNormWeights inputNorm{};
  DenseWeights mergerHiddenProjection{};
};

// The protocol's defaults for RGB pixels in square patches, and the most patches of an image.
inline constexpr uint32_t kImagePatchPixels = 16;
inline constexpr uint32_t kImageChannels = 3;
inline constexpr uint32_t kMaximumImagePatches = 16384;
// The frames that a tower which takes video embeds into each patch.
inline constexpr uint32_t kVideoGroupFrames = 2;
static_assert(kMuseGlimmerVisionLayout.patchDimension == kImageChannels * kVideoGroupFrames *
                                                             kMuseGlimmerVisionLayout.patchSize *
                                                             kMuseGlimmerVisionLayout.patchSize,
              "a Muse Glimmer patch holds a video group's frames");
[[nodiscard]] constexpr uint64_t imagePixelBytes(uint32_t gridHeight, uint32_t gridWidth,
                                                 uint32_t patchPixels) noexcept {
  return uint64_t{gridHeight} * patchPixels * gridWidth * patchPixels * kImageChannels;
}
// Sides are in patches and multiples of 2 * pool; a merged token covers 4 * pool * pool patches, row-major. Two frames
// are a video's temporal group.
struct ImageGrid final {
  uint32_t height = 0;
  uint32_t width = 0;
  // The image's own pixels at its top left, before the padding to whole tokens; zero means the whole grid.
  uint32_t contentHeight = 0;
  uint32_t contentWidth = 0;
  // Frames lie back to back; an image has one frame and a pool of 1.
  uint32_t frames = 1;
  uint32_t pool = 1;

  // The bound on the pool keeps 2 * pool from wrapping to 0.
  [[nodiscard]] bool valid() const noexcept {
    if (!frames || frames > kVideoGroupFrames || !pool || pool > kMaximumImagePatches || (frames == 1 && pool != 1))
      return false;
    const uint32_t unit = 2 * pool;
    return height >= unit && width >= unit && height % unit == 0 && width % unit == 0;
  }
  // 64 bits, so that a grid past a patch limit cannot wrap under it.
  [[nodiscard]] uint64_t patches() const noexcept {
    return uint64_t{height} * width;
  }
  [[nodiscard]] uint32_t mergedWidth() const noexcept { return width / (2 * pool); }
  [[nodiscard]] uint32_t mergedTokens() const noexcept {
    return (height / (2 * pool)) * mergedWidth();
  }
  // The tokens of the prompt it fills: with `rowBreaks` one more stands between two rows of merged tokens.
  [[nodiscard]] uint32_t promptTokens(bool rowBreaks) const noexcept {
    return mergedTokens() + (rowBreaks ? height / (2 * pool) - 1 : 0);
  }
  // Over all frames, in patches of `patchPixels` a side.
  [[nodiscard]] uint64_t pixelBytes(uint32_t patchPixels) const noexcept {
    return imagePixelBytes(height, width, patchPixels) * frames;
  }
};

// Throws unless the count is a positive multiple of four.
void requireEncoderPatches(uint32_t maximumPatches);

// An encoder's scratch tensors in one allocation, each on whole pages. New buffers are zero-filled, so the padding
// rows that whole tiles read start finite.
class ScratchArena final {
public:
  // Throws on overflow.
  [[nodiscard]] static uint64_t bytes(std::span<const uint64_t> sizes);

  ScratchArena() = default;
  ScratchArena(metal::MetalBackend &backend, std::span<const uint64_t> sizes);

  [[nodiscard]] const metal::MetalBuffer &operator[](uint32_t tensor) const noexcept { return views_[tensor]; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return arena_.allocatedBytes(); }

private:
  metal::MetalBuffer arena_;
  std::vector<metal::MetalBuffer> views_;
};

// A run of a tower's blocks. The first run embeds the patches before its blocks, the last projects the rows after them.
struct EncoderBlocks final {
  uint32_t first = 0;
  uint32_t end = 0;
};

// encode() appends one image's dispatches, from uint8 RGB pixels to a bf16 row of layout.outputHiddenSize per merged
// token, on one scratch arena for up to maximumPatches. An image may take several commands, each a run of blocks, while
// no other image is encoded: the arena holds its rows between them.
class ImageEncoder {
public:
  virtual ~ImageEncoder() = default;

  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);
  // Throws unless the weights are complete for the tower their layout names.
  [[nodiscard]] static std::shared_ptr<ImageEncoder> make(metal::MetalBackend &backend, const VisionWeights &model,
                                                          uint32_t maximumPatches);
  // Creates the pipelines for an image of any size without encoding one; none for a layout the kernels do not take.
  static void preparePipelines(metal::MetalBackend &backend, const VisionWeights &model);

  [[nodiscard]] virtual uint64_t arenaBytes() const noexcept = 0;
  [[nodiscard]] virtual uint32_t maximumPatches() const noexcept = 0;
  virtual void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
                      const metal::MetalBuffer &embeddings, EncoderBlocks blocks) const = 0;
};

// The products of one block's matrices and attention, which an image's time goes by.
[[nodiscard]] double blockProducts(const VisionLayout &layout, ImageGrid grid) noexcept;

class Vision final : public ImageEncoder {
public:
  [[nodiscard]] static uint64_t
  scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);
  // Embedding buffers are written in whole merger tiles (RADIO's GEMMs write
  // whole 32-row tiles): the caller allocates this many rows of
  // layout.outputHiddenSize bf16 values per image.
  [[nodiscard]] static uint32_t embeddingRows(ImageGrid grid) noexcept;

  Vision(metal::MetalBackend &backend, const VisionWeights &model,
         uint32_t maximumPatches);
  Vision(const Vision &) = delete;
  Vision &operator=(const Vision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept override {
    return arena_.allocatedBytes();
  }
  [[nodiscard]] uint32_t maximumPatches() const noexcept override {
    return maximumPatches_;
  }

  void encode(metal::CommandGraph &graph, ImageGrid grid,
              const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings, EncoderBlocks blocks) const override;

private:
  enum class Scratch : uint32_t {
    Patches,
    RopeCos,
    RopeSin,
    Hidden,
    Normalized,
    Qkv,
    Intermediate,
    Queries,
    Keys,
    Values,
    Attention, // RADIO's vision_attention_d80 output, before its gather
    Context,
    Count,
  };

  [[nodiscard]] const metal::MetalBuffer &scratch(Scratch tensor) const noexcept {
    return arena_[static_cast<uint32_t>(tensor)];
  }
  // RADIO's encoder on the Nemotron fork's own kernels (Vision.cpp).
  void encodeRadio(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
                   const metal::MetalBuffer &embeddings) const;
  void addGemm(metal::CommandGraph &graph, const char *pipeline,
               const metal::MetalBuffer &input,
               const VisionAffine &weights,
               const metal::MetalBuffer &output,
               const metal::MetalBuffer &residual, uint32_t outputSize,
               uint32_t inputSize, uint32_t rows, uint32_t tileRows,
               uint32_t tileColumns) const;
  void addNorm(metal::CommandGraph &graph, const metal::MetalBuffer &input,
               const VisionNorm &weights,
               const metal::MetalBuffer &output, uint32_t rows) const;

  const VisionWeights &model_;
  uint32_t maximumPatches_ = 0;
  bool radio_ = false;
  DenseLinear dense_;
  DenseAttention attention_;
  ScratchArena arena_;
  metal::MetalBuffer zeros_;
};

// EVS over a pruned video's tubelets (model::ImageSpan::pruned), from their
// encoded rows (Vision::encode, Vision::embeddingRows(grid) rows apart) and
// the bf16 rows of the text between them to the span's rows: the `kept`
// least redundant tubelet rows in order, each tubelet's after the text that
// precedes it (`cuts`, a u32 per tubelet), as the processor drops the pruned
// rows of the prompt it widened.
struct VideoPruningShape final {
  uint32_t tubelets = 0;
  ImageGrid grid;
  uint32_t width = 0;
  uint32_t kept = 0;
  uint32_t textTokens = 0;
};

class VideoPruning final {
public:
  // The f32 dissimilarities and u32 keep flags, one per tubelet row.
  [[nodiscard]] static uint64_t flagBytes(const VideoPruningShape &shape) noexcept;
  static void add(metal::CommandGraph &graph, const VideoPruningShape &shape,
                  const metal::MetalBuffer &encoded, const metal::MetalBuffer &text,
                  const metal::MetalBuffer &cuts, const metal::MetalBuffer &dissimilarity,
                  const metal::MetalBuffer &keep, const metal::MetalBuffer &output);
};

} // namespace splash::ops
