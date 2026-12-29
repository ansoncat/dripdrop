#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// LayerNorm epsilons, unsuffixed as SPLASH_RMS_EPSILON.
#define SPLASH_VISION_NORM_EPSILON 1e-6
// The epsilon of RADIO's merger RMS norm (HF's projector default; the
// mmproj does not state it).
#define SPLASH_VISION_MERGER_RMS_EPSILON 1e-5

struct VisionGemmParams {
  uint32_t output_size;
  uint32_t input_size;
};

static_assert(sizeof(VisionGemmParams) == 8,
              "Vision GEMM parameters are 8 bytes on both sides");

struct VisionNormParams {
  uint32_t width;
};

static_assert(sizeof(VisionNormParams) == 4,
              "Vision LayerNorm parameters are 4 bytes on both sides");
#define SPLASH_INKLING_VISION_NORM_EPSILON 1e-5
#define SPLASH_MUSE_GLIMMER_VISION_NORM_EPSILON 1e-5
// The bases of the axial RoPE.
#define SPLASH_INKLING_VISION_ROPE_THETA 10000.0
#define SPLASH_MUSE_GLIMMER_VISION_ROPE_THETA 10000.0
#define SPLASH_PIXTRAL_VISION_ROPE_THETA 10000.0
// CLIP's normalization of pixels in [0, 1], by channel.
#define SPLASH_PIXTRAL_VISION_MEAN {0.48145466, 0.4578275, 0.40821073}
#define SPLASH_PIXTRAL_VISION_DEVIATION {0.26862954, 0.26130258, 0.27577711}

struct VisionGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
};

static_assert(sizeof(VisionGridParams) == 8,
              "Vision grid parameters are 8 bytes on both sides");

// Grid in patches; frames: 1 for an image, which fills both temporal slots, or
// 2; pool x pool patches are averaged before the merge.
struct MuseGlimmerGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t frames;
  uint32_t pool;
};

static_assert(sizeof(MuseGlimmerGridParams) == 16,
              "Muse Glimmer grid parameters are 16 bytes on both sides");

// Grid in patches; the content's pixels lie at its top left and the rest is padding, -1 on the 0-255 scale.
struct InklingPatchifyParams {
  uint32_t grid_width;
  uint32_t content_height;
  uint32_t content_width;
};

static_assert(sizeof(InklingPatchifyParams) == 12,
              "Inkling patchify parameters are 12 bytes on both sides");

struct VisionQkvParams {
  uint32_t tokens;
  uint32_t padded_tokens;
};

static_assert(sizeof(VisionQkvParams) == 8,
              "Vision QKV parameters are 8 bytes on both sides");

// Query rows of one head a vision_attention threadgroup takes, and its
// threads: four simdgroups whose softmax gives each row four lanes; a
// static_assert in shared/vision.metal ties the two literals together.
#define SPLASH_VISION_ATTENTION_ROWS 32u
#define SPLASH_VISION_ATTENTION_THREADS 128u

struct VisionAttentionParams {
  uint32_t tokens;
  uint32_t padded_tokens;
  float scale;
};

static_assert(sizeof(VisionAttentionParams) == 12,
              "Vision attention parameters are 12 bytes on both sides");

// A pruned video's EVS (ops::VideoPruning): `tubelets` tubelets of `rows`
// merged rows each, `stride` rows apart in the encoded rows, `width` bf16
// values wide; it keeps `kept` rows and lays them out among `text_tokens`
// text rows.
struct VideoPruningParams {
  uint32_t tubelets;
  uint32_t rows;
  uint32_t stride;
  uint32_t width;
  uint32_t kept;
  uint32_t text_tokens;
};

static_assert(sizeof(VideoPruningParams) == 24,
              "Video pruning parameters are 24 bytes on both sides");
