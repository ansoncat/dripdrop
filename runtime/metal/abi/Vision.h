#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The epsilon of each vision tower's LayerNorms, which its GGUF must state:
// Qwen3.5's and Inkling 2's; unsuffixed, as SPLASH_RMS_EPSILON.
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
// The base of Inkling 2's axial RoPE, transformers' default, which a
// config states only as rope_parameters.rope_theta.
#define SPLASH_INKLING_VISION_ROPE_THETA 10000.0
// Muse Glimmer 1.5's LayerNorms' epsilon, which its mmproj states, and its
// axial RoPE's base, which its projector type fixes and its config states as
// rope_parameters.rope_theta.
#define SPLASH_MUSE_GLIMMER_VISION_NORM_EPSILON 1e-5
#define SPLASH_MUSE_GLIMMER_VISION_ROPE_THETA 10000.0

struct VisionGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
};

static_assert(sizeof(VisionGridParams) == 8,
              "Vision grid parameters are 8 bytes on both sides");

// Muse Glimmer's patchify and merge: its grid in patches, the frames its
// pixels hold (an image's one, which fills both temporal slots of a patch,
// or a video group's two, one a slot) and the pool of a video's group (1 for
// an image), averaging pool x pool patches before the merge.
struct MuseGlimmerGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t frames;
  uint32_t pool;
};

static_assert(sizeof(MuseGlimmerGridParams) == 16,
              "Muse Glimmer grid parameters are 16 bytes on both sides");

// Inkling 2's patchify: its grid in patches and the image's own pixels at its
// top left; the rest is its padding, which the encoder takes as the reference
// pads it (-1 on the 0-255 scale), where the frame's bytes hold zero.
struct InklingPatchifyParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t content_height;
  uint32_t content_width;
};

static_assert(sizeof(InklingPatchifyParams) == 16,
              "Inkling patchify parameters are 16 bytes on both sides");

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
