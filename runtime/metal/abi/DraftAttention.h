#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#include "metal/abi/ExecutionGeometry.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The draft attentions the kernels are compiled for, the only ones
// ops::DraftAttention accepts, each of 128-dimension heads, as
// X(query heads, KV heads, suffix, KV suffix): the suffix ends the names of a
// pair's kernels and the KV suffix those of its context writers, which read
// the KV heads alone. 32 query heads over 8 KV heads (a q|k|v row of 6144
// values, an attention row of 4096), 16 over 2 (2560 and 2048) and 32 over 2
// (4608 and 4096, Nemotron-Labs Cascade-3's DFlash2 draft's). The
// attention core runs four query heads of one KV head over the eight query
// rows together, as 32 attention rows, a query group: a KV head of 32/8 is
// one group, one of 16/2 two, one of 32/2 four. The first pair is
// SPLASH_DRAFT_QUERY_HEADS over SPLASH_DRAFT_KV_HEADS, a draft's unless its
// config states others. Every pair's kernels that compute the q/k norms and
// its context writers are compiled for norms of epsilon 1e-5 as well as
// SPLASH_RMS_EPSILON (_e5 after their names, metal/abi/ExecutionGeometry.h),
// for a draft whose family states it.
#define SPLASH_DRAFT_HEAD_PAIRS(X) X(32u, 8u, , ) X(16u, 2u, _q16kv2, _kv2) X(32u, 2u, _q32kv2, _kv2)
// The context writers' KV heads, each once, as X(KV heads, KV suffix): those
// of the pairs above, whose pairs of one KV head count share their writers.
#define SPLASH_DRAFT_CONTEXT_KV_HEADS(X) X(8u, ) X(2u, _kv2)
#define SPLASH_DRAFT_QUERY_HEADS 32u
#define SPLASH_DRAFT_KV_HEADS 8u
#define SPLASH_DRAFT_HEAD_DIMENSION 128u
#define SPLASH_DRAFT_ATTENTION_ROWS 32u
inline constexpr uint32_t draft_attention_width(uint32_t query_heads) {
  return query_heads * SPLASH_DRAFT_HEAD_DIMENSION;
}
inline constexpr uint32_t draft_qkv_width(uint32_t query_heads, uint32_t kv_heads) {
  return (query_heads + 2u * kv_heads) * SPLASH_DRAFT_HEAD_DIMENSION;
}
inline constexpr uint32_t draft_query_groups(uint32_t query_heads, uint32_t rows) {
  return query_heads * rows / SPLASH_DRAFT_ATTENTION_ROWS;
}
inline constexpr bool draft_heads_compiled(uint32_t query_heads, uint32_t kv_heads) {
#define SPLASH_DRAFT_HEADS_MATCH(q, kv, suffix, kv_suffix) (query_heads == q && kv_heads == kv) ||
  return SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_HEADS_MATCH) false;
#undef SPLASH_DRAFT_HEADS_MATCH
}

// The dynamic convolutions of a draft layer (draft_conv), each run in two
// stages, before its attention or MLP and after it with the residual: a
// stage weighs a channel's row and the row before it, its two taps, each by
// a base weight plus the dynamic weight of the channel's group of 16
// channels. The draft projects every row's dynamic weights, for each stage,
// tap and group of a `hidden`-wide layer (draft_dynamic_weights, the
// checkpoint's kernel_projection rows), in rows of draft_dynamic_width: those
// padded to whole 64-row plane tiles (QUANT_TILE_ROWS), whose zero rows
// project values no stage reads. Only a 2688-wide draft's 672 pad (to 704).
#define SPLASH_DRAFT_CONVOLUTION_STAGES 2u
#define SPLASH_DRAFT_CONVOLUTION_TAPS 2u
#define SPLASH_DRAFT_CONVOLUTION_GROUP 16u
inline constexpr uint32_t draft_dynamic_weights(uint32_t hidden) {
  return SPLASH_DRAFT_CONVOLUTION_STAGES * SPLASH_DRAFT_CONVOLUTION_TAPS *
         (hidden / SPLASH_DRAFT_CONVOLUTION_GROUP);
}
inline constexpr uint32_t draft_dynamic_width(uint32_t hidden) {
  return (draft_dynamic_weights(hidden) + 63u) / 64u * 64u;
}

// Per-lane arrays hold the dispatch's lanes; entries past them are unread.

// `finish` is the second stage, with the residual; `hidden` is a whole number of convolution groups.
struct DraftConvBatchParams {
  uint32_t finish;
  uint32_t hidden;
  uint32_t rows;
};

static_assert(sizeof(DraftConvBatchParams) == 12,
              "Draft convolution parameters are 12 bytes on both sides");

// The last of a query group's `splits` also attends the current rows. value_stride stays a run-time value:
// compiled in, the split kernel returns wrong rows under full MTL_SHADER_VALIDATION.
#define SPLASH_DRAFT_ATTENTION_TILE 128u
#define SPLASH_DRAFT_ATTENTION_MOST_SPLITS (SPLASH_DRAFT_SLIDING_WINDOW / SPLASH_DRAFT_ATTENTION_TILE)
// The fp32 values a split leaves: each attention row's sums, then every row's maximum and weight.
#define SPLASH_DRAFT_ATTENTION_PARTIAL_FLOATS (SPLASH_DRAFT_ATTENTION_ROWS * (SPLASH_DRAFT_HEAD_DIMENSION + 2u))
struct DraftAttentionBatchParams {
  uint32_t value_stride;
  uint32_t lanes;
  uint32_t splits;
  uint32_t cache_length[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DraftAttentionBatchParams) == 12 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft attention parameters are the same size on both sides");

// Lane l's step starts at position[l] plus the rows its verify retained; its anchor is the last token retained,
// the rest of its draft block mask_token.
struct DraftAheadParams {
  uint32_t lanes;
  uint32_t rows;
  uint32_t mask_token;
  uint32_t value_stride;
  uint32_t splits;
  uint32_t output_rows;
  uint32_t position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DraftAheadParams) == 24 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft ahead parameters are the same size on both sides");

struct DraftContextParams {
  uint32_t tokens;
  uint32_t start_position;
};

static_assert(sizeof(DraftContextParams) == 8,
              "Draft context prefill parameters are 8 bytes on both sides");

// The lane's i-th retained row is at position start_position[l] + i, rotated by its RoPE row i.
struct DraftContextBatchParams {
  uint32_t start_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DraftContextBatchParams) == 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft context commit parameters are the same size on both sides");

// A context window holds all slots' 4-bit codes, then the fp16 scale and minimum of each group of values.
#define SPLASH_DRAFT_CONTEXT_GROUP 64u
#define SPLASH_DRAFT_CONTEXT_SIMDGROUPS 8u
inline constexpr uint64_t draft_context_codes_bytes(uint32_t width) {
  return uint64_t(SPLASH_DRAFT_SLIDING_WINDOW) * (width / 2);
}
inline constexpr uint64_t draft_context_window_bytes(uint32_t width) {
  return draft_context_codes_bytes(width) +
         uint64_t(SPLASH_DRAFT_SLIDING_WINDOW) * (width / SPLASH_DRAFT_CONTEXT_GROUP) * 4;
}

struct DraftContextWindowParams {
  uint32_t rows;
  uint32_t start_position;
  uint32_t width;
};

static_assert(sizeof(DraftContextWindowParams) == 12,
              "Draft context window parameters are 12 bytes on both sides");
