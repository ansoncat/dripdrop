#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/attention_qkv_prepare.h"

// Stages a layer's queries and stores its keys and values in their pages: a threadgroup per (head, row, sequence).

// W: the q/k norm weights' stored type. The arguments after CacheElement are ValuesTokenMajor, RmsEpsilon and
// GatesAfterQueries.
#define ATTENTION_QKV(Name, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, CacheElement, ...)                  \
  kernel void Name(                                                                                          \
      device const bfloat *qkv [[buffer(0)]],                                                                \
      device const W *q_norm [[buffer(1)]],                                                                  \
      device const W *k_norm [[buffer(2)]],                                                                  \
      device const float *rope_cos [[buffer(3)]],                                                            \
      device const float *rope_sin [[buffer(4)]],                                                            \
      device bfloat *queries [[buffer(5)]],                                                                  \
      device const SplashLaneRows *layout [[buffer(6)]],                                                     \
      constant SplashAttentionParams &params [[buffer(7)]],                                                  \
      constant ulong *page_tables [[buffer(8)]],                                                             \
      uint3 group [[threadgroup_position_in_grid]],                                                          \
      uint thread_index [[thread_index_in_threadgroup]],                                                     \
      uint lane [[thread_index_in_simdgroup]],                                                               \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                  \
    threadgroup float reductions[HeadDim / 32];                                                              \
    threadgroup bfloat normalized[HeadDim];                                                                  \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                              \
    full_qkv_storage_phase<QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, CacheElement, __VA_ARGS__>(       \
        qkv, q_norm, k_norm, rope_cos, rope_sin, queries,                                                    \
        splash_attention_page_table(page_tables, params, group.z), layout, params,                           \
        reductions, normalized, maxima, group, thread_index, lane, simd_group);                              \
  }

#define ATTENTION_QKV_NOPE(Name, QHeads, KHeads, HeadDim, Gated, W, CacheElement, ...)                         \
  kernel void Name(                                                                                          \
      device const bfloat *qkv [[buffer(0)]],                                                                \
      device const W *q_norm [[buffer(1)]],                                                                  \
      device const W *k_norm [[buffer(2)]],                                                                  \
      device bfloat *queries [[buffer(3)]],                                                                  \
      device const SplashLaneRows *layout [[buffer(4)]],                                                     \
      constant SplashAttentionParams &params [[buffer(5)]],                                                  \
      constant ulong *page_tables [[buffer(6)]],                                                             \
      uint3 group [[threadgroup_position_in_grid]],                                                          \
      uint thread_index [[thread_index_in_threadgroup]],                                                     \
      uint lane [[thread_index_in_simdgroup]],                                                               \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                  \
    threadgroup float reductions[HeadDim / 32];                                                              \
    threadgroup bfloat normalized[HeadDim];                                                                  \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                              \
    full_qkv_storage_phase<QHeads, KHeads, HeadDim, 0, Gated, W, CacheElement, __VA_ARGS__>(                 \
        qkv, q_norm, k_norm, nullptr, nullptr, queries,                                                      \
        splash_attention_page_table(page_tables, params, group.z), layout, params,                           \
        reductions, normalized, maxima, group, thread_index, lane, simd_group);                              \
  }
// A geometry without q/k norms (Nemotron-H's) binds neither norms nor
// tables: no RoPE and no output gate either.
#define ATTENTION_QKV_UNNORMED(Name, QHeads, KHeads, HeadDim, CacheElement)                                   \
  kernel void Name(                                                                                          \
      device const bfloat *qkv [[buffer(0)]],                                                                \
      device bfloat *queries [[buffer(1)]],                                                                  \
      device const SplashLaneRows *layout [[buffer(2)]],                                                     \
      constant SplashAttentionParams &params [[buffer(3)]],                                                  \
      constant ulong *page_tables [[buffer(4)]],                                                             \
      uint3 group [[threadgroup_position_in_grid]],                                                          \
      uint thread_index [[thread_index_in_threadgroup]],                                                     \
      uint lane [[thread_index_in_simdgroup]],                                                               \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                  \
    threadgroup float reductions[HeadDim / 32];                                                              \
    threadgroup bfloat normalized[HeadDim];                                                                  \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                              \
    full_qkv_storage_phase<QHeads, KHeads, HeadDim, 0, false, bfloat, CacheElement, false, RmsEpsilon, false,   \
                           false>(                                                                           \
        qkv, nullptr, nullptr, nullptr, nullptr, queries,                                                    \
        splash_attention_page_table(page_tables, params, group.z), layout, params,                           \
        reductions, normalized, maxima, group, thread_index, lane, simd_group);                              \
  }
// Each geometry's instances for its pages' formats and the norm types its
// families load: bf16 (an MLX target's) and F32, or F32 alone for the Qwen4
// families' (_kv2_g12_vt and _kv2_g8_vt, whose pages hold token-major values),
// Flint's (_kv4_g8_d128) and Muse Glimmer's (_kv2_g16_d128, its norms of
// epsilon 1e-5: _e5), whose MLX images widen their norms to the F32 their
// GGUFs hold (model/SafetensorsImage.hpp float32Norms).
#define ATTENTION_QKV_FORMATS(Suffix, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, ...)                      \
  ATTENTION_QKV(attention_q8_qkv##Suffix, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, int8_t,               \
                __VA_ARGS__)                                                                                 \
  ATTENTION_QKV(attention_bf16_qkv##Suffix, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, bfloat,             \
                __VA_ARGS__)
ATTENTION_QKV_FORMATS(, 24, 4, 256, 32, true, bfloat, false)
ATTENTION_QKV_FORMATS(_kv2_g8, 16, 2, 256, 32, true, bfloat, false)
ATTENTION_QKV_FORMATS(_f32, 24, 4, 256, 32, true, float, false)
ATTENTION_QKV_FORMATS(_kv2_g8_f32, 16, 2, 256, 32, true, float, false)
ATTENTION_QKV_FORMATS(_kv2_g12_vt_f32, 24, 2, 256, 32, true, float, true)
ATTENTION_QKV_FORMATS(_kv2_g8_vt_f32, 16, 2, 256, 32, true, float, true)
ATTENTION_QKV(attention_nvfp4_qkv_kv2_g8_vt_f32, 16, 2, 256, 32, true, float, SplashKvNvfp4, true)
ATTENTION_QKV_FORMATS(_kv2_g16, 32, 2, 256, 32, true, bfloat, false)
ATTENTION_QKV_FORMATS(_kv2_g16_f32, 32, 2, 256, 32, true, float, false)
ATTENTION_QKV_FORMATS(_kv4_g8_d128_f32, 32, 4, 128, 64, false, float, false)
ATTENTION_QKV_NOPE(attention_q8_qkv_kv4_g8_d128_nope_f32, 32, 4, 128, false, float, int8_t, false)
ATTENTION_QKV_NOPE(attention_bf16_qkv_kv4_g8_d128_nope_f32, 32, 4, 128, false, float, bfloat, false)
ATTENTION_QKV_FORMATS(_kv2_g16_d128_e5_f32, 32, 2, 128, 64, true, float, false, RmsEpsilonE5, true)
ATTENTION_QKV_NOPE(attention_q8_qkv_kv2_g16_d128_nope_e5_f32, 32, 2, 128, true, float, int8_t, false,
                   RmsEpsilonE5, true)
ATTENTION_QKV_NOPE(attention_bf16_qkv_kv2_g16_d128_nope_e5_f32, 32, 2, 128, true, float, bfloat, false,
                   RmsEpsilonE5, true)
ATTENTION_QKV_NOPE(attention_q4_qkv_kv2_g16_d128_nope_e5_f32, 32, 2, 128, true, float, SplashKvQ4, false,
                   RmsEpsilonE5, true)
// Two KV heads of 128 dimensions without q/k norms, RoPE or an output gate
// (Nemotron 3.5 Bolt's and Super's, _nh).
ATTENTION_QKV_UNNORMED(attention_q8_qkv_kv2_g16_d128_nh_nope, 32, 2, 128, int8_t)
ATTENTION_QKV_UNNORMED(attention_bf16_qkv_kv2_g16_d128_nh_nope, 32, 2, 128, bfloat)
#undef ATTENTION_QKV_UNNORMED
#undef ATTENTION_QKV_FORMATS
#undef ATTENTION_QKV_NOPE
#undef ATTENTION_QKV
