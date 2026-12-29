#pragma once
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/clamped_square.h"

// What the GGUF tiles of a projection (ops::Linear) do to a finished fp32 sum.
enum GgufEpilogue : ushort { EpNone, EpResidual, EpUpWithGate, EpHyperLow, EpClampedSquare };

// The output of sum v at element `at`: v, v plus the residual aux[at], the bf16-rounded up value v times silu of the
// gate aux[at] (both clamped by a SwiGLU limit > 0, splash_swiglu), or silu of the bf16-rounded v over the streams, a
// hyper-connection mix's low step as hyper_connection_low computes it from the bf16 row, as the destination's type
// Out: bf16, or fp32 (the plain epilogue's logits).
template <GgufEpilogue Ep, class Out = bfloat>
inline Out gguf_epilogue(float v, device const bfloat *aux, ulong at, float swiglu_limit = 0.0f) {
  if constexpr (Ep == EpResidual) v += float(aux[at]);
  if constexpr (Ep == EpUpWithGate) v = splash_swiglu(float(bfloat(v)), float(aux[at]), swiglu_limit);
  if constexpr (Ep == EpHyperLow) v = splash_silu(float(bfloat(v)) / float(HYPER_CONNECTION_MAXIMUM_STREAMS));
  if constexpr (Ep == EpClampedSquare) v = ClampedSquare::value(v);
  return Out(v);
}
// `output` holds fp32 rows instead of bf16 ones when `epilogue` is GGUF_DECODE_FLOAT32.
inline void gguf_decode_store(device bfloat *output, float v, device const bfloat *aux, ulong at, uint epilogue) {
  if (epilogue == GGUF_DECODE_FLOAT32) reinterpret_cast<device float *>(output)[at] = v;
  else if (epilogue == GGUF_DECODE_RESIDUAL) output[at] = gguf_epilogue<EpResidual>(v, aux, at);
  else if (epilogue == GGUF_DECODE_UP_WITH_GATE) output[at] = gguf_epilogue<EpUpWithGate>(v, aux, at);
  else if (epilogue == GGUF_DECODE_CLAMPED_SQUARE) output[at] = gguf_epilogue<EpClampedSquare>(v, aux, at);
  else output[at] = gguf_epilogue<EpNone>(v, aux, at);
}

// The same sums as hyper_connection_mix, which builds with fast math, so reassociation is turned back on here.
template <class T> inline T hyper_mix_accum(T sum, T normalized_value, T gate) {
#pragma clang fp reassociate(on)
  return sum + normalized_value * splash_sigmoid(gate);
}
template <class T> inline auto hyper_mix_finish(T sum) {
#pragma clang fp reassociate(on)
  sum = sum / float(HYPER_CONNECTION_MAXIMUM_STREAMS);
  if constexpr (is_same_v<T, float>) return bfloat(sum);
  else return bfloat4(sum);
}
