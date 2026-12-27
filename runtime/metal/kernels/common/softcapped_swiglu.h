#pragma once

#include "metal/kernels/common/activation.h"

#include <metal_stdlib>
using namespace metal;

struct MoeSiluGate {
  static float value(float up, float gate) { return up * splash_silu(gate); }
  // The fork's: a SwiGLU limit > 0 (MoeGgufGateUpParams::swiglu_limit, DeepSeek-V4.1's) clamps up and gate first
  // (splash_swiglu); 0 leaves bf16(up) * silu(gate) as it was.
  static float value(float up, float gate, float limit) { return splash_swiglu(up, gate, limit); }
};
// The sigmoid sees the raw gate; only the linear factors are softcapped.
template <uint GateCap, uint UpCap> struct SoftcappedSwiglu {
  static float value(float up, float gate) {
    const float gate_cap = float(GateCap), up_cap = float(UpCap);
    return gate_cap * precise::tanh(gate / gate_cap) * splash_sigmoid(gate) *
           (up_cap * precise::tanh(up / up_cap));
  }
  // The caps bound it; a routing with them has no SwiGLU limit.
  static float value(float up, float gate, float) { return value(up, gate); }
};
