#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/lane_bindings.h"

// Mamba-2 (Nemotron-H's mixer, ops/Mamba2.hpp), after llama.cpp's
// build_mamba2_layer and the CPU ssm_scan: a packed row of the in projection
// is z | x B C | dt; x B C go through the 4-tap causal convolution, its bias
// and SiLU; each head h of P state rows over the N columns of its group's
// B and C advances
//   s = s * exp(softplus(dt + dt_bias) A) + B (x softplus(dt + dt_bias)),
//   y = s . C + D x,
// and its output row is y silu(z). The grouped RMS norm of the rows
// (mamba2_group_norm) follows, since a norm group spans many heads.
//
// Threadgroups are 256 threads, one value head of one lane: one simdgroup per
// verify row in the prologue, and in the scan the head's P state rows strided
// over the eight simdgroups, each lane holding four of the N columns.
//
// As GDN's decode does (decode/gdn.metal), a step writes the state before its
// own rows and leaves the rows on the lane's tape; the lane's next step folds
// the rows it retained into the state first. x, B, C, decay and dt stay fp32
// throughout, on the tape too, so a folded row advances the state exactly as
// the step that produced it did.
constant uint kMamba2Simdgroups = 8;

template <uint P, uint N> struct Mamba2DecodeShared {
  float c[SPLASH_TARGET_VERIFY_ROWS * N];
  float b[SPLASH_TARGET_VERIFY_ROWS * N];
  float x[SPLASH_TARGET_VERIFY_ROWS * P];
  float decay[SPLASH_TARGET_VERIFY_ROWS];
  float dt[SPLASH_TARGET_VERIFY_ROWS];
  uint paths[SPLASH_TARGET_VERIFY_ROWS];
};
static_assert(sizeof(Mamba2DecodeShared<64, 128>) <= 32768, "Mamba-2 decode shared fits threadgroup memory");

// One layer's tape of one lane's step (metal/abi/Mamba2.h).
struct Mamba2Tape {
  device bfloat *inputs;
  device float *bx;
  device float *decay;
  device float *dt;
};

template <uint Groups, uint Heads, uint P, uint N, uint ConvDim>
inline Mamba2Tape mamba2_tape(device uchar *tape, ulong offset) {
  constexpr uint BxWidth = Groups * N + Heads * P;
  device uchar *layer = tape + offset;
  return {reinterpret_cast<device bfloat *>(layer),
          reinterpret_cast<device float *>(layer + mamba2_tape_bx_offset(ConvDim)),
          reinterpret_cast<device float *>(layer + mamba2_tape_decay_offset(ConvDim, BxWidth)),
          reinterpret_cast<device float *>(layer + mamba2_tape_dt_offset(ConvDim, BxWidth, Heads))};
}

// Causal convolution over a token's taps (chain or tree ancestor path), then
// its bias and SiLU, in ggml's order.
inline float mamba2_conv_silu(GdnConvTaps taps, device const float *weights, device const float *bias, uint channel) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS;
  float value = 0.0f;
  for (uint tap = 0; tap < Taps; ++tap) value += float(taps.row_of[tap][channel]) * weights[channel * Taps + tap];
  value += bias[channel];
  return value / (1.0f + precise::exp(-value));
}

// The causal convolution of conv channel `channel` at one token, then its bias
// and SiLU, in ggml's order (ssm_conv's tap sum, the bias, silu). Conv
// channels are the packed row's from `packed_offset` on; the history (the
// carried rows and the pending rows' tape inputs) is in conv channels.
inline float mamba2_conv_silu(device const bfloat *packed, uint packed_width, uint packed_offset,
                              GdnConvHistory history, device const float *weights,
                              device const float *bias, uint token, uint channel) {
  return mamba2_conv_silu(gdn_conv_taps(packed + packed_offset, packed_width, history, token), weights, bias, channel);
}

inline uint mamba2_decode_path(device const SplashTreeRow *tree, uint row) {
  return tree ? (tree[row].ancestors & ((2u << row) - 1u)) : ((2u << row) - 1u);
}

template <uint P, uint N>
inline bool mamba2_decode_chain(threadgroup const Mamba2DecodeShared<P, N> &shared, uint rows, uint lane) {
  const bool own = lane < rows ? shared.paths[lane] == ((2u << lane) - 1u) : true;
  return simd_all(own);
}

// Each verify row's convolution, its decay and softplus(dt) for this head,
// one simdgroup a row (channels 32 g + lane), into threadgroup memory beside
// the pending rows' from their tape; the rows' convolution inputs, B, x,
// decay and dt go to this step's tape, and the carried convolution rows the
// pending rows leave to conv_state_out. A group's B and C, and their tape and
// carry, are shared by its heads; its first head writes them.
template <uint Groups, uint Heads, uint P, uint N, uint ConvDim, uint PackedWidth, uint XbcOffset,
          uint DtOffset>
inline void mamba2_decode_prologue(device const bfloat *packed, device const float *conv_weights,
                                   device const float *conv_bias, GdnConvHistory history,
                                   device bfloat *conv_state_out, device const SplashTreeRow *tree, uint rows,
                                   Mamba2Tape step_tape, device const float *a, device const float *dt_bias,
                                   threadgroup Mamba2DecodeShared<P, N> &shared, uint head, uint lane,
                                   uint simd_group) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS;
  constexpr uint HeadsPerGroup = Heads / Groups;
  constexpr uint XWidth = Heads * P, BxWidth = Groups * N + XWidth;
  constexpr uint XGroups = P / 32, NGroups = N / 32;
  static_assert(P % 32 == 0 && N == 128, "whole simdgroups of x, four state columns per lane");
  static_assert(ConvDim == XWidth + 2 * Groups * N, "x | B | C");
  const uint group = head / HeadsPerGroup;
  const bool shared_writer = head % HeadsPerGroup == 0;
  // The carried convolution rows the pending rows leave, simdgroups 0-2 a
  // row each.
  if (simd_group < SPLASH_GDN_CONVOLUTION_TAPS - 1) {
    for (uint g = 0; g < XGroups; ++g) {
      const uint channel = head * P + 32 * g + lane;
      conv_state_out[simd_group * ConvDim + channel] = history.at(simd_group, channel);
    }
    if (shared_writer)
      for (uint g = 0; g < NGroups; ++g) {
        const uint b_channel = XWidth + group * N + 32 * g + lane, c_channel = b_channel + Groups * N;
        conv_state_out[simd_group * ConvDim + b_channel] = history.at(simd_group, b_channel);
        conv_state_out[simd_group * ConvDim + c_channel] = history.at(simd_group, c_channel);
      }
  }
  // The step's rows, a simdgroup's every eighth.
  for (uint token = simd_group; token < rows; token += kMamba2Simdgroups) {
    const uint path = mamba2_decode_path(tree, token);
    uint path_rows[Taps];
    for (uint tap = Taps, up = path; tap-- > 0;) {
      path_rows[tap] = up ? 31 - clz(up) : 0;
      up &= ~(1u << path_rows[tap]);
    }
    const GdnConvTaps taps =
        gdn_conv_taps(packed + XbcOffset, PackedWidth, history, uint(popcount(path)) - 1, path_rows);
    device const bfloat *row = packed + token * PackedWidth;
    for (uint g = 0; g < XGroups; ++g) {
      const uint channel = head * P + 32 * g + lane;
      const float x = mamba2_conv_silu(taps, conv_weights, conv_bias, channel);
      shared.x[token * P + 32 * g + lane] = x;
      step_tape.bx[token * BxWidth + Groups * N + head * P + 32 * g + lane] = x;
      step_tape.inputs[token * ConvDim + channel] = row[XbcOffset + channel];
    }
    for (uint g = 0; g < NGroups; ++g) {
      const uint b_channel = XWidth + group * N + 32 * g + lane;
      const uint c_channel = b_channel + Groups * N;
      const float b = mamba2_conv_silu(taps, conv_weights, conv_bias, b_channel);
      const float c = mamba2_conv_silu(taps, conv_weights, conv_bias, c_channel);
      shared.b[token * N + 32 * g + lane] = b;
      shared.c[token * N + 32 * g + lane] = c;
      if (shared_writer) {
        step_tape.bx[token * BxWidth + group * N + 32 * g + lane] = b;
        step_tape.inputs[token * ConvDim + b_channel] = row[XbcOffset + b_channel];
        step_tape.inputs[token * ConvDim + c_channel] = row[XbcOffset + c_channel];
      }
    }
    if (lane == 0) {
      // ggml_compute_softplus_f32: the input itself above 20.
      const float raw = float(row[DtOffset + head]) + dt_bias[head];
      const float dt = raw > 20.0f ? raw : precise::log(1.0f + precise::exp(raw));
      const float decay = precise::exp(dt * a[head]);
      shared.dt[token] = dt;
      shared.decay[token] = decay;
      shared.paths[token] = path;
      step_tape.dt[token * Heads + head] = dt;
      step_tape.decay[token * Heads + head] = decay;
    }
  }
}

// The scan over the head's P state rows, four fp32 columns a lane,
// RowsInFlight rows together. The pending rows (pending_path) advance the
// incoming state to the committed one, which goes to state_out; the step's
// rows then advance it for their outputs, y = s . C + D x gated by silu(z),
// which go to `y` in fp32: in turn for a chain (Tree false), or replaying each
// row's ancestor path from the committed state in the same FMA order (Tree
// true, bitwise an independent chain along each path). The next rows' state is
// loaded before these rows' is stored.
template <uint Groups, uint Heads, uint P, uint N, uint PackedWidth, uint ZOffset, uint RowsInFlight, bool Tree>
inline void mamba2_decode_scan(device const float *state_in, device float *state_out,
                               threadgroup Mamba2DecodeShared<P, N> &shared, Mamba2Tape pending_tape,
                               uint pending_path, uint rows, device const bfloat *packed, device const float *d,
                               device float *y, uint head, uint lane, uint simd_group) {
  constexpr uint BxWidth = Groups * N + Heads * P, HeadsPerGroup = Heads / Groups;
  device const float *pending_b = pending_tape.bx + (head / HeadsPerGroup) * N + lane * 4;
  device const float *pending_x = pending_tape.bx + Groups * N + head * P;
  constexpr uint Batches = P / kMamba2Simdgroups;
  static_assert(Batches % RowsInFlight == 0, "rows in flight tile the head");
  const auto base = [&](uint batch, uint r) {
    const uint state_row = (batch + r) * kMamba2Simdgroups + simd_group;
    return (ulong(head) * P + state_row) * N + lane * 4;
  };
  const float skip = d[head];
  float state[RowsInFlight][4];
  for (uint r = 0; r < RowsInFlight; ++r)
    for (uint i = 0; i < 4; ++i) state[r][i] = state_in[base(0, r) + i];
  for (uint batch = 0; batch < Batches; batch += RowsInFlight) {
    uint state_row[RowsInFlight];
    for (uint r = 0; r < RowsInFlight; ++r) state_row[r] = (batch + r) * kMamba2Simdgroups + simd_group;
    // The pending rows, from their tape, where the step that left them put
    // their fp32 x, B, decay and dt.
    for (uint mask = pending_path; mask != 0; mask &= mask - 1) {
      const uint token = ctz(mask);
      const float decay = pending_tape.decay[token * Heads + head], dt = pending_tape.dt[token * Heads + head];
      device const float *b = pending_b + token * BxWidth;
      for (uint r = 0; r < RowsInFlight; ++r) {
        const float x_dt = pending_x[token * BxWidth + state_row[r]] * dt;
        for (uint i = 0; i < 4; ++i) state[r][i] = state[r][i] * decay + b[i] * x_dt;
      }
    }
    float upcoming[RowsInFlight][4] = {};
    if (batch + RowsInFlight < Batches) {
      for (uint r = 0; r < RowsInFlight; ++r)
        for (uint i = 0; i < 4; ++i) upcoming[r][i] = state_in[base(batch + RowsInFlight, r) + i];
    }
    for (uint r = 0; r < RowsInFlight; ++r)
      for (uint i = 0; i < 4; ++i) state_out[base(batch, r) + i] = state[r][i];
    for (uint token = 0; token < rows; ++token) {
      threadgroup const float *c = shared.c + token * N + lane * 4;
      float result[RowsInFlight];
      if constexpr (Tree) {
        float s[RowsInFlight][4];
        for (uint r = 0; r < RowsInFlight; ++r)
          for (uint i = 0; i < 4; ++i) s[r][i] = state[r][i];
        for (uint path = shared.paths[token]; path != 0; path &= path - 1) {
          const uint u = ctz(path);
          const float decay = shared.decay[u], dt = shared.dt[u];
          threadgroup const float *b = shared.b + u * N + lane * 4;
          for (uint r = 0; r < RowsInFlight; ++r) {
            const float x_dt = shared.x[u * P + state_row[r]] * dt;
            for (uint i = 0; i < 4; ++i) s[r][i] = s[r][i] * decay + b[i] * x_dt;
          }
        }
        for (uint r = 0; r < RowsInFlight; ++r) {
          result[r] = 0.0f;
          for (uint i = 0; i < 4; ++i) result[r] += s[r][i] * c[i];
          result[r] = simd_sum(result[r]);
        }
      } else {
        const float decay = shared.decay[token], dt = shared.dt[token];
        threadgroup const float *b = shared.b + token * N + lane * 4;
        for (uint r = 0; r < RowsInFlight; ++r) {
          const float x_dt = shared.x[token * P + state_row[r]] * dt;
          result[r] = 0.0f;
          for (uint i = 0; i < 4; ++i) {
            state[r][i] = state[r][i] * decay + b[i] * x_dt;
            result[r] += state[r][i] * c[i];
          }
          result[r] = simd_sum(result[r]);
        }
      }
      if (lane == 0) {
        for (uint r = 0; r < RowsInFlight; ++r) {
          const uint column = head * P + state_row[r];
          const float z = float(packed[token * PackedWidth + ZOffset + column]);
          const float out = result[r] + shared.x[token * P + state_row[r]] * skip;
          y[token * Heads * P + column] = out * (z / (1.0f + precise::exp(-z)));
        }
      }
    }
    for (uint r = 0; r < RowsInFlight; ++r)
      for (uint i = 0; i < 4; ++i) state[r][i] = upcoming[r][i];
  }
}

// One lane's step of one layer from its state (the convolution's carried rows
// and the recurrent state) to the state before its own rows; the pending rows
// come from the tape at `pending_tape` along `pending_path`, the step's rows
// go to `step_tape`.
template <uint Groups, uint Heads, uint P, uint N, uint ConvDim, uint PackedWidth, uint ZOffset, uint XbcOffset,
          uint DtOffset>
inline void mamba2_decode_step(device const bfloat *packed, device const float *conv_weights,
                               device const float *conv_bias, device const bfloat *conv_state_in,
                               device bfloat *conv_state_out, device const float *state_in, device float *state_out,
                               device uchar *tape, ulong pending_offset, ulong step_offset, uint pending_path,
                               device const SplashTreeRow *tree, uint rows, device const float *a,
                               device const float *dt_bias, device const float *d, device float *y, uint head,
                               uint lane, uint simd_group, threadgroup Mamba2DecodeShared<P, N> &shared) {
  const uint pending = uint(popcount(pending_path));
  const Mamba2Tape pending_tape = mamba2_tape<Groups, Heads, P, N, ConvDim>(tape, pending_offset);
  const Mamba2Tape step_tape = mamba2_tape<Groups, Heads, P, N, ConvDim>(tape, step_offset);
  const GdnConvHistory history =
      gdn_conv_history(conv_state_in, pending_tape.inputs, ConvDim, ConvDim, pending, pending_path);

  mamba2_decode_prologue<Groups, Heads, P, N, ConvDim, PackedWidth, XbcOffset, DtOffset>(
      packed, conv_weights, conv_bias, history, conv_state_out, tree, rows, step_tape, a, dt_bias, shared, head, lane,
      simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tree || mamba2_decode_chain(shared, rows, lane))
    mamba2_decode_scan<Groups, Heads, P, N, PackedWidth, ZOffset, 2, false>(
        state_in, state_out, shared, pending_tape, pending_path, rows, packed, d, y, head, lane, simd_group);
  else
    mamba2_decode_scan<Groups, Heads, P, N, PackedWidth, ZOffset, 2, true>(
        state_in, state_out, shared, pending_tape, pending_path, rows, packed, d, y, head, lane, simd_group);
}

// Grid {heads, lanes}.
template <uint Groups, uint Heads, uint P, uint N, uint ConvDim, uint PackedWidth, uint ZOffset, uint XbcOffset,
          uint DtOffset>
inline void mamba2_decode_batch_phase(
    device const bfloat *packed, device const float *conv_weights, device const float *conv_bias,
    device const uchar *current0, device const uchar *current1, device const uchar *current2,
    device const uchar *current3, device const uchar *current4, device const uchar *current5,
    device const uchar *current6, device const uchar *current7, device uchar *next0, device uchar *next1,
    device uchar *next2, device uchar *next3, device uchar *next4, device uchar *next5, device uchar *next6,
    device uchar *next7, device uchar *tape, device const float *a, device const float *dt_bias,
    device const float *d, device float *y, device const SplashLaneRows *lane_rows,
    device const SplashTreeRow *tree, constant GDNDecodeBatchParams &params, uint2 group, uint lane, uint simd_group,
    threadgroup Mamba2DecodeShared<P, N> &shared) {
  const uint batch = group.y;
  const SplashLaneRows rows = lane_rows[batch];
  device const uchar *current = SPLASH_LANE_BINDING(batch, current0, current1, current2, current3, current4, current5, current6, current7);
  device uchar *next = SPLASH_LANE_BINDING(batch, next0, next1, next2, next3, next4, next5, next6, next7);
  mamba2_decode_step<Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, DtOffset>(
      packed + ulong(rows.first) * PackedWidth, conv_weights, conv_bias,
      reinterpret_cast<device const bfloat *>(current + ulong(params.layer) * params.conv_layer_bytes),
      reinterpret_cast<device bfloat *>(next + ulong(params.layer) * params.conv_layer_bytes),
      reinterpret_cast<device const float *>(current + params.convolution_state_bytes +
                                             ulong(params.layer) * params.recurrent_layer_bytes),
      reinterpret_cast<device float *>(next + params.convolution_state_bytes +
                                       ulong(params.layer) * params.recurrent_layer_bytes),
      tape, params.pending_tape[batch], params.step_tape[batch], params.pending_path[batch], tree + rows.first,
      min(rows.rows, uint(SPLASH_TARGET_VERIFY_ROWS)), a, dt_bias, d, y + ulong(rows.first) * Heads * P, group.x,
      lane, simd_group, shared);
}

#define MAMBA2_DECODE_KERNEL(Name, Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, DtOffset)   \
  kernel void Name(device const bfloat *packed [[buffer(0)]], device const float *conv_weights [[buffer(1)]],  \
                   device const float *conv_bias [[buffer(2)]], device const uchar *current0 [[buffer(3)]],    \
                   device const uchar *current1 [[buffer(4)]], device const uchar *current2 [[buffer(5)]],     \
                   device const uchar *current3 [[buffer(6)]], device const uchar *current4 [[buffer(7)]],     \
                   device const uchar *current5 [[buffer(8)]], device const uchar *current6 [[buffer(9)]],     \
                   device const uchar *current7 [[buffer(10)]], device uchar *next0 [[buffer(11)]],            \
                   device uchar *next1 [[buffer(12)]], device uchar *next2 [[buffer(13)]],                     \
                   device uchar *next3 [[buffer(14)]], device uchar *next4 [[buffer(15)]],                     \
                   device uchar *next5 [[buffer(16)]], device uchar *next6 [[buffer(17)]],                     \
                   device uchar *next7 [[buffer(18)]], device uchar *tape [[buffer(19)]],                      \
                   device const float *a [[buffer(20)]], device const float *dt_bias [[buffer(21)]],           \
                   device const float *d [[buffer(22)]], device float *y [[buffer(23)]],                       \
                   device const SplashLaneRows *lane_rows [[buffer(24)]],                                      \
                   device const SplashTreeRow *tree [[buffer(25)]],                                            \
                   constant GDNDecodeBatchParams &params [[buffer(26)]],                                       \
                   uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],      \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                       \
    threadgroup Mamba2DecodeShared<P, N> shared;                                                               \
    mamba2_decode_batch_phase<Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, DtOffset>(        \
        packed, conv_weights, conv_bias, current0, current1, current2, current3, current4, current5, current6,   \
        current7, next0, next1, next2, next3, next4, next5, next6, next7,                                     \
        tape, a, dt_bias, d, y, lane_rows, tree, params, group, lane, simd_group, shared);                    \
  }

// The compiled geometries (ops/Mamba2.cpp, kCompiledMamba2), named for their
// groups and heads: 8 groups of 128-column B and C and 128 heads of 64 rows
// (Nemotron 3.5 Bolt's), packed rows z (8192) | x B C (10240) | dt (128).
MAMBA2_DECODE_KERNEL(verify_mamba2_g8_h128, 8, 128, 64, 128, 10240, 18560, 0, 8192, 18432)
#undef MAMBA2_DECODE_KERNEL

// A prefill's step of up to eight rows of one sequence's layer, its states in
// their own buffers (a cell's layer views): lane 0 of the parameters names
// the tapes and pending rows; their layer and strides are unused. Grid {heads}.
#define MAMBA2_PREFILL_KERNEL(Name, Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, DtOffset)  \
  kernel void Name(device const bfloat *packed [[buffer(0)]], device const float *conv_weights [[buffer(1)]],  \
                   device const float *conv_bias [[buffer(2)]], device const bfloat *conv_state_in [[buffer(3)]], \
                   device const float *state_in [[buffer(4)]], device bfloat *conv_state_out [[buffer(5)]],    \
                   device float *state_out [[buffer(6)]], device uchar *tape [[buffer(7)]],                    \
                   device const float *a [[buffer(8)]], device const float *dt_bias [[buffer(9)]],             \
                   device const float *d [[buffer(10)]], device float *y [[buffer(11)]],                       \
                   constant GDNDecodeBatchParams &params [[buffer(12)]],                                       \
                   uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],      \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                       \
    threadgroup Mamba2DecodeShared<P, N> shared;                                                               \
    mamba2_decode_step<Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, DtOffset>(               \
        packed, conv_weights, conv_bias, conv_state_in, conv_state_out, state_in, state_out, tape,             \
        params.pending_tape[0], params.step_tape[0], params.pending_path[0], nullptr,                          \
        SPLASH_TARGET_VERIFY_ROWS, a, dt_bias, d, y, group.x, lane, simd_group, shared);                       \
  }
MAMBA2_PREFILL_KERNEL(prefill_mamba2_g8_h128, 8, 128, 64, 128, 10240, 18560, 0, 8192, 18432)
#undef MAMBA2_PREFILL_KERNEL

// A prefill run (ops::Mamba2::addPrefillRun): every row of one sequence from
// one state to the state after them, in two dispatches.
//
// The prepare: each row's convolution, its bias and SiLU, x into the run's y
// rows (fp32, which the scan overwrites with its outputs) and B, C, decay and
// dt into the run's inputs (Mamba2PrefillParams). A thread a conv channel or
// a head of a row; grid {conv channels and heads / 256, rows}. The values are
// the step's (mamba2_decode_prologue): its convolution and its gates.
template <uint Groups, uint Heads, uint P, uint N, uint ConvDim, uint PackedWidth, uint XbcOffset, uint DtOffset>
inline void mamba2_prefill_prepare(device const bfloat *packed, device const float *conv_weights,
                                   device const float *conv_bias, device const bfloat *conv_state_in,
                                   device const float *a, device const float *dt_bias, device float *x,
                                   device float *inputs, uint2 group, uint thread_index) {
  constexpr uint XWidth = Heads * P, InputWidth = 2 * Groups * N + 2 * Heads;
  static_assert(ConvDim == XWidth + 2 * Groups * N, "x | B | C");
  const uint token = group.y, channel = group.x * 256 + thread_index;
  device float *row_inputs = inputs + ulong(token) * InputWidth;
  if (channel < ConvDim) {
    const GdnConvHistory history = gdn_conv_history(conv_state_in, conv_state_in, ConvDim, ConvDim, 0);
    const float value =
        mamba2_conv_silu(packed, PackedWidth, XbcOffset, history, conv_weights, conv_bias, token, channel);
    if (channel < XWidth)
      x[ulong(token) * XWidth + channel] = value;
    else
      row_inputs[channel - XWidth] = value;
  } else if (channel < ConvDim + Heads) {
    const uint head = channel - ConvDim;
    // ggml_compute_softplus_f32: the input itself above 20.
    const float raw = float(packed[ulong(token) * PackedWidth + DtOffset + head]) + dt_bias[head];
    const float dt = raw > 20.0f ? raw : precise::log(1.0f + precise::exp(raw));
    row_inputs[2 * Groups * N + head] = precise::exp(dt * a[head]);
    row_inputs[2 * Groups * N + Heads + head] = dt;
  }
}

constant constexpr uint Mamba2ScanBlock = 16;

// The scan: a threadgroup carries 8 R of a head's P state rows through every
// row of the run in fp32, R rows a simdgroup, four of the N columns a lane,
// and writes the rows' outputs, y = s . C + D x gated by silu(z), over their
// x in y. Blocks of Mamba2ScanBlock rows' B, C, x, decay and dt are staged in
// threadgroup memory. The math and its order are the step's
// (mamba2_decode_scan). Its threadgroups also leave the convolution's carried
// rows, the run's last inputs, to conv_state_out: the prepare has read
// conv_state_in. Grid {heads x P / (8 R)}.
template <uint Groups, uint Heads, uint P, uint N, uint ConvDim, uint PackedWidth, uint ZOffset, uint XbcOffset,
          uint R>
inline void mamba2_prefill_scan(device const bfloat *packed, device const bfloat *conv_state_in,
                                device bfloat *conv_state_out, device const float *state_in, device float *state_out,
                                device const float *inputs, device const float *d, device float *y, uint rows,
                                uint group, uint threads, uint thread_index, uint lane, uint simd_group,
                                threadgroup float *b_block, threadgroup float *c_block, threadgroup float *x_block,
                                threadgroup float *gates) {
  constexpr uint XWidth = Heads * P, InputWidth = 2 * Groups * N + 2 * Heads, Block = Mamba2ScanBlock;
  constexpr uint TgRows = kMamba2Simdgroups * R, TgsPerHead = P / TgRows, HeadsPerGroup = Heads / Groups;
  constexpr uint Carried = SPLASH_GDN_CONVOLUTION_TAPS - 1;
  static_assert(P % TgRows == 0 && N == 128, "whole threadgroups of a head, four state columns per lane");
  // A thread a channel, its carried rows read before written: conv_state_out
  // may be conv_state_in.
  for (uint channel = group * 256 + thread_index; channel < ConvDim; channel += threads) {
    bfloat carry[Carried];
    for (uint carried = 0; carried < Carried; ++carried) {
      const uint position = rows + carried;
      carry[carried] = position < Carried ? conv_state_in[position * ConvDim + channel]
                                          : packed[ulong(position - Carried) * PackedWidth + XbcOffset + channel];
    }
    for (uint carried = 0; carried < Carried; ++carried) conv_state_out[carried * ConvDim + channel] = carry[carried];
  }
  const uint head = group / TgsPerHead, b_offset = (head / HeadsPerGroup) * N;
  const uint row_base = (group % TgsPerHead) * TgRows;
  const float skip = d[head];
  float state[R][4];
  for (uint r = 0; r < R; ++r)
    for (uint i = 0; i < 4; ++i)
      state[r][i] = state_in[(ulong(head) * P + row_base + r * kMamba2Simdgroups + simd_group) * N + lane * 4 + i];
  for (uint start = 0; start < rows; start += Block) {
    const uint count = min(Block, rows - start);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = thread_index; e < count * N; e += 256) {
      device const float *in = inputs + ulong(start + e / N) * InputWidth + b_offset + e % N;
      b_block[e] = in[0];
      c_block[e] = in[Groups * N];
    }
    for (uint e = thread_index; e < count * TgRows; e += 256)
      x_block[e] = y[ulong(start + e / TgRows) * XWidth + head * P + row_base + e % TgRows];
    if (thread_index < count) {
      device const float *in = inputs + ulong(start + thread_index) * InputWidth + 2 * Groups * N + head;
      gates[thread_index] = in[0];
      gates[Block + thread_index] = in[Heads];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0; t < count; ++t) {
      const float decay = gates[t], dt = gates[Block + t];
      const float4 bv = *((threadgroup const float4 *)(b_block + t * N + lane * 4));
      const float4 cv = *((threadgroup const float4 *)(c_block + t * N + lane * 4));
      float result[R];
      float x_val[R];
      for (uint r = 0; r < R; ++r) {
        x_val[r] = x_block[t * TgRows + r * kMamba2Simdgroups + simd_group];
        const float x_dt = x_val[r] * dt;
        result[r] = 0.0f;
        for (uint i = 0; i < 4; ++i) {
          state[r][i] = state[r][i] * decay + bv[i] * x_dt;
          result[r] += state[r][i] * cv[i];
        }
        result[r] = simd_sum(result[r]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) {
        for (uint r = 0; r < R; ++r)
          x_block[t * TgRows + r * kMamba2Simdgroups + simd_group] = result[r] + x_val[r] * skip;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = thread_index; e < count * TgRows; e += 256) {
      const uint t = e / TgRows, row_in_tg = e % TgRows;
      const uint column = head * P + row_base + row_in_tg;
      const float z = float(packed[ulong(start + t) * PackedWidth + ZOffset + column]);
      y[ulong(start + t) * XWidth + column] = x_block[e] * (z / (1.0f + precise::exp(-z)));
    }
  }
  for (uint r = 0; r < R; ++r)
    for (uint i = 0; i < 4; ++i)
      state_out[(ulong(head) * P + row_base + r * kMamba2Simdgroups + simd_group) * N + lane * 4 + i] = state[r][i];
}

#define MAMBA2_PREFILL_RUN_KERNELS(Suffix, Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, DtOffset) \
  kernel void prefill_mamba2_prepare##Suffix(                                                                   \
      device const bfloat *packed [[buffer(0)]], device const float *conv_weights [[buffer(1)]],                 \
      device const float *conv_bias [[buffer(2)]], device const bfloat *conv_state_in [[buffer(3)]],             \
      device const float *a [[buffer(4)]], device const float *dt_bias [[buffer(5)]], device float *x [[buffer(6)]], \
      device float *inputs [[buffer(7)]], constant Mamba2PrefillParams &params [[buffer(8)]],                    \
      uint2 group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]) {          \
    (void)params;                                                                                                \
    mamba2_prefill_prepare<Groups, Heads, P, N, ConvDim, PackedWidth, XbcOffset, DtOffset>(                      \
        packed, conv_weights, conv_bias, conv_state_in, a, dt_bias, x, inputs, group, thread_index);            \
  }                                                                                                              \
  MAMBA2_PREFILL_SCAN_KERNEL(prefill_mamba2_scan_r1##Suffix, Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, 1) \
  MAMBA2_PREFILL_SCAN_KERNEL(prefill_mamba2_scan_r2##Suffix, Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, 2) \
  MAMBA2_PREFILL_SCAN_KERNEL(prefill_mamba2_scan_r4##Suffix, Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, 4) \
  MAMBA2_PREFILL_SCAN_KERNEL(prefill_mamba2_scan_r8##Suffix, Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, 8)

#define MAMBA2_PREFILL_SCAN_KERNEL(Name, Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, R)          \
  kernel void Name(device const bfloat *packed [[buffer(0)]], device const bfloat *conv_state_in [[buffer(1)]],  \
                   device bfloat *conv_state_out [[buffer(2)]], device const float *state_in [[buffer(3)]],        \
                   device float *state_out [[buffer(4)]], device const float *inputs [[buffer(5)]],               \
                   device const float *d [[buffer(6)]], device float *y [[buffer(7)]],                            \
                   constant Mamba2PrefillParams &params [[buffer(8)]],                                            \
                   uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],            \
                   uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],    \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                          \
    alignas(16) threadgroup float b_block[Mamba2ScanBlock * N];                                                 \
    alignas(16) threadgroup float c_block[Mamba2ScanBlock * N];                                                 \
    threadgroup float x_block[Mamba2ScanBlock * kMamba2Simdgroups * R], gates[2 * Mamba2ScanBlock];              \
    mamba2_prefill_scan<Groups, Heads, P, N, ConvDim, PackedWidth, ZOffset, XbcOffset, R>(                       \
        packed, conv_state_in, conv_state_out, state_in, state_out, inputs, d, y, params.rows, group,           \
        groups * 256, thread_index, lane, simd_group, b_block, c_block, x_block, gates);                         \
  }

MAMBA2_PREFILL_RUN_KERNELS(_g8_h128, 8, 128, 64, 128, 10240, 18560, 0, 8192, 18432)
#undef MAMBA2_PREFILL_RUN_KERNELS
#undef MAMBA2_PREFILL_SCAN_KERNEL

// The grouped RMS norm of the gated rows: one threadgroup of 256 threads per
// (group, row), each thread four of the group's Width values; ggml's
// rms_norm (the mean of squares, 1 / sqrt(mean + epsilon)) times the
// weights, rounded to bf16 for the out projection. Grid {groups, rows}.
template <uint Width, uint Groups>
inline void mamba2_group_norm_phase(device const float *y, device const float *weights, device bfloat *hidden,
                                    constant Mamba2NormParams &params, uint2 group, uint thread_index,
                                    uint lane, uint simd_group, threadgroup float *partials) {
  constexpr uint Threads = 256, PerThread = Width / Threads;
  static_assert(Width % Threads == 0, "whole values per thread");
  const ulong base = ulong(group.y) * Width * Groups + ulong(group.x) * Width;
  float values[PerThread];
  float sum = 0.0f;
  for (uint k = 0; k < PerThread; ++k) {
    values[k] = y[base + thread_index + Threads * k];
    sum += values[k] * values[k];
  }
  sum = simd_sum(sum);
  if (lane == 0) partials[simd_group] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < Threads / 32; ++s) total += partials[s];
  const float inverse = 1.0f / precise::sqrt(total / Width + params.epsilon);
  for (uint k = 0; k < PerThread; ++k) {
    const uint index = thread_index + Threads * k;
    hidden[base + index] = bfloat(values[k] * inverse * weights[group.x * Width + index]);
  }
}

#define MAMBA2_GROUP_NORM_KERNEL(Name, Width, Groups)                                                      \
  kernel void Name(device const float *y [[buffer(0)]], device const float *weights [[buffer(1)]],             \
                   device bfloat *hidden [[buffer(2)]], constant Mamba2NormParams &params [[buffer(3)]],       \
                   uint2 group [[threadgroup_position_in_grid]],                                               \
                   uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                       \
    threadgroup float partials[8];                                                                             \
    mamba2_group_norm_phase<Width, Groups>(y, weights, hidden, params, group, thread_index, lane, simd_group,   \
                                           partials);                                                          \
  }
// The groups of 1024 of the geometry of 8 groups and 128 heads of 64.
MAMBA2_GROUP_NORM_KERNEL(mamba2_group_norm_g8_h128, 1024, 8)
#undef MAMBA2_GROUP_NORM_KERNEL
