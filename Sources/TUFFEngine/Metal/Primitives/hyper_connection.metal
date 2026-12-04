#include <metal_stdlib>
using namespace metal;

// ============================================================================
// hyper_connection — Qwen4-Exp's multi-stream residual.
//
// Where every other architecture in this runtime carries one residual stream,
// qwen4_exp carries `G` of them (four in the pinned checkpoint) and has no
// input_layernorm or post_attention_layernorm at all. Each block reads a
// low-rank mixture of the streams and writes its output back into all of them
// through a learned per-stream gate:
//
//   normed = hc_norm(hyper)                      // grouped, centered; rmsnorm
//   t      = silu(W_down @ normed / G)           // [lowRank]     hc_lowrank_silu
//   mix    = sigmoid(W_up @ t)                   // [G * D]
//   mixed  = mean_g(mix[g] * normed[g])          // [D]           hc_combine
//   inj    = 2 * sigmoid(W_inject @ normed / G)  // [G]
//   hyper[g] += branch * inj[g]                  // [G * D]       hc_inject
//
// The three projections are ordinary INT4 GEMVs and go through the existing
// dequant path. What is here is the arithmetic between them.
//
// `hyper` stays unnormalized across the whole layer: `normed` feeds the mix
// and the injection gate, never the residual itself.
// ============================================================================

static inline float hc_sigmoid(float v) {
    return 1.0f / (1.0f + exp(-v));
}

// t[i] = silu(x[i] * scale), with scale = 1/G.
//
// The division by the stream count happens before the activation, not after,
// which matters: silu is not homogeneous.
[[kernel]]
void hc_lowrank_silu_fp16(
    device const half*  x      [[buffer(0)]],   // [lowRank] FP16
    device       half*  out    [[buffer(1)]],   // [lowRank] FP16
    constant     uint&  count  [[buffer(2)]],
    constant     float& scale  [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    const float v = float(x[gid]) * scale;
    out[gid] = half(v * hc_sigmoid(v));
}

// mixed[i] = (1/G) * sum_g sigmoid(up[g * D + i]) * normed[g * D + i]
//
// The sigmoid is folded in here rather than run as its own pass: the mix is
// G * D wide and read exactly once.
[[kernel]]
void hc_combine_fp16(
    device const half*  up      [[buffer(0)]],   // [G * D] FP16, pre-sigmoid
    device const half*  normed  [[buffer(1)]],   // [G * D] FP16
    device       half*  mixed   [[buffer(2)]],   // [D]     FP16
    constant     uint&  d       [[buffer(3)]],
    constant     uint&  groups  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= d) return;
    float acc = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const uint index = g * d + gid;
        acc += hc_sigmoid(float(up[index])) * float(normed[index]);
    }
    mixed[gid] = half(acc / float(groups));
}

// hyper[g * D + i] += branch[i] * 2 * sigmoid(injRaw[g] * scale)
//
// One thread per element of the stacked residual. The per-stream gate is
// recomputed per thread rather than staged through threadgroup memory: it is
// `groups` values wide, and at G = 4 the arithmetic is cheaper than the
// barrier would be.
[[kernel]]
void hc_inject_fp16(
    device       half*  hyper   [[buffer(0)]],   // [G * D] FP16, accumulated
    device const half*  branch  [[buffer(1)]],   // [D]     FP16
    device const half*  injRaw  [[buffer(2)]],   // [G]     FP16, pre-sigmoid
    constant     uint&  d       [[buffer(3)]],
    constant     uint&  groups  [[buffer(4)]],
    constant     float& scale   [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = d * groups;
    if (gid >= total) return;
    const uint g = gid / d;
    const uint i = gid - g * d;
    const float gate = 2.0f * hc_sigmoid(float(injRaw[g]) * scale);
    hyper[gid] = half(float(hyper[gid]) + float(branch[i]) * gate);
}

// ============================================================================
// Fused decode read side.
//
// The down and injection projections read the same normed streams, so one
// split-K pass covers both and applies the low-rank SiLU on the way out: one
// dispatch where there were three. Per row the arithmetic is
// dequant_int4_gemv_splitk's (the same 128-byte blocks, nibble order, affine
// factoring s * sum(q * x) + b * sum(x) and reductions), and the down rows are
// rounded to FP16 before the SiLU, where the unfused path stored them.
//
// Fusing the up projection into hc_combine_fp16 as well measured slower on an
// M2: the constant-folded 8,192 x 256 GEMV beats any layout that gathers a
// value's four stream rows into one threadgroup.
// ============================================================================

// Rows [0, lowRank) are the down projection, written as
// silu(half(W_down @ x) * scale); rows [lowRank, lowRank + injectRows) are the
// injection projection, written raw. One threadgroup of eight SIMD groups per
// row; the SIMD groups take interleaved 128-byte blocks.
[[kernel]]
void hc_down_inject_splitk(
    device const uint8_t* Wd        [[buffer(0)]],
    device const bfloat*  sd        [[buffer(1)]],
    device const bfloat*  bd        [[buffer(2)]],
    device const uint8_t* Wi        [[buffer(3)]],
    device const bfloat*  si        [[buffer(4)]],
    device const bfloat*  bi        [[buffer(5)]],
    device const half*    x         [[buffer(6)]],
    device       half*    lowOut    [[buffer(7)]],
    device       half*    injOut    [[buffer(8)]],
    constant     uint&    lowRank   [[buffer(9)]],
    constant     uint&    injectRows [[buffer(10)]],
    constant     uint&    N         [[buffer(11)]],
    constant     float&   scale     [[buffer(12)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint splits = 8;
    threadgroup float partial[splits];
    if (tg_idx >= lowRank + injectRows) return;
    const bool isDown = tg_idx < lowRank;
    const uint row = isDown ? tg_idx : tg_idx - lowRank;
    const uint G = quant_group_size();
    const uint n_groups = N / G;
    const uint row_bytes = N / 2;
    device const uint8_t* W_row = (isDown ? Wd : Wi) + uint(row) * row_bytes;
    device const bfloat*  s_row = (isDown ? sd : si) + uint(row) * n_groups;
    device const bfloat*  b_row = (isDown ? bd : bi) + uint(row) * n_groups;
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;

    float acc = 0.0f;
    for (uint blk = sg_idx; blk < full_blocks; blk += splits) {
        const uint byte_base = blk * 128u + lane * 4u;
        device const ushort* wp = (device const ushort*)(W_row + byte_base);
        const uint w4 = uint(wp[0]) | (uint(wp[1]) << 16);
        const uint g  = blk * groups_per_block + (lane >> lane_shift);
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint elem = byte_base * 2u;
        const half4 xa = *((device const half4*)(x + elem));
        const half4 xb = *((device const half4*)(x + elem + 4u));
        const uint b0 =  w4        & 0xFFu;
        const uint b1 = (w4 >> 8)  & 0xFFu;
        const uint b2 = (w4 >> 16) & 0xFFu;
        const uint b3 = (w4 >> 24) & 0xFFu;
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
        float dot = 0.0f;
        dot = fma(float(b0 & 0x0Fu), e0, dot); dot = fma(float(b0 >> 4), e1, dot);
        dot = fma(float(b1 & 0x0Fu), e2, dot); dot = fma(float(b1 >> 4), e3, dot);
        dot = fma(float(b2 & 0x0Fu), e4, dot); dot = fma(float(b2 >> 4), e5, dot);
        dot = fma(float(b3 & 0x0Fu), e6, dot); dot = fma(float(b3 >> 4), e7, dot);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
        acc = fma(s, dot, acc);
        acc = fma(b, sum, acc);
    }
    if (sg_idx == 0) {
        for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
            if (lane >= G / 2u) continue;
            const float s = float(s_row[g]);
            const float b = float(b_row[g]);
            const uint8_t byte = W_row[g * (G / 2u) + lane];
            const float x0 = float(x[g * G + lane * 2u]);
            const float x1 = float(x[g * G + lane * 2u + 1u]);
            float dot = fma(float(uint(byte & 0x0Fu)), x0, 0.0f);
            dot = fma(float(uint(byte >> 4)), x1, dot);
            acc = fma(s, dot, acc);
            acc = fma(b, x0 + x1, acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) partial[sg_idx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_idx == 0 && lane == 0) {
        float total = 0.0f;
        for (uint i = 0; i < splits; ++i) total += partial[i];
        if (isDown) {
            const float v = float(half(total)) * scale;
            lowOut[row] = half(v * hc_sigmoid(v));
        } else {
            injOut[row] = half(total);
        }
    }
}
