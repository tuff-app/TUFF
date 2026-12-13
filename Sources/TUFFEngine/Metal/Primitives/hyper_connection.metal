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
        const uint w4 = int4_load_w4(W_row + byte_base);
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

// ============================================================================
// Speculative verification: hc_down_inject_splitk for up to eight token rows
// through one weight read. Each row keeps the single-row kernel's arithmetic
// exactly: the same blocks per SIMD group, FMA chain, affine factoring,
// simd_sum and split order, so every output equals the decode value.
// ============================================================================
constant uint FC_HC_ROWS [[function_constant(32)]];

[[kernel]]
void hc_down_inject_splitk_rows(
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
    constant     uint&    xStride   [[buffer(13)]],
    constant     uint&    lowStride [[buffer(14)]],
    constant     uint&    injStride [[buffer(15)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint splits = 8;
    constexpr uint max_rows = 8;
    const uint R = FC_HC_ROWS;
    threadgroup float partial[max_rows][splits];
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

    float acc[max_rows];
    for (uint r = 0; r < max_rows; ++r) acc[r] = 0.0f;
    for (uint blk = sg_idx; blk < full_blocks; blk += splits) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint w4 = int4_load_w4(W_row + byte_base);
        const uint g  = blk * groups_per_block + (lane >> lane_shift);
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint elem = byte_base * 2u;
        const uint b0 =  w4        & 0xFFu;
        const uint b1 = (w4 >> 8)  & 0xFFu;
        const uint b2 = (w4 >> 16) & 0xFFu;
        const uint b3 = (w4 >> 24) & 0xFFu;
        const float q0 = float(b0 & 0x0Fu), q1 = float(b0 >> 4);
        const float q2 = float(b1 & 0x0Fu), q3 = float(b1 >> 4);
        const float q4 = float(b2 & 0x0Fu), q5 = float(b2 >> 4);
        const float q6 = float(b3 & 0x0Fu), q7 = float(b3 >> 4);
        for (uint r = 0; r < R; ++r) {
            device const half* xr = x + r * xStride;
            const half4 xa = *((device const half4*)(xr + elem));
            const half4 xb = *((device const half4*)(xr + elem + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
            float dot = 0.0f;
            dot = fma(q0, e0, dot); dot = fma(q1, e1, dot);
            dot = fma(q2, e2, dot); dot = fma(q3, e3, dot);
            dot = fma(q4, e4, dot); dot = fma(q5, e5, dot);
            dot = fma(q6, e6, dot); dot = fma(q7, e7, dot);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            acc[r] = fma(s, dot, acc[r]);
            acc[r] = fma(b, sum, acc[r]);
        }
    }
    if (sg_idx == 0) {
        for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
            if (lane >= G / 2u) continue;
            const float s = float(s_row[g]);
            const float b = float(b_row[g]);
            const uint8_t byte = W_row[g * (G / 2u) + lane];
            for (uint r = 0; r < R; ++r) {
                device const half* xr = x + r * xStride;
                const float x0 = float(xr[g * G + lane * 2u]);
                const float x1 = float(xr[g * G + lane * 2u + 1u]);
                float dot = fma(float(uint(byte & 0x0Fu)), x0, 0.0f);
                dot = fma(float(uint(byte >> 4)), x1, dot);
                acc[r] = fma(s, dot, acc[r]);
                acc[r] = fma(b, x0 + x1, acc[r]);
            }
        }
    }
    for (uint r = 0; r < R; ++r) {
        const float total = simd_sum(acc[r]);
        if (lane == 0) partial[r][sg_idx] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_idx == 0 && lane < R) {
        const uint r = lane;
        float total = 0.0f;
        for (uint i = 0; i < splits; ++i) total += partial[r][i];
        if (isDown) {
            const float v = float(half(total)) * scale;
            lowOut[r * lowStride + row] = half(v * hc_sigmoid(v));
        } else {
            injOut[r * injStride + row] = half(total);
        }
    }
}

// ============================================================================
// Several token rows per dispatch, for speculative verification. Each kernel
// below does, per row, exactly what its one-row kernel does; only the
// addressing adds a row index (the grid's y).
// ============================================================================

// rmsnorm_bf16w_grouped_centered (rmsnorm.metal) per row: threadgroup
// (group, row), 256 threads as the one-row encoder dispatches it. The block
// reduction is a copy of rmsnorm.metal's rms_block_inv.
[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_grouped_norm_centered_rows(
    device const half*   x          [[buffer(0)]],   // [rows, groups * D]
    device const bfloat* weight     [[buffer(1)]],   // [groups * D]
    device       half*   out        [[buffer(2)]],   // [rows, groups * D]
    constant     uint&   D          [[buffer(3)]],
    constant     float&  eps        [[buffer(4)]],
    constant     uint&   groups     [[buffer(5)]],
    uint2 tg                [[threadgroup_position_in_grid]],
    uint2 lid2              [[thread_position_in_threadgroup]],
    uint2 lsize2            [[threads_per_threadgroup]],
    uint  simd_lane_id      [[thread_index_in_simdgroup]],
    uint  simd_group_id     [[simdgroup_index_in_threadgroup]],
    uint  simdgroups        [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial[8];
    const uint lid = lid2.x;
    const uint lsize = lsize2.x;
    const uint group = tg.x;
    const uint base = (tg.y * groups + group) * D;
    device const half*   xg = x + base;
    device const bfloat* wg = weight + group * D;
    device       half*   og = out + base;

    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        float v = float(xg[i]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        float v = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        v = simd_sum(v);
        if (simd_lane_id == 0) {
            float mean_sq = v / float(D);
            partial[0] = rsqrt(mean_sq + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[0];
    for (uint i = lid; i < D; i += lsize) {
        float xv = float(xg[i]);
        float wv = 1.0f + float(wg[i]);
        og[i] = half(xv * inv * wv);
    }
}

// hc_combine_fp16 per row. Thread (i, row).
[[kernel]]
void hc_combine_rows_fp16(
    device const half*  up      [[buffer(0)]],   // [rows, G * D]
    device const half*  normed  [[buffer(1)]],   // [rows, G * D]
    device       half*  mixed   [[buffer(2)]],   // [rows, D]
    constant     uint&  d       [[buffer(3)]],
    constant     uint&  groups  [[buffer(4)]],
    uint2 gid2 [[thread_position_in_grid]]
) {
    const uint gid = gid2.x;
    if (gid >= d) return;
    device const half* u = up + gid2.y * groups * d;
    device const half* n = normed + gid2.y * groups * d;
    float acc = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const uint index = g * d + gid;
        acc += hc_sigmoid(float(u[index])) * float(n[index]);
    }
    mixed[gid2.y * d + gid] = half(acc / float(groups));
}

// hc_inject_fp16 per row. Thread (element, row).
[[kernel]]
void hc_inject_rows_fp16(
    device       half*  hyper   [[buffer(0)]],   // [rows, G * D]
    device const half*  branch  [[buffer(1)]],   // [rows, D]
    device const half*  injRaw  [[buffer(2)]],   // [rows, G]
    constant     uint&  d       [[buffer(3)]],
    constant     uint&  groups  [[buffer(4)]],
    constant     float& scale   [[buffer(5)]],
    uint2 gid2 [[thread_position_in_grid]]
) {
    const uint total = d * groups;
    const uint gid = gid2.x;
    if (gid >= total) return;
    const uint row = gid2.y;
    const uint g = gid / d;
    const uint i = gid - g * d;
    const float gate = 2.0f * hc_sigmoid(float(injRaw[row * groups + g]) * scale);
    device half* h = hyper + row * total;
    h[gid] = half(float(h[gid]) + float(branch[row * d + i]) * gate);
}

// ============================================================================
// Fused hyper-connection inject + grouped centered RMSNorm.
//
// In every layer, the attention branch writes into `hyper` through `injRaw`
// and the feed-forward hyper-connection immediately runs grouped centered
// RMSNorm over the updated `hyper`. Doing both in one 256-thread-per-stream
// threadgroup updates `hyper` in place and computes the exact same stride-256
// sum-of-squares and normalized output without re-reading `hyper` from DRAM.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_inject_and_norm_grouped_centered(
    device       half*   hyper      [[buffer(0)]],   // [G * D] FP16, updated in place
    device const half*   branch     [[buffer(1)]],   // [D]     FP16
    device const half*   injRaw     [[buffer(2)]],   // [G]     FP16
    device const bfloat* weight     [[buffer(3)]],   // [G * D] BF16
    device       half*   out        [[buffer(4)]],   // [G * D] FP16
    constant     uint&   D          [[buffer(5)]],
    constant     float&  eps        [[buffer(6)]],
    constant     uint&   groups     [[buffer(7)]],
    constant     float&  scale      [[buffer(8)]],
    uint  group             [[threadgroup_position_in_grid]],
    uint  lid               [[thread_position_in_threadgroup]],
    uint  lsize             [[threads_per_threadgroup]],
    uint  simd_lane_id      [[thread_index_in_simdgroup]],
    uint  simd_group_id     [[simdgroup_index_in_threadgroup]],
    uint  simdgroups        [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial[8];
    const float gate = 2.0f * hc_sigmoid(float(injRaw[group]) * scale);
    device       half*   hg = hyper + group * D;
    device const bfloat* wg = weight + group * D;
    device       half*   og = out + group * D;

    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        const half updated = half(float(hg[i]) + float(branch[i]) * gate);
        hg[i] = updated;
        const float v = float(updated);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        float v = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        v = simd_sum(v);
        if (simd_lane_id == 0) {
            float mean_sq = v / float(D);
            partial[0] = rsqrt(mean_sq + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[0];
    for (uint i = lid; i < D; i += lsize) {
        const float xv = float(hg[i]);
        const float wv = 1.0f + float(wg[i]);
        og[i] = half(xv * inv * wv);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_inject_and_norm_grouped_centered_rows(
    device       half*   hyper      [[buffer(0)]],   // [rows, G * D] FP16, updated in place
    device const half*   branch     [[buffer(1)]],   // [rows, D]     FP16
    device const half*   injRaw     [[buffer(2)]],   // [rows, G]     FP16
    device const bfloat* weight     [[buffer(3)]],   // [G * D]       BF16
    device       half*   out        [[buffer(4)]],   // [rows, G * D] FP16
    constant     uint&   D          [[buffer(5)]],
    constant     float&  eps        [[buffer(6)]],
    constant     uint&   groups     [[buffer(7)]],
    constant     float&  scale      [[buffer(8)]],
    uint2 tg                [[threadgroup_position_in_grid]],
    uint2 lid2              [[thread_position_in_threadgroup]],
    uint2 lsize2            [[threads_per_threadgroup]],
    uint  simd_lane_id      [[thread_index_in_simdgroup]],
    uint  simd_group_id     [[simdgroup_index_in_threadgroup]],
    uint  simdgroups        [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial[8];
    const uint lid = lid2.x;
    const uint lsize = lsize2.x;
    const uint group = tg.x;
    const uint row = tg.y;
    const float gate = 2.0f * hc_sigmoid(float(injRaw[row * groups + group]) * scale);
    const uint base = (row * groups + group) * D;
    device       half*   hg = hyper + base;
    device const half*   br = branch + row * D;
    device const bfloat* wg = weight + group * D;
    device       half*   og = out + base;

    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        const half updated = half(float(hg[i]) + float(br[i]) * gate);
        hg[i] = updated;
        const float v = float(updated);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        float v = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        v = simd_sum(v);
        if (simd_lane_id == 0) {
            float mean_sq = v / float(D);
            partial[0] = rsqrt(mean_sq + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[0];
    for (uint i = lid; i < D; i += lsize) {
        const float xv = float(hg[i]);
        const float wv = 1.0f + float(wg[i]);
        og[i] = half(xv * inv * wv);
    }
}
