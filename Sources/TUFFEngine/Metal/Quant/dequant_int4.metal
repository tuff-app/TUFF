#include <metal_stdlib>
using namespace metal;

// ============================================================================
// dequant_int4 — MLX `affine` 4-bit dequant.
//
// Layout (per row of length N):
//   W       : N/2 bytes. Low nibble of byte k = component 2k (unsigned 0..15),
//             high nibble = component 2k+1.
//   scales  : N/64 BF16, one per group of 64.
//   biases  : N/64 BF16, one per group of 64.
//   value   : w[i] = float(nibble[i]) * scale[i/64] + bias[i/64].
//
// Affine factoring for GEMV (sum over a group of 64):
//   sum_k (q_k * s + b) * x_k = s * sum_k(q_k * x_k) + b * sum_k x_k
// so scale and bias each cost one mul + one FMA per group instead of per
// element; the per-element inner loop keeps the scalar path's FMA count.
// ============================================================================

// Affine group size. 64 everywhere in the lineup until Qwen3.8 Flash Next,
// whose checkpoint is quantized at 32 — not a preference but a requirement,
// since its n-gram PLE rows are 160 values wide and 160 is not divisible by 64.
//
// Specialized rather than passed at runtime: the group size sets the block
// geometry below, and constant-folding it keeps the existing 64 path compiling
// to exactly what it did before.
// The group size itself lives in quant_group.metal.
constant uint FC_INT4_M [[function_constant(20)]];
constant uint FC_INT4_N [[function_constant(21)]];
constant bool FC_INT4_USE_FC [[function_constant(22)]];
constant uint FC_INT4_QKV_MQ [[function_constant(23)]];
constant uint FC_INT4_QKV_MKV [[function_constant(24)]];
constant uint FC_INT4_QKV_N [[function_constant(25)]];
constant bool FC_INT4_QKV_USE_FC [[function_constant(26)]];

static inline uint int4_fc_m(constant uint& M) {
    return (is_function_constant_defined(FC_INT4_USE_FC) &&
            FC_INT4_USE_FC &&
            is_function_constant_defined(FC_INT4_M)) ? FC_INT4_M : M;
}

static inline uint int4_fc_n(constant uint& N) {
    return (is_function_constant_defined(FC_INT4_USE_FC) &&
            FC_INT4_USE_FC &&
            is_function_constant_defined(FC_INT4_N)) ? FC_INT4_N : N;
}

static inline uint int4_qkv_fc_mq(constant uint& Mq) {
    return (is_function_constant_defined(FC_INT4_QKV_USE_FC) &&
            FC_INT4_QKV_USE_FC &&
            is_function_constant_defined(FC_INT4_QKV_MQ)) ? FC_INT4_QKV_MQ : Mq;
}

static inline uint int4_qkv_fc_mkv(constant uint& Mkv) {
    return (is_function_constant_defined(FC_INT4_QKV_USE_FC) &&
            FC_INT4_QKV_USE_FC &&
            is_function_constant_defined(FC_INT4_QKV_MKV)) ? FC_INT4_QKV_MKV : Mkv;
}

static inline uint int4_qkv_fc_n(constant uint& N) {
    return (is_function_constant_defined(FC_INT4_QKV_USE_FC) &&
            FC_INT4_QKV_USE_FC &&
            is_function_constant_defined(FC_INT4_QKV_N)) ? FC_INT4_QKV_N : N;
}

inline uint nib_lo(uint8_t b) { return uint(b & 0x0F); }
inline uint nib_hi(uint8_t b) { return uint(b >> 4); }


kernel void embed_lookup_int4(
    device const uint8_t* table     [[buffer(0)]],   // [V, D/2] nibbles
    device const bfloat*  scales    [[buffer(1)]],   // [V, D/64] BF16
    device const bfloat*  biases    [[buffer(2)]],   // [V, D/64] BF16
    device half*          out       [[buffer(3)]],   // [D] FP16
    constant uint&        token_id  [[buffer(4)]],
    constant uint&        D         [[buffer(5)]],
    constant float&       out_scale [[buffer(6)]],   // pass 1.0 to disable
    uint                  gid       [[thread_position_in_grid]]
) {
    if (gid >= D) return;
    const uint groups_per_row = D / quant_group_size();
    device const uint8_t* row_q = table  + uint(token_id) * (D / 2u);
    device const bfloat*  row_s = scales + uint(token_id) * groups_per_row;
    device const bfloat*  row_b = biases + uint(token_id) * groups_per_row;
    uint8_t byte = row_q[gid >> 1];
    uint    q    = (gid & 1u) ? uint(byte >> 4) : uint(byte & 0xFu);
    float   s    = float(row_s[gid / quant_group_size()]);
    float   b    = float(row_b[gid / quant_group_size()]);
    out[gid] = half((float(q) * s + b) * out_scale);
}

// y[m] = sum_{n} W[m, n] * x[n]. One-SIMD-per-row variant: 32 threads
// cooperate on a single output row, each handling 2 elements per group of 64
// (one byte → two nibbles). simd_sum reduces across the group; lane 0 writes.
//
// Requires N % 64 == 0 (per group of 64). Validated at the wrapper.
// Each threadgroup handles eight consecutive rows, one SIMD per row. The
// larger work unit gives the scheduler enough independent rows while sharing
// the L1-cached input-vector reads.
static inline void dequant_int4_gemv_simd_body(
    device const uint8_t* W,
    device const bfloat*  scales,
    device const bfloat*  biases,
    device const half*    x,
    device half*          y,
    uint                  M,
    uint                  N,
    uint                  rows_per_tg,
    uint                  tg_idx,
    uint                  sg_idx,
    uint                  lane,
    device const half*    output_gate = nullptr
) {
    const uint row = tg_idx * rows_per_tg + sg_idx;
    if (row >= M) return;
    const uint n_groups  = N / quant_group_size();
    const uint row_bytes = N / 2;
    device const uint8_t* W_row = W      + uint(row) * row_bytes;
    device const bfloat*  s_row = scales + uint(row) * n_groups;
    device const bfloat*  b_row = biases + uint(row) * n_groups;

    float acc = 0.0f;
    // The vectorized row path reads
    // weights a uint (4 bytes = 8 nibbles) and x as half4 in 4-group (128-byte)
    // blocks, with a scalar byte-per-lane remainder. Within a block the 32
    // lanes split 8-per-group, each handling 8 contiguous elements of one
    // 64-element group, so the affine factoring s·Σqx + b·Σx is preserved
    // (simd_sum aggregates; s/b are constant within a group). Aligned: row
    // stride N/2 and weightsOffset are multiples of 4; x is
    // half4-aligned (lane*8 elements). N=2816/4096/8192 → 44/64/128 groups, all
    // exact 4-blocks; the remainder covers any non-multiple-of-4 group count.
    // A block is the 128 bytes a SIMD reads at four bytes per lane. How many
    // affine groups that spans, and how many lanes share one group, both fall
    // out of the group size: a group of G values occupies G/2 bytes, so a
    // block covers 256/G groups and G/8 lanes cover one group. G=64 gives the
    // original 4 groups per block and 8 lanes per group.
    const uint G = quant_group_size();
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        // Read the 4-byte weight chunk as two ushorts. The resident weight
        // tensors are 2-byte aligned but NOT 4-byte aligned (BF16 scale/bias
        // regions leave a 2-aligned weightsOffset), so a `uint*` load would be
        // misaligned (undefined → garbage); a `ushort*` load is safe (row stride
        // N/2, weightsOffset, and byte_base are all even) and halves the loads
        // vs byte-by-byte.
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
    // Remainder groups, one byte per lane. A group of G values is G/2 bytes,
    // so only the first G/2 lanes have work; at G=64 that is all 32 of them,
    // which is why this used to need no guard.
    for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
        if (lane >= G / 2u) continue;
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint8_t byte = W_row[g * (G / 2u) + lane];
        const float x0 = float(x[g * G + lane * 2u]);
        const float x1 = float(x[g * G + lane * 2u + 1u]);
        float dot = fma(float(uint(byte & 0x0Fu)), x0, 0.0f);
        dot = fma(float(uint(byte >> 4)), x1, dot);
        const float sum = x0 + x1;
        acc = fma(s, dot, acc);
        acc = fma(b, sum, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        // Gated shared experts can exceed FP16 before attenuation. Apply the
        // gate to the FP32 accumulation so Inf * 0 cannot poison the residual.
        if (output_gate != nullptr) acc *= 1.0f / (1.0f + exp(-float(output_gate[0])));
        y[row] = half(acc);
    }
}

kernel void dequant_int4_gemv_gated(
    device const uint8_t* W [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const half* x [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant uint& M [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    device const half* output_gate [[buffer(7)]],
    uint3 tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    dequant_int4_gemv_simd_body(W, scales, biases, x + tg_idx.y * N,
                              y + tg_idx.y * M, M, N,
                              8u, tg_idx.x, sg_idx, lane, output_gate + tg_idx.y);
}

/// Few output rows over a long input, such as a hyper-connection's 4 or 256
/// rows over all streams (8,192 values). One SIMD group per row walks the whole
/// input alone there and leaves most of the GPU idle; here a threadgroup owns
/// one row and its eight SIMD groups take interleaved 128-byte blocks, then add
/// their partial sums. The per-block arithmetic is `dequant_int4_gemv_simd`'s.
kernel void dequant_int4_gemv_splitk(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    x      [[buffer(3)]],
    device half*          y      [[buffer(4)]],
    constant uint&        M      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    uint                  tg_idx [[threadgroup_position_in_grid]],
    uint                  sg_idx [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint splits = 8;
    threadgroup float partial[splits];
    const uint MM = int4_fc_m(M);
    const uint NN = int4_fc_n(N);
    const uint row = tg_idx;
    if (row >= MM) return;
    const uint G = quant_group_size();
    const uint n_groups = NN / G;
    const uint row_bytes = NN / 2;
    device const uint8_t* W_row = W + uint(row) * row_bytes;
    device const bfloat*  s_row = scales + uint(row) * n_groups;
    device const bfloat*  b_row = biases + uint(row) * n_groups;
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
    // Remainder groups, one byte per lane, on the first SIMD group.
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
        y[row] = half(total);
    }
}

kernel void dequant_int4_gemv_simd(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    x      [[buffer(3)]],
    device half*          y      [[buffer(4)]],
    constant uint&        M      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    uint                  tg_idx [[threadgroup_position_in_grid]],
    uint                  sg_idx [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint rows_per_tg = 8;
    const uint MM = int4_fc_m(M);
    const uint NN = int4_fc_n(N);
    dequant_int4_gemv_simd_body(W, scales, biases, x, y, MM, NN,
                                rows_per_tg, tg_idx, sg_idx, lane);
}

static inline float int4_dot8(uint w4, float e0, float e1, float e2, float e3,
                              float e4, float e5, float e6, float e7) {
    float dot = 0.0f;
    dot = fma(float(w4 & 0x0Fu), e0, dot); dot = fma(float((w4 >> 4) & 0x0Fu), e1, dot);
    dot = fma(float((w4 >> 8) & 0x0Fu), e2, dot); dot = fma(float((w4 >> 12) & 0x0Fu), e3, dot);
    dot = fma(float((w4 >> 16) & 0x0Fu), e4, dot); dot = fma(float((w4 >> 20) & 0x0Fu), e5, dot);
    dot = fma(float((w4 >> 24) & 0x0Fu), e6, dot); dot = fma(float(w4 >> 28), e7, dot);
    return dot;
}

// 8-SIMD/TG, 2 output rows per SIMD: shares `x` loads and group sums across
// 2 rows at full threadgroup occupancy (~97 GB/s on M2 LM head, bit-exact).
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_int4_gemv_r2_sg8(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    x      [[buffer(3)]],
    device half*          y      [[buffer(4)]],
    constant uint&        M      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    uint                  tg_idx [[threadgroup_position_in_grid]],
    uint                  sg_idx [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    const uint MM = int4_fc_m(M);
    const uint NN = int4_fc_n(N);
    const uint row0 = (tg_idx * 8u + sg_idx) * 2u;
    if (row0 >= MM) return;
    const bool has1 = (row0 + 1u) < MM;
    const uint G = quant_group_size();
    const uint n_groups = NN / G;
    const uint row_bytes = NN / 2u;
    device const uint8_t* W0 = W + uint(row0) * row_bytes;
    device const uint8_t* W1 = has1 ? (W0 + row_bytes) : W0;
    device const bfloat* S0 = scales + uint(row0) * n_groups;
    device const bfloat* S1 = has1 ? (S0 + n_groups) : S0;
    device const bfloat* B0 = biases + uint(row0) * n_groups;
    device const bfloat* B1 = has1 ? (B0 + n_groups) : B0;
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint g = blk * groups_per_block + (lane >> lane_shift);
        const uint elem = byte_base * 2u;
        const half4 xa = *((device const half4*)(x + elem));
        const half4 xb = *((device const half4*)(x + elem + 4u));
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
        const uint w0 = int4_load_w4(W0 + byte_base);
        a0 = fma(float(S0[g]), int4_dot8(w0, e0, e1, e2, e3, e4, e5, e6, e7), a0);
        a0 = fma(float(B0[g]), sum, a0);
        const uint w1 = int4_load_w4(W1 + byte_base);
        a1 = fma(float(S1[g]), int4_dot8(w1, e0, e1, e2, e3, e4, e5, e6, e7), a1);
        a1 = fma(float(B1[g]), sum, a1);
    }
    for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
        if (lane >= G / 2u) continue;
        const float x0 = float(x[g * G + lane * 2u]);
        const float x1 = float(x[g * G + lane * 2u + 1u]);
        const float sum = x0 + x1;
        const uint8_t b0 = W0[g * (G / 2u) + lane];
        a0 = fma(float(S0[g]), fma(float(uint(b0 >> 4)), x1, float(uint(b0 & 0x0Fu)) * x0), a0);
        a0 = fma(float(B0[g]), sum, a0);
        const uint8_t b1 = W1[g * (G / 2u) + lane];
        a1 = fma(float(S1[g]), fma(float(uint(b1 >> 4)), x1, float(uint(b1 & 0x0Fu)) * x0), a1);
        a1 = fma(float(B1[g]), sum, a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        y[row0] = half(a0);
        if (has1) y[row0 + 1u] = half(a1);
    }
}

// 8-SIMD/TG, 4 output rows per SIMD: amortizes `x` loads across 4 rows for
// short-K, tall-M projections (e.g. hc_mix_up 8192x256, +41% on M2, bit-exact).
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_int4_gemv_r4_sg8(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    x      [[buffer(3)]],
    device half*          y      [[buffer(4)]],
    constant uint&        M      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    uint                  tg_idx [[threadgroup_position_in_grid]],
    uint                  sg_idx [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    const uint MM = int4_fc_m(M);
    const uint NN = int4_fc_n(N);
    const uint row0 = (tg_idx * 8u + sg_idx) * 4u;
    if (row0 >= MM) return;
    const uint r1 = min(row0 + 1u, MM - 1u);
    const uint r2 = min(row0 + 2u, MM - 1u);
    const uint r3 = min(row0 + 3u, MM - 1u);
    const uint G = quant_group_size();
    const uint n_groups = NN / G;
    const uint row_bytes = NN / 2u;
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint g = blk * groups_per_block + (lane >> lane_shift);
        const uint elem = byte_base * 2u;
        const half4 xa = *((device const half4*)(x + elem));
        const half4 xb = *((device const half4*)(x + elem + 4u));
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
        const uint w0 = int4_load_w4(W + row0 * row_bytes + byte_base);
        a0 = fma(float(scales[row0 * n_groups + g]), int4_dot8(w0, e0, e1, e2, e3, e4, e5, e6, e7), a0);
        a0 = fma(float(biases[row0 * n_groups + g]), sum, a0);
        const uint w1 = int4_load_w4(W + r1 * row_bytes + byte_base);
        a1 = fma(float(scales[r1 * n_groups + g]), int4_dot8(w1, e0, e1, e2, e3, e4, e5, e6, e7), a1);
        a1 = fma(float(biases[r1 * n_groups + g]), sum, a1);
        const uint w2 = int4_load_w4(W + r2 * row_bytes + byte_base);
        a2 = fma(float(scales[r2 * n_groups + g]), int4_dot8(w2, e0, e1, e2, e3, e4, e5, e6, e7), a2);
        a2 = fma(float(biases[r2 * n_groups + g]), sum, a2);
        const uint w3 = int4_load_w4(W + r3 * row_bytes + byte_base);
        a3 = fma(float(scales[r3 * n_groups + g]), int4_dot8(w3, e0, e1, e2, e3, e4, e5, e6, e7), a3);
        a3 = fma(float(biases[r3 * n_groups + g]), sum, a3);
    }
    for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
        if (lane >= G / 2u) continue;
        const float x0 = float(x[g * G + lane * 2u]);
        const float x1 = float(x[g * G + lane * 2u + 1u]);
        const float sum = x0 + x1;
        const uint off = g * (G / 2u) + lane;
        const uint8_t b0 = W[row0 * row_bytes + off];
        a0 = fma(float(scales[row0 * n_groups + g]), fma(float(uint(b0 >> 4)), x1, float(uint(b0 & 0x0Fu)) * x0), a0);
        a0 = fma(float(biases[row0 * n_groups + g]), sum, a0);
        const uint8_t b1 = W[r1 * row_bytes + off];
        a1 = fma(float(scales[r1 * n_groups + g]), fma(float(uint(b1 >> 4)), x1, float(uint(b1 & 0x0Fu)) * x0), a1);
        a1 = fma(float(biases[r1 * n_groups + g]), sum, a1);
        const uint8_t b2 = W[r2 * row_bytes + off];
        a2 = fma(float(scales[r2 * n_groups + g]), fma(float(uint(b2 >> 4)), x1, float(uint(b2 & 0x0Fu)) * x0), a2);
        a2 = fma(float(biases[r2 * n_groups + g]), sum, a2);
        const uint8_t b3 = W[r3 * row_bytes + off];
        a3 = fma(float(scales[r3 * n_groups + g]), fma(float(uint(b3 >> 4)), x1, float(uint(b3 & 0x0Fu)) * x0), a3);
        a3 = fma(float(biases[r3 * n_groups + g]), sum, a3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        y[row0] = half(a0);
        if (row0 + 1u < MM) y[row0 + 1u] = half(a1);
        if (row0 + 2u < MM) y[row0 + 2u] = half(a2);
        if (row0 + 3u < MM) y[row0 + 3u] = half(a3);
    }
}

// Fused shared-expert gate + up + SiLU*up in one pass, sharing `x` loads and
// group sums across gate and up. Rounds gate and up to FP16 before SiLU so
// output matches unfused `encodePair` + `silu_mul_fp16` bit for bit.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void shared_int4_gate_up_silu_simd(
    device const uint8_t* gW      [[buffer(0)]],
    device const bfloat*  gScales [[buffer(1)]],
    device const bfloat*  gBiases [[buffer(2)]],
    device const uint8_t* uW      [[buffer(3)]],
    device const bfloat*  uScales [[buffer(4)]],
    device const bfloat*  uBiases [[buffer(5)]],
    device const half*    x       [[buffer(6)]],
    device half*          act     [[buffer(7)]],
    constant uint&        M       [[buffer(8)]],
    constant uint&        N       [[buffer(9)]],
    uint                  tg_idx  [[threadgroup_position_in_grid]],
    uint                  sg_idx  [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    const uint MM = int4_fc_m(M);
    const uint NN = int4_fc_n(N);
    const uint row = tg_idx * 8u + sg_idx;
    if (row >= MM) return;
    const uint G = quant_group_size();
    const uint n_groups = NN / G;
    const uint row_bytes = NN / 2u;
    device const uint8_t* gW_row = gW + row * row_bytes;
    device const uint8_t* uW_row = uW + row * row_bytes;
    device const bfloat*  gS_row = gScales + row * n_groups;
    device const bfloat*  gB_row = gBiases + row * n_groups;
    device const bfloat*  uS_row = uScales + row * n_groups;
    device const bfloat*  uB_row = uBiases + row * n_groups;

    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint g = blk * groups_per_block + (lane >> lane_shift);
        const uint elem = byte_base * 2u;
        const half4 xa = *((device const half4*)(x + elem));
        const half4 xb = *((device const half4*)(x + elem + 4u));
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;

        const uint gw4 = int4_load_w4(gW_row + byte_base);
        g_acc = fma(float(gS_row[g]), int4_dot8(gw4, e0, e1, e2, e3, e4, e5, e6, e7), g_acc);
        g_acc = fma(float(gB_row[g]), sum, g_acc);

        const uint uw4 = int4_load_w4(uW_row + byte_base);
        u_acc = fma(float(uS_row[g]), int4_dot8(uw4, e0, e1, e2, e3, e4, e5, e6, e7), u_acc);
        u_acc = fma(float(uB_row[g]), sum, u_acc);
    }
    for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
        if (lane >= G / 2u) continue;
        const float x0 = float(x[g * G + lane * 2u]);
        const float x1 = float(x[g * G + lane * 2u + 1u]);
        const float sum = x0 + x1;
        const uint8_t gb = gW_row[g * (G / 2u) + lane];
        g_acc = fma(float(gS_row[g]), fma(float(uint(gb >> 4)), x1, float(uint(gb & 0x0Fu)) * x0), g_acc);
        g_acc = fma(float(gB_row[g]), sum, g_acc);
        const uint8_t ub = uW_row[g * (G / 2u) + lane];
        u_acc = fma(float(uS_row[g]), fma(float(uint(ub >> 4)), x1, float(uint(ub & 0x0Fu)) * x0), u_acc);
        u_acc = fma(float(uB_row[g]), sum, u_acc);
    }
    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (lane == 0) {
        const float gh = float(half(g_acc));
        const float uh = float(half(u_acc));
        act[row] = half((gh / (1.0f + exp(-gh))) * uh);
    }
}

// Fused shared-expert gate + up + GELU*up in one pass (Gemma 4 dense/shared
// FFNs). Rounds gate and up to FP16 before GELU so output matches unfused
// `encodePair` + `gelu_mul_fp16` bit for bit.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void shared_int4_gate_up_gelu_simd(
    device const uint8_t* gW      [[buffer(0)]],
    device const bfloat*  gScales [[buffer(1)]],
    device const bfloat*  gBiases [[buffer(2)]],
    device const uint8_t* uW      [[buffer(3)]],
    device const bfloat*  uScales [[buffer(4)]],
    device const bfloat*  uBiases [[buffer(5)]],
    device const half*    x       [[buffer(6)]],
    device half*          act     [[buffer(7)]],
    constant uint&        M       [[buffer(8)]],
    constant uint&        N       [[buffer(9)]],
    uint                  tg_idx  [[threadgroup_position_in_grid]],
    uint                  sg_idx  [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    const uint MM = int4_fc_m(M);
    const uint NN = int4_fc_n(N);
    const uint row = tg_idx * 8u + sg_idx;
    if (row >= MM) return;
    const uint G = quant_group_size();
    const uint n_groups = NN / G;
    const uint row_bytes = NN / 2u;
    device const uint8_t* gW_row = gW + row * row_bytes;
    device const uint8_t* uW_row = uW + row * row_bytes;
    device const bfloat*  gS_row = gScales + row * n_groups;
    device const bfloat*  gB_row = gBiases + row * n_groups;
    device const bfloat*  uS_row = uScales + row * n_groups;
    device const bfloat*  uB_row = uBiases + row * n_groups;

    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint g = blk * groups_per_block + (lane >> lane_shift);
        const uint elem = byte_base * 2u;
        const half4 xa = *((device const half4*)(x + elem));
        const half4 xb = *((device const half4*)(x + elem + 4u));
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;

        const uint gw4 = int4_load_w4(gW_row + byte_base);
        g_acc = fma(float(gS_row[g]), int4_dot8(gw4, e0, e1, e2, e3, e4, e5, e6, e7), g_acc);
        g_acc = fma(float(gB_row[g]), sum, g_acc);

        const uint uw4 = int4_load_w4(uW_row + byte_base);
        u_acc = fma(float(uS_row[g]), int4_dot8(uw4, e0, e1, e2, e3, e4, e5, e6, e7), u_acc);
        u_acc = fma(float(uB_row[g]), sum, u_acc);
    }
    for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
        if (lane >= G / 2u) continue;
        const float x0 = float(x[g * G + lane * 2u]);
        const float x1 = float(x[g * G + lane * 2u + 1u]);
        const float sum = x0 + x1;
        const uint8_t gb = gW_row[g * (G / 2u) + lane];
        g_acc = fma(float(gS_row[g]), fma(float(uint(gb >> 4)), x1, float(uint(gb & 0x0Fu)) * x0), g_acc);
        g_acc = fma(float(gB_row[g]), sum, g_acc);
        const uint8_t ub = uW_row[g * (G / 2u) + lane];
        u_acc = fma(float(uS_row[g]), fma(float(uint(ub >> 4)), x1, float(uint(ub & 0x0Fu)) * x0), u_acc);
        u_acc = fma(float(uB_row[g]), sum, u_acc);
    }
    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (lane == 0) {
        const float gh = float(half(g_acc));
        const float uh = float(half(u_acc));
        act[row] = half(gelu_pytorch_tanh(gh) * uh);
    }
}

kernel void dequant_int4_gemv_pair_simd(
    device const uint8_t* aW      [[buffer(0)]],
    device const bfloat*  aScales [[buffer(1)]],
    device const bfloat*  aBiases [[buffer(2)]],
    device const uint8_t* bW      [[buffer(3)]],
    device const bfloat*  bScales [[buffer(4)]],
    device const bfloat*  bBiases [[buffer(5)]],
    device const half*    x       [[buffer(6)]],
    device half*          aY      [[buffer(7)]],
    device half*          bY      [[buffer(8)]],
    constant uint&        M       [[buffer(9)]],
    constant uint&        N       [[buffer(10)]],
    uint                  tg_idx  [[threadgroup_position_in_grid]],
    uint                  sg_idx  [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    constexpr uint rows_per_tg = 8;
    const uint MM = int4_fc_m(M);
    const uint NN = int4_fc_n(N);
    const uint global_row = tg_idx * rows_per_tg + sg_idx;
    if (global_row >= 2u * MM) { return; }
    if (global_row < MM) {
        dequant_int4_gemv_simd_body(aW, aScales, aBiases, x, aY, MM, NN,
                                    1u, global_row, 0u, lane);
    } else {
        dequant_int4_gemv_simd_body(bW, bScales, bBiases, x, bY, MM, NN,
                                    1u, global_row - MM, 0u, lane);
    }
}

kernel void dequant_int4_qkv_gemv_simd(
    device const uint8_t* qW      [[buffer(0)]],
    device const bfloat*  qScales [[buffer(1)]],
    device const bfloat*  qBiases [[buffer(2)]],
    device const uint8_t* kW      [[buffer(3)]],
    device const bfloat*  kScales [[buffer(4)]],
    device const bfloat*  kBiases [[buffer(5)]],
    device const uint8_t* vW      [[buffer(6)]],
    device const bfloat*  vScales [[buffer(7)]],
    device const bfloat*  vBiases [[buffer(8)]],
    device const half*    x       [[buffer(9)]],
    device half*          qY      [[buffer(10)]],
    device half*          kY      [[buffer(11)]],
    device half*          vY      [[buffer(12)]],
    constant uint&        Mq      [[buffer(13)]],
    constant uint&        Mkv     [[buffer(14)]],
    constant uint&        N       [[buffer(15)]],
    uint                  tg_idx  [[threadgroup_position_in_grid]],
    uint                  sg_idx  [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    constexpr uint rows_per_tg = 8;
    const uint QQ = int4_qkv_fc_mq(Mq);
    const uint KK = int4_qkv_fc_mkv(Mkv);
    const uint NN = int4_qkv_fc_n(N);
    const uint global_row = tg_idx * rows_per_tg + sg_idx;
    const uint total_rows = QQ + 2u * KK;
    if (global_row >= total_rows) { return; }

    device const uint8_t* W;
    device const bfloat* scales;
    device const bfloat* biases;
    device half* y;
    uint local_row;
    uint M;
    if (global_row < QQ) {
        W = qW; scales = qScales; biases = qBiases; y = qY;
        local_row = global_row;
        M = QQ;
    } else if (global_row < QQ + KK) {
        W = kW; scales = kScales; biases = kBiases; y = kY;
        local_row = global_row - QQ;
        M = KK;
    } else {
        W = vW; scales = vScales; biases = vBiases; y = vY;
        local_row = global_row - QQ - KK;
        M = KK;
    }
    dequant_int4_gemv_simd_body(W, scales, biases, x, y, M, NN,
                                1u, local_row, 0u, lane);
}

// Two-rows-per-SIMD variant of `dequant_int4_qkv_gemv_simd` (16 rows/TG):
// shares `x` loads and group sums across consecutive pairs of rows inside the
// same projection (requires even Mq and Mkv). Bit-for-bit identical.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_int4_qkv_gemv_r2_sg8(
    device const uint8_t* qW      [[buffer(0)]],
    device const bfloat*  qScales [[buffer(1)]],
    device const bfloat*  qBiases [[buffer(2)]],
    device const uint8_t* kW      [[buffer(3)]],
    device const bfloat*  kScales [[buffer(4)]],
    device const bfloat*  kBiases [[buffer(5)]],
    device const uint8_t* vW      [[buffer(6)]],
    device const bfloat*  vScales [[buffer(7)]],
    device const bfloat*  vBiases [[buffer(8)]],
    device const half*    x       [[buffer(9)]],
    device half*          qY      [[buffer(10)]],
    device half*          kY      [[buffer(11)]],
    device half*          vY      [[buffer(12)]],
    constant uint&        Mq      [[buffer(13)]],
    constant uint&        Mkv     [[buffer(14)]],
    constant uint&        N       [[buffer(15)]],
    uint                  tg_idx  [[threadgroup_position_in_grid]],
    uint                  sg_idx  [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    const uint QQ = int4_qkv_fc_mq(Mq);
    const uint KK = int4_qkv_fc_mkv(Mkv);
    const uint NN = int4_qkv_fc_n(N);
    const uint global_row0 = (tg_idx * 8u + sg_idx) * 2u;
    if (global_row0 >= QQ + 2u * KK) return;

    device const uint8_t* W;
    device const bfloat* scales;
    device const bfloat* biases;
    device half* y;
    uint local_row0;
    if (global_row0 < QQ) {
        W = qW; scales = qScales; biases = qBiases; y = qY;
        local_row0 = global_row0;
    } else if (global_row0 < QQ + KK) {
        W = kW; scales = kScales; biases = kBiases; y = kY;
        local_row0 = global_row0 - QQ;
    } else {
        W = vW; scales = vScales; biases = vBiases; y = vY;
        local_row0 = global_row0 - QQ - KK;
    }

    const uint G = quant_group_size();
    const uint n_groups = NN / G;
    const uint row_bytes = NN / 2u;
    device const uint8_t* W0 = W + uint(local_row0) * row_bytes;
    device const uint8_t* W1 = W0 + row_bytes;
    device const bfloat* S0 = scales + uint(local_row0) * n_groups;
    device const bfloat* S1 = S0 + n_groups;
    device const bfloat* B0 = biases + uint(local_row0) * n_groups;
    device const bfloat* B1 = B0 + n_groups;
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint g = blk * groups_per_block + (lane >> lane_shift);
        const uint elem = byte_base * 2u;
        const half4 xa = *((device const half4*)(x + elem));
        const half4 xb = *((device const half4*)(x + elem + 4u));
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
        const uint w0 = int4_load_w4(W0 + byte_base);
        a0 = fma(float(S0[g]), int4_dot8(w0, e0, e1, e2, e3, e4, e5, e6, e7), a0);
        a0 = fma(float(B0[g]), sum, a0);
        const uint w1 = int4_load_w4(W1 + byte_base);
        a1 = fma(float(S1[g]), int4_dot8(w1, e0, e1, e2, e3, e4, e5, e6, e7), a1);
        a1 = fma(float(B1[g]), sum, a1);
    }
    for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
        if (lane >= G / 2u) continue;
        const float x0 = float(x[g * G + lane * 2u]);
        const float x1 = float(x[g * G + lane * 2u + 1u]);
        const float sum = x0 + x1;
        const uint8_t b0 = W0[g * (G / 2u) + lane];
        a0 = fma(float(S0[g]), fma(float(uint(b0 >> 4)), x1, float(uint(b0 & 0x0Fu)) * x0), a0);
        a0 = fma(float(B0[g]), sum, a0);
        const uint8_t b1 = W1[g * (G / 2u) + lane];
        a1 = fma(float(S1[g]), fma(float(uint(b1 >> 4)), x1, float(uint(b1 & 0x0Fu)) * x0), a1);
        a1 = fma(float(B1[g]), sum, a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        y[local_row0] = half(a0);
        y[local_row0 + 1u] = half(a1);
    }
}

// ============================================================================
// Speculative verification: one weight read for up to eight token rows.
//
// Verification used to run `dequant_int4_gemv_simd` once per candidate token,
// reading every weight once per token, so a block of N tokens cost N decode
// steps. This kernel keeps that kernel's layout (one SIMD group per output row,
// 128-byte blocks, the same per-block FMA chain and affine factoring) and adds
// a loop over token rows inside each block. Each row's accumulation runs in
// exactly the order the single-row kernel uses, so every output equals what
// `dequant_int4_gemv_simd` writes for that row; only the weight loads are
// shared.
// ============================================================================
constant uint FC_INT4_ROWS [[function_constant(28)]];

template <uint MAX_R>
static inline void dequant_int4_gemv_rows_impl(
    device const uint8_t* W,
    device const bfloat*  scales,
    device const bfloat*  biases,
    device const half*    x,
    device half*          y,
    uint M, uint N, uint xStride, uint yStride,
    uint tg_idx, uint sg_idx, uint lane
) {
    constexpr uint rows_per_tg = 8;
    const uint R = FC_INT4_ROWS;
    const uint row = tg_idx * rows_per_tg + sg_idx;
    if (row >= M) return;
    const uint G = quant_group_size();
    const uint n_groups  = N / G;
    const uint row_bytes = N / 2;
    device const uint8_t* W_row = W      + uint(row) * row_bytes;
    device const bfloat*  s_row = scales + uint(row) * n_groups;
    device const bfloat*  b_row = biases + uint(row) * n_groups;
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;

    float acc[MAX_R];
    for (uint r = 0; r < MAX_R; ++r) acc[r] = 0.0f;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint w4 = int4_load_w4(W_row + byte_base);
        const uint g  = blk * groups_per_block + (lane >> lane_shift);
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint elem = byte_base * 2u;
        for (uint r = 0; r < R; ++r) {
            device const half* xr = x + r * xStride;
            const half4 xa = *((device const half4*)(xr + elem));
            const half4 xb = *((device const half4*)(xr + elem + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            acc[r] = fma(s, int4_dot8(w4, e0, e1, e2, e3, e4, e5, e6, e7), acc[r]);
            acc[r] = fma(b, sum, acc[r]);
        }
    }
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
            const float sum = x0 + x1;
            acc[r] = fma(s, dot, acc[r]);
            acc[r] = fma(b, sum, acc[r]);
        }
    }
    for (uint r = 0; r < R; ++r) {
        const float total = simd_sum(acc[r]);
        if (lane == 0) y[r * yStride + row] = half(total);
    }
}

kernel void dequant_int4_gemv_rows(
    device const uint8_t* W        [[buffer(0)]],
    device const bfloat*  scales   [[buffer(1)]],
    device const bfloat*  biases   [[buffer(2)]],
    device const half*    x        [[buffer(3)]],
    device half*          y        [[buffer(4)]],
    constant uint&        M        [[buffer(5)]],
    constant uint&        N        [[buffer(6)]],
    constant uint&        xStride  [[buffer(7)]],
    constant uint&        yStride  [[buffer(8)]],
    uint                  tg_idx   [[threadgroup_position_in_grid]],
    uint                  sg_idx   [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    dequant_int4_gemv_rows_impl<8>(W, scales, biases, x, y, M, N, xStride, yStride, tg_idx, sg_idx, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_int4_gemv_rows_r4(
    device const uint8_t* W        [[buffer(0)]],
    device const bfloat*  scales   [[buffer(1)]],
    device const bfloat*  biases   [[buffer(2)]],
    device const half*    x        [[buffer(3)]],
    device half*          y        [[buffer(4)]],
    constant uint&        M        [[buffer(5)]],
    constant uint&        N        [[buffer(6)]],
    constant uint&        xStride  [[buffer(7)]],
    constant uint&        yStride  [[buffer(8)]],
    uint                  tg_idx   [[threadgroup_position_in_grid]],
    uint                  sg_idx   [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    dequant_int4_gemv_rows_impl<4>(W, scales, biases, x, y, M, N, xStride, yStride, tg_idx, sg_idx, lane);
}

// ============================================================================
// Speculative verification, two output rows per SIMD group.
//
// `dequant_int4_gemv_rows` is arithmetic-bound once a block has a few rows:
// each output row converts every token input to float and sums it again. Here
// a SIMD group computes two adjacent output rows, so each token row's eight
// converted inputs and their sum serve both. Each output row keeps the
// one-row kernel's arithmetic exactly: the same lane-to-element mapping,
// per-block FMA chain, affine factoring and final simd_sum, so every output
// equals the decode value.
// ============================================================================
template <uint MAX_R>
static inline void dequant_int4_gemv_rows_pair_impl(
    device const uint8_t* W,
    device const bfloat*  scales,
    device const bfloat*  biases,
    device const half*    x,
    device half*          y,
    uint M, uint N, uint xStride, uint yStride,
    uint tg_idx, uint sg_idx, uint lane
) {
    constexpr uint simds_per_tg = 8;
    const uint R = FC_INT4_ROWS;
    const uint rowA = (tg_idx * simds_per_tg + sg_idx) * 2u;
    if (rowA >= M) return;
    const bool hasB = rowA + 1u < M;
    const uint rowB = hasB ? rowA + 1u : rowA;
    const uint G = quant_group_size();
    const uint n_groups  = N / G;
    const uint row_bytes = N / 2;
    device const uint8_t* WA = W + uint(rowA) * row_bytes;
    device const uint8_t* WB = W + uint(rowB) * row_bytes;
    device const bfloat* sA = scales + uint(rowA) * n_groups;
    device const bfloat* sB = scales + uint(rowB) * n_groups;
    device const bfloat* bA = biases + uint(rowA) * n_groups;
    device const bfloat* bB = biases + uint(rowB) * n_groups;
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;

    float accA[MAX_R], accB[MAX_R];
    for (uint r = 0; r < MAX_R; ++r) { accA[r] = 0.0f; accB[r] = 0.0f; }
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint g  = blk * groups_per_block + (lane >> lane_shift);
        const uint elem = byte_base * 2u;
        const uint wa = int4_load_w4(WA + byte_base);
        const uint wb = int4_load_w4(WB + byte_base);
        const float sa = float(sA[g]), ba = float(bA[g]);
        const float sb = float(sB[g]), bb = float(bB[g]);
        for (uint r = 0; r < R; ++r) {
            device const half* xr = x + r * xStride;
            const half4 xa = *((device const half4*)(xr + elem));
            const half4 xb = *((device const half4*)(xr + elem + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            accA[r] = fma(sa, int4_dot8(wa, e0, e1, e2, e3, e4, e5, e6, e7), accA[r]);
            accA[r] = fma(ba, sum, accA[r]);
            accB[r] = fma(sb, int4_dot8(wb, e0, e1, e2, e3, e4, e5, e6, e7), accB[r]);
            accB[r] = fma(bb, sum, accB[r]);
        }
    }
    for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
        if (lane >= G / 2u) continue;
        const float sa = float(sA[g]), ba = float(bA[g]);
        const float sb = float(sB[g]), bb = float(bB[g]);
        const uint8_t byteA = WA[g * (G / 2u) + lane];
        const uint8_t byteB = WB[g * (G / 2u) + lane];
        for (uint r = 0; r < R; ++r) {
            device const half* xr = x + r * xStride;
            const float x0 = float(xr[g * G + lane * 2u]);
            const float x1 = float(xr[g * G + lane * 2u + 1u]);
            const float sum = x0 + x1;
            float dot = fma(float(uint(byteA & 0x0Fu)), x0, 0.0f);
            dot = fma(float(uint(byteA >> 4)), x1, dot);
            accA[r] = fma(sa, dot, accA[r]);
            accA[r] = fma(ba, sum, accA[r]);
            float dot2 = fma(float(uint(byteB & 0x0Fu)), x0, 0.0f);
            dot2 = fma(float(uint(byteB >> 4)), x1, dot2);
            accB[r] = fma(sb, dot2, accB[r]);
            accB[r] = fma(bb, sum, accB[r]);
        }
    }
    for (uint r = 0; r < R; ++r) {
        const float totalA = simd_sum(accA[r]);
        const float totalB = simd_sum(accB[r]);
        if (lane == 0) {
            y[r * yStride + rowA] = half(totalA);
            if (hasB) y[r * yStride + rowB] = half(totalB);
        }
    }
}

kernel void dequant_int4_gemv_rows_pair(
    device const uint8_t* W        [[buffer(0)]],
    device const bfloat*  scales   [[buffer(1)]],
    device const bfloat*  biases   [[buffer(2)]],
    device const half*    x        [[buffer(3)]],
    device half*          y        [[buffer(4)]],
    constant uint&        M        [[buffer(5)]],
    constant uint&        N        [[buffer(6)]],
    constant uint&        xStride  [[buffer(7)]],
    constant uint&        yStride  [[buffer(8)]],
    uint                  tg_idx   [[threadgroup_position_in_grid]],
    uint                  sg_idx   [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    dequant_int4_gemv_rows_pair_impl<8>(W, scales, biases, x, y, M, N, xStride, yStride, tg_idx, sg_idx, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_int4_gemv_rows_pair_r4(
    device const uint8_t* W        [[buffer(0)]],
    device const bfloat*  scales   [[buffer(1)]],
    device const bfloat*  biases   [[buffer(2)]],
    device const half*    x        [[buffer(3)]],
    device half*          y        [[buffer(4)]],
    constant uint&        M        [[buffer(5)]],
    constant uint&        N        [[buffer(6)]],
    constant uint&        xStride  [[buffer(7)]],
    constant uint&        yStride  [[buffer(8)]],
    uint                  tg_idx   [[threadgroup_position_in_grid]],
    uint                  sg_idx   [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    dequant_int4_gemv_rows_pair_impl<4>(W, scales, biases, x, y, M, N, xStride, yStride, tg_idx, sg_idx, lane);
}

// Same as `dequant_int4_gemv_rows_pair` with 4 output rows per SIMD group,
// keeping packed 32-bit weight words in registers instead of 32 unpacked floats
// to avoid register spilling on Apple M2.
template <uint MAX_R>
static inline void dequant_int4_gemv_rows_x4_impl(
    device const uint8_t* W,
    device const bfloat*  scales,
    device const bfloat*  biases,
    device const half*    x,
    device half*          y,
    uint M, uint N, uint xStride, uint yStride,
    uint tg_idx, uint sg_idx, uint lane
) {
    constexpr uint simds_per_tg = 8;
    const uint R = FC_INT4_ROWS;
    const uint row0 = (tg_idx * simds_per_tg + sg_idx) * 4u;
    if (row0 >= M) return;
    const uint G = quant_group_size();
    const uint n_groups  = N / G;
    const uint row_bytes = N / 2;
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;
    const uint rowA = min(row0 + 0u, M - 1u);
    const uint rowB = min(row0 + 1u, M - 1u);
    const uint rowC = min(row0 + 2u, M - 1u);
    const uint rowD = min(row0 + 3u, M - 1u);
    device const uint8_t* WA = W + uint(rowA) * row_bytes;
    device const uint8_t* WB = W + uint(rowB) * row_bytes;
    device const uint8_t* WC = W + uint(rowC) * row_bytes;
    device const uint8_t* WD = W + uint(rowD) * row_bytes;
    device const bfloat* sA = scales + uint(rowA) * n_groups;
    device const bfloat* bA = biases + uint(rowA) * n_groups;
    device const bfloat* sB = scales + uint(rowB) * n_groups;
    device const bfloat* bB = biases + uint(rowB) * n_groups;
    device const bfloat* sC = scales + uint(rowC) * n_groups;
    device const bfloat* bC = biases + uint(rowC) * n_groups;
    device const bfloat* sD = scales + uint(rowD) * n_groups;
    device const bfloat* bD = biases + uint(rowD) * n_groups;
    float accA[MAX_R], accB[MAX_R], accC[MAX_R], accD[MAX_R];
    for (uint r = 0; r < MAX_R; ++r) { accA[r] = 0.0f; accB[r] = 0.0f; accC[r] = 0.0f; accD[r] = 0.0f; }
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint g  = blk * groups_per_block + (lane >> lane_shift);
        const uint elem = byte_base * 2u;
        const uint wA = int4_load_w4(WA + byte_base);
        const float ssA = float(sA[g]), bbA = float(bA[g]);
        const uint wB = int4_load_w4(WB + byte_base);
        const float ssB = float(sB[g]), bbB = float(bB[g]);
        const uint wC = int4_load_w4(WC + byte_base);
        const float ssC = float(sC[g]), bbC = float(bC[g]);
        const uint wD = int4_load_w4(WD + byte_base);
        const float ssD = float(sD[g]), bbD = float(bD[g]);
        for (uint r = 0; r < R; ++r) {
            device const half* xr = x + r * xStride;
            const half4 xa = *((device const half4*)(xr + elem));
            const half4 xb = *((device const half4*)(xr + elem + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            accA[r] = fma(ssA, int4_dot8(wA, e0, e1, e2, e3, e4, e5, e6, e7), accA[r]);
            accA[r] = fma(bbA, sum, accA[r]);
            accB[r] = fma(ssB, int4_dot8(wB, e0, e1, e2, e3, e4, e5, e6, e7), accB[r]);
            accB[r] = fma(bbB, sum, accB[r]);
            accC[r] = fma(ssC, int4_dot8(wC, e0, e1, e2, e3, e4, e5, e6, e7), accC[r]);
            accC[r] = fma(bbC, sum, accC[r]);
            accD[r] = fma(ssD, int4_dot8(wD, e0, e1, e2, e3, e4, e5, e6, e7), accD[r]);
            accD[r] = fma(bbD, sum, accD[r]);
        }
    }
    for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
        if (lane >= G / 2u) continue;
        const float ssA = float(sA[g]), bbA = float(bA[g]);
        const uint8_t byteA = WA[g * (G / 2u) + lane];
        const float ssB = float(sB[g]), bbB = float(bB[g]);
        const uint8_t byteB = WB[g * (G / 2u) + lane];
        const float ssC = float(sC[g]), bbC = float(bC[g]);
        const uint8_t byteC = WC[g * (G / 2u) + lane];
        const float ssD = float(sD[g]), bbD = float(bD[g]);
        const uint8_t byteD = WD[g * (G / 2u) + lane];
        for (uint r = 0; r < R; ++r) {
            device const half* xr = x + r * xStride;
            const float x0 = float(xr[g * G + lane * 2u]);
            const float x1 = float(xr[g * G + lane * 2u + 1u]);
            const float sum = x0 + x1;
            { float dot = fma(float(uint(byteA & 0x0Fu)), x0, 0.0f);
              dot = fma(float(uint(byteA >> 4)), x1, dot);
              accA[r] = fma(ssA, dot, accA[r]); accA[r] = fma(bbA, sum, accA[r]); }
            { float dot = fma(float(uint(byteB & 0x0Fu)), x0, 0.0f);
              dot = fma(float(uint(byteB >> 4)), x1, dot);
              accB[r] = fma(ssB, dot, accB[r]); accB[r] = fma(bbB, sum, accB[r]); }
            { float dot = fma(float(uint(byteC & 0x0Fu)), x0, 0.0f);
              dot = fma(float(uint(byteC >> 4)), x1, dot);
              accC[r] = fma(ssC, dot, accC[r]); accC[r] = fma(bbC, sum, accC[r]); }
            { float dot = fma(float(uint(byteD & 0x0Fu)), x0, 0.0f);
              dot = fma(float(uint(byteD >> 4)), x1, dot);
              accD[r] = fma(ssD, dot, accD[r]); accD[r] = fma(bbD, sum, accD[r]); }
        }
    }
    for (uint r = 0; r < R; ++r) {
        { const float total = simd_sum(accA[r]);
          if (lane == 0 && row0 + 0u < M) y[r * yStride + row0 + 0u] = half(total); }
        { const float total = simd_sum(accB[r]);
          if (lane == 0 && row0 + 1u < M) y[r * yStride + row0 + 1u] = half(total); }
        { const float total = simd_sum(accC[r]);
          if (lane == 0 && row0 + 2u < M) y[r * yStride + row0 + 2u] = half(total); }
        { const float total = simd_sum(accD[r]);
          if (lane == 0 && row0 + 3u < M) y[r * yStride + row0 + 3u] = half(total); }
    }
}

kernel void dequant_int4_gemv_rows_x4(
    device const uint8_t* W        [[buffer(0)]],
    device const bfloat*  scales   [[buffer(1)]],
    device const bfloat*  biases   [[buffer(2)]],
    device const half*    x        [[buffer(3)]],
    device half*          y        [[buffer(4)]],
    constant uint&        M        [[buffer(5)]],
    constant uint&        N        [[buffer(6)]],
    constant uint&        xStride  [[buffer(7)]],
    constant uint&        yStride  [[buffer(8)]],
    uint                  tg_idx   [[threadgroup_position_in_grid]],
    uint                  sg_idx   [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    dequant_int4_gemv_rows_x4_impl<8>(W, scales, biases, x, y, M, N, xStride, yStride, tg_idx, sg_idx, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_int4_gemv_rows_x4_r4(
    device const uint8_t* W        [[buffer(0)]],
    device const bfloat*  scales   [[buffer(1)]],
    device const bfloat*  biases   [[buffer(2)]],
    device const half*    x        [[buffer(3)]],
    device half*          y        [[buffer(4)]],
    constant uint&        M        [[buffer(5)]],
    constant uint&        N        [[buffer(6)]],
    constant uint&        xStride  [[buffer(7)]],
    constant uint&        yStride  [[buffer(8)]],
    uint                  tg_idx   [[threadgroup_position_in_grid]],
    uint                  sg_idx   [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    dequant_int4_gemv_rows_x4_impl<4>(W, scales, biases, x, y, M, N, xStride, yStride, tg_idx, sg_idx, lane);
}

// Fused shared-expert gate + up + SiLU*up over `R` speculative verify rows.
// Rounds gate and up to FP16 before SiLU so every output matches unfused
// `encodeRows` + `silu_mul_fp16` bit for bit.
template <uint MAX_R>
static inline void shared_int4_gate_up_silu_rows_impl(
    device const uint8_t* gW,
    device const bfloat*  gScales,
    device const bfloat*  gBiases,
    device const uint8_t* uW,
    device const bfloat*  uScales,
    device const bfloat*  uBiases,
    device const half*    x,
    device half*          act,
    uint M, uint N, uint xStride, uint yStride,
    uint tg_idx, uint sg_idx, uint lane
) {
    const uint R = FC_INT4_ROWS;
    const uint row = tg_idx * 8u + sg_idx;
    if (row >= M) return;
    const uint G = quant_group_size();
    const uint n_groups = N / G;
    const uint row_bytes = N / 2u;
    device const uint8_t* gW_row = gW + row * row_bytes;
    device const uint8_t* uW_row = uW + row * row_bytes;
    device const bfloat*  gS_row = gScales + row * n_groups;
    device const bfloat*  gB_row = gBiases + row * n_groups;
    device const bfloat*  uS_row = uScales + row * n_groups;
    device const bfloat*  uB_row = uBiases + row * n_groups;
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;

    float g_acc[MAX_R], u_acc[MAX_R];
    for (uint r = 0; r < MAX_R; ++r) { g_acc[r] = 0.0f; u_acc[r] = 0.0f; }
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint g = blk * groups_per_block + (lane >> lane_shift);
        const uint elem = byte_base * 2u;
        const uint gw4 = int4_load_w4(gW_row + byte_base);
        const float gs = float(gS_row[g]), gb = float(gB_row[g]);
        const uint uw4 = int4_load_w4(uW_row + byte_base);
        const float us = float(uS_row[g]), ub = float(uB_row[g]);
        for (uint r = 0; r < R; ++r) {
            device const half* xr = x + r * xStride;
            const half4 xa = *((device const half4*)(xr + elem));
            const half4 xb = *((device const half4*)(xr + elem + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            g_acc[r] = fma(gs, int4_dot8(gw4, e0, e1, e2, e3, e4, e5, e6, e7), g_acc[r]);
            g_acc[r] = fma(gb, sum, g_acc[r]);
            u_acc[r] = fma(us, int4_dot8(uw4, e0, e1, e2, e3, e4, e5, e6, e7), u_acc[r]);
            u_acc[r] = fma(ub, sum, u_acc[r]);
        }
    }
    for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
        if (lane >= G / 2u) continue;
        const float gs = float(gS_row[g]), gb = float(gB_row[g]);
        const float us = float(uS_row[g]), ub = float(uB_row[g]);
        const uint8_t gbyte = gW_row[g * (G / 2u) + lane];
        const uint8_t ubyte = uW_row[g * (G / 2u) + lane];
        for (uint r = 0; r < R; ++r) {
            device const half* xr = x + r * xStride;
            const float x0 = float(xr[g * G + lane * 2u]);
            const float x1 = float(xr[g * G + lane * 2u + 1u]);
            const float sum = x0 + x1;
            g_acc[r] = fma(gs, fma(float(uint(gbyte >> 4)), x1, float(uint(gbyte & 0x0Fu)) * x0), g_acc[r]);
            g_acc[r] = fma(gb, sum, g_acc[r]);
            u_acc[r] = fma(us, fma(float(uint(ubyte >> 4)), x1, float(uint(ubyte & 0x0Fu)) * x0), u_acc[r]);
            u_acc[r] = fma(ub, sum, u_acc[r]);
        }
    }
    for (uint r = 0; r < R; ++r) {
        const float gsum = simd_sum(g_acc[r]);
        const float usum = simd_sum(u_acc[r]);
        if (lane == 0) {
            const float gh = float(half(gsum));
            const float uh = float(half(usum));
            act[r * yStride + row] = half((gh / (1.0f + exp(-gh))) * uh);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void shared_int4_gate_up_silu_rows_r4(
    device const uint8_t* gW       [[buffer(0)]],
    device const bfloat*  gScales  [[buffer(1)]],
    device const bfloat*  gBiases  [[buffer(2)]],
    device const uint8_t* uW       [[buffer(3)]],
    device const bfloat*  uScales  [[buffer(4)]],
    device const bfloat*  uBiases  [[buffer(5)]],
    device const half*    x        [[buffer(6)]],
    device half*          act      [[buffer(7)]],
    constant uint&        M        [[buffer(8)]],
    constant uint&        N        [[buffer(9)]],
    constant uint&        xStride  [[buffer(10)]],
    constant uint&        yStride  [[buffer(11)]],
    uint                  tg_idx   [[threadgroup_position_in_grid]],
    uint                  sg_idx   [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    shared_int4_gate_up_silu_rows_impl<4>(gW, gScales, gBiases, uW, uScales, uBiases,
                                          x, act, M, N, xStride, yStride, tg_idx, sg_idx, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void shared_int4_gate_up_silu_rows_r8(
    device const uint8_t* gW       [[buffer(0)]],
    device const bfloat*  gScales  [[buffer(1)]],
    device const bfloat*  gBiases  [[buffer(2)]],
    device const uint8_t* uW       [[buffer(3)]],
    device const bfloat*  uScales  [[buffer(4)]],
    device const bfloat*  uBiases  [[buffer(5)]],
    device const half*    x        [[buffer(6)]],
    device half*          act      [[buffer(7)]],
    constant uint&        M        [[buffer(8)]],
    constant uint&        N        [[buffer(9)]],
    constant uint&        xStride  [[buffer(10)]],
    constant uint&        yStride  [[buffer(11)]],
    uint                  tg_idx   [[threadgroup_position_in_grid]],
    uint                  sg_idx   [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    shared_int4_gate_up_silu_rows_impl<8>(gW, gScales, gBiases, uW, uScales, uBiases,
                                          x, act, M, N, xStride, yStride, tg_idx, sg_idx, lane);
}
