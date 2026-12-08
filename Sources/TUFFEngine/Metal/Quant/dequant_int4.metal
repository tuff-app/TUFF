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

// ============================================================================
// dequant_int4_small_block: prefill blocks too short for the batched QMM.
//
// Below 32 tokens the prefill used to run dequant_int4_gemv_simd once per
// token, rereading every weight, scale and bias each time. This kernel keeps
// the GEMV's layout (one SIMD per output row, eight rows per threadgroup) but
// applies each weight chunk it loads to a tile of TB tokens, so a tile reads
// the row once.
//
// TB is a function constant (1, 2, 4 or 8) and every tile is full: the host
// splits a block into tiles of 8, 4, 2 and 1 rather than running a partial
// tile. A runtime token bound inside the loop measured far slower on an M2,
// because the accumulators no longer stayed in registers.
//
// Per token the arithmetic is the GEMV's: the same nibble order, the same fma
// chain within a chunk, the same affine factoring s·Σqx + b·Σx per group and
// one simd_sum at the end. Tokens never share an accumulator, so a nonfinite
// input stays in its own output row.
//
// Grid: x = ceil(M / 8) row groups, y = tokens / TB tiles. Token rows are
// x_stride and y_stride halves apart, which lets strided views go through
// without a copy. The wrapper keeps x rows 8-byte aligned for the half4 loads.
// ============================================================================

constant uint FC_INT4_SMALL_BLOCK_TOKENS [[function_constant(27)]];
constant constexpr uint kInt4SmallBlockMaxTokens = 8;

static inline uint int4_small_block_tokens() {
    return is_function_constant_defined(FC_INT4_SMALL_BLOCK_TOKENS)
        ? min(FC_INT4_SMALL_BLOCK_TOKENS, kInt4SmallBlockMaxTokens)
        : kInt4SmallBlockMaxTokens;
}

kernel void dequant_int4_small_block(
    device const uint8_t* W        [[buffer(0)]],
    device const bfloat*  scales   [[buffer(1)]],
    device const bfloat*  biases   [[buffer(2)]],
    device const half*    x        [[buffer(3)]],
    device half*          y        [[buffer(4)]],
    constant uint&        M        [[buffer(5)]],
    constant uint&        N        [[buffer(6)]],
    constant uint&        tokens   [[buffer(7)]],
    constant uint&        x_stride [[buffer(8)]],
    constant uint&        y_stride [[buffer(9)]],
    uint2                 tg_pos   [[threadgroup_position_in_grid]],
    uint                  sg_idx   [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    constexpr uint rows_per_tg = 8;
    const uint TB = int4_small_block_tokens();
    const uint row = tg_pos.x * rows_per_tg + sg_idx;
    if (row >= M) return;
    const uint first = tg_pos.y * TB;
    // The host dispatches whole tiles only; this guards a mismatched grid.
    if (first + TB > tokens) return;

    const uint n_groups  = N / quant_group_size();
    const uint row_bytes = N / 2;
    device const uint8_t* W_row = W      + uint(row) * row_bytes;
    device const bfloat*  s_row = scales + uint(row) * n_groups;
    device const bfloat*  b_row = biases + uint(row) * n_groups;
    device const half*    x_tile = x + first * x_stride;

    float acc[kInt4SmallBlockMaxTokens];
    for (uint t = 0; t < TB; ++t) { acc[t] = 0.0f; }

    // Block geometry exactly as dequant_int4_gemv_simd_body derives it.
    const uint G = quant_group_size();
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        // Two ushort loads: resident weights are 2-byte but not 4-byte
        // aligned (see the GEMV).
        device const ushort* wp = (device const ushort*)(W_row + byte_base);
        const uint w4 = uint(wp[0]) | (uint(wp[1]) << 16);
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
        for (uint t = 0; t < TB; ++t) {
            device const half* xt = x_tile + t * x_stride;
            const half4 xa = *((device const half4*)(xt + elem));
            const half4 xb = *((device const half4*)(xt + elem + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
            float dot = 0.0f;
            dot = fma(q0, e0, dot); dot = fma(q1, e1, dot);
            dot = fma(q2, e2, dot); dot = fma(q3, e3, dot);
            dot = fma(q4, e4, dot); dot = fma(q5, e5, dot);
            dot = fma(q6, e6, dot); dot = fma(q7, e7, dot);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            acc[t] = fma(s, dot, acc[t]);
            acc[t] = fma(b, sum, acc[t]);
        }
    }
    // Remainder groups, one byte per lane, as in the GEMV.
    for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
        if (lane >= G / 2u) continue;
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint8_t byte = W_row[g * (G / 2u) + lane];
        const float qlo = float(uint(byte & 0x0Fu));
        const float qhi = float(uint(byte >> 4));
        const uint elem = g * G + lane * 2u;
        for (uint t = 0; t < TB; ++t) {
            device const half* xt = x_tile + t * x_stride;
            const float x0 = float(xt[elem]);
            const float x1 = float(xt[elem + 1u]);
            float dot = fma(qlo, x0, 0.0f);
            dot = fma(qhi, x1, dot);
            const float sum = x0 + x1;
            acc[t] = fma(s, dot, acc[t]);
            acc[t] = fma(b, sum, acc[t]);
        }
    }
    for (uint t = 0; t < TB; ++t) {
        const float total = simd_sum(acc[t]);
        if (lane == 0) {
            y[(first + t) * y_stride + row] = half(total);
        }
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
    constexpr uint rows_per_tg = 8;
    constexpr uint max_rows = 8;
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

    float acc[max_rows];
    for (uint r = 0; r < max_rows; ++r) acc[r] = 0.0f;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        device const ushort* wp = (device const ushort*)(W_row + byte_base);
        const uint w4 = uint(wp[0]) | (uint(wp[1]) << 16);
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
