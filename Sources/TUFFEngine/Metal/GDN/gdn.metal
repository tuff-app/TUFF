#include <metal_stdlib>
using namespace metal;

// ============================================================================
// gdn.metal — gated-DeltaNet linear attention (Qwen 3.6 layers with layer-mask
// value 2). Decode processes one token; prefill processes a bounded chunk of
// rows with the recurrence sequential inside the kernel.
//
// Dataflow per layer (dimensions are runtime parameters; Qwen 3.6 uses
// C = 8192 conv channels, K = 4 taps, Hk = 16 x Dk = 128, Hv = 32 x Dv = 128):
//   mixed_qkv = in_proj_qkv(x)                       (existing INT4 GEMV)
//   conv_out  = silu(causal_depthwise_conv(mixed))    gdn_conv_mix_*
//   q, k      = per-head no-weight RMS norm + scale   gdn_qk_norm_*
//   y, S      = gated delta rule recurrence           gdn_delta_*
//   out       = rmsnorm(y) * gate(z)                  gdn_gated_norm_*
//   out_proj(out)                                     (existing INT4 GEMV)
//
// The recurrence follows the mlx-vlm reference (gated_delta.py): per value
// head h with state S[Dv, Dk] (FP32, persistent across tokens):
//   g    = exp(-exp(A_log[h]) * softplus(a[h] + dt_bias[h]))
//   beta = sigmoid(b[h])
//   S    = S * g
//   kv   = S @ k
//   S   += outer((v - kv) * beta, k)
//   y    = S @ q
// ============================================================================

constant constexpr float kGdnRmsEps = 1e-6f;

constant uint FC_GDN_IN_QKV    [[function_constant(90)]];
constant uint FC_GDN_IN_Z      [[function_constant(91)]];
constant uint FC_GDN_IN_AB     [[function_constant(92)]];
constant uint FC_GDN_IN_N      [[function_constant(93)]];
constant bool FC_GDN_IN_USE_FC [[function_constant(94)]];

static inline bool gdn_in_use_fc() {
    return is_function_constant_defined(FC_GDN_IN_USE_FC) && FC_GDN_IN_USE_FC;
}

static inline uint gdn_in_fc_qkv(constant uint& rows) {
    return (gdn_in_use_fc() && is_function_constant_defined(FC_GDN_IN_QKV))
        ? FC_GDN_IN_QKV : rows;
}

static inline uint gdn_in_fc_z(constant uint& rows) {
    return (gdn_in_use_fc() && is_function_constant_defined(FC_GDN_IN_Z))
        ? FC_GDN_IN_Z : rows;
}

static inline uint gdn_in_fc_ab(constant uint& rows) {
    return (gdn_in_use_fc() && is_function_constant_defined(FC_GDN_IN_AB))
        ? FC_GDN_IN_AB : rows;
}

static inline uint gdn_in_fc_n(constant uint& n) {
    return (gdn_in_use_fc() && is_function_constant_defined(FC_GDN_IN_N))
        ? FC_GDN_IN_N : n;
}

static inline float gdn_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float gdn_softplus(float x) {
    // log1p(exp(x)) with the standard large-x shortcut; matches
    // mlx.nn.softplus to FP32 precision.
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ----------------------------------------------------------------------------
// Fused GDN input projection. Decode issues four INT4 GEMVs that all read the
// same hidden vector `x` (N = hiddenSize): in_proj_qkv (qkvRows), in_proj_z
// (zRows), in_proj_a and in_proj_b (abRows each — 32 rows for Qwen 3.6, i.e.
// four near-empty threadgroups apiece). This kernel dispatches over the
// concatenated row space and routes each row to its own weight/scale/bias base
// and output buffer with a 4-way compare on the global row index.
//
// The per-row math is `dequant_int4_gemv_simd_body` verbatim (dequant_int4.metal
// precedes gdn.metal in the combined shader source), called with the sub-matrix
// local row, so results are bit-identical to the four separate dispatches.
// That body reads packed weights via `ushort*`: sub-tensor offsets are only
// 2-byte aligned, so the ushort-pair path must stay.
//
// Eight rows per threadgroup, one SIMD per row (256 threads).
// ----------------------------------------------------------------------------
kernel void gdn_in_proj_gemv_simd(
    device const uint8_t* qkvW     [[buffer(0)]],
    device const bfloat*  qkvS     [[buffer(1)]],
    device const bfloat*  qkvB     [[buffer(2)]],
    device const uint8_t* zW       [[buffer(3)]],
    device const bfloat*  zS       [[buffer(4)]],
    device const bfloat*  zB       [[buffer(5)]],
    device const uint8_t* aW       [[buffer(6)]],
    device const bfloat*  aS       [[buffer(7)]],
    device const bfloat*  aB       [[buffer(8)]],
    device const uint8_t* bW       [[buffer(9)]],
    device const bfloat*  bS       [[buffer(10)]],
    device const bfloat*  bB       [[buffer(11)]],
    device const half*    x        [[buffer(12)]],
    device half*          qkvY     [[buffer(13)]],
    device half*          zY       [[buffer(14)]],
    device half*          aY       [[buffer(15)]],
    device half*          bY       [[buffer(16)]],
    constant uint&        qkvRows  [[buffer(17)]],
    constant uint&        zRows    [[buffer(18)]],
    constant uint&        abRows   [[buffer(19)]],
    constant uint&        N        [[buffer(20)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint rows_per_tg = 8;
    const uint QKV = gdn_in_fc_qkv(qkvRows);
    const uint Z   = gdn_in_fc_z(zRows);
    const uint AB  = gdn_in_fc_ab(abRows);
    const uint NN  = gdn_in_fc_n(N);

    const uint global_row = tg_idx * rows_per_tg + sg_idx;
    if (global_row >= QKV + Z + 2u * AB) return;

    device const uint8_t* W;
    device const bfloat*  scales;
    device const bfloat*  biases;
    device half*          y;
    uint local_row;
    uint M;
    if (global_row < QKV) {
        W = qkvW; scales = qkvS; biases = qkvB; y = qkvY;
        local_row = global_row;
        M = QKV;
    } else if (global_row < QKV + Z) {
        W = zW; scales = zS; biases = zB; y = zY;
        local_row = global_row - QKV;
        M = Z;
    } else if (global_row < QKV + Z + AB) {
        W = aW; scales = aS; biases = aB; y = aY;
        local_row = global_row - QKV - Z;
        M = AB;
    } else {
        W = bW; scales = bS; biases = bB; y = bY;
        local_row = global_row - QKV - Z - AB;
        M = AB;
    }
    dequant_int4_gemv_simd_body(W, scales, biases, x, y, M, NN,
                                1u, local_row, 0u, lane);
}

// Two-rows-per-SIMD variant of `gdn_in_proj_gemv_simd` (16 rows/TG): shares `x`
// loads and affine bias sums across consecutive pairs of rows inside the same
// projection (all four row counts QKV, Z, AB are even). Bit-for-bit identical.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void gdn_in_proj_gemv_r2_sg8(
    device const uint8_t* qkvW     [[buffer(0)]],
    device const bfloat*  qkvS     [[buffer(1)]],
    device const bfloat*  qkvB     [[buffer(2)]],
    device const uint8_t* zW       [[buffer(3)]],
    device const bfloat*  zS       [[buffer(4)]],
    device const bfloat*  zB       [[buffer(5)]],
    device const uint8_t* aW       [[buffer(6)]],
    device const bfloat*  aS       [[buffer(7)]],
    device const bfloat*  aB       [[buffer(8)]],
    device const uint8_t* bW       [[buffer(9)]],
    device const bfloat*  bS       [[buffer(10)]],
    device const bfloat*  bB       [[buffer(11)]],
    device const half*    x        [[buffer(12)]],
    device half*          qkvY     [[buffer(13)]],
    device half*          zY       [[buffer(14)]],
    device half*          aY       [[buffer(15)]],
    device half*          bY       [[buffer(16)]],
    constant uint&        qkvRows  [[buffer(17)]],
    constant uint&        zRows    [[buffer(18)]],
    constant uint&        abRows   [[buffer(19)]],
    constant uint&        N        [[buffer(20)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint QKV = gdn_in_fc_qkv(qkvRows);
    const uint Z   = gdn_in_fc_z(zRows);
    const uint AB  = gdn_in_fc_ab(abRows);
    const uint NN  = gdn_in_fc_n(N);

    const uint global_row0 = (tg_idx * 8u + sg_idx) * 2u;
    if (global_row0 >= QKV + Z + 2u * AB) return;

    device const uint8_t* W;
    device const bfloat*  scales;
    device const bfloat*  biases;
    device half*          y;
    uint local_row0;
    if (global_row0 < QKV) {
        W = qkvW; scales = qkvS; biases = qkvB; y = qkvY;
        local_row0 = global_row0;
    } else if (global_row0 < QKV + Z) {
        W = zW; scales = zS; biases = zB; y = zY;
        local_row0 = global_row0 - QKV;
    } else if (global_row0 < QKV + Z + AB) {
        W = aW; scales = aS; biases = aB; y = aY;
        local_row0 = global_row0 - QKV - Z;
    } else {
        W = bW; scales = bS; biases = bB; y = bY;
        local_row0 = global_row0 - QKV - Z - AB;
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

// ----------------------------------------------------------------------------
// Causal depthwise conv, decode. One thread per channel. The tail buffer holds
// the previous K-1 pre-activation rows and is shifted in place (each thread
// owns its channel column exclusively).
// ----------------------------------------------------------------------------
kernel void gdn_conv_mix_decode(
    device half*        tail     [[buffer(0)]],   // [K-1, C] shifted in place
    device const half*  qkv      [[buffer(1)]],   // [C] current raw row
    device const bfloat* conv_w  [[buffer(2)]],   // [C, K]
    device half*        out      [[buffer(3)]],   // [C] silu(conv)
    constant uint&      channels [[buffer(4)]],
    constant uint&      taps     [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint C = channels;
    const uint K = taps;
    if (tid >= C) return;

    const uint history = K - 1u;
    float acc = float(qkv[tid]) * float(conv_w[tid * K + (K - 1u)]);
    for (uint j = 0; j < history; ++j) {
        acc = fma(float(tail[j * C + tid]), float(conv_w[tid * K + j]), acc);
    }
    out[tid] = half(gdn_silu(acc));

    for (uint j = 0; j + 1u < history; ++j) {
        tail[j * C + tid] = tail[(j + 1u) * C + tid];
    }
    if (history > 0u) {
        tail[(history - 1u) * C + tid] = qkv[tid];
    }
}

// Fused decode conv + SiLU + per-head Q/K RMSNorm for Dk = 128. Threadgroups
// `0 ..< 2*Hk` own the Q and K heads (128 threads/head, running conv+SiLU and
// immediately computing the head's RMSNorm in registers/threadgroup memory
// without a DRAM round-trip); remaining threadgroups run conv+SiLU on V.
// Bit-for-bit identical to `gdn_conv_mix_decode` followed by `gdn_qk_norm`.
[[kernel, max_total_threads_per_threadgroup(128)]]
kernel void gdn_conv_qk_norm_decode_dk128(
    device half*         tail     [[buffer(0)]],   // [K-1, C] shifted in place
    device const half*   qkv      [[buffer(1)]],   // [C] current raw row
    device const bfloat* conv_w   [[buffer(2)]],   // [C, K]
    device half*         out      [[buffer(3)]],   // [C] normed q/k + silu(conv) v
    constant uint&       channels [[buffer(4)]],
    constant uint&       taps     [[buffer(5)]],
    constant uint&       kHeads   [[buffer(6)]],
    uint tg        [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_idx  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[4];
    const uint C = channels;
    const uint K = taps;
    const uint Hk = kHeads;
    const uint history = K - 1u;

    if (tg < 2u * Hk) {
        const bool isQ = tg < Hk;
        const uint head = isQ ? tg : (tg - Hk);
        const uint ch = (isQ ? 0u : Hk * 128u) + head * 128u + tid;

        float acc = float(qkv[ch]) * float(conv_w[ch * K + history]);
        for (uint j = 0; j < history; ++j) {
            acc = fma(float(tail[j * C + ch]), float(conv_w[ch * K + j]), acc);
        }
        const half convHalf = half(gdn_silu(acc));
        for (uint j = 0; j + 1u < history; ++j) {
            tail[j * C + ch] = tail[(j + 1u) * C + ch];
        }
        if (history > 0u) {
            tail[(history - 1u) * C + ch] = qkv[ch];
        }

        const float x = float(convHalf);
        float sumsq = fma(x, x, 0.0f);
        sumsq = simd_sum(sumsq);
        if (simd_lane == 0u) partial[simd_idx] = sumsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint i = 0; i < 4u; ++i) total += partial[i];
            partial[0] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = partial[0] / 128.0f;
        const float invRms = rsqrt(mean + kGdnRmsEps);
        const float scale = isQ ? (1.0f / 128.0f) : rsqrt(128.0f);
        out[ch] = half(x * invRms * scale);
        return;
    }

    const uint ch = 2u * Hk * 128u + (tg - 2u * Hk) * 128u + tid;
    if (ch >= C) return;

    float acc = float(qkv[ch]) * float(conv_w[ch * K + history]);
    for (uint j = 0; j < history; ++j) {
        acc = fma(float(tail[j * C + ch]), float(conv_w[ch * K + j]), acc);
    }
    out[ch] = half(gdn_silu(acc));
    for (uint j = 0; j + 1u < history; ++j) {
        tail[j * C + ch] = tail[(j + 1u) * C + ch];
    }
    if (history > 0u) {
        tail[(history - 1u) * C + ch] = qkv[ch];
    }
}

// ----------------------------------------------------------------------------
// Causal depthwise conv, prefill. Threads (channel, row); the incoming tail is
// read-only here — gdn_conv_tail_update refreshes it after the chunk.
// ----------------------------------------------------------------------------
kernel void gdn_conv_mix_prefill(
    device const half*  tail     [[buffer(0)]],   // [K-1, C] state entering chunk
    device const half*  qkv      [[buffer(1)]],   // [T, C] raw rows
    device const bfloat* conv_w  [[buffer(2)]],   // [C, K]
    device half*        out      [[buffer(3)]],   // [T, C]
    constant uint&      channels [[buffer(4)]],
    constant uint&      taps     [[buffer(5)]],
    constant uint&      rows     [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint C = channels;
    const uint K = taps;
    const uint T = rows;
    const uint ch = gid.x;
    const uint t = gid.y;
    if (ch >= C || t >= T) return;

    const uint history = K - 1u;
    float acc = 0.0f;
    for (uint j = 0; j < K; ++j) {
        // Input row index in the virtual sequence [tail rows | chunk rows].
        const int src = int(t) + int(j) - int(history);
        float value;
        if (src >= 0) {
            value = float(qkv[uint(src) * C + ch]);
        } else {
            value = float(tail[uint(int(history) + src) * C + ch]);
        }
        acc = fma(value, float(conv_w[ch * K + j]), acc);
    }
    out[t * C + ch] = half(gdn_silu(acc));
}

// gdn_conv_mix_prefill with gdn_conv_mix_decode's order: the current row's
// tap first, then the history taps oldest first. A speculative verification
// row then equals the decode step for that token bit for bit.
kernel void gdn_conv_mix_prefill_decode_order(
    device const half*  tail     [[buffer(0)]],   // [K-1, C] state entering chunk
    device const half*  qkv      [[buffer(1)]],   // [T, C] raw rows
    device const bfloat* conv_w  [[buffer(2)]],   // [C, K]
    device half*        out      [[buffer(3)]],   // [T, C]
    constant uint&      channels [[buffer(4)]],
    constant uint&      taps     [[buffer(5)]],
    constant uint&      rows     [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint C = channels;
    const uint K = taps;
    const uint ch = gid.x;
    const uint t = gid.y;
    if (ch >= C || t >= rows) return;

    const uint history = K - 1u;
    float acc = float(qkv[t * C + ch]) * float(conv_w[ch * K + history]);
    for (uint j = 0; j < history; ++j) {
        const int src = int(t) + int(j) - int(history);
        const float value = src >= 0
            ? float(qkv[uint(src) * C + ch])
            : float(tail[uint(int(history) + src) * C + ch]);
        acc = fma(value, float(conv_w[ch * K + j]), acc);
    }
    out[t * C + ch] = half(gdn_silu(acc));
}

// After a prefill chunk: tail := last K-1 raw rows of [old tail | chunk].
kernel void gdn_conv_tail_update(
    device half*        tail     [[buffer(0)]],   // [K-1, C]
    device const half*  qkv      [[buffer(1)]],   // [T, C] raw rows
    constant uint&      channels [[buffer(2)]],
    constant uint&      taps     [[buffer(3)]],
    constant uint&      rows     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint C = channels;
    const uint history = taps - 1u;
    const uint T = rows;
    const uint ch = gid.x;
    const uint j = gid.y;
    if (ch >= C || j >= history) return;

    // New tail row j corresponds to virtual row (T + j) - history.
    const int src = int(T) + int(j) - int(history);
    half value;
    if (src >= 0) {
        value = qkv[uint(src) * C + ch];
    } else {
        value = tail[uint(int(history) + src) * C + ch];
    }
    // Threads for row j read only tail rows < j's source (all sources are
    // < history), and every source row index is strictly less than every
    // destination row index only when T >= history. For T < history the
    // shift moves rows downward (src < j), so read-before-write hazards
    // would occur between threads in different threadgroups. Stage through
    // a register and rely on the separate raw-row case being the common
    // path; for the tiny T < history case the kernel is dispatched with a
    // single threadgroup per channel column (grid.y == history <= 8), and
    // the loop below performs the ordered shift instead.
    if (T >= history) {
        tail[j * C + ch] = value;
        return;
    }
    // T < history: only thread j == 0 performs the whole ordered shift for
    // this channel to avoid cross-thread hazards.
    if (j != 0u) return;
    for (uint row = 0; row < history; ++row) {
        const int rowSrc = int(T) + int(row) - int(history);
        half rowValue;
        if (rowSrc >= 0) {
            rowValue = qkv[uint(rowSrc) * C + ch];
        } else {
            rowValue = tail[uint(int(history) + rowSrc) * C + ch];
        }
        tail[row * C + ch] = rowValue;
    }
}

// ----------------------------------------------------------------------------
// Per-head no-weight RMS norm over q and k slices of conv_out, with the
// delta-rule scales folded in: q *= 1/Dk (inv_scale^2), k *= 1/sqrt(Dk).
// One threadgroup per (head, row); head_dim <= 1024 threads.
// conv_out layout per row: [q: Hk*Dk][k: Hk*Dk][v: Hv*Dv].
// ----------------------------------------------------------------------------
kernel void gdn_qk_norm(
    device half*   conv_out  [[buffer(0)]],
    constant uint& kHeads    [[buffer(1)]],
    constant uint& keyDim    [[buffer(2)]],
    constant uint& rowStride [[buffer(3)]],   // C, elements per row
    uint2 tg  [[threadgroup_position_in_grid]],
    uint2 tpos [[thread_position_in_threadgroup]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  simd_idx  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    const uint tid = tpos.x;
    const uint Hk = kHeads;
    const uint Dk = keyDim;
    const uint headIndex = tg.x;          // 0..<2*Hk: q heads then k heads
    const uint row = tg.y;
    if (headIndex >= 2u * Hk) return;

    const bool isQ = headIndex < Hk;
    const uint head = isQ ? headIndex : headIndex - Hk;
    const uint base = row * rowStride + (isQ ? 0u : Hk * Dk) + head * Dk;

    float sumsq = 0.0f;
    for (uint i = tid; i < Dk; i += 128u) {
        const float x = float(conv_out[base + i]);
        sumsq = fma(x, x, sumsq);
    }
    sumsq = simd_sum(sumsq);
    if (simd_lane == 0) partial[simd_idx] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 4u; ++i) total += partial[i];
        partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = partial[0] / float(Dk);
    const float invRms = rsqrt(mean + kGdnRmsEps);
    const float scale = isQ ? (1.0f / float(Dk)) : rsqrt(float(Dk));

    for (uint i = tid; i < Dk; i += 128u) {
        const float x = float(conv_out[base + i]);
        conv_out[base + i] = half(x * invRms * scale);
    }
}

// ----------------------------------------------------------------------------
// Gated delta rule. Decode: one token. Threadgroups (Hv, Dv/4); threads
// (32, 4): thread (lane, dvSub) owns state[dv][lane*4 .. lane*4+3].
// State is FP32 [Hv, Dv, Dk], persistent. a/b are the projection outputs
// [Hv] half; A_log/dt_bias are BF16 [Hv].
// ----------------------------------------------------------------------------
kernel void gdn_delta_step_decode(
    device const half*   conv_out [[buffer(0)]],   // [C] normed q,k + raw v
    device const half*   a_proj   [[buffer(1)]],   // [Hv]
    device const half*   b_proj   [[buffer(2)]],   // [Hv]
    device const bfloat* A_log    [[buffer(3)]],   // [Hv]
    device const bfloat* dt_bias  [[buffer(4)]],   // [Hv]
    device float*        state    [[buffer(5)]],   // [Hv, Dv, Dk]
    device half*         y        [[buffer(6)]],   // [Hv * Dv]
    constant uint&       kHeads   [[buffer(7)]],
    constant uint&       vHeads   [[buffer(8)]],
    constant uint&       keyDim   [[buffer(9)]],
    constant uint&       valueDim [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tpos [[thread_position_in_threadgroup]]
) {
    const uint Hk = kHeads;
    const uint Hv = vHeads;
    const uint Dk = keyDim;
    const uint Dv = valueDim;
    const uint h = tg.x;
    const uint dv = tg.y * 4u + tpos.y;
    const uint lane = tpos.x;
    if (h >= Hv || dv >= Dv) return;

    const uint hk = h / (Hv / Hk);
    device const half* q = conv_out + hk * Dk;
    device const half* k = conv_out + Hk * Dk + hk * Dk;
    device const half* v = conv_out + 2u * Hk * Dk + h * Dv;

    const float g = exp(-exp(float(A_log[h]))
                        * gdn_softplus(float(a_proj[h]) + float(dt_bias[h])));
    const float beta = 1.0f / (1.0f + exp(-float(b_proj[h])));

    const uint nPerLane = Dk / 32u;
    device float* srow = state + (uint(h) * Dv + dv) * Dk;

    float s[8];
    float kv = 0.0f;
    for (uint i = 0; i < nPerLane; ++i) {
        const uint idx = lane * nPerLane + i;
        s[i] = srow[idx] * g;
        kv = fma(s[i], float(k[idx]), kv);
    }
    kv = simd_sum(kv);

    const float delta = (float(v[dv]) - kv) * beta;

    float out = 0.0f;
    for (uint i = 0; i < nPerLane; ++i) {
        const uint idx = lane * nPerLane + i;
        s[i] = fma(float(k[idx]), delta, s[i]);
        out = fma(s[i], float(q[idx]), out);
        srow[idx] = s[i];
    }
    out = simd_sum(out);
    if (lane == 0) y[h * Dv + dv] = half(out);
}

// Coalesced float4 state + half4 q/k specialization of `gdn_delta_step_decode`
// for Dk = 128. Preserves exact per-lane FMA order (0, 1, 2, 3) and simd_sum
// reduction, so output and updated state are bit-for-bit identical.
kernel void gdn_delta_step_decode_dk128(
    device const half*   conv_out [[buffer(0)]],   // [C] normed q,k + raw v
    device const half*   a_proj   [[buffer(1)]],   // [Hv]
    device const half*   b_proj   [[buffer(2)]],   // [Hv]
    device const bfloat* A_log    [[buffer(3)]],   // [Hv]
    device const bfloat* dt_bias  [[buffer(4)]],   // [Hv]
    device float*        state    [[buffer(5)]],   // [Hv, Dv, 128]
    device half*         y        [[buffer(6)]],   // [Hv * Dv]
    constant uint&       kHeads   [[buffer(7)]],
    constant uint&       vHeads   [[buffer(8)]],
    constant uint&       keyDim   [[buffer(9)]],
    constant uint&       valueDim [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tpos [[thread_position_in_threadgroup]]
) {
    constexpr uint Dk = 128u;
    const uint Hk = kHeads;
    const uint Hv = vHeads;
    const uint Dv = valueDim;
    const uint h = tg.x;
    const uint dv = tg.y * 4u + tpos.y;
    const uint lane = tpos.x;
    if (h >= Hv || dv >= Dv) return;

    const uint hk = h / (Hv / Hk);
    const float4 q = float4(((device const half4*)(conv_out + hk * Dk))[lane]);
    const float4 k = float4(((device const half4*)(conv_out + Hk * Dk + hk * Dk))[lane]);
    const float v_val = float(conv_out[2u * Hk * Dk + h * Dv + dv]);

    float g = 0.0f;
    float beta = 0.0f;
    if (lane == 0u) {
        g = exp(-exp(float(A_log[h]))
                * gdn_softplus(float(a_proj[h]) + float(dt_bias[h])));
        beta = 1.0f / (1.0f + exp(-float(b_proj[h])));
    }
    g = simd_broadcast_first(g);
    beta = simd_broadcast_first(beta);

    device float4* srow4 = (device float4*)(state + (uint(h) * Dv + dv) * Dk);
    float4 s = srow4[lane] * g;
    float kv = 0.0f;
    kv = fma(s.x, k.x, kv);
    kv = fma(s.y, k.y, kv);
    kv = fma(s.z, k.z, kv);
    kv = fma(s.w, k.w, kv);
    kv = simd_sum(kv);

    const float delta = (v_val - kv) * beta;

    float out = 0.0f;
    s.x = fma(k.x, delta, s.x); out = fma(s.x, q.x, out);
    s.y = fma(k.y, delta, s.y); out = fma(s.y, q.y, out);
    s.z = fma(k.z, delta, s.z); out = fma(s.z, q.z, out);
    s.w = fma(k.w, delta, s.w); out = fma(s.w, q.w, out);
    srow4[lane] = s;

    out = simd_sum(out);
    if (lane == 0u) y[h * Dv + dv] = half(out);
}

// Fused decode delta-rule step + gated output norm for Dk = 128, Dv = 128.
// One 256-thread (8-SIMD) threadgroup per value head keeps q, k, g and beta
// resident across all 128 value rows, stages y[0..127] in threadgroup memory,
// and immediately runs the head's gated RMSNorm without a DRAM round-trip.
// Bit-for-bit identical to `gdn_delta_step_decode_dk128` + `gdn_gated_norm`.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void gdn_delta_gated_norm_decode_dk128(
    device const half*   conv_out [[buffer(0)]],   // [C] normed q,k + raw v
    device const half*   a_proj   [[buffer(1)]],   // [Hv]
    device const half*   b_proj   [[buffer(2)]],   // [Hv]
    device const bfloat* A_log    [[buffer(3)]],   // [Hv]
    device const bfloat* dt_bias  [[buffer(4)]],   // [Hv]
    device float*        state    [[buffer(5)]],   // [Hv, 128, 128]
    device const half*   z        [[buffer(6)]],   // [Hv * 128]
    device const bfloat* weight   [[buffer(7)]],   // [128]
    device half*         out      [[buffer(8)]],   // [Hv * 128]
    constant uint&       kHeads   [[buffer(9)]],
    constant uint&       vHeads   [[buffer(10)]],
    constant uint&       gateKind [[buffer(11)]],  // 0 = silu, 1 = sigmoid
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tpos [[thread_position_in_threadgroup]]
) {
    threadgroup half tg_y[128];
    threadgroup float partial[4];
    constexpr uint Dk = 128u;
    constexpr uint Dv = 128u;
    const uint Hk = kHeads;
    const uint Hv = vHeads;
    const uint h = tg.x;
    if (h >= Hv) return;

    const uint lane = tpos.x;
    const uint sg = tpos.y;
    const uint hk = h / (Hv / Hk);

    const float4 q = float4(((device const half4*)(conv_out + hk * Dk))[lane]);
    const float4 k = float4(((device const half4*)(conv_out + Hk * Dk + hk * Dk))[lane]);
    device const half* vBase = conv_out + 2u * Hk * Dk + h * Dv;

    float g = 0.0f;
    float beta = 0.0f;
    if (lane == 0u) {
        g = exp(-exp(float(A_log[h]))
                * gdn_softplus(float(a_proj[h]) + float(dt_bias[h])));
        beta = 1.0f / (1.0f + exp(-float(b_proj[h])));
    }
    g = simd_broadcast_first(g);
    beta = simd_broadcast_first(beta);

    device float4* stateHead = (device float4*)(state + uint(h) * Dv * Dk);
    for (uint step = 0; step < 16u; ++step) {
        const uint dv = step * 8u + sg;
        device float4* srow4 = stateHead + dv * (Dk / 4u);
        float4 s = srow4[lane] * g;
        float kv = 0.0f;
        kv = fma(s.x, k.x, kv);
        kv = fma(s.y, k.y, kv);
        kv = fma(s.z, k.z, kv);
        kv = fma(s.w, k.w, kv);
        kv = simd_sum(kv);

        const float delta = (float(vBase[dv]) - kv) * beta;

        float yVal = 0.0f;
        s.x = fma(k.x, delta, s.x); yVal = fma(s.x, q.x, yVal);
        s.y = fma(k.y, delta, s.y); yVal = fma(s.y, q.y, yVal);
        s.z = fma(k.z, delta, s.z); yVal = fma(s.z, q.z, yVal);
        s.w = fma(k.w, delta, s.w); yVal = fma(s.w, q.w, yVal);
        srow4[lane] = s;

        yVal = simd_sum(yVal);
        if (lane == 0u) tg_y[dv] = half(yVal);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32u + lane;
    float x = 0.0f;
    if (tid < Dv) {
        x = float(tg_y[tid]);
        float sumsq = fma(x, x, 0.0f);
        sumsq = simd_sum(sumsq);
        if (lane == 0u) partial[sg] = sumsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0; i < 4u; ++i) total += partial[i];
        partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < Dv) {
        const float mean = partial[0] / float(Dv);
        const float invRms = rsqrt(mean + kGdnRmsEps);
        const float normed = x * invRms * float(weight[tid]);
        const float zv = float(z[h * Dv + tid]);
        const float gate = (gateKind == 1u) ? (1.0f / (1.0f + exp(-zv)))
                                            : gdn_silu(zv);
        out[h * Dv + tid] = half(normed * gate);
    }
}

// Prefill: identical math with the token loop inside the kernel. q/k/v/a/b
// advance by their row strides each step; state persists in registers across
// the whole chunk and is written back once.
kernel void gdn_delta_step_prefill(
    device const half*   conv_out [[buffer(0)]],   // [T, C]
    device const half*   a_proj   [[buffer(1)]],   // [T, Hv]
    device const half*   b_proj   [[buffer(2)]],   // [T, Hv]
    device const bfloat* A_log    [[buffer(3)]],   // [Hv]
    device const bfloat* dt_bias  [[buffer(4)]],   // [Hv]
    device float*        state    [[buffer(5)]],   // [Hv, Dv, Dk]
    device half*         y        [[buffer(6)]],   // [T, Hv * Dv]
    constant uint&       kHeads   [[buffer(7)]],
    constant uint&       vHeads   [[buffer(8)]],
    constant uint&       keyDim   [[buffer(9)]],
    constant uint&       valueDim [[buffer(10)]],
    constant uint&       rows     [[buffer(11)]],
    constant uint&       rowStride [[buffer(12)]], // C, conv_out elements/row
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tpos [[thread_position_in_threadgroup]]
) {
    const uint Hk = kHeads;
    const uint Hv = vHeads;
    const uint Dk = keyDim;
    const uint Dv = valueDim;
    const uint T = rows;
    const uint C = rowStride;
    const uint h = tg.x;
    const uint dv = tg.y * 4u + tpos.y;
    const uint lane = tpos.x;
    if (h >= Hv || dv >= Dv) return;

    const uint hk = h / (Hv / Hk);
    const float expA = exp(float(A_log[h]));
    const float dtb = float(dt_bias[h]);

    const uint nPerLane = Dk / 32u;
    device float* srow = state + (uint(h) * Dv + dv) * Dk;

    float s[8];
    for (uint i = 0; i < nPerLane; ++i) {
        s[i] = srow[lane * nPerLane + i];
    }

    for (uint t = 0; t < T; ++t) {
        device const half* q = conv_out + t * C + hk * Dk;
        device const half* k = conv_out + t * C + Hk * Dk + hk * Dk;
        device const half* v = conv_out + t * C + 2u * Hk * Dk + h * Dv;

        float g = 0.0f;
        float beta = 0.0f;
        if (lane == 0u) {
            g = exp(-expA * gdn_softplus(float(a_proj[t * Hv + h]) + dtb));
            beta = 1.0f / (1.0f + exp(-float(b_proj[t * Hv + h])));
        }
        g = simd_broadcast_first(g);
        beta = simd_broadcast_first(beta);

        float kv = 0.0f;
        for (uint i = 0; i < nPerLane; ++i) {
            const uint idx = lane * nPerLane + i;
            s[i] *= g;
            kv = fma(s[i], float(k[idx]), kv);
        }
        kv = simd_sum(kv);

        const float delta = (float(v[dv]) - kv) * beta;

        float out = 0.0f;
        for (uint i = 0; i < nPerLane; ++i) {
            const uint idx = lane * nPerLane + i;
            s[i] = fma(float(k[idx]), delta, s[i]);
            out = fma(s[i], float(q[idx]), out);
        }
        out = simd_sum(out);
        if (lane == 0) y[t * Hv * Dv + h * Dv + dv] = half(out);
    }

    for (uint i = 0; i < nPerLane; ++i) {
        srow[lane * nPerLane + i] = s[i];
    }
}

// Prefill for Dk = 128, the head size of every shipped GDN model. Same
// per-row arithmetic in the same order as gdn_delta_step_prefill: lane owns
// state[dv][lane*4 .. lane*4+3], a sequential FMA chain over those four
// elements, then simd_sum. Two things make it faster:
//  - the per-lane tile has a compile-time size, so the state stays in
//    registers (the runtime-sized `s[8]` above is indexed dynamically);
//  - each SIMD group owns kGdnPrefillRows consecutive dv rows of one head, so
//    the q/k loads and the g/beta transcendentals are shared by those rows
//    and the rows' reductions are independent work for the scheduler.
// Threadgroups (Hv, Dv / (4 * kGdnPrefillRows)); threads (32, 4).
constant constexpr uint kGdnPrefillRows = 8;

kernel void gdn_delta_step_prefill_dk128(
    device const half*   conv_out [[buffer(0)]],   // [T, C]
    device const half*   a_proj   [[buffer(1)]],   // [T, Hv]
    device const half*   b_proj   [[buffer(2)]],   // [T, Hv]
    device const bfloat* A_log    [[buffer(3)]],   // [Hv]
    device const bfloat* dt_bias  [[buffer(4)]],   // [Hv]
    device float*        state    [[buffer(5)]],   // [Hv, Dv, 128]
    device half*         y        [[buffer(6)]],   // [T, Hv * Dv]
    constant uint&       kHeads   [[buffer(7)]],
    constant uint&       vHeads   [[buffer(8)]],
    constant uint&       keyDim   [[buffer(9)]],   // must be 128
    constant uint&       valueDim [[buffer(10)]],
    constant uint&       rows     [[buffer(11)]],
    constant uint&       rowStride [[buffer(12)]], // C, conv_out elements/row
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tpos [[thread_position_in_threadgroup]]
) {
    constexpr uint R = kGdnPrefillRows;
    constexpr uint Dk = 128u;
    const uint Hk = kHeads;
    const uint Hv = vHeads;
    const uint Dv = valueDim;
    const uint T = rows;
    const uint C = rowStride;
    const uint h = tg.x;
    const uint dv0 = (tg.y * 4u + tpos.y) * R;
    const uint lane = tpos.x;
    if (h >= Hv || dv0 + R > Dv) return;

    const uint hk = h / (Hv / Hk);
    const float expA = exp(float(A_log[h]));
    const float dtb = float(dt_bias[h]);

    device float4* srows = (device float4*)(state + (uint(h) * Dv + dv0) * Dk) + lane;
    float4 s[R];
    for (uint r = 0; r < R; ++r) {
        s[r] = srows[r * (Dk / 4u)];
    }

    device const half* qBase = conv_out + hk * Dk;
    device const half* kBase = conv_out + Hk * Dk + hk * Dk;
    device const half* vBase = conv_out + 2u * Hk * Dk + h * Dv + dv0;

    for (uint t = 0; t < T; ++t) {
        const float4 k = float4(((device const half4*)(kBase + t * C))[lane]);
        const float4 q = float4(((device const half4*)(qBase + t * C))[lane]);
        device const half* v = vBase + t * C;

        float g = 0.0f;
        float beta = 0.0f;
        if (lane == 0u) {
            g = exp(-expA * gdn_softplus(float(a_proj[t * Hv + h]) + dtb));
            beta = 1.0f / (1.0f + exp(-float(b_proj[t * Hv + h])));
        }
        g = simd_broadcast_first(g);
        beta = simd_broadcast_first(beta);

        float kv[R];
        for (uint r = 0; r < R; ++r) {
            kv[r] = 0.0f;
            for (uint i = 0; i < 4u; ++i) {
                s[r][i] *= g;
                kv[r] = fma(s[r][i], k[i], kv[r]);
            }
        }
        for (uint r = 0; r < R; ++r) {
            kv[r] = simd_sum(kv[r]);
        }

        float out[R];
        for (uint r = 0; r < R; ++r) {
            const float delta = (float(v[r]) - kv[r]) * beta;
            out[r] = 0.0f;
            for (uint i = 0; i < 4u; ++i) {
                s[r][i] = fma(k[i], delta, s[r][i]);
                out[r] = fma(s[r][i], q[i], out[r]);
            }
        }
        for (uint r = 0; r < R; ++r) {
            out[r] = simd_sum(out[r]);
        }
        // Every lane holds every row's sum; lane r stores row r.
        device half* yRow = y + t * Hv * Dv + h * Dv + dv0;
        for (uint r = 0; r < R; ++r) {
            if (lane == r) yRow[r] = half(out[r]);
        }
    }

    for (uint r = 0; r < R; ++r) {
        srows[r * (Dk / 4u)] = s[r];
    }
}

// ----------------------------------------------------------------------------
// Gated output norm: out = rmsnorm(y; weight, eps) * gate(z), per value head,
// where `gate` is silu or sigmoid according to `gateKind`. Qwen 3.6 gates with
// silu; Qwen4-Exp's `output_gate_type` is sigmoid.
// One threadgroup per (head, row), 128 threads. Norm statistics span one
// head's Dv elements; gate/product in FP32 (matches the reference's
// _precise_swiglu).
// ----------------------------------------------------------------------------
kernel void gdn_gated_norm(
    device const half*   y        [[buffer(0)]],   // [T, Hv * Dv]
    device const half*   z        [[buffer(1)]],   // [T, Hv * Dv]
    device const bfloat* weight   [[buffer(2)]],   // [Dv]
    device half*         out      [[buffer(3)]],   // [T, Hv * Dv]
    constant uint&       vHeads   [[buffer(4)]],
    constant uint&       valueDim [[buffer(5)]],
    constant uint&       gateKind [[buffer(6)]],   // 0 = silu, 1 = sigmoid
    uint2 tg  [[threadgroup_position_in_grid]],
    uint2 tpos [[thread_position_in_threadgroup]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  simd_idx  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    const uint tid = tpos.x;
    const uint Hv = vHeads;
    const uint Dv = valueDim;
    const uint head = tg.x;
    const uint row = tg.y;
    if (head >= Hv) return;

    const uint base = row * Hv * Dv + head * Dv;

    float sumsq = 0.0f;
    for (uint i = tid; i < Dv; i += 128u) {
        const float x = float(y[base + i]);
        sumsq = fma(x, x, sumsq);
    }
    sumsq = simd_sum(sumsq);
    if (simd_lane == 0) partial[simd_idx] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 4u; ++i) total += partial[i];
        partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = partial[0] / float(Dv);
    const float invRms = rsqrt(mean + kGdnRmsEps);

    for (uint i = tid; i < Dv; i += 128u) {
        const float normed = float(y[base + i]) * invRms * float(weight[i]);
        const float zv = float(z[base + i]);
        const float gate = (gateKind == 1u) ? (1.0f / (1.0f + exp(-zv)))
                                            : gdn_silu(zv);
        out[base + i] = half(normed * gate);
    }
}
