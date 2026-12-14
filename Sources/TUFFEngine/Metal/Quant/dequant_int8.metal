#include <metal_stdlib>
using namespace metal;

// ============================================================================
// dequant_int8 — MLX `affine` 8-bit dequant.
//
// Layout per weight row of length N:
//   q       : N unsigned bytes, range 0..255.
//   scales  : N/64 BF16, one per group of 64.
//   biases  : N/64 BF16, one per group of 64.
//   value   : w[i] = float(q[i]) * scale[i/64] + bias[i/64].
//
// Fused dequant + GEMV for the router and shared expert projections.
// ============================================================================

constant constexpr uint kInt8GroupSize = 64;
constant constexpr uint kRowsPerTGInt8 = 8;
constant uint FC_INT8_M [[function_constant(70)]];
constant uint FC_INT8_N [[function_constant(71)]];
constant bool FC_INT8_USE_FC [[function_constant(72)]];
constant uint FC_SHARED_INT8_ROWS_PER_TG [[function_constant(73)]];
// Unset/false = gelu_pytorch_tanh (Gemma), true = silu (Qwen 3.6 SwiGLU).
constant bool FC_SHARED_INT8_ACT_SILU [[function_constant(74)]];
// Flint: each lane reads four consecutive weight bytes per 128 elements (one
// 128-byte line per simdgroup load) instead of two bytes per 64.
constant bool FC_INT8_WIDE [[function_constant(75)]];
constant constexpr float kInt8GeluSqrt2OverPi = 0.7978845608028654f;
constant constexpr float kInt8GeluCubicCoeff  = 0.044715f;

static inline uint int8_fc_m(constant uint& M) {
    return (is_function_constant_defined(FC_INT8_USE_FC) &&
            FC_INT8_USE_FC &&
            is_function_constant_defined(FC_INT8_M)) ? FC_INT8_M : M;
}

static inline uint int8_fc_n(constant uint& N) {
    return (is_function_constant_defined(FC_INT8_USE_FC) &&
            FC_INT8_USE_FC &&
            is_function_constant_defined(FC_INT8_N)) ? FC_INT8_N : N;
}
static inline uint shared_int8_rows_per_tg() {
    return is_function_constant_defined(FC_SHARED_INT8_ROWS_PER_TG)
        ? FC_SHARED_INT8_ROWS_PER_TG
        : kRowsPerTGInt8;
}

static inline bool int8_wide(uint n) {
    return is_function_constant_defined(FC_INT8_WIDE) && FC_INT8_WIDE && (n & 127u) == 0u;
}

// Each lane still owns elements 2*lane and 2*lane+1 of every group of 64 and
// accumulates them in the same order, but reads its two weight bytes as one
// ushort and its two inputs as one half2, and issues four groups' loads
// before their arithmetic. The host sets this only when the weight rows are
// two-byte aligned and x is four-byte aligned. Bit-identical to the loop it
// replaces; it only keeps more reads in flight.
constant bool FC_INT8_U16 [[function_constant(79)]];
constant constexpr uint kInt8U16Unroll = 4;

static inline bool int8_u16() {
    return is_function_constant_defined(FC_INT8_U16) && FC_INT8_U16;
}

static inline float int8_u16_group(ushort q, half2 xx, float s, float b, float acc) {
    float q0 = float(uint(q & 0xFFu));
    float q1 = float(uint(q >> 8));
    float x0 = float(xx.x);
    float x1 = float(xx.y);
    float dot_qx = q0 * x0 + q1 * x1;
    float sum_x  = x0 + x1;
    acc = fma(s, dot_qx, acc);
    acc = fma(b, sum_x,  acc);
    return acc;
}

static inline float int8_u16_row(device const uint8_t* W_row, device const bfloat* s_row,
                                 device const bfloat* b_row, device const half* x,
                                 uint n_groups, uint lane) {
    device const ushort* w = reinterpret_cast<device const ushort*>(W_row);
    device const half2* x2 = reinterpret_cast<device const half2*>(x);
    float acc = 0.0f;
    uint g = 0;
    for (; g + kInt8U16Unroll <= n_groups; g += kInt8U16Unroll) {
        ushort q[kInt8U16Unroll];
        half2 xx[kInt8U16Unroll];
        for (uint k = 0; k < kInt8U16Unroll; ++k) {
            const uint p = (g + k) * (kInt8GroupSize / 2u) + lane;
            q[k] = w[p];
            xx[k] = x2[p];
        }
        for (uint k = 0; k < kInt8U16Unroll; ++k) {
            acc = int8_u16_group(q[k], xx[k], float(s_row[g + k]), float(b_row[g + k]), acc);
        }
    }
    for (; g < n_groups; ++g) {
        const uint p = g * (kInt8GroupSize / 2u) + lane;
        acc = int8_u16_group(w[p], x2[p], float(s_row[g]), float(b_row[g]), acc);
    }
    return acc;
}

// One lane's share of a row's dot product over a 128-element span.
static inline float int8_wide_span(device const uint8_t* W_row, device const bfloat* s_row,
                                   device const bfloat* b_row, device const half* x,
                                   uint base, uint lane, float acc) {
    const uint element = base + lane * 4u;
    const uint g = element / kInt8GroupSize;
    const uchar4 q = *reinterpret_cast<device const uchar4*>(W_row + element);
    const half4 xv = *reinterpret_cast<device const half4*>(x + element);
    const float x0 = float(xv.x), x1 = float(xv.y), x2 = float(xv.z), x3 = float(xv.w);
    const float dot = fma(float(q.x), x0, fma(float(q.y), x1, fma(float(q.z), x2, float(q.w) * x3)));
    acc = fma(float(s_row[g]), dot, acc);
    return fma(float(b_row[g]), (x0 + x1) + (x2 + x3), acc);
}

inline float int8_gelu_pytorch_tanh(float x) {
    float x3 = x * x * x;
    float inner = kInt8GeluSqrt2OverPi * (x + kInt8GeluCubicCoeff * x3);
    inner = clamp(inner, -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float int8_hidden_activation(float x) {
    if (is_function_constant_defined(FC_SHARED_INT8_ACT_SILU) &&
        FC_SHARED_INT8_ACT_SILU) {
        return x / (1.0f + exp(-x));
    }
    return int8_gelu_pytorch_tanh(x);
}

// y[m] = sum_{n} W[m, n] * x[n]. One-SIMD-per-row variant: 32 threads
// cooperate on a single output row, each handling 2 elements per group of 64.
// Mirror of `dequant_int4_gemv_simd` but with one byte per element (no nibble
// unpack). Dispatch: threadgroupsPerGrid=(M,1,1), threadsPerThreadgroup=(32,1,1).
// See `dequant_int4_gemv_simd` for the multi-row-per-TG rationale; same trick
// applied here so the M=2112/2816 shared MLP GEMVs and the M=262144 lm_head
// stay in the GPU's preferred 256-thread/TG zone.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_int8_gemv_simd(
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
    const uint MM = int8_fc_m(M);
    const uint NN = int8_fc_n(N);
    const uint row = tg_idx * kRowsPerTGInt8 + sg_idx;
    if (row >= MM) return;
    const uint n_groups = NN / kInt8GroupSize;
    device const uint8_t* W_row = W      + uint(row) * NN;
    device const bfloat*  s_row = scales + uint(row) * n_groups;
    device const bfloat*  b_row = biases + uint(row) * n_groups;

    float acc = 0.0f;
    if (int8_wide(NN)) {
        for (uint base = 0; base < NN; base += 128u) {
            acc = int8_wide_span(W_row, s_row, b_row, x, base, lane, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0) y[row] = half(acc);
        return;
    }
    if (int8_u16()) {
        acc = simd_sum(int8_u16_row(W_row, s_row, b_row, x, n_groups, lane));
        if (lane == 0) y[row] = half(acc);
        return;
    }
    for (uint g = 0; g < n_groups; ++g) {
        float s = float(s_row[g]);
        float b = float(b_row[g]);
        uint i0 = g * kInt8GroupSize + lane * 2;
        uint i1 = i0 + 1;
        float q0 = float(uint(W_row[i0]));
        float q1 = float(uint(W_row[i1]));
        float x0 = float(x[i0]);
        float x1 = float(x[i1]);
        float dot_qx = q0 * x0 + q1 * x1;
        float sum_x  = x0 + x1;
        acc = fma(s, dot_qx, acc);
        acc = fma(b, sum_x,  acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = half(acc);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void shared_int8_gate_up_act_simd(
    device const uint8_t* gateW      [[buffer(0)]],
    device const bfloat*  gateScales [[buffer(1)]],
    device const bfloat*  gateBiases [[buffer(2)]],
    device const uint8_t* upW        [[buffer(3)]],
    device const bfloat*  upScales   [[buffer(4)]],
    device const bfloat*  upBiases   [[buffer(5)]],
    device const half*    x          [[buffer(6)]],
    device half*          act        [[buffer(7)]],
    constant uint&        M          [[buffer(8)]],
    constant uint&        N          [[buffer(9)]],
    uint                  tg_idx     [[threadgroup_position_in_grid]],
    uint                  sg_idx     [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]]
) {
    const uint MM = int8_fc_m(M);
    const uint NN = int8_fc_n(N);
    const uint row = tg_idx * shared_int8_rows_per_tg() + sg_idx;
    if (row >= MM) return;
    const uint n_groups = NN / kInt8GroupSize;
    device const uint8_t* gate_row = gateW + row * NN;
    device const uint8_t* up_row = upW + row * NN;
    device const bfloat* gate_s_row = gateScales + row * n_groups;
    device const bfloat* gate_b_row = gateBiases + row * n_groups;
    device const bfloat* up_s_row = upScales + row * n_groups;
    device const bfloat* up_b_row = upBiases + row * n_groups;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    if (int8_wide(NN)) {
        for (uint base = 0; base < NN; base += 128u) {
            gate_acc = int8_wide_span(gate_row, gate_s_row, gate_b_row, x, base, lane, gate_acc);
            up_acc = int8_wide_span(up_row, up_s_row, up_b_row, x, base, lane, up_acc);
        }
        gate_acc = simd_sum(gate_acc);
        up_acc = simd_sum(up_acc);
        if (lane == 0) {
            float gate_half = float(half(gate_acc));
            float up_half = float(half(up_acc));
            act[row] = half(int8_hidden_activation(gate_half) * up_half);
        }
        return;
    }
    if (int8_u16()) {
        device const ushort* gate_w = reinterpret_cast<device const ushort*>(gate_row);
        device const ushort* up_w = reinterpret_cast<device const ushort*>(up_row);
        device const half2* x2 = reinterpret_cast<device const half2*>(x);
        uint g = 0;
        for (; g + kInt8U16Unroll <= n_groups; g += kInt8U16Unroll) {
            ushort gq[kInt8U16Unroll], uq[kInt8U16Unroll];
            half2 xx[kInt8U16Unroll];
            for (uint k = 0; k < kInt8U16Unroll; ++k) {
                const uint p = (g + k) * (kInt8GroupSize / 2u) + lane;
                gq[k] = gate_w[p];
                uq[k] = up_w[p];
                xx[k] = x2[p];
            }
            for (uint k = 0; k < kInt8U16Unroll; ++k) {
                gate_acc = int8_u16_group(gq[k], xx[k], float(gate_s_row[g + k]),
                                          float(gate_b_row[g + k]), gate_acc);
                up_acc = int8_u16_group(uq[k], xx[k], float(up_s_row[g + k]),
                                        float(up_b_row[g + k]), up_acc);
            }
        }
        for (; g < n_groups; ++g) {
            const uint p = g * (kInt8GroupSize / 2u) + lane;
            gate_acc = int8_u16_group(gate_w[p], x2[p], float(gate_s_row[g]),
                                      float(gate_b_row[g]), gate_acc);
            up_acc = int8_u16_group(up_w[p], x2[p], float(up_s_row[g]),
                                    float(up_b_row[g]), up_acc);
        }
        gate_acc = simd_sum(gate_acc);
        up_acc = simd_sum(up_acc);
        if (lane == 0) {
            float gate_half = float(half(gate_acc));
            float up_half = float(half(up_acc));
            act[row] = half(int8_hidden_activation(gate_half) * up_half);
        }
        return;
    }
    for (uint g = 0; g < n_groups; ++g) {
        uint i0 = g * kInt8GroupSize + lane * 2u;
        uint i1 = i0 + 1u;
        float x0 = float(x[i0]);
        float x1 = float(x[i1]);
        float sum_x = x0 + x1;

        float gate_dot = float(uint(gate_row[i0])) * x0
                       + float(uint(gate_row[i1])) * x1;
        gate_acc = fma(float(gate_s_row[g]), gate_dot, gate_acc);
        gate_acc = fma(float(gate_b_row[g]), sum_x, gate_acc);

        float up_dot = float(uint(up_row[i0])) * x0
                     + float(uint(up_row[i1])) * x1;
        up_acc = fma(float(up_s_row[g]), up_dot, up_acc);
        up_acc = fma(float(up_b_row[g]), sum_x, up_acc);
    }

    gate_acc = simd_sum(gate_acc);
    up_acc = simd_sum(up_acc);
    if (lane == 0) {
        float gate_half = float(half(gate_acc));
        float up_half = float(half(up_acc));
        act[row] = half(int8_hidden_activation(gate_half) * up_half);
    }
}

// Batched M=1 INT8 scalar gate over `T` token rows:
// y[t] = half(W[0, :] · x[t, :]). 8 tokens per threadgroup, 1 SIMD per token,
// keeping the exact accumulation order of `dequant_int8_gemv_simd`.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_int8_scalar_gate_rows(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    x      [[buffer(3)]],
    device half*          y      [[buffer(4)]],
    constant uint&        T      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    constant uint&        x_stride [[buffer(7)]],
    uint                  tg_idx [[threadgroup_position_in_grid]],
    uint                  sg_idx [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    const uint token = tg_idx * kRowsPerTGInt8 + sg_idx;
    if (token >= T) return;
    device const half* x_row = x + token * x_stride;
    const uint n_groups = N / kInt8GroupSize;

    float acc = 0.0f;
    if (int8_wide(N)) {
        for (uint base = 0; base < N; base += 128u) {
            acc = int8_wide_span(W, scales, biases, x_row, base, lane, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0) y[token] = half(acc);
        return;
    }
    for (uint g = 0; g < n_groups; ++g) {
        float s = float(scales[g]);
        float b = float(biases[g]);
        uint i0 = g * kInt8GroupSize + lane * 2u;
        uint i1 = i0 + 1u;
        float q0 = float(uint(W[i0]));
        float q1 = float(uint(W[i1]));
        float x0 = float(x_row[i0]);
        float x1 = float(x_row[i1]);
        float dot_qx = q0 * x0 + q1 * x1;
        float sum_x  = x0 + x1;
        acc = fma(s, dot_qx, acc);
        acc = fma(b, sum_x,  acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[token] = half(acc);
    }
}
