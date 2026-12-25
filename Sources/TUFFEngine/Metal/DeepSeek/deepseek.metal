#include <metal_stdlib>
using namespace metal;

// ============================================================================
// deepseek — kernels for DeepSeek V4.1's decoder.
//
// Activations are FP32 rows. Every kernel works on many token rows at once,
// so decode (one row) and chunked prefill share one implementation.
//
// The model was trained with quantized activations: every MXFP8 or MXFP4
// matrix reads its input rounded to FP8, attention outputs and window keys are
// rounded to FP8, pooled keys and index vectors to FP4. ds_act_quant is that
// rounding, so it is part of the model and not an approximation of it.
// ============================================================================

constant constexpr uint kDSRowThreads = 256;
constant constexpr uint kDSRowSimdGroups = kDSRowThreads / 32;

// E2M1 (FP4) codes as a table, sign in bit 3.
constant float kDSE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// E4M3 (FP8): sign, four exponent bits biased by 7, three mantissa bits.
static inline float ds_e4m3(uint code) {
    const uint exponent = (code >> 3) & 15u;
    const uint mantissa = code & 7u;
    const uint sign = (code & 128u) << 24;
    if (exponent == 0u) {
        const float magnitude = float(mantissa) * 0.001953125f;
        return sign != 0u ? -magnitude : magnitude;
    }
    return as_type<float>(sign | ((exponent + 120u) << 23) | (mantissa << 20));
}

// UE8M0: a power of two.
static inline float ds_e8m0(uint code) { return as_type<float>(max(code, 1u) << 23); }

static inline float ds_sigmoid(float x) { return 1.0f / (1.0f + exp(-clamp(x, -80.0f, 80.0f))); }

// ---------------------------------------------------------------------------
// Activation rounding.
// ---------------------------------------------------------------------------

// The nearest E4M3 value, ties to the even code, for |x| <= 448.
static inline float ds_round_e4m3(float x) {
    const float a = fabs(x);
    float r;
    if (a < 0.015625f) {
        r = rint(a * 512.0f) * 0.001953125f;
    } else {
        const uint u = as_type<uint>(a);
        r = as_type<float>((u + 0x7FFFFu + ((u >> 20) & 1u)) & 0xFFF00000u);
    }
    return copysign(r, x);
}

// The nearest E2M1 value, ties to the even code, for |x| <= 6.
static inline float ds_round_e2m1(float x) {
    const float a = fabs(x);
    float r;
    if (a < 1.0f) {
        r = rint(a * 2.0f) * 0.5f;
    } else {
        const uint u = as_type<uint>(a);
        r = as_type<float>((u + 0x1FFFFFu + ((u >> 22) & 1u)) & 0xFFC00000u);
    }
    return copysign(r, x);
}

// The smallest power of two at or above x, for a positive normal x.
static inline float ds_ceil_pow2(float x) {
    const uint u = as_type<uint>(x);
    return as_type<float>(((u >> 23) + ((u & 0x7FFFFFu) != 0u ? 1u : 0u)) << 23);
}

// One SIMD group rounds one run of 32 values.
//   mode 0: E4M3 values, one power-of-two scale per 32
//   mode 1: E2M1 values, one power-of-two scale per 32
//   mode 2: E2M1 values, one E4M3 scale per 16
kernel void ds_act_quant(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant uint& mode [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const size_t i = size_t(tg.y) * width + tg.x * 32u + lane;
    const float v = x[i];
    const float a = fabs(v);
    if (mode == 0u) {
        const float peak = max(simd_max(a), 1e-4f);
        const float scale = ds_ceil_pow2(peak * (1.0f / 448.0f));
        y[i] = ds_round_e4m3(clamp(v / scale, -448.0f, 448.0f)) * scale;
    } else if (mode == 1u) {
        const float peak = max(simd_max(a), 7.052966104933725e-38f);
        const float scale = ds_ceil_pow2(max(peak * (1.0f / 6.0f), 1.1754943508222875e-38f));
        y[i] = ds_round_e2m1(clamp(v / scale, -6.0f, 6.0f)) * scale;
    } else {
        const float low = simd_max(lane < 16u ? a : 0.0f);
        const float high = simd_max(lane < 16u ? 0.0f : a);
        const float peak = max(lane < 16u ? low : high, 0.01171875f);
        const float scale = ds_round_e4m3(min(peak / 6.0f, 448.0f));
        y[i] = ds_round_e2m1(clamp(v / scale, -6.0f, 6.0f)) * scale;
    }
}

// ---------------------------------------------------------------------------
// Products. y[row][r] = W[r] . x[row]. One threadgroup of one SIMD group per
// output value. `group_rows` output rows share one input run of `columns`
// values: all of them for a plain matrix, 1,024 for the grouped output
// projection, whose eight blocks each read their own eighth of the row.
// ---------------------------------------------------------------------------
kernel void ds_mxfp8_gemv(
    device const uchar* codes [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& columns [[buffer(4)]],
    constant uint& out_rows [[buffer(5)]],
    constant uint& group_rows [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x, row = tg.y;
    const uint groups = (out_rows + group_rows - 1u) / group_rows;
    device const uchar* c = codes + size_t(r) * columns;
    device const uchar* s = scales + size_t(r) * (columns / 32u);
    device const float* v = x + (size_t(row) * groups + r / group_rows) * columns;
    float acc = 0.0f;
    const uint blocks = columns / 32u;
    for (uint b = lane; b < blocks; b += 32u) {
        float dot = 0.0f;
        for (uint j = 0u; j < 32u; ++j) dot = fma(ds_e4m3(uint(c[b * 32u + j])), v[b * 32u + j], dot);
        acc = fma(ds_e8m0(uint(s[b])), dot, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[size_t(row) * out_rows + r] = acc;
}

kernel void ds_mxfp4_gemv(
    device const uint* codes [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& columns [[buffer(4)]],
    constant uint& out_rows [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x, row = tg.y;
    const uint words = columns / 8u;
    device const uint* c = codes + size_t(r) * words;
    device const uchar* s = scales + size_t(r) * (columns / 32u);
    device const float* v = x + size_t(row) * columns;
    float acc = 0.0f;
    for (uint w = lane; w < words; w += 32u) {
        const uint packed = c[w];
        const packed_float4 a = ((device const packed_float4*)(v + w * 8u))[0];
        const packed_float4 b = ((device const packed_float4*)(v + w * 8u))[1];
        float dot = kDSE2M1[packed & 15u] * a[0];
        dot = fma(kDSE2M1[(packed >> 4) & 15u], a[1], dot);
        dot = fma(kDSE2M1[(packed >> 8) & 15u], a[2], dot);
        dot = fma(kDSE2M1[(packed >> 12) & 15u], a[3], dot);
        dot = fma(kDSE2M1[(packed >> 16) & 15u], b[0], dot);
        dot = fma(kDSE2M1[(packed >> 20) & 15u], b[1], dot);
        dot = fma(kDSE2M1[(packed >> 24) & 15u], b[2], dot);
        dot = fma(kDSE2M1[(packed >> 28) & 15u], b[3], dot);
        acc = fma(ds_e8m0(uint(s[w / 4u])), dot, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[size_t(row) * out_rows + r] = acc;
}

template <typename W, typename Y>
static inline void ds_dense_gemv(device const W* weights, device const float* x, device Y* y,
                                 uint columns, uint out_rows, uint2 tg, uint lane) {
    const uint r = tg.x, row = tg.y;
    device const W* w = weights + size_t(r) * columns;
    device const float* v = x + size_t(row) * columns;
    float acc = 0.0f;
    for (uint i = lane * 4u; i < columns; i += 128u) {
        for (uint j = 0u; j < 4u && i + j < columns; ++j) acc = fma(float(w[i + j]), v[i + j], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[size_t(row) * out_rows + r] = Y(acc);
}

kernel void ds_bf16_gemv(
    device const bfloat* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& columns [[buffer(3)]],
    constant uint& out_rows [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    ds_dense_gemv(weights, x, y, columns, out_rows, tg, lane);
}

kernel void ds_bf16_gemv_half(
    device const bfloat* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant uint& columns [[buffer(3)]],
    constant uint& out_rows [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    ds_dense_gemv(weights, x, y, columns, out_rows, tg, lane);
}

// ---------------------------------------------------------------------------
// y = weight * x / rms(x), one threadgroup of kDSRowThreads per row.
// ---------------------------------------------------------------------------
kernel void ds_rms_norm(
    device const float* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[kDSRowSimdGroups];
    device const float* v = x + size_t(row) * width;
    float acc = 0.0f;
    for (uint i = tid; i < width; i += kDSRowThreads) acc = fma(v[i], v[i], acc);
    acc = simd_sum(acc);
    if (lane == 0u) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < kDSRowSimdGroups; ++i) total += partial[i];
    const float scale = rsqrt(total / float(width) + eps);
    device float* out = y + size_t(row) * width;
    for (uint i = tid; i < width; i += kDSRowThreads) out[i] = float(weight[i]) * (v[i] * scale);
}

// ---------------------------------------------------------------------------
// Hyper-connections. The residual is `streams` parallel rows; three sets of
// coefficients per sublayer come from one projection of all of them.
//
// ds_hc_project writes streams*(streams+2) dot products and, last, the row's
// mean square. ds_hc_split turns them into pre[S], post[S] and comb[S][S],
// the last made doubly stochastic by Sinkhorn.
// ---------------------------------------------------------------------------
kernel void ds_hc_project(
    device const float* stream [[buffer(0)]],
    device const float* fn [[buffer(1)]],
    device float* mixes [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& outputs [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x, row = tg.y;
    device const float* v = stream + size_t(row) * width;
    float acc = 0.0f;
    if (r < outputs) {
        device const float* w = fn + size_t(r) * width;
        for (uint i = lane; i < width; i += 32u) acc = fma(w[i], v[i], acc);
        acc = simd_sum(acc);
    } else {
        for (uint i = lane; i < width; i += 32u) acc = fma(v[i], v[i], acc);
        acc = simd_sum(acc) / float(width);
    }
    if (lane == 0u) mixes[size_t(row) * (outputs + 1u) + r] = acc;
}

constant constexpr uint kDSMaxStreams = 4;

kernel void ds_hc_split(
    device const float* mixes [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device float* coefficients [[buffer(3)]],
    constant uint& streams [[buffer(4)]],
    constant uint& iterations [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant float& norm_eps [[buffer(7)]],
    uint row [[thread_position_in_grid]]) {
    const uint n = streams;
    const uint outputs = n * (n + 2u);
    device const float* m = mixes + size_t(row) * (outputs + 1u);
    device float* out = coefficients + size_t(row) * outputs;
    const float inverse = rsqrt(m[outputs] + norm_eps);
    for (uint j = 0u; j < n; ++j) {
        out[j] = ds_sigmoid(m[j] * inverse * scale[0] + base[j]) + eps;
        out[n + j] = 2.0f * ds_sigmoid(m[n + j] * inverse * scale[1] + base[n + j]);
    }
    float comb[kDSMaxStreams][kDSMaxStreams];
    for (uint j = 0u; j < n; ++j) {
        float peak = -INFINITY;
        for (uint k = 0u; k < n; ++k) {
            const uint at = 2u * n + j * n + k;
            comb[j][k] = m[at] * inverse * scale[2] + base[at];
            peak = max(peak, comb[j][k]);
        }
        float total = 0.0f;
        for (uint k = 0u; k < n; ++k) {
            comb[j][k] = exp(max(comb[j][k] - peak, -80.0f));
            total += comb[j][k];
        }
        for (uint k = 0u; k < n; ++k) comb[j][k] = comb[j][k] / total + eps;
    }
    for (uint pass = 0u; pass < iterations; ++pass) {
        if (pass > 0u) {
            for (uint j = 0u; j < n; ++j) {
                float total = 0.0f;
                for (uint k = 0u; k < n; ++k) total += comb[j][k];
                for (uint k = 0u; k < n; ++k) comb[j][k] /= total + eps;
            }
        }
        for (uint k = 0u; k < n; ++k) {
            float total = 0.0f;
            for (uint j = 0u; j < n; ++j) total += comb[j][k];
            for (uint j = 0u; j < n; ++j) comb[j][k] /= total + eps;
        }
    }
    for (uint j = 0u; j < n; ++j)
        for (uint k = 0u; k < n; ++k) out[2u * n + j * n + k] = comb[j][k];
}

// x = sum_j pre[j] * stream[j]
kernel void ds_hc_pre(
    device const float* stream [[buffer(0)]],
    device const float* coefficients [[buffer(1)]],
    device float* x [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& streams [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, row = gid.y;
    device const float* pre = coefficients + size_t(row) * streams * (streams + 2u);
    device const float* s = stream + size_t(row) * streams * width + i;
    float acc = 0.0f;
    for (uint j = 0u; j < streams; ++j) acc = fma(pre[j], s[size_t(j) * width], acc);
    x[size_t(row) * width + i] = acc;
}

// stream[k] = post[k] * x + sum_j comb[j][k] * stream[j], in place.
kernel void ds_hc_post(
    device float* stream [[buffer(0)]],
    device const float* coefficients [[buffer(1)]],
    device const float* x [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& streams [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, row = gid.y, n = streams;
    device const float* c = coefficients + size_t(row) * n * (n + 2u);
    device float* s = stream + size_t(row) * n * width + i;
    float old[kDSMaxStreams];
    for (uint j = 0u; j < n; ++j) old[j] = s[size_t(j) * width];
    const float value = x[size_t(row) * width + i];
    for (uint k = 0u; k < n; ++k) {
        float acc = c[n + k] * value;
        for (uint j = 0u; j < n; ++j) acc = fma(c[2u * n + j * n + k], old[j], acc);
        s[size_t(k) * width] = acc;
    }
}

// ---------------------------------------------------------------------------
// Engram: stream[j] += gate[j] * value, the gate from how well the looked-up
// key j matches the stream. `lookup` holds `streams` keys and then the value.
// ---------------------------------------------------------------------------
kernel void ds_engram_gate(
    device float* stream [[buffer(0)]],
    device const float* lookup [[buffer(1)]],
    device const bfloat* q_weight [[buffer(2)]],
    device const bfloat* k_weight [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant uint& streams [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float3 partial[kDSRowSimdGroups];
    const uint j = tg.x, row = tg.y;
    device float* h = stream + (size_t(row) * streams + j) * width;
    device const float* rows = lookup + size_t(row) * (streams + 1u) * width;
    device const float* key = rows + size_t(j) * width;
    device const float* value = rows + size_t(streams) * width;
    float3 acc = 0.0f;
    for (uint i = tid; i < width; i += kDSRowThreads) {
        const float weight = float(q_weight[size_t(j) * width + i]) * float(k_weight[size_t(j) * width + i]);
        acc += float3(h[i] * h[i], key[i] * key[i], h[i] * weight * key[i]);
    }
    acc = float3(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z));
    if (lane == 0u) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 total = 0.0f;
    for (uint i = 0u; i < kDSRowSimdGroups; ++i) total += partial[i];
    const float n = float(width);
    const float match = total.z * rsqrt(total.x / n + eps) * rsqrt(total.y / n + eps) * rsqrt(n);
    const float gate = ds_sigmoid(copysign(sqrt(max(fabs(match), 1e-6f)), match));
    for (uint i = tid; i < width; i += kDSRowThreads) h[i] += gate * value[i];
}

// ---------------------------------------------------------------------------
// Rotates the last `rope_dim` values of each vector, adjacent values paired.
// `table` holds (cos, sin) per row and pair.
// ---------------------------------------------------------------------------
kernel void ds_rope(
    device float* x [[buffer(0)]],
    device const float2* table [[buffer(1)]],
    constant uint& heads [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& rope_dim [[buffer(4)]],
    constant uint& inverse [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]) {
    const uint pair = gid.x, head = gid.y, row = gid.z;
    device float* v = x + (size_t(row) * heads + head) * head_dim + (head_dim - rope_dim) + pair * 2u;
    const float2 turn = table[size_t(row) * (rope_dim / 2u) + pair];
    const float s = inverse != 0u ? -turn.y : turn.y;
    const float a = v[0], b = v[1];
    v[0] = a * turn.x - b * s;
    v[1] = a * s + b * turn.x;
}

// Row r goes to slot (first + r) mod capacity.
kernel void ds_store_half(
    device const float* rows_in [[buffer(0)]],
    device half* cache [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant uint& first [[buffer(3)]],
    constant uint& capacity [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint slot = (first + gid.y) % capacity;
    cache[size_t(slot) * width + gid.x] = half(rows_in[size_t(gid.y) * width + gid.x]);
}

kernel void ds_store_float(
    device const float* rows_in [[buffer(0)]],
    device float* cache [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant uint& first [[buffer(3)]],
    constant uint& capacity [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint slot = (first + gid.y) % capacity;
    cache[size_t(slot) * width + gid.x] = rows_in[size_t(gid.y) * width + gid.x];
}

// out[g] = sum over the group's `ratio` positions of value * softmax(score),
// each of the `width` columns pooled by itself. Group g of the grid is group
// first_group + g of the sequence; positions are read from a ring.
kernel void ds_pool(
    device const float* values [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& ratio [[buffer(4)]],
    constant uint& first_group [[buffer(5)]],
    constant uint& capacity [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, group = first_group + gid.y;
    float peak = -INFINITY;
    for (uint k = 0u; k < ratio; ++k)
        peak = max(peak, scores[size_t((group * ratio + k) % capacity) * width + i]);
    float total = 0.0f, acc = 0.0f;
    for (uint k = 0u; k < ratio; ++k) {
        const size_t at = size_t((group * ratio + k) % capacity) * width + i;
        const float p = exp(max(scores[at] - peak, -80.0f));
        total += p;
        acc = fma(p, values[at], acc);
    }
    out[size_t(gid.y) * width + i] = acc / total;
}

// ---------------------------------------------------------------------------
// Index scores: how relevant each pooled position is to each query row.
// scores[row][n] = sum_h relu(q[row][h] . key[n]) * weight[row][h]. A pooled
// position is reachable once its last token is at or before the row.
// ---------------------------------------------------------------------------
kernel void ds_index_scores(
    device const float* q [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const half* keys [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& count [[buffer(6)]],
    constant uint& first_position [[buffer(7)]],
    constant uint& ratio [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.x, row = gid.y;
    const size_t at = size_t(row) * count + n;
    if (n >= (first_position + row + 1u) / ratio) { scores[at] = -INFINITY; return; }
    device const half* key = keys + size_t(n) * dim;
    device const float* query = q + size_t(row) * heads * dim;
    float total = 0.0f;
    for (uint h = 0u; h < heads; ++h) {
        float acc = 0.0f;
        for (uint i = 0u; i < dim; ++i) acc = fma(query[size_t(h) * dim + i], float(key[i]), acc);
        total = fma(max(acc, 0.0f), weights[size_t(row) * heads + h], total);
    }
    scores[at] = total * scale;
}

// ---------------------------------------------------------------------------
// Attention. Keys and values are the same vectors, one per token, shared by
// every head. A row sees `window` slots of the ring ending at itself and then
// `pooled` slots of the compressed cache. ds_attention_slots resolves each
// slot to a cache row: below `capacity` a ring row, above it a compressed row
// plus `capacity`, or -1 for nothing there. With `has_index` 0 every
// reachable compressed row is a slot, in order.
// ---------------------------------------------------------------------------
kernel void ds_attention_slots(
    device const int* index [[buffer(0)]],
    device int* slots_out [[buffer(1)]],
    constant uint& window [[buffer(2)]],
    constant uint& pooled [[buffer(3)]],
    constant uint& capacity [[buffer(4)]],
    constant uint& first_position [[buffer(5)]],
    constant uint& ratio [[buffer(6)]],
    constant uint& has_index [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint slot = gid.x, row = gid.y;
    const uint position = first_position + row;
    int value = -1;
    if (slot < window) {
        const long at = long(position) - long(window - 1u) + long(slot);
        if (at >= 0) value = int(uint(at) % capacity);
    } else {
        const uint j = slot - window;
        const int chosen = has_index != 0u ? index[size_t(row) * pooled + j]
            : (j < (position + 1u) / ratio ? int(j) : -1);
        if (chosen >= 0) value = int(capacity) + chosen;
    }
    slots_out[size_t(row) * (window + pooled) + slot] = value;
}

kernel void ds_attention_scores(
    device const float* q [[buffer(0)]],
    device const half* ring [[buffer(1)]],
    device const half* compressed [[buffer(2)]],
    device const int* slot_rows [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& heads [[buffer(6)]],
    constant uint& slots [[buffer(7)]],
    constant uint& capacity [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]) {
    const uint slot = gid.x, head = gid.y, row = gid.z;
    const size_t at = (size_t(row) * heads + head) * slots + slot;
    const int source = slot_rows[size_t(row) * slots + slot];
    if (source < 0) { scores[at] = -INFINITY; return; }
    device const half* key = uint(source) < capacity
        ? ring + size_t(source) * head_dim : compressed + size_t(uint(source) - capacity) * head_dim;
    device const float* query = q + (size_t(row) * heads + head) * head_dim;
    float acc = 0.0f;
    for (uint i = 0u; i < head_dim; i += 4u) {
        acc += dot(*(device const packed_float4*)(query + i), float4(*(device const packed_half4*)(key + i)));
    }
    scores[at] = acc * scale;
}

// Softmax over the visible slots and the head's sink logit, which takes
// probability and gives nothing back, then the mix. One threadgroup per
// (head, row). `scores` is overwritten with probabilities.
kernel void ds_attention_mix(
    device float* scores [[buffer(0)]],
    device const half* ring [[buffer(1)]],
    device const half* compressed [[buffer(2)]],
    device const int* slot_rows [[buffer(3)]],
    device const float* sinks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& heads [[buffer(7)]],
    constant uint& slots [[buffer(8)]],
    constant uint& capacity [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[kDSRowSimdGroups];
    const uint head = tg.x, row = tg.y;
    device float* s = scores + (size_t(row) * heads + head) * slots;
    const float sink = sinks[head];

    float peak = -INFINITY;
    for (uint i = tid; i < slots; i += kDSRowThreads) peak = max(peak, s[i]);
    peak = simd_max(peak);
    if (lane == 0u) partial[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = sink;
    for (uint i = 0u; i < kDSRowSimdGroups; ++i) peak = max(peak, partial[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const int* rows = slot_rows + size_t(row) * slots;
    float total = 0.0f;
    for (uint i = tid; i < slots; i += kDSRowThreads) {
        const float p = rows[i] < 0 ? 0.0f : exp(s[i] - peak);
        s[i] = p;
        total += p;
    }
    total = simd_sum(total);
    if (lane == 0u) partial[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    total = exp(sink - peak);
    for (uint i = 0u; i < kDSRowSimdGroups; ++i) total += partial[i];

    // Each thread mixes one run of consecutive columns.
    const uint run = max(1u, head_dim / kDSRowThreads);
    const uint first = tid * run;
    if (first >= head_dim) return;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint columns = min(run, 4u);
    for (uint i = 0u; i < slots; ++i) {
        const int source = rows[i];
        if (source < 0) continue;
        device const half* v = (uint(source) < capacity
            ? ring + size_t(source) * head_dim
            : compressed + size_t(uint(source) - capacity) * head_dim) + first;
        for (uint c = 0u; c < columns; ++c) acc[c] = fma(s[i], float(v[c]), acc[c]);
    }
    device float* target = out + (size_t(row) * heads + head) * head_dim + first;
    for (uint c = 0u; c < columns; ++c) target[c] = acc[c] / total;
}

// ---------------------------------------------------------------------------
// Experts. hidden = weight * silu(min(gate, limit)) * clamp(up, -limit, limit)
// ---------------------------------------------------------------------------
kernel void ds_expert_activation(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* hidden [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant float& limit [[buffer(5)]],
    constant uint& weighted [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
    const size_t at = size_t(gid.y) * width + gid.x;
    const float g = min(gate[at], limit);
    const float value = g * ds_sigmoid(g) * clamp(up[at], -limit, limit);
    hidden[at] = weighted != 0u ? weights[gid.y] * value : value;
}

// The rows routed to one expert, gathered next to each other.
kernel void ds_gather_rows(
    device const float* rows_in [[buffer(0)]],
    device const uint* index [[buffer(1)]],
    device float* rows_out [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    rows_out[size_t(gid.y) * width + gid.x] = rows_in[size_t(index[gid.y]) * width + gid.x];
}

// Same gather straight to FP16 for the batched expert products.
kernel void ds_gather_rows_half(
    device const float* rows_in [[buffer(0)]],
    device const uint* index [[buffer(1)]],
    device half* rows_out [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const float v = rows_in[size_t(index[gid.y]) * width + gid.x];
    rows_out[size_t(gid.y) * width + gid.x] = half(clamp(v, -65504.0f, 65504.0f));
}

// Expand compact FP16 rows (Engram lookups) to FP32 per tile.
kernel void ds_from_half(
    device const half* source [[buffer(0)]],
    device float* target [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    target[i] = float(source[i]);
}

// y[index[n]] += x[n]. An expert sees a token at most once, so no two rows of
// one dispatch add to the same place.
kernel void ds_scatter_add(
    device const float* x [[buffer(0)]],
    device const uint* index [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    y[size_t(index[gid.y]) * width + gid.x] += x[size_t(gid.y) * width + gid.x];
}

// ---------------------------------------------------------------------------
// Glue for the batched products, which read FP16. Every value they read has
// been rounded to FP8 times a power of two, which FP16 holds unless the value
// is too small for its range. That, and sums added up in another order, is
// why these products do not give the bits of the per-row ones.
// ---------------------------------------------------------------------------
kernel void ds_to_half(
    device const float* source [[buffer(0)]],
    device half* target [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    target[i] = half(clamp(source[i], -65504.0f, 65504.0f));
}

// [rows][groups][width] to [groups][rows][width].
kernel void ds_split_groups_half(
    device const float* source [[buffer(0)]],
    device half* target [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant uint& groups [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
    target[(size_t(gid.y) * rows + gid.z) * width + gid.x] =
        half(clamp(source[(size_t(gid.z) * groups + gid.y) * width + gid.x], -65504.0f, 65504.0f));
}

// And back.
kernel void ds_merge_groups(
    device const float* source [[buffer(0)]],
    device float* target [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant uint& groups [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
    target[(size_t(gid.z) * groups + gid.y) * width + gid.x] =
        source[(size_t(gid.y) * rows + gid.z) * width + gid.x];
}

// ---------------------------------------------------------------------------
// The same kernels for a block of rows, bit for bit. The model rounds
// activations between its products, so sums added up in another order can end
// in other logits. Each output here goes through the operations of its kernel
// above, in the same SIMD lanes and the same order. What is shared is the
// loads: many heads or rows read the same keys, values and weights, which the
// kernels above fetch again for each of them.
// ---------------------------------------------------------------------------

// 4 outputs of 8 rows to a threadgroup of one SIMD group. A lane takes `Run`
// consecutive columns at a time.
template <typename W, uint Run>
static inline void ds_dense_block(device const W* weights, device const float* x, device float* y, uint columns,
                                  uint out_rows, uint rows, uint stride, uint2 tg, uint lane) {
    const uint first_out = tg.x * 4u, first_row = tg.y * 8u;
    // [output][rows 0 to 3, rows 4 to 7]
    float4 acc[4][2];
    for (uint r = 0u; r < 4u; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; }
    for (uint i = lane * Run; i < columns; i += 32u * Run) {
        for (uint j = 0u; j < Run && i + j < columns; ++j) {
            float4 values[2];
            // Past the last row or output, the last one again; not stored.
            for (uint n = 0u; n < 8u; ++n)
                values[n / 4u][n % 4u] = x[size_t(min(first_row + n, rows - 1u)) * columns + i + j];
            for (uint r = 0u; r < 4u; ++r) {
                const float weight = float(weights[size_t(min(first_out + r, out_rows - 1u)) * columns + i + j]);
                acc[r][0] = fma(float4(weight), values[0], acc[r][0]);
                acc[r][1] = fma(float4(weight), values[1], acc[r][1]);
            }
        }
    }
    for (uint r = 0u; r < 4u; ++r) {
        for (uint g = 0u; g < 2u; ++g) {
            const float4 total = simd_sum(acc[r][g]);
            if (lane != 0u || first_out + r >= out_rows) continue;
            for (uint n = 0u; n < 4u; ++n) {
                const uint row = first_row + g * 4u + n;
                if (row < rows) y[size_t(row) * stride + first_out + r] = total[n];
            }
        }
    }
}

kernel void ds_bf16_block(
    device const bfloat* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& columns [[buffer(3)]],
    constant uint& out_rows [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    ds_dense_block<bfloat, 4u>(weights, x, y, columns, out_rows, rows, out_rows, tg, lane);
}

// All that ds_hc_project writes but the mean squares.
kernel void ds_hc_project_block(
    device const float* stream [[buffer(0)]],
    device const float* fn [[buffer(1)]],
    device float* mixes [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& outputs [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    ds_dense_block<float, 1u>(fn, stream, mixes, width, outputs, rows, outputs + 1u, tg, lane);
}

// The mean squares.
kernel void ds_hc_square(
    device const float* stream [[buffer(0)]],
    device float* mixes [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant uint& outputs [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    device const float* v = stream + size_t(tg.x) * width;
    float acc = 0.0f;
    for (uint i = lane; i < width; i += 32u) acc = fma(v[i], v[i], acc);
    acc = simd_sum(acc) / float(width);
    if (lane == 0u) mixes[size_t(tg.x) * (outputs + 1u) + outputs] = acc;
}

// ds_index_scores, 4 positions a thread. `heads` is a multiple of 4.
kernel void ds_index_scores_block(
    device const float* q [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const half* keys [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& count [[buffer(6)]],
    constant uint& first_position [[buffer(7)]],
    constant uint& ratio [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint first = gid.x * 4u, row = gid.y;
    const uint reachable = min(count, (first_position + row + 1u) / ratio);
    float4 total = 0.0f;
    if (first < reachable) {
        device const float* query = q + size_t(row) * heads * dim;
        for (uint h = 0u; h < heads; h += 4u) {
            float4 acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint i = 0u; i < dim; ++i) {
                float4 key;
                for (uint n = 0u; n < 4u; ++n) key[n] = float(keys[size_t(min(first + n, reachable - 1u)) * dim + i]);
                for (uint k = 0u; k < 4u; ++k) acc[k] = fma(float4(query[size_t(h + k) * dim + i]), key, acc[k]);
            }
            for (uint k = 0u; k < 4u; ++k)
                total = fma(max(acc[k], 0.0f), float4(weights[size_t(row) * heads + h + k]), total);
        }
    }
    for (uint n = 0u; n < 4u && first + n < count; ++n)
        scores[size_t(row) * count + first + n] = first + n < reachable ? total[n] * scale : -INFINITY;
}

static inline device const half* ds_slot_row(device const half* ring, device const half* compressed,
                                             uint source, uint capacity, uint width) {
    return source < capacity ? ring + size_t(source) * width : compressed + size_t(source - capacity) * width;
}

// ds_attention_scores, 32 slots of one row a threadgroup. All heads read the
// row's keys, so the threadgroup stages them, 32 columns at a time, with the
// queries; a thread computes 4 heads by 8 slots. `heads` threads, a multiple
// of 4 up to 64; `head_dim` is a multiple of 32.
constant constexpr uint kDSStage = 32;

kernel void ds_attention_scores_block(
    device const float* q [[buffer(0)]],
    device const half* ring [[buffer(1)]],
    device const half* compressed [[buffer(2)]],
    device const int* slot_rows [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& heads [[buffer(6)]],
    constant uint& slots [[buffer(7)]],
    constant uint& capacity [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 queries[64u * kDSStage / 4u];
    threadgroup float4 keys[kDSStage * kDSStage / 4u];
    constexpr uint step = kDSStage / 4u;
    const uint first = tg.x * kDSStage, row = tg.y;
    const uint head = tid / 4u * 4u, slot = tid % 4u * 8u;
    device const int* sources = slot_rows + size_t(row) * slots + first;
    device const float* query = q + size_t(row) * heads * head_dim;
    float acc[4][8];
    for (uint h = 0u; h < 4u; ++h)
        for (uint n = 0u; n < 8u; ++n) acc[h][n] = 0.0f;
    for (uint base = 0u; base < head_dim; base += kDSStage) {
        for (uint i = tid; i < heads * step; i += heads)
            queries[i] = *(device const packed_float4*)(query + size_t(i / step) * head_dim + base + i % step * 4u);
        for (uint i = tid; i < kDSStage * step; i += heads) {
            const int source = first + i / step < slots ? sources[i / step] : -1;
            keys[i] = source < 0 ? float4(0.0f) : float4(half4(*(device const packed_half4*)(
                ds_slot_row(ring, compressed, uint(source), capacity, head_dim) + base + i % step * 4u)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < step; ++i) {
            const float4 a = queries[head * step + i], b = queries[(head + 1u) * step + i];
            const float4 c = queries[(head + 2u) * step + i], d = queries[(head + 3u) * step + i];
            for (uint n = 0u; n < 8u; ++n) {
                const float4 key = keys[(slot + n) * step + i];
                acc[0][n] += dot(a, key);
                acc[1][n] += dot(b, key);
                acc[2][n] += dot(c, key);
                acc[3][n] += dot(d, key);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint h = 0u; h < 4u; ++h)
        for (uint n = 0u; n < 8u && first + slot + n < slots; ++n)
            scores[(size_t(row) * heads + head + h) * slots + first + slot + n] =
                sources[slot + n] < 0 ? -INFINITY : acc[h][n] * scale;
}

// The first half of ds_attention_mix: probabilities, and what they add up to.
kernel void ds_attention_softmax(
    device float* scores [[buffer(0)]],
    device const int* slot_rows [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device float* totals [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& slots [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[kDSRowSimdGroups];
    const uint head = tg.x, row = tg.y;
    device float* s = scores + (size_t(row) * heads + head) * slots;
    const float sink = sinks[head];

    float peak = -INFINITY;
    for (uint i = tid; i < slots; i += kDSRowThreads) peak = max(peak, s[i]);
    peak = simd_max(peak);
    if (lane == 0u) partial[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = sink;
    for (uint i = 0u; i < kDSRowSimdGroups; ++i) peak = max(peak, partial[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const int* rows = slot_rows + size_t(row) * slots;
    float total = 0.0f;
    for (uint i = tid; i < slots; i += kDSRowThreads) {
        const float p = rows[i] < 0 ? 0.0f : exp(s[i] - peak);
        s[i] = p;
        total += p;
    }
    total = simd_sum(total);
    if (lane == 0u) partial[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    total = exp(sink - peak);
    for (uint i = 0u; i < kDSRowSimdGroups; ++i) total += partial[i];
    totals[size_t(row) * heads + head] = total;
}

// The second half, 8 heads and 8 columns a thread. `heads` and `head_dim` are
// multiples of 8.
kernel void ds_attention_mix_block(
    device const float* scores [[buffer(0)]],
    device const half* ring [[buffer(1)]],
    device const half* compressed [[buffer(2)]],
    device const int* slot_rows [[buffer(3)]],
    device const float* totals [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& heads [[buffer(7)]],
    constant uint& slots [[buffer(8)]],
    constant uint& capacity [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]) {
    const uint first = gid.x * 8u, head = gid.y * 8u, row = gid.z;
    device const int* rows = slot_rows + size_t(row) * slots;
    device const float* p = scores + (size_t(row) * heads + head) * slots;
    float4 low[8], high[8];
    for (uint h = 0u; h < 8u; ++h) { low[h] = 0.0f; high[h] = 0.0f; }
    for (uint i = 0u; i < slots; ++i) {
        const int source = rows[i];
        if (source < 0) continue;
        device const packed_half4* v = (device const packed_half4*)(
            ds_slot_row(ring, compressed, uint(source), capacity, head_dim) + first);
        const float4 a = float4(half4(v[0])), b = float4(half4(v[1]));
        for (uint h = 0u; h < 8u; ++h) {
            const float weight = p[size_t(h) * slots + i];
            low[h] = fma(float4(weight), a, low[h]);
            high[h] = fma(float4(weight), b, high[h]);
        }
    }
    for (uint h = 0u; h < 8u; ++h) {
        const size_t at = size_t(row) * heads + head + h;
        const float total = totals[at];
        for (uint c = 0u; c < 4u; ++c) {
            out[at * head_dim + first + c] = low[h][c] / total;
            out[at * head_dim + first + 4u + c] = high[h][c] / total;
        }
    }
}
