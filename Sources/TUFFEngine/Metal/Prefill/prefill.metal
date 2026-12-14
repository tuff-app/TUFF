#include <metal_stdlib>
using namespace metal;

#if defined(__HAVE_TENSOR__)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// The affine group size lives in quant_group.metal, which the shared
// library compiles first.
constant constexpr uint kPrefillRmsMaxSimdGroups = 8;
constant constexpr uint kPrefillHCCombineGroups = 4;
constant constexpr uint kPrefillPostMaxD = 4096;
// Qwen3.8 Flash Next routes ten of 512. The scores live in threadgroup
// memory — 512 floats is 2 KiB against a 32 KiB budget — and the expert loop
// is already strided, so only the array bound had to move.
constant constexpr uint kPrefillRouterMaxExperts = 512;
constant constexpr uint kPrefillRouterMaxTopK = 64;
constant constexpr uint kPrefillAttentionMaxSimdGroups = 16;
constant constexpr uint kPrefillMaxTileExperts = 16;
constant constexpr float kPrefillGeluSqrt2OverPi = 0.7978845608028654f;
constant constexpr float kPrefillGeluCubicCoeff = 0.044715f;
constant uint FC_PREFILL_KV_RING_CAP [[function_constant(76)]];
// Unset/false = gelu_pytorch_tanh (Gemma), true = silu (Qwen 3.6 SwiGLU).
constant bool FC_PREFILL_ACT_SILU [[function_constant(77)]];
constant bool FC_PREFILL_HC_VEC4 [[function_constant(78)]];
constant uint FC_PREFILL_EXPERT_BITS [[function_constant(39)]];

static inline bool prefill_hc_vec4_enabled() {
    return !is_function_constant_defined(FC_PREFILL_HC_VEC4) || FC_PREFILL_HC_VEC4;
}

static inline float prefill_gelu_pytorch_tanh(float x) {
    const float x3 = x * x * x;
    float inner = kPrefillGeluSqrt2OverPi * (x + kPrefillGeluCubicCoeff * x3);
    inner = clamp(inner, -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

static inline float prefill_hidden_activation(float x) {
    if (is_function_constant_defined(FC_PREFILL_ACT_SILU) &&
        FC_PREFILL_ACT_SILU) {
        return x / (1.0f + exp(-x));
    }
    return prefill_gelu_pytorch_tanh(x);
}
kernel void prefill_embed_lookup_int4_block(
    device const uint8_t* table     [[buffer(0)]],
    device const bfloat*  scales    [[buffer(1)]],
    device const bfloat*  biases    [[buffer(2)]],
    device const uint*    tokens    [[buffer(3)]],
    device half*          out       [[buffer(4)]],
    constant uint&        T         [[buffer(5)]],
    constant uint&        D         [[buffer(6)]],
    constant float&       out_scale [[buffer(7)]],
    // Rows are `D` apart on an ordinary residual and `streams * D` apart on a
    // hyper-connection one, where each token's streams sit side by side.
    constant uint&        out_stride [[buffer(8)]],
    uint2                 gid       [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (t >= T || d >= D) return;

    const uint token = tokens[t];
    const uint groups_per_row = D / quant_group_size();
    device const uint8_t* row_q = table  + token * (D / 2u);
    device const bfloat*  row_s = scales + token * groups_per_row;
    device const bfloat*  row_b = biases + token * groups_per_row;

    const uint8_t byte = row_q[d >> 1];
    const uint q = (d & 1u) == 0u ? uint(byte & 0x0Fu) : uint(byte >> 4);
    const float s = float(row_s[d / quant_group_size()]);
    const float b = float(row_b[d / quant_group_size()]);
    out[t * out_stride + d] = half((float(q) * s + b) * out_scale);
}

static inline float prefill_rms_block_inv(
    device const half* x,
    uint D,
    float eps,
    uint lid,
    uint lsize,
    uint simd_lane_id,
    uint simd_group_id,
    uint simdgroups,
    threadgroup float* partial
) {
    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        float v = float(x[i]);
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
            partial[0] = rsqrt(v / float(D) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_bf16w_block(
    device const half*   x       [[buffer(0)]],
    device const bfloat* weight  [[buffer(1)]],
    device half*         out     [[buffer(2)]],
    constant uint&       T       [[buffer(3)]],
    constant uint&       D       [[buffer(4)]],
    constant float&      eps     [[buffer(5)]],
    uint                 row     [[threadgroup_position_in_grid]],
    uint                 lid     [[thread_position_in_threadgroup]],
    uint                 lsize   [[threads_per_threadgroup]],
    uint                 lane    [[thread_index_in_simdgroup]],
    uint                 sg      [[simdgroup_index_in_threadgroup]],
    uint                 sgs     [[simdgroups_per_threadgroup]]
) {
    if (row >= T) return;
    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    device const half* xr = x + row * D;
    device half* yr = out + row * D;
    const float inv = prefill_rms_block_inv(xr, D, eps, lid, lsize, lane, sg, sgs, partial);

    for (uint i = lid; i < D; i += lsize) {
        yr[i] = half(float(xr[i]) * inv * float(weight[i]));
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_bf16w_perhead_block(
    device const half*   x                   [[buffer(0)]],
    device const bfloat* weight              [[buffer(1)]],
    device half*         out                 [[buffer(2)]],
    constant uint&       T                   [[buffer(3)]],
    constant uint&       head_dim            [[buffer(4)]],
    constant uint&       num_heads           [[buffer(5)]],
    constant uint&       token_stride_elems  [[buffer(6)]],
    constant float&      eps                 [[buffer(7)]],
    uint3                tg                  [[threadgroup_position_in_grid]],
    uint3                lid3                [[thread_position_in_threadgroup]],
    uint3                lsize3              [[threads_per_threadgroup]],
    uint                 lane                [[thread_index_in_simdgroup]],
    uint                 sg                  [[simdgroup_index_in_threadgroup]],
    uint                 sgs                 [[simdgroups_per_threadgroup]]
) {
    const uint h = tg.x;
    const uint t = tg.y;
    const uint lid = lid3.x;
    const uint lsize = lsize3.x;
    if (t >= T || h >= num_heads) return;

    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    device const half* xh = x + t * token_stride_elems + h * head_dim;
    device half* yh = out + t * token_stride_elems + h * head_dim;
    const float inv = prefill_rms_block_inv(xh, head_dim, eps, lid, lsize, lane, sg, sgs, partial);

    for (uint i = lid; i < head_dim; i += lsize) {
        yh[i] = half(float(xh[i]) * inv * float(weight[i]));
    }
}

// The same per-head norm with weights centered at zero: Qwen4-Exp stores `w`
// and applies `1 + w`, where Qwen 3.6 applies `w`.
[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_bf16w_perhead_centered_block(
    device const half*   x                   [[buffer(0)]],
    device const bfloat* weight              [[buffer(1)]],
    device half*         out                 [[buffer(2)]],
    constant uint&       T                   [[buffer(3)]],
    constant uint&       head_dim            [[buffer(4)]],
    constant uint&       num_heads           [[buffer(5)]],
    constant uint&       token_stride_elems  [[buffer(6)]],
    constant float&      eps                 [[buffer(7)]],
    uint3                tg                  [[threadgroup_position_in_grid]],
    uint3                lid3                [[thread_position_in_threadgroup]],
    uint3                lsize3              [[threads_per_threadgroup]],
    uint                 lane                [[thread_index_in_simdgroup]],
    uint                 sg                  [[simdgroup_index_in_threadgroup]],
    uint                 sgs                 [[simdgroups_per_threadgroup]]
) {
    const uint h = tg.x;
    const uint t = tg.y;
    const uint lid = lid3.x;
    const uint lsize = lsize3.x;
    if (t >= T || h >= num_heads) return;

    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    device const half* xh = x + t * token_stride_elems + h * head_dim;
    device half* yh = out + t * token_stride_elems + h * head_dim;
    const float inv = prefill_rms_block_inv(xh, head_dim, eps, lid, lsize, lane, sg, sgs, partial);

    for (uint i = lid; i < head_dim; i += lsize) {
        yh[i] = half(float(xh[i]) * inv * (1.0f + float(weight[i])));
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_no_scale_perhead_block(
    device const half*   x                   [[buffer(0)]],
    device half*         out                 [[buffer(1)]],
    constant uint&       T                   [[buffer(2)]],
    constant uint&       head_dim            [[buffer(3)]],
    constant uint&       num_heads           [[buffer(4)]],
    constant uint&       token_stride_elems  [[buffer(5)]],
    constant float&      eps                 [[buffer(6)]],
    uint3                tg                  [[threadgroup_position_in_grid]],
    uint3                lid3                [[thread_position_in_threadgroup]],
    uint3                lsize3              [[threads_per_threadgroup]],
    uint                 lane                [[thread_index_in_simdgroup]],
    uint                 sg                  [[simdgroup_index_in_threadgroup]],
    uint                 sgs                 [[simdgroups_per_threadgroup]]
) {
    const uint h = tg.x;
    const uint t = tg.y;
    const uint lid = lid3.x;
    const uint lsize = lsize3.x;
    if (t >= T || h >= num_heads) return;

    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    device const half* xh = x + t * token_stride_elems + h * head_dim;
    device half* yh = out + t * token_stride_elems + h * head_dim;
    const float inv = prefill_rms_block_inv(xh, head_dim, eps, lid, lsize, lane, sg, sgs, partial);

    for (uint i = lid; i < head_dim; i += lsize) {
        yh[i] = half(float(xh[i]) * inv);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_post_attn_setup_block(
    device       half*   hidden                [[buffer(0)]],
    device const half*   attn                  [[buffer(1)]],
    device       half*   dense_x               [[buffer(2)]],
    device       half*   routed_x              [[buffer(3)]],
    device       half*   router_x              [[buffer(4)]],
    device const bfloat* w_post_attn           [[buffer(5)]],
    device const bfloat* w_pre_ffn             [[buffer(6)]],
    device const bfloat* w_pre_ffn2            [[buffer(7)]],
    constant uint&       T                     [[buffer(8)]],
    constant uint&       D                     [[buffer(9)]],
    constant uint&       hidden_stride_elems   [[buffer(10)]],
    constant uint&       attn_stride_elems     [[buffer(11)]],
    constant uint&       dense_stride_elems    [[buffer(12)]],
    constant uint&       routed_stride_elems   [[buffer(13)]],
    constant uint&       router_stride_elems   [[buffer(14)]],
    constant float&      rms_eps               [[buffer(15)]],
    uint                 row                   [[threadgroup_position_in_grid]],
    uint                 lid                   [[thread_position_in_threadgroup]],
    uint                 lsize                 [[threads_per_threadgroup]],
    uint                 lane                  [[thread_index_in_simdgroup]],
    uint                 sg                    [[simdgroup_index_in_threadgroup]],
    uint                 sgs                   [[simdgroups_per_threadgroup]]
) {
    if (row >= T || D > kPrefillPostMaxD) return;

    threadgroup half attn_norm_tg[kPrefillPostMaxD];
    threadgroup half hidden_tg[kPrefillPostMaxD];
    threadgroup float partial[kPrefillRmsMaxSimdGroups];

    device half* hidden_row = hidden + row * hidden_stride_elems;
    device const half* attn_row = attn + row * attn_stride_elems;
    device half* dense_row = dense_x + row * dense_stride_elems;
    device half* routed_row = routed_x + row * routed_stride_elems;
    device half* router_row = router_x + row * router_stride_elems;

    const float attn_inv = prefill_rms_block_inv(attn_row, D, rms_eps,
                                                 lid, lsize, lane, sg, sgs,
                                                 partial);
    for (uint i = lid; i < D; i += lsize) {
        attn_norm_tg[i] = half(float(attn_row[i]) * attn_inv * float(w_post_attn[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        half h = half(float(hidden_row[i]) + float(attn_norm_tg[i]));
        hidden_tg[i] = h;
        hidden_row[i] = h;
        float hf = float(h);
        acc = fma(hf, hf, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        partial[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float sum = (lane < sgs) ? partial[lane] : 0.0f;
        sum = simd_sum(sum);
        if (lane == 0) {
            partial[0] = rsqrt(sum / float(D) + rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float hidden_inv = partial[0];
    for (uint i = lid; i < D; i += lsize) {
        const float h = float(hidden_tg[i]) * hidden_inv;
        dense_row[i] = half(h * float(w_pre_ffn[i]));
        routed_row[i] = half(h * float(w_pre_ffn2[i]));
        router_row[i] = half(h);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_layer_tail_block(
    device const half*   h2                    [[buffer(0)]],
    device const half*   h1                    [[buffer(1)]],
    device       half*   hidden                [[buffer(2)]],
    device const bfloat* w_postffn2            [[buffer(3)]],
    device const bfloat* w_postffn             [[buffer(4)]],
    constant uint&       T                     [[buffer(5)]],
    constant uint&       D                     [[buffer(6)]],
    constant uint&       h2_stride_elems       [[buffer(7)]],
    constant uint&       h1_stride_elems       [[buffer(8)]],
    constant uint&       hidden_stride_elems   [[buffer(9)]],
    constant float&      rms_eps               [[buffer(10)]],
    constant float&      layer_scalar          [[buffer(11)]],
    uint                 row                   [[threadgroup_position_in_grid]],
    uint                 lid                   [[thread_position_in_threadgroup]],
    uint                 lsize                 [[threads_per_threadgroup]],
    uint                 lane                  [[thread_index_in_simdgroup]],
    uint                 sg                    [[simdgroup_index_in_threadgroup]],
    uint                 sgs                   [[simdgroups_per_threadgroup]]
) {
    if (row >= T || D > kPrefillPostMaxD) return;

    threadgroup half tmp_tg[kPrefillPostMaxD];
    threadgroup half h12_tg[kPrefillPostMaxD];
    threadgroup float partial[kPrefillRmsMaxSimdGroups];

    device const half* h2_row = h2 + row * h2_stride_elems;
    device const half* h1_row = h1 + row * h1_stride_elems;
    device half* hidden_row = hidden + row * hidden_stride_elems;

    const float inv_h2 = prefill_rms_block_inv(h2_row, D, rms_eps,
                                               lid, lsize, lane, sg, sgs,
                                               partial);
    for (uint i = lid; i < D; i += lsize) {
        tmp_tg[i] = half(float(h2_row[i]) * inv_h2 * float(w_postffn2[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < D; i += lsize) {
        h12_tg[i] = h1_row[i] + tmp_tg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        float v = float(h12_tg[i]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        partial[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float sum = (lane < sgs) ? partial[lane] : 0.0f;
        sum = simd_sum(sum);
        if (lane == 0) {
            partial[0] = rsqrt(sum / float(D) + rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_h12 = partial[0];
    for (uint i = lid; i < D; i += lsize) {
        tmp_tg[i] = half(float(h12_tg[i]) * inv_h12 * float(w_postffn[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < D; i += lsize) {
        hidden_row[i] = hidden_row[i] + tmp_tg[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    const half h_scale = half(layer_scalar);
    for (uint i = lid; i < D; i += lsize) {
        hidden_row[i] = hidden_row[i] * h_scale;
    }
}

struct PrefillTokenExpertPairMSL {
    uint token;
    uint expert;
    uint rank;
    uint weight_bits_and_reserved;
};

struct PrefillStreamedRoutedBlobsMSL {
    device const uint8_t* blob[kPrefillMaxTileExperts];
};

struct PrefillGroupedRoutedMoEStreamedParamsMSL {
    uint pair_start;
    uint pair_count;
    uint D;
    uint F;
    uint top_k;
    uint hidden_stride_elements;
    uint live_expert_count;
    uint local_expert_0;
    uint local_expert_1;
    uint local_expert_2;
    uint local_expert_3;
    uint local_expert_4;
    uint local_expert_5;
    uint local_expert_6;
    uint local_expert_7;
    uint local_expert_8;
    uint local_expert_9;
    uint local_expert_10;
    uint local_expert_11;
    uint local_expert_12;
    uint local_expert_13;
    uint local_expert_14;
    uint local_expert_15;
    uint gate_W_off;
    uint gate_s_off;
    uint gate_b_off;
    uint up_W_off;
    uint up_s_off;
    uint up_b_off;
    uint down_W_off;
    uint down_s_off;
    uint down_b_off;
};

static inline uint prefill_streamed_local_expert_id(
    constant PrefillGroupedRoutedMoEStreamedParamsMSL& p,
    uint slot
) {
    switch (slot) {
        case 0: return p.local_expert_0;
        case 1: return p.local_expert_1;
        case 2: return p.local_expert_2;
        case 3: return p.local_expert_3;
        case 4: return p.local_expert_4;
        case 5: return p.local_expert_5;
        case 6: return p.local_expert_6;
        case 7: return p.local_expert_7;
        case 8: return p.local_expert_8;
        case 9: return p.local_expert_9;
        case 10: return p.local_expert_10;
        case 11: return p.local_expert_11;
        case 12: return p.local_expert_12;
        case 13: return p.local_expert_13;
        case 14: return p.local_expert_14;
        default: return p.local_expert_15;
    }
}

static inline float prefill_moe_int4_gemv_row_dev(
    device const uint8_t* W,
    device const bfloat* S,
    device const bfloat* B,
    device const half* x,
    uint row,
    uint N
) {
    const uint groups = N / quant_group_size();
    if (is_function_constant_defined(FC_PREFILL_EXPERT_BITS) && FC_PREFILL_EXPERT_BITS != 4u) {
        const uint bits = FC_PREFILL_EXPERT_BITS;
        device const uint8_t* codes = W + row * (N * bits / 8u);
        float acc = 0.0f;
        for (uint g = 0; g < groups; ++g) {
            float dot = 0.0f, sum = 0.0f;
            for (uint k = g * quant_group_size(); k < (g + 1u) * quant_group_size(); ++k) {
                const float v = float(x[k]);
                dot = fma(float(affine_code(codes, k, bits)), v, dot);
                sum += v;
            }
            acc = fma(float(S[row * groups + g]), dot, acc);
            acc = fma(float(B[row * groups + g]), sum, acc);
        }
        return acc;
    }
    const uint row_bytes = N / 2u;
    device const uint8_t* W_row = W + row * row_bytes;
    device const bfloat* s_row = S + row * groups;
    device const bfloat* b_row = B + row * groups;

    float acc = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const float scale = float(s_row[g]);
        const float bias = float(b_row[g]);
        device const uint8_t* Wg = W_row + g * (quant_group_size() / 2u);
        device const half* xg = x + g * quant_group_size();
        float dot_qx = 0.0f;
        float sum_x = 0.0f;
        for (uint k = 0; k < quant_group_size() / 2u; ++k) {
            const uint8_t packed = Wg[k];
            const float x0 = float(xg[2u * k]);
            const float x1 = float(xg[2u * k + 1u]);
            dot_qx = fma(float(uint(packed & 0x0Fu)), x0, dot_qx);
            dot_qx = fma(float(uint(packed >> 4)), x1, dot_qx);
            sum_x += x0 + x1;
        }
        acc = fma(scale, dot_qx, acc);
        acc = fma(bias, sum_x, acc);
    }
    return acc;
}

static inline float prefill_moe_int4_gemv_row_tg(
    device const uint8_t* W,
    device const bfloat* S,
    device const bfloat* B,
    threadgroup const half* x,
    uint row,
    uint N
) {
    const uint groups = N / quant_group_size();
    const uint row_bytes = N / 2u;
    device const uint8_t* W_row = W + row * row_bytes;
    device const bfloat* s_row = S + row * groups;
    device const bfloat* b_row = B + row * groups;

    float acc = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const float scale = float(s_row[g]);
        const float bias = float(b_row[g]);
        device const uint8_t* Wg = W_row + g * (quant_group_size() / 2u);
        threadgroup const half* xg = x + g * quant_group_size();
        float dot_qx = 0.0f;
        float sum_x = 0.0f;
        for (uint k = 0; k < quant_group_size() / 2u; ++k) {
            const uint8_t packed = Wg[k];
            const float x0 = float(xg[2u * k]);
            const float x1 = float(xg[2u * k + 1u]);
            dot_qx = fma(float(uint(packed & 0x0Fu)), x0, dot_qx);
            dot_qx = fma(float(uint(packed >> 4)), x1, dot_qx);
            sum_x += x0 + x1;
        }
        acc = fma(scale, dot_qx, acc);
        acc = fma(bias, sum_x, acc);
    }
    return acc;
}

kernel void prefill_router_gemma4_block(
    device const uint8_t* W                [[buffer(0)]],
    device const bfloat*  scales           [[buffer(1)]],
    device const bfloat*  biases           [[buffer(2)]],
    device const half*    hidden           [[buffer(3)]],
    device const bfloat*  effective_scale  [[buffer(4)]],
    device const bfloat*  per_expert_scale [[buffer(5)]],
    device uint*          out_indices      [[buffer(6)]],
    device half*          out_weights      [[buffer(7)]],
    constant uint&        T                [[buffer(8)]],
    constant uint&        num_experts      [[buffer(9)]],
    constant uint&        D                [[buffer(10)]],
    constant uint&        top_k            [[buffer(11)]],
    constant uint&        hidden_stride    [[buffer(12)]],
    uint                  row              [[threadgroup_position_in_grid]],
    uint                  tid              [[thread_position_in_threadgroup]],
    uint                  tg_size          [[threads_per_threadgroup]]
) {
    if (row >= T) return;
    threadgroup float scores[kPrefillRouterMaxExperts];
    const uint NE = min(num_experts, kPrefillRouterMaxExperts);
    const uint KK = min(top_k, kPrefillRouterMaxTopK);
    device const half* row_hidden = hidden + row * hidden_stride;

    for (uint e = tid; e < NE; e += tg_size) {
        const uint n_groups = D / quant_group_size();
        device const uint8_t* W_row = W + e * D;
        device const bfloat* s_row = scales + e * n_groups;
        device const bfloat* b_row = biases + e * n_groups;

        float acc = 0.0f;
        for (uint g = 0; g < n_groups; ++g) {
            float s = float(s_row[g]);
            float b = float(b_row[g]);
            device const uint8_t* Wg = W_row + g * quant_group_size();
            device const half* xg = row_hidden + g * quant_group_size();
            device const bfloat* eg = effective_scale + g * quant_group_size();
            float dot_qx = 0.0f;
            float sum_x = 0.0f;
            for (uint k = 0; k < quant_group_size(); ++k) {
                float q = float(uint(Wg[k]));
                float xv = float(xg[k]) * float(eg[k]);
                dot_qx = fma(q, xv, dot_qx);
                sum_x += xv;
            }
            acc = fma(s, dot_qx, acc);
            acc = fma(b, sum_x, acc);
        }
        scores[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint top_idx[kPrefillRouterMaxTopK];
        float top_score[kPrefillRouterMaxTopK];
        for (uint i = 0; i < kPrefillRouterMaxTopK; ++i) {
            top_idx[i] = 0u;
            top_score[i] = -INFINITY;
        }

        for (uint e = 0; e < NE; ++e) {
            float s = scores[e];
            if (KK > 0 && s <= top_score[KK - 1]) continue;
            uint pos = KK;
            for (uint i = 0; i < KK; ++i) {
                if (s > top_score[i] || (s == top_score[i] && e < top_idx[i])) {
                    pos = i;
                    break;
                }
            }
            if (pos >= KK) continue;
            for (uint i = KK - 1; i > pos; --i) {
                top_idx[i] = top_idx[i - 1];
                top_score[i] = top_score[i - 1];
            }
            top_idx[pos] = e;
            top_score[pos] = s;
        }

        float max_s = top_score[0];
        float sum_exp = 0.0f;
        float exps[kPrefillRouterMaxTopK];
        for (uint i = 0; i < KK; ++i) {
            float e = fast::exp(top_score[i] - max_s);
            exps[i] = e;
            sum_exp += e;
        }
        for (uint i = 0; i < KK; ++i) {
            const uint expert_idx = top_idx[i];
            const float w = exps[i] / sum_exp;
            const float gain = float(per_expert_scale[expert_idx]);
            out_indices[row * top_k + i] = expert_idx;
            out_weights[row * top_k + i] = half(w * gain);
        }
    }
}

// 16 tokens x 16 experts per threadgroup (256 threads).
// Stages one quantization group (G <= 64) of pre-scaled FP32 hidden values and
// INT8 router weights in threadgroup memory, then executes the exact sequential
// k = 0..G-1 FMA chain and group accumulation as `prefill_router_gemma4_block`.
// Produces bit-for-bit identical FP32 logits while cutting router weight DRAM
// traffic by 16x and coalescing every read.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void prefill_router_gemma4_logits_tiled(
    device const uint8_t* W                [[buffer(0)]],
    device const bfloat*  scales           [[buffer(1)]],
    device const bfloat*  biases           [[buffer(2)]],
    device const half*    hidden           [[buffer(3)]],
    device const bfloat*  effective_scale  [[buffer(4)]],
    device float*         out_logits       [[buffer(5)]],
    constant uint&        T                [[buffer(6)]],
    constant uint&        num_experts      [[buffer(7)]],
    constant uint&        D                [[buffer(8)]],
    constant uint&        hidden_stride    [[buffer(9)]],
    uint2                 tg               [[threadgroup_position_in_grid]],
    uint2                 lid              [[thread_position_in_threadgroup]]
) {
    constexpr uint kTileT = 16u;
    constexpr uint kTileE = 16u;
    // Padded inner strides avoid 16-way threadgroup memory bank conflicts.
    threadgroup float   tg_x[kTileT][65];
    threadgroup uint8_t tg_w[kTileE][68];

    const uint tx = lid.x; // 0..<16 (expert offset)
    const uint ty = lid.y; // 0..<16 (token offset)
    const uint linear = ty * kTileE + tx; // 0..<256
    const uint exp0 = tg.x * kTileE;
    const uint row0 = tg.y * kTileT;
    const uint e = exp0 + tx;
    const uint row = row0 + ty;
    const uint NE = min(num_experts, kPrefillRouterMaxExperts);
    const uint G = quant_group_size();
    const uint n_groups = D / G;
    const uint elems = kTileT * G;

    float acc = 0.0f;
    for (uint g = 0; g < n_groups; ++g) {
        const uint g_base = g * G;
        for (uint idx = linear; idx < elems; idx += 256u) {
            const uint r = idx / G;
            const uint c = idx - r * G;
            const uint gr = row0 + r;
            tg_x[r][c] = (gr < T)
                ? (float(hidden[gr * hidden_stride + g_base + c])
                   * float(effective_scale[g_base + c]))
                : 0.0f;
            const uint ge = exp0 + r;
            tg_w[r][c] = (ge < NE) ? W[ge * D + g_base + c] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < T && e < NE) {
            const float s = float(scales[e * n_groups + g]);
            const float b = float(biases[e * n_groups + g]);
            float dot_qx = 0.0f;
            float sum_x = 0.0f;
            for (uint k = 0; k < G; ++k) {
                const float q = float(uint(tg_w[tx][k]));
                const float xv = tg_x[ty][k];
                dot_qx = fma(q, xv, dot_qx);
                sum_x += xv;
            }
            acc = fma(s, dot_qx, acc);
            acc = fma(b, sum_x, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < T && e < NE) {
        out_logits[row * NE + e] = acc;
    }
}

// Parallel SIMD-per-token top-K + softmax over precomputed FP32 router logits.
// Matches `prefill_router_gemma4_block` bit for bit, including exact tie
// breaking (lower expert index wins) and non-finite / -INFINITY handling.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void prefill_router_topk_softmax_from_logits(
    device const float*   logits           [[buffer(0)]],
    device const bfloat*  per_expert_scale [[buffer(1)]],
    device uint*          out_indices      [[buffer(2)]],
    device half*          out_weights      [[buffer(3)]],
    constant uint&        T                [[buffer(4)]],
    constant uint&        num_experts      [[buffer(5)]],
    constant uint&        top_k            [[buffer(6)]],
    uint                  tg_idx           [[threadgroup_position_in_grid]],
    uint                  sg_idx           [[simdgroup_index_in_threadgroup]],
    uint                  lane             [[thread_index_in_simdgroup]]
) {
    const uint row = tg_idx * 8u + sg_idx;
    if (row >= T) return;
    const uint NE = min(num_experts, kPrefillRouterMaxExperts);
    const uint KK = min(top_k, kPrefillRouterMaxTopK);
    device const float* row_logits = logits + row * NE;

    float my_scores[16];
    const uint valid_slots = (lane < NE) ? (((NE - 1u - lane) >> 5u) + 1u) : 0u;
    for (uint j = 0; j < valid_slots; ++j) {
        my_scores[j] = row_logits[lane + (j << 5u)];
    }

    uint picked_mask = 0u;
    uint top_idx[kPrefillRouterMaxTopK];
    float top_score[kPrefillRouterMaxTopK];
    for (uint i = 0; i < KK; ++i) {
        float best_s = -INFINITY;
        uint best_e = 0xFFFFFFFFu;
        for (uint j = 0; j < valid_slots; ++j) {
            if ((picked_mask & (1u << j)) != 0u) continue;
            const float s = my_scores[j];
            const uint e = lane + (j << 5u);
            if (s > best_s || (s == best_s && s > -INFINITY && e < best_e)) {
                best_s = s;
                best_e = e;
            }
        }
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            const float os = simd_shuffle_xor(best_s, offset);
            const uint oe = simd_shuffle_xor(best_e, offset);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        if (best_e == 0xFFFFFFFFu) {
            top_idx[i] = 0u;
            top_score[i] = -INFINITY;
        } else {
            top_idx[i] = best_e;
            top_score[i] = best_s;
            if ((best_e & 31u) == lane) {
                picked_mask |= (1u << (best_e >> 5u));
            }
        }
    }

    if (lane == 0u) {
        float max_s = top_score[0];
        float sum_exp = 0.0f;
        float exps[kPrefillRouterMaxTopK];
        for (uint i = 0; i < KK; ++i) {
            float e = fast::exp(top_score[i] - max_s);
            exps[i] = e;
            sum_exp += e;
        }
        for (uint i = 0; i < KK; ++i) {
            const uint expert_idx = top_idx[i];
            const float w = exps[i] / sum_exp;
            const float gain = float(per_expert_scale[expert_idx]);
            out_indices[row * top_k + i] = expert_idx;
            out_weights[row * top_k + i] = half(w * gain);
        }
    }
}

kernel void prefill_router_minimax_block(
    device const uint8_t* W                [[buffer(0)]],
    device const bfloat*  scales           [[buffer(1)]],
    device const bfloat*  biases           [[buffer(2)]],
    device const half*    hidden           [[buffer(3)]],
    device const bfloat*  effective_scale  [[buffer(4)]],
    device const float*   correction_bias  [[buffer(5)]],
    device uint*          out_indices      [[buffer(6)]],
    device half*          out_weights      [[buffer(7)]],
    constant uint&        T                [[buffer(8)]],
    constant uint&        num_experts      [[buffer(9)]],
    constant uint&        D                [[buffer(10)]],
    constant uint&        top_k            [[buffer(11)]],
    constant uint&        hidden_stride    [[buffer(12)]],
    uint                  row              [[threadgroup_position_in_grid]],
    uint                  tid              [[thread_position_in_threadgroup]],
    uint                  tg_size          [[threads_per_threadgroup]]
) {
    if (row >= T) return;
    threadgroup float probabilities[kPrefillRouterMaxExperts];
    const uint NE = min(num_experts, kPrefillRouterMaxExperts);
    const uint KK = min(top_k, kPrefillRouterMaxTopK);
    device const half* row_hidden = hidden + row * hidden_stride;

    for (uint e = tid; e < NE; e += tg_size) {
        const uint n_groups = D / quant_group_size();
        device const uint8_t* W_row = W + e * D;
        device const bfloat* s_row = scales + e * n_groups;
        device const bfloat* b_row = biases + e * n_groups;
        float acc = 0.0f;
        for (uint g = 0; g < n_groups; ++g) {
            const float s = float(s_row[g]);
            const float b = float(b_row[g]);
            device const uint8_t* Wg = W_row + g * quant_group_size();
            device const half* xg = row_hidden + g * quant_group_size();
            device const bfloat* eg = effective_scale + g * quant_group_size();
            float dot_qx = 0.0f;
            float sum_x = 0.0f;
            for (uint k = 0; k < quant_group_size(); ++k) {
                const float q = float(uint(Wg[k]));
                const float xv = float(xg[k]) * float(eg[k]);
                dot_qx = fma(q, xv, dot_qx);
                sum_x += xv;
            }
            acc = fma(s, dot_qx, acc);
            acc = fma(b, sum_x, acc);
        }
        probabilities[e] = 1.0f / (1.0f + fast::exp(-acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint top_idx[kPrefillRouterMaxTopK];
        float top_score[kPrefillRouterMaxTopK];
        for (uint i = 0; i < kPrefillRouterMaxTopK; ++i) {
            top_idx[i] = 0u;
            top_score[i] = -INFINITY;
        }
        for (uint e = 0; e < NE; ++e) {
            const float score = probabilities[e] + correction_bias[e];
            if (KK > 0 && score <= top_score[KK - 1]) continue;
            uint pos = KK;
            for (uint i = 0; i < KK; ++i) {
                if (score > top_score[i] || (score == top_score[i] && e < top_idx[i])) {
                    pos = i;
                    break;
                }
            }
            if (pos >= KK) continue;
            for (uint i = KK - 1; i > pos; --i) {
                top_idx[i] = top_idx[i - 1];
                top_score[i] = top_score[i - 1];
            }
            top_idx[pos] = e;
            top_score[pos] = score;
        }
        float sum = 0.0f;
        for (uint i = 0; i < KK; ++i) sum += probabilities[top_idx[i]];
        for (uint i = 0; i < KK; ++i) {
            out_indices[row * top_k + i] = top_idx[i];
            out_weights[row * top_k + i] = half(probabilities[top_idx[i]] / sum);
        }
    }
}

kernel void prefill_moe_reduce_token_major(
    device const half* route_partials [[buffer(0)]],
    device const half* route_weights  [[buffer(1)]],
    device half*       h2             [[buffer(2)]],
    constant uint&     T              [[buffer(3)]],
    constant uint&     top_k          [[buffer(4)]],
    constant uint&     D              [[buffer(5)]],
    uint2              gid            [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (t >= T || d >= D) return;

    float acc = 0.0f;
    for (uint r = 0; r < top_k; ++r) {
        const uint partial_index = (t * top_k + r) * D + d;
        acc = fma(float(route_weights[t * top_k + r]),
                  float(route_partials[partial_index]),
                  acc);
    }
    h2[t * D + d] = half(acc);
}

kernel void prefill_grouped_routed_moe_batched_phase1(
    device const half*                                   hidden               [[buffer(0)]],
    device const PrefillTokenExpertPairMSL*              sorted_pairs         [[buffer(1)]],
    device half*                                         gate_up_act_scratch  [[buffer(7)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed               [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p                    [[buffer(10)]],
    uint2                                                gid                  [[thread_position_in_grid]]
) {
    const uint f = gid.x;
    const uint pair_local = gid.y;
    if (f >= p.F || pair_local >= p.pair_count) return;

    const PrefillTokenExpertPairMSL pair = sorted_pairs[p.pair_start + pair_local];
    uint local_slot = kPrefillMaxTileExperts;
    for (uint slot = 0; slot < p.live_expert_count; ++slot) {
        if (prefill_streamed_local_expert_id(p, slot) == pair.expert) {
            local_slot = slot;
            break;
        }
    }
    if (local_slot >= p.live_expert_count) return;

    device const uint8_t* expert = routed.blob[local_slot];
    device const half* x = hidden + pair.token * p.hidden_stride_elements;
    device const uint8_t* gate_W = expert + p.gate_W_off;
    device const bfloat* gate_s = reinterpret_cast<device const bfloat*>(expert + p.gate_s_off);
    device const bfloat* gate_b = reinterpret_cast<device const bfloat*>(expert + p.gate_b_off);
    device const uint8_t* up_W = expert + p.up_W_off;
    device const bfloat* up_s = reinterpret_cast<device const bfloat*>(expert + p.up_s_off);
    device const bfloat* up_b = reinterpret_cast<device const bfloat*>(expert + p.up_b_off);

    const float gate = prefill_moe_int4_gemv_row_dev(gate_W, gate_s, gate_b, x, f, p.D);
    const float up = prefill_moe_int4_gemv_row_dev(up_W, up_s, up_b, x, f, p.D);
    const uint row_elements = p.pair_count * p.F;
    const uint index = pair_local * p.F + f;
    gate_up_act_scratch[index] = half(gate);
    gate_up_act_scratch[row_elements + index] = half(up);
    gate_up_act_scratch[2u * row_elements + index] =
        half(prefill_hidden_activation(gate) * up);
}

kernel void prefill_grouped_routed_moe_batched_down(
    device const PrefillTokenExpertPairMSL*              sorted_pairs         [[buffer(1)]],
    device half*                                         route_partials       [[buffer(5)]],
    device const half*                                   gate_up_act_scratch  [[buffer(7)]],
    device half*                                         down_scratch         [[buffer(8)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed               [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p                    [[buffer(10)]],
    uint2                                                gid                  [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint pair_local = gid.y;
    if (d >= p.D || pair_local >= p.pair_count) return;

    const PrefillTokenExpertPairMSL pair = sorted_pairs[p.pair_start + pair_local];
    uint local_slot = kPrefillMaxTileExperts;
    for (uint slot = 0; slot < p.live_expert_count; ++slot) {
        if (prefill_streamed_local_expert_id(p, slot) == pair.expert) {
            local_slot = slot;
            break;
        }
    }
    if (local_slot >= p.live_expert_count) return;

    device const uint8_t* expert = routed.blob[local_slot];
    device const uint8_t* down_W = expert + p.down_W_off;
    device const bfloat* down_s = reinterpret_cast<device const bfloat*>(expert + p.down_s_off);
    device const bfloat* down_b = reinterpret_cast<device const bfloat*>(expert + p.down_b_off);
    device const half* act = gate_up_act_scratch + 2u * p.pair_count * p.F + pair_local * p.F;
    const half value = half(prefill_moe_int4_gemv_row_dev(down_W, down_s, down_b, act, d, p.F));
    down_scratch[pair_local * p.D + d] = value;
    route_partials[(pair.token * p.top_k + pair.rank) * p.D + d] = value;
}

// Batched routed experts. A tile's route pairs are sorted by expert, so the
// rows each expert reads are contiguous once gathered: the MPP projections run
// one [rows, K] x [N, K]^T matmul per expert instead of re-reading every
// expert weight row once per pair, and the scatter writes each pair's output
// to the same route_partials slot the per-pair kernels fill.
kernel void prefill_moe_gather_pair_rows(
    device const half*                      hidden       [[buffer(0)]],
    device const PrefillTokenExpertPairMSL* sorted_pairs [[buffer(1)]],
    device half*                            rows         [[buffer(2)]],
    constant uint&                          pair_start   [[buffer(3)]],
    constant uint&                          pair_count   [[buffer(4)]],
    constant uint&                          D            [[buffer(5)]],
    constant uint&                          hidden_stride [[buffer(6)]],
    uint2                                   gid          [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint row = gid.y;
    if (d >= D || row >= pair_count) return;
    const uint token = sorted_pairs[pair_start + row].token;
    rows[row * D + d] = hidden[token * hidden_stride + d];
}

kernel void prefill_moe_scatter_pair_rows(
    device const half*                      down         [[buffer(0)]],
    device const PrefillTokenExpertPairMSL* sorted_pairs [[buffer(1)]],
    device half*                            route_partials [[buffer(2)]],
    constant uint&                          pair_start   [[buffer(3)]],
    constant uint&                          pair_count   [[buffer(4)]],
    constant uint&                          D            [[buffer(5)]],
    constant uint&                          top_k        [[buffer(6)]],
    uint2                                   gid          [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint row = gid.y;
    if (d >= D || row >= pair_count) return;
    const PrefillTokenExpertPairMSL pair = sorted_pairs[pair_start + row];
    route_partials[(pair.token * top_k + pair.rank) * D + d] = down[row * D + d];
}
kernel void gptoss_prefill_scatter_float_pair_rows(
    device const float*                      down         [[buffer(0)]],
    device const PrefillTokenExpertPairMSL* sorted_pairs [[buffer(1)]],
    device float*                            route_partials [[buffer(2)]],
    constant uint&                          pair_start   [[buffer(3)]],
    constant uint&                          pair_count   [[buffer(4)]],
    constant uint&                          D            [[buffer(5)]],
    constant uint&                          top_k        [[buffer(6)]],
    uint2                                   gid          [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint row = gid.y;
    if (d >= D || row >= pair_count) return;
    const PrefillTokenExpertPairMSL pair = sorted_pairs[pair_start + row];
    route_partials[(pair.token * top_k + pair.rank) * D + d] = down[row * D + d];
}

kernel void prefill_dequant_int4_qmm_f16_block(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    X      [[buffer(3)]],
    device half*          Y      [[buffer(4)]],
    constant uint&        T      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    constant uint&        K      [[buffer(7)]],
    uint2                 tid    [[thread_position_in_threadgroup]],
    uint2                 tgid   [[threadgroup_position_in_grid]]
) {
    const uint n = tgid.x * 8u + tid.x;
    const uint t = tgid.y * 8u + tid.y;
    if (t >= T || n >= N) return;

    const uint groups = K / quant_group_size();
    const uint row_bytes = K / 2u;
    device const uint8_t* w_row = W + n * row_bytes;
    device const bfloat* s_row = scales + n * groups;
    device const bfloat* b_row = biases + n * groups;
    device const half* x_row = X + t * K;

    float acc = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const float scale = float(s_row[g]);
        const float bias = float(b_row[g]);
        const uint group_base = g * quant_group_size();
        for (uint kk = 0; kk < quant_group_size(); ++kk) {
            const uint k = group_base + kk;
            const uint8_t packed = w_row[k >> 1];
            const uint q = (k & 1u) == 0u ? uint(packed & 0x0Fu) : uint(packed >> 4);
            const float w = fma(float(q), scale, bias);
            acc = fma(w, float(x_row[k]), acc);
        }
    }
    Y[t * N + n] = half(acc);
}

static inline void prefill_rope_apply_neox_pair(
    device half* head_ptr,
    uint i,
    uint half_dim,
    uint freq_divisor,
    float position,
    float theta_base
) {
    const float exponent = -float(2u * i) / float(freq_divisor);
    const float freq = pow(theta_base, exponent);
    const float angle = position * freq;
    const float c = cos(angle);
    const float s = sin(angle);

    const uint i0 = i;
    const uint i1 = half_dim + i;
    const float x0 = float(head_ptr[i0]);
    const float x1 = float(head_ptr[i1]);
    head_ptr[i0] = half(x0 * c - x1 * s);
    head_ptr[i1] = half(x0 * s + x1 * c);
}

kernel void prefill_rope_default_neox_block(
    device half*   data                [[buffer(0)]],
    constant uint& start_position      [[buffer(1)]],
    constant uint& head_dim            [[buffer(2)]],
    constant uint& num_heads           [[buffer(3)]],
    constant uint& token_stride_elems  [[buffer(4)]],
    constant float& theta_base         [[buffer(5)]],
    uint3          gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_dim = head_dim / 2u;
    if (i >= half_dim) return;
    if (h >= num_heads) return;

    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_dim, head_dim,
                                 float(start_position + t), theta_base);
}

kernel void prefill_rope_proportional_neox_block(
    device half*   data                [[buffer(0)]],
    constant uint& start_position      [[buffer(1)]],
    constant uint& head_dim            [[buffer(2)]],
    constant uint& num_heads           [[buffer(3)]],
    constant uint& token_stride_elems  [[buffer(4)]],
    constant float& theta_base         [[buffer(5)]],
    constant uint& rotated_pairs       [[buffer(6)]],
    uint3          gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (i >= rotated_pairs) return;
    if (h >= num_heads) return;

    const uint half_dim = head_dim / 2u;
    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_dim, head_dim,
                                 float(start_position + t), theta_base);
}

// Qwen-style partial RoPE: rotation confined to the first `rotary_dim`
// elements per head, pairing (i, rotary_dim/2 + i), frequency divisor =
// rotary_dim; the remaining elements pass through untouched.
kernel void prefill_rope_neox_subdim_block(
    device half*   data                [[buffer(0)]],
    constant uint& start_position      [[buffer(1)]],
    constant uint& head_dim            [[buffer(2)]],
    constant uint& num_heads           [[buffer(3)]],
    constant uint& token_stride_elems  [[buffer(4)]],
    constant float& theta_base         [[buffer(5)]],
    constant uint& rotary_dim          [[buffer(6)]],
    uint3          gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_rotary = rotary_dim / 2u;
    if (i >= half_rotary) return;
    if (h >= num_heads) return;

    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_rotary, rotary_dim,
                                 float(start_position + t), theta_base);
}

// Qwen multimodal RoPE. Frequency slots remain in their normal order while
// temporal/height/width position axes are interleaved across those slots.
kernel void prefill_rope_mrope_neox_subdim_block(
    device half*   data                [[buffer(0)]],
    constant uint& head_dim            [[buffer(1)]],
    constant uint& num_heads           [[buffer(2)]],
    constant uint& token_stride_elems  [[buffer(3)]],
    constant float& theta_base         [[buffer(4)]],
    constant uint& rotary_dim          [[buffer(5)]],
    device const int* temporal_pos     [[buffer(6)]],
    device const int* height_pos       [[buffer(7)]],
    device const int* width_pos        [[buffer(8)]],
    uint3          gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_rotary = rotary_dim / 2u;
    if (i >= half_rotary || h >= num_heads) return;
    int position = temporal_pos[t];
    if ((i % 3u) == 1u && i < 33u) position = height_pos[t];
    if ((i % 3u) == 2u && i < 30u) position = width_pos[t];
    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_rotary, rotary_dim,
                                 float(position), theta_base);
}

struct PrefillAttentionParams {
    uint startPosition;
    uint queryCount;
    uint headDim;
    uint numQHeads;
    uint numKVHeads;
    uint kvValidCount;
    uint slidingWindow;
    uint kvTokenStrideElements;
    uint qTokenStrideElements;
    uint oTokenStrideElements;
    float scale;
    uint bidirectionalBlockStart;
    uint bidirectionalBlockEnd;
};

static inline uint prefill_attention_last_exclusive(
    constant PrefillAttentionParams& p,
    uint abs_q
) {
    const bool in_bidirectional_block =
        abs_q >= p.bidirectionalBlockStart &&
        abs_q < p.bidirectionalBlockEnd;
    return min(
        p.kvValidCount,
        in_bidirectional_block ? p.bidirectionalBlockEnd : abs_q + 1u);
}

static inline uint prefill_kv_slot(uint logical) {
    return (is_function_constant_defined(FC_PREFILL_KV_RING_CAP) &&
            FC_PREFILL_KV_RING_CAP != 0u)
        ? (logical % FC_PREFILL_KV_RING_CAP)
        : logical;
}

kernel void prefill_attention_params_smoke(
    constant PrefillAttentionParams& p [[buffer(0)]],
    device uint* out [[buffer(1)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= 13u) return;
    switch (id) {
    case 0u: out[id] = p.startPosition; break;
    case 1u: out[id] = p.queryCount; break;
    case 2u: out[id] = p.headDim; break;
    case 3u: out[id] = p.numQHeads; break;
    case 4u: out[id] = p.numKVHeads; break;
    case 5u: out[id] = p.kvValidCount; break;
    case 6u: out[id] = p.slidingWindow; break;
    case 7u: out[id] = p.kvTokenStrideElements; break;
    case 8u: out[id] = p.qTokenStrideElements; break;
    case 9u: out[id] = p.oTokenStrideElements; break;
    case 10u: out[id] = as_type<uint>(p.scale); break;
    case 11u: out[id] = p.bidirectionalBlockStart; break;
    default: out[id] = p.bidirectionalBlockEnd; break;
    }
}

static inline float prefill_attention_tg_sum(
    float value,
    uint lane,
    uint simd_group,
    uint simdgroups,
    threadgroup float* partial
) {
    float s = simd_sum(value);
    if (lane == 0u) {
        partial[simd_group] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0u) {
        float v = lane < simdgroups ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) {
            partial[0] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

static inline float prefill_attention_tg_sum_single_bank(
    float value,
    uint lane,
    uint simd_group,
    uint simdgroups,
    threadgroup float* partial
) {
    const float result = prefill_attention_tg_sum(
        value, lane, simd_group, simdgroups, partial);
    // A single scratch bank needs an explicit reader-to-next-writer edge.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

[[kernel, max_total_threads_per_threadgroup(512)]]
kernel void attention_prefill_causal_tiled(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    const uint t = tg.x;
    const uint qh = tg.y;
    if (t >= p.queryCount || qh >= p.numQHeads) return;

    threadgroup float partial[2u * kPrefillAttentionMaxSimdGroups];

    const uint d = tid.x;
    const bool owns = d < p.headDim;
    const uint q_per_kv = p.numQHeads / p.numKVHeads;
    const uint kvh = qh / q_per_kv;
    const uint abs_q = p.startPosition + t;
    uint first = 0u;
    if (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow) {
        first = abs_q + 1u - p.slidingWindow;
    }
    const uint last_exclusive = prefill_attention_last_exclusive(p, abs_q);

    device const half* q_row = Q + t * p.qTokenStrideElements + qh * p.headDim;
    float row_max = -INFINITY;
    float row_sum = 0.0f;
    float acc = 0.0f;

    for (uint key = first; key < last_exclusive; ++key) {
        const uint phys_key = prefill_kv_slot(key);
        device const half* k_row = K + phys_key * p.kvTokenStrideElements + kvh * p.headDim;
        const float qv = owns ? float(q_row[d]) : 0.0f;
        const float kv = owns ? float(k_row[d]) : 0.0f;
        const uint bank = key & 1u;
        const float score = prefill_attention_tg_sum(
            qv * kv,
            lane,
            simd_group,
            simdgroups,
            partial + bank * kPrefillAttentionMaxSimdGroups) * p.scale;

        const float new_max = max(row_max, score);
        const float old_scale = row_sum > 0.0f ? fast::exp(row_max - new_max) : 0.0f;
        const float new_scale = fast::exp(score - new_max);
        if (owns) {
            device const half* v_row = V + phys_key * p.kvTokenStrideElements + kvh * p.headDim;
            acc = fma(new_scale, float(v_row[d]), acc * old_scale);
        }
        row_sum = row_sum * old_scale + new_scale;
        row_max = new_max;
    }

    if (owns) {
        device half* out_row = O + t * p.oTokenStrideElements + qh * p.headDim;
        out_row[d] = row_sum > 0.0f ? half(acc / row_sum) : half(0.0f);
    }
}

#if defined(__HAVE_TENSOR__)

// One threadgroup computes eight output rows that all read one KV head, so
// each K and V tile is loaded once for the whole group. TUFF's attention
// shapes differ per family (Gemma 4 uses 512-wide full and 256-wide sliding
// heads, Qwen 256-wide, MiniMax 128-wide; 16, 12, 8, 6, 4 or 2 query heads per
// KV head). MPP needs a multiple of eight rows, so a smaller group covers
// several query tokens: row r is head r % HeadsPerGroup of token
// r / HeadsPerGroup. The Swift selector dispatches a variant only when
// HeadsPerGroup divides the query-per-KV ratio.
//
// Each row sees keys [first, last): `first` from the sliding window and
// `last` from causality or a bidirectional image block, exactly as the tiled
// kernel computes them. With an FP16 KV ring (FC_PREFILL_KV_RING_CAP), logical
// key k lives at physical row k % cap; a tile is cut at the ring's end so each
// matmul reads one contiguous run of rows.
constant constexpr int kPrefillTensorOpsOutputs = 8;
constant constexpr int kPrefillTensorOpsKeys = 64;

template <int kPrefillTensorOpsHeadDim, int kPrefillTensorOpsHeadsPerGroup>
static inline void attention_prefill_full_tensorops_2d_validity_v2_impl(
    device const half* Q,
    device half* K,
    device half* V,
    device half* O,
    constant PrefillAttentionParams& p,
    uint3 tg,
    uint lid,
    uint threads,
    threadgroup half* query_tile,
    threadgroup float* score_tile,
    threadgroup float* weight_tile,
    threadgroup float* row_max,
    threadgroup float* row_sum,
    threadgroup float* row_old_scale
) {
    constexpr auto qk_desc = matmul2d_descriptor(
        kPrefillTensorOpsOutputs,
        kPrefillTensorOpsKeys,
        kPrefillTensorOpsHeadDim,
        false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(
        kPrefillTensorOpsOutputs,
        kPrefillTensorOpsHeadDim,
        kPrefillTensorOpsKeys,
        false, false, false);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    using device_half_tensor =
        tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor =
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_float_tensor =
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

    constexpr uint heads_per_group = uint(kPrefillTensorOpsHeadsPerGroup);
    constexpr uint tokens_per_group =
        uint(kPrefillTensorOpsOutputs) / heads_per_group;
    const uint query_start = tg.x * tokens_per_group;
    const uint qh_start = tg.y * heads_per_group;
    const uint valid_tokens =
        min(tokens_per_group, p.queryCount - min(query_start, p.queryCount));
    const uint q_per_kv = p.numQHeads / p.numKVHeads;
    const uint kvh = qh_start / q_per_kv;
    const uint ring_cap =
        (is_function_constant_defined(FC_PREFILL_KV_RING_CAP) &&
         FC_PREFILL_KV_RING_CAP != 0u)
            ? FC_PREFILL_KV_RING_CAP
            : 0u;
    // Rows that hold written keys. Bounding the tensor here keeps a tile's
    // masked tail from reading rows no prefill has written yet, whose contents
    // could be non-finite and poison the weighted sum even at weight zero.
    const uint physical_rows =
        ring_cap != 0u ? min(ring_cap, p.kvValidCount) : p.kvValidCount;

    // The group's key range: the earliest token's window start, and the
    // furthest visible key of any valid token.
    uint group_first = 0xFFFFFFFFu;
    uint group_last = 0u;
    for (uint token = 0u; token < valid_tokens; ++token) {
        const uint abs_q = p.startPosition + query_start + token;
        const uint first = (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow)
            ? abs_q + 1u - p.slidingWindow
            : 0u;
        group_first = min(group_first, first);
        group_last = max(group_last, prefill_attention_last_exclusive(p, abs_q));
    }
    if (valid_tokens == 0u) { group_first = 0u; }

    for (uint linear = lid;
         linear < uint(kPrefillTensorOpsOutputs * kPrefillTensorOpsHeadDim);
         linear += threads) {
        const uint output_row =
            linear / uint(kPrefillTensorOpsHeadDim);
        const uint d = linear % uint(kPrefillTensorOpsHeadDim);
        const uint token = output_row / heads_per_group;
        if (token < valid_tokens) {
            query_tile[linear] = Q[
                (query_start + token) * p.qTokenStrideElements
                + (qh_start + output_row % heads_per_group) * p.headDim
                + d];
        } else {
            query_tile[linear] = half(0.0f);
        }
    }
    if (lid < uint(kPrefillTensorOpsOutputs)) {
        row_max[lid] = -INFINITY;
        row_sum[lid] = 0.0f;
        row_old_scale[lid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup_half_tensor query_tensor(
        query_tile,
        dextents<int32_t, 2>(
            kPrefillTensorOpsHeadDim,
            kPrefillTensorOpsOutputs),
        array<int32_t, 2>({1, kPrefillTensorOpsHeadDim}));
    threadgroup_float_tensor weight_tensor(
        weight_tile,
        dextents<int32_t, 2>(
            kPrefillTensorOpsKeys,
            kPrefillTensorOpsOutputs),
        array<int32_t, 2>({1, kPrefillTensorOpsKeys}));
    device_half_tensor key_tensor(
        K + kvh * p.headDim,
        dextents<int32_t, 2>(
            int32_t(p.headDim),
            int32_t(physical_rows)),
        array<int32_t, 2>({1, int32_t(p.kvTokenStrideElements)}));
    device_half_tensor value_tensor(
        V + kvh * p.headDim,
        dextents<int32_t, 2>(
            int32_t(p.headDim),
            int32_t(physical_rows)),
        array<int32_t, 2>({1, int32_t(p.kvTokenStrideElements)}));

    auto query_slice = query_tensor.slice(0, 0);
    auto first_value_slice = value_tensor.slice(0, 0);
    auto output_accumulator =
        pv_op.template get_destination_cooperative_tensor<
            decltype(weight_tensor), decltype(first_value_slice), float>();
    #pragma clang loop unroll(full)
    for (int element = 0;
         element < output_accumulator.get_capacity();
         ++element) {
        if (output_accumulator.is_valid_element(element)) {
            output_accumulator[element] = 0.0f;
        }
    }

    uint tile_keys = 0u;
    for (uint key_start = group_first;
         key_start < group_last;
         key_start += tile_keys) {
        const uint physical_start = ring_cap != 0u ? key_start % ring_cap : key_start;
        tile_keys = min(uint(kPrefillTensorOpsKeys), group_last - key_start);
        if (ring_cap != 0u) {
            tile_keys = min(tile_keys, ring_cap - physical_start);
        }
        auto key_slice = key_tensor.slice(0, int32_t(physical_start));
        auto score_product =
            qk_op.template get_destination_cooperative_tensor<
                decltype(query_slice), decltype(key_slice), float>();
        #pragma clang loop unroll(full)
        for (int element = 0;
             element < score_product.get_capacity();
             ++element) {
            if (score_product.is_valid_element(element)) {
                score_product[element] = 0.0f;
            }
        }
        qk_op.run(query_slice, key_slice, score_product);

        #pragma clang loop unroll(full)
        for (int element = 0;
             element < score_product.get_capacity();
             ++element) {
            if (!score_product.is_valid_element(element)) continue;
            const auto position =
                score_product.get_multidimensional_index(element);
            const uint key_column = uint(position[0]);
            const uint output_row = uint(position[1]);
            score_tile[
                output_row * uint(kPrefillTensorOpsKeys) + key_column] =
                score_product[element] * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < uint(kPrefillTensorOpsOutputs)) {
            const uint output_row = lid;
            const uint token = output_row / heads_per_group;
            // Columns [visible_start, visible_end) of this tile are keys the
            // row may attend to.
            uint visible_start = 0u;
            uint visible_end = 0u;
            if (token < valid_tokens) {
                const uint abs_q = p.startPosition + query_start + token;
                const uint row_first =
                    (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow)
                        ? abs_q + 1u - p.slidingWindow
                        : 0u;
                const uint row_last = prefill_attention_last_exclusive(p, abs_q);
                const uint lo = max(row_first, key_start);
                const uint hi = min(row_last, key_start + tile_keys);
                if (hi > lo) {
                    visible_start = lo - key_start;
                    visible_end = hi - key_start;
                }
            }

            float tile_max = -INFINITY;
            for (uint key = visible_start; key < visible_end; ++key) {
                tile_max = max(
                    tile_max,
                    score_tile[
                        output_row * uint(kPrefillTensorOpsKeys) + key]);
            }
            const float next_max = max(row_max[output_row], tile_max);
            const float old_scale = row_sum[output_row] > 0.0f
                ? fast::exp(row_max[output_row] - next_max)
                : 0.0f;
            float tile_sum = 0.0f;
            for (uint key = 0u;
                 key < uint(kPrefillTensorOpsKeys);
                 ++key) {
                const float weight = key >= visible_start && key < visible_end
                    ? fast::exp(
                        score_tile[
                            output_row * uint(kPrefillTensorOpsKeys) + key]
                        - next_max)
                    : 0.0f;
                weight_tile[
                    output_row * uint(kPrefillTensorOpsKeys) + key] = weight;
                tile_sum += weight;
            }
            row_old_scale[output_row] = old_scale;
            row_sum[output_row] =
                row_sum[output_row] * old_scale + tile_sum;
            row_max[output_row] = next_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto value_slice = value_tensor.slice(0, int32_t(physical_start));
        auto output_product =
            pv_op.template get_destination_cooperative_tensor<
                decltype(weight_tensor), decltype(value_slice), float>();
        #pragma clang loop unroll(full)
        for (int element = 0;
             element < output_product.get_capacity();
             ++element) {
            if (output_product.is_valid_element(element)) {
                output_product[element] = 0.0f;
            }
        }
        pv_op.run(weight_tensor, value_slice, output_product);
        #pragma clang loop unroll(full)
        for (int element = 0;
             element < output_accumulator.get_capacity();
             ++element) {
            if (!output_accumulator.is_valid_element(element)
                || !output_product.is_valid_element(element)) {
                continue;
            }
            const auto position =
                output_accumulator.get_multidimensional_index(element);
            const uint output_row = uint(position[1]);
            output_accumulator[element] =
                fma(
                    1.0f,
                    output_product[element],
                    output_accumulator[element] * row_old_scale[output_row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int element = 0;
         element < output_accumulator.get_capacity();
         ++element) {
        if (!output_accumulator.is_valid_element(element)) continue;
        const auto position =
            output_accumulator.get_multidimensional_index(element);
        const uint d = uint(position[0]);
        const uint output_row = uint(position[1]);
        const uint token = output_row / heads_per_group;
        if (token < valid_tokens) {
            const float denominator = row_sum[output_row];
            O[
                (query_start + token) * p.oTokenStrideElements
                + (qh_start + output_row % heads_per_group) * p.headDim
                + d] = denominator > 0.0f
                    ? half(output_accumulator[element] / denominator)
                    : half(0.0f);
        }
    }
}

#define TUFF_PREFILL_TENSOROPS_KERNEL(NAME, HEAD_DIM, HEADS_PER_GROUP)     \
kernel void NAME(                                                          \
    device const half* Q [[buffer(0)]],                                    \
    device half* K [[buffer(1)]],                                          \
    device half* V [[buffer(2)]],                                          \
    device half* O [[buffer(3)]],                                          \
    constant PrefillAttentionParams& p [[buffer(4)]],                      \
    uint3 tg [[threadgroup_position_in_grid]],                             \
    uint lid [[thread_index_in_threadgroup]],                              \
    uint3 threads3 [[threads_per_threadgroup]]                             \
) {                                                                        \
    threadgroup half query_tile[kPrefillTensorOpsOutputs * (HEAD_DIM)];    \
    threadgroup float score_tile[                                          \
        kPrefillTensorOpsOutputs * kPrefillTensorOpsKeys];                 \
    threadgroup float weight_tile[                                         \
        kPrefillTensorOpsOutputs * kPrefillTensorOpsKeys];                 \
    threadgroup float row_max[kPrefillTensorOpsOutputs];                   \
    threadgroup float row_sum[kPrefillTensorOpsOutputs];                   \
    threadgroup float row_old_scale[kPrefillTensorOpsOutputs];             \
    attention_prefill_full_tensorops_2d_validity_v2_impl<                  \
        HEAD_DIM, HEADS_PER_GROUP>(                                        \
        Q, K, V, O, p, tg, lid, threads3.x,                                \
        query_tile, score_tile, weight_tile,                               \
        row_max, row_sum, row_old_scale);                                  \
}

// The original Gemma 4 26B-A4B shape keeps its name so benchmark and
// diagnostic paths that reference it are unchanged.
TUFF_PREFILL_TENSOROPS_KERNEL(attention_prefill_full_tensorops_2d_validity_v2, 512, 8)
TUFF_PREFILL_TENSOROPS_KERNEL(attention_prefill_full_tensorops_2d_g4_d512, 512, 4)
TUFF_PREFILL_TENSOROPS_KERNEL(attention_prefill_full_tensorops_2d_g8_d256, 256, 8)
TUFF_PREFILL_TENSOROPS_KERNEL(attention_prefill_full_tensorops_2d_g4_d256, 256, 4)
TUFF_PREFILL_TENSOROPS_KERNEL(attention_prefill_full_tensorops_2d_g2_d256, 256, 2)
TUFF_PREFILL_TENSOROPS_KERNEL(attention_prefill_full_tensorops_2d_g2_d128, 128, 2)

#undef TUFF_PREFILL_TENSOROPS_KERNEL

#endif

// ============================================================================
// Hyper-connection block kernels — Qwen4-Exp's four-stream residual, one
// threadgroup per (stream, token) or per token, over a whole prefill chunk.
//
// The decode path in `hyper_connection.metal` does the same arithmetic one
// token at a time. What changes here is only the addressing: `hidden` and
// `normed` hold `streams * D` values per token, and every buffer is indexed
// by token first so a chunk is contiguous.
// ============================================================================

// Grouped RMSNorm whose checkpoint weights are centered at zero: each stream
// is normalized over its own D values and scaled by `1 + w`, not `w`.
[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_bf16w_grouped_centered_block(
    device const half*   x       [[buffer(0)]],   // [T, S * D]
    device const bfloat* weight  [[buffer(1)]],   // [S * D]
    device half*         out     [[buffer(2)]],   // [T, S * D]
    constant uint&       T       [[buffer(3)]],
    constant uint&       D       [[buffer(4)]],
    constant uint&       S       [[buffer(5)]],
    constant float&      eps     [[buffer(6)]],
    uint3                tg3     [[threadgroup_position_in_grid]],
    uint3                lid3    [[thread_position_in_threadgroup]],
    uint3                lsize3  [[threads_per_threadgroup]],
    uint                 lane    [[thread_index_in_simdgroup]],
    uint                 sg      [[simdgroup_index_in_threadgroup]],
    uint                 sgs     [[simdgroups_per_threadgroup]]
) {
    const uint stream = tg3.x;
    const uint token = tg3.y;
    const uint lid = lid3.x;
    const uint lsize = lsize3.x;
    if (token >= T || stream >= S) return;
    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    const uint base = token * S * D + stream * D;
    device const half* xr = x + base;
    device half* yr = out + base;
    device const bfloat* w = weight + stream * D;
    const float inv = prefill_rms_block_inv(xr, D, eps, lid, lsize, lane, sg, sgs, partial);
    if (prefill_hc_vec4_enabled() && (D & 3u) == 0u) {
        const uint D4 = D >> 2u;
        device const half4* xr4 = (device const half4*)xr;
        device half4* yr4 = (device half4*)yr;
        device const packed_ushort4* w4 = (device const packed_ushort4*)w;
        for (uint i = lid; i < D4; i += lsize) {
            const float4 xv = float4(xr4[i]);
            const float4 wv = as_type<float4>(uint4(ushort4(w4[i])) << 16u);
            yr4[i] = half4(xv * inv * (1.0f + wv));
        }
        return;
    }
    for (uint i = lid; i < D; i += lsize) {
        yr[i] = half(float(xr[i]) * inv * (1.0f + float(w[i])));
    }
}

// silu(x / streams), in place, over every token's low-rank row.
[[kernel]]
void prefill_hc_lowrank_silu_block(
    device half*        x       [[buffer(0)]],   // [T, R]
    constant uint&      total   [[buffer(1)]],   // T * R
    constant float&     scale   [[buffer(2)]],   // 1 / streams
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    const float v = float(x[gid]) * scale;
    x[gid] = half(v / (1.0f + exp(-v)));
}

// mixed[t][d] = mean over streams of sigmoid(up[t][s][d]) * normed[t][s][d].
[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_hc_combine_block(
    device const half*  up      [[buffer(0)]],   // [T, S * D]
    device const half*  normed  [[buffer(1)]],   // [T, S * D]
    device half*        mixed   [[buffer(2)]],   // [T, D]
    constant uint&      T       [[buffer(3)]],
    constant uint&      D       [[buffer(4)]],
    constant uint&      S       [[buffer(5)]],
    uint3 tg3   [[threadgroup_position_in_grid]],
    uint3 lid3  [[thread_position_in_threadgroup]],
    uint3 lsize3 [[threads_per_threadgroup]]
) {
    const uint token = tg3.y;
    const uint lid = lid3.x;
    const uint lsize = lsize3.x;
    if (token >= T) return;
    device const half* u = up + token * S * D;
    device const half* n = normed + token * S * D;
    device half* m = mixed + token * D;
    if (prefill_hc_vec4_enabled() && (D & 3u) == 0u) {
        const uint D4 = D >> 2u;
        device const half4* u4 = (device const half4*)u;
        device const half4* n4 = (device const half4*)n;
        device half4* m4 = (device half4*)m;
        for (uint d4 = lid + tg3.x * lsize; d4 < D4; d4 += lsize * kPrefillHCCombineGroups) {
            float4 acc = float4(0.0f);
            for (uint s = 0; s < S; ++s) {
                const uint idx = s * D4 + d4;
                const float4 uv = float4(u4[idx]);
                const float4 gate = 1.0f / (1.0f + exp(-uv));
                acc = fma(gate, float4(n4[idx]), acc);
            }
            m4[d4] = half4(acc / float(S));
        }
        return;
    }
    for (uint d = lid + tg3.x * lsize; d < D; d += lsize * kPrefillHCCombineGroups) {
        float acc = 0.0f;
        for (uint s = 0; s < S; ++s) {
            const float gate = 1.0f / (1.0f + exp(-float(u[s * D + d])));
            acc = fma(gate, float(n[s * D + d]), acc);
        }
        m[d] = half(acc / float(S));
    }
}

// hidden[t][s][d] += branch[t][d] * 2 * sigmoid(injRaw[t][s] / streams).
[[kernel]]
void prefill_hc_inject_block(
    device half*        hidden  [[buffer(0)]],   // [T, S * D]
    device const half*  branch  [[buffer(1)]],   // [T, D]
    device const half*  injRaw  [[buffer(2)]],   // [T, S]
    constant uint&      T       [[buffer(3)]],
    constant uint&      D       [[buffer(4)]],
    constant uint&      S       [[buffer(5)]],
    constant float&     scale   [[buffer(6)]],   // 1 / streams
    uint gid [[thread_position_in_grid]]
) {
    const uint total = T * S * D;
    if (gid >= total) return;
    const uint d = gid % D;
    const uint s = (gid / D) % S;
    const uint t = gid / (D * S);
    const float gate = 2.0f / (1.0f + exp(-float(injRaw[t * S + s]) * scale));
    hidden[gid] = half(float(hidden[gid]) + float(branch[t * D + d]) * gate);
}

// Vectorized half4 counterpart of `prefill_hc_inject_block`: each thread
// handles 4 elements across all `S` streams for one token, reading `branch`
// once and avoiding integer divisions.
[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_hc_inject_vec4_block(
    device half*        hidden  [[buffer(0)]],   // [T, S * D]
    device const half*  branch  [[buffer(1)]],   // [T, D]
    device const half*  injRaw  [[buffer(2)]],   // [T, S]
    constant uint&      T       [[buffer(3)]],
    constant uint&      D       [[buffer(4)]],
    constant uint&      S       [[buffer(5)]],
    constant float&     scale   [[buffer(6)]],   // 1 / streams
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D4 = D >> 2u;
    const uint d4 = gid.x;
    const uint t  = gid.y;
    if (d4 >= D4 || t >= T) return;
    device const half4* b4 = (device const half4*)(branch + t * D);
    const float4 bv = float4(b4[d4]);
    device half4* hBase = (device half4*)(hidden + t * S * D);
    device const half* inj = injRaw + t * S;
    for (uint s = 0; s < S; ++s) {
        const float gate = 2.0f / (1.0f + exp(-float(inj[s]) * scale));
        const uint idx = s * D4 + d4;
        hBase[idx] = half4(fma(bv, gate, float4(hBase[idx])));
    }
}

// Tile one token's embedding across every stream, so all four start from the
// same vector and diverge only through what each block injects.
[[kernel]]
void prefill_hc_tile_embedding_block(
    device half*        hidden  [[buffer(0)]],   // [T, S * D], stream 0 written
    constant uint&      T       [[buffer(1)]],
    constant uint&      D       [[buffer(2)]],
    constant uint&      S       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = T * (S - 1) * D;
    if (gid >= total) return;
    const uint d = gid % D;
    const uint s = (gid / D) % (S - 1) + 1;
    const uint t = gid / (D * (S - 1));
    hidden[t * S * D + s * D + d] = hidden[t * S * D + d];
}
