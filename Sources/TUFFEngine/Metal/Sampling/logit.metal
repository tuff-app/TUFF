#include <metal_stdlib>
using namespace metal;

// ============================================================================
// logit.metal — output-head kernels (#12, #13 in the inventory).
//
//   logit_softcap_softmax  Apply 30 * tanh(z / 30) to raw logits and produce a
//                          numerically-stable softmax over V=262144.
//   sample                 Sample a single token id from softmaxed probs.
//                          Supports greedy (temperature=0), temperature, top-k,
//                          top-p with a seeded PRNG.
//
// Both kernels run in a single threadgroup of 256 threads. V is far too large
// to fit in threadgroup memory (262144 * 4 B = 1 MB), so reductions are done
// in two stages: each thread strides over V, then a SIMD-group + cross-SIMD
// merge collapses partials. Threadgroup memory stores only one float per
// SIMD-group (up to 8 lanes for 256-thread groups on Apple silicon).
// ============================================================================

constant constexpr uint kLogitMaxSimdGroups = 8;
constant constexpr float kSampleTopMaxK     = 256.0f;  // cap for top-k mask scan

// One bounded reduction for a vocabulary row. The Swift wrapper uses this
// between ordered head projections in a single command buffer, so a verifier
// can retain only token IDs rather than blockSize * vocab logits on the CPU.
[[kernel, max_total_threads_per_threadgroup(256)]]
void argmax_fp16(
    device const half* values [[buffer(0)]],
    device uint* out_token [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]])
{
    threadgroup float partialValue[kLogitMaxSimdGroups];
    threadgroup uint partialIndex[kLogitMaxSimdGroups];

    float bestValue = -INFINITY;
    uint bestIndex = 0xFFFFFFFFu;
    for (uint i = lid; i < count; i += lsize) {
        const float value = float(values[i]);
        if (isfinite(value) && (value > bestValue ||
            (value == bestValue && i < bestIndex))) {
            bestValue = value;
            bestIndex = i;
        }
    }

    const float simdValue = simd_max(bestValue);
    const uint simdIndex = (bestValue == simdValue)
        ? bestIndex : 0xFFFFFFFFu;
    const uint simdIndexMin = simd_min(simdIndex);
    if (simd_lane_id == 0) {
        partialValue[simd_group_id] = simdValue;
        partialIndex[simd_group_id] = simdIndexMin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        const bool active = simd_lane_id < simdgroups;
        const float value = active ? partialValue[simd_lane_id] : -INFINITY;
        const uint index = active ? partialIndex[simd_lane_id] : 0xFFFFFFFFu;
        const float allValue = simd_max(value);
        const uint allIndex = (value == allValue)
            ? index : 0xFFFFFFFFu;
        const uint allIndexMin = simd_min(allIndex);
        if (simd_lane_id == 0) {
            out_token[0] = allIndexMin;
        }
    }
}

// ----------------------------------------------------------------------------
// K8: logit_softcap_softmax
//
// Online safe softmax (Milakov & Gimelshein, arXiv:1805.02867). Each thread
// walks its stride of V and maintains a running (m, d) pair: m is the max
// softcap'd logit seen so far, d is sum(exp(logit_i - m)). On every new logit
// the rule is:
//
//   m_new = max(m, z')
//   d_new = d * exp(m - m_new) + exp(z' - m_new)
//
// Softcap is applied inline before the max update — going through DRAM with a
// separate softcap pass costs 1 MB of round-trip traffic.
//
// After the per-thread loop the (m, d) pairs are merged across the threadgroup
// using the same rule, broadcast, and a second pass writes normalized FP16
// probabilities.
// ----------------------------------------------------------------------------

inline float softcap_value(float z, float softcap) {
    // softcap <= 0 disables capping (architectures without a final logit
    // softcap, e.g. Qwen 3.6).
    if (softcap <= 0.0f) return z;
    // tanh saturates well before |z/softcap|=10, so values like +1e3 collapse
    // cleanly to softcap=30 without exp overflow downstream.
    return softcap * precise::tanh(z / softcap);
}

inline float logit_softmax_exp(float x) {
    return fast::exp(x);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void logit_softcap_softmax(
    device const half*  logits   [[buffer(0)]],   // [V] FP16
    device       half*  probs    [[buffer(1)]],   // [V] FP16
    constant     uint&  V        [[buffer(2)]],
    constant     float& softcap  [[buffer(3)]],
    uint  lid              [[thread_position_in_threadgroup]],
    uint  lsize            [[threads_per_threadgroup]],
    uint  simd_lane_id     [[thread_index_in_simdgroup]],
    uint  simd_group_id    [[simdgroup_index_in_threadgroup]],
    uint  simdgroups       [[simdgroups_per_threadgroup]]
) {
    // Per-SIMD-group partials for both the running max and the running sum.
    // Sized for the worst case of 8 SIMD-groups (256 threads / 32-lane SIMD).
    threadgroup float partial_m[kLogitMaxSimdGroups];
    threadgroup float partial_d[kLogitMaxSimdGroups];
    threadgroup float final_m;
    threadgroup float final_inv_d;

    // -log-of-zero sentinel: any real logit beats this on the first compare.
    float m = -INFINITY;
    float d = 0.0f;

    for (uint i = lid; i < V; i += lsize) {
        float z  = softcap_value(float(logits[i]), softcap);
        float mn = max(m, z);
        // Guard against the (-inf, -inf) → (-inf, NaN) case on the first iter.
        float scale = (m == -INFINITY) ? 0.0f : logit_softmax_exp(m - mn);
        d = d * scale + logit_softmax_exp(z - mn);
        m = mn;
    }

    // -- SIMD-group reduce.
    // simd_max gives the SIMD-wide max in one instruction; we then rescale our
    // own d to that common max so all 32 lanes share a comparable d term.
    float m_simd = simd_max(m);
    // Lanes that saw no element (m == -inf) must contribute 0, not NaN: when an
    // entire SIMD group is empty (V < threads_per_threadgroup, e.g. small-vocab
    // toy models) m_simd is also -inf, and exp(-inf - -inf) = exp(NaN) = NaN
    // would poison the sum. 0 * NaN is NaN, so guard before the multiply.
    float d_simd = simd_sum((m == -INFINITY) ? 0.0f : d * logit_softmax_exp(m - m_simd));

    if (simd_lane_id == 0) {
        partial_m[simd_group_id] = m_simd;
        partial_d[simd_group_id] = d_simd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -- Cross-SIMD merge in SIMD-group 0. Up to kLogitMaxSimdGroups partials.
    if (simd_group_id == 0) {
        float mp = (simd_lane_id < simdgroups) ? partial_m[simd_lane_id] : -INFINITY;
        float dp = (simd_lane_id < simdgroups) ? partial_d[simd_lane_id] : 0.0f;

        float m_all = simd_max(mp);
        // Same rescale trick, same empty-lane guard as above: an empty partial
        // (mp == -inf) contributes 0, never NaN.
        float d_all = simd_sum((mp == -INFINITY) ? 0.0f : dp * logit_softmax_exp(mp - m_all));

        if (simd_lane_id == 0) {
            final_m     = m_all;
            // Reciprocal once so the normalize loop is a single multiply.
            final_inv_d = 1.0f / d_all;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float m_final     = final_m;
    const float inv_d_final = final_inv_d;

    for (uint i = lid; i < V; i += lsize) {
        float z = softcap_value(float(logits[i]), softcap);
        probs[i] = half(logit_softmax_exp(z - m_final) * inv_d_final);
    }
}

// ----------------------------------------------------------------------------
// K8a-c: logit_softcap_softmax as three dispatches
//
// The kernel above walks the whole vocabulary on 256 threads, twice. Only the
// running (m, d) sum has to: its result depends on the order the logits are
// added in, so those 256 chains and their merge stay exactly as they are.
// Capping a logit and scaling it into a probability are one independent
// expression per element, so those two passes run one thread per element.
// Every value is produced by the same expression as above, and the Swift
// wrapper keeps this path only on a GPU where its bytes match K8's.
// ----------------------------------------------------------------------------

[[kernel]]
void logit_softcap_values(
    device const half*  logits   [[buffer(0)]],   // [V] FP16
    device       float* capped   [[buffer(1)]],   // [V]
    constant     uint&  V        [[buffer(2)]],
    constant     float& softcap  [[buffer(3)]],
    uint  i                [[thread_position_in_grid]]
) {
    if (i >= V) return;
    capped[i] = softcap_value(float(logits[i]), softcap);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void logit_softmax_reduce(
    device const float* capped   [[buffer(0)]],   // [V]
    device       float* stats    [[buffer(1)]],   // [2] max, 1 / sum
    constant     uint&  V        [[buffer(2)]],
    uint  lid              [[thread_position_in_threadgroup]],
    uint  lsize            [[threads_per_threadgroup]],
    uint  simd_lane_id     [[thread_index_in_simdgroup]],
    uint  simd_group_id    [[simdgroup_index_in_threadgroup]],
    uint  simdgroups       [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial_m[kLogitMaxSimdGroups];
    threadgroup float partial_d[kLogitMaxSimdGroups];

    float m = -INFINITY;
    float d = 0.0f;

    for (uint i = lid; i < V; i += lsize) {
        float z  = capped[i];
        float mn = max(m, z);
        float scale = (m == -INFINITY) ? 0.0f : logit_softmax_exp(m - mn);
        d = d * scale + logit_softmax_exp(z - mn);
        m = mn;
    }

    float m_simd = simd_max(m);
    float d_simd = simd_sum((m == -INFINITY) ? 0.0f : d * logit_softmax_exp(m - m_simd));

    if (simd_lane_id == 0) {
        partial_m[simd_group_id] = m_simd;
        partial_d[simd_group_id] = d_simd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        float mp = (simd_lane_id < simdgroups) ? partial_m[simd_lane_id] : -INFINITY;
        float dp = (simd_lane_id < simdgroups) ? partial_d[simd_lane_id] : 0.0f;

        float m_all = simd_max(mp);
        float d_all = simd_sum((mp == -INFINITY) ? 0.0f : dp * logit_softmax_exp(mp - m_all));

        if (simd_lane_id == 0) {
            stats[0] = m_all;
            stats[1] = 1.0f / d_all;
        }
    }
}

[[kernel]]
void logit_softmax_normalize(
    device const float* capped   [[buffer(0)]],   // [V]
    device const float* stats    [[buffer(1)]],   // [2] max, 1 / sum
    device       half*  probs    [[buffer(2)]],   // [V] FP16
    constant     uint&  V        [[buffer(3)]],
    uint  i                [[thread_position_in_grid]]
) {
    if (i >= V) return;
    const float m_final     = stats[0];
    const float inv_d_final = stats[1];
    probs[i] = half(logit_softmax_exp(capped[i] - m_final) * inv_d_final);
}

// ----------------------------------------------------------------------------
// K9: sample
//
// Reads softmaxed probabilities and writes one token id. Behaviour:
//
//   temperature == 0   greedy argmax (the top-k / top-p / rng inputs are
//                      ignored; the argmax of probs is also the argmax of
//                      logits because softmax is monotonic).
//   temperature  > 0   top-p filters against the full normalized probability
//                      distribution, top-k caps the surviving set, then
//                      temperature reweights only that final categorical
//                      draw. This matches mlx-lm's sampler-chain order.
//
// xorshift64 is chosen for two reasons: it has a single 64-bit state (cheap
// to seed and to broadcast through threadgroup memory) and the output is bit-
// reproducible across hardware and compilers, which is what the tests assert.
// ----------------------------------------------------------------------------

// Thomas's "xorshift64*" variant — period 2^64-1, bias is negligible for
// sampling and the multiplier scrambles low-bit correlation. We only call it
// from one thread per dispatch, so contention is a non-issue.
inline uint64_t xorshift64(thread uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s * 2685821657736338717ULL;
}

inline float uniform01(thread uint64_t& s) {
    // Use the top 24 bits as a [0,1) float — matches IEEE-754 mantissa width
    // so the result is exactly representable.
    uint32_t bits = uint32_t(xorshift64(s) >> 40);
    return float(bits) * (1.0f / 16777216.0f);
}

// Counter-based SplitMix64 keeps Gumbel draws deterministic across replays at
// a fixed seed without a precomputed random buffer.
inline uint64_t lmhead_splitmix64(uint64_t x) {
    x = x + 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline float lmhead_gumbel_for(uint64_t seed, uint position, uint row) {
    // Domain separation: mix (seed, position, row) by xors before the
    // splitmix scramble so adjacent rows yield independent draws.
    uint64_t key = seed ^ (uint64_t(position) * 0xD2B74407B1CE6E93ull) ^ uint64_t(row);
    uint64_t r   = lmhead_splitmix64(key);
    // Preserve the existing seeded draws except at the upper endpoint, where
    // adding 0.5 in Float32 can round the largest draw up to exactly one.
    uint32_t bits = uint32_t(r >> 40);
    float u = min((float(bits) + 0.5f) * (1.0f / 16777216.0f), 0x1.fffffep-1f);
    return -log(-log(u));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void sample(
    device const half*    probs        [[buffer(0)]],   // [V] FP16
    device       uint*    out_token    [[buffer(1)]],   // [1] UInt32
    constant     uint&    V            [[buffer(2)]],
    constant     float&   temperature  [[buffer(3)]],
    constant     uint&    top_k        [[buffer(4)]],
    constant     float&   top_p        [[buffer(5)]],
    constant     uint64_t& seed        [[buffer(6)]],
    constant     uint&    position     [[buffer(7)]],
    uint  lid              [[thread_position_in_threadgroup]],
    uint  lsize            [[threads_per_threadgroup]],
    uint  simd_lane_id     [[thread_index_in_simdgroup]],
    uint  simd_group_id    [[simdgroup_index_in_threadgroup]],
    uint  simdgroups       [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial_val[kLogitMaxSimdGroups];
    threadgroup uint  partial_idx[kLogitMaxSimdGroups];
    threadgroup uint  chosen;

    // ------------------------------------------------------------------
    // Greedy path (temperature == 0). Pure argmax(probs).
    // Softmax is monotonic, so we can argmax over probs directly without
    // looking back at the raw logits.
    // ------------------------------------------------------------------
    if (temperature <= 0.0f) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;

        for (uint i = lid; i < V; i += lsize) {
            float p = float(probs[i]);
            if (isfinite(p) && p > 0.0f && p > best_v) {
                best_v = p;
                best_i = i;
            }
        }

        // SIMD-group argmax: simd_max gives the value; we need the matching
        // index, which simd_max can't return. Roll it manually: every lane
        // broadcasts (val, idx) via simd_shuffle and keeps the best pair.
        // 32-lane fan-in is one log2(32)=5-step tree but the lane-by-lane
        // scan is equally fast at this size and simpler to read.
        float m_simd = simd_max(best_v);
        uint  i_simd = best_i;
        // Tie-break: lowest index wins. Lanes whose value isn't the SIMD max
        // bow out with idx = UINT_MAX so simd_min picks the surviving smallest.
        i_simd = (best_v == m_simd) ? best_i : 0xFFFFFFFFu;
        i_simd = simd_min(i_simd);

        if (simd_lane_id == 0) {
            partial_val[simd_group_id] = m_simd;
            partial_idx[simd_group_id] = i_simd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_group_id == 0) {
            float v = (simd_lane_id < simdgroups) ? partial_val[simd_lane_id] : -INFINITY;
            uint  i = (simd_lane_id < simdgroups) ? partial_idx[simd_lane_id] : 0xFFFFFFFFu;
            float m_all = simd_max(v);
            uint  i_all = (v == m_all) ? i : 0xFFFFFFFFu;
            i_all = simd_min(i_all);
            if (simd_lane_id == 0) {
                out_token[0] = i_all;
            }
        }
        return;
    }

    // ------------------------------------------------------------------
    // Fast stochastic path: no top-k, no top-p. Sampling from p^(1/T)/Z is
    // exactly argmax_i(log(p_i)/T + g_i) with iid Gumbel noise g_i — one
    // parallel V-pass, same shape as the greedy argmax above. The top-k
    // extraction loop below costs k full V-passes (k clamps to 256 when
    // top_k is "disabled"), which measured at ~2.6 s/token at V=262144;
    // this path replaces it for the common plain-temperature case.
    // ------------------------------------------------------------------
    if (top_k == 0u && (top_p <= 0.0f || top_p >= 1.0f)) {
        float inv_t = 1.0f / temperature;
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;

        for (uint i = lid; i < V; i += lsize) {
            float p = float(probs[i]);
            if (!(p > 0.0f) || !isfinite(p)) continue;
            float s = inv_t * log(p) + lmhead_gumbel_for(seed, position, i);
            if (s > best_v) {
                best_v = s;
                best_i = i;
            }
        }

        float m_simd = simd_max(best_v);
        uint  i_simd = (best_v == m_simd) ? best_i : 0xFFFFFFFFu;
        i_simd = simd_min(i_simd);

        if (simd_lane_id == 0) {
            partial_val[simd_group_id] = m_simd;
            partial_idx[simd_group_id] = i_simd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_group_id == 0) {
            float v = (simd_lane_id < simdgroups) ? partial_val[simd_lane_id] : -INFINITY;
            uint  i = (simd_lane_id < simdgroups) ? partial_idx[simd_lane_id] : 0xFFFFFFFFu;
            float m_all = simd_max(v);
            uint  i_all = (v == m_all) ? i : 0xFFFFFFFFu;
            i_all = simd_min(i_all);
            if (simd_lane_id == 0) {
                // Preserve the failure sentinel for the generation loop.
                out_token[0] = i_all;
            }
        }
        return;
    }

    // ------------------------------------------------------------------
    // Truncating stochastic path (top-k and/or top-p set).
    //
    // 1. Find the top-k threshold by repeatedly extracting the max and
    //    storing it in a small threadgroup buffer (k <= kSampleTopMaxK).
    // 2. Top-p truncates against the full-vocabulary probability mass.
    // 3. Temperature reweights the survivors as p^(1/T).
    // 4. CDF inverse-transform sample with the seeded PRNG.
    //
    // Each top-k slot uses a parallel full-vocabulary argmax pass.
    // Top-p and the final draw then run on one thread over the survivors.
    // ------------------------------------------------------------------

    // -- Threadgroup buffers for the sampler state. 256 floats + 256 indices
    // = 3 KB, comfortably inside the 32 KB threadgroup limit on Apple9+.
    threadgroup float topk_val[256];
    threadgroup uint  topk_idx[256];
    threadgroup uint  topk_count;

    // Effective k. top_k == 0 disables top-k entirely; we represent that as
    // k = V (subject to the kSampleTopMaxK working-buffer cap).
    uint k_req = (top_k == 0u) ? V : top_k;
    uint k     = min(k_req, uint(kSampleTopMaxK));
    k          = min(k, V);
    float inv_temp = 1.0f / temperature;

    if (lid == 0) {
        topk_count = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -- Extract top-k via k repeated argmax passes.
    // For each slot: every thread scans its V-stride for the argmax that
    // hasn't already been claimed, then we reduce across the threadgroup.
    // Claimed slots are tracked by index, not by zeroing the input — leaves
    // the probs buffer untouched (it's `device const`).
    for (uint slot = 0; slot < k; ++slot) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;

        for (uint i = lid; i < V; i += lsize) {
            float p = float(probs[i]);
            // Skip already-claimed indices.
            bool claimed = false;
            for (uint c = 0; c < slot; ++c) {
                if (topk_idx[c] == i) { claimed = true; break; }
            }
            if (claimed) continue;
            if (p > best_v) {
                best_v = p;
                best_i = i;
            }
        }

        float m_simd = simd_max(best_v);
        uint  i_simd = (best_v == m_simd) ? best_i : 0xFFFFFFFFu;
        i_simd = simd_min(i_simd);

        if (simd_lane_id == 0) {
            partial_val[simd_group_id] = m_simd;
            partial_idx[simd_group_id] = i_simd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_group_id == 0) {
            float v = (simd_lane_id < simdgroups) ? partial_val[simd_lane_id] : -INFINITY;
            uint  i = (simd_lane_id < simdgroups) ? partial_idx[simd_lane_id] : 0xFFFFFFFFu;
            float m_all = simd_max(v);
            uint  i_all = (v == m_all) ? i : 0xFFFFFFFFu;
            i_all = simd_min(i_all);
            if (simd_lane_id == 0) {
                topk_val[slot] = m_all;
                topk_idx[slot] = i_all;
                topk_count     = slot + 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // -- Top-p truncation and sample, single-threaded (k <= 256 elements).
    if (lid == 0) {
        // Drop trailing invalid slots. When the working set k exceeds the
        // number of rankable entries (high temperature flattens ties; the tail
        // can exhaust before k slots fill), a slot's reduction yields a -INF
        // value / UINT_MAX index. Those sort last (descending by mass), so the
        // first invalid slot bounds the real count. An invalid distribution
        // can leave no candidates; the draw then reports the failure sentinel.
        uint kept = 0;
        while (kept < topk_count
               && topk_idx[kept] < V
               && isfinite(topk_val[kept])) {
            kept += 1;
        }
        // mlx-lm applies Top-P before Top-K. The probabilities still carry
        // their full-vocabulary normalization here, so comparing the raw
        // descending cumulative mass to top_p produces the same intersection
        // without sorting the entire vocabulary. If Top-64 holds less than
        // top_p mass, all 64 survive and Top-K is the limiting filter.
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            uint  cut = kept;
            for (uint i = 0; i < kept; ++i) {
                cum += topk_val[i];
                if (cum >= top_p) { cut = i + 1; break; }
            }
            kept = cut;
        }

        // Scaling every surviving weight by the same positive constant
        // leaves the categorical distribution unchanged and prevents pow(p,
        // 1/T) from underflowing every entry at low temperatures.
        const float probability_scale = kept > 0 && topk_val[0] > 0.0f
            ? topk_val[0] : 1.0f;
        // MLX applies temperature in categorical_sampling after both filters.
        for (uint i = 0; i < kept; ++i) {
            if (temperature != 1.0f) {
                topk_val[i] = pow(topk_val[i] / probability_scale, inv_temp);
            }
        }

        // Sum the reweighted surviving mass for inverse-CDF sampling.
        float surviving = 0.0f;
        for (uint i = 0; i < kept; ++i) surviving += topk_val[i];

        uint64_t rng = seed;
        // One xorshift step before sampling so identical seeds across calls
        // don't produce the same first draw when the seed is small (a few
        // bits short of full entropy on xorshift's first output).
        (void)xorshift64(rng);
        float u = uniform01(rng) * surviving;

        // Pick by walking the CDF until we cross u. With kept <= 256 this is
        // a tight loop and stays inside L1.
        // For a valid draw, default to the global argmax if rounding keeps
        // the CDF from crossing u. Invalid mass reports a failure instead.
        float run = 0.0f;
        const bool valid_draw = surviving > 0.0f && isfinite(surviving);
        uint  picked = valid_draw ? topk_idx[0] : 0xFFFFFFFFu;
        for (uint i = 0; valid_draw && i < kept; ++i) {
            run += topk_val[i];
            if (u <= run) { picked = topk_idx[i]; break; }
        }

        chosen = picked;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0) {
        out_token[0] = chosen;
    }
}

// Hierarchical top-K selection. Each reduction keeps at least K entries
// from each 1,024-entry tile so the final tile contains the exact top K.
inline bool sample_topk64_better(float lhs_value, uint lhs_index,
                                 float rhs_value, uint rhs_index) {
    return lhs_value > rhs_value
        || (lhs_value == rhs_value && lhs_index < rhs_index);
}

inline void sample_topk64_sort_tile(threadgroup float* values,
                                    threadgroup uint* indices,
                                    uint lid) {
    for (uint width = 2; width <= 1024; width <<= 1) {
        for (uint stride = width >> 1; stride > 0; stride >>= 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lid; i < 1024; i += 256) {
                uint partner = i ^ stride;
                if (partner <= i) continue;

                float lhs_value = values[i];
                uint lhs_index = indices[i];
                float rhs_value = values[partner];
                uint rhs_index = indices[partner];
                bool descending = (i & width) == 0;
                bool swap = descending
                    ? sample_topk64_better(rhs_value, rhs_index,
                                           lhs_value, lhs_index)
                    : sample_topk64_better(lhs_value, lhs_index,
                                           rhs_value, rhs_index);
                if (swap) {
                    values[i] = rhs_value;
                    indices[i] = rhs_index;
                    values[partner] = lhs_value;
                    indices[partner] = lhs_index;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void sample_topk64_stage1(
    device const half* probs [[buffer(0)]],
    device float* out_values [[buffer(1)]],
    device uint* out_indices [[buffer(2)]],
    constant uint& V [[buffer(3)]],
    constant uint& kept_per_tile [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float values[1024];
    threadgroup uint indices[1024];
    uint base = group * 1024;

    for (uint i = lid; i < 1024; i += 256) {
        uint source = base + i;
        bool valid = source < V;
        // The reference scan ignores NaN and -infinity, but ranks +infinity.
        half probability = valid ? probs[source] : half(-INFINITY);
        ushort bits = as_type<ushort>(probability);
        bool rankable = valid && (bits & 0x7FFFu) <= 0x7C00u && bits != 0xFC00u;
        values[i] = rankable ? float(probability) : -INFINITY;
        indices[i] = rankable ? source : 0xFFFFFFFFu;
    }
    sample_topk64_sort_tile(values, indices, lid);

    if (lid < kept_per_tile) {
        uint destination = group * kept_per_tile + lid;
        out_values[destination] = values[lid];
        out_indices[destination] = indices[lid];
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void sample_topk64_reduce(
    device const float* in_values [[buffer(0)]],
    device const uint* in_indices [[buffer(1)]],
    device float* out_values [[buffer(2)]],
    device uint* out_indices [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    constant uint& kept_per_tile [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float values[1024];
    threadgroup uint indices[1024];
    uint base = group * 1024;

    for (uint i = lid; i < 1024; i += 256) {
        uint source = base + i;
        bool valid = source < count;
        values[i] = valid ? in_values[source] : -INFINITY;
        indices[i] = valid ? in_indices[source] : 0xFFFFFFFFu;
    }
    sample_topk64_sort_tile(values, indices, lid);

    if (lid < kept_per_tile) {
        uint destination = group * kept_per_tile + lid;
        out_values[destination] = values[lid];
        out_indices[destination] = indices[lid];
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void sample_topk64_final(
    device const float* in_values [[buffer(0)]],
    device const uint* in_indices [[buffer(1)]],
    device uint* out_token [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant float& temperature [[buffer(4)]],
    constant float& top_p [[buffer(5)]],
    constant uint64_t& seed [[buffer(6)]],
    constant uint& top_k [[buffer(7)]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float values[1024];
    threadgroup uint indices[1024];

    for (uint i = lid; i < 1024; i += 256) {
        bool valid = i < count;
        values[i] = valid ? in_values[i] : -INFINITY;
        indices[i] = valid ? in_indices[i] : 0xFFFFFFFFu;
    }
    sample_topk64_sort_tile(values, indices, lid);

    if (lid == 0) {
        uint kept = 0;
        while (kept < min(top_k, 256u)
               && indices[kept] != 0xFFFFFFFFu
               && isfinite(values[kept])) {
            kept += 1;
        }

        if (top_p > 0.0f && top_p < 1.0f) {
            float cumulative = 0.0f;
            uint cut = kept;
            for (uint i = 0; i < kept; ++i) {
                cumulative += values[i];
                if (cumulative >= top_p) {
                    cut = i + 1;
                    break;
                }
            }
            kept = cut;
        }

        const float probability_scale = kept > 0 && values[0] > 0.0f
            ? values[0] : 1.0f;
        float inv_temperature = 1.0f / temperature;
        for (uint i = 0; i < kept; ++i) {
            if (temperature != 1.0f) {
                values[i] = pow(values[i] / probability_scale, inv_temperature);
            }
        }

        float surviving = 0.0f;
        for (uint i = 0; i < kept; ++i) surviving += values[i];
        uint64_t rng = seed;
        (void)xorshift64(rng);
        float u = uniform01(rng) * surviving;
        float running = 0.0f;
        const bool valid_draw = surviving > 0.0f && isfinite(surviving);
        uint picked = valid_draw ? indices[0] : 0xFFFFFFFFu;
        for (uint i = 0; valid_draw && i < kept; ++i) {
            running += values[i];
            if (u <= running) {
                picked = indices[i];
                break;
            }
        }
        out_token[0] = picked;
    }
}


// Fused greedy lm-head path. Eight SIMD groups each evaluate one INT4 row;
// a second dispatch reduces the per-threadgroup argmax summaries.
constant constexpr uint kLMHeadRowsPerTG = 8;
// The LM head decodes INT4 like the resident GEMV does, so it reads the same
// shared group size from quant_group.metal.
constant constexpr uint kLMHeadRowSummaryStride = 2;
constant uint FC_HEAD_D [[function_constant(10)]];
constant uint FC_HEAD_V [[function_constant(11)]];
constant bool FC_HEAD_USE_FC [[function_constant(13)]];

static inline uint lmhead_fc_d(constant uint& D) {
    return (is_function_constant_defined(FC_HEAD_USE_FC) &&
            FC_HEAD_USE_FC &&
            is_function_constant_defined(FC_HEAD_D)) ? FC_HEAD_D : D;
}

static inline uint lmhead_fc_v(constant uint& V) {
    return (is_function_constant_defined(FC_HEAD_USE_FC) &&
            FC_HEAD_USE_FC &&
            is_function_constant_defined(FC_HEAD_V)) ? FC_HEAD_V : V;
}

inline float lmhead_int4_gemv_row_simd_dev(device const uint8_t*    W,
                                           device const bfloat*     scales,
                                           device const bfloat*     biases,
                                           device const half*       x,
                                           uint row,
                                           uint D,
                                           uint lane) {
    const uint G = quant_group_size();
    const uint n_groups  = D / G;
    const uint row_bytes = D / 2u;
    device const uint8_t* W_row = W      + uint(row) * row_bytes;
    device const bfloat*  s_row = scales + uint(row) * n_groups;
    device const bfloat*  b_row = biases + uint(row) * n_groups;

    float acc = 0.0f;
    // See dequant_int4.metal: a 128-byte block spans 256/G groups, and G/8
    // lanes cover one group.
    const uint groups_per_block = 256u / G;
    const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
    const uint full_blocks = n_groups / groups_per_block;
    for (uint blk = 0; blk < full_blocks; ++blk) {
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
    return simd_sum(acc);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void lm_head_greedy_int4_rows_chunk_raw(
    device const half*    x_normed     [[buffer(0)]],
    device const uint8_t* W            [[buffer(1)]],
    device const bfloat*  scales       [[buffer(2)]],
    device const bfloat*  biases       [[buffer(3)]],
    device       float*   summaries    [[buffer(4)]],
    constant     uint&    D            [[buffer(5)]],
    constant     uint&    V            [[buffer(6)]],
    uint  tg_idx         [[threadgroup_position_in_grid]],
    uint  simd_lane_id   [[thread_index_in_simdgroup]],
    uint  simd_group_id  [[simdgroup_index_in_threadgroup]],
    uint  simdgroups     [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial_v[kLogitMaxSimdGroups];
    threadgroup uint partial_i[kLogitMaxSimdGroups];
    const uint DD = lmhead_fc_d(D);
    const uint VV = lmhead_fc_v(V);

    const uint row = tg_idx * kLMHeadRowsPerTG + simd_group_id;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;

    if (row < VV) {
        float z = lmhead_int4_gemv_row_simd_dev(W, scales, biases,
                                                x_normed, row, DD, simd_lane_id);
        if (simd_lane_id == 0 && isfinite(z)) {
            best_v = z;
            best_i = row;
        }
    }

    if (simd_lane_id == 0) {
        partial_v[simd_group_id] = best_v;
        partial_i[simd_group_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        const bool active = simd_lane_id < simdgroups;
        const float v = active ? partial_v[simd_lane_id] : -INFINITY;
        const uint idx = active ? partial_i[simd_lane_id] : 0xFFFFFFFFu;
        const float v_all = simd_max(v);
        uint i_all = (v == v_all) ? idx : 0xFFFFFFFFu;
        i_all = simd_min(i_all);
        if (simd_lane_id == 0) {
            device float* slot = summaries + tg_idx * kLMHeadRowSummaryStride;
            slot[0] = v_all;
            slot[1] = as_type<float>(i_all);
        }
    }
}

// Two-rows-per-SIMD variant of `lm_head_greedy_int4_rows_chunk_raw`: shares
// `x_normed` loads and affine bias sums across pairs of vocab rows (16 rows/TG),
// reaching ~97 GB/s on M2 with bit-for-bit identical dot products and tie-breaks.
[[kernel, max_total_threads_per_threadgroup(256)]]
void lm_head_greedy_int4_rows_chunk_r2(
    device const half*    x_normed     [[buffer(0)]],
    device const uint8_t* W            [[buffer(1)]],
    device const bfloat*  scales       [[buffer(2)]],
    device const bfloat*  biases       [[buffer(3)]],
    device       float*   summaries    [[buffer(4)]],
    constant     uint&    D            [[buffer(5)]],
    constant     uint&    V            [[buffer(6)]],
    uint  tg_idx         [[threadgroup_position_in_grid]],
    uint  simd_lane_id   [[thread_index_in_simdgroup]],
    uint  simd_group_id  [[simdgroup_index_in_threadgroup]],
    uint  simdgroups     [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial_v[kLogitMaxSimdGroups];
    threadgroup uint partial_i[kLogitMaxSimdGroups];
    const uint DD = lmhead_fc_d(D);
    const uint VV = lmhead_fc_v(V);

    const uint row0 = (tg_idx * kLMHeadRowsPerTG + simd_group_id) * 2u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;

    if (row0 < VV) {
        const bool has1 = (row0 + 1u) < VV;
        const uint G = quant_group_size();
        const uint n_groups  = DD / G;
        const uint row_bytes = DD / 2u;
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
            const uint byte_base = blk * 128u + simd_lane_id * 4u;
            const uint g = blk * groups_per_block + (simd_lane_id >> lane_shift);
            const uint elem = byte_base * 2u;
            const half4 xa = *((device const half4*)(x_normed + elem));
            const half4 xb = *((device const half4*)(x_normed + elem + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            {
                const uint w4 = int4_load_w4(W0 + byte_base);
                float dot = 0.0f;
                dot = fma(float(w4 & 0x0Fu), e0, dot); dot = fma(float((w4 >> 4) & 0x0Fu), e1, dot);
                dot = fma(float((w4 >> 8) & 0x0Fu), e2, dot); dot = fma(float((w4 >> 12) & 0x0Fu), e3, dot);
                dot = fma(float((w4 >> 16) & 0x0Fu), e4, dot); dot = fma(float((w4 >> 20) & 0x0Fu), e5, dot);
                dot = fma(float((w4 >> 24) & 0x0Fu), e6, dot); dot = fma(float(w4 >> 28), e7, dot);
                a0 = fma(float(S0[g]), dot, a0);
                a0 = fma(float(B0[g]), sum, a0);
            }
            {
                const uint w4 = int4_load_w4(W1 + byte_base);
                float dot = 0.0f;
                dot = fma(float(w4 & 0x0Fu), e0, dot); dot = fma(float((w4 >> 4) & 0x0Fu), e1, dot);
                dot = fma(float((w4 >> 8) & 0x0Fu), e2, dot); dot = fma(float((w4 >> 12) & 0x0Fu), e3, dot);
                dot = fma(float((w4 >> 16) & 0x0Fu), e4, dot); dot = fma(float((w4 >> 20) & 0x0Fu), e5, dot);
                dot = fma(float((w4 >> 24) & 0x0Fu), e6, dot); dot = fma(float(w4 >> 28), e7, dot);
                a1 = fma(float(S1[g]), dot, a1);
                a1 = fma(float(B1[g]), sum, a1);
            }
        }
        for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
            if (simd_lane_id >= G / 2u) continue;
            const float x0 = float(x_normed[g * G + simd_lane_id * 2u]);
            const float x1 = float(x_normed[g * G + simd_lane_id * 2u + 1u]);
            const float sum = x0 + x1;
            const uint8_t b0 = W0[g * (G / 2u) + simd_lane_id];
            a0 = fma(float(S0[g]), fma(float(uint(b0 >> 4)), x1, float(uint(b0 & 0x0Fu)) * x0), a0);
            a0 = fma(float(B0[g]), sum, a0);
            const uint8_t b1 = W1[g * (G / 2u) + simd_lane_id];
            a1 = fma(float(S1[g]), fma(float(uint(b1 >> 4)), x1, float(uint(b1 & 0x0Fu)) * x0), a1);
            a1 = fma(float(B1[g]), sum, a1);
        }
        const float z0 = simd_sum(a0);
        const float z1 = simd_sum(a1);
        if (simd_lane_id == 0) {
            if (isfinite(z0)) {
                best_v = z0;
                best_i = row0;
            }
            if (has1 && isfinite(z1) && z1 > best_v) {
                best_v = z1;
                best_i = row0 + 1u;
            }
        }
    }

    if (simd_lane_id == 0) {
        partial_v[simd_group_id] = best_v;
        partial_i[simd_group_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        const bool active = simd_lane_id < simdgroups;
        const float v = active ? partial_v[simd_lane_id] : -INFINITY;
        const uint idx = active ? partial_i[simd_lane_id] : 0xFFFFFFFFu;
        const float v_all = simd_max(v);
        uint i_all = (v == v_all) ? idx : 0xFFFFFFFFu;
        i_all = simd_min(i_all);
        if (simd_lane_id == 0) {
            device float* slot = summaries + tg_idx * kLMHeadRowSummaryStride;
            slot[0] = v_all;
            slot[1] = as_type<float>(i_all);
        }
    }
}

// Four-rows-per-SIMD variant of `lm_head_greedy_int4_rows_chunk_raw`: shares
// `x_normed` loads, half->float conversions, and `sum` across 4 vocab rows per
// SIMDgroup (32 rows/TG) and halves `rowSummariesBuffer` reduction work.
// Preserves exact per-row FMA order and lower-index tie-breaking.
[[kernel, max_total_threads_per_threadgroup(256)]]
void lm_head_greedy_int4_rows_chunk_r4(
    device const half*    x_normed     [[buffer(0)]],
    device const uint8_t* W            [[buffer(1)]],
    device const bfloat*  scales       [[buffer(2)]],
    device const bfloat*  biases       [[buffer(3)]],
    device       float*   summaries    [[buffer(4)]],
    constant     uint&    D            [[buffer(5)]],
    constant     uint&    V            [[buffer(6)]],
    uint  tg_idx         [[threadgroup_position_in_grid]],
    uint  simd_lane_id   [[thread_index_in_simdgroup]],
    uint  simd_group_id  [[simdgroup_index_in_threadgroup]],
    uint  simdgroups     [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial_v[kLogitMaxSimdGroups];
    threadgroup uint partial_i[kLogitMaxSimdGroups];
    const uint DD = lmhead_fc_d(D);
    const uint VV = lmhead_fc_v(V);

    const uint row0 = (tg_idx * kLMHeadRowsPerTG + simd_group_id) * 4u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;

    if (row0 < VV) {
        const uint r1 = min(row0 + 1u, VV - 1u);
        const uint r2 = min(row0 + 2u, VV - 1u);
        const uint r3 = min(row0 + 3u, VV - 1u);
        const uint G = quant_group_size();
        const uint n_groups  = DD / G;
        const uint row_bytes = DD / 2u;
        const uint groups_per_block = 256u / G;
        const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
        const uint full_blocks = n_groups / groups_per_block;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint blk = 0; blk < full_blocks; ++blk) {
            const uint byte_base = blk * 128u + simd_lane_id * 4u;
            const uint g = blk * groups_per_block + (simd_lane_id >> lane_shift);
            const uint elem = byte_base * 2u;
            const half4 xa = *((device const half4*)(x_normed + elem));
            const half4 xb = *((device const half4*)(x_normed + elem + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            {
                const uint w4 = int4_load_w4(W + row0 * row_bytes + byte_base);
                float dot = 0.0f;
                dot = fma(float(w4 & 0x0Fu), e0, dot); dot = fma(float((w4 >> 4) & 0x0Fu), e1, dot);
                dot = fma(float((w4 >> 8) & 0x0Fu), e2, dot); dot = fma(float((w4 >> 12) & 0x0Fu), e3, dot);
                dot = fma(float((w4 >> 16) & 0x0Fu), e4, dot); dot = fma(float((w4 >> 20) & 0x0Fu), e5, dot);
                dot = fma(float((w4 >> 24) & 0x0Fu), e6, dot); dot = fma(float(w4 >> 28), e7, dot);
                a0 = fma(float(scales[row0 * n_groups + g]), dot, a0);
                a0 = fma(float(biases[row0 * n_groups + g]), sum, a0);
            }
            {
                const uint w4 = int4_load_w4(W + r1 * row_bytes + byte_base);
                float dot = 0.0f;
                dot = fma(float(w4 & 0x0Fu), e0, dot); dot = fma(float((w4 >> 4) & 0x0Fu), e1, dot);
                dot = fma(float((w4 >> 8) & 0x0Fu), e2, dot); dot = fma(float((w4 >> 12) & 0x0Fu), e3, dot);
                dot = fma(float((w4 >> 16) & 0x0Fu), e4, dot); dot = fma(float((w4 >> 20) & 0x0Fu), e5, dot);
                dot = fma(float((w4 >> 24) & 0x0Fu), e6, dot); dot = fma(float(w4 >> 28), e7, dot);
                a1 = fma(float(scales[r1 * n_groups + g]), dot, a1);
                a1 = fma(float(biases[r1 * n_groups + g]), sum, a1);
            }
            {
                const uint w4 = int4_load_w4(W + r2 * row_bytes + byte_base);
                float dot = 0.0f;
                dot = fma(float(w4 & 0x0Fu), e0, dot); dot = fma(float((w4 >> 4) & 0x0Fu), e1, dot);
                dot = fma(float((w4 >> 8) & 0x0Fu), e2, dot); dot = fma(float((w4 >> 12) & 0x0Fu), e3, dot);
                dot = fma(float((w4 >> 16) & 0x0Fu), e4, dot); dot = fma(float((w4 >> 20) & 0x0Fu), e5, dot);
                dot = fma(float((w4 >> 24) & 0x0Fu), e6, dot); dot = fma(float(w4 >> 28), e7, dot);
                a2 = fma(float(scales[r2 * n_groups + g]), dot, a2);
                a2 = fma(float(biases[r2 * n_groups + g]), sum, a2);
            }
            {
                const uint w4 = int4_load_w4(W + r3 * row_bytes + byte_base);
                float dot = 0.0f;
                dot = fma(float(w4 & 0x0Fu), e0, dot); dot = fma(float((w4 >> 4) & 0x0Fu), e1, dot);
                dot = fma(float((w4 >> 8) & 0x0Fu), e2, dot); dot = fma(float((w4 >> 12) & 0x0Fu), e3, dot);
                dot = fma(float((w4 >> 16) & 0x0Fu), e4, dot); dot = fma(float((w4 >> 20) & 0x0Fu), e5, dot);
                dot = fma(float((w4 >> 24) & 0x0Fu), e6, dot); dot = fma(float(w4 >> 28), e7, dot);
                a3 = fma(float(scales[r3 * n_groups + g]), dot, a3);
                a3 = fma(float(biases[r3 * n_groups + g]), sum, a3);
            }
        }
        for (uint g = full_blocks * groups_per_block; g < n_groups; ++g) {
            if (simd_lane_id >= G / 2u) continue;
            const float x0 = float(x_normed[g * G + simd_lane_id * 2u]);
            const float x1 = float(x_normed[g * G + simd_lane_id * 2u + 1u]);
            const float sum = x0 + x1;
            const uint off = g * (G / 2u) + simd_lane_id;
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
        const float z0 = simd_sum(a0);
        const float z1 = simd_sum(a1);
        const float z2 = simd_sum(a2);
        const float z3 = simd_sum(a3);
        if (simd_lane_id == 0) {
            if (isfinite(z0)) {
                best_v = z0;
                best_i = row0;
            }
            if ((row0 + 1u) < VV && isfinite(z1) && z1 > best_v) {
                best_v = z1;
                best_i = row0 + 1u;
            }
            if ((row0 + 2u) < VV && isfinite(z2) && z2 > best_v) {
                best_v = z2;
                best_i = row0 + 2u;
            }
            if ((row0 + 3u) < VV && isfinite(z3) && z3 > best_v) {
                best_v = z3;
                best_i = row0 + 3u;
            }
        }
    }

    if (simd_lane_id == 0) {
        partial_v[simd_group_id] = best_v;
        partial_i[simd_group_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        const bool active = simd_lane_id < simdgroups;
        const float v = active ? partial_v[simd_lane_id] : -INFINITY;
        const uint idx = active ? partial_i[simd_lane_id] : 0xFFFFFFFFu;
        const float v_all = simd_max(v);
        uint i_all = (v == v_all) ? idx : 0xFFFFFFFFu;
        i_all = simd_min(i_all);
        if (simd_lane_id == 0) {
            device float* slot = summaries + tg_idx * kLMHeadRowSummaryStride;
            slot[0] = v_all;
            slot[1] = as_type<float>(i_all);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void lm_head_greedy_int4_rows_reduce(
    device const float*   summaries    [[buffer(0)]],
    device       uint*    out_token    [[buffer(1)]],
    constant     uint&    row_groups   [[buffer(2)]],
    uint  lid            [[thread_position_in_threadgroup]],
    uint  lsize          [[threads_per_threadgroup]],
    uint  simd_lane_id   [[thread_index_in_simdgroup]],
    uint  simd_group_id  [[simdgroup_index_in_threadgroup]],
    uint  simdgroups     [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial_v[kLogitMaxSimdGroups];
    threadgroup uint  partial_i[kLogitMaxSimdGroups];

    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = lid; i < row_groups; i += lsize) {
        device const float* slot = summaries + i * kLMHeadRowSummaryStride;
        const float v = slot[0];
        const uint idx = as_type<uint>(slot[1]);
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    float v_simd = simd_max(best_v);
    uint i_simd = (best_v == v_simd) ? best_i : 0xFFFFFFFFu;
    i_simd = simd_min(i_simd);

    if (simd_lane_id == 0) {
        partial_v[simd_group_id] = v_simd;
        partial_i[simd_group_id] = i_simd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        const bool active = simd_lane_id < simdgroups;
        const float v = active ? partial_v[simd_lane_id] : -INFINITY;
        const uint idx = active ? partial_i[simd_lane_id] : 0xFFFFFFFFu;
        const float v_all = simd_max(v);
        uint i_all = (v == v_all) ? idx : 0xFFFFFFFFu;
        i_all = simd_min(i_all);
        if (simd_lane_id == 0) {
            out_token[0] = i_all;
        }
    }
}

// Block variant of the fused head. `tg_idx.y` selects a hidden row while the
// x dimension still partitions the vocabulary rows. Every row gets its own
// summary range, so all candidate argmaxes stay on the GPU.
[[kernel, max_total_threads_per_threadgroup(256)]]
void lm_head_greedy_int4_block_rows_raw(
    device const half*    x_normed     [[buffer(0)]],
    device const uint8_t* W            [[buffer(1)]],
    device const bfloat*  scales       [[buffer(2)]],
    device const bfloat*  biases       [[buffer(3)]],
    device       float*   summaries    [[buffer(4)]],
    constant     uint&    D            [[buffer(5)]],
    constant     uint&    V            [[buffer(6)]],
    constant     uint&    row_count    [[buffer(7)]],
    uint3 tg_idx         [[threadgroup_position_in_grid]],
    uint  simd_lane_id   [[thread_index_in_simdgroup]],
    uint  simd_group_id  [[simdgroup_index_in_threadgroup]],
    uint  simdgroups     [[simdgroups_per_threadgroup]])
{
    threadgroup float partial_v[kLogitMaxSimdGroups];
    threadgroup uint partial_i[kLogitMaxSimdGroups];
    const uint DD = lmhead_fc_d(D);
    const uint VV = lmhead_fc_v(V);
    const uint batch = tg_idx.y;
    const uint row = tg_idx.x * kLMHeadRowsPerTG + simd_group_id;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;

    if (batch < row_count && row < VV) {
        device const half* x = x_normed + batch * DD;
        float z = lmhead_int4_gemv_row_simd_dev(
            W, scales, biases, x, row, DD, simd_lane_id);
        if (simd_lane_id == 0 && isfinite(z)) {
            best_v = z;
            best_i = row;
        }
    }

    if (simd_lane_id == 0) {
        partial_v[simd_group_id] = best_v;
        partial_i[simd_group_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        const bool active = simd_lane_id < simdgroups;
        const float v = active ? partial_v[simd_lane_id] : -INFINITY;
        const uint idx = active ? partial_i[simd_lane_id] : 0xFFFFFFFFu;
        const float v_all = simd_max(v);
        uint i_all = (v == v_all) ? idx : 0xFFFFFFFFu;
        i_all = simd_min(i_all);
        if (simd_lane_id == 0) {
            device float* slot = summaries
                + (batch * ((VV + kLMHeadRowsPerTG - 1) / kLMHeadRowsPerTG)
                   + tg_idx.x) * kLMHeadRowSummaryStride;
            slot[0] = v_all;
            slot[1] = as_type<float>(i_all);
        }
    }
}

// The block head with one weight read for every hidden row. The raw variant
// above gives each row its own threadgroups, so a block of N rows read the
// whole head N times. Here each SIMD group walks one vocabulary row and
// applies every chunk it loads to all `FC_HEAD_BLOCK_ROWS` hidden rows, each
// accumulating in exactly `lmhead_int4_gemv_row_simd_dev`'s order, and writes
// the same per-row summaries, so the reduce and its result are unchanged.
constant uint FC_HEAD_BLOCK_ROWS [[function_constant(14)]];
constant constexpr uint kLMHeadMaxBlockRows = 8;

[[kernel, max_total_threads_per_threadgroup(256)]]
void lm_head_greedy_int4_block_rows_shared(
    device const half*    x_normed     [[buffer(0)]],
    device const uint8_t* W            [[buffer(1)]],
    device const bfloat*  scales       [[buffer(2)]],
    device const bfloat*  biases       [[buffer(3)]],
    device       float*   summaries    [[buffer(4)]],
    constant     uint&    D            [[buffer(5)]],
    constant     uint&    V            [[buffer(6)]],
    constant     uint&    row_count    [[buffer(7)]],
    uint  tg_idx         [[threadgroup_position_in_grid]],
    uint  lane           [[thread_index_in_simdgroup]],
    uint  simd_group_id  [[simdgroup_index_in_threadgroup]],
    uint  simdgroups     [[simdgroups_per_threadgroup]])
{
    threadgroup float partial_v[kLMHeadMaxBlockRows][kLogitMaxSimdGroups];
    threadgroup uint partial_i[kLMHeadMaxBlockRows][kLogitMaxSimdGroups];
    const uint R = min(FC_HEAD_BLOCK_ROWS, kLMHeadMaxBlockRows);
    const uint DD = lmhead_fc_d(D);
    const uint VV = lmhead_fc_v(V);
    const uint row = tg_idx * kLMHeadRowsPerTG + simd_group_id;

    float acc[kLMHeadMaxBlockRows];
    for (uint r = 0; r < kLMHeadMaxBlockRows; ++r) acc[r] = 0.0f;
    if (row < VV) {
        const uint G = quant_group_size();
        const uint n_groups  = DD / G;
        const uint row_bytes = DD / 2u;
        device const uint8_t* W_row = W      + uint(row) * row_bytes;
        device const bfloat*  s_row = scales + uint(row) * n_groups;
        device const bfloat*  b_row = biases + uint(row) * n_groups;
        const uint groups_per_block = 256u / G;
        const uint lane_shift = (G == 64u) ? 3u : ((G == 32u) ? 2u : 1u);
        const uint full_blocks = n_groups / groups_per_block;
        for (uint blk = 0; blk < full_blocks; ++blk) {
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
                device const half* x = x_normed + r * DD;
                const half4 xa = *((device const half4*)(x + elem));
                const half4 xb = *((device const half4*)(x + elem + 4u));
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
                device const half* x = x_normed + r * DD;
                const float x0 = float(x[g * G + lane * 2u]);
                const float x1 = float(x[g * G + lane * 2u + 1u]);
                float dot = fma(float(uint(byte & 0x0Fu)), x0, 0.0f);
                dot = fma(float(uint(byte >> 4)), x1, dot);
                const float sum = x0 + x1;
                acc[r] = fma(s, dot, acc[r]);
                acc[r] = fma(b, sum, acc[r]);
            }
        }
    }

    for (uint r = 0; r < R; ++r) {
        const float z = simd_sum(acc[r]);
        if (lane == 0) {
            const bool keep = row < VV && isfinite(z);
            partial_v[r][simd_group_id] = keep ? z : -INFINITY;
            partial_i[r][simd_group_id] = keep ? row : 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        const bool active = lane < simdgroups;
        for (uint r = 0; r < R; ++r) {
            const float v = active ? partial_v[r][lane] : -INFINITY;
            const uint idx = active ? partial_i[r][lane] : 0xFFFFFFFFu;
            const float v_all = simd_max(v);
            uint i_all = (v == v_all) ? idx : 0xFFFFFFFFu;
            i_all = simd_min(i_all);
            if (lane == 0) {
                device float* slot = summaries
                    + (r * ((VV + kLMHeadRowsPerTG - 1) / kLMHeadRowsPerTG) + tg_idx)
                        * kLMHeadRowSummaryStride;
                slot[0] = v_all;
                slot[1] = as_type<float>(i_all);
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void lm_head_greedy_int4_block_rows_reduce(
    device const float* summaries    [[buffer(0)]],
    device       uint* out_tokens    [[buffer(1)]],
    constant     uint& row_groups   [[buffer(2)]],
    uint batch            [[threadgroup_position_in_grid]],
    uint lid              [[thread_position_in_threadgroup]],
    uint lsize            [[threads_per_threadgroup]],
    uint simd_lane_id     [[thread_index_in_simdgroup]],
    uint simd_group_id    [[simdgroup_index_in_threadgroup]],
    uint simdgroups       [[simdgroups_per_threadgroup]])
{
    threadgroup float partial_v[kLogitMaxSimdGroups];
    threadgroup uint partial_i[kLogitMaxSimdGroups];
    const device float* base = summaries + batch * row_groups
        * kLMHeadRowSummaryStride;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = lid; i < row_groups; i += lsize) {
        const device float* slot = base + i * kLMHeadRowSummaryStride;
        const float v = slot[0];
        const uint idx = as_type<uint>(slot[1]);
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    const float v_simd = simd_max(best_v);
    const uint i_simd = simd_min(
        (best_v == v_simd) ? best_i : 0xFFFFFFFFu);
    if (simd_lane_id == 0) {
        partial_v[simd_group_id] = v_simd;
        partial_i[simd_group_id] = i_simd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        const bool active = simd_lane_id < simdgroups;
        const float v = active ? partial_v[simd_lane_id] : -INFINITY;
        const uint idx = active ? partial_i[simd_lane_id] : 0xFFFFFFFFu;
        const float v_all = simd_max(v);
        const uint i_all = simd_min(
            (v == v_all) ? idx : 0xFFFFFFFFu);
        if (simd_lane_id == 0) {
            out_tokens[batch] = i_all;
        }
    }
}
