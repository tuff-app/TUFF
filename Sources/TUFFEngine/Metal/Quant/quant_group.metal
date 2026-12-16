#include <metal_stdlib>
using namespace metal;

// ============================================================================
// quant_group — affine quantization constants shared across shader modules.
//
// The runtime library is one concatenated translation unit, so a function
// constant can only be declared once. This module is compiled first and owns
// the declarations; dequant_int4.metal and moe.metal read them.
//
// Group size is 64 for every checkpoint in the lineup except Qwen3.8 Flash
// Next, which is quantized at 32 — a requirement rather than a preference,
// since its n-gram PLE rows are 160 values wide and 160 is not divisible by
// 64. Leaving the constant undefined selects the historical 64, so the
// shipping models compile to exactly what they did before it became variable.
// ============================================================================

constant constexpr uint kQuantGroupSizeDefault = 64;
constant uint FC_QUANT_GROUP [[function_constant(100)]];

static inline uint quant_group_size() {
    return is_function_constant_defined(FC_QUANT_GROUP) ? FC_QUANT_GROUP
                                                        : kQuantGroupSizeDefault;
}

static inline uint affine_code(device const uint8_t* row, uint index, uint bits) {
    const uint bit = index * bits;
    const uint shift = bit & 7u;
    uint word = uint(row[bit >> 3]);
    if (shift + bits > 8u) word |= uint(row[(bit >> 3) + 1u]) << 8;
    return (word >> shift) & ((1u << bits) - 1u);
}

// Shift mapping a SIMD lane (8 values per lane, 256 per 32-lane simdgroup)
// to its quantization group index within a 256-value block: G/8 lanes per
// group, so 16->1, 32->2, 64->3, 128->4, 256->5.
static inline uint quant_group_lane_shift(uint G) {
    return ctz(G) - 3u;
}

// Routed experts one token can select. Eight until Qwen3.8 Flash Next, which
// routes ten of its 512. The blob array is sized for the largest supported;
// the active count is specialized so the eight-expert path keeps its
// constant-folded loop bounds.
constant constexpr uint kMaxStreamedExperts = 16;
constant constexpr uint kStreamedExpertsDefault = 8;
constant uint FC_STREAMED_EXPERTS [[function_constant(101)]];

static inline uint streamed_expert_count() {
    return is_function_constant_defined(FC_STREAMED_EXPERTS)
        ? FC_STREAMED_EXPERTS : kStreamedExpertsDefault;
}

// When true, the caller guarantees every INT4 weight row starts on a 4-byte
// boundary (`weightsOffset % 4 == 0`), so 4-byte weight chunks can be read
// with a single aligned 32-bit `uint` load (~93-97 GB/s on Apple M2) instead
// of unaligned 16-bit loads (~56 GB/s).
constant bool FC_INT4_ALIGNED4 [[function_constant(29)]];

static inline bool int4_is_aligned4() {
    return is_function_constant_defined(FC_INT4_ALIGNED4) && FC_INT4_ALIGNED4;
}

static inline uint int4_load_w4(device const uint8_t* ptr) {
    if (int4_is_aligned4()) {
        return *(device const uint*)ptr;
    }
    const ushort2 wp = *(device const packed_ushort2*)ptr;
    return uint(wp.x) | (uint(wp.y) << 16);
}
