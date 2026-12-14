#include <metal_stdlib>
using namespace metal;

#if defined(__HAVE_TENSOR__)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// Fixed at 64, unlike the decode kernels. This module is compiled as its own
// private library, where a function constant would force every pipeline
// through the specialized-function API, and it is only reached from chunked
// prefill — which Qwen4-Exp does not use yet. It follows when prefill does.
constant constexpr uint kW4A8GroupSize = 64;

constant constexpr int kMPPAffineTileM = 64;
constant constexpr int kMPPAffineTileN = 32;
constant constexpr int kMPPAffineTileK = 64;

template <uint Bits> struct MPPAffineCodeWord { typedef ulong type; };
template <> struct MPPAffineCodeWord<2u> { typedef uint type; };
template <> struct MPPAffineCodeWord<3u> { typedef uint type; };
template <> struct MPPAffineCodeWord<4u> { typedef uint type; };

template <uint Bits>
static inline void mpp_affine_codes8(device const uint8_t* p, thread float4& low, thread float4& high) {
    typedef typename MPPAffineCodeWord<Bits>::type W;
    W packed = 0;
    for (uint i = 0; i < Bits; ++i) packed |= W(p[i]) << (8u * i);
    constexpr uint mask = (1u << Bits) - 1u;
    low = float4(float(uint(packed) & mask), float(uint(packed >> Bits) & mask),
                 float(uint(packed >> (2u * Bits)) & mask), float(uint(packed >> (3u * Bits)) & mask));
    high = float4(float(uint(packed >> (4u * Bits)) & mask), float(uint(packed >> (5u * Bits)) & mask),
                  float(uint(packed >> (6u * Bits)) & mask), float(uint(packed >> (7u * Bits)) & mask));
}

template <uint Bits>
static inline uint mpp_affine_code(device const uint8_t* row, uint index) {
    const uint bit = index * Bits;
    const uint shift = bit & 7u;
    uint word = uint(row[bit >> 3]);
    if (shift + Bits > 8u) word |= uint(row[(bit >> 3) + 1u]) << 8;
    return (word >> shift) & ((1u << Bits) - 1u);
}

kernel void mpp_prefill_affine_threadgroup_f16(
    device const uint8_t* packedWeights [[buffer(0)]],
    device const bfloat* scales         [[buffer(1)]],
    device const bfloat* biases         [[buffer(2)]],
    device half* activations            [[buffer(3)]],
    device half* output                 [[buffer(4)]],
    constant uint& M                    [[buffer(5)]],
    constant uint& N                    [[buffer(6)]],
    constant uint& K                    [[buffer(7)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint3 lid3                          [[thread_position_in_threadgroup]],
    uint3 threads3                      [[threads_per_threadgroup]]) {
    constexpr auto descriptor = matmul2d_descriptor(
        kMPPAffineTileM, kMPPAffineTileN, kMPPAffineTileK,
        false, true, false);
    matmul2d<descriptor, execution_simdgroups<4>> operation;

    using device_half_tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    threadgroup half weightTile[kMPPAffineTileN * kMPPAffineTileK];
    threadgroup_half_tensor tileB(
        weightTile,
        dextents<int32_t, 2>(kMPPAffineTileK, kMPPAffineTileN),
        array<int32_t, 2>({1, kMPPAffineTileK}));
    device_half_tensor firstA(
        activations,
        dextents<int32_t, 2>(kMPPAffineTileK, M),
        array<int32_t, 2>({1, int32_t(K)}));
    auto firstTileA = firstA.slice(
        0,
        int32_t(tgid.y) * kMPPAffineTileM);
    auto accumulator = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    auto groupProduct = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        accumulator[element] = 0.0f;
    }

    const uint rowBytes = K / 2u;
    const uint groupsPerRow = K / kW4A8GroupSize;
    const uint lid = lid3.x;
    const uint threads = threads3.x;
    for (uint group = 0; group < groupsPerRow; ++group) {
        for (int element = 0; element < groupProduct.get_capacity(); ++element) {
            groupProduct[element] = 0.0f;
        }
        for (uint linear = lid;
             linear < uint(kMPPAffineTileN * kMPPAffineTileK);
             linear += threads) {
            const uint localN = linear / uint(kMPPAffineTileK);
            const uint localK = linear % uint(kMPPAffineTileK);
            const uint globalN = tgid.x * uint(kMPPAffineTileN) + localN;
            if (globalN < N) {
                const uint globalK = group * uint(kMPPAffineTileK) + localK;
                const uint8_t packed = packedWeights[globalN * rowBytes + (globalK >> 1)];
                const uint q = (globalK & 1u) == 0u
                    ? uint(packed & 0x0fu)
                    : uint(packed >> 4);
                const float scale = float(scales[globalN * groupsPerRow + group]);
                const float bias = float(biases[globalN * groupsPerRow + group]);
                weightTile[linear] = half(fma(float(q), scale, bias));
            } else {
                weightTile[linear] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device_half_tensor groupA(
            activations + group * uint(kMPPAffineTileK),
            dextents<int32_t, 2>(kMPPAffineTileK, M),
            array<int32_t, 2>({1, int32_t(K)}));
        auto tileA = groupA.slice(
            0,
            int32_t(tgid.y) * kMPPAffineTileM);
        operation.run(tileA, tileB, groupProduct);
        for (int element = 0; element < accumulator.get_capacity(); ++element) {
            accumulator[element] += groupProduct[element];
        }
        // TensorOps does not make threadgroup-memory lifetime visible across
        // SIMD groups; keep the next group from overwriting B while another
        // SIMD group can still be consuming the current tile.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        if (!accumulator.is_valid_element(element)) continue;
        const auto position = accumulator.get_multidimensional_index(element);
        const uint globalN = tgid.x * uint(kMPPAffineTileN) + uint(position[0]);
        const uint globalM = tgid.y * uint(kMPPAffineTileM) + uint(position[1]);
        if (globalM < M && globalN < N) {
            output[globalM * N + globalN] = half(accumulator[element]);
        }
    }
}

// The tiled MPP matmul for every affine layout TUFF ships: INT4 at group 32
// (Qwen 3.8 Flash Next) or 64, and INT8 at group 64 (Gemma 4 12B and MiniMax
// M2.7 dense and shared MLPs). Each thread dequantizes 8 consecutive weights of
// a 64-wide K tile from one 4- or 8-byte run and one scale and bias, so a
// group smaller than the tile needs no second pass, and the matmul accumulates
// in place across K tiles. TileM is 64, 32, 16 or 8: routed experts see a
// handful of rows each, and a 64-row tile would spend most of its matmul on
// padding. On a 16 GB M2 the smaller tiles run a 26B expert's 16 rows 3.4x and
// Qwen 3.6's 8 rows 4.4x faster than the 64-row tile. Output is Y[M, N] = X[M, K] * W[N, K]^T,
// the layout of the INT4 group-64 kernel above, which stays as it is.
//
// TileK is the K depth of one dequantized tile and one matmul call. The
// 128 x 16 tile with a 256-deep K step serves whole 128-row blocks of a
// prefill chunk: on a 16 GB M2 it runs the dense projections 10-15% faster
// than the 64 x 32 x 64 tile. Every output still accumulates its products in
// ascending K order into one FP32 accumulator, and the results matched the
// 64-row tile bit for bit on that GPU.
template <uint Bits, uint GroupSize, int TileM, int TileN, int TileK = kMPPAffineTileK,
          typename ScaleT = bfloat>
static inline void mpp_prefill_affine_qmm_f16_impl(
    device const uint8_t* packedWeights,
    device const ScaleT* scales,
    device const ScaleT* biases,
    device half* activations,
    device half* output,
    uint M, uint N, uint K,
    uint3 tgid, uint lid, uint threads,
    threadgroup half* weightTile) {
    constexpr auto descriptor = matmul2d_descriptor(
        TileM, TileN, TileK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<4>> operation;

    using device_half_tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    threadgroup_half_tensor tileB(
        weightTile,
        dextents<int32_t, 2>(TileK, TileN),
        array<int32_t, 2>({1, TileK}));
    device_half_tensor firstA(
        activations,
        dextents<int32_t, 2>(TileK, M),
        array<int32_t, 2>({1, int32_t(K)}));
    auto firstTileA = firstA.slice(0, int32_t(tgid.y) * TileM);
    auto accumulator = operation.template get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        accumulator[element] = 0.0f;
    }

    const uint rowBytes = K * Bits / 8u;
    const uint groupsPerRow = K / GroupSize;
    const uint kTiles = K / uint(TileK);
    constexpr uint chunksPerRow = uint(TileK) / 8u;
    for (uint tile = 0; tile < kTiles; ++tile) {
        for (uint chunk = lid; chunk < uint(TileN) * chunksPerRow; chunk += threads) {
            const uint localN = chunk / chunksPerRow;
            const uint localK = (chunk % chunksPerRow) * 8u;
            const uint globalN = tgid.x * uint(TileN) + localN;
            threadgroup half4* destination =
                (threadgroup half4*)(weightTile + localN * uint(TileK) + localK);
            if (globalN < N) {
                const uint globalK = tile * uint(TileK) + localK;
                const uint group = globalN * groupsPerRow + globalK / GroupSize;
                const float scale = float(scales[group]);
                const float bias = float(biases[group]);
                float4 low, high;
                if (Bits != 4u && Bits != 8u) {
                    mpp_affine_codes8<Bits>(packedWeights + globalN * rowBytes + globalK / 8u * Bits,
                                            low, high);
                } else if (Bits == 4u) {
                    // Byte-aligned: .gturbo tensors are not 4-byte aligned.
                    const uint packed = as_type<uint>(uchar4(*(device const packed_uchar4*)(
                        packedWeights + globalN * rowBytes + (globalK >> 1))));
                    low = float4(float(packed & 0xfu), float((packed >> 4) & 0xfu),
                                 float((packed >> 8) & 0xfu), float((packed >> 12) & 0xfu));
                    high = float4(float((packed >> 16) & 0xfu), float((packed >> 20) & 0xfu),
                                  float((packed >> 24) & 0xfu), float(packed >> 28));
                } else {
                    device const packed_uchar4* packed = (device const packed_uchar4*)(
                        packedWeights + globalN * rowBytes + globalK);
                    low = float4(uchar4(packed[0]));
                    high = float4(uchar4(packed[1]));
                }
                destination[0] = half4(fma(low, scale, bias));
                destination[1] = half4(fma(high, scale, bias));
            } else {
                destination[0] = half4(0.0h);
                destination[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device_half_tensor tileSourceA(
            activations + tile * uint(TileK),
            dextents<int32_t, 2>(TileK, M),
            array<int32_t, 2>({1, int32_t(K)}));
        auto tileA = tileSourceA.slice(0, int32_t(tgid.y) * TileM);
        operation.run(tileA, tileB, accumulator);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        if (!accumulator.is_valid_element(element)) continue;
        const auto position = accumulator.get_multidimensional_index(element);
        const uint globalN = tgid.x * uint(TileN) + uint(position[0]);
        const uint globalM = tgid.y * uint(TileM) + uint(position[1]);
        if (globalM < M && globalN < N) {
            output[globalM * N + globalN] = half(accumulator[element]);
        }
    }
}

// The 8-row tile, for projections of at most 8 rows: routed experts that
// drew a few tokens, and the rows left after the larger tiles. It computes
// Y^T = W * X^T with plain simdgroup matrices instead of the MPP matmul. Each
// lane dequantizes its own two weights of every 8 x 8 weight fragment
// straight into registers, so the weights never pass through threadgroup
// memory; only the 8 x 64 slice of X is staged there. Each of the 4 SIMD groups
// owns 8 output columns, so a threadgroup covers 32.
//
// Each weight is dequantized exactly as above, half(fma(q, scale, bias)), and
// every output adds its 8-wide products into one FP32 accumulator in
// ascending K order. On a 16 GB M2 that matches the MPP tiles bit for bit and
// runs 1.3-2.2x faster than the 8 x 64 MPP tile. A device that rounds a probe
// at load differently keeps the MPP tile, and TUFF_PREFILL_MPP_FAST=off turns
// it off.
template <uint Bits, uint GroupSize>
static inline void mpp_prefill_affine_qmm_f16_rows8_impl(
    device const uint8_t* packedWeights,
    device const bfloat* scales,
    device const bfloat* biases,
    device const half* activations,
    device half* output,
    uint M, uint N, uint K,
    uint3 tgid, uint lid, uint threads,
    threadgroup half* xTile) {
    constexpr uint TileK = 64u;
    // Padding keeps the transposed fragment loads off one bank.
    constexpr uint XStride = TileK + 8u;
    constexpr uint FragmentsPerGroup = GroupSize / 8u;
    static_assert(TileK % GroupSize == 0u, "a group never spans two K steps");

    // The 8 x 8 fragment layout: lane l holds (row, column) and
    // (row, column + 1).
    const uint lane = lid % 32u;
    const uint quad = lane / 4u;
    const uint fragmentRow = (quad & 4u) + (lane / 2u) % 4u;
    const uint fragmentColumn = (quad & 2u) * 2u + (lane % 2u) * 2u;

    // This lane's weight row: output column n.
    const uint n = tgid.x * 32u + (lid / 32u) * 8u + fragmentRow;
    const bool rowValid = n < N;
    const uint rowBytes = K * Bits / 8u;
    const uint groupsPerRow = K / GroupSize;
    device const uint8_t* row = packedWeights + (rowValid ? n : 0u) * rowBytes;
    const uint groupBase = (rowValid ? n : 0u) * groupsPerRow;
    const uint rowBase = tgid.y * 8u;

    simdgroup_float8x8 accumulator = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint kTiles = K / TileK;
    for (uint tile = 0; tile < kTiles; ++tile) {
        // Stage X[rowBase..+8, tile*64..+64]; rows past M are zero.
        for (uint chunk = lid; chunk < 8u * (TileK / 8u); chunk += threads) {
            const uint localM = chunk / (TileK / 8u);
            const uint localK = (chunk % (TileK / 8u)) * 8u;
            const uint globalM = rowBase + localM;
            threadgroup half4* destination =
                (threadgroup half4*)(xTile + localM * XStride + localK);
            if (globalM < M) {
                device const half4* source = (device const half4*)(
                    activations + globalM * K + tile * TileK + localK);
                destination[0] = source[0];
                destination[1] = source[1];
            } else {
                destination[0] = half4(0.0h);
                destination[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scale = 0.0f, bias = 0.0f;
        for (uint slice = 0; slice < TileK / 8u; ++slice) {
            const uint k = tile * TileK + slice * 8u + fragmentColumn;
            if (slice % FragmentsPerGroup == 0u) {
                const uint group = groupBase + k / GroupSize;
                scale = rowValid ? float(scales[group]) : 0.0f;
                bias = rowValid ? float(biases[group]) : 0.0f;
            }
            float2 q;
            if (Bits == 4u) {
                const uint packed = uint(row[k >> 1]);
                q = float2(float(packed & 0xfu), float(packed >> 4));
            } else if (Bits != 8u) {
                q = float2(float(mpp_affine_code<Bits>(row, k)), float(mpp_affine_code<Bits>(row, k + 1u)));
            } else {
                // Byte reads: .gturbo tensors are not 2-byte aligned.
                q = float2(float(row[k]), float(row[k + 1u]));
            }
            const half2 weights = half2(fma(q, scale, bias));
            simdgroup_half8x8 w;
            w.thread_elements()[0] = weights.x;
            w.thread_elements()[1] = weights.y;
            simdgroup_half8x8 x;
            simdgroup_load(x, xTile + slice * 8u, XStride, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(accumulator, w, x, accumulator);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!rowValid) return;
    // This lane holds Y^T[n, m] and Y^T[n, m + 1].
    const uint m = rowBase + fragmentColumn;
    const auto values = accumulator.thread_elements();
    if (m < M) output[m * N + n] = half(values[0]);
    if (m + 1u < M) output[(m + 1u) * N + n] = half(values[1]);
}

#define TUFF_MPP_AFFINE_QMM_ROWS8_KERNEL(NAME, BITS, GROUP)                    \
kernel void NAME(                                                              \
    device const uint8_t* packedWeights [[buffer(0)]],                         \
    device const bfloat* scales         [[buffer(1)]],                         \
    device const bfloat* biases         [[buffer(2)]],                         \
    device half* activations            [[buffer(3)]],                         \
    device half* output                 [[buffer(4)]],                         \
    constant uint& M                    [[buffer(5)]],                         \
    constant uint& N                    [[buffer(6)]],                         \
    constant uint& K                    [[buffer(7)]],                         \
    uint3 tgid                          [[threadgroup_position_in_grid]],      \
    uint3 lid3                          [[thread_position_in_threadgroup]],    \
    uint3 threads3                      [[threads_per_threadgroup]]) {         \
    threadgroup half xTile[8 * (64 + 8)];                                      \
    mpp_prefill_affine_qmm_f16_rows8_impl<BITS, GROUP>(                        \
        packedWeights, scales, biases, activations, output, M, N, K,           \
        tgid, lid3.x, threads3.x, xTile);                                      \
}

#define TUFF_MPP_AFFINE_QMM_KERNEL(NAME, BITS, GROUP, TM, TN, TK)              \
kernel void NAME(                                                              \
    device const uint8_t* packedWeights [[buffer(0)]],                         \
    device const bfloat* scales         [[buffer(1)]],                         \
    device const bfloat* biases         [[buffer(2)]],                         \
    device half* activations            [[buffer(3)]],                         \
    device half* output                 [[buffer(4)]],                         \
    constant uint& M                    [[buffer(5)]],                         \
    constant uint& N                    [[buffer(6)]],                         \
    constant uint& K                    [[buffer(7)]],                         \
    uint3 tgid                          [[threadgroup_position_in_grid]],      \
    uint3 lid3                          [[thread_position_in_threadgroup]],    \
    uint3 threads3                      [[threads_per_threadgroup]]) {         \
    threadgroup half weightTile[(TN) * (TK)];                                  \
    mpp_prefill_affine_qmm_f16_impl<BITS, GROUP, TM, TN, TK>(                  \
        packedWeights, scales, biases, activations, output, M, N, K,           \
        tgid, lid3.x, threads3.x, weightTile);                                 \
}

#define TUFF_MPP_AFFINE_QMM_LAYOUT(NAME, BITS, GROUP)                          \
    TUFF_MPP_AFFINE_QMM_KERNEL(NAME, BITS, GROUP, 64, 32, kMPPAffineTileK)     \
    TUFF_MPP_AFFINE_QMM_KERNEL(NAME##_m32, BITS, GROUP, 32, 32, kMPPAffineTileK) \
    TUFF_MPP_AFFINE_QMM_KERNEL(NAME##_m16n32, BITS, GROUP, 16, 32, kMPPAffineTileK) \
    TUFF_MPP_AFFINE_QMM_KERNEL(NAME##_m16, BITS, GROUP, 16, 64, kMPPAffineTileK) \
    TUFF_MPP_AFFINE_QMM_KERNEL(NAME##_m8, BITS, GROUP, 8, 64, kMPPAffineTileK) \
    TUFF_MPP_AFFINE_QMM_KERNEL(NAME##_m128, BITS, GROUP, 128, 16, 256)         \
    TUFF_MPP_AFFINE_QMM_ROWS8_KERNEL(NAME##_m8t, BITS, GROUP)

TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w2g32, 2u, 32u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w2g64, 2u, 64u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w3g32, 3u, 32u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w3g64, 3u, 64u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w5g32, 5u, 32u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w5g64, 5u, 64u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w6g32, 6u, 32u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w6g64, 6u, 64u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w4g32, 4u, 32u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w4g64, 4u, 64u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w8g64, 8u, 64u)
TUFF_MPP_AFFINE_QMM_LAYOUT(mpp_prefill_affine_qmm_f16_w8g32, 8u, 32u)

// Ternary Bonsai's projections: 2-bit codes, group 128, FP16 scales and biases.
#define TUFF_MPP_AFFINE_QMM_KERNEL_HALF(NAME, BITS, GROUP, TM, TN, TK)         \
kernel void NAME(                                                              \
    device const uint8_t* packedWeights [[buffer(0)]],                         \
    device const half* scales           [[buffer(1)]],                         \
    device const half* biases           [[buffer(2)]],                         \
    device half* activations            [[buffer(3)]],                         \
    device half* output                 [[buffer(4)]],                         \
    constant uint& M                    [[buffer(5)]],                         \
    constant uint& N                    [[buffer(6)]],                         \
    constant uint& K                    [[buffer(7)]],                         \
    uint3 tgid                          [[threadgroup_position_in_grid]],      \
    uint3 lid3                          [[thread_position_in_threadgroup]],    \
    uint3 threads3                      [[threads_per_threadgroup]]) {         \
    threadgroup half weightTile[(TN) * (TK)];                                  \
    mpp_prefill_affine_qmm_f16_impl<BITS, GROUP, TM, TN, TK, half>(            \
        packedWeights, scales, biases, activations, output, M, N, K,           \
        tgid, lid3.x, threads3.x, weightTile);                                 \
}
TUFF_MPP_AFFINE_QMM_KERNEL_HALF(mpp_prefill_affine_qmm_f16_w2g128h, 2u, 128u, 64, 32, kMPPAffineTileK)
TUFF_MPP_AFFINE_QMM_KERNEL_HALF(mpp_prefill_affine_qmm_f16_w2g128h_m32, 2u, 128u, 32, 32, kMPPAffineTileK)
TUFF_MPP_AFFINE_QMM_KERNEL_HALF(mpp_prefill_affine_qmm_f16_w2g128h_m16n32, 2u, 128u, 16, 32, kMPPAffineTileK)
TUFF_MPP_AFFINE_QMM_KERNEL_HALF(mpp_prefill_affine_qmm_f16_w2g128h_m16, 2u, 128u, 16, 64, kMPPAffineTileK)
TUFF_MPP_AFFINE_QMM_KERNEL_HALF(mpp_prefill_affine_qmm_f16_w2g128h_m8, 2u, 128u, 8, 64, kMPPAffineTileK)
TUFF_MPP_AFFINE_QMM_KERNEL_HALF(mpp_prefill_affine_qmm_f16_w2g128h_m128, 2u, 128u, 128, 16, 256)
#undef TUFF_MPP_AFFINE_QMM_KERNEL_HALF

#undef TUFF_MPP_AFFINE_QMM_LAYOUT
#undef TUFF_MPP_AFFINE_QMM_ROWS8_KERNEL
#undef TUFF_MPP_AFFINE_QMM_KERNEL

// GPT-OSS MXFP4 experts as a batched MPP matmul: Y[M, N] = X[M, K] * W[N, K]^T
// + bias[N]. Each weight is an E2M1 nibble (low nibble first) times its
// 32-value block's UE8M0 scale, 2^(e - 127), exactly as `mxfp4_gemv_simd`
// decodes it; this module compiles on its own, so it keeps its own decoder.
static inline float mpp_mxfp4_e2m1(uint code) {
    constexpr float magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float value = magnitudes[code & 7u];
    return (code & 8u) == 0u ? value : -value;
}

// GPT-OSS experts: 8 codes per thread from one 4-byte run and one UE8M0
// scale, accumulated in place, at the same M tiles as the affine kernels.
// FP32 stores keep large down-projection partials finite before route weighting.
template <int TileM, int TileN, typename Output>
static inline void mpp_prefill_mxfp4_qmm_f16_impl(
    device const uint8_t* packedWeights,
    device const uint8_t* scales,
    device const bfloat* bias,
    device half* activations,
    device Output* output,
    uint M, uint N, uint K, uint hasBias,
    uint3 tgid, uint lid, uint threads,
    threadgroup half* weightTile) {
    constexpr auto descriptor = matmul2d_descriptor(
        TileM, TileN, kMPPAffineTileK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<4>> operation;

    using device_half_tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    threadgroup_half_tensor tileB(
        weightTile,
        dextents<int32_t, 2>(kMPPAffineTileK, TileN),
        array<int32_t, 2>({1, kMPPAffineTileK}));
    device_half_tensor firstA(
        activations,
        dextents<int32_t, 2>(kMPPAffineTileK, M),
        array<int32_t, 2>({1, int32_t(K)}));
    auto firstTileA = firstA.slice(0, int32_t(tgid.y) * TileM);
    auto accumulator = operation.template get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        accumulator[element] = 0.0f;
    }

    const uint rowBytes = K / 2u;
    const uint blocksPerRow = K / 32u;
    constexpr uint chunksPerRow = uint(kMPPAffineTileK) / 8u;
    for (uint tile = 0; tile < K / uint(kMPPAffineTileK); ++tile) {
        for (uint chunk = lid; chunk < uint(TileN) * chunksPerRow; chunk += threads) {
            const uint localN = chunk / chunksPerRow;
            const uint localK = (chunk % chunksPerRow) * 8u;
            const uint globalN = tgid.x * uint(TileN) + localN;
            threadgroup half4* destination =
                (threadgroup half4*)(weightTile + localN * uint(kMPPAffineTileK) + localK);
            if (globalN < N) {
                const uint globalK = tile * uint(kMPPAffineTileK) + localK;
                const uint packed = as_type<uint>(uchar4(*(device const packed_uchar4*)(
                    packedWeights + globalN * rowBytes + (globalK >> 1))));
                const float scale = as_type<float>(
                    uint(scales[globalN * blocksPerRow + globalK / 32u]) << 23u);
                destination[0] = half4(float4(mpp_mxfp4_e2m1(packed),
                                              mpp_mxfp4_e2m1(packed >> 4),
                                              mpp_mxfp4_e2m1(packed >> 8),
                                              mpp_mxfp4_e2m1(packed >> 12)) * scale);
                destination[1] = half4(float4(mpp_mxfp4_e2m1(packed >> 16),
                                              mpp_mxfp4_e2m1(packed >> 20),
                                              mpp_mxfp4_e2m1(packed >> 24),
                                              mpp_mxfp4_e2m1(packed >> 28)) * scale);
            } else {
                destination[0] = half4(0.0h);
                destination[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device_half_tensor tileSourceA(
            activations + tile * uint(kMPPAffineTileK),
            dextents<int32_t, 2>(kMPPAffineTileK, M),
            array<int32_t, 2>({1, int32_t(K)}));
        auto tileA = tileSourceA.slice(0, int32_t(tgid.y) * TileM);
        operation.run(tileA, tileB, accumulator);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        if (!accumulator.is_valid_element(element)) continue;
        const auto position = accumulator.get_multidimensional_index(element);
        const uint globalN = tgid.x * uint(TileN) + uint(position[0]);
        const uint globalM = tgid.y * uint(TileM) + uint(position[1]);
        if (globalM < M && globalN < N) {
            const float withBias = accumulator[element]
                + (hasBias != 0u ? float(bias[globalN]) : 0.0f);
            output[globalM * N + globalN] = Output(withBias);
        }
    }
}

#define TUFF_MPP_MXFP4_QMM_KERNEL(NAME, TM, TN, Output)                         \
kernel void NAME(                                                              \
    device const uint8_t* packedWeights [[buffer(0)]],                         \
    device const uint8_t* scales        [[buffer(1)]],                         \
    device const bfloat* bias           [[buffer(2)]],                         \
    device half* activations            [[buffer(3)]],                         \
    device Output* output               [[buffer(4)]],                         \
    constant uint& M                    [[buffer(5)]],                         \
    constant uint& N                    [[buffer(6)]],                         \
    constant uint& K                    [[buffer(7)]],                         \
    constant uint& hasBias              [[buffer(8)]],                         \
    uint3 tgid                          [[threadgroup_position_in_grid]],      \
    uint3 lid3                          [[thread_position_in_threadgroup]],    \
    uint3 threads3                      [[threads_per_threadgroup]]) {         \
    threadgroup half weightTile[(TN) * kMPPAffineTileK];                        \
    mpp_prefill_mxfp4_qmm_f16_impl<TM, TN, Output>(                              \
        packedWeights, scales, bias, activations, output, M, N, K, hasBias,    \
        tgid, lid3.x, threads3.x, weightTile);                                 \
}

TUFF_MPP_MXFP4_QMM_KERNEL(mpp_prefill_mxfp4_qmm_f16, 64, 32, half)
TUFF_MPP_MXFP4_QMM_KERNEL(mpp_prefill_mxfp4_qmm_f16_m32, 32, 32, half)
TUFF_MPP_MXFP4_QMM_KERNEL(mpp_prefill_mxfp4_qmm_f16_m16, 16, 64, half)
TUFF_MPP_MXFP4_QMM_KERNEL(mpp_prefill_mxfp4_qmm_f16_m8, 8, 64, half)

TUFF_MPP_MXFP4_QMM_KERNEL(mpp_prefill_mxfp4_qmm_f32, 64, 32, float)
TUFF_MPP_MXFP4_QMM_KERNEL(mpp_prefill_mxfp4_qmm_f32_m32, 32, 32, float)
TUFF_MPP_MXFP4_QMM_KERNEL(mpp_prefill_mxfp4_qmm_f32_m16, 16, 64, float)
TUFF_MPP_MXFP4_QMM_KERNEL(mpp_prefill_mxfp4_qmm_f32_m8, 8, 64, float)

#undef TUFF_MPP_MXFP4_QMM_KERNEL

// Inkling 2 experts, in the publisher's two float formats, at the same tiles.
//
// NVFP4 (Format 0): E2M1 codes eight to a word, one E4M3 scale per 16 values,
// and one factor for the whole expert. MXFP8 (Format 1): E4M3 codes one to a
// byte with one power-of-two scale per 32 values. A dequantized weight is a
// small number either way, so the tile holds halves; the products of codes
// and scales on the way there are formed in FP32.
static inline float mpp_inkling_e4m3(uint code) {
    const uint exponent = (code >> 3u) & 15u;
    const uint mantissa = code & 7u;
    const uint sign = (code & 128u) << 24u;
    if (exponent == 0u) {
        const float magnitude = float(mantissa) * 0.001953125f;
        return sign != 0u ? -magnitude : magnitude;
    }
    return as_type<float>(sign | ((exponent + 120u) << 23u) | (mantissa << 20u));
}

template <int TileM, int TileN, typename Output, int Format>
static inline void mpp_prefill_inkling_qmm_f16_impl(
    device const uint8_t* codes,
    device const uint8_t* scales,
    device half* activations,
    device Output* output,
    uint M, uint N, uint K, float factor,
    uint3 tgid, uint lid, uint threads,
    threadgroup half* weightTile) {
    constexpr auto descriptor = matmul2d_descriptor(
        TileM, TileN, kMPPAffineTileK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<4>> operation;

    using device_half_tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    threadgroup_half_tensor tileB(
        weightTile,
        dextents<int32_t, 2>(kMPPAffineTileK, TileN),
        array<int32_t, 2>({1, kMPPAffineTileK}));
    device_half_tensor firstA(
        activations,
        dextents<int32_t, 2>(kMPPAffineTileK, M),
        array<int32_t, 2>({1, int32_t(K)}));
    auto firstTileA = firstA.slice(0, int32_t(tgid.y) * TileM);
    auto accumulator = operation.template get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        accumulator[element] = 0.0f;
    }

    constexpr uint chunksPerRow = uint(kMPPAffineTileK) / 8u;
    for (uint tile = 0; tile < K / uint(kMPPAffineTileK); ++tile) {
        for (uint chunk = lid; chunk < uint(TileN) * chunksPerRow; chunk += threads) {
            const uint localN = chunk / chunksPerRow;
            const uint localK = (chunk % chunksPerRow) * 8u;
            const uint globalN = tgid.x * uint(TileN) + localN;
            threadgroup half4* destination =
                (threadgroup half4*)(weightTile + localN * uint(kMPPAffineTileK) + localK);
            if (globalN < N) {
                const uint globalK = tile * uint(kMPPAffineTileK) + localK;
                if (Format == 0) {
                    const uint packed = as_type<uint>(uchar4(*(device const packed_uchar4*)(
                        codes + size_t(globalN) * (K / 2u) + (globalK >> 1))));
                    const float scale = mpp_inkling_e4m3(
                        uint(scales[size_t(globalN) * (K / 16u) + globalK / 16u])) * factor;
                    destination[0] = half4(float4(mpp_mxfp4_e2m1(packed),
                                                  mpp_mxfp4_e2m1(packed >> 4),
                                                  mpp_mxfp4_e2m1(packed >> 8),
                                                  mpp_mxfp4_e2m1(packed >> 12)) * scale);
                    destination[1] = half4(float4(mpp_mxfp4_e2m1(packed >> 16),
                                                  mpp_mxfp4_e2m1(packed >> 20),
                                                  mpp_mxfp4_e2m1(packed >> 24),
                                                  mpp_mxfp4_e2m1(packed >> 28)) * scale);
                } else {
                    device const packed_uchar4* bytes =
                        (device const packed_uchar4*)(codes + size_t(globalN) * K + globalK);
                    const uchar4 low = uchar4(bytes[0]), high = uchar4(bytes[1]);
                    const float scale = as_type<float>(
                        max(uint(scales[size_t(globalN) * (K / 32u) + globalK / 32u]), 1u) << 23u);
                    destination[0] = half4(float4(mpp_inkling_e4m3(low.x), mpp_inkling_e4m3(low.y),
                                                  mpp_inkling_e4m3(low.z), mpp_inkling_e4m3(low.w)) * scale);
                    destination[1] = half4(float4(mpp_inkling_e4m3(high.x), mpp_inkling_e4m3(high.y),
                                                  mpp_inkling_e4m3(high.z), mpp_inkling_e4m3(high.w)) * scale);
                }
            } else {
                destination[0] = half4(0.0h);
                destination[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device_half_tensor tileSourceA(
            activations + tile * uint(kMPPAffineTileK),
            dextents<int32_t, 2>(kMPPAffineTileK, M),
            array<int32_t, 2>({1, int32_t(K)}));
        auto tileA = tileSourceA.slice(0, int32_t(tgid.y) * TileM);
        operation.run(tileA, tileB, accumulator);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        if (!accumulator.is_valid_element(element)) continue;
        const auto position = accumulator.get_multidimensional_index(element);
        const uint globalN = tgid.x * uint(TileN) + uint(position[0]);
        const uint globalM = tgid.y * uint(TileM) + uint(position[1]);
        if (globalM < M && globalN < N) {
            output[size_t(globalM) * N + globalN] = Output(accumulator[element]);
        }
    }
}

// Each kernel is written out so the kernel index, which reads names from
// this source, finds it.
#define TUFF_MPP_INKLING_QMM_ARGS                                              \
    device const uint8_t* codes         [[buffer(0)]],                         \
    device const uint8_t* scales        [[buffer(1)]],                         \
    device half* activations            [[buffer(2)]],                         \
    device float* output                [[buffer(3)]],                         \
    constant uint& M                    [[buffer(4)]],                         \
    constant uint& N                    [[buffer(5)]],                         \
    constant uint& K                    [[buffer(6)]],                         \
    constant float& factor              [[buffer(7)]],                         \
    uint3 tgid                          [[threadgroup_position_in_grid]],      \
    uint3 lid3                          [[thread_position_in_threadgroup]],    \
    uint3 threads3                      [[threads_per_threadgroup]]
#define TUFF_MPP_INKLING_QMM_BODY(TM, TN, Format)                              \
    threadgroup half weightTile[(TN) * kMPPAffineTileK];                        \
    mpp_prefill_inkling_qmm_f16_impl<TM, TN, float, Format>(                    \
        codes, scales, activations, output, M, N, K, factor,                   \
        tgid, lid3.x, threads3.x, weightTile);

kernel void mpp_prefill_nvfp4_qmm_f32(TUFF_MPP_INKLING_QMM_ARGS) { TUFF_MPP_INKLING_QMM_BODY(64, 32, 0) }
kernel void mpp_prefill_nvfp4_qmm_f32_m32(TUFF_MPP_INKLING_QMM_ARGS) { TUFF_MPP_INKLING_QMM_BODY(32, 32, 0) }
kernel void mpp_prefill_nvfp4_qmm_f32_m16(TUFF_MPP_INKLING_QMM_ARGS) { TUFF_MPP_INKLING_QMM_BODY(16, 64, 0) }
kernel void mpp_prefill_nvfp4_qmm_f32_m8(TUFF_MPP_INKLING_QMM_ARGS) { TUFF_MPP_INKLING_QMM_BODY(8, 64, 0) }

kernel void mpp_prefill_mxfp8_qmm_f32(TUFF_MPP_INKLING_QMM_ARGS) { TUFF_MPP_INKLING_QMM_BODY(64, 32, 1) }
kernel void mpp_prefill_mxfp8_qmm_f32_m32(TUFF_MPP_INKLING_QMM_ARGS) { TUFF_MPP_INKLING_QMM_BODY(32, 32, 1) }
kernel void mpp_prefill_mxfp8_qmm_f32_m16(TUFF_MPP_INKLING_QMM_ARGS) { TUFF_MPP_INKLING_QMM_BODY(16, 64, 1) }
kernel void mpp_prefill_mxfp8_qmm_f32_m8(TUFF_MPP_INKLING_QMM_ARGS) { TUFF_MPP_INKLING_QMM_BODY(8, 64, 1) }

#undef TUFF_MPP_INKLING_QMM_ARGS
#undef TUFF_MPP_INKLING_QMM_BODY

kernel void mpp_prefill_affine_threadgroup_f16_input_bf16_output(
    device const uint8_t* packedWeights [[buffer(0)]],
    device const bfloat* scales         [[buffer(1)]],
    device const bfloat* biases         [[buffer(2)]],
    device half* activations            [[buffer(3)]],
    device bfloat* output               [[buffer(4)]],
    constant uint& M                    [[buffer(5)]],
    constant uint& N                    [[buffer(6)]],
    constant uint& K                    [[buffer(7)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint3 lid3                          [[thread_position_in_threadgroup]],
    uint3 threads3                      [[threads_per_threadgroup]]) {
    constexpr auto descriptor = matmul2d_descriptor(
        kMPPAffineTileM, kMPPAffineTileN, kMPPAffineTileK,
        false, true, false);
    matmul2d<descriptor, execution_simdgroups<4>> operation;

    using device_half_tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    threadgroup half weightTile[kMPPAffineTileN * kMPPAffineTileK];
    threadgroup_half_tensor tileB(
        weightTile,
        dextents<int32_t, 2>(kMPPAffineTileK, kMPPAffineTileN),
        array<int32_t, 2>({1, kMPPAffineTileK}));
    device_half_tensor firstA(
        activations,
        dextents<int32_t, 2>(kMPPAffineTileK, M),
        array<int32_t, 2>({1, int32_t(K)}));
    auto firstTileA = firstA.slice(0, int32_t(tgid.y) * kMPPAffineTileM);
    auto accumulator = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    auto groupProduct = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        accumulator[element] = 0.0f;
    }

    const uint rowBytes = K / 2u;
    const uint groupsPerRow = K / kW4A8GroupSize;
    const uint lid = lid3.x;
    const uint threads = threads3.x;
    for (uint group = 0; group < groupsPerRow; ++group) {
        for (int element = 0; element < groupProduct.get_capacity(); ++element) {
            groupProduct[element] = 0.0f;
        }
        for (uint linear = lid;
             linear < uint(kMPPAffineTileN * kMPPAffineTileK);
             linear += threads) {
            const uint localN = linear / uint(kMPPAffineTileK);
            const uint localK = linear % uint(kMPPAffineTileK);
            const uint globalN = tgid.x * uint(kMPPAffineTileN) + localN;
            if (globalN < N) {
                const uint globalK = group * uint(kMPPAffineTileK) + localK;
                const uint8_t packed = packedWeights[
                    globalN * rowBytes + (globalK >> 1)];
                const uint q = (globalK & 1u) == 0u
                    ? uint(packed & 0x0fu) : uint(packed >> 4);
                const float scale = float(scales[globalN * groupsPerRow + group]);
                const float bias = float(biases[globalN * groupsPerRow + group]);
                weightTile[linear] = half(fma(float(q), scale, bias));
            } else {
                weightTile[linear] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device_half_tensor groupA(
            activations + group * uint(kMPPAffineTileK),
            dextents<int32_t, 2>(kMPPAffineTileK, M),
            array<int32_t, 2>({1, int32_t(K)}));
        auto tileA = groupA.slice(0, int32_t(tgid.y) * kMPPAffineTileM);
        operation.run(tileA, tileB, groupProduct);
        for (int element = 0; element < accumulator.get_capacity(); ++element) {
            accumulator[element] += groupProduct[element];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        if (!accumulator.is_valid_element(element)) continue;
        const auto position = accumulator.get_multidimensional_index(element);
        const uint globalN = tgid.x * uint(kMPPAffineTileN) + uint(position[0]);
        const uint globalM = tgid.y * uint(kMPPAffineTileM) + uint(position[1]);
        if (globalM < M && globalN < N) {
            output[globalM * N + globalN] = bfloat(accumulator[element]);
        }
    }
}

// GPT-OSS's resident BF16 projections (q, k, v, o) for a prefill chunk.
// The batched GEMV gave each (token, output row) its own SIMD group, so every
// weight row was re-read once per token. Here each weight tile is read once
// per tile of tokens: 8 BF16 weights per thread, widened to FP16 in
// threadgroup memory, with the bias added at the store.
template <int TileM, int TileN>
static inline void mpp_prefill_bf16_mm_f16_impl(
    device const uint8_t* weightBytes,
    device const bfloat* bias,
    device half* activations,
    device half* output,
    uint M, uint N, uint K, uint hasBias,
    uint3 tgid, uint lid, uint threads,
    threadgroup half* weightTile) {
    constexpr auto descriptor = matmul2d_descriptor(
        TileM, TileN, kMPPAffineTileK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<4>> operation;

    using device_half_tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    threadgroup_half_tensor tileB(
        weightTile,
        dextents<int32_t, 2>(kMPPAffineTileK, TileN),
        array<int32_t, 2>({1, kMPPAffineTileK}));
    device_half_tensor firstA(
        activations,
        dextents<int32_t, 2>(kMPPAffineTileK, M),
        array<int32_t, 2>({1, int32_t(K)}));
    auto firstTileA = firstA.slice(0, int32_t(tgid.y) * TileM);
    auto accumulator = operation.template get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        accumulator[element] = 0.0f;
    }

    constexpr uint chunksPerRow = uint(kMPPAffineTileK) / 8u;
    for (uint tile = 0; tile < K / uint(kMPPAffineTileK); ++tile) {
        for (uint chunk = lid; chunk < uint(TileN) * chunksPerRow; chunk += threads) {
            const uint localN = chunk / chunksPerRow;
            const uint localK = (chunk % chunksPerRow) * 8u;
            const uint globalN = tgid.x * uint(TileN) + localN;
            threadgroup half4* destination =
                (threadgroup half4*)(weightTile + localN * uint(kMPPAffineTileK) + localK);
            if (globalN < N) {
                const uint globalK = tile * uint(kMPPAffineTileK) + localK;
                // Byte-aligned reads: BF16 tensors are only 2-byte aligned.
                device const packed_ushort4* source = (device const packed_ushort4*)(
                    weightBytes + (ulong(globalN) * K + globalK) * 2u);
                const uint4 low = uint4(ushort4(source[0])) << 16u;
                const uint4 high = uint4(ushort4(source[1])) << 16u;
                destination[0] = half4(as_type<float4>(low));
                destination[1] = half4(as_type<float4>(high));
            } else {
                destination[0] = half4(0.0h);
                destination[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device_half_tensor tileSourceA(
            activations + tile * uint(kMPPAffineTileK),
            dextents<int32_t, 2>(kMPPAffineTileK, M),
            array<int32_t, 2>({1, int32_t(K)}));
        auto tileA = tileSourceA.slice(0, int32_t(tgid.y) * TileM);
        operation.run(tileA, tileB, accumulator);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        if (!accumulator.is_valid_element(element)) continue;
        const auto position = accumulator.get_multidimensional_index(element);
        const uint globalN = tgid.x * uint(TileN) + uint(position[0]);
        const uint globalM = tgid.y * uint(TileM) + uint(position[1]);
        if (globalM < M && globalN < N) {
            const float withBias = accumulator[element]
                + (hasBias != 0u ? float(bias[globalN]) : 0.0f);
            output[globalM * N + globalN] = half(withBias);
        }
    }
}

#define TUFF_MPP_BF16_MM_KERNEL(NAME, TM, TN)                                  \
kernel void NAME(                                                              \
    device const uint8_t* weights       [[buffer(0)]],                         \
    device const bfloat* bias           [[buffer(1)]],                         \
    device half* activations            [[buffer(2)]],                         \
    device half* output                 [[buffer(3)]],                         \
    constant uint& M                    [[buffer(4)]],                         \
    constant uint& N                    [[buffer(5)]],                         \
    constant uint& K                    [[buffer(6)]],                         \
    constant uint& hasBias              [[buffer(7)]],                         \
    uint3 tgid                          [[threadgroup_position_in_grid]],      \
    uint3 lid3                          [[thread_position_in_threadgroup]],    \
    uint3 threads3                      [[threads_per_threadgroup]]) {         \
    threadgroup half weightTile[(TN) * kMPPAffineTileK];                        \
    mpp_prefill_bf16_mm_f16_impl<TM, TN>(                                      \
        weights, bias, activations, output, M, N, K, hasBias,                  \
        tgid, lid3.x, threads3.x, weightTile);                                 \
}

TUFF_MPP_BF16_MM_KERNEL(mpp_prefill_bf16_mm_f16, 64, 32)
TUFF_MPP_BF16_MM_KERNEL(mpp_prefill_bf16_mm_f16_m32, 32, 32)

#undef TUFF_MPP_BF16_MM_KERNEL

constant constexpr int kMPPAffineApple10TileM = 64;
constant constexpr int kMPPAffineApple10TileN = 64;
constant constexpr int kMPPAffineApple10TileK = 128;

kernel void mpp_prefill_affine_threadgroup_f16_apple10_v1(
    device const uint8_t* packedWeights [[buffer(0)]],
    device const bfloat* scales         [[buffer(1)]],
    device const bfloat* biases         [[buffer(2)]],
    device half* activations            [[buffer(3)]],
    device half* output                 [[buffer(4)]],
    constant uint& M                    [[buffer(5)]],
    constant uint& N                    [[buffer(6)]],
    constant uint& K                    [[buffer(7)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint3 lid3                          [[thread_position_in_threadgroup]],
    uint3 threads3                      [[threads_per_threadgroup]]) {
    constexpr auto descriptor = matmul2d_descriptor(
        kMPPAffineApple10TileM, kMPPAffineApple10TileN,
        kMPPAffineApple10TileK, false, true, false);
    matmul2d<descriptor, execution_simdgroups<4>> operation;

    using device_half_tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    threadgroup half weightTile[
        kMPPAffineApple10TileN * kMPPAffineApple10TileK];
    threadgroup_half_tensor tileB(
        weightTile,
        dextents<int32_t, 2>(kMPPAffineApple10TileK, kMPPAffineApple10TileN),
        array<int32_t, 2>({1, kMPPAffineApple10TileK}));
    device_half_tensor firstA(
        activations,
        dextents<int32_t, 2>(kMPPAffineApple10TileK, M),
        array<int32_t, 2>({1, int32_t(K)}));
    auto firstTileA = firstA.slice(
        0, int32_t(tgid.y) * kMPPAffineApple10TileM);
    auto accumulator = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    auto groupProduct = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        accumulator[element] = 0.0f;
    }

    const uint rowBytes = K / 2u;
    const uint groupsPerRow = K / kW4A8GroupSize;
    const uint lid = lid3.x;
    const uint threads = threads3.x;
    for (uint tileKStart = 0; tileKStart < K;
         tileKStart += uint(kMPPAffineApple10TileK)) {
        for (int element = 0; element < groupProduct.get_capacity(); ++element) {
            groupProduct[element] = 0.0f;
        }
        for (uint linear = lid;
             linear < uint(kMPPAffineApple10TileN * kMPPAffineApple10TileK);
             linear += threads) {
            const uint localN = linear / uint(kMPPAffineApple10TileK);
            const uint localK = linear % uint(kMPPAffineApple10TileK);
            const uint globalN = tgid.x * uint(kMPPAffineApple10TileN) + localN;
            if (globalN < N) {
                const uint globalK = tileKStart + localK;
                const uint8_t packed = packedWeights[
                    globalN * rowBytes + (globalK >> 1)];
                const uint q = (globalK & 1u) == 0u
                    ? uint(packed & 0x0fu)
                    : uint(packed >> 4);
                const uint affineGroup = globalK / kW4A8GroupSize;
                const float scale = float(scales[
                    globalN * groupsPerRow + affineGroup]);
                const float bias = float(biases[
                    globalN * groupsPerRow + affineGroup]);
                weightTile[linear] = half(fma(float(q), scale, bias));
            } else {
                weightTile[linear] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device_half_tensor groupA(
            activations + tileKStart,
            dextents<int32_t, 2>(kMPPAffineApple10TileK, M),
            array<int32_t, 2>({1, int32_t(K)}));
        auto tileA = groupA.slice(
            0, int32_t(tgid.y) * kMPPAffineApple10TileM);
        operation.run(tileA, tileB, groupProduct);
        for (int element = 0; element < accumulator.get_capacity(); ++element) {
            accumulator[element] += groupProduct[element];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        if (!accumulator.is_valid_element(element)) continue;
        const auto position = accumulator.get_multidimensional_index(element);
        const uint globalN = tgid.x * uint(kMPPAffineApple10TileN)
            + uint(position[0]);
        const uint globalM = tgid.y * uint(kMPPAffineApple10TileM)
            + uint(position[1]);
        if (globalM < M && globalN < N) {
            output[globalM * N + globalN] = half(accumulator[element]);
        }
    }
}

kernel void mpp_prefill_affine_threadgroup_bf16_apple10_v1(
    device const uint8_t* packedWeights [[buffer(0)]],
    device const bfloat* scales         [[buffer(1)]],
    device const bfloat* biases         [[buffer(2)]],
    device bfloat* activations          [[buffer(3)]],
    device half* output                 [[buffer(4)]],
    constant uint& M                    [[buffer(5)]],
    constant uint& N                    [[buffer(6)]],
    constant uint& K                    [[buffer(7)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint3 lid3                          [[thread_position_in_threadgroup]],
    uint3 threads3                      [[threads_per_threadgroup]]) {
    constexpr auto descriptor = matmul2d_descriptor(
        kMPPAffineApple10TileM, kMPPAffineApple10TileN,
        kMPPAffineApple10TileK, false, true, false);
    matmul2d<descriptor, execution_simdgroups<4>> operation;

    using device_bfloat_tensor =
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_bfloat_tensor =
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

    threadgroup bfloat weightTile[
        kMPPAffineApple10TileN * kMPPAffineApple10TileK];
    threadgroup_bfloat_tensor tileB(
        weightTile,
        dextents<int32_t, 2>(kMPPAffineApple10TileK, kMPPAffineApple10TileN),
        array<int32_t, 2>({1, kMPPAffineApple10TileK}));
    device_bfloat_tensor firstA(
        activations,
        dextents<int32_t, 2>(kMPPAffineApple10TileK, M),
        array<int32_t, 2>({1, int32_t(K)}));
    auto firstTileA = firstA.slice(
        0, int32_t(tgid.y) * kMPPAffineApple10TileM);
    auto accumulator = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    auto groupProduct = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        accumulator[element] = 0.0f;
    }

    const uint rowBytes = K / 2u;
    const uint groupsPerRow = K / kW4A8GroupSize;
    const uint lid = lid3.x;
    const uint threads = threads3.x;
    for (uint tileKStart = 0; tileKStart < K;
         tileKStart += uint(kMPPAffineApple10TileK)) {
        for (int element = 0; element < groupProduct.get_capacity(); ++element) {
            groupProduct[element] = 0.0f;
        }
        for (uint linear = lid;
             linear < uint(kMPPAffineApple10TileN * kMPPAffineApple10TileK);
             linear += threads) {
            const uint localN = linear / uint(kMPPAffineApple10TileK);
            const uint localK = linear % uint(kMPPAffineApple10TileK);
            const uint globalN = tgid.x * uint(kMPPAffineApple10TileN) + localN;
            if (globalN < N) {
                const uint globalK = tileKStart + localK;
                const uint8_t packed = packedWeights[
                    globalN * rowBytes + (globalK >> 1)];
                const uint q = (globalK & 1u) == 0u
                    ? uint(packed & 0x0fu)
                    : uint(packed >> 4);
                const uint affineGroup = globalK / kW4A8GroupSize;
                const float scale = float(scales[
                    globalN * groupsPerRow + affineGroup]);
                const float bias = float(biases[
                    globalN * groupsPerRow + affineGroup]);
                weightTile[linear] = bfloat(fma(float(q), scale, bias));
            } else {
                weightTile[linear] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device_bfloat_tensor groupA(
            activations + tileKStart,
            dextents<int32_t, 2>(kMPPAffineApple10TileK, M),
            array<int32_t, 2>({1, int32_t(K)}));
        auto tileA = groupA.slice(
            0, int32_t(tgid.y) * kMPPAffineApple10TileM);
        operation.run(tileA, tileB, groupProduct);
        for (int element = 0; element < accumulator.get_capacity(); ++element) {
            accumulator[element] += groupProduct[element];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        if (!accumulator.is_valid_element(element)) continue;
        const auto position = accumulator.get_multidimensional_index(element);
        const uint globalN = tgid.x * uint(kMPPAffineApple10TileN)
            + uint(position[0]);
        const uint globalM = tgid.y * uint(kMPPAffineApple10TileM)
            + uint(position[1]);
        if (globalM < M && globalN < N) {
            output[globalM * N + globalN] = half(accumulator[element]);
        }
    }
}

// Unified Gemma's first image projection is followed by BF16 LayerNorm. Its
// raw accumulator legitimately exceeds FP16's 65,504 limit, so narrowing here
// produces infinities that poison whole image rows. Keep the same Apple10
// contraction but store BF16 for that stage.
kernel void mpp_prefill_affine_threadgroup_bf16_output_apple10_v1(
    device const uint8_t* packedWeights [[buffer(0)]],
    device const bfloat* scales         [[buffer(1)]],
    device const bfloat* biases         [[buffer(2)]],
    device bfloat* activations          [[buffer(3)]],
    device bfloat* output               [[buffer(4)]],
    constant uint& M                    [[buffer(5)]],
    constant uint& N                    [[buffer(6)]],
    constant uint& K                    [[buffer(7)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint3 lid3                          [[thread_position_in_threadgroup]],
    uint3 threads3                      [[threads_per_threadgroup]]) {
    constexpr auto descriptor = matmul2d_descriptor(
        kMPPAffineApple10TileM, kMPPAffineApple10TileN,
        kMPPAffineApple10TileK, false, true, false);
    matmul2d<descriptor, execution_simdgroups<4>> operation;

    using device_bfloat_tensor =
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_bfloat_tensor =
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

    threadgroup bfloat weightTile[
        kMPPAffineApple10TileN * kMPPAffineApple10TileK];
    threadgroup_bfloat_tensor tileB(
        weightTile,
        dextents<int32_t, 2>(kMPPAffineApple10TileK, kMPPAffineApple10TileN),
        array<int32_t, 2>({1, kMPPAffineApple10TileK}));
    device_bfloat_tensor firstA(
        activations,
        dextents<int32_t, 2>(kMPPAffineApple10TileK, M),
        array<int32_t, 2>({1, int32_t(K)}));
    auto firstTileA = firstA.slice(
        0, int32_t(tgid.y) * kMPPAffineApple10TileM);
    auto accumulator = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    auto groupProduct = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        accumulator[element] = 0.0f;
    }

    const uint rowBytes = K / 2u;
    const uint groupsPerRow = K / kW4A8GroupSize;
    const uint lid = lid3.x;
    const uint threads = threads3.x;
    for (uint tileKStart = 0; tileKStart < K;
         tileKStart += uint(kMPPAffineApple10TileK)) {
        for (int element = 0; element < groupProduct.get_capacity(); ++element) {
            groupProduct[element] = 0.0f;
        }
        for (uint linear = lid;
             linear < uint(kMPPAffineApple10TileN * kMPPAffineApple10TileK);
             linear += threads) {
            const uint localN = linear / uint(kMPPAffineApple10TileK);
            const uint localK = linear % uint(kMPPAffineApple10TileK);
            const uint globalN = tgid.x * uint(kMPPAffineApple10TileN) + localN;
            if (globalN < N) {
                const uint globalK = tileKStart + localK;
                const uint8_t packed = packedWeights[
                    globalN * rowBytes + (globalK >> 1)];
                const uint q = (globalK & 1u) == 0u
                    ? uint(packed & 0x0fu)
                    : uint(packed >> 4);
                const uint affineGroup = globalK / kW4A8GroupSize;
                const float scale = float(scales[
                    globalN * groupsPerRow + affineGroup]);
                const float bias = float(biases[
                    globalN * groupsPerRow + affineGroup]);
                weightTile[linear] = bfloat(fma(float(q), scale, bias));
            } else {
                weightTile[linear] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device_bfloat_tensor groupA(
            activations + tileKStart,
            dextents<int32_t, 2>(kMPPAffineApple10TileK, M),
            array<int32_t, 2>({1, int32_t(K)}));
        auto tileA = groupA.slice(
            0, int32_t(tgid.y) * kMPPAffineApple10TileM);
        operation.run(tileA, tileB, groupProduct);
        for (int element = 0; element < accumulator.get_capacity(); ++element) {
            accumulator[element] += groupProduct[element];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        if (!accumulator.is_valid_element(element)) continue;
        const auto position = accumulator.get_multidimensional_index(element);
        const uint globalN = tgid.x * uint(kMPPAffineApple10TileN)
            + uint(position[0]);
        const uint globalM = tgid.y * uint(kMPPAffineApple10TileM)
            + uint(position[1]);
        if (globalM < M && globalN < N) {
            output[globalM * N + globalN] = bfloat(accumulator[element]);
        }
    }
}

#if defined(TUFF_VISION_TENSOROPS)

constant constexpr int kVisionAttentionQueries = 16;
constant constexpr int kVisionAttentionKeys = 64;
constant constexpr int kVisionAttentionHeadDim = 80;
// The QK contraction needs a K that is a multiple of 16, so it keeps 80. The PV
// matmul carries the head dimension as N, which only needs a multiple of 8, so
// it contracts over the 72 real lanes; lanes 72 to 79 hold zero V and their
// outputs were discarded anyway.
constant constexpr int kVisionAttentionRealHeadDim = 72;

/// `inputRowStride` is the per-head row count of the padded Q/K/V buffers, which
/// may exceed `sequenceLength` because the projections write every padded GEMM
/// row. Output is stored row-major, `(row * numHeads + head) * 72 + lane`.
struct VisionAttentionLayout {
    uint inputRowStride;
    float scoreScale;
};

/// Threadgroup memory is declared in the kernel and passed in.
inline void mpp_vision_attention_bf16_impl(
    device bfloat* Q, device bfloat* K, device bfloat* V, device bfloat* O,
    constant uint& sequenceLength,
    constant uint& numHeads,
    constant VisionAttentionLayout& layout,
    uint3 tg, uint lid, ushort simdLane, ushort simdIndex,
    threadgroup float* scoreTile,
    threadgroup float* weightTile,
    threadgroup float* rowMax,
    threadgroup float* rowSum,
    threadgroup float* oldScale,
    threadgroup float* nextMaxTile) {
    constexpr auto qkDescriptor = matmul2d_descriptor(
        kVisionAttentionQueries,
        kVisionAttentionKeys,
        kVisionAttentionHeadDim,
        false, true, false);
    constexpr auto pvDescriptor = matmul2d_descriptor(
        kVisionAttentionQueries,
        kVisionAttentionRealHeadDim,
        kVisionAttentionKeys,
        false, false, false);
    matmul2d<qkDescriptor, execution_simdgroups<4>> qkOperation;
    matmul2d<pvDescriptor, execution_simdgroups<4>> pvOperation;

    using device_bfloat_tensor =
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_float_tensor =
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

    const uint queryStart = tg.x * uint(kVisionAttentionQueries);
    const uint head = tg.y;
    if (queryStart >= sequenceLength || head >= numHeads) return;
    const uint rowStride = uint(kVisionAttentionHeadDim);
    const uint validQueries = min(
        uint(kVisionAttentionQueries), sequenceLength - queryStart);

    const uint headBase =
        head * layout.inputRowStride * uint(kVisionAttentionHeadDim);
    device_bfloat_tensor queryTensor(
        Q + headBase,
        dextents<int32_t, 2>(kVisionAttentionHeadDim, int32_t(sequenceLength)),
        array<int32_t, 2>({1, int32_t(rowStride)}));
    device_bfloat_tensor keyTensor(
        K + headBase,
        dextents<int32_t, 2>(kVisionAttentionHeadDim, int32_t(sequenceLength)),
        array<int32_t, 2>({1, int32_t(rowStride)}));
    device_bfloat_tensor valueTensor(
        V + headBase,
        dextents<int32_t, 2>(kVisionAttentionRealHeadDim, int32_t(sequenceLength)),
        array<int32_t, 2>({1, int32_t(rowStride)}));
    threadgroup_float_tensor weights(
        weightTile,
        dextents<int32_t, 2>(
            kVisionAttentionKeys, kVisionAttentionQueries),
        array<int32_t, 2>({1, kVisionAttentionKeys}));

    auto querySlice = queryTensor.slice(0, int32_t(queryStart));
    auto firstValueSlice = valueTensor.slice(0, 0);
    auto outputAccumulator =
        pvOperation.template get_destination_cooperative_tensor<
            decltype(weights), decltype(firstValueSlice), float>();
    for (int element = 0;
         element < outputAccumulator.get_capacity();
         ++element) {
        if (outputAccumulator.is_valid_element(element)) {
            outputAccumulator[element] = 0.0f;
        }
    }
    if (lid < uint(kVisionAttentionQueries)) {
        rowMax[lid] = -INFINITY;
        rowSum[lid] = 0.0f;
        oldScale[lid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint keyStart = 0; keyStart < sequenceLength;
         keyStart += uint(kVisionAttentionKeys)) {
        auto keySlice = keyTensor.slice(0, int32_t(keyStart));
        auto scores = qkOperation.template get_destination_cooperative_tensor<
            decltype(querySlice), decltype(keySlice), float>();
        for (int element = 0; element < scores.get_capacity(); ++element) {
            if (scores.is_valid_element(element)) scores[element] = 0.0f;
        }
        qkOperation.run(querySlice, keySlice, scores);
        for (int element = 0; element < scores.get_capacity(); ++element) {
            if (!scores.is_valid_element(element)) continue;
            const auto position = scores.get_multidimensional_index(element);
            scoreTile[
                uint(position[1]) * uint(kVisionAttentionKeys)
                + uint(position[0])] = scores[element] * layout.scoreScale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint visible = min(
            uint(kVisionAttentionKeys), sequenceLength - keyStart);
        {
            // Eight lanes per query, eight consecutive keys each, find the tile
            // max and write the weights. The lane groups sit inside one
            // simdgroup, so an XOR butterfly over masks 1, 2 and 4 reduces
            // within a group without touching its neighbours.
            constexpr uint keysPerLane =
                uint(kVisionAttentionKeys) / 8u;
            const uint lane = uint(simdLane);
            const uint query = uint(simdIndex) * 4u + lane / 8u;
            const uint keyBase = (lane % 8u) * keysPerLane;
            const uint row = query * uint(kVisionAttentionKeys);

            float tileMax = -INFINITY;
            if (query < validQueries) {
                for (uint offset = 0; offset < keysPerLane; ++offset) {
                    const uint key = keyBase + offset;
                    if (key < visible) tileMax = max(tileMax, scoreTile[row + key]);
                }
            }
            for (uint mask = 1u; mask < 8u; mask <<= 1) {
                tileMax = max(tileMax, simd_shuffle_xor(tileMax, ushort(mask)));
            }
            const float nextMax = max(rowMax[query], tileMax);
            // The summation threads below own different queries than the lanes
            // that computed the running max, so it goes through threadgroup memory.
            if (lane % 8u == 0u) {
                nextMaxTile[query] = nextMax;
            }
            for (uint offset = 0; offset < keysPerLane; ++offset) {
                const uint key = keyBase + offset;
                weightTile[row + key] = query < validQueries && key < visible
                    ? fast::exp(scoreTile[row + key] - nextMax)
                    : 0.0f;
            }
            // Sum the weights in key order, one thread per query, so the tile
            // sum is a sequential reduction rather than a tree.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid < uint(kVisionAttentionQueries)) {
                const uint serialRow = lid * uint(kVisionAttentionKeys);
                float serialSum = 0.0f;
                for (uint key = 0; key < uint(kVisionAttentionKeys); ++key) {
                    serialSum += weightTile[serialRow + key];
                }
                oldScale[lid] = rowSum[lid] > 0.0f
                    ? fast::exp(rowMax[lid] - nextMaxTile[lid])
                    : 0.0f;
                rowSum[lid] = rowSum[lid] * oldScale[lid] + serialSum;
                rowMax[lid] = nextMaxTile[lid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto valueSlice = valueTensor.slice(0, int32_t(keyStart));
        auto outputProduct = pvOperation.template get_destination_cooperative_tensor<
            decltype(weights), decltype(valueSlice), float>();
        for (int element = 0;
             element < outputProduct.get_capacity();
             ++element) {
            if (outputProduct.is_valid_element(element)) {
                outputProduct[element] = 0.0f;
            }
        }
        pvOperation.run(weights, valueSlice, outputProduct);
        for (int element = 0;
             element < outputAccumulator.get_capacity();
             ++element) {
            if (!outputAccumulator.is_valid_element(element)
                || !outputProduct.is_valid_element(element)) continue;
            const auto position =
                outputAccumulator.get_multidimensional_index(element);
            const uint query = uint(position[1]);
            outputAccumulator[element] = fma(
                1.0f,
                outputProduct[element],
                outputAccumulator[element] * oldScale[query]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0;
         element < outputAccumulator.get_capacity();
         ++element) {
        if (!outputAccumulator.is_valid_element(element)) continue;
        const auto position =
            outputAccumulator.get_multidimensional_index(element);
        const uint dimension = uint(position[0]);
        const uint query = uint(position[1]);
        if (query >= validQueries) continue;
        const uint outputHeadDim = uint(kVisionAttentionRealHeadDim);
        if (dimension < outputHeadDim) {
            O[(queryStart + query) * numHeads * outputHeadDim
              + head * outputHeadDim + dimension] =
                bfloat(outputAccumulator[element] / rowSum[query]);
        }
    }
}

kernel void mpp_vision_attention_bf16(
    device bfloat* Q [[buffer(0)]],
    device bfloat* K [[buffer(1)]],
    device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant uint& sequenceLength [[buffer(4)]],
    constant uint& numHeads [[buffer(5)]],
    constant VisionAttentionLayout& layout [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    ushort simdLane [[thread_index_in_simdgroup]],
    ushort simdIndex [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scoreTile[
        kVisionAttentionQueries * kVisionAttentionKeys];
    threadgroup float weightTile[
        kVisionAttentionQueries * kVisionAttentionKeys];
    threadgroup float rowMax[kVisionAttentionQueries];
    threadgroup float rowSum[kVisionAttentionQueries];
    threadgroup float oldScale[kVisionAttentionQueries];
    threadgroup float nextMaxTile[kVisionAttentionQueries];
    mpp_vision_attention_bf16_impl(
        Q, K, V, O, sequenceLength, numHeads, layout, tg, lid, simdLane,
        simdIndex, scoreTile, weightTile, rowMax, rowSum, oldScale, nextMaxTile);
}

#endif

#endif // __HAVE_TENSOR__
