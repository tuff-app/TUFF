import Testing
import Foundation
import Metal
@testable import TUFFEngine
import TUFFValidationSupport

extension AttentionTests {
    @Test func decodeSpecializationsMatchOriginalBits() throws {
        let ctx = try MetalContext()
        let original = try Attention(context: ctx, environment: [
            "TUFF_ATTENTION_SPECIALIZE_COMBINE": "0",
            "TUFF_ATTENTION_VECTOR_LOADS": "0",
        ])
        let optimized = try Attention(context: ctx, environment: [:])
        let generic = try ctx.pipeline("attention_decode_combine")
        var rng = SeedTree(0xA735).key("decode-specializations")
        func input(_ count: Int) throws -> MTLBuffer {
            let values = (0..<count).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
            return try #require(Fp16Buffer.make(ctx.device, halves: values))
        }

        // Cover both 8-head sliding windows, full Gemma layers and dense
        // Qwen 4. Length 17 leaves empty chunks at the end of the split.
        let cases: [(dim: UInt32, heads: UInt32, kv: UInt32, length: UInt32, ring: UInt32)] = [
            (256, 8, 1, 17, 0), (256, 8, 2, 257, 0),
            (256, 8, 1, 773, 640), (256, 8, 2, 801, 640),
            (512, 8, 1, 131, 0), (512, 8, 2, 257, 0),
            (512, 16, 1, 513, 0), (256, 16, 2, 513, 0),
        ]
        for (dim, heads, kv, length, ring) in cases {
            let sliding = dim == 256 && heads == 8
            let start = sliding && length > 512 ? length - 512 : 0
            func plan(_ attention: Attention, kOffset: Int = 0, vOffset: Int = 0) -> Attention.SplitPlan {
                attention.splitPlan(headDim: dim, numQHeads: heads, numKVHeads: kv,
                                    seqLen: length, kvStart: start, preferGQASWA: sliding,
                                    ringCapacity: ring, kOffset: kOffset, vOffset: vOffset)
            }
            let before = plan(original)
            let after = plan(optimized)
            #expect(before.combinePSO === generic)
            #expect(after.numChunks == 16)
            let specialized = try ctx.pipeline("attention_decode_combine", constants: [
                .init(index: 60, value: .uint32(dim)),
                .init(index: 61, value: .uint32(16)),
                .init(index: 62, value: .uint32(dim == 256 ? 8 : 2)),
                .init(index: 63, value: .bool(true)),
                .init(index: 65, value: .uint32(16)),
            ])
            #expect(after.combinePSO === specialized)
            if sliding {
                var constants: [MetalFunctionConstant] = [
                    .init(index: 60, value: .uint32(dim)),
                    .init(index: 61, value: .uint32(heads)),
                    .init(index: 62, value: .uint32(kv)),
                    .init(index: 63, value: .bool(true)),
                    .init(index: 65, value: .uint32(16)),
                    .init(index: 66, value: .bool(true)),
                ]
                if ring > 0 { constants.append(.init(index: 69, value: .uint32(ring))) }
                let vector = try ctx.pipeline("attention_decode_simd_partial", constants: constants)
                #expect(after.partialPSO === vector)
                #expect(before.partialPSO !== vector)
                #expect(plan(optimized, kOffset: 4).partialPSO === before.partialPSO)
                #expect(plan(optimized, vOffset: 4).partialPSO === before.partialPSO)
            }
            let elements = Int(dim * heads)
            let cacheElements = Int((ring > 0 ? ring : length) * dim * kv)
            let q = try input(elements), k = try input(cacheElements), v = try input(cacheElements)
            let a = try #require(Fp16Buffer.make(ctx.device, count: elements))
            let b = try #require(Fp16Buffer.make(ctx.device, count: elements))
            memset(a.contents(), 0x55, elements * 2)
            memset(b.contents(), 0xaa, elements * 2)
            let cb = try #require(ctx.queue.makeCommandBuffer())
            for (attention, out) in [(original, a), (optimized, b)] {
                if sliding {
                    attention.encodeSWA(commandBuffer: cb, q: q, k: k, v: v, out: out,
                                        headDim: dim, numQHeads: heads, numKVHeads: kv,
                                        seqLen: length, window: 512, scale: 1, ringCapacity: ring)
                } else {
                    attention.encodeFull(commandBuffer: cb, q: q, k: k, v: v, out: out,
                                         headDim: dim, numQHeads: heads, numKVHeads: kv,
                                         seqLen: length, scale: dim == 256 ? 0.0625 : 1)
                }
            }
            cb.commit()
            cb.waitUntilCompleted()
            try #require(cb.status == .completed)
            #expect(memcmp(a.contents(), b.contents(), elements * 2) == 0,
                    "dim=\(dim) heads=\(heads)/\(kv) length=\(length) ring=\(ring)")
        }
    }
}
