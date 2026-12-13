import Foundation
import Metal
import Testing
@testable import TUFFEngine
import TUFFValidationSupport

@Suite struct PrefillRouterTests {
    private static let experts = 16
    private static let d = 128
    private static let topK = 8

    @Test func tokenExpertPairLayoutIsStable() {
        #expect(MemoryLayout<PrefillTokenExpertPair>.size == 16)
        #expect(MemoryLayout<PrefillTokenExpertPair>.stride == 16)
        #expect(MemoryLayout.offset(of: \PrefillTokenExpertPair.token) == .some(0))
        #expect(MemoryLayout.offset(of: \PrefillTokenExpertPair.expert) == .some(4))
        #expect(MemoryLayout.offset(of: \PrefillTokenExpertPair.rank) == .some(8))
        #expect(MemoryLayout.offset(of: \PrefillTokenExpertPair.weightBitsAndReserved) == .some(12))
    }

    @Test func tokenExpertPairsAreTokenMajor() {
        let weights: [Float16] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6].map { Float16($0) }
        let pairs = PrefillRouter.makeTokenExpertPairs(indices: [3, 1, 2, 4, 0, 5],
                                                       weights: weights,
                                                       queryCount: 2,
                                                       topK: 3)
        #expect(pairs.map(\.token) == [0, 0, 0, 1, 1, 1])
        #expect(pairs.map(\.rank) == [0, 1, 2, 0, 1, 2])
        #expect(pairs.map(\.expert) == [3, 1, 2, 4, 0, 5])
        #expect(pairs.map { Float($0.weight) } == weights.map { Float($0) })
    }

    @Test func blockGemma4RouterMatchesRepeatedScalarRows() throws {
        var rng = SplitMix64(seed: 0x9A7E_2026)
        let rows = 3
        let hiddenStride = Self.d + 13
        let weights = Self.makeStableWeights(rng: &rng)
        let hidden = Self.makeHiddenBlock(rows: rows,
                                          rowStride: hiddenStride,
                                          d: Self.d,
                                          rng: &rng,
                                          sentinel: Float16(-31.0))
        let effectiveScale = (0..<Self.d).map { _ in
            rng.uniform(0.5, 1.5) / Float(Self.d).squareRoot()
        }
        let perExpertScale = (0..<Self.experts).map { _ in rng.uniform(0.6, 1.4) }

        let ctx = try MetalContext()
        let moe = try MoE(context: ctx)
        let prefill = try PrefillRouter(context: ctx)
        let buffers = try Self.makeBuffers(ctx: ctx,
                                           weights: weights,
                                           hidden: hidden,
                                           effectiveScale: effectiveScale,
                                           perExpertScale: perExpertScale,
                                           rows: rows)

        var expectedIndices = [UInt32]()
        var expectedWeights = [Float16]()
        for row in 0..<rows {
            let compactHidden = Array(hidden[(row * hiddenStride)..<(row * hiddenStride + Self.d)])
            let (idx, wt) = try Self.runScalarRouter(ctx: ctx,
                                                     moe: moe,
                                                     buffers: buffers,
                                                     hiddenRow: compactHidden)
            expectedIndices.append(contentsOf: idx)
            expectedWeights.append(contentsOf: wt)
        }

        guard let cb = ctx.queue.makeCommandBuffer() else {
            Issue.record("Failed to make command buffer")
            return
        }
        prefill.encodeGemma4Block(commandBuffer: cb,
                                  weights: buffers.weights,
                                  scales: buffers.scales,
                                  biases: buffers.biases,
                                  hidden: buffers.hidden,
                                  effectiveScale: buffers.effectiveScale,
                                  perExpertScale: buffers.perExpertScale,
                                  outIndices: buffers.blockIndices,
                                  outWeights: buffers.blockWeights,
                                  queryCount: UInt32(rows),
                                  numExperts: UInt32(Self.experts),
                                  d: UInt32(Self.d),
                                  topK: UInt32(Self.topK),
                                  hiddenStrideElements: UInt32(hiddenStride))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let gotIndices = Self.readUInt32(buffers.blockIndices, count: rows * Self.topK)
        let gotWeights = Fp16Buffer.readHalf(buffers.blockWeights, count: rows * Self.topK)
        #expect(gotIndices == expectedIndices)
        Self.assertWeightsClose(gotWeights, expectedWeights, tolerance: 5e-3)
        Self.assertPaddingUnchanged(buffer: buffers.hidden,
                                    original: hidden,
                                    rows: rows,
                                    rowStride: hiddenStride,
                                    used: Self.d)
    }

    @Test func blockGemma4RouterNearTieMatchesScalarPath() throws {
        let weights = Self.makeNearTieWeights()
        let hidden = [Float16](repeating: 1, count: Self.d)
        let effectiveScale = [Float](repeating: 1, count: Self.d)
        let perExpertScale = [Float](repeating: 1, count: Self.experts)
        let ctx = try MetalContext()
        let moe = try MoE(context: ctx)
        let prefill = try PrefillRouter(context: ctx)
        let buffers = try Self.makeBuffers(ctx: ctx,
                                           weights: weights,
                                           hidden: hidden,
                                           effectiveScale: effectiveScale,
                                           perExpertScale: perExpertScale,
                                           rows: 1)
        let (scalar, _) = try Self.runScalarRouter(ctx: ctx,
                                                   moe: moe,
                                                   buffers: buffers,
                                                   hiddenRow: hidden)

        guard let cb = ctx.queue.makeCommandBuffer() else {
            Issue.record("Failed to make command buffer")
            return
        }
        prefill.encodeGemma4Block(commandBuffer: cb,
                                  weights: buffers.weights,
                                  scales: buffers.scales,
                                  biases: buffers.biases,
                                  hidden: buffers.hidden,
                                  effectiveScale: buffers.effectiveScale,
                                  perExpertScale: buffers.perExpertScale,
                                  outIndices: buffers.blockIndices,
                                  outWeights: buffers.blockWeights,
                                  queryCount: 1,
                                  numExperts: UInt32(Self.experts),
                                  d: UInt32(Self.d),
                                  topK: UInt32(Self.topK),
                                  hiddenStrideElements: UInt32(Self.d))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let block = Self.readUInt32(buffers.blockIndices, count: Self.topK)
        #expect(block == scalar)
    }

    @Test func tiledGemma4RouterIsBitExactWithScalarIncludingTiesAndNearTies() throws {
        let ctx = try MetalContext()
        for groupSize in [32, 64] {
            let rows = 37
            let numExperts = 256
            let d = 128
            let topK = 8
            let hiddenStride = d + 7
            let groupsPerRow = d / groupSize

            var rng = SplitMix64(seed: 0x51C0_0000 ^ UInt64(groupSize))
            var packed = [UInt8](repeating: 0, count: numExperts * d)
            var scales = [UInt16](repeating: 0, count: numExperts * groupsPerRow)
            var biases = [UInt16](repeating: 0, count: numExperts * groupsPerRow)
            for i in packed.indices { packed[i] = UInt8(rng.next() & 0xFF) }
            for i in scales.indices {
                scales[i] = Quantization.bf16Bits(rng.uniform(-0.01, 0.01))
                biases[i] = Quantization.bf16Bits(rng.uniform(-0.05, 0.05))
            }
            // Inject an exact tie between experts 19 and 203, and an adversarial
            // near-tie where FP16 weight materialization would lose a 2^-11 bias
            // between experts 50 and 51.
            for k in 0..<d { packed[203 * d + k] = packed[19 * d + k] }
            for g in 0..<groupsPerRow {
                scales[203 * groupsPerRow + g] = scales[19 * groupsPerRow + g]
                biases[203 * groupsPerRow + g] = biases[19 * groupsPerRow + g]
            }
            for e in [50, 51] {
                for k in 0..<d { packed[e * d + k] = (k == 0) ? 3 : 0 }
                for g in 0..<groupsPerRow {
                    scales[e * groupsPerRow + g] = (g == 0) ? Quantization.bf16Bits(1.0) : 0
                    biases[e * groupsPerRow + g] = 0
                }
            }
            biases[51 * groupsPerRow + 0] = Quantization.bf16Bits(Float(1.0 / 2048.0))

            var hidden = Self.makeHiddenBlock(
                rows: rows, rowStride: hiddenStride, d: d, rng: &rng, sentinel: Float16(-9.0))
            // Row 17 exercises the exact adversarial counterexample: x[0] = 1, rest 0.
            for k in 0..<d { hidden[17 * hiddenStride + k] = (k == 0) ? Float16(1.0) : Float16(0.0) }

            var effectiveScale = (0..<d).map { _ in
                Quantization.bf16Bits(rng.uniform(0.5, 1.5))
            }
            effectiveScale[0] = Quantization.bf16Bits(1.0)
            let perExpertScale = (0..<numExperts).map { _ in
                Quantization.bf16Bits(rng.uniform(0.6, 1.4))
            }

            let prefill = try PrefillRouter(context: ctx, groupSize: groupSize)
            let wBuf = ctx.device.makeBuffer(bytes: packed, length: packed.count, options: .storageModeShared)!
            let sBuf = ctx.device.makeBuffer(bytes: scales, length: scales.count * 2, options: .storageModeShared)!
            let bBuf = ctx.device.makeBuffer(bytes: biases, length: biases.count * 2, options: .storageModeShared)!
            let hBuf = ctx.device.makeBuffer(bytes: hidden, length: hidden.count * 2, options: .storageModeShared)!
            let eBuf = ctx.device.makeBuffer(bytes: effectiveScale, length: effectiveScale.count * 2, options: .storageModeShared)!
            let pBuf = ctx.device.makeBuffer(bytes: perExpertScale, length: perExpertScale.count * 2, options: .storageModeShared)!
            let scalarIdx = ctx.device.makeBuffer(length: rows * topK * 4, options: .storageModeShared)!
            let scalarWt = ctx.device.makeBuffer(length: rows * topK * 2, options: .storageModeShared)!
            let tiledIdx = ctx.device.makeBuffer(length: rows * topK * 4, options: .storageModeShared)!
            let tiledWt = ctx.device.makeBuffer(length: rows * topK * 2, options: .storageModeShared)!

            let cb = ctx.queue.makeCommandBuffer()!
            prefill.encodeGemma4Block(
                commandBuffer: cb, weights: wBuf, scales: sBuf, biases: bBuf,
                hidden: hBuf, effectiveScale: eBuf, perExpertScale: pBuf,
                outIndices: scalarIdx, outWeights: scalarWt,
                queryCount: UInt32(rows), numExperts: UInt32(numExperts),
                d: UInt32(d), topK: UInt32(topK),
                hiddenStrideElements: UInt32(hiddenStride), forceScalar: true)
            #expect(!prefill.lastGemma4UsedTiled)
            prefill.encodeGemma4Block(
                commandBuffer: cb, weights: wBuf, scales: sBuf, biases: bBuf,
                hidden: hBuf, effectiveScale: eBuf, perExpertScale: pBuf,
                outIndices: tiledIdx, outWeights: tiledWt,
                queryCount: UInt32(rows), numExperts: UInt32(numExperts),
                d: UInt32(d), topK: UInt32(topK),
                hiddenStrideElements: UInt32(hiddenStride), forceScalar: false)
            #expect(prefill.lastGemma4UsedTiled,
                    "tiled router unexpectedly fell back to scalar for groupSize=\(groupSize)")
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)

            let gotIdx = Self.readUInt32(tiledIdx, count: rows * topK)
            let expIdx = Self.readUInt32(scalarIdx, count: rows * topK)
            let gotWt = Fp16Buffer.readHalf(tiledWt, count: rows * topK).map(\.bitPattern)
            let expWt = Fp16Buffer.readHalf(scalarWt, count: rows * topK).map(\.bitPattern)
            #expect(gotIdx == expIdx, "tiled router indices diverged for groupSize=\(groupSize)")
            #expect(gotWt == expWt, "tiled router weights diverged for groupSize=\(groupSize)")
            // Adversarial row 17 must pick expert 51 ahead of expert 50.
            let row17 = Array(gotIdx[(17 * topK)..<(18 * topK)])
            #expect(row17[0] == 51 && row17[1] == 50)
        }
    }

    @Test func tiledGemma4RouterMatchesScalarOnEdgeCasesAndScratchReuse() throws {
        let ctx = try MetalContext()
        let prefill = try PrefillRouter(context: ctx, groupSize: 64)
        let d = 128
        let groupsPerRow = d / 64

        // Cover max 512 experts, ragged count (37), topK > numExperts (5 < 8),
        // nonfinite inputs (-inf/+inf/NaN), nonzero offsets, and scratch reuse
        // from large (512 experts) down to smaller shapes on one PrefillRouter.
        let configs: [(rows: Int, numExperts: Int, topK: Int, nonfinite: Bool, offsets: Bool)] = [
            (20, 512, 8, false, false),
            (19, 37, 6, true, true),
            (17, 5, 8, false, true),
        ]
        var rng = SplitMix64(seed: 0x51ED_E6CE)
        for cfg in configs {
            let hiddenStride = d + 11
            var packed = [UInt8](repeating: 0, count: cfg.numExperts * d)
            for i in packed.indices { packed[i] = UInt8(truncatingIfNeeded: rng.next()) }
            var scales = (0..<(cfg.numExperts * groupsPerRow)).map { _ in
                Quantization.bf16Bits(rng.uniform(-0.02, 0.02))
            }
            let biases = (0..<(cfg.numExperts * groupsPerRow)).map { _ in
                Quantization.bf16Bits(rng.uniform(-0.02, 0.02))
            }
            var hidden = Self.makeHiddenBlock(
                rows: cfg.rows, rowStride: hiddenStride, d: d, rng: &rng, sentinel: Float16(-7.0))
            let effectiveScale = (0..<d).map { _ in Quantization.bf16Bits(rng.uniform(0.5, 1.5)) }
            let perExpertScale = (0..<cfg.numExperts).map { _ in Quantization.bf16Bits(rng.uniform(0.6, 1.4)) }

            if cfg.nonfinite {
                // Row 0: -infinity logits, Row 1: +infinity tie, Row 2: NaN.
                hidden[0 * hiddenStride + 0] = -Float16.infinity
                hidden[1 * hiddenStride + 0] = Float16.infinity
                hidden[2 * hiddenStride + 0] = Float16.nan
                scales[0] = Quantization.bf16Bits(1.0)
                scales[groupsPerRow] = Quantization.bf16Bits(1.0)
            }

            let wOff = cfg.offsets ? 13 : 0
            let sOff = cfg.offsets ? 6 : 0
            let bOff = cfg.offsets ? 10 : 0
            let hOff = cfg.offsets ? 14 : 0
            let eOff = cfg.offsets ? 8 : 0
            let pOff = cfg.offsets ? 4 : 0
            let idxOff = cfg.offsets ? 12 : 0
            let wtOff = cfg.offsets ? 16 : 0

            let wBuf = ctx.device.makeBuffer(
                bytes: [UInt8](repeating: 0x5A, count: wOff) + packed,
                length: wOff + packed.count, options: .storageModeShared)!
            let sBuf = ctx.device.makeBuffer(
                bytes: [UInt16](repeating: 0x3C00, count: sOff / 2) + scales,
                length: sOff + scales.count * 2, options: .storageModeShared)!
            let bBuf = ctx.device.makeBuffer(
                bytes: [UInt16](repeating: 0x3C00, count: bOff / 2) + biases,
                length: bOff + biases.count * 2, options: .storageModeShared)!
            let hBuf = ctx.device.makeBuffer(
                bytes: [Float16](repeating: Float16(3.0), count: hOff / 2) + hidden,
                length: hOff + hidden.count * 2, options: .storageModeShared)!
            let eBuf = ctx.device.makeBuffer(
                bytes: [UInt16](repeating: 0x3F80, count: eOff / 2) + effectiveScale,
                length: eOff + effectiveScale.count * 2, options: .storageModeShared)!
            let pBuf = ctx.device.makeBuffer(
                bytes: [UInt16](repeating: 0x3F80, count: pOff / 2) + perExpertScale,
                length: pOff + perExpertScale.count * 2, options: .storageModeShared)!

            let outCount = cfg.rows * cfg.topK
            let scalarIdx = ctx.device.makeBuffer(length: idxOff + outCount * 4, options: .storageModeShared)!
            let scalarWt = ctx.device.makeBuffer(length: wtOff + outCount * 2, options: .storageModeShared)!
            let tiledIdx = ctx.device.makeBuffer(length: idxOff + outCount * 4, options: .storageModeShared)!
            let tiledWt = ctx.device.makeBuffer(length: wtOff + outCount * 2, options: .storageModeShared)!
            memset(scalarIdx.contents(), 0xCC, scalarIdx.length)
            memset(scalarWt.contents(), 0xCC, scalarWt.length)
            memset(tiledIdx.contents(), 0xCC, tiledIdx.length)
            memset(tiledWt.contents(), 0xCC, tiledWt.length)

            let cb = ctx.queue.makeCommandBuffer()!
            prefill.encodeGemma4Block(
                commandBuffer: cb,
                weights: wBuf, weightsOffset: wOff,
                scales: sBuf, scalesOffset: sOff,
                biases: bBuf, biasesOffset: bOff,
                hidden: hBuf, hiddenOffset: hOff,
                effectiveScale: eBuf, effectiveScaleOffset: eOff,
                perExpertScale: pBuf, perExpertScaleOffset: pOff,
                outIndices: scalarIdx, outIndicesOffset: idxOff,
                outWeights: scalarWt, outWeightsOffset: wtOff,
                queryCount: UInt32(cfg.rows), numExperts: UInt32(cfg.numExperts),
                d: UInt32(d), topK: UInt32(cfg.topK),
                hiddenStrideElements: UInt32(hiddenStride), forceScalar: true)
            #expect(!prefill.lastGemma4UsedTiled)
            prefill.encodeGemma4Block(
                commandBuffer: cb,
                weights: wBuf, weightsOffset: wOff,
                scales: sBuf, scalesOffset: sOff,
                biases: bBuf, biasesOffset: bOff,
                hidden: hBuf, hiddenOffset: hOff,
                effectiveScale: eBuf, effectiveScaleOffset: eOff,
                perExpertScale: pBuf, perExpertScaleOffset: pOff,
                outIndices: tiledIdx, outIndicesOffset: idxOff,
                outWeights: tiledWt, outWeightsOffset: wtOff,
                queryCount: UInt32(cfg.rows), numExperts: UInt32(cfg.numExperts),
                d: UInt32(d), topK: UInt32(cfg.topK),
                hiddenStrideElements: UInt32(hiddenStride), forceScalar: false)
            #expect(prefill.lastGemma4UsedTiled)
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)

            #expect(memcmp(scalarIdx.contents(), tiledIdx.contents(), scalarIdx.length) == 0,
                    "indices diverged for \(cfg)")
            #expect(memcmp(scalarWt.contents(), tiledWt.contents(), scalarWt.length) == 0,
                    "weights diverged for \(cfg)")
        }
    }

    @Test func blockMiniMaxRouterMatchesRepeatedScalarRows() throws {
        var rng = SplitMix64(seed: 0x4D32_7001)
        let rows = 3
        let hiddenStride = Self.d + 9
        let weights = Self.makeStableWeights(rng: &rng)
        let hidden = Self.makeHiddenBlock(
            rows: rows, rowStride: hiddenStride, d: Self.d,
            rng: &rng, sentinel: Float16(-17))
        let effectiveScale = (0..<Self.d).map { _ in rng.uniform(0.5, 1.5) }
        var correction = [Float](repeating: 0, count: Self.experts)
        correction[0] = 1.5
        correction[9] = 0.75

        let ctx = try MetalContext()
        let moe = try MoE(context: ctx)
        let prefill = try PrefillRouter(context: ctx)
        let buffers = try Self.makeBuffers(
            ctx: ctx, weights: weights, hidden: hidden,
            effectiveScale: effectiveScale,
            perExpertScale: [Float](repeating: 1, count: Self.experts),
            rows: rows, correction: correction)
        var expectedIndices: [UInt32] = []
        var expectedWeights: [Float16] = []
        for row in 0..<rows {
            let compact = Array(hidden[
                (row * hiddenStride)..<(row * hiddenStride + Self.d)])
            let result = try Self.runScalarMiniMax(
                ctx: ctx, moe: moe, buffers: buffers, hiddenRow: compact)
            expectedIndices.append(contentsOf: result.0)
            expectedWeights.append(contentsOf: result.1)
        }

        guard let cb = ctx.queue.makeCommandBuffer() else {
            throw RouterTestError.allocationFailed
        }
        prefill.encodeMiniMaxBlock(
            commandBuffer: cb,
            weights: buffers.weights, scales: buffers.scales,
            biases: buffers.biases, hidden: buffers.hidden,
            effectiveScale: buffers.effectiveScale,
            correctionBias: buffers.correctionBias,
            outIndices: buffers.blockIndices, outWeights: buffers.blockWeights,
            queryCount: UInt32(rows), numExperts: UInt32(Self.experts),
            d: UInt32(Self.d), topK: UInt32(Self.topK),
            hiddenStrideElements: UInt32(hiddenStride))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        #expect(Self.readUInt32(
            buffers.blockIndices, count: rows * Self.topK) == expectedIndices)
        Self.assertWeightsClose(
            Fp16Buffer.readHalf(buffers.blockWeights, count: rows * Self.topK),
            expectedWeights, tolerance: 5e-3)
        Self.assertPaddingUnchanged(
            buffer: buffers.hidden, original: hidden,
            rows: rows, rowStride: hiddenStride, used: Self.d)
    }

    private struct RouterBuffers {
        let weights: MTLBuffer
        let scales: MTLBuffer
        let biases: MTLBuffer
        let hidden: MTLBuffer
        let effectiveScale: MTLBuffer
        let perExpertScale: MTLBuffer
        let correctionBias: MTLBuffer
        let blockIndices: MTLBuffer
        let blockWeights: MTLBuffer
    }

    private static func makeBuffers(ctx: MetalContext,
                                    weights: [[Float]],
                                    hidden: [Float16],
                                    effectiveScale: [Float],
                                    perExpertScale: [Float],
                                    rows: Int,
                                    correction: [Float]? = nil) throws -> RouterBuffers {
        let packed = packWeights(weights)
        let effBits = effectiveScale.map { Quantization.bf16Bits($0) }
        let pesBits = perExpertScale.map { Quantization.bf16Bits($0) }
        let correctionValues = correction
            ?? [Float](repeating: 0, count: Self.experts)
        guard let wBuf = ctx.device.makeBuffer(bytes: packed.packed,
                                               length: packed.packed.count,
                                               options: .storageModeShared),
              let sBuf = ctx.device.makeBuffer(bytes: packed.scales,
                                               length: packed.scales.count * MemoryLayout<UInt16>.size,
                                               options: .storageModeShared),
              let bBuf = ctx.device.makeBuffer(bytes: packed.biases,
                                               length: packed.biases.count * MemoryLayout<UInt16>.size,
                                               options: .storageModeShared),
              let hBuf = ctx.device.makeBuffer(bytes: hidden,
                                               length: hidden.count * MemoryLayout<Float16>.size,
                                               options: .storageModeShared),
              let eBuf = ctx.device.makeBuffer(bytes: effBits,
                                               length: effBits.count * MemoryLayout<UInt16>.size,
                                               options: .storageModeShared),
              let pBuf = ctx.device.makeBuffer(bytes: pesBits,
                                               length: pesBits.count * MemoryLayout<UInt16>.size,
                                               options: .storageModeShared),
              let cBuf = ctx.device.makeBuffer(bytes: correctionValues,
                                               length: correctionValues.count * MemoryLayout<Float>.size,
                                               options: .storageModeShared),
              let idxBuf = ctx.device.makeBuffer(length: rows * Self.topK * MemoryLayout<UInt32>.size,
                                                 options: .storageModeShared),
              let wtBuf = ctx.device.makeBuffer(length: rows * Self.topK * MemoryLayout<Float16>.size,
                                                options: .storageModeShared) else {
            throw RouterTestError.allocationFailed
        }
        return RouterBuffers(weights: wBuf,
                             scales: sBuf,
                             biases: bBuf,
                             hidden: hBuf,
                             effectiveScale: eBuf,
                             perExpertScale: pBuf,
                             correctionBias: cBuf,
                             blockIndices: idxBuf,
                             blockWeights: wtBuf)
    }

    private static func runScalarMiniMax(ctx: MetalContext,
                                         moe: MoE,
                                         buffers: RouterBuffers,
                                         hiddenRow: [Float16]) throws
        -> ([UInt32], [Float16]) {
        guard let hidden = ctx.device.makeBuffer(
                  bytes: hiddenRow,
                  length: hiddenRow.count * MemoryLayout<Float16>.size,
                  options: .storageModeShared),
              let indices = ctx.device.makeBuffer(
                  length: Self.topK * MemoryLayout<UInt32>.size,
                  options: .storageModeShared),
              let weights = ctx.device.makeBuffer(
                  length: Self.topK * MemoryLayout<Float16>.size,
                  options: .storageModeShared),
              let cb = ctx.queue.makeCommandBuffer() else {
            throw RouterTestError.allocationFailed
        }
        moe.encodeRouterMiniMax(
            commandBuffer: cb,
            weights: buffers.weights, scales: buffers.scales,
            biases: buffers.biases, hidden: hidden,
            effectiveScale: buffers.effectiveScale,
            correctionBias: buffers.correctionBias,
            outIndices: indices, outWeights: weights,
            numExperts: UInt32(Self.experts), d: UInt32(Self.d),
            topK: UInt32(Self.topK))
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
        return (readUInt32(indices, count: Self.topK),
                Fp16Buffer.readHalf(weights, count: Self.topK))
    }

    private static func runScalarRouter(ctx: MetalContext,
                                        moe: MoE,
                                        buffers: RouterBuffers,
                                        hiddenRow: [Float16]) throws -> ([UInt32], [Float16]) {
        guard let hBuf = ctx.device.makeBuffer(bytes: hiddenRow,
                                               length: hiddenRow.count * MemoryLayout<Float16>.size,
                                               options: .storageModeShared),
              let idxBuf = ctx.device.makeBuffer(length: Self.topK * MemoryLayout<UInt32>.size,
                                                 options: .storageModeShared),
              let wtBuf = ctx.device.makeBuffer(length: Self.topK * MemoryLayout<Float16>.size,
                                                options: .storageModeShared),
              let cb = ctx.queue.makeCommandBuffer() else {
            throw RouterTestError.allocationFailed
        }
        moe.encodeRouterGemma4(commandBuffer: cb,
                               weights: buffers.weights,
                               scales: buffers.scales,
                               biases: buffers.biases,
                               hidden: hBuf,
                               effectiveScale: buffers.effectiveScale,
                               perExpertScale: buffers.perExpertScale,
                               outIndices: idxBuf,
                               outWeights: wtBuf,
                               numExperts: UInt32(Self.experts),
                               d: UInt32(Self.d),
                               topK: UInt32(Self.topK))
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error {
            throw error
        }
        return (readUInt32(idxBuf, count: Self.topK),
                Fp16Buffer.readHalf(wtBuf, count: Self.topK))
    }

    private static func makeStableWeights(rng: inout SplitMix64) -> [[Float]] {
        (0..<Self.experts).map { expert in
            let bias = Float(expert) * 0.015
            return (0..<Self.d).map { _ in rng.uniform(-0.04, 0.04) + bias }
        }
    }

    private static func makeNearTieWeights() -> [[Float]] {
        var weights = [[Float]](repeating: [Float](repeating: 0, count: Self.d),
                                count: Self.experts)
        for expert in 0..<Self.experts {
            let gain: Float
            if expert < 7 {
                gain = 1.0 - Float(expert) * 0.05
            } else if expert == 7 {
                gain = 0.50
            } else if expert == 8 {
                gain = 0.50 * (1.0 + 1e-4)
            } else {
                gain = 0.40 - Float(expert - 9) * 0.02
            }
            for k in 0..<Self.d {
                let pattern = 0.25 + Float((k * 37 + 11) % 97) / 97.0
                weights[expert][k] = pattern * gain
            }
        }
        return weights
    }

    private static func makeHiddenBlock(rows: Int,
                                        rowStride: Int,
                                        d: Int,
                                        rng: inout SplitMix64,
                                        sentinel: Float16) -> [Float16] {
        var values = [Float16](repeating: sentinel, count: rows * rowStride)
        for row in 0..<rows {
            for i in 0..<d {
                values[row * rowStride + i] = Float16(rng.uniform(-1.0, 1.0))
            }
        }
        return values
    }

    private static func packWeights(_ weights: [[Float]])
        -> (packed: [UInt8], scales: [UInt16], biases: [UInt16])
    {
        let eCount = weights.count
        let d = weights[0].count
        let groupsPerRow = d / Quantization.groupSize
        var packed = [UInt8](repeating: 0, count: eCount * d)
        var scales = [UInt16](repeating: 0, count: eCount * groupsPerRow)
        var biases = [UInt16](repeating: 0, count: eCount * groupsPerRow)
        for e in 0..<eCount {
            let q = Quantization.quantizeInt8Affine(weights[e])
            for i in 0..<d {
                packed[e * d + i] = q.packed[i]
            }
            for g in 0..<groupsPerRow {
                scales[e * groupsPerRow + g] = q.scales[g]
                biases[e * groupsPerRow + g] = q.biases[g]
            }
        }
        return (packed, scales, biases)
    }

    private static func readUInt32(_ buffer: MTLBuffer, count: Int) -> [UInt32] {
        (0..<count).map {
            buffer.contents().load(fromByteOffset: $0 * MemoryLayout<UInt32>.size,
                                   as: UInt32.self)
        }
    }

    private static func assertWeightsClose(_ got: [Float16],
                                           _ expected: [Float16],
                                           tolerance: Float) {
        var maxAbs: Float = 0
        for i in got.indices {
            maxAbs = max(maxAbs, abs(Float(got[i]) - Float(expected[i])))
        }
        #expect(maxAbs <= tolerance, "route weight maxAbsDiff=\(maxAbs)")
    }

    private static func assertPaddingUnchanged(buffer: MTLBuffer,
                                               original: [Float16],
                                               rows: Int,
                                               rowStride: Int,
                                               used: Int) {
        let got = Fp16Buffer.readHalf(buffer, count: original.count)
        for row in 0..<rows {
            for i in used..<rowStride {
                let idx = row * rowStride + i
                #expect(got[idx] == original[idx], "padding changed at row \(row) element \(i)")
            }
        }
    }

    private enum RouterTestError: Error {
        case allocationFailed
    }
}
