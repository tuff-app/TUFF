import Testing
import Foundation
import Metal
@testable import TUFFEngine
import TUFFValidationSupport

/// `encodeDownInject` against the three kernels it replaces (down GEMV,
/// low-rank SiLU, injection GEMV), on the same quantized weights and input.
/// Both round each projection to FP16 at the same point, so they agree to
/// FP32 reassociation.
@Suite struct HyperConnectionFusedReadTests {

    /// One INT4 tensor laid out as the resident file stores it: weights at a
    /// 2-aligned but not 4-aligned offset, then BF16 scales, then biases.
    private static func tensor(_ device: MTLDevice, rows: Int, columns: Int,
                               groupSize: Int, rng: inout SplitMix64) -> TensorView {
        var packed: [UInt8] = []
        var scales: [UInt16] = []
        var biases: [UInt16] = []
        for _ in 0..<rows {
            let raw = (0..<columns).map { _ in rng.uniform(-0.5, 0.5) }
            let row = Quantization.quantizeInt4Affine(raw, groupSize: groupSize)
            packed += row.packed
            scales += row.scales
            biases += row.biases
        }
        let weightOffset = 2
        let scaleOffset = (weightOffset + packed.count + 3) & ~3
        let biasOffset = scaleOffset + scales.count * 2
        var bytes = [UInt8](repeating: 0, count: biasOffset + biases.count * 2)
        bytes.replaceSubrange(weightOffset..<(weightOffset + packed.count), with: packed)
        scales.withUnsafeBytes { bytes.replaceSubrange(scaleOffset..<(scaleOffset + $0.count), with: $0) }
        biases.withUnsafeBytes { bytes.replaceSubrange(biasOffset..<(biasOffset + $0.count), with: $0) }
        let buffer = device.makeBuffer(bytes: bytes, length: bytes.count, options: .storageModeShared)!
        return TensorView(buffer: buffer,
                          offset: UInt64(weightOffset), length: UInt64(packed.count),
                          scaleOffset: UInt64(scaleOffset), scaleLength: UInt64(scales.count * 2),
                          biasOffset: UInt64(biasOffset), biasLength: UInt64(biases.count * 2),
                          shape: (UInt32(rows), UInt32(columns), 1, 1), dtype: 0)
    }

    /// Qwen 4's widths at group 64, Flash Next's group 32 with a low rank
    /// (160), and two streams.
    @Test(arguments: [(512, 4, 256, 64), (320, 4, 160, 32), (2048, 4, 256, 64), (384, 2, 128, 64)]
          as [(Int, Int, Int, Int)])
    func fusedReadMatchesSeparateKernels(shape: (Int, Int, Int, Int)) throws {
        let (hidden, streams, lowRank, groupSize) = shape
        let stacked = hidden * streams
        var rng = SeedTree(0x4843_4652).key("hc-fused-\(hidden)-\(lowRank)-\(groupSize)")
        let ctx = try MetalContext()
        let hc = try HyperConnection(context: ctx, groupSize: groupSize)
        #expect(HyperConnection.supportsFusedRead(stackedWidth: stacked, lowRank: lowRank,
                                                  streamCount: streams))
        let int4 = try DequantInt4GEMV(context: ctx, groupSize: groupSize)
        let down = Self.tensor(ctx.device, rows: lowRank, columns: stacked,
                               groupSize: groupSize, rng: &rng)
        let inject = Self.tensor(ctx.device, rows: streams, columns: stacked,
                                 groupSize: groupSize, rng: &rng)
        let normed = Fp16Buffer.make(ctx.device,
            halves: (0..<stacked).map { _ in Float16(rng.uniform(-2.0, 2.0)) })!
        func buffer(_ count: Int) -> MTLBuffer { Fp16Buffer.make(ctx.device, count: count)! }
        let (lowA, injectA) = (buffer(lowRank), buffer(streams))
        let (lowB, injectB) = (buffer(lowRank), buffer(streams))

        let cb = ctx.queue.makeCommandBuffer()!
        int4.encode(commandBuffer: cb, weights: down.buffer, weightsOffset: Int(down.offset),
                    scales: down.buffer, scalesOffset: Int(down.scaleOffset),
                    biases: down.buffer, biasesOffset: Int(down.biasOffset),
                    x: normed, y: lowA, m: UInt32(lowRank), n: UInt32(stacked), splitK: true)
        hc.encodeLowRankSilu(commandBuffer: cb, x: lowA, out: lowA,
                             count: lowRank, streamCount: streams)
        int4.encode(commandBuffer: cb, weights: inject.buffer, weightsOffset: Int(inject.offset),
                    scales: inject.buffer, scalesOffset: Int(inject.scaleOffset),
                    biases: inject.buffer, biasesOffset: Int(inject.biasOffset),
                    x: normed, y: injectA, m: UInt32(streams), n: UInt32(stacked), splitK: true)

        hc.encodeDownInject(commandBuffer: cb, down: down, inject: inject, normed: normed,
                            lowRank: lowB, injectOut: injectB, lowRankCount: lowRank,
                            stackedWidth: stacked, streamCount: streams)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.error == nil)

        for (name, a, b, count) in [("low rank", lowA, lowB, lowRank),
                                    ("inject", injectA, injectB, streams)] {
            let expected = Fp16Buffer.read(a, count: count)
            let actual = Fp16Buffer.read(b, count: count)
            let diff = RelError.maxAbsDiff(actual, expected)
            let scale = expected.map(abs).max() ?? 1
            #expect(diff <= scale * 2e-3, "\(name): max diff \(diff) of \(scale)")
            let finite = actual.allSatisfy { $0.isFinite }
            #expect(finite, "\(name)")
        }
    }

    /// The model-level mixer has no injection gate: the fused kernel then runs
    /// only the down rows and leaves the injection output untouched.
    @Test func mixerWithoutInjectionLeavesInjectOutputAlone() throws {
        let (hidden, streams, lowRank) = (512, 4, 256)
        let stacked = hidden * streams
        var rng = SeedTree(0x4843_4653).key("hc-fused-mixer")
        let ctx = try MetalContext()
        let hc = try HyperConnection(context: ctx)
        let down = Self.tensor(ctx.device, rows: lowRank, columns: stacked,
                               groupSize: 64, rng: &rng)
        let normed = Fp16Buffer.make(ctx.device,
            halves: (0..<stacked).map { _ in Float16(rng.uniform(-2.0, 2.0)) })!
        let low = Fp16Buffer.make(ctx.device, count: lowRank)!
        let sentinel: [Float16] = [7, 7, 7, 7]
        let injectOut = Fp16Buffer.make(ctx.device, halves: sentinel)!
        let cb = ctx.queue.makeCommandBuffer()!
        hc.encodeDownInject(commandBuffer: cb, down: down, inject: nil, normed: normed,
                            lowRank: low, injectOut: injectOut, lowRankCount: lowRank,
                            stackedWidth: stacked, streamCount: streams)
        cb.commit(); cb.waitUntilCompleted()
        #expect(Fp16Buffer.read(injectOut, count: streams) == [7, 7, 7, 7])
        #expect(Fp16Buffer.read(low, count: lowRank).contains { $0 != 0 })
    }
}
