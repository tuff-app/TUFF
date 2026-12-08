import Testing
import Foundation
import Metal
@testable import TUFFEngine
import TUFFValidationSupport

@Suite struct DequantInt4GEMVPairTests {

    @Test(arguments: [(512, 2_048, 64, true), (512, 2_048, 64, false), (1_024, 2_816, 64, false),
                      (37, 2_816, 64, false), (40, 4_160, 64, false), (8, 192, 32, false)]
          as [(Int, Int, Int, Bool)])
    func pairMatchesTwoSeparateDispatches(shape: (Int, Int, Int, Bool)) throws {
        let (m, n, groupSize, specialize) = shape
        var rng = SeedTree(0x5041_4952).key("pair-\(m)-\(n)-\(groupSize)-\(specialize)")
        func matrix() -> (packed: [UInt8], scales: [UInt16], biases: [UInt16]) {
            var packed: [UInt8] = [], scales: [UInt16] = [], biases: [UInt16] = []
            for _ in 0..<m {
                let row = Quantization.quantizeInt4Affine(
                    (0..<n).map { _ in rng.uniform(-0.5, 0.5) }, groupSize: groupSize)
                packed += row.packed
                scales += row.scales
                biases += row.biases
            }
            return (packed, scales, biases)
        }
        let ctx = try MetalContext()
        let gemv = try DequantInt4GEMV(context: ctx,
                                       additionalShapes: specialize ? [(m: m, n: n)] : [],
                                       groupSize: groupSize)
        func upload(_ t: (packed: [UInt8], scales: [UInt16], biases: [UInt16])) throws
            -> DequantInt4GEMV.Matrix {
            let padded = [0, 0] + t.packed
            let w = try #require(ctx.device.makeBuffer(bytes: padded, length: padded.count,
                                                       options: .storageModeShared))
            let s = try #require(ctx.device.makeBuffer(bytes: t.scales, length: t.scales.count * 2,
                                                       options: .storageModeShared))
            let b = try #require(ctx.device.makeBuffer(bytes: t.biases, length: t.biases.count * 2,
                                                       options: .storageModeShared))
            return (w, 2, s, 0, b, 0)
        }
        let a = try upload(matrix())
        let b = try upload(matrix())
        let x = try #require(Fp16Buffer.make(ctx.device, halves: (0..<n).map { _ in
            Float16(rng.uniform(-2.0, 2.0)) }))
        let separateA = try #require(Fp16Buffer.make(ctx.device, count: m))
        let separateB = try #require(Fp16Buffer.make(ctx.device, count: m))
        let pairedA = try #require(Fp16Buffer.make(ctx.device, count: m))
        let pairedB = try #require(Fp16Buffer.make(ctx.device, count: m))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for (matrix, y) in [(a, separateA), (b, separateB)] {
            gemv.encode(commandBuffer: cb, weights: matrix.weights, weightsOffset: matrix.weightsOffset,
                        scales: matrix.scales, biases: matrix.biases,
                        x: x, y: y, m: UInt32(m), n: UInt32(n))
        }
        let encoded = gemv.encodePair(commandBuffer: cb, a: a, b: b, x: x, xOffset: 0,
                                      yA: pairedA, yAOffset: 0, yB: pairedB, yBOffset: 0,
                                      m: UInt32(m), n: UInt32(n))
        #expect(encoded)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.error == nil)
        var mismatches = 0
        for (separate, paired) in [(separateA, pairedA), (separateB, pairedB)] {
            let s = separate.contents().bindMemory(to: UInt16.self, capacity: m)
            let p = paired.contents().bindMemory(to: UInt16.self, capacity: m)
            for i in 0..<m where s[i] != p[i] { mismatches += 1 }
        }
        #expect(mismatches == 0, "\(mismatches) of \(2 * m) outputs differ")
    }
}
