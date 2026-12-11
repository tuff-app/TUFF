import Testing
import Foundation
import Metal
@testable import TUFFEngine
import TUFFValidationSupport

/// `encodeRows` must write exactly what `encode` writes for each row alone:
/// speculative verification relies on it to keep greedy output unchanged.
@Suite struct DequantInt4GEMVRowsTests {

    /// Includes specialized decode shapes, a group-32 instance, a remainder
    /// that is not a whole 128-byte block, and strided rows.
    @Test(arguments: [(64, 2_816, 64, 2), (4_096, 2_816, 64, 8), (1_024, 2_816, 64, 3),
                      (40, 4_160, 64, 5), (320, 640, 32, 7), (8, 192, 32, 4),
                      (2_048, 2_048, 64, 6)] as [(Int, Int, Int, Int)])
    func sharedReadMatchesOneRowAtATime(shape: (Int, Int, Int, Int)) throws {
        let (m, n, groupSize, rows) = shape
        var rng = SeedTree(0x524F_5753).key("rows-\(m)-\(n)-\(groupSize)-\(rows)")
        var packed: [UInt8] = []
        var scales: [UInt16] = []
        var biases: [UInt16] = []
        // Quantizing every row on the CPU was most of this test's time. A
        // pool of distinct rows repeated with a prime period keeps
        // neighbouring rows and power-of-two row blocks different.
        let pool = (0..<min(m, 61)).map { _ in
            Quantization.quantizeInt4Affine(
                (0..<n).map { _ in rng.uniform(-0.5, 0.5) }, groupSize: groupSize)
        }
        for index in 0..<m {
            let row = pool[index % pool.count]
            packed += row.packed
            scales += row.scales
            biases += row.biases
        }
        let ctx = try MetalContext()
        let gemv = try DequantInt4GEMV(context: ctx, groupSize: groupSize)
        // Weights at a 2-aligned, not 4-aligned offset, as in resident files.
        let padded = [0, 0] + packed
        let w = try #require(ctx.device.makeBuffer(bytes: padded, length: padded.count,
                                                   options: .storageModeShared))
        let s = try #require(ctx.device.makeBuffer(bytes: scales, length: scales.count * 2,
                                                   options: .storageModeShared))
        let b = try #require(ctx.device.makeBuffer(bytes: biases, length: biases.count * 2,
                                                   options: .storageModeShared))
        let xStride = n + 64, yStride = m + 8
        let x = try #require(Fp16Buffer.make(ctx.device, halves: (0..<(rows * xStride)).map { _ in
            Float16(rng.uniform(-2.0, 2.0)) }))
        let yA = try #require(Fp16Buffer.make(ctx.device, count: rows * yStride))
        let yB = try #require(Fp16Buffer.make(ctx.device, count: rows * yStride))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for r in 0..<rows {
            gemv.encode(commandBuffer: cb, weights: w, weightsOffset: 2, scales: s, biases: b,
                        x: x, xOffset: r * xStride * 2, y: yA, yOffset: r * yStride * 2,
                        m: UInt32(m), n: UInt32(n))
        }
        let encoded = gemv.encodeRows(commandBuffer: cb, weights: w, weightsOffset: 2,
                                      scales: s, scalesOffset: 0, biases: b, biasesOffset: 0,
                                      x: x, xStride: xStride, y: yB, yStride: yStride,
                                      m: UInt32(m), n: UInt32(n), rowCount: rows)
        #expect(encoded)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let a = yA.contents().bindMemory(to: UInt16.self, capacity: rows * yStride)
        let c = yB.contents().bindMemory(to: UInt16.self, capacity: rows * yStride)
        var mismatches = 0
        for r in 0..<rows {
            for i in 0..<m where a[r * yStride + i] != c[r * yStride + i] { mismatches += 1 }
        }
        #expect(mismatches == 0, "\(mismatches) of \(rows * m) outputs differ")
    }

    @Test func refusesRowCountsOutsideTheSharedRange() throws {
        let ctx = try MetalContext()
        let gemv = try DequantInt4GEMV(context: ctx)
        let buffer = try #require(ctx.device.makeBuffer(length: 4096, options: .storageModeShared))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for rows in [0, 1, 9] {
            #expect(!gemv.encodeRows(commandBuffer: cb, weights: buffer, weightsOffset: 0,
                                     scales: buffer, scalesOffset: 0, biases: buffer, biasesOffset: 0,
                                     x: buffer, xStride: 64, y: buffer, yStride: 8,
                                     m: 8, n: 64, rowCount: rows))
        }
        cb.commit()
    }
}
