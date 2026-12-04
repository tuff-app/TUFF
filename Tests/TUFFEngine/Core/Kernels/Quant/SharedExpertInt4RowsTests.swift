import Testing
import Foundation
import Metal
@testable import TUFFEngine
import TUFFValidationSupport

/// The verification MLP path must give each row exactly what the one-row
/// path gives it, or speculative decoding would change greedy output.
@Suite struct SharedExpertInt4RowsTests {

    @Test(arguments: [(256, 704, 2, false), (512, 1_408, 4, true), (256, 512, 8, true)]
          as [(Int, Int, Int, Bool)])
    func rowsMatchOneRowAtATime(shape: (Int, Int, Int, Bool)) throws {
        let (d, intermediate, rows, silu) = shape
        var rng = SeedTree(0x4D4C_5052).key("mlp-\(d)-\(intermediate)-\(rows)")
        let ctx = try MetalContext()
        func projection(rows m: Int, cols n: Int) throws -> SharedExpertProjection {
            var packed: [UInt8] = [], scales: [UInt16] = [], biases: [UInt16] = []
            for _ in 0..<m {
                let row = Quantization.quantizeInt4Affine(
                    (0..<n).map { _ in rng.uniform(-0.3, 0.3) }, groupSize: Quantization.groupSize)
                packed += row.packed; scales += row.scales; biases += row.biases
            }
            let w = try #require(ctx.device.makeBuffer(bytes: packed, length: packed.count,
                                                       options: .storageModeShared))
            let s = try #require(ctx.device.makeBuffer(bytes: scales, length: scales.count * 2,
                                                       options: .storageModeShared))
            let b = try #require(ctx.device.makeBuffer(bytes: biases, length: biases.count * 2,
                                                       options: .storageModeShared))
            return SharedExpertProjection(weights: w, scales: s, biases: b,
                                          rows: UInt32(m), cols: UInt32(n))
        }
        let gate = try projection(rows: intermediate, cols: d)
        let up = try projection(rows: intermediate, cols: d)
        let down = try projection(rows: d, cols: intermediate)
        let mlp = try SharedExpertInt4(context: ctx, siluActivation: silu)
        let xStride = d + 32, yStride = d + 16
        let x = try #require(Fp16Buffer.make(ctx.device, halves: (0..<(rows * xStride)).map { _ in
            Float16(rng.uniform(-1.5, 1.5)) }))
        let yA = try #require(Fp16Buffer.make(ctx.device, count: rows * yStride))
        let yB = try #require(Fp16Buffer.make(ctx.device, count: rows * yStride))
        func scratch() throws -> MTLBuffer {
            try #require(Fp16Buffer.make(ctx.device, count: rows * intermediate))
        }
        let g = try scratch(), u = try scratch(), a = try scratch()
        let g2 = try scratch(), u2 = try scratch(), a2 = try scratch()

        let cb = try #require(ctx.queue.makeCommandBuffer())
        for r in 0..<rows {
            try mlp.encode(commandBuffer: cb, x: x, xOffset: r * xStride * 2,
                           gate: gate, up: up, down: down, y: yA, yOffset: r * yStride * 2,
                           scratchGate: g, scratchUp: u, scratchAct: a)
        }
        let encoded = try mlp.encodeRows(commandBuffer: cb, x: x, xOffset: 0, xStride: xStride,
                                     gate: gate, up: up, down: down,
                                     y: yB, yOffset: 0, yStride: yStride,
                                     scratchGate: g2, scratchGateOffset: 0,
                                     scratchUp: u2, scratchUpOffset: 0,
                                     scratchAct: a2, scratchActOffset: 0, rowCount: rows)
        #expect(encoded)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let pa = yA.contents().bindMemory(to: UInt16.self, capacity: rows * yStride)
        let pb = yB.contents().bindMemory(to: UInt16.self, capacity: rows * yStride)
        var mismatches = 0
        for r in 0..<rows {
            for i in 0..<d where pa[r * yStride + i] != pb[r * yStride + i] { mismatches += 1 }
        }
        #expect(mismatches == 0, "\(mismatches) of \(rows * d) outputs differ")
    }

    @Test func refusesScratchThatCannotHoldEveryRow() throws {
        let ctx = try MetalContext()
        let mlp = try SharedExpertInt4(context: ctx)
        let big = try #require(ctx.device.makeBuffer(length: 1 << 20, options: .storageModeShared))
        let small = try #require(Fp16Buffer.make(ctx.device, count: 256))
        let gate = SharedExpertProjection(weights: big, scales: big, biases: big, rows: 256, cols: 128)
        let down = SharedExpertProjection(weights: big, scales: big, biases: big, rows: 128, cols: 256)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        #expect(try !mlp.encodeRows(commandBuffer: cb, x: big, xOffset: 0, xStride: 128,
                                gate: gate, up: gate, down: down, y: big, yOffset: 0, yStride: 128,
                                scratchGate: small, scratchGateOffset: 0,
                                scratchUp: small, scratchUpOffset: 0,
                                scratchAct: small, scratchActOffset: 0, rowCount: 2))
        cb.commit()
    }

    /// A down projection the shared kernel cannot take must make the whole
    /// call decline before anything is encoded.
    @Test func declinesWhenAnyProjectionCannotShareReads() throws {
        let ctx = try MetalContext()
        let mlp = try SharedExpertInt4(context: ctx)
        let big = try #require(ctx.device.makeBuffer(length: 1 << 20, options: .storageModeShared))
        let gate = SharedExpertProjection(weights: big, scales: big, biases: big, rows: 96, cols: 128)
        let down = SharedExpertProjection(weights: big, scales: big, biases: big, rows: 128, cols: 96)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        #expect(try !mlp.encodeRows(commandBuffer: cb, x: big, xOffset: 0, xStride: 128,
                                    gate: gate, up: gate, down: down, y: big, yOffset: 0, yStride: 128,
                                    scratchGate: big, scratchGateOffset: 0,
                                    scratchUp: big, scratchUpOffset: 0,
                                    scratchAct: big, scratchActOffset: 0, rowCount: 2))
        cb.commit()
    }
}
