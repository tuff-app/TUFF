import Testing
import Foundation
import Metal
@testable import TUFFEngine
import TUFFValidationSupport

/// The INT8 decode kernels' ushort path (`FC_INT8_U16`) reads the same bytes
/// in the same order with wider loads, so it must match the byte path bit
/// for bit, at the shapes the real models use and at shape-specialized ones.
@Suite(.serialized) struct DequantInt8U16ParityTests {

    private struct Matrix {
        let weights: MTLBuffer
        let scales: MTLBuffer
        let biases: MTLBuffer
        let rows: Int
        let columns: Int
        var projection: SharedExpertProjection {
            SharedExpertProjection(weights: weights, scales: scales, biases: biases,
                                   rows: UInt32(rows), cols: UInt32(columns))
        }
    }

    /// Raw random bytes, scales and biases: the kernels never interpret the
    /// bytes beyond `q * s + b`, and raw values reach every bit pattern.
    private static func matrix(_ device: MTLDevice, rows: Int, columns: Int,
                               seed: UInt64) throws -> Matrix {
        var rng = SeedTree(seed).key("int8-u16-\(rows)x\(columns)")
        let groups = rows * columns / 64
        let bytes = (0..<(rows * columns)).map { _ in UInt8(rng.uniform(0, 255.99)) }
        let scales = (0..<groups).map { _ in Quantization.bf16Bits(rng.uniform(0.0005, 0.02)) }
        let biases = (0..<groups).map { _ in Quantization.bf16Bits(rng.uniform(-1.5, 1.5)) }
        return Matrix(
            weights: try #require(device.makeBuffer(bytes: bytes, length: bytes.count,
                                                    options: .storageModeShared)),
            scales: try #require(device.makeBuffer(bytes: scales, length: groups * 2,
                                                   options: .storageModeShared)),
            biases: try #require(device.makeBuffer(bytes: biases, length: groups * 2,
                                                   options: .storageModeShared)),
            rows: rows, columns: columns)
    }

    private static func input(_ device: MTLDevice, count: Int, seed: UInt64) throws -> MTLBuffer {
        var rng = SeedTree(seed).key("int8-u16-x\(count)")
        let values = (0..<count).map { _ in Float16(rng.uniform(-2, 2)) }
        return try #require(device.makeBuffer(bytes: values, length: count * 2,
                                              options: .storageModeShared))
    }

    private static func run(_ context: MetalContext, _ body: (MTLCommandBuffer) throws -> Void) throws {
        let cb = try #require(context.queue.makeCommandBuffer())
        try body(cb)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed)
    }

    /// Router and scalar gate (M = 1), 26B's shared shapes (specialized),
    /// 12B QAT's dense down projection and an odd group count.
    @Test(arguments: [(1, 2048), (128, 2816), (2816, 2112), (2112, 2816), (3840, 15360), (40, 1344)])
    func gemvMatchesBytePath(shape: (Int, Int)) throws {
        let (m, n) = shape
        let context = try MetalContext()
        let w = try Self.matrix(context.device, rows: m, columns: n, seed: 0xA1)
        let x = try Self.input(context.device, count: n, seed: 0xB2)
        let reference = try #require(context.device.makeBuffer(length: m * 2, options: .storageModeShared))
        let candidate = try #require(context.device.makeBuffer(length: m * 2, options: .storageModeShared))
        let kernel = try DequantInt8GEMV(context: context,
                                         additionalShapes: [(m: m, n: n)])
        kernel.u16Enabled = false
        try Self.run(context) { cb in
            kernel.encode(commandBuffer: cb, weights: w.weights, scales: w.scales, biases: w.biases,
                          x: x, y: reference, m: UInt32(m), n: UInt32(n))
        }
        #expect(kernel.u16Dispatches == 0)
        kernel.u16Enabled = true
        try Self.run(context) { cb in
            kernel.encode(commandBuffer: cb, weights: w.weights, scales: w.scales, biases: w.biases,
                          x: x, y: candidate, m: UInt32(m), n: UInt32(n))
        }
        #expect(kernel.u16Dispatches == 1)
        #expect(memcmp(reference.contents(), candidate.contents(), m * 2) == 0,
                "INT8 GEMV \(m)x\(n) differs on the ushort path")
    }

    /// An odd weight offset cannot take ushort loads: the byte path runs.
    @Test func misalignedWeightsKeepTheBytePath() throws {
        let context = try MetalContext()
        let w = try Self.matrix(context.device, rows: 8, columns: 128, seed: 0xC3)
        let x = try Self.input(context.device, count: 128, seed: 0xD4)
        let y = try #require(context.device.makeBuffer(length: 16, options: .storageModeShared))
        let kernel = try DequantInt8GEMV(context: context)
        try Self.run(context) { cb in
            kernel.encode(commandBuffer: cb, weights: w.weights, weightsOffset: 1,
                          scales: w.scales, biases: w.biases, x: x, y: y, m: 4, n: 64)
        }
        #expect(kernel.u16Dispatches == 0)
    }

    /// The dense MLP: fused gate/up/activation and the down projection, for
    /// GELU (Gemma) and SiLU, at 12B QAT's and 26B's sizes.
    @Test(arguments: [(15360, 3840, false), (2112, 2816, false), (512, 2048, true)])
    func sharedExpertMatchesBytePath(shape: (Int, Int, Bool)) throws {
        let (f, d, silu) = shape
        let context = try MetalContext()
        let gate = try Self.matrix(context.device, rows: f, columns: d, seed: 0xE5)
        let up = try Self.matrix(context.device, rows: f, columns: d, seed: 0xF6)
        let down = try Self.matrix(context.device, rows: d, columns: f, seed: 0x17)
        let x = try Self.input(context.device, count: d, seed: 0x28)
        func outputs(u16: Bool) throws -> (act: [UInt16], y: [UInt16], dispatches: Int) {
            let kernel = try SharedExpertInt8(context: context, siluActivation: silu)
            kernel.u16Enabled = u16
            let act = try #require(context.device.makeBuffer(length: f * 2, options: .storageModeShared))
            let y = try #require(context.device.makeBuffer(length: d * 2, options: .storageModeShared))
            try Self.run(context) { cb in
                try kernel.encode(commandBuffer: cb, x: x, gate: gate.projection, up: up.projection,
                                  down: down.projection, y: y, scratchAct: act)
            }
            func bits(_ buffer: MTLBuffer, _ count: Int) -> [UInt16] {
                Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: UInt16.self),
                                          count: count))
            }
            return (bits(act, f), bits(y, d), kernel.u16Dispatches)
        }
        let reference = try outputs(u16: false)
        let candidate = try outputs(u16: true)
        #expect(reference.dispatches == 0)
        #expect(candidate.dispatches == 2)
        #expect(reference.act == candidate.act, "gate/up activation differs at \(f)x\(d)")
        #expect(reference.y == candidate.y, "down projection differs at \(f)x\(d)")
    }
}
