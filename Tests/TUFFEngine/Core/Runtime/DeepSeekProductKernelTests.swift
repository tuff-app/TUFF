import Foundation
import Metal
import Testing
import TUFFValidationSupport
@testable import TUFFEngine

/// Decode's products of 1 to 8 rows against the plain loop they are a faster
/// form of, bit for bit, and against the same sums on the CPU in FP64. Rows
/// that share the loads of the weights must get the bits they get alone.
@Suite(.serialized) struct DeepSeekProductKernelTests {
    /// One output per threadgroup, codes decoded one at a time.
    private static let plain = """
    #include <metal_stdlib>
    using namespace metal;
    static float e4m3(uint code) {
        const uint exponent = (code >> 3) & 15u, mantissa = code & 7u, sign = (code & 128u) << 24;
        if (exponent == 0u) {
            const float magnitude = float(mantissa) * 0.001953125f;
            return sign != 0u ? -magnitude : magnitude;
        }
        return as_type<float>(sign | ((exponent + 120u) << 23) | (mantissa << 20));
    }
    constant float e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    static float e8m0(uint code) { return as_type<float>(max(code, 1u) << 23); }
    kernel void fp8(device const uchar* codes [[buffer(0)]], device const uchar* scales [[buffer(1)]],
                    device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                    constant uint& columns [[buffer(4)]], constant uint& out_rows [[buffer(5)]],
                    constant uint& group_rows [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
        const uint groups = (out_rows + group_rows - 1u) / group_rows;
        device const uchar* c = codes + tg.x * columns;
        device const float* v = x + (tg.y * groups + tg.x / group_rows) * columns;
        float acc = 0.0f;
        for (uint b = lane; b < columns / 32u; b += 32u) {
            float dot = 0.0f;
            for (uint j = 0u; j < 32u; ++j) dot = fma(e4m3(uint(c[b * 32u + j])), v[b * 32u + j], dot);
            acc = fma(e8m0(uint(scales[tg.x * (columns / 32u) + b])), dot, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) y[tg.y * out_rows + tg.x] = acc;
    }
    kernel void fp4(device const uint* codes [[buffer(0)]], device const uchar* scales [[buffer(1)]],
                    device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                    constant uint& columns [[buffer(4)]], constant uint& out_rows [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        float acc = 0.0f;
        for (uint w = lane; w < columns / 8u; w += 32u) {
            const uint word = codes[tg.x * (columns / 8u) + w];
            device const float* v = x + tg.y * columns + w * 8u;
            float dot = e2m1[word & 15u] * v[0];
            for (uint j = 1u; j < 8u; ++j) dot = fma(e2m1[(word >> (4u * j)) & 15u], v[j], dot);
            acc = fma(e8m0(uint(scales[tg.x * (columns / 32u) + w / 4u])), dot, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) y[tg.y * out_rows + tg.x] = acc;
    }
    kernel void head(device const bfloat* weights [[buffer(0)]], device const float* x [[buffer(1)]],
                     device half* y [[buffer(2)]], constant uint& columns [[buffer(3)]],
                     constant uint& out_rows [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
        float acc = 0.0f;
        for (uint i = lane * 4u; i < columns; i += 128u)
            for (uint j = 0u; j < 4u; ++j)
                acc = fma(float(weights[tg.x * columns + i + j]), x[tg.y * columns + i + j], acc);
        acc = simd_sum(acc);
        if (lane == 0u) y[tg.y * out_rows + tg.x] = half(acc);
    }
    """

    private let context: MetalContext
    private let kernels: DeepSeekKernels
    private let reference: MTLLibrary

    init() throws {
        context = try MetalContext()
        try context.prepareKernelGroups(MetalKernelGroup.required(for: DeepSeekToySynthetic.config))
        kernels = try DeepSeekKernels(context: context)
        reference = try context.device.makeLibrary(source: Self.plain, options: nil)
    }

    private func buffer<T>(_ values: [T]) -> MTLBuffer {
        values.withUnsafeBytes {
            context.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
    }

    /// Runs `name` and the plain loop `plain`. The output buffers are longer
    /// than the output, to show what is written past it.
    private func run<T>(_ name: String, _ plain: String, inputs: [MTLBuffer], sizes: [Int], outputs: Int, rows: Int,
                        filled value: T) throws -> (fast: [T], plain: [T]) {
        let targets = (0..<2).map { _ in buffer([T](repeating: value, count: outputs * rows + 16)) }
        let pipeline = try context.device.makeComputePipelineState(function: reference.makeFunction(name: plain)!)
        let pass = try InklingPass(context.queue)
        kernels.rows(pass, name, inputs.map { .buffer($0) } + [.buffer(targets[0])] + sizes.map { .u32($0) },
                     outputs: outputs, rows: rows)
        let encoder = try #require(pass.compute)
        encoder.setComputePipelineState(pipeline)
        for (index, buffer) in (inputs + [targets[1]]).enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
        for (index, size) in sizes.enumerated() {
            var size = UInt32(size)
            encoder.setBytes(&size, length: 4, index: inputs.count + 1 + index)
        }
        encoder.dispatchThreadgroups(MTLSize(width: outputs, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        pass.endEncoding()
        pass.commandBuffer.commit()
        pass.commandBuffer.waitUntilCompleted()
        try checkCommandBufferError(pass.commandBuffer)
        func read(_ buffer: MTLBuffer) -> [T] {
            Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: T.self), count: outputs * rows + 16))
        }
        return (read(targets[0]), read(targets[1]))
    }

    /// Like a rounded activation: a few bits times a power of two.
    private func activations(_ count: Int, _ random: inout SplitMix64) -> [Float] {
        (0..<count).map { _ in
            Float(Int(random.next() % 31) - 15) / 8 * Float(sign: .plus, exponent: Int(random.next() % 13) - 9, significand: 1)
        }
    }

    /// Widths that leave no pieces over, the 8 the matrices of the model
    /// leave, and others; outputs that do not fill a threadgroup.
    @Test(arguments: [(40, 1280), (24, 2304), (13, 1024), (3, 32), (17, 5120), (9, 416), (64, 4096)], 1...8)
    func quantizedProducts(shape: (outputs: Int, columns: Int), rows: Int) throws {
        let (outputs, columns) = shape
        var random = SplitMix64(seed: 7)
        for (fourBit, groups) in [(true, 1), (false, 1), (false, 8)] where outputs % (groups * 8) == 0 || groups == 1 {
            let codes = (0..<(outputs * columns / (fourBit ? 2 : 1))).map { _ in UInt8(truncatingIfNeeded: random.next()) }
            let scales = (0..<(outputs * columns / 32)).map { _ in UInt8(112 + random.next() % 24) }
            let x = activations(rows * groups * columns, &random)
            let result = try run(fourBit ? "ds_mxfp4" : "ds_mxfp8", fourBit ? "fp4" : "fp8",
                                 inputs: [buffer(codes), buffer(scales), buffer(x)],
                                 sizes: [columns, outputs] + (fourBit ? [] : [outputs / groups]),
                                 outputs: outputs, rows: rows, filled: Float(777))
            #expect(result.fast.map(\.bitPattern) == result.plain.map(\.bitPattern))
            #expect(result.fast.suffix(16).allSatisfy { $0 == 777 })
            for row in 0..<rows {
                for out in 0..<outputs {
                    let input = (row * groups + out / (outputs / groups)) * columns
                    var expected = 0.0, size = 0.0
                    for i in 0..<columns {
                        let at = out * columns + i
                        let weight = fourBit
                            ? Self.value(UInt8(codes[at / 2] >> (at % 2 * 4)) & 15, exponentBits: 2, mantissaBits: 1, bias: 1)
                            : Self.value(codes[at], exponentBits: 4, mantissaBits: 3, bias: 7)
                        let term = weight * pow(2, Double(scales[at / 32]) - 127) * Double(x[input + i])
                        expected += term
                        size += abs(term)
                    }
                    #expect(abs(Double(result.fast[row * outputs + out]) - expected) <= size * 1e-6)
                }
            }
        }
    }

    private static func value(_ code: UInt8, exponentBits: Int, mantissaBits: Int, bias: Int) -> Double {
        let mantissa = Double(Int(code) & (1 << mantissaBits - 1)) / Double(1 << mantissaBits)
        let exponent = (Int(code) >> mantissaBits) & (1 << exponentBits - 1)
        let magnitude = exponent == 0 ? mantissa * pow(2, Double(1 - bias)) : (1 + mantissa) * pow(2, Double(exponent - bias))
        return (Int(code) >> (exponentBits + mantissaBits)) & 1 == 1 ? -magnitude : magnitude
    }

    private static let hasBatchedProducts = (try? MetalContext()).flatMap(DeepSeekBatchedProducts.init) != nil

    /// A prompt block's rows are cut into tiles of 8 to 64. Which one a row
    /// ends up in must not change its bits.
    @Test(.enabled(if: Self.hasBatchedProducts), arguments: [true, false])
    func batchedProductsDoNotDependOnTheTile(fourBit: Bool) throws {
        let batched = try #require(DeepSeekBatchedProducts(context: context))
        let outputs = 72, columns = 384, all = 128
        var random = SplitMix64(seed: 5)
        let codes = buffer((0..<(outputs * columns / (fourBit ? 2 : 1))).map { _ in UInt8(truncatingIfNeeded: random.next()) & 0xF7 })
        let scales = buffer((0..<(outputs * columns / 32)).map { _ in UInt8(118 + random.next() % 8) })
        // Full mantissas over 8 powers of two, so that sums round and their order shows.
        let x = buffer((0..<(all * columns)).map { _ in
            Float16(bitPattern: 0x2000 + UInt16(random.next() % 0x2000) + UInt16(random.next() % 2) << 15)
        })
        func product(_ rows: Int) throws -> [Float] {
            let y = buffer([Float](repeating: 777, count: (all + 1) * outputs))
            let pass = try InklingPass(context.queue)
            batched.encode(pass, fourBit: fourBit, codes: (codes, 0), scales: (scales, 0), x: (x, 0), y: (y, 0),
                           m: rows, n: outputs, k: columns)
            pass.endEncoding()
            pass.commandBuffer.commit()
            pass.commandBuffer.waitUntilCompleted()
            try checkCommandBufferError(pass.commandBuffer)
            return Array(UnsafeBufferPointer(start: y.contents().assumingMemoryBound(to: Float.self), count: y.length / 4))
        }
        let whole = try product(all)
        #expect(whole.contains { $0 != 0 && $0 != 777 })
        for rows in [1, 2, 8, 9, 20, 33, 40, 41, 48, 49, 64, 65, 72, 90, 100, 112, 127] {
            let part = try product(rows), end = rows * outputs
            #expect(part[..<end].map(\.bitPattern) == whole[..<end].map(\.bitPattern), "\(rows) rows")
            #expect(part[end...].allSatisfy { $0 == 777 }, "\(rows) rows")
        }
    }

    @Test(arguments: [(64, 128), (13, 5120), (5, 256)], 1...8)
    func vocabularyHead(shape: (outputs: Int, columns: Int), rows: Int) throws {
        let (outputs, columns) = shape
        var random = SplitMix64(seed: 11)
        let weights = (0..<(outputs * columns)).map { _ in UInt16(truncatingIfNeeded: random.next()) & 0x83FF | 0x3C00 }
        let x = (0..<(rows * columns)).map { _ in Float(Int(random.next() % 20_001) - 10_000) / 10_000 }
        let result = try run("ds_bf16", "head", inputs: [buffer(weights), buffer(x)], sizes: [columns, outputs],
                             outputs: outputs, rows: rows, filled: Float16(777))
        #expect(result.fast.map(\.bitPattern) == result.plain.map(\.bitPattern))
        #expect(result.fast.suffix(16).allSatisfy { $0 == 777 })
        #expect(result.fast.contains { $0 != 0 && $0 != 777 })
    }
}
