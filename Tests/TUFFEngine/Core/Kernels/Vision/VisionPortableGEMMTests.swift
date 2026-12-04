import Foundation
import Metal
import Testing
@testable import TUFFEngine

/// The portable vision GEMM (simdgroup matrices, no tensor ops) is what the
/// image tower runs on M1 and on macOS 15. It runs on every Apple Silicon GPU,
/// so it is checked here against a CPU reference rather than skipped.
@Suite struct VisionPortableGEMMTests {

    private static let portable = ["TUFF_VISION_PORTABLE_GEMM": "1"]

    private static func values(_ count: Int, seed: UInt64) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let unit = Float(state >> 40) / Float(1 << 24)
            return Quantization.bf16ToFloat(Quantization.bf16Bits(unit - 0.5))
        }
    }

    private static func buffer(_ device: MTLDevice, _ values: [Float]) throws -> MTLBuffer {
        let bits = values.map(Quantization.bf16Bits)
        return try #require(device.makeBuffer(
            bytes: bits, length: bits.count * 2, options: .storageModeShared))
    }

    private static func read(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let bits = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
        return (0..<count).map { Quantization.bf16ToFloat(bits[$0]) }
    }

    private static func reference(_ input: [Float], _ weights: [Float],
                                  m: Int, n: Int, k: Int) -> [Float] {
        var out = [Float](repeating: 0, count: m * n)
        for row in 0..<m {
            for column in 0..<n {
                var sum: Float = 0
                for i in 0..<k { sum += input[row * k + i] * weights[column * k + i] }
                out[row * n + column] = sum
            }
        }
        return out
    }

    /// Ragged edges in every dimension, plus the attention and MLP widths.
    @Test(arguments: [(70, 200, 1_152), (33, 1_152, 72), (1, 65, 17), (96, 128, 4_304)]
          as [(Int, Int, Int)])
    func plainStoreMatchesReference(shape: (Int, Int, Int)) throws {
        let (m, n, k) = shape
        let context = try MetalContext()
        let input = Self.values(m * k, seed: UInt64(m * 7 + k))
        let weights = Self.values(n * k, seed: UInt64(n * 13 + k))
        let output = try Self.buffer(context.device, [Float](repeating: -9, count: m * n))
        let linear = try VisionLinearBF16(context: context, environment: Self.portable)
        let cb = try #require(context.queue.makeCommandBuffer())
        linear.encode(commandBuffer: cb, input: try Self.buffer(context.device, input),
                      weights: try Self.buffer(context.device, weights), output: output,
                      m: m, n: n, k: k)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let expected = Self.reference(input, weights, m: m, n: n, k: k)
        let actual = Self.read(output, count: m * n)
        let scale = max(expected.map(abs).max() ?? 1, 1e-3)
        let worst = zip(actual, expected).map { abs($0 - $1) }.max() ?? 0
        // One bfloat rounding of the FP32 sum: 2^-8 relative.
        #expect(worst <= scale * 0.008, "worst \(worst) of \(scale)")
    }

    /// The head-major padded layout the fused attention reads, leaving the
    /// padding lanes untouched.
    @Test func paddedStoreWritesHeadMajorLanes() throws {
        let (m, heads, headDim, padded) = (40, 3, 72, 80)
        let n = heads * headDim, k = 96
        let rowStride = 64
        let context = try MetalContext()
        let input = Self.values(m * k, seed: 5)
        let weights = Self.values(n * k, seed: 6)
        let total = heads * rowStride * padded
        let output = try Self.buffer(context.device, [Float](repeating: 0, count: total))
        let linear = try VisionLinearBF16(context: context, environment: Self.portable)
        let cb = try #require(context.queue.makeCommandBuffer())
        linear.encode(commandBuffer: cb, input: try Self.buffer(context.device, input),
                      weights: try Self.buffer(context.device, weights), output: output,
                      m: m, n: n, k: k,
                      paddedHeadStore: .init(rowStride: rowStride, headDim: headDim,
                                             paddedHeadDim: padded))
        cb.commit(); cb.waitUntilCompleted()
        let expected = Self.reference(input, weights, m: m, n: n, k: k)
        let actual = Self.read(output, count: total)
        var worst: Float = 0
        for row in 0..<m {
            for column in 0..<n {
                let head = column / headDim, lane = column % headDim
                let got = actual[(head * rowStride + row) * padded + lane]
                worst = max(worst, abs(got - expected[row * n + column]))
            }
        }
        #expect(worst <= 0.05, "worst \(worst)")
        for head in 0..<heads {
            for row in 0..<rowStride {
                for lane in headDim..<padded {
                    #expect(actual[(head * rowStride + row) * padded + lane] == 0)
                }
            }
        }
    }

    /// The fused GeGLU epilogue reads the gate already in `output`.
    @Test func geGLUEpilogueCombinesWithTheStoredGate() throws {
        let (m, n, k) = (50, 130, 64)
        let context = try MetalContext()
        let input = Self.values(m * k, seed: 8)
        let weights = Self.values(n * k, seed: 9)
        let gate = Self.values(m * n, seed: 10).map { $0 * 4 }
        let output = try Self.buffer(context.device, gate)
        let linear = try VisionLinearBF16(context: context, environment: Self.portable)
        #expect(linear.supportsFusedGeGLU(n: n, k: k))
        let cb = try #require(context.queue.makeCommandBuffer())
        linear.encode(commandBuffer: cb, input: try Self.buffer(context.device, input),
                      weights: try Self.buffer(context.device, weights), output: output,
                      m: m, n: n, k: k, fusesGeGLU: true)
        cb.commit(); cb.waitUntilCompleted()
        let up = Self.reference(input, weights, m: m, n: n, k: k)
        let actual = Self.read(output, count: m * n)
        var worst: Float = 0
        for i in 0..<(m * n) {
            let x = gate[i]
            let inner = min(max(0.7978845608 * (x + 0.044715 * x * x * x), -20), 20)
            let expected = 0.5 * x * (1 + tanh(inner)) * up[i]
            worst = max(worst, abs(actual[i] - expected))
        }
        #expect(worst <= 0.05, "worst \(worst)")
    }
}
