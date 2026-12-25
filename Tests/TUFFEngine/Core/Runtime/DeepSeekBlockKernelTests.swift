import Foundation
import Metal
import Testing
import TUFFRuntimeDescriptions
import TUFFValidationSupport
@testable import TUFFEngine

/// The kernels that share a prompt block's loads, against the same sums on the
/// CPU in FP64, and bit for bit against the kernels they stand in for. Most
/// counts do not fill a threadgroup, and what lies past them stays untouched.
@Suite(.serialized) struct DeepSeekBlockKernelTests {
    private struct Bench {
        let context: MetalContext
        let kernels: DeepSeekKernels
        var random = SplitMix64(seed: 3)

        init() throws {
            context = try MetalContext()
            try context.prepareKernelGroups(MetalKernelGroup.required(for: DeepSeekToySynthetic.config))
            kernels = try DeepSeekKernels(context: context)
        }

        mutating func floats(_ count: Int, _ limit: Float = 1) -> [Float] {
            (0..<count).map { _ in Float(Int(random.next() % 20_001) - 10_000) / 10_000 * limit }
        }

        func buffer<T>(_ values: [T]) -> MTLBuffer {
            values.withUnsafeBytes {
                context.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
            }
        }

        func run(_ encode: (InklingPass) -> Void) throws {
            let pass = try InklingPass(context.queue)
            encode(pass)
            pass.endEncoding()
            pass.commandBuffer.commit()
            pass.commandBuffer.waitUntilCompleted()
            try checkCommandBufferError(pass.commandBuffer)
        }
    }

    private static func read(_ buffer: MTLBuffer) -> [Float] {
        Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: buffer.length / 4))
    }

    /// Every value, and nothing written where the reference has NaN.
    private static func matches(_ got: [Float], _ expected: [Double], within tolerance: Double) -> Bool {
        got.count == expected.count && zip(got, expected).allSatisfy { got, expected in
            if expected.isNaN { return got == 777 }
            if expected.isInfinite { return Double(got) == expected }
            return abs(Double(got) - expected) <= tolerance
        }
    }

    private static func bits(_ buffer: MTLBuffer) -> [UInt32] { read(buffer).map(\.bitPattern) }

    @Test(arguments: [(2, 5, 64), (33, 40, 130), (15, 384, 192), (8, 4, 128)])
    func denseProducts(rows: Int, outputs: Int, columns: Int) throws {
        var bench = try Bench()
        let x = bench.floats(rows * columns, 3)
        let w = bench.floats(outputs * columns).map { Float(bitPattern: $0.bitPattern & 0xFFFF_0000) }
        var expected = [Double](repeating: 0, count: rows * outputs)
        for row in 0..<rows {
            for out in 0..<outputs {
                expected[row * outputs + out] = (0..<columns).reduce(0.0) {
                    $0 + Double(x[row * columns + $1]) * Double(w[out * columns + $1])
                }
            }
        }
        // Weights start wherever the file has them, here two bytes in.
        let weights = bench.buffer([UInt16(0)] + w.map { UInt16($0.bitPattern >> 16) }), input = bench.buffer(x)
        let y = bench.buffer([Float](repeating: 777, count: rows * outputs))
        let perRow = bench.buffer([Float](repeating: 777, count: rows * outputs))
        try bench.run {
            bench.kernels.groups($0, "ds_bf16_block",
                                 [.buffer(weights, 2), .buffer(input), .buffer(y), .u32(columns), .u32(outputs),
                                  .u32(rows)], grid: ((outputs + 3) / 4, (rows + 7) / 8), threads: 32)
            bench.kernels.groups($0, "ds_bf16_gemv",
                                 [.buffer(weights, 2), .buffer(input), .buffer(perRow), .u32(columns), .u32(outputs)],
                                 grid: (outputs, rows), threads: 32)
        }
        #expect(Self.matches(Self.read(y), expected, within: 2e-4))
        #expect(Self.bits(y) == Self.bits(perRow))
    }

    @Test(arguments: [(2, 24), (13, 7)])
    func mixingCoefficients(rows: Int, outputs: Int) throws {
        var bench = try Bench()
        let width = 500, stride = outputs + 1
        let x = bench.floats(rows * width, 2), w = bench.floats(outputs * width)
        var expected = [Double](repeating: 0, count: rows * stride)
        for row in 0..<rows {
            let values = x[row * width..<(row + 1) * width].map(Double.init)
            for out in 0..<outputs {
                expected[row * stride + out] = (0..<width).reduce(0.0) { $0 + values[$1] * Double(w[out * width + $1]) }
            }
            expected[row * stride + outputs] = values.reduce(0.0) { $0 + $1 * $1 } / Double(width)
        }
        let input = bench.buffer(x), weights = bench.buffer(w)
        let y = bench.buffer([Float](repeating: 777, count: rows * stride))
        let products = bench.buffer([Float](repeating: 777, count: rows * stride))
        let perRow = bench.buffer([Float](repeating: 777, count: rows * stride))
        try bench.run {
            for target in [products, y] {
                bench.kernels.groups($0, "ds_hc_project_block",
                                     [.buffer(input), .buffer(weights), .buffer(target), .u32(width), .u32(outputs),
                                      .u32(rows)], grid: ((outputs + 3) / 4, (rows + 7) / 8), threads: 32)
            }
            bench.kernels.groups($0, "ds_hc_square", [.buffer(input), .buffer(y), .u32(width), .u32(outputs)],
                                 grid: (rows, 1), threads: 32)
            bench.kernels.groups($0, "ds_hc_project",
                                 [.buffer(input), .buffer(weights), .buffer(perRow), .u32(width), .u32(outputs)],
                                 grid: (stride, rows), threads: 32)
        }
        #expect(Self.matches(Self.read(y), expected, within: 2e-4))
        #expect(Self.bits(y) == Self.bits(perRow))
        // The products leave the mean squares' places alone.
        for row in 0..<rows { expected[row * stride + outputs] = .nan }
        #expect(Self.matches(Self.read(products), expected, within: 2e-4))
    }

    @Test(arguments: [(32, 128, 1), (8, 64, 2)])
    func indexScores(heads: Int, dim: Int, ratio: Int) throws {
        var bench = try Bench()
        let rows = 5, first = 60, count = (first + rows) / ratio
        let q = bench.floats(rows * heads * dim), weights = bench.floats(rows * heads)
        let keys = bench.floats(count * dim).map { Float16($0) }
        var expected = [Double](repeating: -.infinity, count: rows * count)
        for row in 0..<rows {
            for position in 0..<(first + row + 1) / ratio {
                expected[row * count + position] = 0.25 * (0..<heads).reduce(0.0) { total, head in
                    let dot = (0..<dim).reduce(0.0) {
                        $0 + Double(q[(row * heads + head) * dim + $1]) * Double(keys[position * dim + $1])
                    }
                    return total + max(dot, 0) * Double(weights[row * heads + head])
                }
            }
        }
        let buffers = (bench.buffer(q), bench.buffer(weights), bench.buffer(keys))
        let scores = bench.buffer([Float](repeating: 777, count: rows * count))
        let perRow = bench.buffer([Float](repeating: 777, count: rows * count))
        try bench.run {
            for (name, target, width) in [("ds_index_scores_block", scores, (count + 3) / 4),
                                          ("ds_index_scores", perRow, count)] {
                bench.kernels.threads($0, name,
                                      [.buffer(buffers.0), .buffer(buffers.1), .buffer(buffers.2), .buffer(target),
                                       .u32(heads), .u32(dim), .u32(count), .u32(first), .u32(ratio), .f32(0.25)],
                                      grid: (width, rows, 1))
            }
        }
        #expect(Self.matches(Self.read(scores), expected, within: 1e-4))
        #expect(Self.bits(scores) == Self.bits(perRow))
    }

    /// Scores, softmax with its sink, and the mix, over slots that are partly
    /// empty and name rows of the ring and of the pooled cache.
    @Test(arguments: [(64, 512, 140), (8, 64, 16), (24, 128, 72)])
    func attention(heads: Int, headDim: Int, slots: Int) throws {
        var bench = try Bench()
        let rows = 3, ring = 50, pooled = 70, scale = Float(0.1)
        let q = bench.floats(rows * heads * headDim), sinks = bench.floats(heads)
        let cache = bench.floats((ring + pooled) * headDim).map { Float16($0) }
        let sources = (0..<rows * slots).map { _ in Int32(bench.random.next() % UInt64(ring + pooled + 20)) }
            .map { $0 < Int32(ring + pooled) ? $0 : -1 }
        var logits = [Double](repeating: -.infinity, count: rows * heads * slots)
        var mixed = [Double](repeating: 0, count: rows * heads * headDim)
        for row in 0..<rows {
            for head in 0..<heads {
                let at = row * heads + head
                var total = exp(Double(sinks[head]))
                for slot in 0..<slots where sources[row * slots + slot] >= 0 {
                    let key = Int(sources[row * slots + slot]) * headDim
                    let dot = (0..<headDim).reduce(0.0) { $0 + Double(q[at * headDim + $1]) * Double(cache[key + $1]) }
                    logits[at * slots + slot] = dot * Double(scale)
                    total += exp(dot * Double(scale))
                }
                for slot in 0..<slots where sources[row * slots + slot] >= 0 {
                    let key = Int(sources[row * slots + slot]) * headDim, p = exp(logits[at * slots + slot]) / total
                    for i in 0..<headDim { mixed[at * headDim + i] += p * Double(cache[key + i]) }
                }
            }
        }
        let query = bench.buffer(q), sink = bench.buffer(sinks), slotRows = bench.buffer(sources)
        let window = bench.buffer(Array(cache[..<(ring * headDim)])), rest = bench.buffer(Array(cache[(ring * headDim)...]))
        func outputs(_ width: Int) -> [MTLBuffer] {
            (0..<2).map { _ in bench.buffer([Float](repeating: 777, count: rows * heads * width)) }
        }
        let scores = outputs(slots), out = outputs(headDim), totals = outputs(1)[0]
        func scoring(_ target: MTLBuffer) -> [InklingArgument] {
            [.buffer(query), .buffer(window), .buffer(rest), .buffer(slotRows), .buffer(target), .u32(headDim),
             .u32(heads), .u32(slots), .u32(ring), .f32(scale)]
        }
        try bench.run {
            bench.kernels.groups($0, "ds_attention_scores_block", scoring(scores[0]),
                                 grid: ((slots + 31) / 32, rows), threads: heads)
            bench.kernels.threads($0, "ds_attention_scores", scoring(scores[1]), grid: (slots, heads, rows))
        }
        #expect(Self.matches(Self.read(scores[0]), logits, within: 5e-5))
        #expect(Self.bits(scores[0]) == Self.bits(scores[1]))
        let sizes: [InklingArgument] = [.u32(headDim), .u32(heads), .u32(slots), .u32(ring)]
        try bench.run {
            bench.kernels.groups($0, "ds_attention_softmax",
                                 [.buffer(scores[0]), .buffer(slotRows), .buffer(sink), .buffer(totals), .u32(heads),
                                  .u32(slots)], grid: (heads, rows), threads: 256)
            bench.kernels.threads($0, "ds_attention_mix_block",
                                  [.buffer(scores[0]), .buffer(window), .buffer(rest), .buffer(slotRows),
                                   .buffer(totals), .buffer(out[0])] + sizes, grid: (headDim / 8, heads / 8, rows))
            bench.kernels.groups($0, "ds_attention_mix",
                                 [.buffer(scores[1]), .buffer(window), .buffer(rest), .buffer(slotRows), .buffer(sink),
                                  .buffer(out[1])] + sizes, grid: (heads, rows), threads: 256)
        }
        #expect(Self.matches(Self.read(out[0]), mixed, within: 2e-5))
        #expect(Self.bits(out[0]) == Self.bits(out[1]))
    }

    @Test func gatherRowsHalfAndFromHalfMatchTwoStepKernels() throws {
        var bench = try Bench()
        let rows = 9, width = 128, picks: [UInt32] = [7, 2, 0, 8, 3]
        let source = bench.floats(rows * width, 10)
        let srcBuf = bench.buffer(source), idxBuf = bench.buffer(picks)
        let gathered = bench.buffer([Float](repeating: 0, count: picks.count * width))
        let refHalf = bench.buffer([UInt16](repeating: 0, count: picks.count * width))
        let fusedHalf = bench.buffer([UInt16](repeating: 0, count: picks.count * width))
        let roundTrip = bench.buffer([Float](repeating: 0, count: picks.count * width))
        try bench.run {
            bench.kernels.threads($0, "ds_gather_rows",
                                  [.buffer(srcBuf), .buffer(idxBuf), .buffer(gathered), .u32(width)],
                                  grid: (width, picks.count, 1))
            bench.kernels.threads($0, "ds_to_half", [.buffer(gathered), .buffer(refHalf)],
                                  grid: (picks.count * width, 1, 1))
            bench.kernels.threads($0, "ds_gather_rows_half",
                                  [.buffer(srcBuf), .buffer(idxBuf), .buffer(fusedHalf), .u32(width)],
                                  grid: (width, picks.count, 1))
            bench.kernels.threads($0, "ds_from_half", [.buffer(fusedHalf), .buffer(roundTrip)],
                                  grid: (picks.count * width, 1, 1))
        }
        let refBits = Array(UnsafeBufferPointer(
            start: refHalf.contents().assumingMemoryBound(to: UInt16.self), count: picks.count * width))
        let fusedBits = Array(UnsafeBufferPointer(
            start: fusedHalf.contents().assumingMemoryBound(to: UInt16.self), count: picks.count * width))
        #expect(fusedBits == refBits)
        let expectedFloat = fusedBits.map { Float(Float16(bitPattern: $0)) }
        #expect(Self.read(roundTrip).map(\.bitPattern) == expectedFloat.map(\.bitPattern))
    }
}
