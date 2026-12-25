import Foundation
import Metal
import TUFFFormat

/// The compute pipelines of `deepseek.metal` and `deepseek_mtp.metal`.
struct DeepSeekKernels {
    static let names = [
        "ds_act_quant", "ds_mxfp8_gemv", "ds_mxfp4_gemv", "ds_bf16_gemv", "ds_bf16_gemv_half",
        "ds_rms_norm", "ds_hc_project", "ds_hc_split", "ds_hc_pre", "ds_hc_post", "ds_engram_gate",
        "ds_rope", "ds_store_half", "ds_store_float", "ds_pool", "ds_index_scores", "ds_attention_slots",
        "ds_attention_scores", "ds_attention_mix", "ds_expert_activation", "ds_gather_rows",
        "ds_gather_rows_half", "ds_from_half", "ds_scatter_add", "ds_partial_input", "ds_copy_ring",
        "ds_to_half", "ds_split_groups_half", "ds_merge_groups",
        "ds_bf16_block", "ds_hc_project_block", "ds_hc_square", "ds_index_scores_block",
        "ds_attention_scores_block", "ds_attention_softmax", "ds_attention_mix_block",
        "ds_mtp_tap",
    ]
    /// The products of several rows that share the loads of the weights, one
    /// pipeline for each number of rows.
    static let rowNames = ["ds_mxfp8_rows", "ds_mxfp4_rows", "ds_bf16_rows_half"]
    static let maximumRows = 8
    /// Threadgroups of a product of one or more rows: each computes kDSOutputs values of a row.
    static func productGroups(_ outputs: Int) -> Int { (outputs + 7) / 8 }

    private let pipelines: [String: MTLComputePipelineState]

    init(context: MetalContext) throws {
        var pipelines: [String: MTLComputePipelineState] = [:]
        for name in Self.names { pipelines[name] = try context.pipeline(name) }
        for name in Self.rowNames {
            for rows in 2...Self.maximumRows {
                pipelines["\(name)_\(rows)"] = try context.pipeline(
                    name, constants: [.init(index: 121, value: .uint32(UInt32(rows)))])
            }
        }
        self.pipelines = pipelines
    }

    private func bind(_ encoder: MTLComputeCommandEncoder, _ name: String, _ arguments: [InklingArgument]) {
        encoder.setComputePipelineState(pipelines[name]!)
        for (index, argument) in arguments.enumerated() {
            switch argument {
            case .buffer(let buffer, let offset):
                encoder.setBuffer(buffer, offset: offset, index: index)
            case .u32(let value):
                var value = UInt32(value)
                encoder.setBytes(&value, length: 4, index: index)
            case .f32(var value):
                encoder.setBytes(&value, length: 4, index: index)
            case .floats(let values):
                encoder.setBytes(values, length: values.count * 4, index: index)
            }
        }
    }

    /// One threadgroup of `threads` per grid cell.
    func groups(_ pass: InklingPass, _ name: String, _ arguments: [InklingArgument],
                grid: (Int, Int), threads: Int) {
        guard let encoder = pass.compute else { return }
        bind(encoder, name, arguments)
        encoder.dispatchThreadgroups(MTLSize(width: grid.0, height: grid.1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    /// A product of `rows` rows, at most `maximumRows`.
    func rows(_ pass: InklingPass, _ format: String, _ arguments: [InklingArgument], outputs: Int, rows: Int) {
        let half = format == "ds_bf16" ? "_half" : ""
        groups(pass, rows == 1 ? "\(format)_gemv\(half)" : "\(format)_rows\(half)_\(rows)", arguments,
               grid: (Self.productGroups(outputs), 1), threads: 32)
    }

    /// One thread per grid cell.
    func threads(_ pass: InklingPass, _ name: String, _ arguments: [InklingArgument],
                 grid: (Int, Int, Int)) {
        guard let encoder = pass.compute else { return }
        bind(encoder, name, arguments)
        encoder.dispatchThreads(MTLSize(width: grid.0, height: grid.1, depth: grid.2),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
}

/// The batched products a prompt block runs on. Nil where the tensor pipeline
/// does not build (macOS 15); blocks then go through the per-row kernels,
/// which give the same results more slowly.
struct DeepSeekBatchedProducts {
    typealias Tile = (rows: Int, columns: Int, pipeline: MTLComputePipelineState)
    /// Columns one tile reads; a product's width must be a multiple.
    static let tileColumns = 128
    private let mxfp4: [Tile]
    private let mxfp8: [Tile]

    init?(context: MetalContext) {
        guard let library = try? MetalContext.privateLibrary(device: context.device, module: "tensorops") else {
            return nil
        }
        func tiles(_ format: String) -> [Tile]? {
            var tiles: [Tile] = []
            for (suffix, rows, columns) in [("_m8", 8, 64), ("_m16", 16, 64), ("_m32", 32, 32), ("", 64, 32)] {
                guard let function = library.makeFunction(name: "mpp_prefill_\(format)_qmm_f32\(suffix)"),
                      let pipeline = try? context.device.makeComputePipelineState(function: function),
                      pipeline.maxTotalThreadsPerThreadgroup >= pipeline.threadExecutionWidth * 4
                else { return nil }
                tiles.append((rows, columns, pipeline))
            }
            return tiles
        }
        guard let mxfp4 = tiles("mxfp4"), let mxfp8 = tiles("mxfp8") else { return nil }
        self.mxfp4 = mxfp4
        self.mxfp8 = mxfp8
    }

    /// Y[m, n] = X[m, k] * W[n, k]^T. X is FP16, Y FP32. Every tile adds a
    /// product up in the same order, so how the rows are cut changes no bit.
    func encode(_ pass: InklingPass, fourBit: Bool, codes: (MTLBuffer, Int), scales: (MTLBuffer, Int),
                x: (MTLBuffer, Int), y: (MTLBuffer, Int), m: Int, n: Int, k: Int) {
        let tiles = fourBit ? mxfp4 : mxfp8, largest = tiles[tiles.count - 1]
        var first = 0
        while first < m {
            // A tile costs the same however few of its rows are used, and one of
            // 64 as much as one of 32 and one of 16 together.
            let left = m - first
            let tile = tiles.last { $0.rows <= left && left <= $0.rows * 3 / 2 && $0.rows >= 32 }
                ?? tiles.first { left <= $0.rows } ?? largest
            let rows = left > largest.rows ? left / largest.rows * largest.rows : min(left, tile.rows)
            encode(pass, tile, fourBit: fourBit, codes: codes, scales: scales, x: (x.0, x.1 + first * k * 2),
                   y: (y.0, y.1 + first * n * 4), m: rows, n: n, k: k)
            first += rows
        }
    }

    private func encode(_ pass: InklingPass, _ tile: Tile, fourBit: Bool, codes: (MTLBuffer, Int), scales: (MTLBuffer, Int),
                        x: (MTLBuffer, Int), y: (MTLBuffer, Int), m: Int, n: Int, k: Int) {
        guard let encoder = pass.compute else { return }
        encoder.setComputePipelineState(tile.pipeline)
        encoder.setBuffer(codes.0, offset: codes.1, index: 0)
        encoder.setBuffer(scales.0, offset: scales.1, index: 1)
        var index = 2
        func buffer(_ value: (MTLBuffer, Int)) {
            encoder.setBuffer(value.0, offset: value.1, index: index)
            index += 1
        }
        // The MXFP4 kernel has a bias slot, which these matrices leave unused.
        if fourBit { buffer(scales) }
        buffer(x)
        buffer(y)
        for value in [m, n, k] {
            var value = UInt32(value)
            encoder.setBytes(&value, length: 4, index: index)
            index += 1
        }
        if fourBit {
            var hasBias: UInt32 = 0
            encoder.setBytes(&hasBias, length: 4, index: index)
        } else {
            var factor: Float = 1
            encoder.setBytes(&factor, length: 4, index: index)
        }
        encoder.dispatchThreadgroups(
            MTLSize(width: (n + tile.columns - 1) / tile.columns, height: (m + tile.rows - 1) / tile.rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tile.pipeline.threadExecutionWidth * 4, height: 1, depth: 1))
    }
}

/// Rotation tables. Each row is a position's (cos, sin) pairs.
struct DeepSeekRope {
    let frequencies: [Float]

    /// The window layers' plain rotation.
    init(dim: Int, base: Float) {
        frequencies = (0..<dim / 2).map { 1 / powf(base, Float(2 * $0) / Float(dim)) }
    }

    /// YaRN: slow dimensions are divided by `factor`, fast ones kept, and the
    /// ones between faded from one to the other.
    init(dim: Int, base: Float, yarn: YaRNRopeConfig) {
        func corrected(_ rotations: Double) -> Double {
            Double(dim) * log(Double(yarn.originalContextLength) / (rotations * 2 * .pi)) / (2 * log(Double(base)))
        }
        let low = Float(max(corrected(Double(yarn.betaFast)).rounded(.down), 0))
        let high = Float(min(corrected(Double(yarn.betaSlow)).rounded(.up), Double(dim - 1)))
        frequencies = Self(dim: dim, base: base).frequencies.enumerated().map { index, frequency in
            let keep = 1 - min(max((Float(index) - low) / max(high - low, 1e-3), 0), 1)
            return frequency / Float(yarn.scalingFactor) * (1 - keep) + frequency * keep
        }
    }

    func fill(_ table: MTLBuffer, positions: StrideTo<Int>) {
        var out = table.contents().assumingMemoryBound(to: Float.self)
        for position in positions {
            for frequency in frequencies {
                let angle = Float(position) * frequency
                out[0] = cosf(angle)
                out[1] = sinf(angle)
                out += 2
            }
        }
    }
}

/// Choosing which pooled positions a query attends to, from their scores.
enum DeepSeekIndexSelection {
    /// The blocks of `blockSize` positions with the highest best score, `limit`
    /// of them, always including the one holding the newest position. Nil when
    /// every block fits.
    static func blocks(scores: UnsafePointer<Float>, reachable: Int, limit: Int, blockSize: Int) -> [Bool]? {
        let count = (reachable + blockSize - 1) / blockSize
        guard count > limit else { return nil }
        let best = (0..<count).map { block -> Float in
            if block == count - 1 { return .infinity }
            var peak = -Float.infinity
            for index in (block * blockSize)..<((block + 1) * blockSize) { peak = max(peak, scores[index]) }
            return peak
        }
        var chosen = [Int32](repeating: -1, count: limit)
        chosen.withUnsafeMutableBufferPointer { out in
            best.withUnsafeBufferPointer {
                top(scores: $0.baseAddress!, reachable: count, limit: limit, into: out.baseAddress!)
            }
        }
        var kept = [Bool](repeating: false, count: count)
        for block in chosen where block >= 0 { kept[Int(block)] = true }
        return kept
    }

    /// The `limit` best-scored of the first `reachable` positions, in order of
    /// position, then -1 for what is left of `out`. Equal scores go to the
    /// earlier position.
    static func top(scores: UnsafePointer<Float>, reachable: Int, limit: Int, blocks: [Bool]? = nil,
                    blockSize: Int = 1, into out: UnsafeMutablePointer<Int32>) {
        // A heap with the worst of the kept positions on top.
        var heap: [Int32] = []
        heap.reserveCapacity(limit)
        func worse(_ a: Int32, _ b: Int32) -> Bool {
            let x = scores[Int(a)], y = scores[Int(b)]
            return x != y ? x < y : a > b
        }
        func sink(_ start: Int) {
            var at = start
            while true {
                var least = at
                for child in [2 * at + 1, 2 * at + 2] where child < heap.count && worse(heap[child], heap[least]) {
                    least = child
                }
                if least == at { return }
                heap.swapAt(at, least)
                at = least
            }
        }
        for position in 0..<reachable {
            if let blocks, !blocks[position / blockSize] { continue }
            let candidate = Int32(position)
            if heap.count < limit {
                heap.append(candidate)
                if heap.count == limit { for index in stride(from: limit / 2, through: 0, by: -1) { sink(index) } }
            } else if worse(heap[0], candidate) {
                heap[0] = candidate
                sink(0)
            }
        }
        heap.sort()
        for index in 0..<limit { out[index] = index < heap.count ? heap[index] : -1 }
    }
}
