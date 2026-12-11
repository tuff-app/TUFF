import Foundation
import Metal

/// The weights of a Qwen 3.5-family multi-token prediction head: one ordinary
/// full-attention transformer layer that reads the target's last hidden state
/// and the embedding of the token after it, and predicts the token after
/// that. The head has no embedding or output projection of its own; it uses
/// the target's.
///
/// The file is an MLX-format safetensors file with 4-bit affine projections
/// and FP32 norm weights, named the way Prism's Bonsai 2.5 head is named
/// (`nextn.eh_proj`, `attn_q`, ...). Norm weights are stored as the full
/// multiplier, so a norm is `x / rms(x) * w`.
///
/// The head only proposes tokens. Every proposal is checked by the target
/// model, so a lower-precision copy of a value here changes how often a
/// proposal is accepted, never the output.
final class QwenMTPHeadWeights {
    struct Linear {
        let rows: Int
        let columns: Int
        let weightOffset: Int
        let scalesOffset: Int
        let biasesOffset: Int
    }

    struct Geometry: Equatable {
        let hidden: Int
        let heads: Int
        let kvHeads: Int
        let headDim: Int
        let intermediate: Int
    }

    let buffer: MTLBuffer
    let groupSize: Int
    let fc: Linear
    let q: Linear
    let k: Linear
    let v: Linear
    let o: Linear
    let gate: Linear
    let up: Linear
    let down: Linear
    let embeddingNorm: TensorView
    let hiddenNorm: TensorView
    let inputNorm: TensorView
    let postAttentionNorm: TensorView
    let qNorm: TensorView
    let kNorm: TensorView
    let outputNorm: TensorView

    enum LoadError: Error, CustomStringConvertible {
        case unreadable(String)
        case malformed(String)
        case shape(String)

        var description: String {
            switch self {
            case .unreadable(let detail): "MTP head unreadable: \(detail)"
            case .malformed(let detail): "MTP head malformed: \(detail)"
            case .shape(let detail): "MTP head does not fit this model: \(detail)"
            }
        }
    }

    private struct Entry {
        let dtype: String
        let shape: [Int]
        let start: Int
        let end: Int
    }

    init(url: URL, device: MTLDevice, geometry g: Geometry) throws {
        let data: Data
        do {
            data = try Data(contentsOf: url, options: .alwaysMapped)
        } catch {
            throw LoadError.unreadable("\(url.lastPathComponent): \(error)")
        }
        guard data.count > 8 else { throw LoadError.malformed("file too short") }
        let rawLength = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
        guard rawLength > 0, rawLength <= 16 << 20, 8 + Int(rawLength) <= data.count else {
            throw LoadError.malformed("bad header length")
        }
        let headerLength = Int(rawLength)
        guard let json = try? JSONSerialization.jsonObject(
            with: data.subdata(in: 8..<(8 + headerLength))) as? [String: Any] else {
            throw LoadError.malformed("header is not a JSON object")
        }
        let payloadStart = 8 + headerLength
        var entries: [String: Entry] = [:]
        var metadataGroup: Int?
        for (name, value) in json {
            guard let object = value as? [String: Any] else { continue }
            if name == "__metadata__" {
                if let text = object["group_size"] as? String { metadataGroup = Int(text) }
                continue
            }
            guard let dtype = object["dtype"] as? String,
                  let shape = object["shape"] as? [Int],
                  let offsets = object["data_offsets"] as? [Int], offsets.count == 2,
                  offsets[0] >= 0, offsets[0] <= offsets[1],
                  offsets[1] <= data.count - payloadStart,
                  shape.allSatisfy({ $0 >= 0 && $0 <= 1 << 24 }) else {
                throw LoadError.malformed("tensor \(name)")
            }
            entries[name] = Entry(dtype: dtype, shape: shape,
                                  start: payloadStart + offsets[0], end: payloadStart + offsets[1])
        }

        let groupSize = metadataGroup ?? 32
        guard Quantization.supportedGroupSizes.contains(groupSize) else {
            throw LoadError.malformed("unsupported group size \(groupSize)")
        }
        self.groupSize = groupSize

        let qDim = g.heads * g.headDim
        let kvDim = g.kvHeads * g.headDim
        let linears: [(String, Int, Int)] = [
            ("nextn.eh_proj", g.hidden, 2 * g.hidden),
            ("attn_q", 2 * qDim, g.hidden),
            ("attn_k", kvDim, g.hidden),
            ("attn_v", kvDim, g.hidden),
            ("attn_output", g.hidden, qDim),
            ("ffn_gate", g.intermediate, g.hidden),
            ("ffn_up", g.intermediate, g.hidden),
            ("ffn_down", g.hidden, g.intermediate),
        ]
        let norms: [(String, Int)] = [
            ("nextn.enorm", g.hidden), ("nextn.hnorm", g.hidden),
            ("attn_norm", g.hidden), ("post_attention_norm", g.hidden),
            ("attn_q_norm", g.headDim), ("attn_k_norm", g.headDim),
            ("nextn.shared_head_norm", g.hidden),
        ]

        func aligned(_ value: Int) -> Int { (value + 255) / 256 * 256 }
        var cursor = 0
        var layout: [String: Linear] = [:]
        for (name, rows, columns) in linears {
            guard columns % groupSize == 0 else { throw LoadError.shape("\(name) width") }
            guard let weight = entries[name + ".weight"], weight.dtype == "U32",
                  weight.shape == [rows, columns / 8],
                  weight.end - weight.start == rows * columns / 2 else {
                throw LoadError.shape("\(name).weight")
            }
            for part in ["scales", "biases"] {
                guard let entry = entries["\(name).\(part)"],
                      ["F16", "BF16"].contains(entry.dtype),
                      entry.shape == [rows, columns / groupSize],
                      entry.end - entry.start == rows * columns / groupSize * 2 else {
                    throw LoadError.shape("\(name).\(part)")
                }
            }
            let weightOffset = cursor
            cursor = aligned(cursor + rows * columns / 2)
            let scalesOffset = cursor
            cursor = aligned(cursor + rows * columns / groupSize * 2)
            let biasesOffset = cursor
            cursor = aligned(cursor + rows * columns / groupSize * 2)
            layout[name] = Linear(rows: rows, columns: columns, weightOffset: weightOffset,
                                  scalesOffset: scalesOffset, biasesOffset: biasesOffset)
        }
        var normOffsets: [String: Int] = [:]
        for (name, width) in norms {
            guard let entry = entries[name + ".weight"], entry.shape == [width],
                  ["F32", "F16", "BF16"].contains(entry.dtype),
                  entry.end - entry.start == width * (entry.dtype == "F32" ? 4 : 2) else {
                throw LoadError.shape("\(name).weight")
            }
            normOffsets[name] = cursor
            cursor = aligned(cursor + width * 4)
        }

        guard let buffer = device.makeBuffer(length: max(cursor, 256), options: .storageModeShared) else {
            throw LoadError.unreadable("could not allocate \(cursor) bytes")
        }
        buffer.label = "MTP head"
        let base = buffer.contents()
        data.withUnsafeBytes { raw in
            let source = raw.baseAddress!
            for (name, _, _) in linears {
                let linear = layout[name]!
                let weight = entries[name + ".weight"]!
                memcpy(base + linear.weightOffset, source + weight.start, weight.end - weight.start)
                // The GEMV reads BF16 scales and biases.
                for (part, offset) in [("scales", linear.scalesOffset), ("biases", linear.biasesOffset)] {
                    let entry = entries["\(name).\(part)"]!
                    let count = (entry.end - entry.start) / 2
                    let out = (base + offset).assumingMemoryBound(to: UInt16.self)
                    if entry.dtype == "BF16" {
                        memcpy(out, source + entry.start, count * 2)
                    } else {
                        for index in 0..<count {
                            let bits = (source + entry.start + index * 2).loadUnaligned(as: UInt16.self)
                            out[index] = Quantization.bf16Bits(Float(Float16(bitPattern: bits)))
                        }
                    }
                }
            }
            for (name, width) in norms {
                let entry = entries[name + ".weight"]!
                let out = (base + normOffsets[name]!).assumingMemoryBound(to: Float.self)
                for index in 0..<width {
                    switch entry.dtype {
                    case "F32":
                        out[index] = (source + entry.start + index * 4).loadUnaligned(as: Float.self)
                    case "F16":
                        let bits = (source + entry.start + index * 2).loadUnaligned(as: UInt16.self)
                        out[index] = Float(Float16(bitPattern: bits))
                    default:
                        let bits = (source + entry.start + index * 2).loadUnaligned(as: UInt16.self)
                        out[index] = Float(bitPattern: UInt32(bits) << 16)
                    }
                }
            }
        }
        self.buffer = buffer
        fc = layout["nextn.eh_proj"]!
        q = layout["attn_q"]!
        k = layout["attn_k"]!
        v = layout["attn_v"]!
        o = layout["attn_output"]!
        gate = layout["ffn_gate"]!
        up = layout["ffn_up"]!
        down = layout["ffn_down"]!
        func norm(_ name: String, _ width: Int) -> TensorView {
            TensorView(buffer: buffer, offset: UInt64(normOffsets[name]!), length: UInt64(width * 4),
                       scaleOffset: 0, scaleLength: 0, biasOffset: 0, biasLength: 0,
                       shape: (UInt32(width), 0, 0, 0), dtype: 3, name: "mtp." + name)
        }
        embeddingNorm = norm("nextn.enorm", g.hidden)
        hiddenNorm = norm("nextn.hnorm", g.hidden)
        inputNorm = norm("attn_norm", g.hidden)
        postAttentionNorm = norm("post_attention_norm", g.hidden)
        qNorm = norm("attn_q_norm", g.headDim)
        kNorm = norm("attn_k_norm", g.headDim)
        outputNorm = norm("nextn.shared_head_norm", g.hidden)
    }
}

/// Runs a `QwenMTPHeadWeights` head on the GPU.
///
/// One call encodes, in a single command buffer, the "catch-up" rows (each
/// committed position the head has not seen yet, paired with the target's
/// hidden state at the position before it) and then a chain of draft steps,
/// each fed the previous step's token and output. The head keeps its own
/// small KV cache over a window of recent positions.
final class QwenMTPDrafter {
    struct Geometry {
        let hidden: Int
        let heads: Int
        let kvHeads: Int
        let headDim: Int
        let rotaryDim: Int
        let ropeTheta: Float
        let intermediate: Int
        let vocab: Int
        let attentionScale: Float
        let eps: Float
    }

    /// What the head borrows from the target model.
    struct Hooks {
        /// Embeds `count` Int32 tokens read from `tokens` at offset 0 into
        /// FP16 rows of `output`.
        let embed: (MTLCommandBuffer, _ tokens: MTLBuffer, _ output: MTLBuffer, _ count: Int) throws -> Void
        /// Applies the target's final norm to `rows` FP16 rows.
        let targetNorm: (MTLCommandBuffer, _ input: MTLBuffer, _ output: MTLBuffer, _ rows: Int) throws -> Void
        /// Writes the target LM head's argmax for the already-normed FP16 row
        /// at offset 0 of `normed` as a UInt32 at offset 0 of `token`.
        let greedyHead: (MTLCommandBuffer, _ normed: MTLBuffer, _ token: MTLBuffer) throws -> Void
    }

    static let maximumRows = 8
    static let maximumDrafts = 8
    static let window = 2048

    let geometry: Geometry
    private let weights: QwenMTPHeadWeights
    private let hooks: Hooks
    private let context: MetalContext
    private let gemv: DequantInt4GEMV
    private let norm: PrismFloatRMSNorm
    private let rope: RoPE
    private let attention: Attention
    private let elementwise: Elementwise
    private let siluMul: MTLComputePipelineState

    private let keys: MTLBuffer
    private let values: MTLBuffer
    /// Position held by KV slot 0.
    private var base = 0
    /// Positions below this hold entries made from committed inputs.
    private(set) var validEnd: Int?

    /// Raw target hidden rows for the catch-up, filled by the runner.
    let targetHidden: MTLBuffer
    private let catchUpTokens: MTLBuffer
    private let stepToken: MTLBuffer
    private let headToken: MTLBuffer
    private let drafted: MTLBuffer
    private let targetNormed: MTLBuffer
    private let embedded: MTLBuffer
    private let joined: MTLBuffer
    private let residual: MTLBuffer
    private let normed: MTLBuffer
    private let qPacked: MTLBuffer
    private let q: MTLBuffer
    private let gate: MTLBuffer
    private let attended: MTLBuffer
    private let delta: MTLBuffer
    private let mlpGate: MTLBuffer
    private let mlpUp: MTLBuffer
    private let output: MTLBuffer

    init(context: MetalContext, weights: QwenMTPHeadWeights, geometry: Geometry, hooks: Hooks) throws {
        self.context = context
        self.weights = weights
        self.geometry = geometry
        self.hooks = hooks
        gemv = try DequantInt4GEMV(context: context, groupSize: weights.groupSize)
        norm = try PrismFloatRMSNorm(context: context)
        rope = try RoPE(context: context)
        attention = try Attention(context: context)
        elementwise = try Elementwise(context: context)
        siluMul = try context.pipeline("silu_mul_fp16")

        let device = context.device
        func make(_ bytes: Int, _ label: String, shared: Bool = false) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: max(bytes, 16),
                                                 options: shared ? .storageModeShared : .storageModePrivate) else {
                throw QwenMTPHeadWeights.LoadError.unreadable("could not allocate \(label)")
            }
            buffer.label = "MTP " + label
            return buffer
        }
        let rows = Self.maximumRows
        let half = MemoryLayout<Float16>.stride
        let d = geometry.hidden
        let qDim = geometry.heads * geometry.headDim
        let kvDim = geometry.kvHeads * geometry.headDim
        keys = try make(Self.window * kvDim * half, "keys")
        values = try make(Self.window * kvDim * half, "values")
        targetHidden = try make(rows * d * half, "target hidden")
        catchUpTokens = try make(rows * 4, "catch-up tokens", shared: true)
        stepToken = try make(4, "step token")
        headToken = try make(4, "head token")
        drafted = try make(Self.maximumDrafts * 4, "drafted", shared: true)
        targetNormed = try make(rows * d * half, "target normed")
        embedded = try make(rows * d * half, "embedded")
        joined = try make(rows * 2 * d * half, "joined")
        residual = try make(rows * d * half, "residual")
        normed = try make(rows * d * half, "normed")
        qPacked = try make(rows * 2 * qDim * half, "q packed")
        q = try make(rows * qDim * half, "q")
        gate = try make(rows * qDim * half, "gate")
        attended = try make(rows * qDim * half, "attended")
        delta = try make(rows * d * half, "delta")
        mlpGate = try make(rows * geometry.intermediate * half, "mlp gate")
        mlpUp = try make(rows * geometry.intermediate * half, "mlp up")
        output = try make(d * half, "output")
    }

    func reset() {
        validEnd = nil
        base = 0
    }

    /// Forgets entries at and after `position`, for a target that rewound.
    func invalidate(from position: Int) {
        if let end = validEnd, end > position { validEnd = position }
    }

    /// Runs the catch-up rows for positions `first ..< first + count`, whose
    /// tokens are `tokens` and whose target hidden rows (for the position
    /// before each) the runner has copied into `targetHidden`, then
    /// `chainSteps` more draft steps. Returns `1 + chainSteps` drafted tokens.
    func draft(tokens: [Int32], first: Int, chainSteps: Int,
               commandBuffer: MTLCommandBuffer) throws -> () -> [Int32] {
        let count = tokens.count
        precondition((1...Self.maximumRows).contains(count))
        precondition(chainSteps >= 0 && chainSteps + 1 <= Self.maximumDrafts)
        let last = first + count - 1 + chainSteps
        if validEnd == nil || validEnd! < first || last - base >= Self.window || first < base {
            // A gap, or the window is full: start a new window here.
            base = first
        }
        let pointer = catchUpTokens.contents().assumingMemoryBound(to: Int32.self)
        for (index, token) in tokens.enumerated() { pointer[index] = token }

        let cb = commandBuffer
        try hooks.targetNorm(cb, targetHidden, targetNormed, count)
        try hooks.embed(cb, catchUpTokens, embedded, count)
        try encodeLayer(cb, rows: count, first: first, hidden: targetNormed)
        try finishStep(cb, row: count - 1, step: 0)
        for step in stride(from: 1, through: chainSteps, by: 1) {
            try hooks.embed(cb, stepToken, embedded, 1)
            try encodeLayer(cb, rows: 1, first: first + count - 1 + step, hidden: output)
            try finishStep(cb, row: 0, step: step)
        }
        validEnd = first + count
        let total = 1 + chainSteps
        let drafted = self.drafted
        return {
            let values = drafted.contents().assumingMemoryBound(to: Int32.self)
            return (0..<total).map { values[$0] }
        }
    }

    /// Norms the layer output of `row`, keeps it as the next step's hidden
    /// input, and runs the head on it.
    private func finishStep(_ cb: MTLCommandBuffer, row: Int, step: Int) throws {
        let d = geometry.hidden
        let half = MemoryLayout<Float16>.stride
        norm.encode(commandBuffer: cb, input: residual, weight: weights.outputNorm, output: output,
                    width: d, rows: 1, eps: geometry.eps, inputOffset: row * d * half)
        try hooks.greedyHead(cb, output, headToken)
        guard let blit = cb.makeBlitCommandEncoder() else { throw MetalError.noDevice }
        blit.copy(from: headToken, sourceOffset: 0, to: drafted, destinationOffset: step * 4, size: 4)
        blit.copy(from: headToken, sourceOffset: 0, to: stepToken, destinationOffset: 0, size: 4)
        blit.endEncoding()
    }

    private func linear(_ cb: MTLCommandBuffer, _ weight: QwenMTPHeadWeights.Linear,
                        x: MTLBuffer, xOffset: Int = 0, y: MTLBuffer, yOffset: Int = 0, rows: Int) {
        let buffer = weights.buffer
        let half = MemoryLayout<Float16>.stride
        if rows > 1, gemv.encodeRows(commandBuffer: cb,
                                     weights: buffer, weightsOffset: weight.weightOffset,
                                     scales: buffer, scalesOffset: weight.scalesOffset,
                                     biases: buffer, biasesOffset: weight.biasesOffset,
                                     x: x, xOffset: xOffset, xStride: weight.columns,
                                     y: y, yOffset: yOffset, yStride: weight.rows,
                                     m: UInt32(weight.rows), n: UInt32(weight.columns), rowCount: rows) {
            return
        }
        for row in 0..<rows {
            gemv.encode(commandBuffer: cb,
                        weights: buffer, weightsOffset: weight.weightOffset,
                        scales: buffer, scalesOffset: weight.scalesOffset,
                        biases: buffer, biasesOffset: weight.biasesOffset,
                        x: x, xOffset: xOffset + row * weight.columns * half,
                        y: y, yOffset: yOffset + row * weight.rows * half,
                        m: UInt32(weight.rows), n: UInt32(weight.columns))
        }
    }

    /// The head's transformer layer over `rows` consecutive positions
    /// starting at `first`. Token embeddings are in `embedded`, the hidden
    /// rows to pair them with in `hidden`. Leaves the layer output in
    /// `residual`.
    private func encodeLayer(_ cb: MTLCommandBuffer, rows: Int, first: Int, hidden: MTLBuffer) throws {
        let g = geometry
        let d = g.hidden
        let half = MemoryLayout<Float16>.stride
        let qDim = g.heads * g.headDim
        let kvDim = g.kvHeads * g.headDim
        let slot = first - base
        precondition(slot >= 0 && slot + rows <= Self.window)

        // [norm(embedding) | norm(hidden)] per row, then the projection back
        // to the model width.
        for row in 0..<rows {
            norm.encode(commandBuffer: cb, input: embedded, weight: weights.embeddingNorm, output: joined,
                        width: d, rows: 1, eps: g.eps,
                        inputOffset: row * d * half, outputOffset: row * 2 * d * half)
            norm.encode(commandBuffer: cb, input: hidden, weight: weights.hiddenNorm, output: joined,
                        width: d, rows: 1, eps: g.eps,
                        inputOffset: row * d * half, outputOffset: (row * 2 + 1) * d * half)
        }
        linear(cb, weights.fc, x: joined, y: residual, rows: rows)

        // Attention.
        norm.encode(commandBuffer: cb, input: residual, weight: weights.inputNorm, output: normed,
                    width: d, rows: rows, eps: g.eps)
        linear(cb, weights.q, x: normed, y: qPacked, rows: rows)
        linear(cb, weights.k, x: normed, y: keys, yOffset: slot * kvDim * half, rows: rows)
        linear(cb, weights.v, x: normed, y: values, yOffset: slot * kvDim * half, rows: rows)
        elementwise.encodeSplitQGate(commandBuffer: cb, packed: qPacked, q: q, gate: gate,
                                     heads: g.heads, dim: g.headDim, rows: rows)
        norm.encode(commandBuffer: cb, input: q, weight: weights.qNorm, output: q,
                    width: g.headDim, rows: rows * g.heads, eps: g.eps)
        norm.encode(commandBuffer: cb, input: keys, weight: weights.kNorm, output: keys,
                    width: g.headDim, rows: rows * g.kvHeads, eps: g.eps,
                    inputOffset: slot * kvDim * half, outputOffset: slot * kvDim * half)
        // The kernel gives every token in one call the same position.
        for row in 0..<rows {
            let position = UInt32(first + row)
            rope.encodeNeoxSubdim(commandBuffer: cb, data: q, dataOffset: row * qDim * half,
                                  position: position,
                                  headDim: UInt32(g.headDim), numHeads: UInt32(g.heads),
                                  rotaryDim: UInt32(g.rotaryDim), theta: g.ropeTheta)
            rope.encodeNeoxSubdim(commandBuffer: cb, data: keys, dataOffset: (slot + row) * kvDim * half,
                                  position: position,
                                  headDim: UInt32(g.headDim), numHeads: UInt32(g.kvHeads),
                                  rotaryDim: UInt32(g.rotaryDim), theta: g.ropeTheta)
        }
        for row in 0..<rows {
            attention.encodeFull(commandBuffer: cb,
                                 q: q, qOffset: row * qDim * half,
                                 k: keys, kOffset: 0,
                                 v: values, vOffset: 0,
                                 out: attended, outOffset: row * qDim * half,
                                 headDim: UInt32(g.headDim),
                                 numQHeads: UInt32(g.heads),
                                 numKVHeads: UInt32(g.kvHeads),
                                 seqLen: UInt32(slot + row + 1),
                                 scale: g.attentionScale)
        }
        elementwise.encodeSigmoidGateMul(commandBuffer: cb, out: attended, gate: gate, count: rows * qDim)
        linear(cb, weights.o, x: attended, y: delta, rows: rows)
        elementwise.encodeResidualAdd(commandBuffer: cb, hidden: residual, delta: delta, count: rows * d)

        // Dense SwiGLU MLP.
        norm.encode(commandBuffer: cb, input: residual, weight: weights.postAttentionNorm, output: normed,
                    width: d, rows: rows, eps: g.eps)
        linear(cb, weights.gate, x: normed, y: mlpGate, rows: rows)
        linear(cb, weights.up, x: normed, y: mlpUp, rows: rows)
        let count = rows * g.intermediate
        guard let encoder = cb.makeComputeCommandEncoder() else { throw MetalError.noDevice }
        encoder.setComputePipelineState(siluMul)
        encoder.setBuffer(mlpGate, offset: 0, index: 0)
        encoder.setBuffer(mlpUp, offset: 0, index: 1)
        encoder.setBuffer(mlpGate, offset: 0, index: 2)
        var n = UInt32(count)
        encoder.setBytes(&n, length: MemoryLayout<UInt32>.size, index: 3)
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(256, siluMul.maxTotalThreadsPerThreadgroup),
                                                               height: 1, depth: 1))
        encoder.endEncoding()
        linear(cb, weights.down, x: mlpGate, y: delta, rows: rows)
        elementwise.encodeResidualAdd(commandBuffer: cb, hidden: residual, delta: delta, count: rows * d)
    }
}
