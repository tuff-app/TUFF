import Foundation
import Metal

/// The weights of a Gemma 4 multi-token prediction drafter (Google's
/// `gemma-4-*-it-assistant` checkpoints, converted by
/// `Scripts/convert_gemma_drafter.py`).
///
/// The drafter is a small transformer of query-only layers: its attention
/// reads the target model's own KV cache (the last sliding-window layer and
/// the last full-attention layer), so it has no cache of its own. Its input is
/// the target embedding of the last token joined with the target's final
/// hidden state before it; its output is a token and a hidden state for the
/// next step.
///
/// Projections and the output embedding are MLX 4-bit affine; norms and layer
/// scalars are F32 multipliers. The drafter only proposes tokens, so its
/// precision changes how often a proposal is accepted, never the output.
final class GemmaDrafterWeights {
    struct Linear {
        let rows: Int
        let columns: Int
        let weightOffset: Int
        let scalesOffset: Int
        let biasesOffset: Int
    }

    struct Layer {
        let isFull: Bool
        let headDim: Int
        let q: Linear
        let o: Linear
        let gate: Linear
        let up: Linear
        let down: Linear
        let inputNorm: TensorView
        let postAttentionNorm: TensorView
        let preFeedForwardNorm: TensorView
        let postFeedForwardNorm: TensorView
        let qNorm: TensorView
        let scalar: Float
    }

    struct Geometry: Equatable {
        let backbone: Int
        let hidden: Int
        let heads: Int
        let headDim: Int
        let fullHeadDim: Int
        let intermediate: Int
        let vocab: Int
        let eps: Float
        let layerIsFull: [Bool]
    }

    let buffer: MTLBuffer
    let groupSize: Int
    let geometry: Geometry
    let preProjection: Linear
    let postProjection: Linear
    let embedding: Linear
    let outputNorm: TensorView
    let layers: [Layer]

    typealias LoadError = QwenMTPHeadWeights.LoadError

    private struct Entry {
        let dtype: String
        let shape: [Int]
        let start: Int
        let end: Int
    }

    /// Loads a drafter for a target whose hidden width is `backbone` and
    /// whose vocabulary has `vocab` entries.
    init(url: URL, device: MTLDevice, backbone: Int, vocab: Int) throws {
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
        var metadata: [String: String] = [:]
        for (name, value) in json {
            guard let object = value as? [String: Any] else { continue }
            if name == "__metadata__" {
                for (key, text) in object { if let text = text as? String { metadata[key] = text } }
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

        guard metadata["architecture"] == "gemma4_assistant" else {
            throw LoadError.shape("not a Gemma 4 drafter")
        }
        func number(_ key: String, limit: Int = 1 << 20) throws -> Int {
            guard let text = metadata[key], let value = Int(text), value > 0, value <= limit else {
                throw LoadError.malformed("metadata \(key)")
            }
            return value
        }
        let groupSize = try number("group_size")
        guard Quantization.supportedGroupSizes.contains(groupSize) else {
            throw LoadError.malformed("unsupported group size \(groupSize)")
        }
        self.groupSize = groupSize
        let kinds = (metadata["layer_types"] ?? "").split(separator: ",").map(String.init)
        guard (1...16).contains(kinds.count),
              kinds.allSatisfy({ $0 == "sliding_attention" || $0 == "full_attention" }) else {
            throw LoadError.malformed("metadata layer_types")
        }
        let g = Geometry(backbone: try number("backbone_hidden_size"),
                         hidden: try number("hidden_size"),
                         heads: try number("num_attention_heads", limit: 256),
                         headDim: try number("head_dim", limit: 512),
                         fullHeadDim: try number("global_head_dim", limit: 512),
                         intermediate: try number("intermediate_size"),
                         vocab: try number("vocab_size", limit: 1 << 24),
                         eps: Float(metadata["rms_norm_eps"] ?? "") ?? 1e-6,
                         layerIsFull: kinds.map { $0 == "full_attention" })
        guard g.backbone == backbone else {
            throw LoadError.shape("drafter is for width \(g.backbone), model is \(backbone)")
        }
        guard g.vocab == vocab else {
            throw LoadError.shape("drafter vocabulary \(g.vocab), model \(vocab)")
        }
        geometry = g

        var linears: [(String, Int, Int)] = [
            ("pre_projection", g.hidden, 2 * g.backbone),
            ("post_projection", g.backbone, g.hidden),
            ("embed_tokens", g.vocab, g.hidden),
        ]
        var norms: [(String, Int)] = [("norm", g.hidden)]
        for (index, isFull) in g.layerIsFull.enumerated() {
            let qDim = g.heads * (isFull ? g.fullHeadDim : g.headDim)
            let prefix = "layers.\(index)."
            linears += [(prefix + "q_proj", qDim, g.hidden), (prefix + "o_proj", g.hidden, qDim),
                        (prefix + "gate_proj", g.intermediate, g.hidden),
                        (prefix + "up_proj", g.intermediate, g.hidden),
                        (prefix + "down_proj", g.hidden, g.intermediate)]
            norms += [(prefix + "input_layernorm", g.hidden), (prefix + "post_attention_layernorm", g.hidden),
                      (prefix + "pre_feedforward_layernorm", g.hidden),
                      (prefix + "post_feedforward_layernorm", g.hidden),
                      (prefix + "q_norm", isFull ? g.fullHeadDim : g.headDim),
                      (prefix + "layer_scalar", 1)]
        }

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
            guard let entry = entries[name + ".weight"], entry.shape == [width], entry.dtype == "F32",
                  entry.end - entry.start == width * 4 else {
                throw LoadError.shape("\(name).weight")
            }
            normOffsets[name] = cursor
            cursor = aligned(cursor + width * 4)
        }

        guard let buffer = device.makeBuffer(length: max(cursor, 256), options: .storageModeShared) else {
            throw LoadError.unreadable("could not allocate \(cursor) bytes")
        }
        buffer.label = "Gemma drafter"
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
            for (name, _) in norms {
                let entry = entries[name + ".weight"]!
                memcpy(base + normOffsets[name]!, source + entry.start, entry.end - entry.start)
            }
        }
        self.buffer = buffer
        func norm(_ name: String, _ width: Int) -> TensorView {
            TensorView(buffer: buffer, offset: UInt64(normOffsets[name]!), length: UInt64(width * 4),
                       scaleOffset: 0, scaleLength: 0, biasOffset: 0, biasLength: 0,
                       shape: (UInt32(width), 0, 0, 0), dtype: 3, name: "drafter." + name)
        }
        preProjection = layout["pre_projection"]!
        postProjection = layout["post_projection"]!
        embedding = layout["embed_tokens"]!
        outputNorm = norm("norm", g.hidden)
        layers = try g.layerIsFull.enumerated().map { index, isFull in
            let prefix = "layers.\(index)."
            let scalar = (base + normOffsets[prefix + "layer_scalar"]!).assumingMemoryBound(to: Float.self).pointee
            guard scalar.isFinite else { throw LoadError.malformed("\(prefix)layer_scalar") }
            let headDim = isFull ? g.fullHeadDim : g.headDim
            return Layer(isFull: isFull, headDim: headDim,
                         q: layout[prefix + "q_proj"]!, o: layout[prefix + "o_proj"]!,
                         gate: layout[prefix + "gate_proj"]!, up: layout[prefix + "up_proj"]!,
                         down: layout[prefix + "down_proj"]!,
                         inputNorm: norm(prefix + "input_layernorm", g.hidden),
                         postAttentionNorm: norm(prefix + "post_attention_layernorm", g.hidden),
                         preFeedForwardNorm: norm(prefix + "pre_feedforward_layernorm", g.hidden),
                         postFeedForwardNorm: norm(prefix + "post_feedforward_layernorm", g.hidden),
                         qNorm: norm(prefix + "q_norm", headDim),
                         scalar: scalar)
        }
    }
}

/// Runs a `GemmaDrafterWeights` drafter on the GPU.
///
/// Every step of one call queries the target's KV cache at the pending
/// token's position, so the drafter keeps no state between calls.
final class GemmaMTPDrafter {
    /// What the drafter borrows from the target model.
    struct Target {
        /// Embeds the Int32 token at `tokensOffset` of `tokens` into the FP16
        /// row at offset 0 of `output`, scaled the way the target scales it.
        let embed: (MTLCommandBuffer, _ tokens: MTLBuffer, _ tokensOffset: Int,
                    _ output: MTLBuffer) throws -> Void
        /// Applies the target's final norm to the FP16 row at `inputOffset` of
        /// `input`, writing it at `outputOffset` of `output`.
        let finalNorm: (MTLCommandBuffer, _ input: MTLBuffer, _ inputOffset: Int,
                        _ output: MTLBuffer, _ outputOffset: Int) throws -> Void
        /// The KV cache of the layer a drafter layer of this kind reads, for
        /// `count` valid positions.
        let keys: (_ full: Bool, _ count: Int) -> MTLBuffer
        let values: (_ full: Bool, _ count: Int) -> MTLBuffer
        /// The ring capacity of the sliding-window source layer, or 0.
        let slidingRingCapacity: Int
        let slidingWindow: Int
        let slidingKVHeads: Int
        let fullKVHeads: Int
        let slidingTheta: Float
        let fullTheta: Float
        let fullRotatedPairs: Int
        let attentionScale: Float
    }

    static let maximumDrafts = 8

    let weights: GemmaDrafterWeights
    private let target: Target
    private let gemv: DequantInt4GEMV
    private let norm: PrismFloatRMSNorm
    private let rope: RoPE
    private let attention: Attention
    private let elementwise: Elementwise
    private let head: LMHeadChainInt4

    /// The target's raw final hidden row before the pending token, filled by
    /// the runner.
    private let drafted: MTLBuffer
    private let joined: MTLBuffer
    private let residual: MTLBuffer
    private let normed: MTLBuffer
    private let q: MTLBuffer
    private let attended: MTLBuffer
    private let delta: MTLBuffer
    private let mlpGate: MTLBuffer
    private let mlpUp: MTLBuffer

    init(context: MetalContext, weights: GemmaDrafterWeights, target: Target) throws {
        self.weights = weights
        self.target = target
        gemv = try DequantInt4GEMV(context: context, groupSize: weights.groupSize)
        norm = try PrismFloatRMSNorm(context: context)
        rope = try RoPE(context: context)
        attention = try Attention(context: context)
        elementwise = try Elementwise(context: context)
        head = try LMHeadChainInt4(context: context, maxD: weights.geometry.hidden,
                                   maxVocab: weights.geometry.vocab, maxRows: 1,
                                   groupSize: weights.groupSize)

        let device = context.device
        func make(_ bytes: Int, _ label: String, shared: Bool = false) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: max(bytes, 16),
                                                 options: shared ? .storageModeShared : .storageModePrivate) else {
                throw GemmaDrafterWeights.LoadError.unreadable("could not allocate \(label)")
            }
            buffer.label = "Gemma drafter " + label
            return buffer
        }
        let g = weights.geometry
        let half = MemoryLayout<Float16>.stride
        let qDim = g.heads * max(g.headDim, g.fullHeadDim)
        drafted = try make((Self.maximumDrafts + 1) * 4, "drafted", shared: true)
        joined = try make(2 * g.backbone * half, "joined")
        residual = try make(g.hidden * half, "residual")
        normed = try make(g.hidden * half, "normed")
        q = try make(qDim * half, "q")
        attended = try make(qDim * half, "attended")
        delta = try make(max(g.hidden, g.backbone) * half, "delta")
        mlpGate = try make(g.intermediate * half, "mlp gate")
        mlpUp = try make(g.intermediate * half, "mlp up")
    }

    /// Encodes `steps` draft steps for the pending token `pending` at
    /// `position`. `hidden` holds the target's hidden row for `position - 1`
    /// at `hiddenOffset`. The target's KV cache must hold exactly the
    /// positions before `position` while the command buffer runs. Everything
    /// is compute work, so a shared encoder covers the whole draft.
    func draft(pending: Int32, position: Int, steps: Int,
               hidden: MTLBuffer, hiddenOffset: Int,
               commandBuffer cb: MTLCommandBuffer) throws -> () -> [Int32] {
        precondition(position >= 1 && (1...Self.maximumDrafts).contains(steps))
        let g = weights.geometry
        let half = MemoryLayout<Float16>.stride
        // Slot 0 holds the pending token; step s embeds slot s and writes its
        // draft to slot s + 1.
        drafted.contents().assumingMemoryBound(to: Int32.self).pointee = pending

        // The first step pairs the pending token with the target's normed
        // hidden state; later steps use the drafter's projected output.
        try target.finalNorm(cb, hidden, hiddenOffset, joined, g.backbone * half)
        for step in 0..<steps {
            try target.embed(cb, drafted, step * 4, joined)
            linear(cb, weights.preProjection, x: joined, y: residual)
            for layer in weights.layers {
                encodeLayer(cb, layer, position: position)
            }
            norm.encode(commandBuffer: cb, input: residual, weight: weights.outputNorm, output: normed,
                        width: g.hidden, rows: 1, eps: g.eps)
            // Projection and argmax fused, without vocab-sized logits.
            let e = weights.embedding, buffer = weights.buffer
            head.encodeGreedyDecode(commandBuffer: cb, hidden: normed, normedInput: normed,
                                    normWeight: buffer, weights: buffer, weightsOffset: e.weightOffset,
                                    scales: buffer, scalesOffset: e.scalesOffset,
                                    biases: buffer, biasesOffset: e.biasesOffset,
                                    outToken: drafted, outTokenOffset: (step + 1) * 4,
                                    d: UInt32(g.hidden), vocab: UInt32(g.vocab))
            if step + 1 < steps {
                linear(cb, weights.postProjection, x: normed, y: joined, yOffset: g.backbone * half)
            }
        }
        let drafted = self.drafted
        return {
            let values = drafted.contents().assumingMemoryBound(to: Int32.self)
            return (1...steps).map { values[$0] }
        }
    }

    private func linear(_ cb: MTLCommandBuffer, _ weight: GemmaDrafterWeights.Linear,
                        x: MTLBuffer, y: MTLBuffer, yOffset: Int = 0) {
        let buffer = weights.buffer
        gemv.encode(commandBuffer: cb,
                    weights: buffer, weightsOffset: weight.weightOffset,
                    scales: buffer, scalesOffset: weight.scalesOffset,
                    biases: buffer, biasesOffset: weight.biasesOffset,
                    x: x, y: y, yOffset: yOffset,
                    m: UInt32(weight.rows), n: UInt32(weight.columns))
    }

    private func encodeLayer(_ cb: MTLCommandBuffer, _ layer: GemmaDrafterWeights.Layer, position: Int) {
        let g = weights.geometry
        let t = target
        let d = g.hidden
        let headDim = layer.headDim

        // Query-only attention over the target's cache.
        norm.encode(commandBuffer: cb, input: residual, weight: layer.inputNorm, output: normed,
                    width: d, rows: 1, eps: g.eps)
        linear(cb, layer.q, x: normed, y: q)
        norm.encode(commandBuffer: cb, input: q, weight: layer.qNorm, output: q,
                    width: headDim, rows: g.heads, eps: g.eps)
        if layer.isFull {
            rope.encodeProportionalNeox(commandBuffer: cb, data: q, position: UInt32(position),
                                        headDim: UInt32(headDim), numHeads: UInt32(g.heads),
                                        rotatedPairs: UInt32(t.fullRotatedPairs), theta: t.fullTheta)
            attention.encodeFull(commandBuffer: cb, q: q,
                                 k: t.keys(true, position), v: t.values(true, position),
                                 out: attended, headDim: UInt32(headDim),
                                 numQHeads: UInt32(g.heads), numKVHeads: UInt32(t.fullKVHeads),
                                 seqLen: UInt32(position), scale: t.attentionScale)
        } else {
            rope.encodeDefaultNeox(commandBuffer: cb, data: q, position: UInt32(position),
                                   headDim: UInt32(headDim), numHeads: UInt32(g.heads), theta: t.slidingTheta)
            let ring = t.slidingRingCapacity > 0 && position > t.slidingRingCapacity
                ? UInt32(t.slidingRingCapacity) : 0
            attention.encodeSWA(commandBuffer: cb, q: q,
                                k: t.keys(false, position), v: t.values(false, position),
                                out: attended, headDim: UInt32(headDim),
                                numQHeads: UInt32(g.heads), numKVHeads: UInt32(t.slidingKVHeads),
                                seqLen: UInt32(position), window: UInt32(t.slidingWindow),
                                scale: t.attentionScale, ringCapacity: ring)
        }
        linear(cb, layer.o, x: attended, y: delta)
        norm.encode(commandBuffer: cb, input: delta, weight: layer.postAttentionNorm, output: delta,
                    width: d, rows: 1, eps: g.eps)
        elementwise.encodeResidualAdd(commandBuffer: cb, hidden: residual, delta: delta, count: d)

        // GELU MLP.
        norm.encode(commandBuffer: cb, input: residual, weight: layer.preFeedForwardNorm, output: normed,
                    width: d, rows: 1, eps: g.eps)
        linear(cb, layer.gate, x: normed, y: mlpGate)
        linear(cb, layer.up, x: normed, y: mlpUp)
        elementwise.encodeGELUMul(commandBuffer: cb, gate: mlpGate, value: mlpUp, out: mlpGate,
                                  count: g.intermediate)
        linear(cb, layer.down, x: mlpGate, y: delta)
        norm.encode(commandBuffer: cb, input: delta, weight: layer.postFeedForwardNorm, output: delta,
                    width: d, rows: 1, eps: g.eps)
        elementwise.encodeResidualAddScale(commandBuffer: cb, hidden: residual, delta: delta,
                                           count: d, scale: layer.scalar)
    }
}
