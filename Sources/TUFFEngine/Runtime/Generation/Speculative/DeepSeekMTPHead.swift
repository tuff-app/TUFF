import Accelerate
import Darwin
import Foundation
import Metal
import TUFFFormat

/// DSpark, DeepSeek V4.1's drafter: three more layers of the model's own kind,
/// which fill in a block of five tokens at once.
///
/// The block is the pending token and four noise tokens. Each of its rows sees
/// the whole block and what the model made of the last 128 tokens: the inputs
/// of three of its last layers, which `tap` keeps as the model runs. The rows'
/// logits then get a bias from the token drafted before them, and a small head
/// says how likely each draft is to be right. Drafting stops at the first one
/// below `leastConfidence`, so a round only checks drafts worth checking.
///
/// The file is `MTPHeadConverter`'s. Its experts, 7.2 GB, are read as the
/// layers choose them, through a few buffers and past the file cache. The rest
/// of the layers is 0.7 GB. It is kept in memory if the model's own layers
/// are, and otherwise read a layer at a time, as they are.
///
/// The head only proposes tokens; the model checks every one.
final class DeepSeekMTPHead: @unchecked Sendable {
    struct LoadError: Error, CustomStringConvertible {
        let description: String
        static func unreadable(_ detail: String) -> Self { Self(description: "MTP head unreadable: \(detail)") }
        static func malformed(_ detail: String) -> Self { Self(description: "MTP head malformed: \(detail)") }
        static func shape(_ detail: String) -> Self { Self(description: "MTP head does not fit this model: \(detail)") }
    }

    /// A draft less likely to be right than this is not worth checking.
    /// Internal for tests, whose heads are random.
    var leastConfidence: Float = 0.7
    static let expertBuffers = 6

    /// Places are bytes into the layer's part of the file.
    private struct Matrix { let codes, scales: Int }
    private struct Mixer { let projection, scale, base: Int }
    private struct Layer {
        let file: Range<Int>
        let attentionMixer, mlpMixer: Mixer
        let attentionNorm, mlpNorm, queryNorm, keyValueNorm, sinks, router: Int
        let queryDown, queryUp, keyValue, outputDown, outputUp: Matrix
        let sharedGate, sharedUp, sharedDown: Matrix
        let routerBias: [Float]
    }

    private let context: MetalContext
    private let kernels: DeepSeekKernels
    private let config: ArchConfig
    private let deepseek: DeepSeekConfig
    private let embedding, head: TensorView

    private let descriptor: Int32
    private let layers: [Layer]
    private let mainProjection: Matrix
    private let mainNorm, finalNorm, markovHead: Int
    /// File offset of the first row; a row is read when its token is drafted.
    private let markovEmbedding: Int
    private let confidenceWeights: [Float]
    /// One buffer per layer, or one they take turns in.
    private let dense: [MTLBuffer]
    private var loaded: Int?
    private let pool: DeepSeekExpertPool

    /// The model's side of the last positions: the tapped rows, and the keys
    /// each layer has made of them. `-1` where a slot holds nothing.
    private let taps: MTLBuffer
    private var tapPositions: [Int]
    private let keys: [MTLBuffer]
    private var keyPositions: [Int]

    private let mainInput, mainRows, mainTable: MTLBuffer
    private let blockKeys, slots, scores, logits, markovRow, bias: MTLBuffer
    private let rope: DeepSeekRope

    private var inFlight: [MTLCommandBuffer] = []
    private var experts: DeepSeekExpertPool.Stream?

    /// Test seam: the confidence in each draft considered for the last block.
    private(set) var lastConfidence: [Float] = []
    var allocatedBytes: Int { dense.reduce(pool.allocatedBytes) { $0 + $1.length } }

    // MARK: Loading

    init(url: URL, model: Model, context: MetalContext, kernels: DeepSeekKernels, residentLayers: Bool? = nil) throws {
        let config = model.config, ds = config.deepseek
        self.context = context
        self.kernels = kernels
        self.config = config
        deepseek = ds
        guard ds.draftLayers > 0, ds.draftBlock > 1, ds.draftBlock <= DeepSeekScratch.checkedRows,
              !ds.draftTargetLayers.isEmpty,
              ds.draftExperts <= config.numExperts, ds.draftTopK <= config.topKExperts else {
            throw LoadError.shape("the model has no drafter of this kind")
        }
        embedding = try model.resident(name: "language_model.model.embed_tokens.weight")
        head = try model.resident(name: "language_model.lm_head.weight")

        let descriptor = open(url.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard descriptor >= 0 else { throw LoadError.unreadable("\(url.lastPathComponent): errno \(errno)") }
        var keepsFile = false
        defer { if !keepsFile { close(descriptor) } }
        let file = try File(descriptor: descriptor)
        _ = fcntl(descriptor, F_NOCACHE, 1)
        _ = fcntl(descriptor, F_RDAHEAD, 0)

        let hidden = config.hiddenSize, headDim = config.headDim, heads = config.numHeads
        let intermediate = config.moeIntermediateSize, low = ds.outputGroups * ds.outputRank
        let experts = ds.draftExperts, targets = ds.draftTargetLayers.count
        for (key, value) in [("num_layers", ds.draftLayers), ("hidden_size", hidden),
                             ("moe_intermediate_size", intermediate), ("num_experts", experts),
                             ("num_experts_per_tok", ds.draftTopK), ("block_size", ds.draftBlock),
                             ("noise_token_id", ds.draftNoiseToken), ("markov_rank", ds.draftMarkovRank),
                             ("vocab_size", config.vocabSize)] where file.metadata[key] != String(value) {
            throw LoadError.shape("\(key) is \(file.metadata[key] ?? "missing"), the model has \(value)")
        }
        guard file.metadata["target_layer_ids"] == ds.draftTargetLayers.map(String.init).joined(separator: ",") else {
            throw LoadError.shape("target_layer_ids")
        }

        // Routed experts lie in the file as they do in the model's.
        guard let sample = model.packedExpertsLayout.layers.first?.experts.first else {
            throw LoadError.shape("the model has no routed experts")
        }
        let stride = Int(model.packedExpertsLayout.expertStride)
        func part(_ name: String) throws -> Int {
            guard let tensor = sample.subTensors[name] else { throw LoadError.shape("experts have no \(name)") }
            return Int(tensor.offset)
        }
        expertPlaces = ExpertPlaces(gate: Matrix(codes: try part("gate"), scales: try part("gate_scales")),
                                    up: Matrix(codes: try part("up"), scales: try part("up_scales")),
                                    down: Matrix(codes: try part("down"), scales: try part("down_scales")))
        var expertFiles: [DeepSeekExpertPool.LayerFile] = []
        defer { if !keepsFile { for file in expertFiles { close(file.descriptor) } } }
        for layer in 0..<ds.draftLayers {
            let start = try file.place("experts.\(layer)", "U8", [experts, stride])
            guard start % Int(getpagesize()) == 0 else { throw LoadError.malformed("experts are not page aligned") }
            let copy = fcntl(descriptor, F_DUPFD_CLOEXEC, 0)
            guard copy >= 0 else { throw LoadError.unreadable("errno \(errno)") }
            expertFiles.append(.init(descriptor: copy, offsets: (0..<experts).map { UInt64(start + $0 * stride) },
                                     bytes: stride))
        }

        var layers: [Layer] = []
        var main: (Matrix, Int)?, last: (norm: Int, markov: Int, confidence: Int)?
        for index in 0..<ds.draftLayers {
            let prefix = "mtp.\(index)."
            let range = try file.pages(prefix: prefix)
            func place(_ name: String, _ dtype: String, _ shape: [Int]) throws -> Int {
                try file.place(prefix + name, dtype, shape) - range.lowerBound
            }
            func matrix(_ name: String, _ rows: Int, _ columns: Int) throws -> Matrix {
                Matrix(codes: try place(name + ".weight", "U32", [rows, columns / 4]),
                       scales: try place(name + ".scales", "U8", [rows, columns / 32]))
            }
            func norm(_ name: String, _ width: Int) throws -> Int { try place(name + ".weight", "BF16", [width]) }
            func mixer(_ block: String) throws -> Mixer {
                let outputs = ds.streams * (ds.streams + 2)
                return Mixer(projection: try place("hc_\(block)_fn", "F32", [outputs, ds.streams * hidden]),
                             scale: try place("hc_\(block)_scale", "F32", [3]),
                             base: try place("hc_\(block)_base", "F32", [outputs]))
            }
            layers.append(Layer(
                file: range, attentionMixer: try mixer("attn"), mlpMixer: try mixer("ffn"),
                attentionNorm: try norm("attn_norm", hidden), mlpNorm: try norm("ffn_norm", hidden),
                queryNorm: try norm("attn.q_norm", ds.queryRank), keyValueNorm: try norm("attn.kv_norm", headDim),
                sinks: try place("attn.attn_sink", "F32", [heads]), router: try place("ffn.gate.weight", "BF16", [experts, hidden]),
                queryDown: try matrix("attn.wq_a", ds.queryRank, hidden),
                queryUp: try matrix("attn.wq_b", heads * headDim, ds.queryRank),
                keyValue: try matrix("attn.wkv", headDim, hidden),
                outputDown: try matrix("attn.wo_a", low, heads * headDim / ds.outputGroups),
                outputUp: try matrix("attn.wo_b", hidden, low),
                sharedGate: try matrix("ffn.shared_experts.w1", intermediate, hidden),
                sharedUp: try matrix("ffn.shared_experts.w3", intermediate, hidden),
                sharedDown: try matrix("ffn.shared_experts.w2", hidden, intermediate),
                routerBias: try file.read(place("ffn.gate.bias", "F32", [experts]) + range.lowerBound, count: experts) {
                    Float(bitPattern: $0)
                }))
            if index == 0 {
                main = (try matrix("main_proj", hidden, targets * hidden), try norm("main_norm", hidden))
            }
            if index == ds.draftLayers - 1 {
                last = (try norm("norm", hidden),
                        try place("markov_head.head.weight", "BF16", [config.vocabSize, ds.draftMarkovRank]),
                        try place("confidence_head.proj.weight", "BF16", [1, hidden + ds.draftMarkovRank]) + range.lowerBound)
            }
        }
        guard let main, let last else { throw LoadError.shape("no layers") }
        self.layers = layers
        (mainProjection, mainNorm) = main
        (finalNorm, markovHead) = (last.norm, last.markov)
        confidenceWeights = try file.read(last.confidence, count: hidden + ds.draftMarkovRank) { (bits: UInt16) in
            Float(bitPattern: UInt32(bits) << 16)
        }
        markovEmbedding = try file.place("markov.embed.weight", "BF16", [config.vocabSize, ds.draftMarkovRank])

        let device = context.device
        func buffer(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw LoadError.unreadable("could not allocate \(bytes) bytes")
            }
            buffer.label = "deepseek.mtp." + label
            return buffer
        }
        let window = config.slidingWindow, block = ds.draftBlock, seen = window + block
        taps = try buffer((window + DeepSeekScratch.checkedRows) * targets * hidden * 4, "taps")
        tapPositions = Array(repeating: -1, count: window + DeepSeekScratch.checkedRows)
        keys = try layers.indices.map { try buffer(window * headDim * 2, "keys.\($0)") }
        keyPositions = Array(repeating: -1, count: window)
        mainInput = try buffer(DeepSeekScratch.checkedRows * targets * hidden * 4, "mainInput")
        mainRows = try buffer(window * hidden * 4, "mainRows")
        mainTable = try buffer(window * ds.ropeHeadDim * 4, "mainTable")
        blockKeys = try buffer(block * headDim * 2, "blockKeys")
        slots = try buffer(block * seen * 4, "slots")
        scores = try buffer(block * heads * seen * 4, "scores")
        logits = try buffer(block * config.vocabSize * 4, "logits")
        markovRow = try buffer(ds.draftMarkovRank * 4, "markovRow")
        bias = try buffer(config.vocabSize * 4, "bias")
        rope = DeepSeekRope(dim: ds.ropeHeadDim, base: Float(config.ropeTheta))

        if residentLayers ?? !model.stagesDenseLayers {
            dense = try layers.enumerated().map { index, layer in
                let target = try buffer(layer.file.count, "layer.\(index)")
                try Self.read(descriptor, layer.file, into: target)
                return target
            }
        } else {
            dense = [try buffer(layers.map(\.file.count).max()!, "layer")]
        }
        pool = try DeepSeekExpertPool(files: expertFiles, device: device, capacity: Self.expertBuffers)
        self.descriptor = descriptor
        keepsFile = true
    }

    deinit { close(descriptor) }

    private struct ExpertPlaces { let gate, up, down: Matrix }
    private let expertPlaces: ExpertPlaces

    /// The header of the safetensors file.
    private struct File {
        let descriptor: Int32
        let size: Int
        let metadata: [String: String]
        private var tensors: [String: (dtype: String, shape: [Int], start: Int, end: Int)] = [:]

        init(descriptor: Int32) throws {
            self.descriptor = descriptor
            var info = stat()
            guard fstat(descriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG else {
                throw LoadError.unreadable("not a file")
            }
            size = Int(info.st_size)
            let length: [UInt64] = try Self.read(descriptor, at: 0, count: 1)
            guard length[0] > 0, length[0] <= 1 << 20, 8 + Int(length[0]) <= size else {
                throw LoadError.malformed("bad header length")
            }
            let start = 8 + Int(length[0])
            let header: [UInt8] = try Self.read(descriptor, at: 8, count: Int(length[0]))
            guard let json = try? JSONSerialization.jsonObject(with: Data(header)) as? [String: Any],
                  let metadata = json["__metadata__"] as? [String: String],
                  metadata["format"] == "tuff-deepseek-dspark" else {
                throw LoadError.malformed("not a tuff-deepseek-dspark file")
            }
            self.metadata = metadata
            for (name, value) in json where name != "__metadata__" {
                guard let object = value as? [String: Any], let dtype = object["dtype"] as? String,
                      let shape = object["shape"] as? [Int], let offsets = object["data_offsets"] as? [Int],
                      offsets.count == 2, offsets[0] >= 0, offsets[0] <= offsets[1], offsets[1] <= size - start else {
                    throw LoadError.malformed("tensor \(name)")
                }
                tensors[name] = (dtype, shape, start + offsets[0], start + offsets[1])
            }
        }

        /// Where a tensor starts in the file.
        func place(_ name: String, _ dtype: String, _ shape: [Int]) throws -> Int {
            let bytes = ["U8": 1, "BF16": 2, "U32": 4, "F32": 4][dtype]! * shape.reduce(1, *)
            guard let tensor = tensors[name], tensor.dtype == dtype, tensor.shape == shape,
                  tensor.end - tensor.start == bytes, tensor.start % 4 == 0 else {
                throw LoadError.shape(name)
            }
            return tensor.start
        }

        /// The whole pages that hold every tensor under `prefix`.
        func pages(prefix: String) throws -> Range<Int> {
            let members = tensors.filter { $0.key.hasPrefix(prefix) }.values
            guard let start = members.map(\.start).min(), let end = members.map(\.end).max() else {
                throw LoadError.shape(prefix)
            }
            let page = Int(getpagesize())
            return start / page * page..<(end + page - 1) / page * page
        }

        func read<Bits, Value>(_ offset: Int, count: Int, _ value: (Bits) -> Value) throws -> [Value] {
            try Self.read(descriptor, at: offset, count: count).map(value)
        }

        static func read<Bits>(_ descriptor: Int32, at offset: Int, count: Int) throws -> [Bits] {
            let bytes = count * MemoryLayout<Bits>.stride
            return try Array(unsafeUninitializedCapacity: count) { target, initialized in
                guard let base = target.baseAddress else {
                    if bytes == 0 { initialized = 0; return }
                    throw LoadError.unreadable("read of \(bytes) bytes failed")
                }
                let raw = UnsafeMutableRawPointer(base)
                var done = 0
                while done < bytes {
                    let read = pread(descriptor, raw + done, bytes - done, off_t(offset + done))
                    if read < 0, errno == EINTR { continue }
                    guard read > 0 else {
                        throw LoadError.unreadable("read of \(bytes) bytes failed")
                    }
                    done += read
                }
                initialized = count
            }
        }
    }

    /// Reads part of the file, several pieces at a time. Its last page may end
    /// past the end of the file.
    private static func read(_ descriptor: Int32, _ range: Range<Int>, into buffer: MTLBuffer) throws {
        let piece = 4 << 20
        nonisolated(unsafe) let target = buffer.contents()
        nonisolated(unsafe) var failed = false
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: (range.count + piece - 1) / piece) { index in
            let start = index * piece, count = min(piece, range.count - start)
            var done = 0
            while done < count {
                let bytes = pread(descriptor, target + start + done, count - done, off_t(range.lowerBound + start + done))
                if bytes < 0, errno == EINTR { continue }
                if bytes <= 0 {
                    // `File` has checked that every tensor is within the file.
                    let page = Int(getpagesize())
                    if bytes == 0, start + count == range.count, count - done < page { return }
                    lock.withLock { failed = true }
                    return
                }
                done += bytes
            }
        }
        if failed { throw LoadError.unreadable("a layer could not be read") }
    }

    /// The buffer that holds a layer. The GPU must be done with the one before.
    private func weights(_ layer: Int) throws -> MTLBuffer {
        if dense.count == layers.count { return dense[layer] }
        if loaded != layer {
            loaded = nil
            try Self.read(descriptor, layers[layer].file, into: dense[0])
            loaded = layer
        }
        return dense[0]
    }

    // MARK: The model's side

    /// Forgets the sequence.
    func reset() {
        for slot in tapPositions.indices { tapPositions[slot] = -1 }
        for slot in keyPositions.indices { keyPositions[slot] = -1 }
    }

    /// Keeps the input of `layer` if the drafter reads it. Rows that are later
    /// dropped need no undoing: their positions are written again before
    /// anything reads them.
    func tap(_ pass: InklingPass, layer: Int, stream: MTLBuffer, rows: Int, startPosition: Int) {
        guard let index = deepseek.draftTargetLayers.firstIndex(of: layer) else { return }
        let hidden = config.hiddenSize, capacity = tapPositions.count
        let skipped = max(0, rows - config.slidingWindow), first = startPosition + skipped
        kernels.threads(pass, "ds_mtp_tap",
                        [.buffer(stream, skipped * deepseek.streams * hidden * 4), .buffer(taps, index * hidden * 4),
                         .u32(hidden), .u32(deepseek.streams), .u32(deepseek.draftTargetLayers.count * hidden),
                         .u32(first % capacity), .u32(capacity)],
                        grid: (hidden, rows - skipped, 1))
        for position in first..<startPosition + rows { tapPositions[position % capacity] = position }
        for slot in keyPositions.indices where keyPositions[slot] >= startPosition { keyPositions[slot] = -1 }
    }

    // MARK: Drafting

    /// Up to `limit` tokens to follow `pending`, which stands at `position`.
    func draft(pending: Int32, position: Int, limit: Int, scratch: DeepSeekScratch) throws -> [Int32] {
        lastConfidence = []
        let limit = min(limit, deepseek.draftBlock)
        guard limit > 0 else { return [] }
        do {
            guard try run(pending: pending, position: position, scratch: scratch) else { return [] }
            return try choose(pending: pending, limit: limit, scratch: scratch)
        } catch {
            _ = try? settle()
            throw error
        }
    }

    private func commit(_ pass: InklingPass) {
        pass.endEncoding()
        pass.commandBuffer.commit()
        inFlight.append(pass.commandBuffer)
    }

    /// Waits for everything committed, then lets go of the experts it read.
    private func settle() throws {
        for commandBuffer in inFlight { commandBuffer.waitUntilCompleted() }
        let finished = inFlight
        inFlight.removeAll()
        if let experts { pool.finish(experts) }
        experts = nil
        for commandBuffer in finished { try checkCommandBufferError(commandBuffer) }
    }

    /// Leaves the block's streams and last coefficients in `scratch`. False if
    /// nothing is known of the tokens before it.
    private func run(pending: Int32, position: Int, scratch: DeepSeekScratch) throws -> Bool {
        let window = config.slidingWindow, block = deepseek.draftBlock, seen = window + block
        let first = max(0, position - window)
        let missing = (first..<position).filter {
            keyPositions[$0 % window] != $0 && tapPositions[$0 % tapPositions.count] == $0
        }
        for at in missing { keyPositions[at % window] = -1 }
        let known = Set(missing).union((first..<position).filter { keyPositions[$0 % window] == $0 })
        guard !known.isEmpty else { return false }

        let table = slots.contents().assumingMemoryBound(to: Int32.self)
        for row in 0..<block {
            for slot in 0..<window {
                let at = position - window + slot
                table[row * seen + slot] = known.contains(at) ? Int32(at % window) : -1
            }
            for slot in 0..<block { table[row * seen + window + slot] = Int32(window + slot) }
        }
        rope.fill(mainTable, positions: stride(from: first, to: position, by: 1))
        rope.fill(scratch.windowTable, positions: stride(from: position, to: position + block, by: 1))
        prepare(pending: pending, scratch: scratch)

        // Runs of rows that lie together in the ring, a few at a time.
        var runs: [Range<Int>] = []
        for at in missing {
            if let last = runs.last, last.upperBound == at, last.count < DeepSeekScratch.checkedRows,
               at % tapPositions.count != 0 {
                runs[runs.count - 1] = last.lowerBound..<at + 1
            } else {
                runs.append(at..<at + 1)
            }
        }
        for index in layers.indices {
            try Task.checkCancellation()
            if dense.count == 1 { try settle() }
            let layer = Encoder(head: self, views: layers[index], weights: try weights(index),
                                pass: try InklingPass(context.queue), scratch: scratch)
            for run in runs {
                if index == 0 { layer.mainRows(run, first: first) }
                layer.mainKeys(run, first: first, into: keys[index])
            }
            layer.attention(keys: keys[index])
            layer.route()
            commit(layer.pass)
            try settle()
            try self.feedForward(index, layer: layer)
        }
        for at in missing { keyPositions[at % window] = at }
        return true
    }

    /// The block's embeddings, and coefficients that read stream 0 alone.
    private func prepare(pending: Int32, scratch: DeepSeekScratch) {
        let hidden = config.hiddenSize, streams = deepseek.streams, width = streams * (streams + 2)
        let table = (embedding.buffer.contents() + Int(embedding.offset)).assumingMemoryBound(to: UInt16.self)
        let target = scratch.stream.contents().assumingMemoryBound(to: Float.self)
        let coefficients = scratch.mlpMix.contents().assumingMemoryBound(to: Float.self)
        coefficients.update(repeating: 0, count: deepseek.draftBlock * width)
        for row in 0..<deepseek.draftBlock {
            let source = table + (row == 0 ? Int(pending) : deepseek.draftNoiseToken) * hidden
            let start = target + row * streams * hidden
            for index in 0..<hidden { start[index] = Float(bitPattern: UInt32(source[index]) << 16) }
            for copy in 1..<streams { (start + copy * hidden).update(from: start, count: hidden) }
            coefficients[row * width] = 1
        }
    }

    private func feedForward(_ index: Int, layer: Encoder) throws {
        layer.pass = try InklingPass(context.queue)
        layer.sharedExpert()
        commit(layer.pass)

        let scores = layer.scratch.routerScores.contents().assumingMemoryBound(to: Float.self)
        var byExpert: [Int: [(row: Int, weight: Float)]] = [:]
        for row in 0..<deepseek.draftBlock {
            for (expert, weight) in choices(scores + row * deepseek.draftExperts, bias: layers[index].routerBias) {
                byExpert[expert, default: []].append((row, weight))
            }
        }
        let rows = layer.scratch.pairRow.contents().assumingMemoryBound(to: UInt32.self)
        let weights = layer.scratch.pairWeight.contents().assumingMemoryBound(to: Float.self)
        let wanted = byExpert.keys.sorted()
        var pairs: [Range<Int>] = []
        for expert in wanted {
            let start = pairs.last?.upperBound ?? 0
            for (offset, pair) in byExpert[expert]!.enumerated() {
                rows[start + offset] = UInt32(pair.row)
                weights[start + offset] = pair.weight
            }
            pairs.append(start..<start + byExpert[expert]!.count)
        }
        let reading = try pool.start(layer: index, experts: wanted, anyOrder: false)
        experts = reading
        var done = 0
        while done < wanted.count {
            layer.pass = try InklingPass(context.queue)
            let arrived = try pool.next(reading, limit: Self.expertBuffers / 2, anyOrder: false)
            for item in arrived { layer.expert(item.buffer, expertPlaces, pairs: pairs[item.index]) }
            let indices = arrived.map(\.index)
            layer.pass.commandBuffer.addCompletedHandler { [pool] _ in pool.release(reading, indices) }
            done += arrived.count
            if done == wanted.count { layer.expand(layer.scratch.mlpMix) }
            commit(layer.pass)
        }
    }

    /// The routed experts of one row and their weights. The bias only affects
    /// which are chosen.
    private func choices(_ logits: UnsafePointer<Float>, bias: [Float]) -> [(expert: Int, weight: Float)] {
        let scores = bias.indices.map { ($0, log1pf(expf(min(logits[$0], 80))).squareRoot()) }
        let best = scores.sorted { $0.1 + bias[$0.0] > $1.1 + bias[$1.0] }.prefix(deepseek.draftTopK)
        let total = best.reduce(Float(0)) { $0 + $1.1 } + 1e-20
        return best.map { ($0.0, $0.1 / total * Float(deepseek.routedScale)) }
    }

    /// Reads tokens off the finished block, one after the other.
    private func choose(pending: Int32, limit: Int, scratch: DeepSeekScratch) throws -> [Int32] {
        let last = Encoder(head: self, views: layers[layers.count - 1], weights: try weights(layers.count - 1),
                           pass: try InklingPass(context.queue), scratch: scratch)
        last.collapse(scratch.mlpMix)
        last.norm(scratch.input, finalNorm, into: scratch.normed, width: config.hiddenSize, rows: limit)
        commit(last.pass)
        try settle()

        let vocab = config.vocabSize
        let all = logits.contents().assumingMemoryBound(to: Float.self)
        let biases = bias.contents().assumingMemoryBound(to: Float.self)
        var drafts: [Int32] = []
        while drafts.count < limit {
            try loadMarkovRow(drafts.last ?? pending)
            let confidence = confidence(scratch.input, row: drafts.count)
            lastConfidence.append(confidence)
            guard confidence >= leastConfidence else { break }
            last.pass = try InklingPass(context.queue)
            if drafts.isEmpty {
                last.block(.buffer(head.buffer, Int(head.offset)), input: scratch.normed, output: logits,
                           outputs: vocab, columns: config.hiddenSize, rows: limit)
            }
            last.block(last.at(markovHead), input: markovRow, output: bias, outputs: vocab,
                       columns: deepseek.draftMarkovRank, rows: 1)
            commit(last.pass)
            try settle()
            vDSP_vadd(all + drafts.count * vocab, 1, biases, 1, biases, 1, vDSP_Length(vocab))
            var best: Float = 0, token: vDSP_Length = 0
            vDSP_maxvi(biases, 1, &best, &token, vDSP_Length(vocab))
            guard best.isFinite else { break }
            drafts.append(Int32(token))
        }
        return drafts
    }

    private func loadMarkovRow(_ token: Int32) throws {
        let rank = deepseek.draftMarkovRank
        let row: [UInt16] = try File.read(descriptor, at: markovEmbedding + Int(token) * rank * 2, count: rank)
        let target = markovRow.contents().assumingMemoryBound(to: Float.self)
        for index in 0..<rank { target[index] = Float(bitPattern: UInt32(row[index]) << 16) }
    }

    /// How likely the draft of `row` is to be right, given the token before it.
    private func confidence(_ block: MTLBuffer, row: Int) -> Float {
        let hidden = config.hiddenSize
        var state: Float = 0, token: Float = 0
        confidenceWeights.withUnsafeBufferPointer { weights in
            vDSP_dotpr(block.contents().assumingMemoryBound(to: Float.self) + row * hidden, 1,
                       weights.baseAddress!, 1, &state, vDSP_Length(hidden))
            vDSP_dotpr(markovRow.contents().assumingMemoryBound(to: Float.self), 1,
                       weights.baseAddress! + hidden, 1, &token, vDSP_Length(deepseek.draftMarkovRank))
        }
        return 1 / (1 + expf(-(state + token)))
    }

    // MARK: Encoding

    /// The kernels of one layer over the rows of a block, with the arithmetic
    /// of `DeepSeekForwardRunner`'s window layers.
    private final class Encoder {
        let head: DeepSeekMTPHead
        let views: Layer
        let weights: MTLBuffer
        let scratch: DeepSeekScratch
        var pass: InklingPass
        private var kernels: DeepSeekKernels { head.kernels }
        private var config: ArchConfig { head.config }
        private var deepseek: DeepSeekConfig { head.deepseek }
        private var hidden: Int { head.config.hiddenSize }
        private var rows: Int { head.deepseek.draftBlock }

        init(head: DeepSeekMTPHead, views: Layer, weights: MTLBuffer, pass: InklingPass, scratch: DeepSeekScratch) {
            self.head = head
            self.views = views
            self.weights = weights
            self.pass = pass
            self.scratch = scratch
        }

        func at(_ place: Int) -> InklingArgument { .buffer(weights, place) }

        /// `outputs` outputs a row, `group` of them to each run of `columns` inputs.
        private func product(_ matrix: Matrix, _ input: MTLBuffer, into output: MTLBuffer, offset: Int = 0,
                             outputs: Int, columns: Int, group: Int? = nil, rows: Int) {
            kernels.groups(pass, "ds_mxfp8_gemv",
                           [at(matrix.codes), at(matrix.scales), .buffer(input), .buffer(output, offset),
                            .u32(columns), .u32(outputs), .u32(group ?? outputs)],
                           grid: (DeepSeekKernels.productGroups(outputs), rows), threads: 32)
        }

        func block(_ weights: InklingArgument, input: MTLBuffer, output: MTLBuffer, outputs: Int, columns: Int,
                   rows: Int) {
            kernels.groups(pass, "ds_bf16_block",
                           [weights, .buffer(input), .buffer(output), .u32(columns), .u32(outputs), .u32(rows)],
                           grid: ((outputs + 3) / 4, (rows + 7) / 8), threads: 32)
        }

        private func round(_ input: MTLBuffer, offset: Int = 0, into output: (MTLBuffer, Int)? = nil, width: Int, rows: Int) {
            let output = output ?? (input, offset)
            kernels.groups(pass, "ds_act_quant",
                           [.buffer(input, offset), .buffer(output.0, output.1), .u32(width), .u32(0)],
                           grid: (width / 32, rows), threads: 32)
        }

        func norm(_ input: MTLBuffer, offset: Int = 0, _ weight: Int, into output: MTLBuffer? = nil, width: Int, rows: Int) {
            kernels.groups(pass, "ds_rms_norm",
                           [.buffer(input, offset), at(weight), .buffer(output ?? input, output == nil ? offset : 0),
                            .u32(width), .f32(Float(deepseek.normEpsilon))], grid: (rows, 1), threads: 256)
        }

        private func rotate(_ values: MTLBuffer, table: MTLBuffer, offset: Int = 0, heads: Int, rows: Int,
                            inverse: Bool = false) {
            kernels.threads(pass, "ds_rope",
                            [.buffer(values), .buffer(table, offset), .u32(heads), .u32(config.headDim),
                             .u32(deepseek.ropeHeadDim), .u32(inverse ? 1 : 0)],
                            grid: (deepseek.ropeHeadDim / 2, heads, rows))
        }

        private func store(into cache: MTLBuffer, first: Int, capacity: Int, rows: Int) {
            kernels.threads(pass, "ds_store_half",
                            [.buffer(scratch.keyValue), .buffer(cache), .u32(config.headDim), .u32(first), .u32(capacity)],
                            grid: (config.headDim, rows, 1))
        }

        private func mix(_ mixer: Mixer, into coefficients: MTLBuffer) {
            let streams = deepseek.streams, outputs = streams * (streams + 2)
            kernels.groups(pass, "ds_hc_project",
                           [.buffer(scratch.stream), at(mixer.projection), .buffer(scratch.mixes),
                            .u32(streams * hidden), .u32(outputs)], grid: (outputs + 1, rows), threads: 32)
            kernels.threads(pass, "ds_hc_split",
                            [.buffer(scratch.mixes), at(mixer.scale), at(mixer.base), .buffer(coefficients), .u32(streams),
                             .u32(deepseek.sinkhornIterations), .f32(Float(deepseek.hyperEpsilon)),
                             .f32(Float(deepseek.normEpsilon))], grid: (rows, 1, 1))
        }

        func collapse(_ coefficients: MTLBuffer) {
            kernels.threads(pass, "ds_hc_pre",
                            [.buffer(scratch.stream), .buffer(coefficients), .buffer(scratch.input), .u32(hidden),
                             .u32(deepseek.streams)], grid: (hidden, rows, 1))
        }

        func expand(_ coefficients: MTLBuffer) {
            kernels.threads(pass, "ds_hc_post",
                            [.buffer(scratch.stream), .buffer(coefficients), .buffer(scratch.output), .u32(hidden),
                             .u32(deepseek.streams)], grid: (hidden, rows, 1))
        }

        /// What every layer reads of the model at these positions.
        func mainRows(_ run: Range<Int>, first: Int) {
            let width = deepseek.draftTargetLayers.count * hidden, offset = (run.lowerBound - first) * hidden * 4
            round(head.taps, offset: run.lowerBound % head.tapPositions.count * width * 4, into: (head.mainInput, 0),
                  width: width, rows: run.count)
            product(head.mainProjection, head.mainInput, into: head.mainRows, offset: offset,
                    outputs: hidden, columns: width, rows: run.count)
            norm(head.mainRows, offset: offset, head.mainNorm, width: hidden, rows: run.count)
            round(head.mainRows, offset: offset, width: hidden, rows: run.count)
        }

        func mainKeys(_ run: Range<Int>, first: Int, into cache: MTLBuffer) {
            let offset = run.lowerBound - first
            kernels.groups(pass, "ds_mxfp8_gemv",
                           [at(views.keyValue.codes), at(views.keyValue.scales), .buffer(head.mainRows, offset * hidden * 4),
                            .buffer(scratch.keyValue), .u32(hidden), .u32(config.headDim), .u32(config.headDim)],
                           grid: (DeepSeekKernels.productGroups(config.headDim), run.count), threads: 32)
            finishKeys(table: head.mainTable, offset: offset * deepseek.ropeHeadDim * 4, rows: run.count)
            store(into: cache, first: run.lowerBound % config.slidingWindow, capacity: config.slidingWindow, rows: run.count)
        }

        private func finishKeys(table: MTLBuffer, offset: Int, rows: Int) {
            norm(scratch.keyValue, views.keyValueNorm, width: config.headDim, rows: rows)
            rotate(scratch.keyValue, table: table, offset: offset, heads: 1, rows: rows)
            round(scratch.keyValue, width: config.headDim, rows: rows)
        }

        func attention(keys: MTLBuffer) {
            let headDim = config.headDim, heads = config.numHeads, wide = heads * headDim
            let rank = deepseek.queryRank, low = deepseek.outputGroups * deepseek.outputRank
            let window = config.slidingWindow, seen = window + rows
            mix(views.attentionMixer, into: scratch.attentionMix)
            collapse(scratch.mlpMix)
            norm(scratch.input, views.attentionNorm, into: scratch.normed, width: hidden, rows: rows)
            round(scratch.normed, into: (scratch.rounded, 0), width: hidden, rows: rows)
            product(views.keyValue, scratch.rounded, into: scratch.keyValue, outputs: headDim, columns: hidden, rows: rows)
            finishKeys(table: scratch.windowTable, offset: 0, rows: rows)
            store(into: head.blockKeys, first: 0, capacity: rows, rows: rows)

            product(views.queryDown, scratch.rounded, into: scratch.queryLow, outputs: rank, columns: hidden, rows: rows)
            norm(scratch.queryLow, views.queryNorm, width: rank, rows: rows)
            round(scratch.queryLow, width: rank, rows: rows)
            product(views.queryUp, scratch.queryLow, into: scratch.query, outputs: wide, columns: rank, rows: rows)
            rotate(scratch.query, table: scratch.windowTable, heads: heads, rows: rows)
            kernels.threads(pass, "ds_attention_scores",
                            [.buffer(scratch.query), .buffer(keys), .buffer(head.blockKeys), .buffer(head.slots),
                             .buffer(head.scores), .u32(headDim), .u32(heads), .u32(seen), .u32(window),
                             .f32(Float(config.attentionScale))], grid: (seen, heads, rows))
            kernels.groups(pass, "ds_attention_mix",
                           [.buffer(head.scores), .buffer(keys), .buffer(head.blockKeys), .buffer(head.slots),
                            at(views.sinks), .buffer(scratch.attended), .u32(headDim), .u32(heads), .u32(seen), .u32(window)],
                           grid: (heads, rows), threads: 256)
            rotate(scratch.attended, table: scratch.windowTable, heads: heads, rows: rows, inverse: true)
            round(scratch.attended, width: wide, rows: rows)
            product(views.outputDown, scratch.attended, into: scratch.outputLow, outputs: low,
                    columns: wide / deepseek.outputGroups, group: deepseek.outputRank, rows: rows)
            round(scratch.outputLow, width: low, rows: rows)
            product(views.outputUp, scratch.outputLow, into: scratch.output, outputs: hidden, columns: low, rows: rows)
            expand(scratch.attentionMix)
        }

        /// Leaves the feed-forward block's input in `normed` and its router's scores.
        func route() {
            mix(views.mlpMixer, into: scratch.mlpMix)
            collapse(scratch.attentionMix)
            norm(scratch.input, views.mlpNorm, into: scratch.normed, width: hidden, rows: rows)
            block(at(views.router), input: scratch.normed, output: scratch.routerScores,
                  outputs: deepseek.draftExperts, columns: hidden, rows: rows)
            round(scratch.normed, width: hidden, rows: rows)
        }

        private func activate(weights: InklingArgument?, rows: Int) {
            let width = config.moeIntermediateSize
            kernels.threads(pass, "ds_expert_activation",
                            [.buffer(scratch.gate), .buffer(scratch.up), weights ?? .buffer(scratch.pairWeight),
                             .buffer(scratch.activation), .u32(width), .f32(Float(config.swigluLimit)),
                             .u32(weights == nil ? 0 : 1)], grid: (width, rows, 1))
            round(scratch.activation, width: width, rows: rows)
        }

        func sharedExpert() {
            let width = config.moeIntermediateSize
            product(views.sharedGate, scratch.normed, into: scratch.gate, outputs: width, columns: hidden, rows: rows)
            product(views.sharedUp, scratch.normed, into: scratch.up, outputs: width, columns: hidden, rows: rows)
            activate(weights: nil, rows: rows)
            product(views.sharedDown, scratch.activation, into: scratch.output, outputs: hidden, columns: width, rows: rows)
        }

        /// Adds one routed expert's output to the rows that chose it.
        func expert(_ blob: MTLBuffer, _ places: ExpertPlaces, pairs: Range<Int>) {
            let width = config.moeIntermediateSize, index = InklingArgument.buffer(scratch.pairRow, pairs.lowerBound * 4)
            func product(_ matrix: Matrix, _ input: MTLBuffer, into output: MTLBuffer, outputs: Int, columns: Int) {
                kernels.groups(pass, "ds_mxfp4_gemv",
                               [.buffer(blob, matrix.codes), .buffer(blob, matrix.scales), .buffer(input), .buffer(output),
                                .u32(columns), .u32(outputs)],
                               grid: (DeepSeekKernels.productGroups(outputs), pairs.count), threads: 32)
            }
            kernels.threads(pass, "ds_gather_rows",
                            [.buffer(scratch.normed), index, .buffer(scratch.gathered), .u32(hidden)],
                            grid: (hidden, pairs.count, 1))
            product(places.gate, scratch.gathered, into: scratch.gate, outputs: width, columns: hidden)
            product(places.up, scratch.gathered, into: scratch.up, outputs: width, columns: hidden)
            activate(weights: .buffer(scratch.pairWeight, pairs.lowerBound * 4), rows: pairs.count)
            product(places.down, scratch.activation, into: scratch.down, outputs: hidden, columns: width)
            kernels.threads(pass, "ds_scatter_add", [.buffer(scratch.down), index, .buffer(scratch.output), .u32(hidden)],
                            grid: (hidden, pairs.count, 1))
        }
    }
}
