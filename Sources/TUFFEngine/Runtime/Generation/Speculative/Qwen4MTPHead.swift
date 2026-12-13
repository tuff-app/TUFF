import Foundation
import Metal

/// Qwen 4 35B-A3B's multi-token prediction head, as
/// `Scripts/convert_qwen4_mtp.py` writes it: one full Qwen 4 decoder layer
/// (hyper-connections, gated attention, 256-expert MoE with a gated shared
/// expert), the two input projections that build its residual streams, and
/// its own hyper-connection mixer. It borrows the target's embedding table and
/// LM head.
///
/// Projections and hyper-connection matrices are MLX 4-bit affine, the router
/// and the shared-expert gate 8-bit, norms BF16 centered at zero, all in the
/// forms the model's own layers use, so the runner's kernels read them as
/// they are. Everything but the experts is copied into one buffer. The
/// experts stay in the file and are read into a few slots as the router
/// picks them.
///
/// The head only proposes tokens; the target checks every one.
final class Qwen4MTPHeadWeights {
    struct Linear {
        let view: TensorView
    }

    /// One hyper-connection read: the grouped norm, the low-rank down and up
    /// projections, and the injection gate (absent for the final mixer).
    struct HyperConnectionRead {
        let norm: TensorView
        let down: TensorView
        let up: TensorView
        let inject: TensorView?
    }

    let buffer: MTLBuffer
    let embeddingNorm: TensorView
    let hiddenNorm: TensorView
    let embeddingProjection: Linear
    let hiddenProjection: Linear
    let attentionRead: HyperConnectionRead
    let feedForwardRead: HyperConnectionRead
    let mixer: HyperConnectionRead
    let q: Linear
    let k: Linear
    let v: Linear
    let o: Linear
    let qNorm: TensorView
    let kNorm: TensorView
    let router: Linear
    let sharedGate: Linear
    let sharedUp: Linear
    let sharedDown: Linear
    let sharedScalarGate: Linear
    let experts: Qwen4MTPExpertStore

    struct Shape: Equatable {
        let hidden: Int
        let heads: Int
        let kvHeads: Int
        let headDim: Int
        let streams: Int
        let lowRank: Int
        let experts: Int
        let topK: Int
        let expertIntermediate: Int
        let sharedIntermediate: Int
        let groupSize: Int
    }

    private struct Entry {
        let dtype: String
        let shape: [Int]
        let start: Int
        let end: Int
    }

    init(url: URL, device: MTLDevice, shape s: Shape, expertSlots: Int) throws {
        typealias LoadError = QwenMTPHeadWeights.LoadError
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
        guard metadata["format"] == "tuff-qwen4-mtp" else {
            throw LoadError.malformed("not a tuff-qwen4-mtp file")
        }
        let expected: [(String, Int)] = [
            ("hidden_size", s.hidden), ("num_attention_heads", s.heads),
            ("num_key_value_heads", s.kvHeads), ("head_dim", s.headDim),
            ("hc_count", s.streams), ("hc_lowrank", s.lowRank), ("num_experts", s.experts),
            ("num_experts_per_tok", s.topK), ("moe_intermediate_size", s.expertIntermediate),
            ("group_size", s.groupSize),
        ]
        for (key, value) in expected where metadata[key].flatMap(Int.init) != value {
            throw LoadError.shape("\(key) is \(metadata[key] ?? "missing"), the model has \(value)")
        }

        let d = s.hidden
        let stacked = s.streams * d
        let qDim = s.heads * s.headDim
        let kvDim = s.kvHeads * s.headDim
        // Name, rows, columns, bits.
        var linears: [(String, Int, Int, Int)] = [
            ("mtp.fc_embedding", d, d, 4),
            ("mtp.fc_hidden", d, d, 4),
            ("mtp.layers.0.self_attn.q_proj", 2 * qDim, d, 4),
            ("mtp.layers.0.self_attn.k_proj", kvDim, d, 4),
            ("mtp.layers.0.self_attn.v_proj", kvDim, d, 4),
            ("mtp.layers.0.self_attn.o_proj", d, qDim, 4),
            ("mtp.layers.0.mlp.gate", s.experts, d, 8),
            ("mtp.layers.0.mlp.shared_expert.gate_proj", s.sharedIntermediate, d, 4),
            ("mtp.layers.0.mlp.shared_expert.up_proj", s.sharedIntermediate, d, 4),
            ("mtp.layers.0.mlp.shared_expert.down_proj", d, s.sharedIntermediate, 4),
            ("mtp.layers.0.mlp.shared_expert_gate", 1, d, 8),
        ]
        var norms: [(String, Int)] = [
            ("mtp.pre_fc_norm_embedding", d), ("mtp.pre_fc_norm_hidden", stacked),
            ("mtp.layers.0.self_attn.q_norm", s.headDim), ("mtp.layers.0.self_attn.k_norm", s.headDim),
        ]
        for prefix in ["mtp.layers.0.attn_hyper_connection", "mtp.layers.0.mlp_hyper_connection",
                       "mtp.hyper_connection_mixer"] {
            linears.append((prefix + ".input_mix_weight_down", s.lowRank, stacked, 4))
            linears.append((prefix + ".input_mix_weight_up", stacked, s.lowRank, 4))
            if !prefix.hasSuffix("mixer") {
                linears.append((prefix + ".block_inject_weight", s.streams, stacked, 4))
            }
            norms.append((prefix + ".hc_norm", stacked))
        }

        func aligned(_ value: Int) -> Int { (value + 255) / 256 * 256 }
        var cursor = 0
        var placed: [String: (weight: Int, scales: Int, biases: Int, rows: Int, columns: Int, bits: Int)] = [:]
        for (name, rows, columns, bits) in linears {
            let group = s.groupSize
            guard columns % group == 0 else { throw LoadError.shape("\(name) width") }
            let weightBytes = rows * columns * bits / 8
            guard let weight = entries[name + ".weight"], weight.dtype == "U32",
                  weight.shape == [rows, columns * bits / 32],
                  weight.end - weight.start == weightBytes else {
                throw LoadError.shape("\(name).weight")
            }
            for part in ["scales", "biases"] {
                guard let entry = entries["\(name).\(part)"], entry.dtype == "BF16",
                      entry.shape == [rows, columns / group],
                      entry.end - entry.start == rows * columns / group * 2 else {
                    throw LoadError.shape("\(name).\(part)")
                }
            }
            let weightOffset = cursor
            cursor = aligned(cursor + weightBytes)
            let scalesOffset = cursor
            cursor = aligned(cursor + rows * columns / group * 2)
            let biasesOffset = cursor
            cursor = aligned(cursor + rows * columns / group * 2)
            placed[name] = (weightOffset, scalesOffset, biasesOffset, rows, columns, bits)
        }
        var normOffsets: [String: Int] = [:]
        for (name, width) in norms {
            guard let entry = entries[name + ".weight"], entry.dtype == "BF16", entry.shape == [width],
                  entry.end - entry.start == width * 2 else {
                throw LoadError.shape("\(name).weight")
            }
            normOffsets[name] = cursor
            cursor = aligned(cursor + width * 2)
        }

        guard let buffer = device.makeBuffer(length: max(cursor, 256), options: .storageModeShared) else {
            throw LoadError.unreadable("could not allocate \(cursor) bytes")
        }
        buffer.label = "Qwen 4 MTP head"
        let base = buffer.contents()
        data.withUnsafeBytes { raw in
            let source = raw.baseAddress!
            for (name, _, _, _) in linears {
                let place = placed[name]!
                for (part, offset) in [("weight", place.weight), ("scales", place.scales), ("biases", place.biases)] {
                    let entry = entries["\(name).\(part)"]!
                    memcpy(base + offset, source + entry.start, entry.end - entry.start)
                }
            }
            for (name, _) in norms {
                let entry = entries[name + ".weight"]!
                memcpy(base + normOffsets[name]!, source + entry.start, entry.end - entry.start)
            }
        }
        self.buffer = buffer

        func linear(_ name: String) -> Linear {
            let p = placed[name]!
            let scaleBytes = UInt64(p.rows * p.columns / s.groupSize * 2)
            return Linear(view: TensorView(
                buffer: buffer, offset: UInt64(p.weight), length: UInt64(p.rows * p.columns * p.bits / 8),
                scaleOffset: UInt64(p.scales), scaleLength: scaleBytes,
                biasOffset: UInt64(p.biases), biasLength: scaleBytes,
                shape: (UInt32(p.rows), UInt32(p.columns), 0, 0), dtype: 0, name: name))
        }
        func norm(_ name: String) -> TensorView {
            let width = norms.first { $0.0 == name }!.1
            return TensorView(buffer: buffer, offset: UInt64(normOffsets[name]!), length: UInt64(width * 2),
                              scaleOffset: 0, scaleLength: 0, biasOffset: 0, biasLength: 0,
                              shape: (UInt32(width), 0, 0, 0), dtype: 1, name: name)
        }
        func read(_ prefix: String) -> HyperConnectionRead {
            HyperConnectionRead(norm: norm(prefix + ".hc_norm"),
                                down: linear(prefix + ".input_mix_weight_down").view,
                                up: linear(prefix + ".input_mix_weight_up").view,
                                inject: placed[prefix + ".block_inject_weight"] == nil
                                    ? nil : linear(prefix + ".block_inject_weight").view)
        }
        embeddingNorm = norm("mtp.pre_fc_norm_embedding")
        hiddenNorm = norm("mtp.pre_fc_norm_hidden")
        embeddingProjection = linear("mtp.fc_embedding")
        hiddenProjection = linear("mtp.fc_hidden")
        attentionRead = read("mtp.layers.0.attn_hyper_connection")
        feedForwardRead = read("mtp.layers.0.mlp_hyper_connection")
        mixer = read("mtp.hyper_connection_mixer")
        q = linear("mtp.layers.0.self_attn.q_proj")
        k = linear("mtp.layers.0.self_attn.k_proj")
        v = linear("mtp.layers.0.self_attn.v_proj")
        o = linear("mtp.layers.0.self_attn.o_proj")
        qNorm = norm("mtp.layers.0.self_attn.q_norm")
        kNorm = norm("mtp.layers.0.self_attn.k_norm")
        router = linear("mtp.layers.0.mlp.gate")
        sharedGate = linear("mtp.layers.0.mlp.shared_expert.gate_proj")
        sharedUp = linear("mtp.layers.0.mlp.shared_expert.up_proj")
        sharedDown = linear("mtp.layers.0.mlp.shared_expert.down_proj")
        sharedScalarGate = linear("mtp.layers.0.mlp.shared_expert_gate")

        guard let packed = entries["mtp.layers.0.mlp.experts.packed"], packed.dtype == "U8",
              packed.shape.count == 2, packed.shape[0] == s.experts,
              let stride = metadata["expert_stride"].flatMap(Int.init), packed.shape[1] == stride,
              packed.end - packed.start == s.experts * stride else {
            throw LoadError.shape("mtp.layers.0.mlp.experts.packed")
        }
        experts = try Qwen4MTPExpertStore(url: url, device: device, firstExpert: packed.start,
                                          stride: stride, count: s.experts, slots: expertSlots)
    }
}

/// The head's routed experts, read from its file into a few resident slots.
/// The file's expert block is not page aligned, so the experts cannot be
/// bound in place the way the model's mapped experts are. Slots are reused
/// least recently used first. Callers bind at most `slotCount` experts at a
/// time and must not bind again while a command buffer still reads the last
/// binding.
final class Qwen4MTPExpertStore {
    let stride: Int
    let slotCount: Int
    private let fd: Int32
    private let firstExpert: Int
    private let count: Int
    private let slots: [MTLBuffer]
    private var expertInSlot: [Int]
    private var slotOfExpert: [Int: Int] = [:]
    private var lastUse: [UInt64]
    private var clock: UInt64 = 0
    private(set) var reads = 0
    private(set) var hits = 0
    var bindNanos: UInt64 = 0

    init(url: URL, device: MTLDevice, firstExpert: Int, stride: Int, count: Int, slots: Int) throws {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw QwenMTPHeadWeights.LoadError.unreadable("\(url.lastPathComponent): errno \(errno)")
        }
        var made: [MTLBuffer] = []
        for index in 0..<slots {
            guard let buffer = device.makeBuffer(length: stride, options: .storageModeShared) else {
                close(fd)
                throw QwenMTPHeadWeights.LoadError.unreadable("could not allocate expert slot \(index)")
            }
            buffer.label = "Qwen 4 MTP expert slot \(index)"
            made.append(buffer)
        }
        self.fd = fd
        self.firstExpert = firstExpert
        self.stride = stride
        self.count = count
        self.slotCount = slots
        self.slots = made
        expertInSlot = Array(repeating: -1, count: slots)
        lastUse = Array(repeating: 0, count: slots)
    }

    deinit { close(fd) }

    /// Views of `experts` (distinct, at most `slotCount`), reading the ones
    /// not already in a slot.
    func bind(_ experts: [Int]) throws -> [TensorView] {
        precondition(experts.count <= slotCount && Set(experts).count == experts.count)
        let bindStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        defer { bindNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - bindStart }
        clock &+= 1
        let wanted = Set(experts)
        var misses: [(expert: Int, slot: Int)] = []
        for expert in experts {
            guard expert >= 0, expert < count else {
                throw QwenMTPHeadWeights.LoadError.malformed("expert \(expert) out of range")
            }
            if let slot = slotOfExpert[expert] {
                lastUse[slot] = clock
                hits += 1
                continue
            }
            // The least recently used slot that this binding does not need.
            let slot = (0..<slotCount)
                .filter { expertInSlot[$0] < 0 || !wanted.contains(expertInSlot[$0]) }
                .min { lastUse[$0] < lastUse[$1] }!
            if expertInSlot[slot] >= 0 { slotOfExpert[expertInSlot[slot]] = nil }
            expertInSlot[slot] = expert
            slotOfExpert[expert] = slot
            lastUse[slot] = clock
            misses.append((expert, slot))
        }
        if !misses.isEmpty {
            reads += misses.count
            struct ReadTarget: @unchecked Sendable {
                let pointer: UnsafeMutableRawPointer
                let offset: Int
            }
            let fd = self.fd, stride = self.stride, first = self.firstExpert
            let targets = misses.map { ReadTarget(pointer: slots[$0.slot].contents(), offset: first + $0.expert * stride) }
            nonisolated(unsafe) var failed = false
            let lock = NSLock()
            DispatchQueue.concurrentPerform(iterations: targets.count) { index in
                let target = targets[index]
                let pointer = target.pointer
                let offset = target.offset
                var done = 0
                while done < stride {
                    let got = pread(fd, pointer + done, stride - done, off_t(offset + done))
                    if got <= 0 { lock.lock(); failed = true; lock.unlock(); return }
                    done += got
                }
            }
            if failed {
                for (expert, slot) in misses {
                    slotOfExpert[expert] = nil
                    expertInSlot[slot] = -1
                }
                throw QwenMTPHeadWeights.LoadError.unreadable("expert read failed")
            }
        }
        return experts.map { expert in
            TensorView(buffer: slots[slotOfExpert[expert]!], offset: 0, length: UInt64(stride),
                       scaleOffset: 0, scaleLength: 0, biasOffset: 0, biasLength: 0,
                       shape: (UInt32(stride), 0, 0, 0), dtype: 0, name: "mtp.expert\(expert)")
        }
    }
}

/// The head's state between drafts: its KV cache over a window of recent
/// positions and the streams a chained step reads.
final class Qwen4MTPDrafter {
    static let maximumRows = 8
    static let maximumDrafts = 8
    static let window = 2048

    let weights: Qwen4MTPHeadWeights
    let keys: MTLBuffer
    let values: MTLBuffer
    /// The target's last-layer streams for the catch-up rows, filled by the
    /// runner from its tap.
    let targetStreams: MTLBuffer
    /// The head's own post-layer streams of its last row, the next chained
    /// step's input.
    let chainStreams: MTLBuffer
    let tokens: MTLBuffer
    let drafted: MTLBuffer
    let embedded: MTLBuffer
    let embeddingNormed: MTLBuffer
    let embeddingProjected: MTLBuffer
    let streamsNormed: MTLBuffer
    /// Zero injection gates: `2 * sigmoid(0)` is exactly 1, so an injection
    /// through them adds a row to every stream unscaled.
    let unitGates: MTLBuffer
    let scratch: HyperConnectionVerifyScratch
    /// Position held by KV slot 0.
    private(set) var base = 0
    /// Positions below this hold entries made from committed inputs.
    private(set) var validEnd: Int?

    init(device: MTLDevice, config cfg: ArchConfig, weights: Qwen4MTPHeadWeights) throws {
        self.weights = weights
        func make(_ bytes: Int, _ label: String, shared: Bool = false) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: max(bytes, 16),
                                                 options: shared ? .storageModeShared : .storageModePrivate) else {
                throw QwenMTPHeadWeights.LoadError.unreadable("could not allocate \(label)")
            }
            buffer.label = "Qwen 4 MTP " + label
            return buffer
        }
        let rows = Self.maximumRows
        let half = MemoryLayout<Float16>.stride
        let d = cfg.hiddenSize
        let streams = cfg.hyperConnection.streamCount
        let kvDim = cfg.numFullKVHeads * cfg.fullHeadDim
        keys = try make(Self.window * kvDim * half, "keys")
        values = try make(Self.window * kvDim * half, "values")
        targetStreams = try make(rows * streams * d * half, "target streams")
        chainStreams = try make(streams * d * half, "chain streams")
        tokens = try make(rows * 4, "tokens", shared: true)
        drafted = try make(Self.maximumDrafts * 4, "drafted", shared: true)
        embedded = try make(rows * d * half, "embedded")
        embeddingNormed = try make(rows * d * half, "embedding normed")
        embeddingProjected = try make(rows * d * half, "embedding projected")
        streamsNormed = try make(rows * streams * d * half, "streams normed")
        unitGates = try make(rows * streams * half, "unit gates", shared: true)
        memset(unitGates.contents(), 0, unitGates.length)
        scratch = try HyperConnectionVerifyScratch(device: device, config: cfg, rows: rows, historyBytes: 0)
    }

    func reset() {
        validEnd = nil
        base = 0
    }

    /// Forgets entries at and after `position`, for a target that rewound.
    func invalidate(from position: Int) {
        if let end = validEnd, end > position { validEnd = position }
    }

    /// Picks the KV window for rows `first ..< first + count` and the chained
    /// steps after them, starting a new window at a gap or when it is full.
    func beginDraft(first: Int, lastPosition: Int) {
        if validEnd == nil || validEnd! < first || lastPosition - base >= Self.window || first < base {
            base = first
        }
    }

    func finishCatchUp(end: Int) { validEnd = end }
}
