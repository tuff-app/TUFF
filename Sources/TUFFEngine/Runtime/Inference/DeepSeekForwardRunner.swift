import Foundation
import Metal
import TUFFFormat
import TUFFInferenceTypes

/// DeepSeek V4.1's forward path.
///
/// The residual is four parallel streams. A layer:
///
/// 1. In two layers, adds an Engram row looked up from the last few tokens.
/// 2. Computes the coefficients that fold its output back into the streams,
///    and collapses the streams into one input with coefficients the block
///    before it computed.
/// 3. Attention: one key/value vector per token, shared by all heads. A row
///    sees the last 128 tokens and up to 512 pooled positions from before
///    them, which an index picks once there are more than that.
/// 4. The feed-forward block: a shared expert and six of 384 routed ones. The
///    router's scores are read on the CPU, which starts the expert reads, so
///    a layer splits there into two command buffers.
///
/// The same code runs one token (decode) or a block of prompt tokens. A
/// block's products go through batched matmuls where the system has them, so
/// a weight is read once for the block instead of once per token. Those round
/// differently, so drafted tokens go through as a block of decode's own
/// products: the reads are shared, and every row gets the bits it would get
/// alone.
///
/// The released checkpoint's experts are 270 GB. A token reads 240 of them,
/// 4.5 GB, so on a Mac that cannot keep them in memory the SSD sets the pace.
final class DeepSeekForwardRunner: ChunkedPrefillRunner, ContextWindowReporting,
    ContinuableLogitProducer, SpeculativeVerificationRunner, MTPDraftingRunner, @unchecked Sendable {
    /// An MXFP8 matrix.
    private struct Matrix {
        let codes: (MTLBuffer, Int)
        let scales: (MTLBuffer, Int)
    }

    private struct Mixer {
        let projection, scale, base: InklingArgument
    }

    private struct Compressor {
        let values, norm, key, keyNorm: InklingArgument
        /// Nil when nothing is pooled.
        let gate: InklingArgument?
    }

    private struct Engram {
        let index: Int
        let lookup: Matrix
        let queryWeight, keyWeight: InklingArgument
    }

    /// Table rows being read while the GPU works.
    private final class EngramLoad: @unchecked Sendable {
        let group = DispatchGroup()
        var failure: Error?
    }

    private struct LayerViews {
        let ratio: Int
        let engram: Engram?
        let attentionMixer, mlpMixer: Mixer
        let attentionNorm, mlpNorm: InklingArgument
        let queryDown, queryUp, keyValue, outputDown, outputUp: Matrix
        let queryNorm, keyValueNorm, sinks: InklingArgument
        /// Which of the state's sources this layer reads, if any.
        let source: Int?
        let compressor: Compressor?
        let indexQuery: Matrix?
        let indexWeights: InklingArgument?
        let router: InklingArgument
        let routerBias: [Float]
        let sharedGate, sharedUp, sharedDown: Matrix
    }

    /// Where an expert's six parts start. The same for every expert.
    private struct ExpertOffsets {
        let gate, gateScales, up, upScales, down, downScales: Int
    }

    private let model: Model
    private let context: MetalContext
    private let config: ArchConfig
    private let deepseek: DeepSeekConfig
    private let kernels: DeepSeekKernels
    private let batched: DeepSeekBatchedProducts?
    /// Whether the geometry fits the kernels that share a block's loads.
    private let blockKernels: Bool
    private let guessesExperts = ProcessInfo.processInfo.environment["TUFF_EXPERT_LOOKAHEAD"] != "off"
    private let layers: [LayerViews]
    private let offsets: ExpertOffsets
    let state: DeepSeekSequenceState
    private let engramIndex: DeepSeekEngramIndex
    private let engramTable: NgramTableReader
    /// Nil when the Mac has room to leave expert caching to the file cache.
    private let pool: DeepSeekExpertPool?
    private let embedding, head: TensorView
    private let finalNorm: InklingArgument
    private let windowRope, pooledRope: DeepSeekRope

    let maxContext: Int
    /// Token rows one forward pass can hold.
    private let rowCapacity: Int
    /// Maximum rows held in tiled intermediate buffers per sub-batch.
    private let tileCapacity: Int
    /// Rows of the longest block that goes straight into the sequence's rings.
    private let shortBlockRows: Int
    /// Decoding has its own scratch, and a prompt's lives as long as the
    /// prompt: binding a buffer wires all of it, and the weights every token
    /// needs can use the memory.
    private let rowScratch: DeepSeekScratch
    /// The one the current pass uses.
    private var scratch: DeepSeekScratch
    /// Whether the current pass gives each row the arithmetic of decode.
    private var likeDecode = true
    /// Checked tokens that are in the sequence but not committed yet.
    private var checked: (start: Int, count: Int)?
    private(set) var pendingSpeculativeToken: Int32?
    /// Nil until a request drafts and the head is installed.
    private(set) var mtpHead: DeepSeekMTPHead?
    private var mtpLoadAttempted = false

    private var scoreCapacity: Int { scratch.scoreCapacity }
    private var stream: MTLBuffer { scratch.stream }
    private var mixes: MTLBuffer { scratch.mixes }
    private var attentionMix: MTLBuffer { scratch.attentionMix }
    /// Internal for tests, which give a layer the publisher's own input.
    var mlpMix: MTLBuffer { scratch.mlpMix }
    private var input: MTLBuffer { scratch.input }
    private var normed: MTLBuffer { scratch.normed }
    private var rounded: MTLBuffer { scratch.rounded }
    private var output: MTLBuffer { scratch.output }
    private var queryLow: MTLBuffer { scratch.queryLow }
    private var query: MTLBuffer { scratch.query }
    private var attended: MTLBuffer { scratch.attended }
    private var keyValue: MTLBuffer { scratch.keyValue }
    private var outputLow: MTLBuffer { scratch.outputLow }
    private var pooledRow: MTLBuffer { scratch.pooledRow }
    private var pooledScore: MTLBuffer { scratch.pooledScore }
    private var indexQuery: MTLBuffer { scratch.indexQuery }
    private var indexWeight: MTLBuffer { scratch.indexWeight }
    private var scoreTotals: MTLBuffer { scratch.scoreTotals }
    private var routerScores: MTLBuffer { scratch.routerScores }
    private var gathered: MTLBuffer { scratch.gathered }
    private var gate: MTLBuffer { scratch.gate }
    private var up: MTLBuffer { scratch.up }
    private var activation: MTLBuffer { scratch.activation }
    private var down: MTLBuffer { scratch.down }
    private var windowTable: MTLBuffer { scratch.windowTable }
    private var pooledTable: MTLBuffer { scratch.pooledTable }
    private var groupTable: MTLBuffer { scratch.groupTable }
    private var scores: MTLBuffer { scratch.scores }
    private var selected: MTLBuffer { scratch.selected }
    private var slots: MTLBuffer { scratch.slots }
    private var pairRow: MTLBuffer { scratch.pairRow }
    private var pairWeight: MTLBuffer { scratch.pairWeight }
    private var halfInput: MTLBuffer { scratch.halfInput }
    private var groupedOutput: MTLBuffer { scratch.groupedOutput }

    /// Work and expert reads the current layer has started and not finished.
    private var inFlight: [MTLCommandBuffer] = []
    /// The last layer whose own weights the GPU is done with.
    private var finishedLayer = -1
    /// The command buffer that scores a layer's experts ahead of its attention.
    private var guess: (commandBuffer: MTLCommandBuffer, layer: Int, rows: Int)?
    /// The last layer whose experts were guessed during the layer before it.
    private var guessedLayer = -1
    private var expertStream: DeepSeekExpertPool.Stream?
    /// The pool's own number of buffers while it has the head's memory too.
    private var ownExpertBuffers: Int?
    /// The pass's tokens and those before them, for the Engram lookups.
    private var engramInput: (tokens: [Int32], context: [Int32]) = ([], [])
    private var engramLoad: EngramLoad?
    /// The blocks the candidate layer left for the index layers after it, by row.
    private var candidates: [[Bool]?] = []
    /// Pooled slots of the current index, and whether an index chose them.
    private var pooledSlots = 0
    private var indexed = false

    private(set) var totalIoNanos: UInt64 = 0
    private(set) var totalCb1Nanos: UInt64 = 0
    private(set) var totalCb2Nanos: UInt64 = 0
    private(set) var totalHeadNanos: UInt64 = 0
    private(set) var totalGPULayerNanos: UInt64 = 0
    private(set) var totalGPULayerCommandBuffers: UInt64 = 0
    private(set) var totalRoutedExpertReads: UInt64 = 0
    private(set) var totalRoutedExpertBytes: UInt64 = 0
    private(set) var totalRoutedExpertCacheHits: UInt64 = 0
    private(set) var totalRoutedExpertCacheMisses: UInt64 = 0
    private var prefillClock = PrefillPhaseClock()
    var prefillPhaseTimes: PrefillPhaseTimes { prefillClock.times }
    var expertReadMetrics: ExpertReadMetrics { pool?.readMetrics ?? model.expertReadMetrics }
    var usesExpertPool: Bool { pool != nil }
    var sharedExpertBuffers: Int? { pool?.capacity }
    var lookaheadEnabled: Bool { guessesExperts && pool != nil }
    var lookaheadStats: (precision: Double, readsIssued: Int) { pool?.lookaheadStats ?? (0, 0) }

    /// Test seams: the streams after each layer, and the experts each row chose.
    var afterLayer: ((_ layer: Int, _ streams: UnsafeBufferPointer<Float>) -> Void)?
    var afterRouting: ((_ layer: Int, _ experts: [[Int]]) -> Void)?

    /// For tests: `tokenMap` replaces the one read from the model's tokenizer,
    /// `batchedProducts` false reads blocks with the per-row kernels,
    /// `expertPool` overrides how experts are cached, and `shortBlockRows` is
    /// the longest block that goes straight into the sequence's rings.
    init(model: Model, context: MetalContext, maxContext: Int, runtimeConfiguration: RuntimeConfiguration,
         tokenMap: [Int32]? = nil, batchedProducts: Bool = true, expertPool: Bool? = nil,
         maxTileRows: Int = DeepSeekScratch.maxTileRows,
         shortBlockRows: Int = DeepSeekSequenceState.shortBlockRows) throws {
        let config = model.config
        let deepseek = config.deepseek
        guard config.family == .deepseekV41, deepseek.isEnabled, deepseek.streams == 4,
              config.headDim % 4 == 0, config.headDim <= 1024, let yarn = config.yarnRope,
              deepseek.compressRatios.count == config.numLayers else {
            throw ModelError.archMismatch(field: "family", expected: ModelFamily.deepseekV41.rawValue,
                                          actual: config.family.rawValue)
        }
        guard maxContext > 0 else {
            throw PrefillError.chunkedUnsupported("DeepSeek maxContext must be positive")
        }
        try context.prepareKernelGroups(MetalKernelGroup.required(for: config))
        self.model = model
        self.context = context
        self.config = config
        self.deepseek = deepseek
        self.maxContext = maxContext
        kernels = try DeepSeekKernels(context: context)
        rowCapacity = runtimeConfiguration.prefillPolicy == .chunked
            ? DeepSeekConfig.effectiveBlockRows(for: runtimeConfiguration.prefillChunkTokens) : 1
        tileCapacity = max(1, maxTileRows)
        self.shortBlockRows = max(shortBlockRows, DeepSeekScratch.checkedRows)

        let hidden = config.hiddenSize, headDim = config.headDim, heads = config.numHeads
        let intermediate = config.moeIntermediateSize
        let engramWidth = deepseek.engramRowsPerToken * deepseek.engramHeadDim
        let lowWidth = deepseek.outputGroups * deepseek.outputRank
        let groupWidth = heads * headDim / deepseek.outputGroups
        let tiles = [hidden, intermediate, deepseek.queryRank, engramWidth, lowWidth, groupWidth]
            .allSatisfy { $0 % DeepSeekBatchedProducts.tileColumns == 0 }
        batched = batchedProducts && tiles && rowCapacity > 1 ? DeepSeekBatchedProducts(context: context) : nil

        blockKernels = heads % 8 == 0 && heads <= 64 && headDim % 32 == 0 && deepseek.indexHeads % 4 == 0

        state = try DeepSeekSequenceState(device: context.device, config: config, maxContext: maxContext,
                                          shortBlockRows: self.shortBlockRows)
        windowRope = DeepSeekRope(dim: deepseek.ropeHeadDim, base: Float(config.ropeTheta))
        pooledRope = DeepSeekRope(dim: deepseek.ropeHeadDim, base: Float(deepseek.compressRopeTheta), yarn: yarn)
        func readTokenMap() throws -> [Int32] {
            guard let folder = GFTokenizer.tokenizerFolder(forModelDirectory: model.directoryURL) else {
                throw ModelError.indexCorrupt(detail: "DeepSeek's Engram tables need the model's tokenizer.json")
            }
            return try DeepSeekEngramTokenMap.load(
                tokenizerJSON: folder.appendingPathComponent("tokenizer.json"), vocabSize: config.vocabSize)
        }
        engramIndex = try DeepSeekEngramIndex(config: deepseek, tokenMap: tokenMap ?? readTokenMap())
        guard let table = try model.makeNgramTableReader() else {
            throw ModelError.indexCorrupt(detail: "DeepSeek has no Engram table")
        }
        engramTable = table

        func plain(_ name: String) throws -> InklingArgument {
            let view = try model.resident(name: name)
            return .buffer(view.buffer, Int(view.offset))
        }
        func matrix(_ name: String) throws -> Matrix {
            let view = try model.resident(name: name)
            return Matrix(codes: (view.buffer, Int(view.offset)), scales: (view.buffer, Int(view.scaleOffset)))
        }
        embedding = try model.resident(name: "language_model.model.embed_tokens.weight")
        head = try model.resident(name: Self.headName)
        finalNorm = try plain("language_model.model.norm.weight")
        var resolved: [LayerViews] = []
        for layer in 0..<config.numLayers {
            let prefix = "language_model.model.layers.\(layer)."
            let attention = prefix + "attn."
            func mixer(_ block: String) throws -> Mixer {
                Mixer(projection: try plain(prefix + "hc_\(block)_fn"), scale: try plain(prefix + "hc_\(block)_scale"),
                      base: try plain(prefix + "hc_\(block)_base"))
            }
            let ratio = deepseek.compressRatios[layer]
            let isSource = deepseek.kvSourceLayers.contains(layer)
            let isIndex = deepseek.indexSourceLayers.contains(layer)
            resolved.append(LayerViews(
                ratio: ratio,
                engram: try deepseek.engramLayers.firstIndex(of: layer).map {
                    Engram(index: $0, lookup: try matrix(prefix + "engram.wkv.weight"),
                           queryWeight: try plain(prefix + "engram.q_weight"),
                           keyWeight: try plain(prefix + "engram.k_weight"))
                },
                attentionMixer: try mixer("attn"), mlpMixer: try mixer("ffn"),
                attentionNorm: try plain(prefix + "attn_norm.weight"), mlpNorm: try plain(prefix + "ffn_norm.weight"),
                queryDown: try matrix(attention + "wq_a.weight"), queryUp: try matrix(attention + "wq_b.weight"),
                keyValue: try matrix(attention + "wkv.weight"), outputDown: try matrix(attention + "wo_a.weight"),
                outputUp: try matrix(attention + "wo_b.weight"), queryNorm: try plain(attention + "q_norm.weight"),
                keyValueNorm: try plain(attention + "kv_norm.weight"), sinks: try plain(attention + "attn_sink"),
                source: ratio == 0 ? nil : deepseek.kvSourceLayers.lastIndex { $0 <= layer },
                compressor: isSource ? Compressor(
                    values: try plain(attention + "compressor.wkv.weight"),
                    norm: try plain(attention + "compressor.norm.weight"),
                    key: try plain(attention + "indexer.wk.weight"),
                    keyNorm: try plain(attention + "indexer.k_norm.weight"),
                    gate: ratio > 1 ? try plain(attention + "compressor.wgate.weight") : nil) : nil,
                indexQuery: isIndex ? try matrix(attention + "indexer.wq_b.weight") : nil,
                indexWeights: isIndex ? try plain(attention + "indexer.weights_proj.weight") : nil,
                router: try plain(prefix + "ffn.gate.weight"),
                routerBias: try model.readResidentFloats(name: prefix + "ffn.gate.bias", count: config.numExperts),
                sharedGate: try matrix(prefix + "ffn.shared_experts.w1.weight"),
                sharedUp: try matrix(prefix + "ffn.shared_experts.w3.weight"),
                sharedDown: try matrix(prefix + "ffn.shared_experts.w2.weight")))
        }
        layers = resolved
        // The schema check has made sure every expert is laid out like this one.
        func part(_ name: String) throws -> Int {
            guard let tensor = model.packedExpertsLayout.layers.first?.experts.first?.subTensors[name] else {
                throw ModelError.indexCorrupt(detail: "DeepSeek experts have no \(name)")
            }
            return Int(tensor.offset)
        }
        offsets = ExpertOffsets(gate: try part("gate"), gateScales: try part("gate_scales"), up: try part("up"),
                                upScales: try part("up_scales"), down: try part("down"),
                                downScales: try part("down_scales"))

        let device = context.device
        let usePool = expertPool ?? DeepSeekConfig.sharesExpertBuffers(
            expertStride: model.packedExpertsLayout.expertStride, layers: config.numLayers, physicalMemory: ProcessInfo.processInfo.physicalMemory)
        pool = usePool ? try DeepSeekExpertPool(
            model: model, device: device,
            capacity: max(DeepSeekConfig.minimumSharedExperts(topK: config.topKExperts), model.configuredExpertCacheSlotCount)) : nil

        rowScratch = try DeepSeekScratch(device: device, config: config, rows: DeepSeekScratch.checkedRows,
                                         maxContext: maxContext, batched: false)
        scratch = rowScratch
        if let residency = model.residentBuffers.residency { context.queue.addResidencySet(residency) }
    }

    deinit {
        if let residency = model.residentBuffers.residency { context.queue.removeResidencySet(residency) }
    }

    // MARK: The head's memory

    private static let headName = "language_model.lm_head.weight"
    /// Rows from which a block is long enough to pay for reading the head
    /// again, about half a second. Shorter ones leave less for the SSD to do
    /// ahead of the GPU.
    private static let lendingRows = 512

    /// A prompt block needs the head only at its end, and it is as large as 70
    /// experts. In its place the experts of the next layer can be read while
    /// the GPU computes attention; the few buffers a small Mac has are full
    /// long before that is done. The block's own scratch comes out of it first,
    /// so that a longer block does not push other memory into swap.
    private func borrowHead(rows: Int) throws {
        guard let pool, guessesExperts, rows >= Self.lendingRows, pool.capacity < 64 else { return }
        let lent = model.residentBuffers.lend(tensorName: Self.headName)
        guard lent > 0 else { return }
        ownExpertBuffers = pool.capacity
        try pool.resize(to: pool.capacity + max(0, lent - rows * DeepSeekConfig.scratchBytesPerRow) / pool.slotBytes)
    }

    /// No GPU work is pending and no expert stream is open.
    private func returnHead() throws {
        guard let pool, let own = ownExpertBuffers else { return }
        ownExpertBuffers = nil
        defer { model.residentBuffers.takeBack(tensorName: Self.headName) }
        try pool.resize(to: own)
    }

    // MARK: Sequence

    func reset() {
        state.reset()
        checked = nil
        mtpHead?.reset()
    }

    var continuationPosition: Int { state.position }

    func prepareForContinuation(expectedPosition: Int) throws {
        guard expectedPosition > 0, state.position == expectedPosition, checked == nil else {
            throw PrefillError.prefillCursorMismatch(
                "DeepSeek continuation expected position \(expectedPosition), current \(state.position)")
        }
    }

    /// The tokens an Engram lookup at `position` still reaches.
    private var lookBack: [Int32] { Array(state.tokens.suffix(deepseek.engramMaxNgram - 1)) }

    private func capture(ringsOnly: Bool) throws -> RunnerStateSnapshot {
        guard checked == nil else {
            throw RunnerStateSnapshotError.unsupported("a speculative verification is in progress")
        }
        var builder = RunnerStateSnapshotBuilder()
        state.addSnapshotRanges(to: &builder, position: state.position, ringsOnly: ringsOnly)
        return try builder.capture(owner: self, queue: context.queue,
                                   host: .init(position: state.position, ngramContext: lookBack, ropeDelta: 0))
    }

    private func adopt(_ snapshot: RunnerStateSnapshot, ringsOnly: Bool) throws {
        let host = snapshot.host
        guard host.ngramContext.count == min(host.position, deepseek.engramMaxNgram - 1) else {
            throw RunnerStateSnapshotError.layoutMismatch("snapshot holds no recent tokens")
        }
        var builder = RunnerStateSnapshotBuilder()
        state.addSnapshotRanges(to: &builder, position: host.position, ringsOnly: ringsOnly)
        try builder.restore(snapshot, queue: context.queue)
        state.restored(position: host.position, lookBack: host.ngramContext)
        checked = nil
    }

    var stateSnapshotByteEstimate: Int? { state.snapshotBytes() }

    func captureState() throws -> RunnerStateSnapshot { try capture(ringsOnly: false) }

    func restoreState(_ snapshot: RunnerStateSnapshot) throws {
        guard snapshot.owner == ObjectIdentifier(self) else { throw RunnerStateSnapshotError.foreignSnapshot }
        reset()
        do {
            guard snapshot.host.position <= maxContext else {
                throw RunnerStateSnapshotError.layoutMismatch("position exceeds context")
            }
            try state.ensureCapacity(through: snapshot.host.position, queue: context.queue)
            try adopt(snapshot, ringsOnly: false)
        } catch {
            reset()
            throw error
        }
    }

    /// Pooled rows are only appended, so returning to an earlier position
    /// needs the rings as they were and nothing else.
    var prefixCheckpointByteEstimate: Int { state.snapshotBytes(ringsOnly: true) }

    func capturePrefixCheckpoint() throws -> RunnerStateSnapshot { try capture(ringsOnly: true) }

    func rewind(to checkpoint: RunnerStateSnapshot) throws {
        guard checkpoint.owner == ObjectIdentifier(self) else { throw RunnerStateSnapshotError.foreignSnapshot }
        do {
            guard checkpoint.host.position > 0, checkpoint.host.position <= state.position else {
                throw RunnerStateSnapshotError.layoutMismatch(
                    "checkpoint at \(checkpoint.host.position) is past the sequence at \(state.position)")
            }
            try adopt(checkpoint, ringsOnly: true)
        } catch {
            reset()
            throw error
        }
    }

    // MARK: Entry points

    func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
        try await execute(tokens: [token], startPosition: position, logitRows: 1, logits: logits)
    }

    func prefillChunked(tokens: ArraySlice<Int32>, startPosition: Int, outputMode: PrefillOutputMode,
                        config prefillConfig: PrefillRuntimeConfig, into logits: MTLBuffer,
                        onProgress: (Int) -> Void) async throws -> PrefillResult {
        try await prefillChunked(tokens: tokens, startPosition: startPosition, outputMode: outputMode,
                                 config: prefillConfig, into: logits, chunkGate: nil, onProgress: onProgress)
    }

    func prefillChunked(tokens: ArraySlice<Int32>, startPosition: Int, outputMode _: PrefillOutputMode,
                        config prefillConfig: PrefillRuntimeConfig, into logits: MTLBuffer,
                        chunkGate: PrefillChunkGate?, onProgress: (Int) -> Void) async throws -> PrefillResult {
        guard prefillConfig.mode == .chunked else {
            throw PrefillError.chunkedUnsupported("DeepSeek chunked prefill requires chunked mode")
        }
        guard startPosition == state.position else {
            throw PrefillError.prefillCursorMismatch(
                "DeepSeek prefill cursor \(state.position) != startPosition \(startPosition)")
        }
        guard tokens.count <= maxContext - startPosition else {
            throw PrefillError.chunkedUnsupported("DeepSeek prefill exceeds maxContext \(maxContext)")
        }
        let all = Array(tokens), rows = min(rowCapacity, all.count)
        if rows > 1 {
            scratch = try DeepSeekScratch(device: context.device, config: config, rows: rows,
                                          maxContext: maxContext, batched: batched != nil,
                                          ownRings: state.needsBlockRings(rows: rows), maxTileRows: tileCapacity)
        }
        prefillClock.active = true
        defer {
            prefillClock.active = false
            scratch = rowScratch
        }
        var done = 0
        while done < all.count {
            try Task.checkCancellation()
            let count = min(rowCapacity, all.count - done)
            func run() async throws {
                try await execute(tokens: Array(all[done..<(done + count)]), startPosition: startPosition + done,
                                  logitRows: done + count == all.count ? 1 : 0, logits: logits)
            }
            if let chunkGate { try await chunkGate(run) } else { try await run() }
            for completed in (done + 1)...(done + count) { onProgress(completed) }
            done += count
        }
        return PrefillResult(newPosition: startPosition + all.count, seed: .logitsWritten)
    }

    // MARK: Drafts

    var supportsSpeculativeVerification: Bool { false }
    var verifiesGreedyRequestsByLogits: Bool { true }
    var supportsSampledSpeculativeVerification: Bool { true }

    /// Neighbouring tokens share experts, so a pass over several reads less
    /// than a pass over each. With the experts in memory nothing is saved.
    var automaticSpeculationCanPay: Bool { usesExpertPool }

    func verifySpeculativeBlock(tokens: [Int32], startPosition: Int, into logits: MTLBuffer) async throws
        -> SpeculativeVerificationResult {
        throw PrefillError.chunkedUnsupported("DeepSeek verifies speculative blocks by their logits")
    }

    func verifySpeculativeBlockLogits(tokens: [Int32], startPosition: Int, rowLogits: MTLBuffer) async throws
        -> SpeculativeVerificationMetrics {
        guard (1...DeepSeekScratch.checkedRows).contains(tokens.count) else {
            throw SpeculativeDecodingError.invalidBlockSize(requested: tokens.count, maximum: DeepSeekScratch.checkedRows)
        }
        let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let before = (totalGPULayerCommandBuffers, totalRoutedExpertReads, totalRoutedExpertBytes,
                      totalRoutedExpertCacheHits, totalRoutedExpertCacheMisses)
        try await execute(tokens: tokens, startPosition: startPosition, logitRows: tokens.count, logits: rowLogits)
        checked = (startPosition, tokens.count)
        return SpeculativeVerificationMetrics(
            wallNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start,
            targetCommandBuffers: totalGPULayerCommandBuffers - before.0,
            expertReads: totalRoutedExpertReads - before.1, expertBytes: totalRoutedExpertBytes - before.2,
            expertCacheHits: totalRoutedExpertCacheHits - before.3,
            expertCacheMisses: totalRoutedExpertCacheMisses - before.4)
    }

    func commitSpeculativePrefix(_ count: Int) async throws {
        guard let checked else { throw SpeculativeDecodingError.noActiveTransaction }
        guard (0...checked.count).contains(count) else {
            throw SpeculativeDecodingError.invalidCommitCount(requested: count, processed: checked.count)
        }
        state.rewind(to: checked.start + count)
        self.checked = nil
    }

    /// Without a head, drafts only come from prompt lookup.
    func prepareMTPDrafting() -> Bool {
        if !mtpLoadAttempted, let url = model.mtpHeadURL {
            mtpLoadAttempted = true
            do {
                try loadMTPHead(url: url)
            } catch {
                FileHandle.standardError.write(Data("MTP head not loaded: \(error)\n".utf8))
            }
        }
        return true
    }
    /// `residentLayers` overrides whether the head's layers stay in memory.
    func loadMTPHead(url: URL, residentLayers: Bool? = nil) throws {
        mtpHead = try DeepSeekMTPHead(url: url, model: model, context: context, kernels: kernels,
                                      residentLayers: residentLayers)
    }
    func resetMTPDrafting() { pendingSpeculativeToken = nil }
    func proposeMTP(history: [Int32], maxTokens: Int, startPosition: Int) async throws -> DraftProposal {
        guard let mtpHead, let pending = pendingSpeculativeToken, checked == nil, startPosition == state.position,
              pending >= 0, Int(pending) < config.vocabSize else { return DraftProposal(tokenIDs: []) }
        let drafts = try mtpHead.draft(pending: pending, position: startPosition, limit: maxTokens - 1, scratch: rowScratch)
        return DraftProposal(tokenIDs: drafts.isEmpty ? [] : [pending] + drafts)
    }
    func setSpeculativeBoundaryToken(_ token: Int32) { pendingSpeculativeToken = token }
    var draftsByConfidence: Bool { mtpHead != nil }
    var mtpPolicyMemory: MTPBlockPolicy.Memory? {
        didSet { if mtpHead == nil { mtpPolicyMemory = nil } }
    }

    /// A wrong draft costs more than half a token's reads here. Matches shorter
    /// than six tokens are common in prose and JSON and mostly wrong.
    var shortestLookupMatch: Int { 6 }

    // MARK: Command buffers

    /// What a pass mostly holds, as `PrefillPhaseClock` tells them apart.
    private enum Phase: String { case attention, shared = "shared_expert", routed = "routed_tile" }

    private func commit(_ pass: InklingPass, as phase: Phase = .routed) {
        pass.endEncoding()
        pass.commandBuffer.label = "phase=\(phase.rawValue)"
        pass.commandBuffer.commit()
        inFlight.append(pass.commandBuffer)
    }

    /// Waits for everything committed, then lets go of the experts it read.
    @discardableResult
    private func settle() throws -> UInt64 {
        let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        var failure: Error?
        func finishStream() {
            if let expertStream { pool?.finish(expertStream) }
            expertStream = nil
        }
        for commandBuffer in inFlight {
            let began = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            commandBuffer.waitUntilCompleted()
            prefillClock.waited(commandBuffer, wallNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - began)
            let gpu = commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
            if gpu > 0 { totalGPULayerNanos &+= UInt64(gpu * 1e9) }
            totalGPULayerCommandBuffers &+= 1
            do { try checkCommandBufferError(commandBuffer) } catch { if failure == nil { failure = error } }
            if let guess, commandBuffer === guess.commandBuffer {
                self.guess = nil
                // Every command buffer that read the previous layer's experts
                // has now completed, so the guessed ones can have the buffers.
                finishStream()
                if failure == nil {
                    do { try readGuessed(layer: guess.layer, rows: guess.rows) } catch { failure = error }
                }
            }
        }
        inFlight.removeAll()
        finishStream()
        if let failure { throw failure }
        return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start
    }

    private func commitAndWait(_ pass: InklingPass, as phase: Phase = .routed) throws -> UInt64 {
        commit(pass, as: phase)
        return try settle()
    }

    // MARK: Encoding helpers

    /// output[rows, outRows] = input[rows, columns] * W^T for an MXFP8 matrix.
    /// The input has been rounded.
    private func project(_ pass: InklingPass, _ matrix: Matrix, input: (MTLBuffer, Int), output: (MTLBuffer, Int),
                         outRows: Int, columns: Int, rows: Int, inputIsHalf: Bool = false) {
        product(pass, fourBit: false, codes: matrix.codes, scales: matrix.scales, input: input, output: output,
                outRows: outRows, columns: columns, rows: rows, inputIsHalf: inputIsHalf)
    }

    private func project(_ pass: InklingPass, _ matrix: Matrix, input: MTLBuffer, output: MTLBuffer,
                         outRows: Int, columns: Int, rows: Int, inputIsHalf: Bool = false) {
        product(pass, fourBit: false, codes: matrix.codes, scales: matrix.scales, input: (input, 0), output: (output, 0),
                outRows: outRows, columns: columns, rows: rows, inputIsHalf: inputIsHalf)
    }

    private func product(_ pass: InklingPass, fourBit: Bool, codes: (MTLBuffer, Int), scales: (MTLBuffer, Int),
                         input: (MTLBuffer, Int), output: (MTLBuffer, Int), outRows: Int, columns: Int, rows: Int,
                         inputIsHalf: Bool = false) {
        if rows > 1, !likeDecode, let batched {
            if !inputIsHalf {
                kernels.threads(pass, "ds_to_half", [.buffer(input.0, input.1), .buffer(halfInput)],
                                grid: (rows * columns, 1, 1))
            }
            batched.encode(pass, fourBit: fourBit, codes: codes, scales: scales, x: (halfInput, 0),
                           y: output, m: rows, n: outRows, k: columns)
            return
        }
        rowProducts(pass, fourBit ? "ds_mxfp4" : "ds_mxfp8", weights: [.buffer(codes.0, codes.1), .buffer(scales.0, scales.1)],
                    input: input, inputStride: columns * 4, output: output, outputStride: outRows * 4,
                    sizes: [columns, outRows] + (fourBit ? [] : [outRows]), outRows: outRows, rows: rows)
    }

    /// Decode's products. Rows that go through together share the loads of the
    /// weights and get the bits they would get alone.
    private func rowProducts(_ pass: InklingPass, _ name: String, weights: [InklingArgument],
                             input: (MTLBuffer, Int), inputStride: Int, output: (MTLBuffer, Int), outputStride: Int,
                             sizes: [Int], outRows: Int, rows: Int) {
        for first in stride(from: 0, to: rows, by: DeepSeekKernels.maximumRows) {
            kernels.rows(pass, name, weights + [.buffer(input.0, input.1 + first * inputStride),
                                                .buffer(output.0, output.1 + first * outputStride)] + sizes.map { .u32($0) },
                         outputs: outRows, rows: min(DeepSeekKernels.maximumRows, rows - first))
        }
    }

    private func dense(_ pass: InklingPass, _ weights: InklingArgument, input: (MTLBuffer, Int), output: (MTLBuffer, Int),
                       outRows: Int, columns: Int, rows: Int) {
        if rows > 1, blockKernels {
            kernels.groups(pass, "ds_bf16_block",
                           [weights, .buffer(input.0, input.1), .buffer(output.0, output.1), .u32(columns), .u32(outRows), .u32(rows)],
                           grid: ((outRows + 3) / 4, (rows + 7) / 8), threads: 32)
            return
        }
        kernels.groups(pass, "ds_bf16_gemv",
                       [weights, .buffer(input.0, input.1), .buffer(output.0, output.1), .u32(columns), .u32(outRows)],
                       grid: (outRows, rows), threads: 32)
    }

    private func dense(_ pass: InklingPass, _ weights: InklingArgument, input: MTLBuffer, output: MTLBuffer,
                       outRows: Int, columns: Int, rows: Int) {
        dense(pass, weights, input: (input, 0), output: (output, 0), outRows: outRows, columns: columns, rows: rows)
    }

    private enum Rounding: Int { case fp8 = 0, fp4 = 1, fp4Fine = 2 }

    private func round(_ pass: InklingPass, _ input: MTLBuffer, offset: Int = 0, into output: MTLBuffer? = nil,
                       width: Int, rows: Int, as mode: Rounding = .fp8) {
        kernels.groups(pass, "ds_act_quant",
                       [.buffer(input, offset), .buffer(output ?? input, output == nil ? offset : 0),
                        .u32(width), .u32(mode.rawValue)],
                       grid: (width / 32, rows), threads: 32)
    }

    private func norm(_ pass: InklingPass, _ input: MTLBuffer, offset: Int = 0, weight: InklingArgument,
                      into output: MTLBuffer? = nil, width: Int, rows: Int) {
        kernels.groups(pass, "ds_rms_norm",
                       [.buffer(input, offset), weight, .buffer(output ?? input), .u32(width),
                        .f32(Float(deepseek.normEpsilon))], grid: (rows, 1), threads: 256)
    }

    private func rotate(_ pass: InklingPass, _ values: MTLBuffer, table: (MTLBuffer, Int), heads: Int, headDim: Int,
                        rows: Int, inverse: Bool = false) {
        kernels.threads(pass, "ds_rope",
                        [.buffer(values), .buffer(table.0, table.1), .u32(heads), .u32(headDim),
                         .u32(deepseek.ropeHeadDim), .u32(inverse ? 1 : 0)],
                        grid: (deepseek.ropeHeadDim / 2, heads, rows))
    }

    private func rotate(_ pass: InklingPass, _ values: MTLBuffer, table: MTLBuffer, heads: Int, headDim: Int,
                        rows: Int, inverse: Bool = false) {
        rotate(pass, values, table: (table, 0), heads: heads, headDim: headDim, rows: rows, inverse: inverse)
    }

    private func store(_ pass: InklingPass, _ rowsIn: MTLBuffer, skipping skipped: Int = 0, into cache: MTLBuffer,
                       half: Bool, width: Int, first: Int, capacity: Int, rows: Int) {
        kernels.threads(pass, half ? "ds_store_half" : "ds_store_float",
                        [.buffer(rowsIn, skipped * width * 4), .buffer(cache), .u32(width), .u32(first), .u32(capacity)],
                        grid: (width, rows, 1))
    }

    /// The `rows` rows before `position`, from the sequence's ring to the
    /// block's. `words` is a row's width in 32-bit words.
    private func copyRing(_ pass: InklingPass, _ source: MTLBuffer, into target: MTLBuffer, words: Int,
                          before position: Int, rows: Int) {
        guard rows > 0 else { return }
        kernels.threads(pass, "ds_copy_ring",
                        [.buffer(source), .buffer(target), .u32(words), .u32(position - rows),
                         .u32(state.ringCapacity), .u32(scratch.blockRing)], grid: (words, rows, 1))
    }

    /// The coefficients of one block, from the streams as they are now.
    private func mix(_ pass: InklingPass, _ mixer: Mixer, into coefficients: MTLBuffer, rows: Int) {
        let streams = deepseek.streams, outputs = streams * (streams + 2), width = streams * config.hiddenSize
        let arguments: [InklingArgument] = [
            .buffer(stream), mixer.projection, .buffer(mixes), .u32(width), .u32(outputs)]
        if rows > 1, blockKernels {
            kernels.groups(pass, "ds_hc_project_block", arguments + [.u32(rows)],
                           grid: ((outputs + 3) / 4, (rows + 7) / 8), threads: 32)
            kernels.groups(pass, "ds_hc_square", [.buffer(stream), .buffer(mixes), .u32(width), .u32(outputs)],
                           grid: (rows, 1), threads: 32)
        } else {
            kernels.groups(pass, "ds_hc_project", arguments, grid: (outputs + 1, rows), threads: 32)
        }
        kernels.threads(pass, "ds_hc_split",
                        [.buffer(mixes), mixer.scale, mixer.base, .buffer(coefficients), .u32(streams),
                         .u32(deepseek.sinkhornIterations), .f32(Float(deepseek.hyperEpsilon)),
                         .f32(Float(deepseek.normEpsilon))], grid: (rows, 1, 1))
    }

    private func collapse(_ pass: InklingPass, _ coefficients: MTLBuffer, rows: Int) {
        kernels.threads(pass, "ds_hc_pre",
                        [.buffer(stream), .buffer(coefficients), .buffer(input), .u32(config.hiddenSize),
                         .u32(deepseek.streams)], grid: (config.hiddenSize, rows, 1))
    }

    private func expand(_ pass: InklingPass, _ coefficients: MTLBuffer, rows: Int) {
        kernels.threads(pass, "ds_hc_post",
                        [.buffer(stream), .buffer(coefficients), .buffer(output), .u32(config.hiddenSize),
                         .u32(deepseek.streams)], grid: (config.hiddenSize, rows, 1))
    }

    // MARK: Forward

    /// Writes the logits of the last `logitRows` rows. A block that wants all of
    /// its rows' logits is a block of drafts, and each row gets decode's bits.
    ///
    /// A block that is cancelled part way leaves the sequence at the block's
    /// first position: nothing it wrote is anything an earlier position reads.
    /// Any other failure drops the sequence.
    private func execute(tokens: [Int32], startPosition: Int, logitRows: Int, logits: MTLBuffer) async throws {
        guard checked == nil else {
            throw PrefillError.chunkedRunnerDirty("a speculative verification transaction is already active")
        }
        guard startPosition == state.position else {
            throw PrefillError.prefillCursorMismatch(
                "DeepSeek token position \(startPosition) != sequence position \(state.position)")
        }
        likeDecode = tokens.count == 1 || logitRows == tokens.count
        guard tokens.count >= 1, tokens.count <= (likeDecode ? DeepSeekScratch.checkedRows : rowCapacity),
              tokens.count <= maxContext - startPosition else {
            throw PrefillError.chunkedUnsupported(
                "DeepSeek positions \(startPosition)..<\(startPosition + tokens.count) exceed maxContext \(maxContext)")
        }
        guard tokens.allSatisfy({ $0 >= 0 && Int($0) < config.vocabSize }) else {
            throw GeneratorError.invalidGenerationConfig("DeepSeek token ID is outside vocab \(config.vocabSize)")
        }
        guard logits.length >= logitRows * config.vocabSize * MemoryLayout<Float16>.stride else {
            throw PrefillError.chunkedUnsupported("DeepSeek logits buffer is smaller than the vocabulary")
        }
        do {
            try await run(tokens: tokens, startPosition: startPosition, logitRows: logitRows, logits: logits)
            if state.needsBlockRings(rows: tokens.count) { state.adoptBlockRings() }
            state.advance(tokens)
        } catch {
            // The GPU may still be reading experts and the caches.
            _ = try? settle()
            _ = try? waitForEngram()
            pool?.finishAll()
            _ = try? returnHead()
            if !(error is CancellationError) { state.reset() }
            throw error
        }
    }

    /// Writes everything a block needs from the CPU. No GPU work is pending.
    private func prepare(tokens: [Int32], startPosition: Int) throws {
        let rows = tokens.count, hidden = config.hiddenSize, streams = deepseek.streams
        let table = (embedding.buffer.contents() + Int(embedding.offset)).assumingMemoryBound(to: UInt16.self)
        let target = stream.contents().assumingMemoryBound(to: Float.self)
        for (row, token) in tokens.enumerated() {
            let source = table + Int(token) * hidden
            let first = target + row * streams * hidden
            for index in 0..<hidden { first[index] = Float(bitPattern: UInt32(source[index]) << 16) }
            for copy in 1..<streams { (first + copy * hidden).update(from: first, count: hidden) }
        }
        // The first block reads stream 0 alone.
        let width = streams * (streams + 2)
        let coefficients = mlpMix.contents().assumingMemoryBound(to: Float.self)
        coefficients.update(repeating: 0, count: rows * width)
        for row in 0..<rows { coefficients[row * width] = 1 }

        let end = startPosition + rows
        windowRope.fill(windowTable, positions: stride(from: startPosition, to: end, by: 1))
        pooledRope.fill(pooledTable, positions: stride(from: startPosition, to: end, by: 1))
        // A pooled row stands at its first token. Only one ratio above 1 exists.
        if let ratio = deepseek.compressRatios.first(where: { $0 > 1 }) {
            pooledRope.fill(groupTable, positions: stride(
                from: startPosition / ratio * ratio, to: end / ratio * ratio, by: ratio))
        }
        engramInput = (tokens, lookBack)
        loadEngram(0)
    }

    /// Starts reading what Engram layer `index` looks up. The buffer is that of
    /// the Engram layer before it, which the GPU must be done with.
    private func loadEngram(_ index: Int) {
        guard index < deepseek.engramLayers.count else { return }
        let load = EngramLoad(), (tokens, context) = engramInput, rows = engramIndex
        nonisolated(unsafe) let (table, target) = (engramTable, scratch.engramRows.contents())
        engramLoad = load
        DispatchQueue.global(qos: .userInitiated).async(group: load.group) {
            do {
                let values = try table.embedding(rows: rows.rows(layer: index, tokens: tokens, context: context))
                values.withUnsafeBytes { raw in
                    if let base = raw.baseAddress { memcpy(target, base, raw.count) }
                }
            } catch { load.failure = error }
        }
    }

    private func waitForEngram() throws {
        guard let load = engramLoad else { return }
        load.group.wait()
        engramLoad = nil
        if let failure = load.failure { throw failure }
    }

    private func run(tokens: [Int32], startPosition: Int, logitRows: Int, logits: MTLBuffer) async throws {
        let rows = tokens.count
        try state.ensureCapacity(through: startPosition + rows, queue: context.queue)
        try prepare(tokens: tokens, startPosition: startPosition)
        candidates = []
        pooledSlots = 0
        indexed = false
        finishedLayer = -1
        guessedLayer = -1
        try borrowHead(rows: rows)

        var pass = try InklingPass(context.queue)
        for layer in 0..<config.numLayers {
            // A long block reads most of the model; stopping should not wait for it.
            if rows > 1 { try Task.checkCancellation() }
            pass = try await self.layer(layer, rows: rows, startPosition: startPosition, pass: pass)
            if let afterLayer {
                totalCb2Nanos &+= try commitAndWait(pass)
                pass = try InklingPass(context.queue)
                afterLayer(layer, UnsafeBufferPointer(start: stream.contents().assumingMemoryBound(to: Float.self),
                                                      count: rows * deepseek.streams * config.hiddenSize))
            }
        }
        // The next pass starts with the first layers again.
        if finishedLayer != config.numLayers - 1 {
            totalCb2Nanos &+= try settle()
            finishDenseLayer(config.numLayers - 1)
        }
        if logitRows == 0 || ownExpertBuffers != nil {
            totalCb2Nanos &+= try commitAndWait(pass)
            try returnHead()
            guard logitRows > 0 else { return }
            pass = try InklingPass(context.queue)
        }
        let hidden = config.hiddenSize
        collapse(pass, mlpMix, rows: rows)
        norm(pass, input, offset: (rows - logitRows) * hidden * 4, weight: finalNorm, into: normed, width: hidden,
             rows: logitRows)
        rowProducts(pass, "ds_bf16", weights: [.buffer(head.buffer, Int(head.offset))], input: (normed, 0),
                    inputStride: hidden * 4, output: (logits, 0), outputStride: config.vocabSize * 2,
                    sizes: [hidden, config.vocabSize], outRows: config.vocabSize, rows: logitRows)
        totalHeadNanos &+= try commitAndWait(pass)
    }

    private func finishDenseLayer(_ layer: Int) {
        model.residentBuffers.finishDenseLayer(layer)
        finishedLayer = layer
    }

    /// `last` is the last command buffer that reads the layer.
    private func finishDenseLayer(_ layer: Int, after last: MTLCommandBuffer) {
        last.waitUntilCompleted()
        finishDenseLayer(layer)
    }

    /// `pass` already holds the end of the layer before; the returned one holds
    /// this layer's experts and is committed by whatever comes next.
    private func layer(_ layer: Int, rows: Int, startPosition: Int, pass start: InklingPass) async throws -> InklingPass {
        var pass = start
        let views = layers[layer], hidden = config.hiddenSize
        if model.stagesDenseLayers {
            // `pass` only reads routed experts, so what is in flight is all
            // that can be reading the layer before.
            if finishedLayer != layer - 1 {
                totalCb2Nanos &+= try settle()
                finishDenseLayer(layer - 1)
            }
            // The routed experts can run while this layer's weights arrive.
            if !model.residentBuffers.denseLayerIsReady(layer) {
                commit(pass)
                pass = try InklingPass(context.queue)
            }
            let began = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            try model.prepareDenseLayer(layer)
            totalIoNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - began
        }
        if layer > 0, !likeDecode {
            // The end of the layer before need not wait for this one's attention.
            commit(pass)
            pass = try InklingPass(context.queue)
        }
        if let engram = views.engram {
            try waitForEngram()
            let width = deepseek.engramRowsPerToken * deepseek.engramHeadDim
            var first = 0
            while first < rows {
                let count = min(scratch.tileRows, rows - first)
                kernels.threads(pass, "ds_from_half",
                                [.buffer(scratch.engramRows, first * width * 2), .buffer(attended)],
                                grid: (count * width, 1, 1))
                round(pass, attended, width: width, rows: count)
                project(pass, engram.lookup, input: attended, output: query,
                        outRows: (deepseek.streams + 1) * hidden, columns: width, rows: count)
                kernels.groups(pass, "ds_engram_gate",
                               [.buffer(stream, first * deepseek.streams * hidden * 4), .buffer(query),
                                engram.queryWeight, engram.keyWeight, .u32(hidden),
                                .u32(deepseek.streams), .f32(Float(deepseek.normEpsilon))],
                               grid: (deepseek.streams, count), threads: 256)
                first += count
            }
        }

        mtpHead?.tap(pass, layer: layer, stream: stream, rows: rows, startPosition: startPosition)

        // A block's input is folded with the coefficients of the block before.
        mix(pass, views.attentionMixer, into: attentionMix, rows: rows)
        collapse(pass, mlpMix, rows: rows)
        let mappedLookahead = pool == nil && (try? model.routedExpertsAreMapped(layer: layer)) == true
        if guessesExperts, guessedLayer != layer, pool != nil || likeDecode && mappedLookahead {
            // Attention seldom changes which experts score best, so reading
            // those can start now instead of leaving the SSD idle until the
            // router has run. The router still decides what is used.
            encodeGuess(pass, layer: layer, rows: rows)
            guess = (pass.commandBuffer, layer, rows)
            pass = try InklingPass(context.queue)
        }
        norm(pass, input, weight: views.attentionNorm, into: normed, width: hidden, rows: rows)
        pass = try attention(views, layer: layer, rows: rows, startPosition: startPosition, pass: pass)
        expand(pass, attentionMix, rows: rows)

        mix(pass, views.mlpMixer, into: mlpMix, rows: rows)
        collapse(pass, attentionMix, rows: rows)
        norm(pass, input, weight: views.mlpNorm, into: normed, width: hidden, rows: rows)
        dense(pass, views.router, input: normed, output: routerScores, outRows: config.numExperts,
              columns: hidden, rows: rows)
        round(pass, normed, width: hidden, rows: rows)
        totalCb1Nanos &+= try commitAndWait(pass, as: .attention)
        // The GPU is done with this layer's table rows.
        if let engram = views.engram { loadEngram(engram.index + 1) }

        pass = try await experts(layer: layer, views: views, rows: rows)
        expand(pass, mlpMix, rows: rows)
        return pass
    }

    /// Attention over `normed`, into `output`.
    ///
    /// Phase 1 writes the full block's KV cache and compressed/indexed source
    /// rows so every query in the block can see them. Phase 2 runs queries,
    /// indexing, attention and output projections in tiles of `scratch.tileRows`
    /// so peak scratch stays bounded for long prompt blocks.
    private func attention(_ views: LayerViews, layer: Int, rows: Int, startPosition: Int,
                           pass start: InklingPass) throws -> InklingPass {
        var pass = start
        let hidden = config.hiddenSize, headDim = config.headDim, heads = config.numHeads
        let rank = deepseek.queryRank, window = config.slidingWindow
        // A long block and the window before it go through rings of their own.
        let long = state.needsBlockRings(rows: rows)
        let ring = long ? scratch.blockRing : state.ringCapacity
        let keys = long ? scratch.blockWindow : state.window[layer]
        let table: MTLBuffer = views.ratio == 0 ? windowTable : pooledTable
        let singleTile = rows <= scratch.tileRows
        let preconverted = singleTile && rows > 1 && !likeDecode && batched != nil
        var kvStart = 0
        while kvStart < rows {
            let kvCount = min(scratch.tileRows, rows - kvStart)
            round(pass, normed, offset: kvStart * hidden * 4, into: rounded, width: hidden, rows: kvCount)
            if preconverted {
                kernels.threads(pass, "ds_to_half", [.buffer(rounded), .buffer(halfInput)],
                                grid: (kvCount * hidden, 1, 1))
            }
            project(pass, views.keyValue, input: (rounded, 0), output: (keyValue, kvStart * headDim * 4),
                    outRows: headDim, columns: hidden, rows: kvCount, inputIsHalf: preconverted)
            kvStart += kvCount
        }
        norm(pass, keyValue, weight: views.keyValueNorm, width: headDim, rows: rows)
        rotate(pass, keyValue, table: table, heads: 1, headDim: headDim, rows: rows)
        round(pass, keyValue, width: headDim, rows: rows)
        store(pass, keyValue, into: keys, half: true, width: headDim,
              first: startPosition % ring, capacity: ring, rows: rows)
        if long {
            copyRing(pass, state.window[layer], into: keys, words: headDim / 2, before: startPosition,
                     rows: min(startPosition, window))
            store(pass, keyValue, skipping: rows - window, into: try state.blockRings().window[layer], half: true,
                  width: headDim, first: (startPosition + rows - window) % state.ringCapacity,
                  capacity: state.ringCapacity, rows: window)
        }

        if let compressor = views.compressor, let source = views.source {
            try compress(pass, compressor, sourceIndex: source, rows: rows, startPosition: startPosition)
        }

        let isIndex = views.source != nil && views.indexQuery != nil && views.indexWeights != nil
        if isIndex, let source = views.source {
            let totalPooled = (startPosition + rows) / state.sources[source].ratio
            indexed = totalPooled > deepseek.indexTopK
            pooledSlots = min(totalPooled, deepseek.indexTopK)
            if indexed, layer == deepseek.candidateSourceLayer {
                candidates = Array(repeating: nil, count: rows)
            }
        }
        let slotCount = window + pooledSlots
        let updatesSlots = layer == 0 || isIndex || views.ratio != layers[layer - 1].ratio
        if updatesSlots && !isIndex {
            kernels.threads(pass, "ds_attention_slots",
                            [.buffer(selected), .buffer(slots), .u32(window), .u32(pooledSlots), .u32(ring),
                             .u32(startPosition), .u32(max(1, views.ratio)), .u32(indexed ? 1 : 0)],
                            grid: (slotCount, rows, 1))
        }

        let pooledRows = views.source.map { state.sources[$0].rows } ?? keys
        let perDispatch = max(1, scoreCapacity / (heads * slotCount))
        let low = deepseek.outputGroups * deepseek.outputRank
        var tileStart = 0
        while tileStart < rows {
            let tileCount = min(scratch.tileRows, rows - tileStart)
            let tableOffset = tileStart * deepseek.ropeHeadDim * 4
            // A single-tile block still has rounded (and FP16 halfInput) from Phase 1.
            if !singleTile {
                round(pass, normed, offset: tileStart * hidden * 4, into: rounded, width: hidden, rows: tileCount)
            }
            project(pass, views.queryDown, input: (rounded, 0), output: (queryLow, 0),
                    outRows: rank, columns: hidden, rows: tileCount, inputIsHalf: preconverted)
            norm(pass, queryLow, weight: views.queryNorm, width: rank, rows: tileCount)
            round(pass, queryLow, width: rank, rows: tileCount)
            project(pass, views.queryUp, input: queryLow, output: query, outRows: heads * headDim,
                    columns: rank, rows: tileCount)
            rotate(pass, query, table: (table, tableOffset), heads: heads, headDim: headDim, rows: tileCount)

            if isIndex, let source = views.source, let indexQuery = views.indexQuery, let weights = views.indexWeights {
                if indexed {
                    pass = try index(indexQuery, weights: weights, source: state.sources[source], layer: layer,
                                     totalRows: rows, tileStart: tileStart, tileCount: tileCount,
                                     startPosition: startPosition, pass: pass)
                }
                kernels.threads(pass, "ds_attention_slots",
                                [.buffer(selected, tileStart * deepseek.indexTopK * 4),
                                 .buffer(slots, tileStart * slotCount * 4),
                                 .u32(window), .u32(pooledSlots), .u32(ring),
                                 .u32(startPosition + tileStart), .u32(max(1, views.ratio)), .u32(indexed ? 1 : 0)],
                                grid: (slotCount, tileCount, 1))
            }

            var first = 0
            while first < tileCount {
                let count = min(perDispatch, tileCount - first)
                let queryOffset = first * heads * headDim * 4
                let slotOffset = (tileStart + first) * slotCount * 4
                if blockKernels {
                    kernels.groups(pass, "ds_attention_scores_block",
                                   [.buffer(query, queryOffset), .buffer(keys), .buffer(pooledRows),
                                    .buffer(slots, slotOffset), .buffer(scores), .u32(headDim), .u32(heads),
                                    .u32(slotCount), .u32(ring), .f32(Float(config.attentionScale))],
                                   grid: ((slotCount + 31) / 32, count), threads: heads)
                    kernels.groups(pass, "ds_attention_softmax",
                                   [.buffer(scores), .buffer(slots, slotOffset), views.sinks, .buffer(scoreTotals),
                                    .u32(heads), .u32(slotCount)], grid: (heads, count), threads: 256)
                    kernels.threads(pass, "ds_attention_mix_block",
                                    [.buffer(scores), .buffer(keys), .buffer(pooledRows),
                                     .buffer(slots, slotOffset), .buffer(scoreTotals), .buffer(attended, queryOffset),
                                     .u32(headDim), .u32(heads), .u32(slotCount), .u32(ring)],
                                    grid: (headDim / 8, heads / 8, count))
                    first += count
                    continue
                }
                kernels.threads(pass, "ds_attention_scores",
                                [.buffer(query, queryOffset), .buffer(keys), .buffer(pooledRows),
                                 .buffer(slots, slotOffset), .buffer(scores), .u32(headDim), .u32(heads),
                                 .u32(slotCount), .u32(ring), .f32(Float(config.attentionScale))],
                                grid: (slotCount, heads, count))
                kernels.groups(pass, "ds_attention_mix",
                               [.buffer(scores), .buffer(keys), .buffer(pooledRows),
                                .buffer(slots, slotOffset), views.sinks, .buffer(attended, queryOffset),
                                .u32(headDim), .u32(heads), .u32(slotCount), .u32(ring)],
                               grid: (heads, count), threads: 256)
                first += count
            }
            rotate(pass, attended, table: (table, tableOffset), heads: heads, headDim: headDim,
                   rows: tileCount, inverse: true)
            round(pass, attended, width: heads * headDim, rows: tileCount)
            projectGroups(pass, views.outputDown, rows: tileCount)
            round(pass, outputLow, width: low, rows: tileCount)
            project(pass, views.outputUp, input: (outputLow, 0), output: (output, tileStart * hidden * 4),
                    outRows: hidden, columns: low, rows: tileCount)
            tileStart += tileCount
        }
        return pass
    }

    /// The output projection's first half: each group of heads through its own
    /// block of the matrix.
    private func projectGroups(_ pass: InklingPass, _ matrix: Matrix, rows: Int) {
        let groups = deepseek.outputGroups, rank = deepseek.outputRank
        let width = config.numHeads * config.headDim / groups
        guard !likeDecode, let batched else {
            rowProducts(pass, "ds_mxfp8", weights: [.buffer(matrix.codes.0, matrix.codes.1), .buffer(matrix.scales.0, matrix.scales.1)],
                        input: (attended, 0), inputStride: groups * width * 4, output: (outputLow, 0),
                        outputStride: groups * rank * 4, sizes: [width, groups * rank, rank], outRows: groups * rank, rows: rows)
            return
        }
        kernels.threads(pass, "ds_split_groups_half",
                        [.buffer(attended), .buffer(halfInput), .u32(width), .u32(groups), .u32(rows)],
                        grid: (width, groups, rows))
        for group in 0..<groups {
            batched.encode(pass, fourBit: false,
                           codes: (matrix.codes.0, matrix.codes.1 + group * rank * width),
                           scales: (matrix.scales.0, matrix.scales.1 + group * rank * width / 32),
                           x: (halfInput, group * rows * width * 2), y: (groupedOutput, group * rows * rank * 4),
                           m: rows, n: rank, k: width)
        }
        kernels.threads(pass, "ds_merge_groups",
                        [.buffer(groupedOutput), .buffer(outputLow), .u32(rank), .u32(groups), .u32(rows)],
                        grid: (rank, groups, rows))
    }

    /// Appends the pooled rows and index keys this block completes.
    private func compress(_ pass: InklingPass, _ views: Compressor, sourceIndex: Int,
                          rows: Int, startPosition: Int) throws {
        let source = state.sources[sourceIndex]
        let headDim = config.headDim, keyDim = deepseek.indexHeadDim, ratio = source.ratio
        let first = startPosition / ratio, count = (startPosition + rows) / ratio - first
        dense(pass, views.values, input: normed, output: pooledRow, outRows: headDim, columns: config.hiddenSize, rows: rows)
        if let gate = views.gate, let pooling = source.pooling {
            dense(pass, gate, input: normed, output: pooledScore, outRows: headDim, columns: config.hiddenSize, rows: rows)
            let long = state.needsBlockRings(rows: rows)
            let ring = long ? scratch.blockRing : state.ringCapacity
            let used = long ? (values: scratch.blockValues, scores: scratch.blockScores) : pooling
            let left = long ? try state.blockRings().pooling[sourceIndex] : nil
            for (row, own, ringOfBlock, after) in [(pooledRow, pooling.values, used.values, left?.values),
                                                   (pooledScore, pooling.scores, used.scores, left?.scores)] {
                store(pass, row, into: ringOfBlock, half: false, width: headDim,
                      first: startPosition % ring, capacity: ring, rows: rows)
                guard let after else { continue }
                let window = config.slidingWindow
                copyRing(pass, own, into: ringOfBlock, words: headDim, before: startPosition, rows: startPosition % ratio)
                store(pass, row, skipping: rows - window, into: after, half: false, width: headDim,
                      first: (startPosition + rows - window) % state.ringCapacity, capacity: state.ringCapacity, rows: window)
            }
            guard count > 0 else { return }
            kernels.threads(pass, "ds_pool",
                            [.buffer(used.values), .buffer(used.scores), .buffer(pooledRow), .u32(headDim),
                             .u32(ratio), .u32(first), .u32(ring)], grid: (headDim, count, 1))
        }
        let table: MTLBuffer = ratio == 1 ? pooledTable : groupTable
        norm(pass, pooledRow, weight: views.norm, width: headDim, rows: count)
        // The key comes from the row before it is rotated.
        dense(pass, views.key, input: pooledRow, output: indexWeight, outRows: keyDim, columns: headDim, rows: count)
        norm(pass, indexWeight, weight: views.keyNorm, width: keyDim, rows: count)
        rotate(pass, indexWeight, table: table, heads: 1, headDim: keyDim, rows: count)
        round(pass, indexWeight, width: keyDim, rows: count, as: .fp4)
        store(pass, indexWeight, into: source.keys, half: true, width: keyDim,
              first: first, capacity: state.capacity, rows: count)
        rotate(pass, pooledRow, table: table, heads: 1, headDim: headDim, rows: count)
        round(pass, pooledRow, width: headDim, rows: count, as: .fp4Fine)
        store(pass, pooledRow, into: source.rows, half: true, width: headDim,
              first: first, capacity: state.capacity, rows: count)
    }

    /// Decides which pooled positions this layer and the ones after it attend
    /// to for one tile of rows (`tileStart..<(tileStart + tileCount)`).
    private func index(_ matrix: Matrix, weights: InklingArgument, source: DeepSeekSequenceState.Source,
                       layer: Int, totalRows: Int, tileStart: Int, tileCount: Int,
                       startPosition: Int, pass start: InklingPass) throws -> InklingPass {
        let count = (startPosition + totalRows) / source.ratio, limit = deepseek.indexTopK
        var pass = start
        let heads = deepseek.indexHeads, dim = deepseek.indexHeadDim
        project(pass, matrix, input: queryLow, output: indexQuery, outRows: heads * dim,
                columns: deepseek.queryRank, rows: tileCount)
        rotate(pass, indexQuery, table: (pooledTable, tileStart * deepseek.ropeHeadDim * 4),
               heads: heads, headDim: dim, rows: tileCount)
        round(pass, indexQuery, width: heads * dim, rows: tileCount, as: .fp4)
        dense(pass, weights, input: (normed, tileStart * config.hiddenSize * 4), output: (indexWeight, 0),
              outRows: heads, columns: config.hiddenSize, rows: tileCount)

        let choosesBlocks = layer == deepseek.candidateSourceLayer
        let usesBlocks = layer > deepseek.candidateSourceLayer && !candidates.isEmpty
        let scale = 1 / (Float(dim).squareRoot() * Float(heads).squareRoot())
        let perDispatch = max(1, scoreCapacity / count)
        nonisolated(unsafe) let chosen = selected.contents().assumingMemoryBound(to: Int32.self)
        nonisolated(unsafe) let values = scores.contents().assumingMemoryBound(to: Float.self)
        var first = 0
        while first < tileCount {
            let batch = min(perDispatch, tileCount - first), rowBase = tileStart + first
            let arguments: [InklingArgument] = [
                .buffer(indexQuery, first * heads * dim * 4), .buffer(indexWeight, first * heads * 4),
                .buffer(source.keys), .buffer(scores), .u32(heads), .u32(dim), .u32(count),
                .u32(startPosition + rowBase), .u32(source.ratio), .f32(scale)]
            if blockKernels {
                kernels.threads(pass, "ds_index_scores_block", arguments, grid: ((count + 3) / 4, batch, 1))
            } else {
                kernels.threads(pass, "ds_index_scores", arguments, grid: (count, batch, 1))
            }
            totalCb1Nanos &+= try commitAndWait(pass, as: .attention)
            pass = try InklingPass(context.queue)
            let (ratio, blockSize, blockLimit) = (source.ratio, deepseek.candidateBlockSize, deepseek.candidateTopBlocks)
            candidates.withUnsafeMutableBufferPointer { buffer in
                nonisolated(unsafe) let blocks = buffer
                DispatchQueue.concurrentPerform(iterations: batch) { offset in
                    let row = rowBase + offset, reachable = (startPosition + row + 1) / ratio
                    let rowScores = UnsafePointer(values + offset * count)
                    if choosesBlocks {
                        blocks[row] = DeepSeekIndexSelection.blocks(
                            scores: rowScores, reachable: reachable, limit: blockLimit, blockSize: blockSize)
                    }
                    DeepSeekIndexSelection.top(scores: rowScores, reachable: reachable, limit: limit,
                                               blocks: usesBlocks ? blocks[row] : nil, blockSize: blockSize,
                                               into: chosen + row * limit)
                }
            }
            first += batch
        }
        return pass
    }

    // MARK: Experts

    /// The routed experts of one row, best first, and their weights. The bias
    /// only affects which experts are chosen.
    private func route(_ logits: UnsafePointer<Float>, bias: [Float]) -> [(expert: Int, weight: Float)] {
        var best: [(expert: Int, score: Float, ranked: Float)] = []
        for expert in 0..<config.numExperts {
            let x = logits[expert]
            let score = (x > 20 ? x : log1pf(expf(x))).squareRoot()
            let ranked = score + bias[expert]
            guard best.count < config.topKExperts || ranked > best[best.count - 1].ranked else { continue }
            if best.count == config.topKExperts { best.removeLast() }
            best.insert((expert, score, ranked), at: best.firstIndex { ranked > $0.ranked } ?? best.count)
        }
        let total = best.reduce(Float(0)) { $0 + $1.score } + 1e-20
        return best.map { ($0.expert, $0.score / total * Float(deepseek.routedScale)) }
    }

    /// `route` for each of `rows` rows.
    private func routes(_ logits: UnsafePointer<Float>, rows: Int, bias: [Float]) -> [[(expert: Int, weight: Float)]] {
        guard rows > DeepSeekScratch.checkedRows else {
            return (0..<rows).map { route(logits + $0 * config.numExperts, bias: bias) }
        }
        var routed = [[(expert: Int, weight: Float)]](repeating: [], count: rows)
        routed.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let (target, logits) = (buffer, logits)
            DispatchQueue.concurrentPerform(iterations: rows) { row in
                target[row] = route(logits + row * config.numExperts, bias: bias)
            }
        }
        return routed
    }

    /// Scores the experts of `layer` on a guess of its input and commits
    /// `pass`: the input without what attention adds, or with `partial`, what
    /// the layer before it has made of it so far. That is `output` and those
    /// of the `pairs` rows in `down` that `here` marks.
    private func encodeGuess(_ pass: InklingPass, layer: Int, rows: Int, partial: (pairs: Int, here: [Float])? = nil) {
        let views = layers[layer], hidden = config.hiddenSize, streams = deepseek.streams
        for first in stride(from: 0, to: rows, by: scratch.tileRows) {
            let count = min(scratch.tileRows, rows - first)
            if let partial {
                kernels.threads(pass, "ds_partial_input",
                                [.buffer(stream, first * streams * hidden * 4),
                                 .buffer(mlpMix, first * streams * (streams + 2) * 4), .buffer(output, first * hidden * 4),
                                 .buffer(down), .buffer(gathered), .u32(hidden), .u32(streams), .u32(partial.pairs),
                                 .buffer(pairRow), .floats(partial.here)], grid: (hidden, count, 1))
            }
            norm(pass, partial == nil ? input : gathered, offset: partial == nil ? first * hidden * 4 : 0,
                 weight: views.mlpNorm, into: gathered, width: hidden, rows: count)
            dense(pass, views.router, input: (gathered, 0), output: (scratch.guessScores, first * config.numExperts * 4),
                  outRows: config.numExperts, columns: hidden, rows: count)
        }
        commit(pass, as: .routed)
    }

    /// Starts reading the experts that `encodeGuess` scored best.
    private func readGuessed(layer: Int, rows: Int) throws {
        let scores = scratch.guessScores.contents().assumingMemoryBound(to: Float.self)
        let routed = routes(scores, rows: rows, bias: layers[layer].routerBias)
        // Every row's best one, then every row's second, deduplicated in order.
        var votes: [Int: Int] = [:]
        var predicted: [Int] = []
        for rank in 0..<config.topKExperts {
            for row in routed {
                if votes[row[rank].expert] == nil { predicted.append(row[rank].expert) }
                votes[row[rank].expert, default: 0] += 1
            }
        }
        guard let pool else { return try model.adviseAllRoutedExperts(layer: layer, experts: predicted) }
        if !likeDecode {
            // Those most rows want. A prompt's experts are used in the order of
            // their numbers, so some buffers must be left for the first ones.
            predicted.sort { (votes[$0]!, $1) > (votes[$1]!, $0) }
            predicted = Array(predicted.prefix(max(1, pool.capacity - 6)))
        }
        try pool.expect(layer: layer, experts: predicted)
    }

    /// Guesses the experts of the layer after this one from everything but its
    /// attention and the last experts of this layer, which are still being
    /// read. Commits `pass`.
    private func guessNext(_ pass: InklingPass, layer: Int, rows: Int, partial: (pairs: Int, here: [Float])) throws {
        encodeGuess(pass, layer: layer + 1, rows: rows, partial: partial)
        pass.commandBuffer.waitUntilCompleted()
        // `settle` reports a failure.
        guard pass.commandBuffer.status == .completed else { return }
        try readGuessed(layer: layer + 1, rows: rows)
        guessedLayer = layer + 1
    }

    /// Gated product of one expert over `rows` rows of `input`, into `output`.
    private func expert(_ pass: InklingPass, fourBit: Bool, gate gateWeights: Matrix, up upWeights: Matrix,
                        down downWeights: Matrix, input: (MTLBuffer, Int), weights: InklingArgument?,
                        output: (MTLBuffer, Int), rows: Int, inputIsHalf: Bool = false) {
        let hidden = config.hiddenSize, intermediate = config.moeIntermediateSize
        let alreadyHalf: Bool
        if rows > 1, !likeDecode, batched != nil {
            if !inputIsHalf {
                kernels.threads(pass, "ds_to_half", [.buffer(input.0, input.1), .buffer(halfInput)],
                                grid: (rows * hidden, 1, 1))
            }
            alreadyHalf = true
        } else {
            alreadyHalf = false
        }
        for (matrix, target) in [(gateWeights, gate), (upWeights, up)] {
            product(pass, fourBit: fourBit, codes: matrix.codes, scales: matrix.scales, input: input,
                    output: (target, 0), outRows: intermediate, columns: hidden, rows: rows, inputIsHalf: alreadyHalf)
        }
        kernels.threads(pass, "ds_expert_activation",
                        [.buffer(gate), .buffer(up), weights ?? .buffer(pairWeight), .buffer(activation),
                         .u32(intermediate), .f32(Float(config.swigluLimit)),
                         .u32(weights == nil ? 0 : 1)], grid: (intermediate, rows, 1))
        round(pass, activation, width: intermediate, rows: rows)
        product(pass, fourBit: fourBit, codes: downWeights.codes, scales: downWeights.scales, input: (activation, 0),
                output: output, outRows: hidden, columns: intermediate, rows: rows)
    }

    /// Routes every row, reads the experts they chose, and encodes the
    /// feed-forward block, which leaves its sum in `output`.
    private func experts(layer: Int, views: LayerViews, rows: Int) async throws -> InklingPass {
        // The shared expert needs no reads, so it runs while the others arrive.
        let hidden = config.hiddenSize
        var pass = try InklingPass(context.queue)
        var sharedFirst = 0
        while sharedFirst < rows {
            let count = min(scratch.tileRows, rows - sharedFirst)
            expert(pass, fourBit: false, gate: views.sharedGate, up: views.sharedUp, down: views.sharedDown,
                   input: (normed, sharedFirst * hidden * 4), weights: nil,
                   output: (output, sharedFirst * hidden * 4), rows: count)
            sharedFirst += count
        }
        commit(pass, as: .shared)
        let shared = pass.commandBuffer
        pass = try InklingPass(context.queue)

        let logits = routerScores.contents().assumingMemoryBound(to: Float.self)
        let routed = routes(logits, rows: rows, bias: views.routerBias)
        afterRouting?(layer, routed.map { $0.map(\.expert) })
        var byExpert: [Int: [(row: Int, weight: Float)]] = [:]
        for (row, choices) in routed.enumerated() {
            for choice in choices { byExpert[choice.expert, default: []].append((row, choice.weight)) }
        }
        let rowIndex = pairRow.contents().assumingMemoryBound(to: UInt32.self)
        let weights = pairWeight.contents().assumingMemoryBound(to: Float.self)
        var groups: [(expert: Int, start: Int, count: Int)] = []
        var cursor = 0
        for expert in byExpert.keys.sorted() {
            let pairs = byExpert[expert]!
            groups.append((expert, cursor, pairs.count))
            for pair in pairs {
                rowIndex[cursor] = UInt32(pair.row)
                weights[cursor] = pair.weight
                cursor += 1
            }
        }

        func routedExpert(_ blob: (MTLBuffer, Int), input: (MTLBuffer, Int), start: Int, output: (MTLBuffer, Int),
                          rows: Int, inputIsHalf: Bool = false) {
            func matrix(_ codes: Int, _ scales: Int) -> Matrix {
                Matrix(codes: (blob.0, blob.1 + codes), scales: (blob.0, blob.1 + scales))
            }
            expert(pass, fourBit: true, gate: matrix(offsets.gate, offsets.gateScales),
                   up: matrix(offsets.up, offsets.upScales), down: matrix(offsets.down, offsets.downScales),
                   input: input, weights: .buffer(pairWeight, start * 4), output: output, rows: rows,
                   inputIsHalf: inputIsHalf)
        }
        /// Computes one expert over the rows that chose it.
        func compute(_ group: (expert: Int, start: Int, count: Int), _ blob: (MTLBuffer, Int), output: (MTLBuffer, Int)) {
            if rows > 1 {
                kernels.threads(pass, "ds_gather_rows",
                                [.buffer(normed), .buffer(pairRow, group.start * 4), .buffer(gathered), .u32(hidden)],
                                grid: (hidden, group.count, 1))
            }
            routedExpert(blob, input: (rows > 1 ? gathered : normed, 0), start: group.start, output: output,
                         rows: group.count)
        }
        func add(_ group: (expert: Int, start: Int, count: Int), from output: (MTLBuffer, Int)) {
            kernels.threads(pass, "ds_scatter_add",
                            [.buffer(output.0, output.1), .buffer(pairRow, group.start * 4), .buffer(self.output),
                             .u32(hidden)], grid: (hidden, group.count, 1))
        }
        func encode(_ batch: ArraySlice<(expert: Int, start: Int, count: Int)>, _ blobs: [(MTLBuffer, Int)]) {
            for (group, blob) in zip(batch, blobs) {
                var offset = 0
                while offset < group.count {
                    let sub = min(scratch.tileRows, group.count - offset)
                    let start = group.start + offset
                    let index = InklingArgument.buffer(pairRow, start * 4)
                    if rows > 1 {
                        if sub > 1, !likeDecode, batched != nil {
                            kernels.threads(pass, "ds_gather_rows_half",
                                            [.buffer(normed), index, .buffer(halfInput), .u32(hidden)],
                                            grid: (hidden, sub, 1))
                            routedExpert(blob, input: (gathered, 0), start: start, output: (down, 0),
                                         rows: sub, inputIsHalf: true)
                        } else {
                            kernels.threads(pass, "ds_gather_rows",
                                            [.buffer(normed), index, .buffer(gathered), .u32(hidden)],
                                            grid: (hidden, sub, 1))
                            routedExpert(blob, input: (gathered, 0), start: start, output: (down, 0), rows: sub)
                        }
                    } else {
                        routedExpert(blob, input: (normed, 0), start: start, output: (down, 0), rows: sub)
                    }
                    kernels.threads(pass, "ds_scatter_add", [.buffer(down), index, .buffer(output), .u32(hidden)],
                                    grid: (hidden, sub, 1))
                    offset += sub
                }
            }
        }

        if let pool {
            // Each expert runs soon after it is here, so the GPU has little left
            // to do once the last one is, and its buffer goes on to the next
            // read. Decode takes them as they come and keeps their outputs apart,
            // to add them in the order of their numbers. A prompt has no room
            // for that and takes them in that order.
            let reading = try pool.start(layer: layer, experts: groups.map(\.expert), anyOrder: likeDecode)
            expertStream = reading
            // Asking for the next layer's experts while the last ones of this
            // layer are read leaves the SSD no pause between them.
            let guesses = guessesExperts && layer + 1 < config.numLayers
                && model.residentBuffers.denseLayerIsReady(layer + 1)
            let late = likeDecode ? 1 : min(8, pool.capacity / 8)
            var here = [Float](repeating: 0, count: likeDecode ? cursor : 1)
            var left = groups.count
            while left > 0 {
                if rows > 1 { try Task.checkCancellation() }
                let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                var limit = likeDecode ? left : max(1, min(8, pool.capacity / 4))
                if guesses, left > late { limit = min(limit, left - late) }
                let ready = try pool.next(reading, limit: limit, anyOrder: likeDecode)
                noteRead(since: start)
                for (index, buffer) in ready {
                    let group = groups[index]
                    if likeDecode {
                        compute(group, (buffer, 0), output: (down, group.start * hidden * 4))
                        for pair in group.start..<(group.start + group.count) { here[pair] = 1 }
                    } else {
                        encode([group], [(buffer, 0)])
                    }
                }
                let used = ready.map(\.index)
                pass.commandBuffer.addCompletedHandler { _ in pool.release(reading, used) }
                left -= ready.count
                guard left > 0 else { break }
                if guesses, left <= late, guessedLayer != layer + 1 {
                    try guessNext(pass, layer: layer, rows: rows, partial: (likeDecode ? cursor : 0, here))
                } else {
                    commit(pass)
                }
                pass = try InklingPass(context.queue)
            }
            if likeDecode { for group in groups { add(group, from: (down, group.start * hidden * 4)) } }
            if model.stagesDenseLayers { finishDenseLayer(layer, after: shared) }
            noteReads(pool)
            return pass
        }

        // Mapped layer files stay bound, so a block's reads share a command
        // buffer; slots are reused, so each batch runs before the next read.
        let mapped = try model.routedExpertsAreMapped(layer: layer)
        let size = max(1, model.routedExpertCacheSlotCount(layer: layer) ?? config.topKExperts)
        var next = 0
        while next < groups.count {
            let batch = groups[next..<min(groups.count, next + size)]
            if next > 0, !mapped {
                totalCb2Nanos &+= try commitAndWait(pass)
                pass = try InklingPass(context.queue)
            }
            let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            guard let plan = try model.planRoutedExperts(layer: layer, experts: batch.map(\.expert)) else {
                throw ModelError.indexCorrupt(detail: "DeepSeek layer \(layer) could not plan its experts")
            }
            let blobs = try await model.fetchRoutedExperts(plan: plan)
            noteRead(since: start)
            totalRoutedExpertReads &+= UInt64(plan.misses.count)
            totalRoutedExpertCacheMisses &+= UInt64(plan.misses.count)
            totalRoutedExpertCacheHits &+= UInt64(plan.hits)
            if let bytes = try? model.routedExpertAdviceByteEstimate(layer: layer, missCount: plan.misses.count) {
                totalRoutedExpertBytes &+= bytes
            }
            encode(batch, blobs.map { ($0.buffer, Int($0.offset)) })
            next += batch.count
        }
        return pass
    }

    private func noteReads(_ pool: DeepSeekExpertPool) {
        let metrics = pool.readMetrics
        totalRoutedExpertReads = metrics.demandReads
        totalRoutedExpertBytes = metrics.demandBytes
        totalRoutedExpertCacheMisses = metrics.demandReads
        totalRoutedExpertCacheHits = metrics.demandRequests - metrics.demandReads
    }

    private func noteRead(since start: UInt64) {
        let nanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start
        totalIoNanos &+= nanos
        prefillClock.expertRead(nanos: nanos)
    }
}
