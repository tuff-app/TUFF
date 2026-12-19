import Foundation
import Metal
import os

public final class RealForwardRunner: ChunkedPrefillRunner, MultimodalPrefillRunner, ContextWindowReporting, ContinuableLogitProducer, SpeculativeVerificationRunner, MTPDraftingRunner, PrefillHeadSkippingRunner, @unchecked Sendable {
    private struct LayerSharedExpertProjections {
        let gate: SharedExpertInt8Proj
        let up: SharedExpertInt8Proj
        let down: SharedExpertInt8Proj
        /// Gemma-only post_feedforward_layernorm_1; nil when the arch has no
        /// FFN sandwich norms.
        let postF1: TensorView?
        /// Qwen-only [1, hidden] scalar gate on the shared expert branch.
        let scalarGate: TensorView?
    }

    private let model: Model
    private let ctx: MetalContext
    private let kv: KVCacheManager?
    private let cfg: ArchConfig

    /// A dense model's decode command buffers keep one serial compute
    /// encoder open instead of one per dispatch. Same kernels in the same
    /// order, so the output is unchanged. On Gemma 4 12B QAT this took
    /// 19.5% off the token time; on the mixture-of-experts models it
    /// measured neutral, so they keep one encoder per dispatch.
    /// `TUFF_DECODE_SHARED_ENCODER=off` restores one encoder per dispatch.
    static let decodeSharedEncoder: Bool =
        ProcessInfo.processInfo.environment["TUFF_DECODE_SHARED_ENCODER"]?.lowercased() != "off"

    /// This runner's copy of the switch above, so a test can compare both
    /// settings in one process.
    var decodeSharedEncoderEnabled = RealForwardRunner.decodeSharedEncoder

    /// Submit the shared branch and the lookahead router before waiting on the
    /// real router, and speculatively run cached predicted experts. On by
    /// default; `TUFF_EARLY_EXPERT_PREFETCH=off` restores the old path. The
    /// instance copy lets a test compare both paths in one process.
    static let earlyExpertPrefetchEnabled: Bool = {
        let value = ProcessInfo.processInfo.environment["TUFF_EARLY_EXPERT_PREFETCH"]?.lowercased()
        return value != "off" && value != "0" && value != "false"
    }()
    var earlyExpertPrefetch = RealForwardRunner.earlyExpertPrefetchEnabled
    /// The lookahead plan is made after the next layer's command buffer is
    /// committed, not right after this layer's fetch. Part of the on path;
    /// a test can turn it off to compare the two timings.
    var plansAfterNextCommit = true
    /// Test-only: force the next-layer prediction so a wrong guess can be
    /// checked against the ordinary path.
    var debugPredictedExpertsOverride: [Int]?
    private(set) var debugEarlyGuessUses = 0
    /// Predicted experts a test wants treated as still on disk. A small test
    /// model sits in the file cache whole, so none of its experts ever are.
    var debugUnreadExperts: Set<Int> = []
    struct RoutedGuess {
        let layer: Int
        let experts: [Int]
        let ready: [UInt32]
        let buffers: [MTLBuffer]
    }
    private lazy var guessActs: MTLBuffer = ctx.device.makeBuffer(length: moeActs.length, options: .storageModeShared)!
    private lazy var guessSlots: MTLBuffer = ctx.device.makeBuffer(length: moeHitActiveSlots.length, options: .storageModeShared)!
    /// See `RMSNorm.residualAddFusedEnabled`.
    var residualAddFusedEnabled: Bool {
        get { rms.residualAddFusedEnabled }
        set { rms.residualAddFusedEnabled = newValue }
    }
    /// Fused residual-add norm dispatches encoded so far, for tests.
    var residualAddFusedDispatches: Int { rms.residualAddFusedDispatches }
    /// The INT8 decode GEMVs' ushort path, for the shared or dense MLP and
    /// the shared-expert gate. See `DequantInt8GEMV.u16Enabled`.
    var int8U16Enabled: Bool {
        get { shared.int8U16Enabled || (int8ScalarGate?.u16Enabled ?? false) }
        set {
            shared.int8U16Enabled = newValue
            int8ScalarGate?.u16Enabled = newValue
        }
    }
    /// INT8 decode dispatches encoded on the ushort path so far.
    var int8U16Dispatches: Int { shared.int8U16Dispatches + (int8ScalarGate?.u16Dispatches ?? 0) }

    // Kernels
    private let embedInt4: EmbedLookupInt4
    private let flintEmbedding: FlintEmbedding?
    private let flintResidual: FlintResidual?
    private let flintRouter: FlintRouter?
    private let flintFiniteLogits: FlintFiniteLogits?
    private let rms: RMSNorm
    private let int4: DequantInt4GEMV
    private let flintInt8: DequantInt8GEMV?
    private let attention: Attention
    private let shared: SharedExpertRuntime
    private let moe: MoE?
    private let fusionHead: LMHeadChainInt4
    private lazy var greedyArgmax: FP16Argmax = try! FP16Argmax(context: ctx)
    /// Gemma 4 verification's routed experts, built on first verification:
    /// the decode step's per-token arithmetic, one fetch per tile.
    private var verifyRouted: (kernels: MoEVerifyRows, acts: MTLBuffer, partials: MTLBuffer)?
    private func verifyRoutedKernels() throws -> (kernels: MoEVerifyRows, acts: MTLBuffer, partials: MTLBuffer) {
        if let verifyRouted { return verifyRouted }
        let routes = Self.maximumVerifyRows * cfg.topKExperts
        guard let acts = ctx.device.makeBuffer(
                length: routes * cfg.moeIntermediateSize * MemoryLayout<Float16>.stride,
                options: .storageModePrivate),
              let partials = ctx.device.makeBuffer(
                length: routes * cfg.hiddenSize * MemoryLayout<Float>.stride,
                options: .storageModePrivate) else {
            throw ModelError.residentBufferWrapFailed
        }
        let made = (try MoEVerifyRows(context: ctx,
                                      siluActivation: cfg.hiddenActivation == "silu",
                                      d: UInt32(cfg.hiddenSize),
                                      f: UInt32(cfg.moeIntermediateSize),
                                      topKExperts: cfg.topKExperts,
                                      groupSize: cfg.int4GroupSize),
                    acts, partials)
        verifyRouted = made
        return made
    }
    private static let maximumVerifyRows = 8
    private let fusedQKVGEMV: FusedQKVGEMV
    private let fusedQKVEpilogue: FusedQKVEpilogue
    private let fusedPostAttentionSetup: FusedPostAttentionSetup
    private let fusedTail: FusedLayerTail

    // Qwen 3.6 kernels. Nil on architectures that never dispatch them.
    private let elementwise: Elementwise?
    private let gdn: GDN?
    private let prism: PrismProjection?
    private let prismGDN: PrismGDN?
    private let prismToken: MTLBuffer?
    private let gdnState: GDNStateManager?
    private let rope: RoPE?
    private let perLayerEmbeddingKernel: PerLayerEmbedding?
    private let int8ScalarGate: DequantInt8GEMV?
    /// Difference between Qwen's logical multimodal RoPE position and the
    /// physical KV index. It remains zero for text-only and every Gemma run.
    private var qwenMultimodalRopeDelta: Int32 = 0
    private let qwenSparseAttention: QwenSparseAttention?

    // Prefill kernels. These are initialized once per runner so the chunk path
    // cannot accidentally rebuild PSOs inside a per-layer loop.
    private let prefillEmbed: PrefillEmbedLookupInt4
    private let prefillHyperConnection: PrefillHyperConnection?
    private let prefillRMS: PrefillRMSNorm
    private let prefillQMM: PrefillInt4QMM
    /// Batched MPP projections at the checkpoint's INT4 group (64, or 32 for
    /// Qwen 3.8 Flash Next). Nil where MSL 4 tensors are unavailable.
    private let prefillMPPAffine: MPPPrefillAffineQMM?
    /// Lets ordinary MoE prefill overlap the shared expert with routed
    /// preparation. Off by default; see `SharedExpertOverlapPolicy`.
    private let sharedExpertOverlap: SharedExpertOverlapPolicy
    /// Test-only view of each layer's routed MoE prefill phase. A throw from it
    /// is treated like a failure at that step. Nil in production.
    var routedPhaseObserver: ((PrefillRoutedPhaseStep) throws -> Void)?
    /// Test-only fault injection after a decode read is registered.
    var decodeLookaheadObserver: ((DispatchGroup) throws -> Void)?
    private let prefillQKVEpilogue: PrefillQKVEpilogue
    private let prefillAttention: PrefillAttention
    private let prefillPostAttention: PrefillPostAttentionSetup
    private let prefillRouter: PrefillRouter
    private let prefillSharedExpert: PrefillSharedExpert
    private let prefillGroupedMoE: PrefillGroupedRoutedMoE
    /// Routed experts as batched MPP projections, with its bounded scratch.
    /// Nil on dense models and where MPP is unavailable, which keeps the
    /// per-pair kernels.
    private let prefillBatchedRouted: PrefillBatchedRoutedExperts?
    private let prefillBatchedRoutedScratch: PrefillBatchedRoutedExperts.Scratch?
    private let prefillMoE: PrefillMoE
    private let prefillLayerTail: PrefillLayerTail
    private let prefillFinalRowHead: PrefillFinalRowHeadInt4

    // Scratch — preallocated per spec'd D / F / vocab.
    private let hidden: MTLBuffer        // [D] FP16, or [streams * D] for qwen4_exp
    private let normed: MTLBuffer        // [D] FP16, or [streams * D] for qwen4_exp
    // Qwen4-Exp hyper-connection scratch. Nil for every single-stream
    // architecture, which is all of them but this one.
    private let hyperConnection: HyperConnection?
    private let hcMixed: MTLBuffer?      // [D] FP16, the block's input
    private let hcLowRank: MTLBuffer?    // [lowRank] FP16
    /// One token's hyper-connection read in three dispatches instead of six.
    /// `TUFF_HC_FUSED=off` keeps the separate kernels, for comparison.
    private let hcFusedRead: Bool
    /// Speculative verification shares weight reads across its rows
    /// (`DequantInt4GEMV.encodeRows`). `TUFF_VERIFY_SHARED_READS=off` restores
    /// one GEMV per row for comparison.
    private let verifySharedWeightReads =
        ProcessInfo.processInfo.environment["TUFF_VERIFY_SHARED_READS"] != "off"
    private let hcMixUp: MTLBuffer?      // [streams * D] FP16
    private let hcInject: MTLBuffer?     // [streams] FP16, pre-sigmoid
    // Qwen4-Exp n-gram per-layer embedding, on one layer of the model.
    private let ngramPLE: NgramPLE?
    private let ngramRows: NgramRowIndex?
    private let ngramTable: NgramTableReader?
    private let ngramQueue = DispatchQueue(label: "tuff.ngram-rows", qos: .userInitiated)
    private let pleEmbedding: MTLBuffer?   // [embedDim] FP16
    private let pleKeys: MTLBuffer?        // [streams * D] FP16
    private let pleValues: MTLBuffer?      // [D] FP16
    private let pleQueries: MTLBuffer?     // [streams * D] FP16
    private let pleGated: MTLBuffer?       // [streams * D] FP16
    private let pleNormed: MTLBuffer?      // [streams * D] FP16
    private let pleConvOut: MTLBuffer?     // [streams * D] FP16
    /// `(taps - 1) * dilation + 1` rows of `streams * D`, the last being the
    /// current token. Carried across tokens so decode sees what prefill saw.
    private let pleConvHistory: MTLBuffer?
    /// Tokens the n-gram hash needs from before this call.
    private var ngramContext: [Int32] = []

    /// What an attention or feed-forward block reads.
    ///
    /// For a single-stream architecture this is the normalized residual, as it
    /// always was. With hyper-connections the residual is `streams` wide and
    /// the block consumes the mixture of them instead, which is one stream
    /// wide — so every block below stays width-correct without knowing which
    /// architecture it is running under.
    private var blockInput: MTLBuffer { hcMixed ?? normed }

    /// What the feed-forward block reads: the router, the shared expert and
    /// routed phase 1 all take the same vector. With hyper-connections that is
    /// the feed-forward mixture; otherwise the post-attention norm's output.
    private var ffnInput: MTLBuffer { hcMixed ?? routedX }

    /// Test-only window onto the residual, so a forward pass that goes wrong
    /// can be bisected a layer at a time rather than inferred from its logits.
    var debugResidual: MTLBuffer { hidden }

    private var sharedGateBeforeHalf: Bool {
        cfg.variant == .ornith15_397B && model.sharedExpertWeightBits == 4
    }

    /// Test-only: called with the index of the layer about to run, and once
    /// more with `numLayers`, after every command already encoded for the
    /// token has completed — so `debugResidual` holds that layer's input. A
    /// per-layer trace is the only practical way to bisect a 48-layer forward
    /// against a reference, and setting this forces one commit per layer, so
    /// nothing but a diagnostic should install it.
    var debugLayerSink: ((Int) -> Void)?
    /// Diagnostic observer invoked after router readback, before expert fetch.
    var debugRouterSink: ((Int, [Int]) -> Void)?

    /// Test-only: the chunk path's twin of `debugLayerSink`, called with the
    /// index of the layer just finished and that layer's output for the
    /// chunk's last token — directly comparable to what `debugLayerSink`
    /// reports at the same position on the decode path.
    var debugChunkLayerSink: ((Int, [Float]) -> Void)?
    private let attnOut: MTLBuffer       // [N_HEADS * head_dim] FP16
    private let qScratch: MTLBuffer      // [N_HEADS * head_dim] FP16
    private let kStage: MTLBuffer        // [max KV heads * head_dim] FP16, current token
    private let vStage: MTLBuffer        // [max KV heads * head_dim] FP16, current token
    private let oOut: MTLBuffer          // [D] FP16
    private let h1Buf: MTLBuffer         // [D] FP16 (dense MLP output)
    private let h2Buf: MTLBuffer         // [D] FP16 (routed output)
    private let routedX: MTLBuffer       // [D] FP16 (pre_feedforward_layernorm_2 output)
    private let denseX: MTLBuffer        // [D] FP16 (pre_feedforward_layernorm output)
    private let denseScratchGate: MTLBuffer // [F=2112] FP16
    private let denseScratchUp: MTLBuffer   // [F=2112] FP16
    private let denseScratchAct: MTLBuffer  // [F=2112] FP16
    private let routerInput: MTLBuffer   // [D] FP16 (rmsnorm_no_scale(h))
    private let zeroResidual: MTLBuffer  // [D] FP16 zeros — for routed branch base
    private let outIndices: MTLBuffer    // [topK] UInt32
    private let outWeights: MTLBuffer    // [topK] FP16
    /// Decode lookahead: the next layer's predicted experts, read ahead.
    private var lookahead = ExpertLookahead()
    /// `TUFF_EXPERT_LOOKAHEAD=staged`: the one staging buffer, made on first
    /// use from the first slot layer's streamer. See `StagedExpertRead`.
    private var stagedRead: StagedExpertRead?
    /// Set when no slot layer could make a staging buffer, so it is not retried.
    private var stagedReadUnavailable = false
    private lazy var lookaheadIndices: MTLBuffer = ctx.device.makeBuffer(
        length: max(1, cfg.topKExperts) * MemoryLayout<UInt32>.stride,
        options: .storageModeShared)!
    private lazy var lookaheadWeights: MTLBuffer = ctx.device.makeBuffer(
        length: max(1, cfg.topKExperts) * MemoryLayout<Float16>.stride,
        options: .storageModeShared)!
    /// Reads each prefill layer's routed experts, and the next layer's
    /// predicted ones, into the file cache ahead of the tile fetches. A
    /// 20-token prompt on Gemma 4 26B A4B reads 1,407 experts (4.7 GB), and
    /// one tile's fetch at a time reached 1.5 GB/s of an SSD that does
    /// 3.5 GB/s with several reads in flight. On a 16 GB M2: Qwen 3.6 35B
    /// short prompts 1.35x and a 1,040-token prompt 22.5 -> 16.7 s; Ornith
    /// 1.5 35B 1.33x and 25.2 -> 17.5 s; Gemma 4 26B 1.13x and 1.34x; greedy
    /// output unchanged. `TUFF_PREFILL_READAHEAD=off` turns it off.
    private let prefillReadsAhead =
        ProcessInfo.processInfo.environment["TUFF_PREFILL_READAHEAD"] != "off"
    private static let prefillWholeLayerReadAhead =
        ProcessInfo.processInfo.environment["TUFF_PREFILL_WHOLE_LAYER_READAHEAD"] != "off"

    /// Prefill lookahead: layer L+1's router output for every prompt row.
    private var prefillLookaheadRoutes: (ids: MTLBuffer, weights: MTLBuffer)?
    private func prefillLookaheadBuffers(ids: MTLBuffer, weights: MTLBuffer) -> (ids: MTLBuffer, weights: MTLBuffer)? {
        if let existing = prefillLookaheadRoutes, existing.ids.length >= ids.length,
           existing.weights.length >= weights.length { return existing }
        guard let newIDs = ctx.device.makeBuffer(length: ids.length, options: .storageModeShared),
              let newWeights = ctx.device.makeBuffer(length: weights.length, options: .storageModeShared)
        else { return nil }
        prefillLookaheadRoutes = (newIDs, newWeights)
        return prefillLookaheadRoutes
    }

    /// Decode lookahead counters for TUFF_PHASES.
    public var lookaheadPrecision: Double { lookahead.precision }
    public var lookaheadReadsIssued: Int { lookahead.readsIssued }
    var exposedPrefetchWaitNanos: UInt64 { lookahead.exposedWaitNanos }
    var expertReadMetrics: ExpertReadMetrics { model.expertReadMetrics }
    public var lookaheadEnabled: Bool { lookahead.enabled && !model.stagesDenseLayers }
    /// Staged reads started and adopted, or nil unless lookahead is staged.
    public var lookaheadStagedReads: (reads: Int, adopted: Int)? {
        lookahead.staged ? (stagedRead?.readsIssued ?? 0, stagedRead?.adopted ?? 0) : nil
    }

    /// The staging buffer's owner, made on first use from `streamer`.
    private func stagedRead(for streamer: PreadExpertStreamer) -> StagedExpertRead? {
        if let stagedRead { return stagedRead }
        guard !stagedReadUnavailable else { return nil }
        // A mapped layer has no slots, and an allocation failure only costs
        // the head start: either way decode runs as with lookahead off.
        guard let staging = (try? streamer.makeStagingBuffer()) ?? nil else {
            stagedReadUnavailable = true
            return nil
        }
        stagedRead = StagedExpertRead(staging: staging)
        return stagedRead
    }
    // Persistent MoE scratch, allocated once; about 56 KiB at production shape.
    private let moeActs: MTLBuffer       // [topK * FmoE] FP16
    private let moeHitActiveSlots: MTLBuffer // [topK] UInt32
    private let moeMissActiveSlots: MTLBuffer // [topK] UInt32
    private let greedyTokenBuf: MTLBuffer // 4 B UInt32 fused-head output
    private let speculativeTokenBuffer: MTLBuffer // bounded candidate IDs
    private let speculativeTargetTokenBuf: MTLBuffer // one argmax per candidate row
    // Qwen 3.6 decode scratch (nil on architectures that never use it).
    private let qPackedScratch: MTLBuffer?   // [2 * N_HEADS * head_dim] packed [q ; gate]
    private let attnGateScratch: MTLBuffer?  // [N_HEADS * head_dim]
    private let gdnQKVRaw: MTLBuffer?        // [qkvDim] raw in_proj_qkv output
    private let gdnConvOut: MTLBuffer?       // [qkvDim] conv + SiLU output
    private let gdnZ: MTLBuffer?             // [valueDim]
    private let gdnA: MTLBuffer?             // [numVHeads]
    private let gdnB: MTLBuffer?             // [numVHeads]
    private let gdnY: MTLBuffer?             // [valueDim] delta-rule output
    private let gdnOut: MTLBuffer?           // [valueDim] gated-norm output
    private let sharedScalarGateBuf: MTLBuffer? // [1] shared-expert gate logit
    private let pleIdentity: MTLBuffer?       // [numLayers * P] token PLE lookup
    private let pleContext: MTLBuffer?        // [numLayers * P] context projection
    private let pleLayer: MTLBuffer?          // [P] selected, combined PLE row
    private let pleGate: MTLBuffer?           // [P] mapping gate / activation
    /// BF16 ones over [numExperts]; neutral per_expert_scale when the router
    /// has no auxiliary scale tensors.
    private let onesPerExpertScale: MTLBuffer?
    private var prefillChunkState = PrefillChunkCommitState()
    /// Flint prefill chunk scratch; allocated on first chunked prefill.
    fileprivate var flintPrefill: FlintBatchedPrefillState?
    /// Test-only: (layer, first position, rows x topK expert ids) per prefill chunk layer.
    var debugFlintPrefillRouteSink: ((Int, Int, [UInt32]) -> Void)?
    private var prefillClock = PrefillPhaseClock()
    public var prefillPhaseTimes: PrefillPhaseTimes { prefillClock.times }
    private var prefillScratch: PrefillChunkScratchBuffers?
    /// Largest text chunk the KV ring was sized for at load. A later request
    /// for more is run at this size rather than refused mid-prefill.
    private let prefillTextChunkCapacity: Int
    private var speculativeStartPosition: Int?
    private var speculativeProcessedTokens = 0
    /// Recurrent state (Gated DeltaNet, n-gram history) has no position to
    /// rewind, so a hybrid model's block starts from a checkpoint. A partial
    /// accept restores it and replays the accepted tokens. The storage is
    /// reused from block to block.
    private var speculativeCheckpoint: RunnerStateSnapshot?
    private var speculativeCheckpointPending = false
    private var collectingSpeculativeMetrics = false
    private var speculativeExpertReads: UInt64 = 0
    private var speculativeExpertBytes: UInt64 = 0
    private var speculativeExpertCacheHits: UInt64 = 0
    private var speculativeExpertCacheMisses: UInt64 = 0
    private var speculativeTargetCommandBuffers: UInt64 = 0
    /// Per-row state and journal of a hyper-connection verification block.
    /// See `runHyperConnectionRows`.
    private var hcVerify: HyperConnectionVerifyScratch?
    /// Test-only: false makes a partial accept replay its rows instead.
    var debugUsesHyperConnectionJournal = true

    private static let rdadviseBoundedMissCap = 12
    private static let rdadviseBoundedMaxCallNanos: UInt64 = 250_000
    private static let rdadviseAdaptiveMissCap = 12
    private static let rdadviseAdaptiveByteCap: UInt64 = 384 * 1_048_576
    private static let rdadviseAdaptiveSlowCallNanos: UInt64 = 1_000_000
    private static let prefillRoutedTileSchedulerConfig = PrefillRoutedTileSchedulerConfig()
    private static let prefillNgramBatch =
        ProcessInfo.processInfo.environment["TUFF_PREFILL_NGRAM_BATCH"] != "off"
    private static let prefillMappedPipeline =
        ProcessInfo.processInfo.environment["TUFF_PREFILL_MAPPED_PIPELINE"] != "off"
    private static let prefillMappedTileExperts = max(
        8, min(128, Int(ProcessInfo.processInfo.environment["TUFF_PREFILL_MAPPED_TILE_EXPERTS"] ?? "") ?? 32))
    private static let prefillChainTail =
        ProcessInfo.processInfo.environment["TUFF_PREFILL_CHAIN_TAIL"] != "off"
    private static let verifyAsyncReadAhead =
        ProcessInfo.processInfo.environment["TUFF_VERIFY_ASYNC_READAHEAD"] != "off"

    /// Per-layer `router.scale * D^-0.5` pre-folded into one BF16 buffer
    /// allocation per layer. ~168 KB total at 30 layers × 2816 BF16 — bounded
    /// host work done once at init.
    private let effectiveScaleBuffers: [MTLBuffer]
    private let sharedExpertProjections: [LayerSharedExpertProjections?]

    public let maxContext: Int

    /// Per-instance head and RDADVISE modes. The fused head (default) skips the
    /// 512 KB logits write and leaves a greedy argmax in `lastGreedyToken`;
    /// callers that sample from the logits buffer (non-greedy configs) must
    /// either pass `forceLogitsHead: true` or turn the fused head off for the
    /// request with `selectHead(pureGreedy:)`, or they read a never-written
    /// buffer.
    private let fusedGreedyHeadAvailable: Bool
    /// Both heads are built at load, so one runner can serve a greedy request
    /// and then a sampled one. The head writes no KV, so saved state carries
    /// over between them.
    private var fusedGreedyHeadSelected = true
    private var useFusedGreedyHead: Bool { fusedGreedyHeadAvailable && fusedGreedyHeadSelected }
    private let prefillAttentionPath: RuntimePrefillAttentionPath
    public let rdadviseEnabled: Bool
    public let rdadvisePolicyMode: RDAdvicePolicyMode
    private var rdadviseSkipUntilPosition: Int = -1
    private var rdadviseAdaptiveState: RDAdviceAdaptivePolicyState
    private var rdadviseAdaptivePosition: Int = -1
    private var rdadviseAdaptivePositionBytes: UInt64 = 0
    /// The shared-expert overlap follows `TUFF_SHARED_EXPERT_OVERLAP`, read
    /// once here; see `SharedExpertOverlapPolicy`.
    public convenience init(model: Model, context: MetalContext, maxContext: Int,
                            runtimeConfiguration: RuntimeConfiguration = .production) throws {
        let environment = ProcessInfo.processInfo.environment
        try self.init(model: model, context: context, maxContext: maxContext,
                      runtimeConfiguration: runtimeConfiguration,
                      sharedExpertOverlap: SharedExpertOverlapPolicy(
                        environment: environment,
                        variant: model.config.variant))
    }

    init(model: Model, context: MetalContext, maxContext: Int,
         runtimeConfiguration: RuntimeConfiguration,
         sharedExpertOverlap: SharedExpertOverlapPolicy = .disabled) throws {
        let config = model.config
        if config.feedForwardKind == .mixtureOfExperts,
           let effectiveSlots = model.routedExpertCacheSlotCount(layer: 0),
           effectiveSlots < config.topKExperts {
            throw RuntimeConfigurationError.expertCacheTooSmall(
                configured: effectiveSlots,
                required: config.topKExperts)
        }
        // Compile the kernel groups this architecture dispatches before any
        // wrapper asks for a pipeline, so loading reads only what it needs.
        try context.prepareKernelGroups(MetalKernelGroup.required(
            for: model.config, sharedExpertWeightBits: model.sharedExpertWeightBits,
            maxContext: maxContext))
        self.model = model
        self.ctx = context
        self.cfg = config
        self.maxContext = maxContext
        self.qwenSparseAttention = config.attentionIndexer.isEnabled
            && maxContext >= config.attentionIndexer.budget + config.attentionIndexer.compressRatio
            ? try QwenSparseAttention(context: context, config: config, maxContext: maxContext) : nil
        // The fused head folds the final RMSNorm into the LM head. An
        // architecture whose "final norm" is a whole hyper-connection mixer —
        // two projections and a gated collapse over four streams — has nothing
        // to fold, so it takes the unfused path.
        let isPrism = config.variant == .bonsai2_2B || config.variant == .bonsai2_27B
        // Flint's fused head argmaxes an INT4 LM head from the FP32-normed row;
        // an 8-bit head (OptiQ) takes the logits path.
        let flintHeadIsInt4 = model.lmHead.length * 2
            == UInt64(config.vocabSize) * UInt64(config.hiddenSize)
        // Qwen 4 35B-A3B takes a greedy head anyway: its logits head followed
        // by a GPU argmax, so speculative verification has a boundary token.
        self.fusedGreedyHeadAvailable = runtimeConfiguration.headPath == .fusedRows
            && (!config.hyperConnection.isEnabled || Self.hyperConnectionVerifies(config))
            && (config.family != .flint || flintHeadIsInt4)
        self.prefillAttentionPath = runtimeConfiguration.prefillAttentionPath
        let useFP16Ring = runtimeConfiguration.fp16RingEnabled
        self.rdadvisePolicyMode = runtimeConfiguration.rdadvisePolicy
        self.rdadviseAdaptiveState = RDAdviceAdaptivePolicyState(
            config: RDAdviceAdaptivePolicyConfig(
                missCap: Self.rdadviseAdaptiveMissCap,
                byteCap: Self.rdadviseAdaptiveByteCap,
                slowCallNanos: Self.rdadviseAdaptiveSlowCallNanos))
        self.rdadviseEnabled = runtimeConfiguration.rdadviseEnabled
        let maximumVisionTokens = cfg.family.acceptsImageInput
            ? VisionConfig(family: cfg.family).maximumPooledTokens : 0
        let textChunkCapacity = max(PrefillRuntimeConfig.baselineChunkTokens,
                                    runtimeConfiguration.prefillChunkTokens)
        self.prefillTextChunkCapacity = textChunkCapacity
        self.kv = try KVCacheManager(device: context.device,
                                     config: cfg,
                                     maxContext: maxContext,
                                     fp16RingEnabled: useFP16Ring,
                                     slidingWindow: cfg.slidingWindow,
                                     maxPrefillChunkTokens: max(
                                        textChunkCapacity,
                                        min(maxContext, maximumVisionTokens)),
                                     initialFullAttentionCapacityTokens:
                                        KVCacheManager.initialFullAttentionCapacity)

        let silu = cfg.hiddenActivation == "silu"
        // The INT4 group size and the routed-expert count are architecture
        // facts, not runtime options: every quantized kernel below is
        // specialized on them, and at their historical values no function
        // constant is set at all.
        let int4Groups = cfg.int4GroupSize
        self.embedInt4 = try EmbedLookupInt4(context: context,
                                             groupSize: int4Groups)
        self.flintEmbedding = cfg.family == .flint ? try FlintEmbedding(context: context) : nil
        self.flintResidual = cfg.family == .flint ? try FlintResidual(context: context, width: cfg.hiddenSize) : nil
        self.flintRouter = cfg.family == .flint ? try FlintRouter(context: context, maximumExperts: cfg.numExperts) : nil
        self.flintFiniteLogits = cfg.family == .flint ? try FlintFiniteLogits(context: context) : nil
        self.rms       = try RMSNorm(context: context)
        self.int4      = try DequantInt4GEMV(
            context: context,
            additionalShapes: cfg.decodeInt4GEMVShapes,
            groupSize: int4Groups)
        self.flintInt8 = cfg.family == .flint && model.sharedExpertWeightBits == 8
            ? try DequantInt8GEMV(context: context, wide: true) : nil
        self.attention = try Attention(context: context)
        self.shared    = try SharedExpertRuntime(context: context,
                                                  weightBits: isPrism ? 4 : model.sharedExpertWeightBits,
                                                  siluActivation: silu,
                                                  groupSize: int4Groups,
                                                  wideInt8: cfg.family == .flint,
                                                  int4Shapes: [
                                                    (m: cfg.intermediateSize, n: cfg.hiddenSize),
                                                    (m: cfg.hiddenSize, n: cfg.intermediateSize)])
        self.moe       = cfg.feedForwardKind == .mixtureOfExperts
            ? try MoE(context: context,
                      siluActivation: silu,
                      specializedD: UInt32(cfg.hiddenSize),
                      specializedF: UInt32(cfg.moeIntermediateSize),
                      specializedNumExperts: UInt32(cfg.numExperts),
                      topKExperts: cfg.topKExperts,
                      groupSize: int4Groups,
                      wideIntermediate: cfg.family == .flint,
                      floatIntermediate: cfg.family == .flint)
            : nil
        self.fusionHead = try LMHeadChainInt4(context: context,
                                              maxD: cfg.hiddenSize,
                                              maxVocab: cfg.vocabSize,
                                              groupSize: int4Groups)
        self.fusedQKVGEMV = try FusedQKVGEMV(context: context,
                                             additionalShapes: cfg.attnOutputGate ? [(
                                                qRows: 2 * cfg.numHeads * cfg.fullHeadDim,
                                                kvRows: cfg.numFullKVHeads * cfg.fullHeadDim,
                                                n: cfg.hiddenSize)] : [],
                                             groupSize: int4Groups)
        self.fusedQKVEpilogue = try FusedQKVEpilogue(context: context)
        self.fusedPostAttentionSetup = try FusedPostAttentionSetup(context: context)
        self.fusedTail = try FusedLayerTail(context: context)
        self.prefillEmbed = try PrefillEmbedLookupInt4(context: context,
                                                       groupSize: int4Groups)
        self.prefillHyperConnection = cfg.hyperConnection.isEnabled
            ? try PrefillHyperConnection(context: context) : nil
        self.prefillRMS = try PrefillRMSNorm(context: context)
        self.prefillQMM = try PrefillInt4QMM(context: context,
                                             groupSize: int4Groups)
        self.prefillMPPAffine = MPPPrefillAffineQMM(context: context, bits: 4,
                                                    groupSize: int4Groups)
        self.sharedExpertOverlap = sharedExpertOverlap
        self.prefillQKVEpilogue = try PrefillQKVEpilogue(context: context)
        self.prefillAttention = try PrefillAttention(context: context)
        self.prefillPostAttention = try PrefillPostAttentionSetup(context: context)
        // The router keeps the default group: this architecture stores it as
        // INT8 at 64 regardless of the base INT4 group, exactly as the decode
        // path's router does.
        self.prefillRouter = try PrefillRouter(context: context)
        self.prefillSharedExpert = try PrefillSharedExpert(
            context: context,
            weightBits: isPrism ? 4 : model.sharedExpertWeightBits,
            siluActivation: silu,
            groupSize: int4Groups)
        let routedBits = cfg.feedForwardKind == .mixtureOfExperts && cfg.family != .flint
            ? model.routedExpertWeightBits : 4
        if cfg.feedForwardKind == .mixtureOfExperts,
           let batchedRouted = PrefillBatchedRoutedExperts(context: context,
                                                           bits: routedBits,
                                                           groupSize: int4Groups,
                                                           siluActivation: silu),
           batchedRouted.supports(d: cfg.hiddenSize, f: cfg.moeIntermediateSize) {
            self.prefillBatchedRouted = batchedRouted
            self.prefillBatchedRoutedScratch = try PrefillBatchedRoutedExperts.makeScratch(
                device: context.device, d: cfg.hiddenSize, f: cfg.moeIntermediateSize)
        } else {
            self.prefillBatchedRouted = nil
            self.prefillBatchedRoutedScratch = nil
        }
        self.prefillGroupedMoE = try PrefillGroupedRoutedMoE(context: context,
                                                             siluActivation: silu,
                                                             bits: routedBits,
                                                             groupSize: int4Groups)
        self.prefillMoE = try PrefillMoE(context: context)
        self.prefillLayerTail = try PrefillLayerTail(context: context)
        self.prefillFinalRowHead = try PrefillFinalRowHeadInt4(context: context,
                                                               maxD: cfg.hiddenSize,
                                                               groupSize: int4Groups)

        // Qwen 3.6 kernels, keyed off the data flags so architectures that
        // never dispatch them pay no PSO compile cost.
        // Hyper-connection architectures also fold the n-gram embedding into
        // the residual with a plain add, so they need this whether or not they
        // gate their attention output.
        let needsElementwise = cfg.attnOutputGate
            || cfg.hyperConnection.isEnabled
            || cfg.sharedExpertGated
            || !cfg.ffnSandwichNorms
            || cfg.hasLinearAttentionLayers
            || cfg.feedForwardKind == .dense
            || cfg.hasPerLayerInputs
        self.elementwise = needsElementwise ? try Elementwise(context: context) : nil
        if isPrism {
            let block = config.variant == .bonsai2_2B ? 512 : 1024
            self.prism = try PrismProjection(context: context, block: block,
                                             maximumWidth: max(config.hiddenSize, config.intermediateSize,
                                                               config.numHeads * config.fullHeadDim,
                                                               config.linearAttention.valueDim))
            self.prismGDN = try PrismGDN(context: context, config: config.linearAttention)
            guard let token = context.device.makeBuffer(length: MemoryLayout<Int32>.stride,
                                                        options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            self.prismToken = token
        } else {
            self.prism = nil
            self.prismGDN = nil
            self.prismToken = nil
        }
        if cfg.hasLinearAttentionLayers {
            self.gdn = try GDN(context: context, config: cfg.linearAttention,
                               specializedHiddenSize: cfg.hiddenSize,
                               groupSize: int4Groups)
            self.gdnState = try GDNStateManager(device: context.device, config: cfg)
        } else {
            self.gdn = nil
            self.gdnState = nil
        }
        self.rope = (cfg.ropeNeoxSubdim || cfg.numKVSharedLayers > 0)
            ? try RoPE(context: context) : nil
        self.perLayerEmbeddingKernel = cfg.hasPerLayerInputs
            ? try PerLayerEmbedding(context: context) : nil
        self.int8ScalarGate = cfg.sharedExpertGated
            ? try DequantInt8GEMV(context: context,
                                  additionalShapes: cfg.decodeInt8GEMVShapes)
            : nil

        let device = context.device
        let D = cfg.hiddenSize
        // Scratch is shared across layers, so it is sized for the widest
        // feed-forward block rather than the nominal one. E2B's last 20 layers
        // are twice as wide as its first 15.
        let F = cfg.maxFFNIntermediateSize
        let maxQ = cfg.numHeads * max(cfg.headDim, cfg.fullHeadDim)

        func buf(_ count: Int, _ stride: Int = MemoryLayout<Float16>.size) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(count, 1) * stride,
                                            options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            return b
        }
        // The residual is `streamCount` wide for an architecture with
        // hyper-connections and one stream wide otherwise, so the whole layer
        // loop can address it the same way.
        let streams = max(1, cfg.hyperConnection.streamCount)
        self.hidden        = try buf(D * streams)
        self.normed        = try buf(D * streams)
        if cfg.ngramEmbedding.isEnabled {
            let ngram = cfg.ngramEmbedding
            self.ngramPLE = try NgramPLE(context: ctx)
            self.ngramRows = try model.makeNgramRowIndex(
                eosTokenID: ngram.eosTokenID)
            self.ngramTable = try model.makeNgramTableReader()
            self.pleEmbedding = try buf(ngram.embedDim)
            self.pleKeys = try buf(D * streams)
            self.pleValues = try buf(D)
            self.pleQueries = try buf(D * streams)
            self.pleGated = try buf(D * streams)
            self.pleNormed = try buf(D * streams)
            self.pleConvOut = try buf(D * streams)
            let historyRows = (ngram.convKernelSize - 1) * ngram.ngramSize + 1
            let history = try buf(historyRows * D * streams)
            // A fresh Metal buffer is not guaranteed zeroed, and the first
            // token convolves over the whole window — so the taps behind it
            // have to start at zero the way the reference's state does.
            memset(history.contents(), 0, history.length)
            self.pleConvHistory = history
            self.ngramContext = self.ngramRows?.initialContext() ?? []
        } else {
            self.ngramPLE = nil
            self.ngramRows = nil
            self.ngramTable = nil
            self.pleEmbedding = nil
            self.pleKeys = nil
            self.pleValues = nil
            self.pleQueries = nil
            self.pleGated = nil
            self.pleNormed = nil
            self.pleConvOut = nil
            self.pleConvHistory = nil
        }
        if cfg.hyperConnection.isEnabled {
            self.hyperConnection = try HyperConnection(context: ctx, groupSize: int4Groups)
            self.hcFusedRead = HyperConnection.supportsFusedRead(
                stackedWidth: D * streams, lowRank: cfg.hyperConnection.lowRank,
                streamCount: streams)
                && ProcessInfo.processInfo.environment["TUFF_HC_FUSED"] != "off"
            self.hcMixed   = try buf(D)
            self.hcLowRank = try buf(cfg.hyperConnection.lowRank)
            self.hcMixUp   = try buf(D * streams)
            self.hcInject  = try buf(streams)
        } else {
            self.hyperConnection = nil
            self.hcFusedRead = false
            self.hcMixed = nil
            self.hcLowRank = nil
            self.hcMixUp = nil
            self.hcInject = nil
        }
        self.attnOut       = try buf(maxQ)
        self.qScratch      = try buf(maxQ)
        self.kStage        = try buf(max(cfg.numKVHeads * cfg.headDim,
                                         cfg.numFullKVHeads * cfg.fullHeadDim))
        self.vStage        = try buf(max(cfg.numKVHeads * cfg.headDim,
                                         cfg.numFullKVHeads * cfg.fullHeadDim))
        self.oOut          = try buf(D)
        self.h1Buf         = try buf(D)
        self.h2Buf         = try buf(D)
        self.routedX       = try buf(D)
        self.denseX        = try buf(D)
        self.denseScratchGate = try buf(F)
        self.denseScratchUp   = try buf(F)
        self.denseScratchAct  = try buf(F)
        self.routerInput   = try buf(D)
        self.zeroResidual  = try buf(D)
        // The routed MoE kernel seeds y[d] = residual[d]; pinning this buffer
        // to zero once at init makes the routed branch's residual contribution
        // exactly zero (it's combined with the dense MLP downstream).
        memset(self.zeroResidual.contents(), 0, self.zeroResidual.length)
        self.outIndices    = try buf(cfg.topKExperts, MemoryLayout<UInt32>.size)
        self.outWeights    = try buf(cfg.topKExperts)
        self.moeActs       = try buf(cfg.topKExperts * cfg.moeIntermediateSize,
                                      cfg.family == .flint ? MemoryLayout<Float>.size : MemoryLayout<Float16>.size)
        self.moeHitActiveSlots = try buf(cfg.topKExperts, MemoryLayout<UInt32>.size)
        self.moeMissActiveSlots = try buf(cfg.topKExperts, MemoryLayout<UInt32>.size)
        guard let tok = device.makeBuffer(length: MemoryLayout<UInt32>.size,
                                          options: .storageModeShared) else {
            throw ModelError.residentBufferWrapFailed
        }
        self.greedyTokenBuf = tok
        self.speculativeTokenBuffer = try buf(8, MemoryLayout<UInt32>.size)
        self.speculativeTargetTokenBuf = try buf(8, MemoryLayout<UInt32>.size)

        // Qwen 3.6 decode scratch — allocated once here, never in the hot path.
        if cfg.attnOutputGate {
            self.qPackedScratch = try buf(2 * maxQ)
            self.attnGateScratch = try buf(maxQ)
        } else {
            self.qPackedScratch = nil
            self.attnGateScratch = nil
        }
        if cfg.hasLinearAttentionLayers {
            let la = cfg.linearAttention
            self.gdnQKVRaw = try buf(la.qkvDim)
            self.gdnConvOut = try buf(la.qkvDim)
            self.gdnZ = try buf(la.valueDim)
            self.gdnA = try buf(la.numVHeads, isPrism ? MemoryLayout<Float>.stride : MemoryLayout<Float16>.stride)
            self.gdnB = try buf(la.numVHeads, isPrism ? MemoryLayout<Float>.stride : MemoryLayout<Float16>.stride)
            self.gdnY = try buf(la.valueDim)
            self.gdnOut = try buf(la.valueDim)
        } else {
            self.gdnQKVRaw = nil
            self.gdnConvOut = nil
            self.gdnZ = nil
            self.gdnA = nil
            self.gdnB = nil
            self.gdnY = nil
            self.gdnOut = nil
        }
        self.sharedScalarGateBuf = cfg.sharedExpertGated ? try buf(1) : nil
        if cfg.hasPerLayerInputs {
            let packedPLE = cfg.numLayers * cfg.hiddenSizePerLayerInput
            self.pleIdentity = try buf(packedPLE)
            self.pleContext = try buf(packedPLE)
            self.pleLayer = try buf(cfg.hiddenSizePerLayerInput)
            self.pleGate = try buf(cfg.hiddenSizePerLayerInput)
        } else {
            self.pleIdentity = nil
            self.pleContext = nil
            self.pleLayer = nil
            self.pleGate = nil
        }

        // The validated tensor is authoritative for each projection's shape.
        // Scratch uses the model-wide maximum, but E2B's first 15 MLPs are
        // narrower than its final 20; stamping the maximum onto every view
        // makes those early GEMVs read into the next packed tensor.
        func sharedProj(_ view: TensorView) -> SharedExpertProjection {
            SharedExpertProjection(weights: view.buffer,
                                 scales: view.buffer,
                                 biases: view.buffer,
                                 weightsOffset: Int(view.offset),
                                 scalesOffset: Int(view.scaleOffset),
                                 biasesOffset: Int(view.biasOffset),
                                 rows: view.shape.0,
                                 cols: view.shape.1)
        }
        var sharedViews: [LayerSharedExpertProjections?] = []
        sharedViews.reserveCapacity(cfg.numLayers)
        for L in 0..<cfg.numLayers {
            guard cfg.hasSharedExpert else {
                sharedViews.append(nil)
                continue
            }
            let gate = try model.sharedExpertGate(layer: L)
            let up = try model.sharedExpertUp(layer: L)
            let down = try model.sharedExpertDown(layer: L)
            sharedViews.append(LayerSharedExpertProjections(
                gate: sharedProj(gate),
                up: sharedProj(up),
                down: sharedProj(down),
                postF1: cfg.feedForwardKind == .dense && cfg.family == .gemma4
                    ? try model.postFFN(layer: L)
                    : (cfg.ffnSandwichNorms ? try model.postFFN1(layer: L) : nil),
                scalarGate: cfg.sharedExpertGated
                    ? try model.sharedExpertScalarGate(layer: L) : nil))
        }
        self.sharedExpertProjections = sharedViews

        func bf16OnesBuffer(count: Int, label: String) throws -> MTLBuffer {
            guard let buf = device.makeBuffer(length: count * MemoryLayout<UInt16>.size,
                                              options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            let dst = buf.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<count { dst[i] = 0x3F80 }  // BF16 1.0
            buf.label = label
            return buf
        }

        if cfg.feedForwardKind == .dense {
            self.effectiveScaleBuffers = []
            self.onesPerExpertScale = nil
        } else if cfg.routerScaled {
            // Pre-fold 1/sqrt(D) into router.scale per layer. Each layer gets
            // its own BF16 [D] buffer — the kernel reads `effective_scale[i]`
            // and we pay for the multiply once per generation, not per token.
            var perLayer: [MTLBuffer] = []
            perLayer.reserveCapacity(cfg.numLayers)
            let invSqrtD = Float(1.0) / Float(D).squareRoot()
            let dInts = D
            for L in 0..<cfg.numLayers {
                let scaleView = try model.routerScale(layer: L)
                guard let buf = device.makeBuffer(length: dInts * MemoryLayout<UInt16>.size,
                                                  options: .storageModeShared) else {
                    throw ModelError.residentBufferWrapFailed
                }
                let src = scaleView.buffer.contents()
                    .advanced(by: Int(scaleView.offset))
                    .assumingMemoryBound(to: UInt16.self)
                let dst = buf.contents().assumingMemoryBound(to: UInt16.self)
                for i in 0..<dInts {
                    let v = Quantization.bf16ToFloat(src[i]) * invSqrtD
                    dst[i] = Quantization.bf16Bits(v)
                }
                buf.label = "effective_scale.L\(L)"
                perLayer.append(buf)
            }
            self.effectiveScaleBuffers = perLayer
            self.onesPerExpertScale = nil
        } else {
            // Plain linear router (Qwen): one shared BF16 ones buffer keeps
            // the router kernel's effective_scale multiply neutral, and a ones
            // per_expert_scale keeps the top-k weights untouched. (Softmax
            // over top-k then renormalize equals Qwen's softmax over all
            // experts then renormalize the selected top-k.)
            let ones = try bf16OnesBuffer(count: D, label: "effective_scale.ones")
            self.effectiveScaleBuffers = [MTLBuffer](repeating: ones,
                                                     count: cfg.numLayers)
            self.onesPerExpertScale = try bf16OnesBuffer(count: cfg.numExperts,
                                                         label: "per_expert_scale.ones")
        }
    }

    public func reset() {
        _ = lookahead.drain()
        stagedRead?.drain()
        kv?.reset()
        gdnState?.reset()
        if !mtpTapPositions.isEmpty {
            mtpTapPositions = Array(repeating: -1, count: Self.mtpTapRows)
        }
        mtpDrafter?.reset()
        qwen4Drafter?.reset()
        resetNgramState()
        qwenMultimodalRopeDelta = 0
        speculativeStartPosition = nil
        speculativeProcessedTokens = 0
        resetTransientState()
    }

    /// Clear the n-gram hash context and the convolution history, so a new
    /// sequence starts from EOS padding and zeroed taps rather than carrying
    /// the previous one's tokens into its first n-grams.
    private func resetNgramState() {
        guard let rowIndex = ngramRows else { return }
        ngramContext = rowIndex.initialContext()
        if let history = pleConvHistory {
            memset(history.contents(), 0, history.length)
        }
    }

    public var continuationPosition: Int {
        kv?.position ?? 0
    }

    public func prepareForContinuation(expectedPosition: Int) throws {
        guard let kv else {
            throw PrefillError.prefillCursorMismatch(
                "continuation requires an initialized KV cache")
        }
        guard expectedPosition > 0, kv.position == expectedPosition else {
            throw PrefillError.prefillCursorMismatch(
                "continuation expected KV position \(expectedPosition), current \(kv.position)")
        }
        speculativeStartPosition = nil
        speculativeProcessedTokens = 0
        resetTransientState()
    }

    // MARK: Retained conversation state

    /// Layers whose state a snapshot carries. Layers that read another
    /// layer's KV write none of their own and are skipped.
    private func snapshotSkipsLayer(_ layer: Int) -> Bool {
        cfg.layerSharesKV(layer)
    }

    private var sparseIndexerLayers: [Int] {
        guard qwenSparseAttention != nil, let kv else { return [] }
        return (0..<cfg.numLayers).filter { kv.layerKind($0) != .linear }
    }

    /// Everything carried from one token to the next: KV rows, Gated-DeltaNet
    /// recurrent and convolution state, the sparse indexer's keys, the n-gram
    /// convolution history, and the host-side n-gram context and multimodal
    /// RoPE offset. Prefill chunk state, read-advice state and expert
    /// prediction are per-request and rebuilt on resume.
    private func snapshotBuilder(position: Int) throws -> RunnerStateSnapshotBuilder {
        var builder = RunnerStateSnapshotBuilder()
        kv?.addSnapshotRanges(to: &builder, position: position,
                              skipLayer: snapshotSkipsLayer)
        gdnState?.addSnapshotRanges(to: &builder)
        if let qwenSparseAttention {
            try qwenSparseAttention.addSnapshotRanges(
                to: &builder, layers: sparseIndexerLayers, position: position)
        }
        if let pleConvHistory {
            builder.add("ngram.conv", pleConvHistory, length: pleConvHistory.length)
        }
        return builder
    }

    // Accessors the snapshot extension needs; the state itself stays private.
    var speculativeTransactionIsIdle: Bool { speculativeStartPosition == nil }
    var commandQueueForSnapshots: MTLCommandQueue { ctx.queue }
    var ngramContextForSnapshot: [Int32] { ngramContext }
    var ropeDeltaForSnapshot: Int32 { qwenMultimodalRopeDelta }
    func snapshotSkipsLayerForEstimate(_ layer: Int) -> Bool { snapshotSkipsLayer(layer) }
    var gdnStateSnapshotBytes: Int { gdnState?.snapshotBytes ?? 0 }
    var ngramHistorySnapshotBytes: Int {
        pleConvHistory.map { RunnerStateSnapshotBuilder.aligned($0.length) } ?? 0
    }
    func sparseIndexerSnapshotBytes(position: Int) -> Int {
        qwenSparseAttention?.snapshotBytes(layers: sparseIndexerLayers.count,
                                           position: position) ?? 0
    }
    func snapshotBuilderForCapture(position: Int) throws -> RunnerStateSnapshotBuilder {
        try snapshotBuilder(position: position)
    }

    /// Writes a snapshot into a runner that has just been reset.
    func applySnapshot(_ snapshot: RunnerStateSnapshot) throws {
        let position = snapshot.host.position
        if let kv {
            guard position <= kv.maxContext else {
                throw RunnerStateSnapshotError.layoutMismatch("position exceeds context")
            }
            if position > 0 { try kv.ensureCapacity(through: position, on: ctx.queue) }
        } else if position != 0 {
            throw RunnerStateSnapshotError.layoutMismatch("runner has no KV cache")
        }
        if ngramRows != nil {
            guard snapshot.host.ngramContext.count == ngramContext.count else {
                throw RunnerStateSnapshotError.layoutMismatch("n-gram context length")
            }
        }
        try snapshotBuilder(position: position).restore(snapshot, queue: ctx.queue)
        kv?.restorePosition(position)
        if ngramRows != nil { ngramContext = snapshot.host.ngramContext }
        qwenMultimodalRopeDelta = snapshot.host.ropeDelta
        resetTransientState()
    }

    private func resetTransientState() {
        prefillChunkState.reset()
        rdadviseSkipUntilPosition = -1
        rdadviseAdaptiveState.reset()
        rdadviseAdaptivePosition = -1
        rdadviseAdaptivePositionBytes = 0
    }

    public private(set) var totalIoNanos: UInt64 = 0
    public private(set) var totalCb1Nanos: UInt64 = 0
    public private(set) var totalCb2Nanos: UInt64 = 0
    public private(set) var totalHeadNanos: UInt64 = 0
    public private(set) var totalHeadFusedNanos: UInt64 = 0
    /// GPU-side execution time (gpuStartTime→gpuEndTime) of the per-layer
    /// command buffers and of the head, for TUFF_PHASES diagnostics.
    public private(set) var totalGPULayerNanos: UInt64 = 0
    public private(set) var totalGPUHeadNanos: UInt64 = 0
    public private(set) var totalGPULayerCommandBuffers: UInt64 = 0
    public private(set) var totalGPURoutedNanos: UInt64 = 0
    /// Shared-expert submissions, including any cache-hit phase 1 work folded into them.
    public private(set) var totalGPUSharedNanos: UInt64 = 0
    /// Decode-only routed-expert traffic. A read is a cache miss that required
    /// an SSD-backed expert fetch; cache hits are reported separately.
    public private(set) var totalRoutedExpertReads: UInt64 = 0
    public private(set) var totalRoutedExpertBytes: UInt64 = 0
    public private(set) var totalRoutedExpertCacheHits: UInt64 = 0
    public private(set) var totalRoutedExpertCacheMisses: UInt64 = 0
    public private(set) var lastGreedyToken: UInt32 = 0
    public var usesFusedGreedyHead: Bool { useFusedGreedyHead }

    public func selectHead(pureGreedy: Bool) {
        fusedGreedyHeadSelected = pureGreedy
    }

    /// Attention and GDN projections the batched MPP path has encoded, for
    /// tests that check which path a short prefill block took.
    var batchedPrefillProjections: Int {
        prefillMPPAffine?.encodedProjections ?? 0
    }
    /// Fused-head affine models verify blocks. State a KV rewind does not
    /// undo (Gated-DeltaNet, PLE convolution, n-gram rows) is checkpointed
    /// before the block and replayed for a partial accept.
    public var supportsSpeculativeVerification: Bool {
        useFusedGreedyHead && speculativeRowsAvailable
    }

    /// Whether this model can run a verification block at all, whichever
    /// head the request uses.
    private var speculativeRowsAvailable: Bool {
        guard cfg.family != .flint else { return false }
        if cfg.hyperConnection.isEnabled, !hyperConnectionRowsAvailable { return false }
        return !speculativeNeedsCheckpoint || supportsPrefixCheckpoints
    }

    /// A sampled request verifies with each row's logits, written by decode's
    /// own logits head: the final norm and the INT4 GEMV, or a
    /// hyper-connection model's mixer and GEMV. Prism's rotated head has no
    /// rows path that matches its decode logits.
    public var supportsSampledSpeculativeVerification: Bool {
        speculativeRowsAvailable && prism == nil && routedRowsMatchDecode
    }

    /// A MoE model's verified rows match decode only where its routed experts
    /// run with decode's arithmetic: Gemma 4 (`MoEVerifyRows`) and Qwen 4
    /// (the only hyper-connection model that verifies). Other MoE models keep
    /// the prefill router and reduction, so sampled speculation stays off.
    private var routedRowsMatchDecode: Bool {
        moe == nil || (cfg.family == .gemma4 && cfg.ffnSandwichNorms) || cfg.hyperConnection.isEnabled
    }

    /// Prompt lookup rarely pays on a MoE model, where each verified row
    /// reads its own experts, or on a ternary (Prism) model, where verifying
    /// four rows costs 3.4 to 5 decode steps. A drafter's block policy
    /// measures that itself.
    public var automaticSpeculationCanPay: Bool {
        gemmaDrafter != nil || mtpDrafter != nil || qwen4Drafter != nil || (moe == nil && prism == nil)
    }

    /// State a KV rewind does not undo.
    private var speculativeNeedsCheckpoint: Bool {
        gdnState != nil || pleConvHistory != nil || ngramRows != nil
    }
    public private(set) var totalRDAdviseNanos: UInt64 = 0
    public private(set) var totalRDAdviseCalls: UInt64 = 0
    public private(set) var totalRDAdviseBytes: UInt64 = 0
    public private(set) var totalRDAdviseFailures: UInt64 = 0
    public private(set) var totalRDAdviseSkipped: UInt64 = 0

    private func recordRDAdvice(_ result: ExpertIOAdviceResult, wallNanos: UInt64) {
        totalRDAdviseNanos &+= wallNanos
        totalRDAdviseCalls &+= UInt64(result.calls)
        totalRDAdviseBytes &+= result.bytes
        totalRDAdviseFailures &+= UInt64(result.failed)
        totalRDAdviseSkipped &+= UInt64(result.skipped)
    }

    private func shouldSkipRDAdvice(position: Int,
                                    requestedMisses: Int,
                                    estimatedBytes: UInt64,
                                    canOverlapUsefulGPUWork: Bool) -> ExpertIOAdviceResult? {
        switch rdadvisePolicyMode {
        case .bounded:
            if position <= rdadviseSkipUntilPosition {
                return ExpertIOAdviceResult.skipped(requested: requestedMisses,
                                                    bytes: estimatedBytes)
            }
            if requestedMisses > Self.rdadviseBoundedMissCap {
                return ExpertIOAdviceResult.skipped(requested: requestedMisses,
                                                    bytes: estimatedBytes)
            }
            return nil
        case .adaptive:
            if position != rdadviseAdaptivePosition {
                rdadviseAdaptivePosition = position
                rdadviseAdaptivePositionBytes = 0
            }
            let cumulativeEstimatedBytes = rdadviseAdaptivePositionBytes &+ estimatedBytes
            let shouldSkip = rdadviseAdaptiveState.shouldSkip(
                position: position,
                requestedMisses: requestedMisses,
                estimatedBytes: cumulativeEstimatedBytes,
                canOverlapUsefulGPUWork: canOverlapUsefulGPUWork)
            rdadviseAdaptivePositionBytes = cumulativeEstimatedBytes
            guard shouldSkip else { return nil }
            return ExpertIOAdviceResult.skipped(requested: requestedMisses,
                                                bytes: estimatedBytes)
        case .default, .off:
            return nil
        }
    }

    private func updateRDAdvicePolicy(after result: ExpertIOAdviceResult,
                                      position: Int) {
        switch rdadvisePolicyMode {
        case .bounded:
            if result.maxCallNanos > Self.rdadviseBoundedMaxCallNanos {
                rdadviseSkipUntilPosition = max(rdadviseSkipUntilPosition, position + 1)
            }
        case .adaptive:
            rdadviseAdaptiveState.update(after: result, position: position)
        case .default, .off:
            break
        }
    }

    public func verifySpeculativeBlockLogits(tokens: [Int32],
                                             startPosition: Int,
                                             rowLogits: MTLBuffer) async throws
        -> SpeculativeVerificationMetrics {
        guard supportsSampledSpeculativeVerification else {
            throw PrefillError.chunkedUnsupported(
                "sampled speculative verification is not available for this model")
        }
        guard rowLogits.length >= tokens.count * cfg.vocabSize * MemoryLayout<Float16>.stride,
              rowLogits.storageMode == .shared else {
            throw PrefillError.chunkedUnsupported(
                "speculative row logits need a shared buffer of one vocabulary row per token")
        }
        return try await runSpeculativeBlock(tokens: tokens, startPosition: startPosition,
                                             logits: rowLogits, rowLogits: rowLogits).metrics
    }

    public func verifySpeculativeBlock(tokens: [Int32],
                                       startPosition: Int,
                                       into logits: MTLBuffer) async throws
        -> SpeculativeVerificationResult {
        guard supportsSpeculativeVerification else {
            throw PrefillError.chunkedUnsupported(
                "speculative verification requires the fused affine head without GDN state")
        }
        return try await runSpeculativeBlock(tokens: tokens, startPosition: startPosition,
                                             logits: logits, rowLogits: nil)
    }

    /// One verification block. Without `rowLogits` every row ends in the
    /// greedy head's argmax; with it, in decode's logits head writing that
    /// row's logits there.
    private func runSpeculativeBlock(tokens: [Int32],
                                     startPosition: Int,
                                     logits: MTLBuffer,
                                     rowLogits: MTLBuffer?) async throws
        -> SpeculativeVerificationResult {
        guard (1...8).contains(tokens.count) else {
            throw SpeculativeDecodingError.invalidBlockSize(
                requested: tokens.count, maximum: 8)
        }
        guard speculativeStartPosition == nil else {
            throw PrefillError.chunkedRunnerDirty(
                "a speculative verification transaction is already active")
        }
        guard let kv, kv.position == startPosition else {
            throw SpeculativeDecodingError.invalidStartPosition(
                expected: kv?.position ?? 0, actual: startPosition)
        }
        guard tokens.allSatisfy({ $0 >= 0 && Int($0) < cfg.vocabSize }) else {
            throw GeneratorError.invalidGenerationConfig(
                "speculative token is outside the model vocabulary")
        }
        let usesHyperConnectionRows = cfg.hyperConnection.isEnabled
        let scratch = usesHyperConnectionRows ? nil : try? ensurePrefillScratch(
            config: .production(chunkTokens: 32))
        guard usesHyperConnectionRows || scratch != nil else {
            throw PrefillError.chunkedUnsupported(
                "speculative verification could not allocate bounded prefill scratch")
        }

        let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        if speculativeNeedsCheckpoint {
            speculativeCheckpoint = try checkpointBuilder(position: startPosition).capture(
                owner: self, queue: ctx.queue,
                host: .init(position: startPosition, ngramContext: ngramContext, ropeDelta: 0),
                reusing: speculativeCheckpoint)
        }
        speculativeCheckpointPending = speculativeNeedsCheckpoint
        gdnJournalLayers = 0

        speculativeExpertReads = 0
        speculativeExpertBytes = 0
        speculativeExpertCacheHits = 0
        speculativeExpertCacheMisses = 0
        speculativeTargetCommandBuffers = 0
        collectingSpeculativeMetrics = true
        defer { collectingSpeculativeMetrics = false }

        let candidatePointer = speculativeTokenBuffer
            .contents().assumingMemoryBound(to: UInt32.self)
        for (index, token) in tokens.enumerated() {
            candidatePointer[index] = UInt32(bitPattern: token)
        }
        let boundaryToken = lastGreedyToken
        if let profiler = GPUOpProfiler.shared {
            profiler.install(device: ctx.device, queue: ctx.queue)
            profiler.beginStep()
        }
        defer { GPUOpProfiler.shared?.endStep(kind: "verify \(tokens.count) rows") }
        if Self.traceVerifyGPU {
            verifyGPUNanos.withLock { $0 = 0 }
            verifyRoutedGPUNanos.withLock { $0 = 0 }
        }
        defer {
            if Self.traceVerifyGPU {
                let wall = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e6
                let gpu = Double(verifyGPUNanos.withLock { $0 }) / 1e6
                let routed = Double(verifyRoutedGPUNanos.withLock { $0 }) / 1e6
                FileHandle.standardError.write(Data(String(format: "[verify rows=%d wall=%.2fms gpu=%.2fms routed=%.2fms cbs=%d misses=%d adv=%d used=%d enc=%.1f wait=%.1f bubble=%.1f io=%.1f prep=%.1f]\n",
                    tokens.count, wall, gpu, routed, speculativeTargetCommandBuffers,
                    Int(speculativeExpertCacheMisses),
                    verifyAdvised, verifyAdvisedUsed, Double(verifyCPUTrace.encode) / 1e6,
                    Double(verifyCPUTrace.wait) / 1e6, Double(verifyCPUTrace.bubble) / 1e6,
                    Double(verifyCPUTrace.io) / 1e6, Double(verifyCPUTrace.prep) / 1e6).utf8))
                verifyCPUTrace = (0, 0, 0, 0, 0)
                verifyAdvised = 0
                verifyAdvisedUsed = 0
            }
        }
        do {
            if usesHyperConnectionRows {
                try await runHyperConnectionRows(tokens: tokens, startPosition: startPosition,
                                                 targets: speculativeTargetTokenBuf,
                                                 rowLogits: rowLogits)
            } else if let scratch {
            try await executePrefillChunk(
                tokens: tokens[...],
                startPosition: startPosition,
                outputMode: .greedyIfAvailable,
                logits: logits,
                scratch: scratch,
                config: .production(chunkTokens: 32),
                writeFinalHead: true,
                speculativeTargetTokens: speculativeTargetTokenBuf,
                speculativeRowLogits: rowLogits,
                tokenBufferOverride: speculativeTokenBuffer)
            }
        } catch {
            // The chunk path marks itself dirty before dispatching layers. A
            // failed/cancelled verification must restore both logical state
            // and the reusable prefill scratch state before propagating.
            kv.rewind(to: startPosition)
            prefillChunkState.markCommitted()
            if speculativeCheckpointPending, let checkpoint = speculativeCheckpoint {
                speculativeCheckpointPending = false
                try? rewind(to: checkpoint)
            }
            throw error
        }
        let wallNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start

        let targetPointer = speculativeTargetTokenBuf
            .contents().assumingMemoryBound(to: UInt32.self)
        var targetTokens = [Int32(bitPattern: boundaryToken)]
        targetTokens.reserveCapacity(tokens.count + 1)
        for index in 0..<tokens.count {
            targetTokens.append(Int32(bitPattern: targetPointer[index]))
        }
        speculativeStartPosition = startPosition
        speculativeProcessedTokens = tokens.count
        return SpeculativeVerificationResult(
            startPosition: startPosition,
            proposedTokenIDs: tokens,
            targetTokenIDs: targetTokens,
            processedTokens: tokens.count,
            newPosition: startPosition + tokens.count,
            metrics: SpeculativeVerificationMetrics(
                wallNanos: wallNanos,
                targetCommandBuffers: speculativeTargetCommandBuffers,
                expertReads: speculativeExpertReads,
                expertBytes: speculativeExpertBytes,
                expertCacheHits: speculativeExpertCacheHits,
                expertCacheMisses: speculativeExpertCacheMisses))
    }

    /// Logits for each row of a Prism verification block, made on first use.
    private var prismVerifyLogitsBuffer: MTLBuffer?
    private func prismVerifyLogits(rows: Int) throws -> MTLBuffer {
        let bytes = max(rows, 8) * cfg.vocabSize * MemoryLayout<Float16>.stride
        if let buffer = prismVerifyLogitsBuffer, buffer.length >= bytes { return buffer }
        guard let buffer = ctx.device.makeBuffer(length: bytes, options: .storageModePrivate) else {
            throw ModelError.residentBufferWrapFailed
        }
        prismVerifyLogitsBuffer = buffer
        return buffer
    }

    // MARK: GDN journal

    /// Inputs of each GDN layer's recurrent steps during a verification
    /// block, so a partial accept can rebuild the state for the accepted rows
    /// without another pass over the weights. Constants are copied too,
    /// because a streamed model holds a layer's tensors only while it runs.
    private struct GDNJournalLayer {
        let qkv: MTLBuffer
        let a: MTLBuffer
        let b: MTLBuffer
        let constants: MTLBuffer
        let conv: TensorView
        let aLog: TensorView
        let dtBias: TensorView
    }
    private var gdnJournal: [Int: GDNJournalLayer] = [:]
    /// GDN layers journaled in the active verification block.
    private var gdnJournalLayers = 0

    private var gdnJournalUsable: Bool {
        guard ProcessInfo.processInfo.environment["TUFF_GDN_JOURNAL"] != "off",
              gdnState != nil, pleConvHistory == nil, ngramRows == nil,
              qwenSparseAttention == nil, let kv else { return false }
        guard (0..<cfg.numLayers).allSatisfy({ !kv.isRingLayer($0) }) else { return false }
        let linear = (0..<cfg.numLayers).filter { cfg.layerIsLinear($0) }.count
        return linear > 0 && gdnJournalLayers == linear
    }

    private func journalGDNLayer(_ cb: MTLCommandBuffer, layer: Int, rows: Int, qkv: MTLBuffer,
                                 a: MTLBuffer, b: MTLBuffer, conv: TensorView,
                                 aLog: TensorView, dtBias: TensorView) throws {
        let la = cfg.linearAttention
        let scalar = prism != nil ? MemoryLayout<Float>.stride : MemoryLayout<Float16>.stride
        let qkvBytes = rows * la.qkvDim * MemoryLayout<Float16>.stride
        let abBytes = rows * la.numVHeads * scalar
        func aligned(_ value: UInt64) -> Int { (Int(value) + 255) / 256 * 256 }
        let constantBytes = aligned(conv.length) + aligned(aLog.length) + aligned(dtBias.length)
        if gdnJournal[layer] == nil {
            let maxRows = 8
            guard let q = ctx.device.makeBuffer(length: maxRows * la.qkvDim * MemoryLayout<Float16>.stride,
                                                options: .storageModePrivate),
                  let ab = ctx.device.makeBuffer(length: maxRows * la.numVHeads * scalar,
                                                 options: .storageModePrivate),
                  let bb = ctx.device.makeBuffer(length: maxRows * la.numVHeads * scalar,
                                                 options: .storageModePrivate),
                  let constants = ctx.device.makeBuffer(length: constantBytes, options: .storageModePrivate)
            else { throw ModelError.residentBufferWrapFailed }
            func view(_ source: TensorView, at offset: Int) -> TensorView {
                TensorView(buffer: constants, offset: UInt64(offset), length: source.length,
                           scaleOffset: 0, scaleLength: 0, biasOffset: 0, biasLength: 0,
                           shape: source.shape, dtype: source.dtype)
            }
            gdnJournal[layer] = GDNJournalLayer(
                qkv: q, a: ab, b: bb, constants: constants,
                conv: view(conv, at: 0), aLog: view(aLog, at: aligned(conv.length)),
                dtBias: view(dtBias, at: aligned(conv.length) + aligned(aLog.length)))
        }
        guard let journal = gdnJournal[layer], rows <= 8, journal.qkv.length >= qkvBytes,
              let blit = cb.makeBlitCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        blit.copy(from: qkv, sourceOffset: 0, to: journal.qkv, destinationOffset: 0, size: qkvBytes)
        blit.copy(from: a, sourceOffset: 0, to: journal.a, destinationOffset: 0, size: abBytes)
        blit.copy(from: b, sourceOffset: 0, to: journal.b, destinationOffset: 0, size: abBytes)
        for (source, target) in [(conv, journal.conv), (aLog, journal.aLog), (dtBias, journal.dtBias)] {
            blit.copy(from: source.buffer, sourceOffset: Int(source.offset), to: journal.constants,
                      destinationOffset: Int(target.offset), size: Int(source.length))
        }
        blit.endEncoding()
        gdnJournalLayers += 1
    }

    /// Rebuilds the GDN conv tails and recurrent states for the first `rows`
    /// rows of the last verification block, after a rewind to its start.
    private func replayGDNJournal(rows: Int) throws {
        guard let gdn, let gdnState,
              let scratch = try? ensurePrefillScratch(config: .production(chunkTokens: 32)),
              let cb = makePrefillCommandBuffer("speculative GDN journal rows=\(rows)") else {
            throw ModelError.residentBufferWrapFailed
        }
        for layer in 0..<cfg.numLayers where cfg.layerIsLinear(layer) {
            guard let journal = gdnJournal[layer] else { throw ModelError.residentBufferWrapFailed }
            let tail = gdnState.convTailBuffer(layer: layer)
            if let prismGDN {
                prismGDN.encodeConvPrefill(commandBuffer: cb, tail: tail, qkv: journal.qkv,
                                           weight: journal.conv, output: scratch.gdnConvOut, rows: rows)
                gdn.encodeQKNorm(commandBuffer: cb, convOut: scratch.gdnConvOut, rows: rows)
                prismGDN.encodeDeltaPrefill(commandBuffer: cb, convOut: scratch.gdnConvOut,
                                            a: journal.a, b: journal.b, aLog: journal.aLog,
                                            dtBias: journal.dtBias, state: gdnState.stateBuffer(layer: layer),
                                            output: scratch.gdnY, rows: rows)
            } else {
                gdn.encodeConvPrefill(commandBuffer: cb, tail: tail, qkvRows: journal.qkv,
                                      convWeight: journal.conv.buffer,
                                      convWeightOffset: Int(journal.conv.offset),
                                      out: scratch.gdnConvOut, rows: rows, decodeOrder: true)
                gdn.encodeConvTailUpdate(commandBuffer: cb, tail: tail, qkvRows: journal.qkv, rows: rows)
                gdn.encodeQKNorm(commandBuffer: cb, convOut: scratch.gdnConvOut, rows: rows)
                gdn.encodeDeltaStepPrefill(commandBuffer: cb, convOut: scratch.gdnConvOut,
                                           aProj: journal.a, bProj: journal.b,
                                           aLog: journal.aLog.buffer, aLogOffset: Int(journal.aLog.offset),
                                           dtBias: journal.dtBias.buffer,
                                           dtBiasOffset: Int(journal.dtBias.offset),
                                           state: gdnState.stateBuffer(layer: layer),
                                           y: scratch.gdnY, rows: rows)
            }
        }
        cb.commit()
        try waitForCompletion(cb)
    }

    // MARK: Multi-token prediction

    /// The target's final residual rows for recent positions, kept so the
    /// MTP head can pair each committed token with the hidden state before
    /// it. Slot `p % mtpTapRows` holds position `mtpTapPositions[slot]`.
    static let mtpTapRows = 32
    private var mtpTap: MTLBuffer?
    private var mtpTapPositions: [Int] = []
    private var mtpDrafter: QwenMTPDrafter?
    private var gemmaDrafter: GemmaMTPDrafter?
    var qwen4Drafter: Qwen4MTPDrafter?
    private var mtpLoadAttempted = false
    public var mtpPolicyMemory: MTPBlockPolicy.Memory?
    private var rewindingSpeculativeBlock = false

    /// `TUFF_MTP_HEAD`, or `head.safetensors` in the `.mtp` folder beside the
    /// model. `TUFF_MTP=off` turns the head off.
    private var mtpHeadURL: URL? {
        let environment = ProcessInfo.processInfo.environment
        guard environment["TUFF_MTP"] != "off" else { return nil }
        if let path = environment["TUFF_MTP_HEAD"], path.hasPrefix("/") {
            return URL(fileURLWithPath: path)
        }
        let root = model.modelDirectory.rootURL
        let addOn = root.deletingPathExtension().appendingPathExtension("mtp")
            .appendingPathComponent("head.safetensors")
        return FileManager.default.fileExists(atPath: addOn.path) ? addOn : nil
    }

    /// Values the tap keeps per position: the residual, which for a
    /// hyper-connection model is every stream.
    var mtpTapWidth: Int {
        cfg.hiddenSize * (cfg.hyperConnection.isEnabled ? cfg.hyperConnection.streamCount : 1)
    }

    private func encodeMTPTap(_ cb: MTLCommandBuffer, source: MTLBuffer,
                              firstPosition: Int, rows: Int) {
        guard let tap = mtpTap, rows > 0 else { return }
        let slots = Self.mtpTapRows
        let rowBytes = mtpTapWidth * MemoryLayout<Float16>.stride
        guard let blit = cb.makeBlitCommandEncoder() else { return }
        for row in max(0, rows - slots)..<rows {
            let position = firstPosition + row
            blit.copy(from: source, sourceOffset: row * rowBytes,
                      to: tap, destinationOffset: (position % slots) * rowBytes, size: rowBytes)
            mtpTapPositions[position % slots] = position
        }
        blit.endEncoding()
    }

    private func makeMTPHooks() -> QwenMTPDrafter.Hooks {
        let width = cfg.hiddenSize
        let vocab = cfg.vocabSize
        let eps: Float = 1e-6
        let embedScale: Float = cfg.embeddingScaledBySqrtHidden ? Float(cfg.hiddenSize).squareRoot() : 1
        return QwenMTPDrafter.Hooks(
            embed: { [unowned self] cb, tokens, output, count in
                let emb = self.model.embedding
                if let prism = self.prism {
                    try prism.encodeEmbedding(commandBuffer: cb, model: self.model, weight: emb,
                                              tokens: tokens, output: output, width: width,
                                              vocabulary: vocab, count: count)
                } else {
                    self.prefillEmbed.encode(commandBuffer: cb,
                                             table: emb.buffer, tableOffset: Int(emb.offset),
                                             scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                             biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                             tokens: tokens, out: output,
                                             t: UInt32(count), d: UInt32(width),
                                             outScale: embedScale,
                                             outStrideElements: UInt32(width))
                }
            },
            targetNorm: { [unowned self] cb, input, output, rows in
                let finalNorm = self.model.finalNorm
                if let prism = self.prism {
                    prism.encodeNorm(commandBuffer: cb, weight: finalNorm, input: input, output: output,
                                     width: width, rows: rows, eps: eps)
                } else {
                    let rowBytes = width * MemoryLayout<Float16>.stride
                    for row in 0..<rows {
                        self.rms.encodeBF16W(commandBuffer: cb, x: input, xOffset: row * rowBytes,
                                             weight: finalNorm.buffer, weightOffset: Int(finalNorm.offset),
                                             out: output, outOffset: row * rowBytes,
                                             d: UInt32(width), eps: eps)
                    }
                }
            },
            greedyHead: { [unowned self] cb, normed, token in
                let lm = self.model.lmHead
                if let prism = self.prism {
                    let logits = try self.prismVerifyLogits(rows: 1)
                    try prism.encode(commandBuffer: cb, model: self.model, weight: lm,
                                     input: normed, output: logits, columns: width,
                                     outputs: vocab, rows: 1, inputStride: width, outputStride: vocab)
                    self.greedyArgmax.encode(commandBuffer: cb, values: logits, count: vocab, output: token)
                } else {
                    let finalNorm = self.model.finalNorm
                    self.fusionHead.encodeGreedyDecode(
                        commandBuffer: cb, hidden: normed, normedInput: normed,
                        normWeight: finalNorm.buffer, normOffset: Int(finalNorm.offset),
                        weights: lm.buffer, weightsOffset: Int(lm.offset),
                        scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                        biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                        outToken: token, d: UInt32(width), vocab: UInt32(vocab), rmsEps: eps)
                }
            })
    }

    /// Layers whose KV cache a Gemma drafter reads: the last cache-owning
    /// sliding-window layer and the last cache-owning full-attention layer.
    private func gemmaDrafterSourceLayer(full: Bool) -> Int? {
        let kind: UInt8 = full ? 1 : 0
        return stride(from: cfg.firstKVSharedLayer - 1, through: 0, by: -1)
            .first { cfg.fullAttentionLayerMask[$0] == kind }
    }

    private func prepareGemmaDrafter(url: URL) throws -> GemmaMTPDrafter? {
        guard let kv, let sliding = gemmaDrafterSourceLayer(full: false),
              let full = gemmaDrafterSourceLayer(full: true) else { return nil }
        let weights = try GemmaDrafterWeights(url: url, device: ctx.device,
                                              backbone: cfg.hiddenSize, vocab: cfg.vocabSize)
        guard weights.geometry.headDim == cfg.headDim, weights.geometry.fullHeadDim == cfg.fullHeadDim,
              weights.geometry.heads % cfg.numKVHeads == 0,
              weights.geometry.heads % cfg.numFullKVHeads == 0 else {
            throw QwenMTPHeadWeights.LoadError.shape("drafter attention does not match the model")
        }
        let width = cfg.hiddenSize
        let embedScale: Float = cfg.embeddingScaledBySqrtHidden ? Float(width).squareRoot() : 1
        let target = GemmaMTPDrafter.Target(
            embed: { [unowned self] cb, tokens, tokensOffset, output in
                let emb = self.model.embedding
                self.prefillEmbed.encode(commandBuffer: cb,
                                         table: emb.buffer, tableOffset: Int(emb.offset),
                                         scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                         biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                         tokens: tokens, tokensOffset: tokensOffset, out: output,
                                         t: 1, d: UInt32(width),
                                         outScale: embedScale,
                                         outStrideElements: UInt32(width))
            },
            finalNorm: { [unowned self] cb, input, inputOffset, output, outputOffset in
                let finalNorm = self.model.finalNorm
                self.rms.encodeBF16W(commandBuffer: cb, x: input, xOffset: inputOffset,
                                     weight: finalNorm.buffer, weightOffset: Int(finalNorm.offset),
                                     out: output, outOffset: outputOffset, d: UInt32(width), eps: 1e-6)
            },
            keys: { isFull, count in kv.keyBuffer(layer: isFull ? full : sliding, validTokenCount: count) },
            values: { isFull, count in kv.valueBuffer(layer: isFull ? full : sliding, validTokenCount: count) },
            slidingRingCapacity: kv.ringCapacity(layer: sliding),
            slidingWindow: cfg.slidingWindow,
            slidingKVHeads: cfg.numKVHeads,
            fullKVHeads: cfg.numFullKVHeads,
            slidingTheta: Float(cfg.ropeTheta),
            fullTheta: Float(cfg.fullRopeTheta),
            fullRotatedPairs: Int(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor / 2.0),
            attentionScale: Float(cfg.attentionScale))
        return try GemmaMTPDrafter(context: ctx, weights: weights, target: target)
    }

    public func prepareMTPDrafting() -> Bool {
        if mtpDrafter != nil || gemmaDrafter != nil || qwen4Drafter != nil { return true }
        if cfg.hyperConnection.isEnabled {
            guard !mtpLoadAttempted, Self.hyperConnectionVerifies(cfg), !cfg.routerScaled,
                  speculativeRowsAvailable, let url = mtpHeadURL else { return false }
            mtpLoadAttempted = true
            do {
                let drafter = try makeQwen4Drafter(url: url)
                guard let tap = ctx.device.makeBuffer(
                    length: Self.mtpTapRows * mtpTapWidth * MemoryLayout<Float16>.stride,
                    options: .storageModePrivate) else { return false }
                tap.label = "MTP hidden tap"
                mtpTap = tap
                mtpTapPositions = Array(repeating: -1, count: Self.mtpTapRows)
                qwen4Drafter = drafter
                return true
            } catch {
                FileHandle.standardError.write(Data("MTP head not loaded: \(error)\n".utf8))
                return false
            }
        }
        if cfg.family == .gemma4 {
            guard !mtpLoadAttempted, speculativeRowsAvailable, let url = mtpHeadURL else { return false }
            mtpLoadAttempted = true
            do {
                guard let drafter = try prepareGemmaDrafter(url: url),
                      let tap = ctx.device.makeBuffer(
                        length: Self.mtpTapRows * cfg.hiddenSize * MemoryLayout<Float16>.stride,
                        options: .storageModePrivate) else { return false }
                tap.label = "MTP hidden tap"
                mtpTap = tap
                mtpTapPositions = Array(repeating: -1, count: Self.mtpTapRows)
                gemmaDrafter = drafter
                return true
            } catch {
                FileHandle.standardError.write(Data("MTP drafter not loaded: \(error)\n".utf8))
                return false
            }
        }
        // Only a load that was tried and failed is remembered; a request on
        // the sampled head, or no head file yet, is checked again next time.
        guard !mtpLoadAttempted,
              cfg.family == .qwen36, moe == nil, cfg.attnOutputGate,
              !cfg.hyperConnection.isEnabled, qwenSparseAttention == nil,
              speculativeRowsAvailable, let url = mtpHeadURL else { return false }
        mtpLoadAttempted = true
        do {
            let weights = try QwenMTPHeadWeights(
                url: url, device: ctx.device,
                geometry: .init(hidden: cfg.hiddenSize, heads: cfg.numHeads,
                                kvHeads: cfg.numFullKVHeads, headDim: cfg.fullHeadDim,
                                intermediate: cfg.intermediateSize))
            let geometry = QwenMTPDrafter.Geometry(
                hidden: cfg.hiddenSize, heads: cfg.numHeads, kvHeads: cfg.numFullKVHeads,
                headDim: cfg.fullHeadDim,
                rotaryDim: Int(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor),
                ropeTheta: Float(cfg.fullRopeTheta), intermediate: cfg.intermediateSize,
                vocab: cfg.vocabSize, attentionScale: Float(cfg.attentionScale), eps: 1e-6)
            let drafter = try QwenMTPDrafter(context: ctx, weights: weights, geometry: geometry,
                                             hooks: makeMTPHooks())
            guard let tap = ctx.device.makeBuffer(
                length: Self.mtpTapRows * cfg.hiddenSize * MemoryLayout<Float16>.stride,
                options: .storageModePrivate) else { return false }
            tap.label = "MTP hidden tap"
            mtpTap = tap
            mtpTapPositions = Array(repeating: -1, count: Self.mtpTapRows)
            mtpDrafter = drafter
            return true
        } catch {
            FileHandle.standardError.write(Data("MTP head not loaded: \(error)\n".utf8))
            return false
        }
    }

    public func resetMTPDrafting() {
        mtpDrafter?.reset()
        qwen4Drafter?.reset()
    }


    public func setSpeculativeBoundaryToken(_ token: Int32) {
        lastGreedyToken = UInt32(bitPattern: token)
    }

    public var pendingSpeculativeToken: Int32? {
        speculativeRowsAvailable ? Int32(bitPattern: lastGreedyToken) : nil
    }

    public func proposeMTP(history: [Int32], maxTokens: Int, startPosition position: Int) async throws
        -> DraftProposal {
        if let gemma = gemmaDrafter {
            return try await proposeGemmaDrafts(gemma, history: history, maxTokens: maxTokens,
                                                position: position)
        }
        if let qwen4 = qwen4Drafter {
            return try await proposeQwen4Drafts(qwen4, history: history, maxTokens: maxTokens,
                                                position: position)
        }
        guard maxTokens >= 2, let drafter = mtpDrafter, let tap = mtpTap,
              position >= 1, history.count == position, kv?.position == position else {
            return DraftProposal(tokenIDs: [])
        }
        let slots = Self.mtpTapRows
        func tapped(_ p: Int) -> Bool { p >= 0 && mtpTapPositions[p % slots] == p }
        guard tapped(position - 1) else {
            drafter.reset()
            return DraftProposal(tokenIDs: [])
        }
        // Catch-up rows run from the first position the head has not seen
        // (or the oldest one it can still pair with a tapped hidden row) to
        // the pending token's position.
        var first = max(drafter.validEnd ?? 0, position - QwenMTPDrafter.maximumRows + 1, 1)
        var probe = position - 1
        while probe >= first - 1, probe >= 0, tapped(probe) { probe -= 1 }
        first = min(max(first, probe + 2), position)
        let pending = Int32(bitPattern: lastGreedyToken)
        let tokens = Array(history[first..<position]) + [pending]

        guard let cb = ctx.queue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb.label = "MTP draft"
        let rowBytes = cfg.hiddenSize * MemoryLayout<Float16>.stride
        for (row, p) in (first...position).enumerated() {
            blit.copy(from: tap, sourceOffset: ((p - 1) % slots) * rowBytes,
                      to: drafter.targetHidden, destinationOffset: row * rowBytes, size: rowBytes)
        }
        blit.endEncoding()
        let read = try drafter.draft(tokens: tokens, first: first, chainSteps: maxTokens - 2,
                                     commandBuffer: cb)
        cb.commit()
        waitUntilCompleted(cb)
        try checkCommandBufferError(cb)
        let drafts = read()
        guard drafts.allSatisfy({ $0 >= 0 && Int($0) < cfg.vocabSize }) else {
            drafter.reset()
            return DraftProposal(tokenIDs: [])
        }
        return DraftProposal(tokenIDs: [pending] + drafts)
    }

    private func proposeGemmaDrafts(_ drafter: GemmaMTPDrafter, history: [Int32], maxTokens: Int,
                                    position: Int) async throws -> DraftProposal {
        guard maxTokens >= 2, let tap = mtpTap, position >= 1, history.count == position,
              kv?.position == position else {
            return DraftProposal(tokenIDs: [])
        }
        let slots = Self.mtpTapRows
        guard mtpTapPositions[(position - 1) % slots] == position - 1 else {
            return DraftProposal(tokenIDs: [])
        }
        let pending = Int32(bitPattern: lastGreedyToken)
        guard let cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb.label = "Gemma MTP draft"
        SharedComputeEncoding.share(cb)
        let rowBytes = cfg.hiddenSize * MemoryLayout<Float16>.stride
        let steps = min(maxTokens - 1, GemmaMTPDrafter.maximumDrafts)
        if let profiler = GPUOpProfiler.shared {
            profiler.install(device: ctx.device, queue: ctx.queue)
            profiler.beginStep()
        }
        defer { GPUOpProfiler.shared?.endStep(kind: "gemma draft \(steps) steps") }
        let read = try drafter.draft(pending: pending, position: position, steps: steps,
                                     hidden: tap, hiddenOffset: ((position - 1) % slots) * rowBytes,
                                     commandBuffer: cb)
        cb.commit()
        waitUntilCompleted(cb)
        try checkCommandBufferError(cb)
        let drafts = read()
        guard drafts.allSatisfy({ $0 >= 0 && Int($0) < cfg.vocabSize }) else {
            return DraftProposal(tokenIDs: [])
        }
        return DraftProposal(tokenIDs: [pending] + drafts)
    }

    public func speculativeBoundaryToken() async throws -> Int32? {
        guard supportsSpeculativeVerification else { return nil }
        return Int32(bitPattern: lastGreedyToken)
    }

    private func recordSpeculativeFetch(layer: Int,
                                        fetch: PrefillStreamedTileFetchResult) {
        let misses = fetch.usedPlannedFetch
            ? fetch.plannedMissIndices.count
            : fetch.expertIDs.count
        let hits = fetch.usedPlannedFetch ? fetch.plannedHits : 0
        recordSpeculativeFetch(layer: layer, misses: misses, hits: hits)
    }

    private func recordSpeculativeFetch(layer: Int, misses: Int, hits: Int) {
        guard collectingSpeculativeMetrics else { return }
        recordDecodeExpertFetch(layer: layer, misses: misses, hits: hits)
        speculativeExpertReads &+= UInt64(misses)
        speculativeExpertCacheMisses &+= UInt64(misses)
        speculativeExpertCacheHits &+= UInt64(hits)
        if let bytes = try? model.routedExpertAdviceByteEstimate(
            layer: layer, missCount: misses) {
            speculativeExpertBytes &+= bytes
        }
    }

    /// The label is what a watchdog or driver failure reports, so it names
    /// the chunk, layer and phase that was running.
    /// Layers per committed command buffer in a verification block.
    private let verifyFlushLayers = 4
    /// Gemma 4 MoE verification waits once per layer, for the routes, and
    /// reads the next layer's predicted experts ahead, as decode does.
    /// `TUFF_VERIFY_PIPELINE=off` restores the per-phase waits.
    private let verifyPipelinesRouted =
        ProcessInfo.processInfo.environment["TUFF_VERIFY_PIPELINE"] != "off"
    /// `TUFF_VERIFY_SHARED_ENCODER=off` gives verification one encoder per
    /// dispatch again, for comparison.
    private let verifySharesEncoder =
        ProcessInfo.processInfo.environment["TUFF_VERIFY_SHARED_ENCODER"] != "off"
    static let traceVerifyGPU = ProcessInfo.processInfo.environment["TUFF_VERIFY_GPU_TRACE"] == "1"
    private let verifyGPUNanos = OSAllocatedUnfairLock(initialState: UInt64(0))
    /// The part of `verifyGPUNanos` spent in buffers labelled "routed".
    private let verifyRoutedGPUNanos = OSAllocatedUnfairLock(initialState: UInt64(0))
    /// Qwen 4 verification under `TUFF_VERIFY_GPU_TRACE=1`: experts read
    /// ahead and how many the next layer used, and CPU time spent encoding a
    /// layer up to its routes, waiting for them, from the routes to the next
    /// commit (bubble), reading experts (io) and planning them (prep).
    var verifyAdvised = 0
    var verifyAdvisedUsed = 0
    var verifyCPUTrace: (encode: UInt64, wait: UInt64, bubble: UInt64, io: UInt64, prep: UInt64) = (0, 0, 0, 0, 0)

    private func makePrefillCommandBuffer(_ label: String) -> MTLCommandBuffer? {
        let commandBuffer = ctx.queue.makeCommandBuffer()
        // A verification block is hundreds of small dispatches; one serial
        // encoder per buffer saves the GPU restarting its pipeline between
        // them. Serial order keeps every dispatch's arithmetic the same.
        if prism != nil || (collectingSpeculativeMetrics && verifySharesEncoder), let commandBuffer {
            SharedComputeEncoding.share(commandBuffer)
        }
        commandBuffer?.label = label
        if collectingSpeculativeMetrics, let commandBuffer {
            speculativeTargetCommandBuffers &+= 1
            if Self.traceVerifyGPU {
                let routed = label.contains("routed")
                commandBuffer.addCompletedHandler { [weak self] cb in
                    let nanos = UInt64(max(0, (cb.gpuEndTime - cb.gpuStartTime) * 1e9))
                    self?.verifyGPUNanos.withLock { $0 &+= nanos }
                    if routed { self?.verifyRoutedGPUNanos.withLock { $0 &+= nanos } }
                }
            }
        }
        return commandBuffer
    }

    private func recordDecodeExpertFetch(layer: Int,
                                         plan: RoutedExpertFetchPlan?) {
        guard let plan else { return }
        recordDecodeExpertFetch(layer: layer,
                                misses: plan.misses.count,
                                hits: plan.hits)
    }

    private func recordDecodeExpertFetch(layer: Int,
                                         misses: Int,
                                         hits: Int) {
        guard misses >= 0, hits >= 0 else { return }
        totalRoutedExpertReads &+= UInt64(misses)
        totalRoutedExpertCacheMisses &+= UInt64(misses)
        totalRoutedExpertCacheHits &+= UInt64(hits)
        if let bytes = try? model.routedExpertAdviceByteEstimate(
            layer: layer, missCount: misses) {
            totalRoutedExpertBytes &+= bytes
        }
    }

    public func commitSpeculativePrefix(_ count: Int) async throws {
        guard let start = speculativeStartPosition else {
            throw SpeculativeDecodingError.noActiveTransaction
        }
        guard (0...speculativeProcessedTokens).contains(count) else {
            throw SpeculativeDecodingError.invalidCommitCount(
                requested: count, processed: speculativeProcessedTokens)
        }
        let processed = speculativeProcessedTokens
        speculativeStartPosition = nil
        speculativeProcessedTokens = 0
        let needsRestore = speculativeCheckpointPending && count < processed
        speculativeCheckpointPending = false
        guard needsRestore, let checkpoint = speculativeCheckpoint else {
            kv?.rewind(to: start + count)
            return
        }
        // The recurrent state has seen every candidate. Go back to the start
        // of the block and run the accepted ones again, with the same
        // per-row numerics the block was verified with.
        // The block's own rows before `start + count` are the accepted tokens,
        // so the MTP tap and drafter keep them.
        rewindingSpeculativeBlock = true
        defer { rewindingSpeculativeBlock = false }
        try rewind(to: checkpoint)
        mtpDrafter?.invalidate(from: start + count)
        qwen4Drafter?.invalidate(from: start + count)
        guard count > 0 else { return }
        if cfg.hyperConnection.isEnabled {
            let pointer = speculativeTokenBuffer.contents().assumingMemoryBound(to: UInt32.self)
            let accepted = (0..<count).map { Int32(bitPattern: pointer[$0]) }
            do {
                if debugUsesHyperConnectionJournal, hcVerify?.journalRows == processed {
                    // KV and sparse-index rows of the accepted tokens are
                    // already right; only GDN and the n-gram history moved.
                    try replayHyperConnectionJournal(accepted: accepted)
                    kv?.advance(by: count)
                } else {
                    try await Task {
                        try await self.runHyperConnectionRows(tokens: accepted, startPosition: start,
                                                              targets: nil)
                    }.value
                }
            } catch {
                reset()
                throw error
            }
            return
        }
        if gdnJournalUsable {
            // Only the recurrent state needs the accepted rows again; their
            // KV rows from the block are already right. Rerun the GDN conv
            // and delta steps from the saved inputs instead of the weights.
            do {
                try replayGDNJournal(rows: count)
                kv?.advance(by: count)
                return
            } catch {
                reset()
                throw error
            }
        }
        guard let scratch = try? ensurePrefillScratch(
            config: .production(chunkTokens: 32)) else {
            reset()
            throw PrefillError.chunkedUnsupported(
                "speculative replay could not allocate bounded prefill scratch")
        }
        let pointer = speculativeTokenBuffer.contents().assumingMemoryBound(to: UInt32.self)
        let accepted = (0..<count).map { Int32(bitPattern: pointer[$0]) }
        do {
            // A cancelled request still commits the tokens it already showed,
            // so the replay runs in its own task, which does not inherit the
            // caller's cancellation. Stopping here would lose the whole chat.
            try await Task {
                try await self.executePrefillChunk(
                    tokens: accepted[...],
                    startPosition: start,
                    outputMode: .greedyIfAvailable,
                    // No head runs, so nothing is written here.
                    logits: self.speculativeTargetTokenBuf,
                    scratch: scratch,
                    config: .production(chunkTokens: 32),
                    writeFinalHead: false,
                    speculativeTargetTokens: self.speculativeTargetTokenBuf,
                    tokenBufferOverride: self.speculativeTokenBuffer)
            }.value
        } catch {
            // Half-replayed recurrent state cannot be continued.
            reset()
            throw error
        }
    }

    public func produce(token: Int32, position: Int, into logits: MTLBuffer,
                        appendingToFinalCommandBuffer epilogue: (MTLCommandBuffer) -> Void)
        async throws -> Bool {
        try prefillChunkState.requireClean(operation: "produce")
        var encoded = false
        // `produceToken` calls the epilogue during its own execution, before
        // returning, so borrowing the non-escaping closure is safe here.
        try await withoutActuallyEscaping(epilogue) { epilogue in
            try await produceToken(token: token, position: position, into: logits,
                                   emitHead: true, outputMode: .greedyIfAvailable,
                                   epilogue: { cb in
                                       encoded = true
                                       epilogue(cb)
                                   })
        }
        return encoded
    }

    public func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
        try prefillChunkState.requireClean(operation: "produce")
        try await produceToken(token: token,
                               position: position,
                               into: logits,
                               emitHead: true,
                               outputMode: .greedyIfAvailable)
    }

    /// Flint retains its separate decode path and FP32 residual representation.
    var supportsChunkedPrefill: Bool { true }

    var supportsHeadSkippingPrefill: Bool { prism != nil }

    func consumePrefillToken(_ token: Int32, position: Int, scratchLogits: MTLBuffer) async throws {
        try prefillChunkState.requireClean(operation: "consumePrefillToken")
        try await produceToken(token: token, position: position, into: scratchLogits,
                               emitHead: false, outputMode: .logits)
    }

    public func prefillChunked(tokens: ArraySlice<Int32>,
                               startPosition: Int,
                               outputMode: PrefillOutputMode,
                               config: PrefillRuntimeConfig,
                               into logits: MTLBuffer,
                               onProgress: (Int) -> Void) async throws -> PrefillResult {
        try await prefillChunked(tokens: tokens, startPosition: startPosition,
            outputMode: outputMode, config: config, into: logits,
            chunkGate: nil, onProgress: onProgress)
    }

    func prefillChunked(tokens: ArraySlice<Int32>,
                        startPosition: Int,
                        outputMode: PrefillOutputMode,
                        config: PrefillRuntimeConfig,
                        into logits: MTLBuffer,
                        chunkGate: PrefillChunkGate?,
                        onProgress: (Int) -> Void) async throws -> PrefillResult {
        try prefillChunkState.requireClean(operation: "prefillChunked")
        guard config.mode == .chunked else {
            throw PrefillError.chunkedUnsupported(
                "prefillChunked requires PrefillRuntimeConfig.mode == .chunked")
        }
        guard startPosition >= 0 else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill startPosition must be non-negative")
        }
        let kvPosition = kv?.position ?? 0
        guard kvPosition == startPosition else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill cursor \(kvPosition) != startPosition \(startPosition)")
        }
        guard tokens.count <= maxContext - startPosition else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill range starting at \(startPosition) with \(tokens.count) tokens exceeds maxContext \(maxContext)")
        }
        guard !tokens.isEmpty else {
            return PrefillResult(newPosition: startPosition, seed: .logitsWritten)
        }
        if cfg.family == .flint {
            return try await prefillFlintBatched(tokens: tokens, startPosition: startPosition,
                                                 outputMode: outputMode, config: config,
                                                 into: logits, chunkGate: chunkGate, onProgress: onProgress)
        }
        let config = config.replacingChunkTokens(
            min(config.chunkTokens, prefillTextChunkCapacity))
        let scratch = try ensurePrefillScratch(config: config)
        let spans = PrefillChunkPlanner.spans(tokenCount: tokens.count,
                                              startPosition: startPosition,
                                              config: config)
        try await PrefillSpanIteration.forEachSpan(spans) { spanIndex, span in
            let lower = tokens.index(tokens.startIndex, offsetBy: span.tokenOffset)
            let upper = tokens.index(lower, offsetBy: span.tokenCount)
            func run() async throws {
                try await executePrefillChunk(
                    tokens: tokens[lower..<upper],
                    startPosition: span.startPosition,
                    outputMode: outputMode,
                    logits: logits,
                    scratch: scratch,
                    config: config,
                    writeFinalHead: spanIndex == spans.count - 1)
            }
            if let chunkGate { try await chunkGate(run) } else { try await run() }
            onProgress(span.completedCount)
        }
        if outputMode == .greedyIfAvailable, useFusedGreedyHead {
            return PrefillResult(newPosition: startPosition + tokens.count,
                                 seed: .greedyToken(lastGreedyToken))
        }
        return PrefillResult(newPosition: startPosition + tokens.count,
                             seed: .logitsWritten)
    }


    public func prefillMultimodal(input: MultimodalPrefillInput,
                                  startPosition: Int,
                                  outputMode: PrefillOutputMode,
                                  config: PrefillRuntimeConfig,
                                  into logits: MTLBuffer,
                                  onProgress: (Int) -> Void) async throws -> PrefillResult {
        try await prefillMultimodal(
            input: input, startPosition: startPosition, outputMode: outputMode,
            config: config, into: logits, chunkGate: nil, onProgress: onProgress)
    }

    /// `chunkGate` runs one planned forward chunk (a text span or one image
    /// span) so a caller sharing the model can hold its fairness lease for
    /// exactly that chunk.
    public func prefillMultimodal(input: MultimodalPrefillInput,
                                  startPosition: Int,
                                  outputMode: PrefillOutputMode,
                                  config: PrefillRuntimeConfig,
                                  into logits: MTLBuffer,
                                  chunkGate: PrefillChunkGate?,
                                  onProgress: (Int) -> Void) async throws -> PrefillResult {
        try prefillChunkState.requireClean(operation: "prefillMultimodal")
        // The same property `coercedForImagePrompt()` repairs, so the guard and
        // the coercion cannot drift apart.
        guard config.servesImagePrompt else {
            throw PrefillError.chunkedUnsupported(
                "multimodal prefill requires the complete chunked prefill path")
        }
        // Image embeddings override the token gather, but the n-gram PLE
        // still hashes the original image-pad IDs, including their history
        // across the image/text boundary. Hashing the gather's dummy zeros
        // injects unrelated text features into every image residual.
        let tokens = cfg.ngramEmbedding.isEnabled
            ? input.effectiveTokenIDs : input.embeddingTokenIDs
        guard startPosition >= 0,
              startPosition + tokens.count <= maxContext else {
            throw PrefillError.chunkedUnsupported(
                "multimodal prefill range exceeds maxContext \(maxContext)")
        }
        let kvPosition = kv?.position ?? 0
        guard kvPosition == startPosition else {
            throw PrefillError.chunkedUnsupported(
                "multimodal prefill cursor \(kvPosition) != startPosition \(startPosition)")
        }
        guard !tokens.isEmpty else {
            return PrefillResult(newPosition: startPosition, seed: .logitsWritten)
        }
        guard input.imageSpans.allSatisfy({
            $0.features.hiddenSize == cfg.hiddenSize
                && $0.features.tokenCount == $0.tokenRange.count
        }) else {
            throw PrefillError.chunkedUnsupported(
                "image features do not match the loaded model architecture")
        }

        // The planner applies the same clamp the scratch layout does. Cutting at
        // the raw `config.chunkTokens` let a caller size a 280-token scratch and
        // then hand it a larger chunk, which died on the guard.
        let config = config.replacingChunkTokens(
            min(config.chunkTokens, prefillTextChunkCapacity))
        let textChunkTokens = config.chunkTokens
        let work = PrefillChunkPlanner.multimodalWork(
            tokenCount: tokens.count,
            imageRanges: input.imageSpans.map(\.tokenRange),
            chunkTokens: config.chunkTokens)
        let imageBuffers = input.imageSpans.map(\.features.buffer)

        // One layout for the whole turn, sized for the largest item in it.
        // Keying the single-slot cache on each item's exact chunk size made a
        // text-image-text prompt free and reallocate the entire chunk scratch at
        // every boundary, twice per image span, every turn.
        let pooledTokens = input.imageSpans.map(\.tokenRange.count).max() ?? 0
        let hasImages = work.contains(where: \.isImage)
        let layoutTokens = hasImages
            ? max(config.chunkTokens, pooledTokens)
            : config.chunkTokens
        let layoutLimit = hasImages
            ? max(PrefillRuntimeConfig.maxChunkTokens, pooledTokens)
            : PrefillRuntimeConfig.maxChunkTokens
        let scratch = try ensurePrefillScratch(
            config: config.replacingChunkTokens(layoutTokens),
            chunkTokenLimit: layoutLimit)

        var resolvedPositions = input.positionIDs
        var resolvedRopeDelta = input.ropeDelta
        if let positions = resolvedPositions, startPosition > 0,
           positions.temporal.first == 0,
           positions.height.first == 0,
           positions.width.first == 0 {
            let base = Int32(startPosition) + qwenMultimodalRopeDelta
            resolvedRopeDelta = qwenMultimodalRopeDelta + positions.ropeDelta
            resolvedPositions = try positions.offsettingPositions(
                by: base, ropeDelta: resolvedRopeDelta)
        }

        var completed = 0
        for (index, item) in work.enumerated() {
            try Task.checkCancellation()
            let isImage = item.isImage
            let imageFeatures = item.imageIndex.map { imageBuffers[$0] }
            // Every item executes under the chunk size it was planned at.
            let chunkConfig = config.replacingChunkTokens(
                isImage ? item.range.count : textChunkTokens)
            let lower = tokens.index(tokens.startIndex, offsetBy: item.range.lowerBound)
            let upper = tokens.index(tokens.startIndex, offsetBy: item.range.upperBound)
            let chunkStart = startPosition + item.range.lowerBound
            let chunkPositions = try resolvedPositions?.slice(item.range)
            let run: () async throws -> Void = {
                try await self.executePrefillChunk(
                    tokens: tokens[lower..<upper],
                    startPosition: chunkStart,
                    outputMode: outputMode,
                    logits: logits,
                    scratch: scratch,
                    config: chunkConfig,
                    writeFinalHead: index == work.count - 1,
                    embeddingOverride: imageFeatures,
                    bidirectionalBlock: isImage && input.usesBidirectionalImageAttention
                        ? chunkStart..<(startPosition + item.range.upperBound)
                        : nil,
                    positionIDs: chunkPositions)
            }
            if let chunkGate { try await chunkGate(run) } else { try await run() }
            completed += item.range.count
            onProgress(completed)
        }
        if input.family.usesQwenVisionTower {
            qwenMultimodalRopeDelta = resolvedRopeDelta
        }
        if outputMode == .greedyIfAvailable, useFusedGreedyHead {
            return PrefillResult(newPosition: startPosition + tokens.count,
                                 seed: .greedyToken(lastGreedyToken))
        }
        return PrefillResult(newPosition: startPosition + tokens.count,
                             seed: .logitsWritten)
    }

    @discardableResult
    private func ensurePrefillScratch(
        config: PrefillRuntimeConfig,
        chunkTokenLimit: Int = PrefillRuntimeConfig.maxChunkTokens
    ) throws -> PrefillChunkScratchBuffers {
        let layout = PrefillChunkScratchLayout(config: cfg,
                                               chunkTokens: config.chunkTokens,
                                               chunkTokenLimit: chunkTokenLimit)
        if let scratch = prefillScratch, scratch.layout == layout {
            return scratch
        }
        let scratch = try PrefillChunkScratchBuffers.allocate(device: ctx.device, layout: layout)
        prefillScratch = scratch
        return scratch
    }

    /// Copy the chunk's last-token residual out of device-private scratch so a
    /// diagnostic can read it. Debug-only: it commits and waits.
    private func readChunkResidualTail(scratch: PrefillChunkScratchBuffers,
                                       tokens: Int,
                                       streams: Int) throws -> [Float] {
        let width = cfg.hiddenSize * streams
        let bytes = width * MemoryLayout<Float16>.stride
        guard let staging = ctx.device.makeBuffer(length: bytes,
                                                  options: .storageModeShared),
              let cb = ctx.queue.makeCommandBuffer(),
              let blit = cb.makeBlitCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        blit.copy(from: scratch.hidden,
                  sourceOffset: (tokens - 1) * bytes,
                  to: staging, destinationOffset: 0, size: bytes)
        blit.endEncoding()
        cb.commit()
        try waitForCompletion(cb)
        return staging.contents().withMemoryRebound(
            to: Float16.self, capacity: width
        ) { pointer in
            (0..<width).map { Float(pointer[$0]) }
        }
    }

    private func executePrefillChunk(tokens: ArraySlice<Int32>,
                                     startPosition: Int,
                                     outputMode: PrefillOutputMode,
                                     logits: MTLBuffer,
                                     scratch: PrefillChunkScratchBuffers,
                                     config: PrefillRuntimeConfig,
                                     writeFinalHead: Bool,
                                     embeddingOverride: MTLBuffer? = nil,
                                     bidirectionalBlock: Range<Int>? = nil,
                                     positionIDs: MultimodalPositionIDs? = nil,
                                     speculativeTargetTokens: MTLBuffer? = nil,
                                     speculativeRowLogits: MTLBuffer? = nil,
                                     tokenBufferOverride: MTLBuffer? = nil) async throws {
        guard !tokens.isEmpty else { return }
        guard kv != nil else {
            throw PrefillError.chunkedUnsupported("chunked prefill attention requires FP16 KV")
        }
        // Speculative verification reuses this path during decode; only a
        // prompt is timed as prefill.
        prefillClock.active = speculativeTargetTokens == nil
        defer { prefillClock.active = false }
        if speculativeTargetTokens == nil, let profiler = GPUOpProfiler.shared {
            profiler.install(device: ctx.device, queue: ctx.queue)
            profiler.beginStep()
        }
        defer {
            if speculativeTargetTokens == nil {
                GPUOpProfiler.shared?.endStep(kind: "prefill \(tokens.count) tok")
            }
        }
        let kvPosition = kv?.position ?? 0
        guard kvPosition == startPosition else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill cursor \(kvPosition) != startPosition \(startPosition)")
        }
        guard startPosition >= 0, startPosition + tokens.count <= maxContext else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill range [\(startPosition), \(startPosition + tokens.count)) exceeds maxContext \(maxContext)")
        }
        try kv?.ensureCapacity(through: startPosition + tokens.count, on: ctx.queue)
        _ = lookahead.drain()
        guard tokens.count <= scratch.layout.chunkTokens else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill token count \(tokens.count) exceeds scratch chunk size \(scratch.layout.chunkTokens)")
        }
        let ngramGather = startNgramGather(tokens: tokens)
        defer {
            ngramGather?.wait()
            model.cancelRoutedExpertReadAhead()
        }
        if let kv, kv.fp16RingEnabled, let ringLayer = (0..<cfg.numLayers).first(where: {
            kv.ringCapacity(layer: $0) > 0
        }) {
            let requiredCapacity = min(maxContext, cfg.slidingWindow + config.chunkTokens)
            let ringCapacity = kv.ringCapacity(layer: ringLayer)
            guard requiredCapacity <= ringCapacity else {
                throw PrefillError.chunkedUnsupported(
                    "FP16 KV ring capacity \(ringCapacity) cannot hold required capacity \(requiredCapacity) for maxContext \(maxContext), slidingWindow \(cfg.slidingWindow), and prefillChunkTokens \(config.chunkTokens)")
            }
        }

        struct LayerPrefillQKVViews {
            // A hyper-connection architecture has neither: its two
            // hyper-connection modules carry the only norms in the layer.
            let inputNorm: TensorView?
            let postAttention: TensorView?
            let router: TensorView?
            // Softmax-attention layers only (nil on linear-attention layers).
            let q: TensorView?
            let k: TensorView?
            let v: TensorView?
            let o: TensorView?
            let qNorm: TensorView?
            let kNorm: TensorView?
            // Gemma FFN sandwich only.
            let preFFN: TensorView?
            let preFFN2: TensorView?
            let postFFN2: TensorView?
            let postFFN: TensorView?
            let layerScalar: TensorView?
            let routerPerExpertScale: TensorView?
            // Dense Gemma PLE mapping.
            let perLayerInputGate: TensorView?
            let perLayerProjection: TensorView?
            let postPerLayerInputNorm: TensorView?
            // Gated-DeltaNet linear-attention layers only.
            let linQKV: TensorView?
            let linZ: TensorView?
            let linA: TensorView?
            let linB: TensorView?
            let linOut: TensorView?
            let linConv: TensorView?
            let linALog: TensorView?
            let linDtBias: TensorView?
            let linNorm: TensorView?
        }

        let layerViews = try (0..<cfg.numLayers).map { L in
            let isFull = cfg.fullAttentionLayerMask[L] == 1
            let isLinear = cfg.layerIsLinear(L)
            let dense = cfg.feedForwardKind == .dense && cfg.family == .gemma4
            let sandwich = cfg.ffnSandwichNorms && !dense
            let sharesKV = cfg.layerSharesKV(L)
            return LayerPrefillQKVViews(
                inputNorm: cfg.hyperConnection.isEnabled
                    ? nil : try model.inputNorm(layer: L),
                postAttention: cfg.hyperConnection.isEnabled
                    ? nil : try model.postAttnNorm(layer: L),
                router: cfg.feedForwardKind == .dense ? nil : try model.router(layer: L),
                q: isLinear ? nil : try model.qProj(layer: L),
                k: (isLinear || sharesKV) ? nil : try model.kProj(layer: L),
                v: (isLinear || sharesKV) ? nil
                    : ((isFull && cfg.attentionKEqV)
                        ? (try model.kProj(layer: L))
                        : (try model.vProj(layer: L))),
                o: isLinear ? nil : try model.oProj(layer: L),
                qNorm: isLinear ? nil : try model.qNorm(layer: L),
                kNorm: (isLinear || sharesKV) ? nil : try model.kNorm(layer: L),
                preFFN: (sandwich || dense) ? try model.preFFN(layer: L) : nil,
                preFFN2: sandwich ? try model.preFFN2(layer: L) : nil,
                postFFN2: sandwich ? try model.postFFN2(layer: L) : nil,
                postFFN: (sandwich || dense) ? try model.postFFN(layer: L) : nil,
                layerScalar: (sandwich || dense) ? try model.layerScalar(layer: L) : nil,
                routerPerExpertScale: cfg.routerScaled
                    && !dense ? try model.routerPerExpertScale(layer: L) : nil,
                perLayerInputGate: dense && cfg.hasPerLayerInputs
                    ? try model.perLayerInputGate(layer: L) : nil,
                perLayerProjection: dense && cfg.hasPerLayerInputs
                    ? try model.perLayerProjection(layer: L) : nil,
                postPerLayerInputNorm: dense && cfg.hasPerLayerInputs
                    ? try model.postPerLayerInputNorm(layer: L) : nil,
                linQKV: isLinear ? try model.linearInProjQKV(layer: L) : nil,
                linZ: isLinear ? try model.linearInProjZ(layer: L) : nil,
                linA: isLinear ? try model.linearInProjA(layer: L) : nil,
                linB: isLinear ? try model.linearInProjB(layer: L) : nil,
                linOut: isLinear ? try model.linearOutProj(layer: L) : nil,
                linConv: isLinear ? try model.linearConv1d(layer: L) : nil,
                linALog: isLinear ? try model.linearALog(layer: L) : nil,
                linDtBias: isLinear ? try model.linearDtBias(layer: L) : nil,
                linNorm: isLinear ? try model.linearNorm(layer: L) : nil)
        }

        let tokenIDs = tokens.map { UInt32(bitPattern: $0) }
        let tokenBuffer: MTLBuffer
        if let tokenBufferOverride {
            guard tokenBufferOverride.length
                >= tokenIDs.count * MemoryLayout<UInt32>.stride else {
                throw ModelError.residentBufferWrapFailed
            }
            // A typed store, not `withUnsafeBytes` + `memcpy`: with that copy
            // the optimized build read the next `try` as a throw with a
            // garbage error, which crashed every speculative block.
            let destination = tokenBufferOverride.contents()
                .bindMemory(to: UInt32.self, capacity: tokenIDs.count)
            for (index, id) in tokenIDs.enumerated() { destination[index] = id }
            tokenBuffer = tokenBufferOverride
        } else {
            guard let allocated = ctx.device.makeBuffer(
                bytes: tokenIDs,
                length: tokenIDs.count * MemoryLayout<UInt32>.stride,
                options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            tokenBuffer = allocated
        }
        // A text-only follow-up still uses the position offset established by
        // the previous image. Decode already applies it; chunked prefill must
        // use the same positions when it appends several text tokens at once.
        let positionIDs = try textPositionIDs(given: positionIDs, startPosition: startPosition,
                                              count: tokens.count)
        let mropeBuffers: (temporal: MTLBuffer, height: MTLBuffer, width: MTLBuffer)?
        if let positionIDs {
            guard positionIDs.count == tokens.count,
                  let temporal = ctx.device.makeBuffer(
                    bytes: positionIDs.temporal,
                    length: positionIDs.count * MemoryLayout<Int32>.stride,
                    options: .storageModeShared),
                  let height = ctx.device.makeBuffer(
                    bytes: positionIDs.height,
                    length: positionIDs.count * MemoryLayout<Int32>.stride,
                    options: .storageModeShared),
                  let width = ctx.device.makeBuffer(
                    bytes: positionIDs.width,
                    length: positionIDs.count * MemoryLayout<Int32>.stride,
                    options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            mropeBuffers = (temporal, height, width)
        } else {
            mropeBuffers = nil
        }
        let D = cfg.hiddenSize
        let eps: Float = 1e-6
        let embedOutScale = cfg.embeddingScaledBySqrtHidden
            ? Float(D).squareRoot()
            : 1.0
        let t = tokens.count
        let emb = model.embedding
        // Speculative verification keeps the per-token GEMV numerics its
        // acceptance was written against.
        let isSpeculativeVerification = speculativeTargetTokens != nil
        prism?.decodeExactRows = isSpeculativeVerification
        defer { prism?.decodeExactRows = false }

        func encodeInt4Projection(commandBuffer: MTLCommandBuffer,
                                  family: PrefillProjectionFamily,
                                  weights: TensorView,
                                  x: MTLBuffer,
                                  y: MTLBuffer,
                                  rows: Int,
                                  columns: Int,
                                  tokenCount: Int,
                                  xStrideElements: Int,
                                  yStrideElements: Int) {
            // Every dense projection of two or more tokens with contiguous rows
            // takes the MPP path.
            if PrefillBatchingPolicy.batchesProjections(
                   tokenCount: tokenCount,
                   speculativeVerification: isSpeculativeVerification),
               family != .routed,
               xStrideElements == columns, yStrideElements == rows,
               let mpp = prefillMPPAffine,
               mpp.encode(commandBuffer: commandBuffer,
                              weights: weights.buffer,
                              weightsOffset: Int(weights.offset),
                              scales: weights.buffer,
                              scalesOffset: Int(weights.scaleOffset),
                              biases: weights.buffer,
                              biasesOffset: Int(weights.biasOffset),
                              x: x, y: y,
                              m: tokenCount, n: rows, k: columns) {
                return
            }
            if PrefillProjectionDispatchPolicy.selectedDispatch(for: family,
                                                                chunkTokens: tokenCount) == .qmm {
                prefillQMM.encode(commandBuffer: commandBuffer,
                                  weights: weights.buffer,
                                  weightsOffset: Int(weights.offset),
                                  scales: weights.buffer,
                                  scalesOffset: Int(weights.scaleOffset),
                                  biases: weights.buffer,
                                  biasesOffset: Int(weights.biasOffset),
                                  x: x,
                                  y: y,
                                  t: tokenCount,
                                  n: rows,
                                  k: columns)
                return
            }
            // A verification block reads each weight once for all its rows,
            // with the per-row arithmetic of the loop below.
            if isSpeculativeVerification, verifySharedWeightReads,
               int4.encodeRows(commandBuffer: commandBuffer,
                               weights: weights.buffer,
                               weightsOffset: Int(weights.offset),
                               scales: weights.buffer,
                               scalesOffset: Int(weights.scaleOffset),
                               biases: weights.buffer,
                               biasesOffset: Int(weights.biasOffset),
                               x: x, xStride: xStrideElements,
                               y: y, yStride: yStrideElements,
                               m: UInt32(rows), n: UInt32(columns),
                               rowCount: tokenCount) {
                return
            }
            for row in 0..<tokenCount {
                int4.encode(commandBuffer: commandBuffer,
                            weights: weights.buffer,
                            weightsOffset: Int(weights.offset),
                            scales: weights.buffer,
                            scalesOffset: Int(weights.scaleOffset),
                            biases: weights.buffer,
                            biasesOffset: Int(weights.biasOffset),
                            x: x,
                            xOffset: row * xStrideElements * MemoryLayout<Float16>.stride,
                            y: y,
                            yOffset: row * yStrideElements * MemoryLayout<Float16>.stride,
                            m: UInt32(rows),
                            n: UInt32(columns))
            }
        }

        let concurrentPrefillProjectionsEnabled =
            ProcessInfo.processInfo.environment["TUFF_PREFILL_CONCURRENT_PROJ"] != "off"

        /// Runs independent batched MPP projections that read the same `x` into
        /// disjoint output buffers in one concurrent compute encoder, keeping
        /// `x` hot in L2 and overlapping narrow projections (e.g. GDN a/b, K/V)
        /// with wider ones. Bit-identical to calling `encodeInt4Projection` in sequence.
        func encodeConcurrentInt4Projections(
            commandBuffer: MTLCommandBuffer,
            x: MTLBuffer,
            columns: Int,
            tokenCount: Int,
            projections: [(family: PrefillProjectionFamily, weights: TensorView, y: MTLBuffer, rows: Int)]
        ) {
            if concurrentPrefillProjectionsEnabled,
               projections.count > 1,
               PrefillBatchingPolicy.batchesProjections(
                   tokenCount: tokenCount,
                   speculativeVerification: isSpeculativeVerification),
               let mpp = prefillMPPAffine,
               projections.allSatisfy({
                   $0.family != .routed && mpp.accepts(
                       scalesOffset: Int($0.weights.scaleOffset),
                       biasesOffset: Int($0.weights.biasOffset),
                       xOffset: 0, yOffset: 0,
                       m: tokenCount, n: $0.rows, k: columns)
               }) {
                SharedComputeEncoding.close(commandBuffer)
                if let encoder = commandBuffer.makeComputeCommandEncoder(dispatchType: .concurrent) {
                    for proj in projections {
                        mpp.encode(into: encoder,
                                   weights: proj.weights.buffer,
                                   weightsOffset: Int(proj.weights.offset),
                                   scales: proj.weights.buffer,
                                   scalesOffset: Int(proj.weights.scaleOffset),
                                   biases: proj.weights.buffer,
                                   biasesOffset: Int(proj.weights.biasOffset),
                                   x: x, xOffset: 0, y: proj.y, yOffset: 0,
                                   m: tokenCount, n: proj.rows, k: columns)
                    }
                    encoder.endEncoding()
                    return
                }
            }
            for proj in projections {
                encodeInt4Projection(commandBuffer: commandBuffer,
                                     family: proj.family,
                                     weights: proj.weights,
                                     x: x,
                                     y: proj.y,
                                     rows: proj.rows,
                                     columns: columns,
                                     tokenCount: tokenCount,
                                     xStrideElements: columns,
                                     yStrideElements: proj.rows)
            }
        }

        func copyPrefillKV(commandBuffer: MTLCommandBuffer,
                           source: MTLBuffer,
                           destination: (buffer: MTLBuffer, offset: Int, stride: Int),
                           sourceTokenOffset: Int,
                           tokenCount: Int,
                           bytesPerToken: Int) throws {
            guard tokenCount > 0 else { return }
            guard let blit = commandBuffer.makeBlitCommandEncoder() else {
                throw ModelError.residentBufferWrapFailed
            }
            blit.copy(from: source,
                      sourceOffset: sourceTokenOffset * bytesPerToken,
                      to: destination.buffer,
                      destinationOffset: destination.offset,
                      size: tokenCount * bytesPerToken)
            blit.endEncoding()
        }

        func copyPrefillKVToCache(commandBuffer: MTLCommandBuffer,
                                  kv: KVCacheManager,
                                  layer: Int,
                                  startPosition: Int,
                                  tokenCount: Int,
                                  keySource: MTLBuffer,
                                  valueSource: MTLBuffer,
                                  bytesPerToken: Int) throws {
            let capacity = kv.capacity(layer: layer)
            let physicalStart = startPosition % capacity
            let firstSpan = min(tokenCount, capacity - physicalStart)
            let keyFirst = kv.kRange(layer: layer, start: startPosition, count: firstSpan)
            let valueFirst = kv.vRange(layer: layer, start: startPosition, count: firstSpan)
            try copyPrefillKV(commandBuffer: commandBuffer,
                              source: keySource,
                              destination: keyFirst,
                              sourceTokenOffset: 0,
                              tokenCount: firstSpan,
                              bytesPerToken: bytesPerToken)
            try copyPrefillKV(commandBuffer: commandBuffer,
                              source: valueSource,
                              destination: valueFirst,
                              sourceTokenOffset: 0,
                              tokenCount: firstSpan,
                              bytesPerToken: bytesPerToken)
            guard firstSpan < tokenCount else { return }

            let secondCount = tokenCount - firstSpan
            let secondStart = startPosition + firstSpan
            let keySecond = kv.kRange(layer: layer, start: secondStart, count: secondCount)
            let valueSecond = kv.vRange(layer: layer, start: secondStart, count: secondCount)
            try copyPrefillKV(commandBuffer: commandBuffer,
                              source: keySource,
                              destination: keySecond,
                              sourceTokenOffset: firstSpan,
                              tokenCount: secondCount,
                              bytesPerToken: bytesPerToken)
            try copyPrefillKV(commandBuffer: commandBuffer,
                              source: valueSource,
                              destination: valueSecond,
                              sourceTokenOffset: firstSpan,
                              tokenCount: secondCount,
                              bytesPerToken: bytesPerToken)
        }

        prefillChunkState.markDirty(startPosition: startPosition, tokenCount: tokens.count)

        guard var cb = makePrefillCommandBuffer(
            "prefill start=\(startPosition) count=\(tokens.count) layer=0 phase=embed_attention") else {
            throw ModelError.residentBufferWrapFailed
        }
        let residualStreams = cfg.hyperConnection.isEnabled
            ? cfg.hyperConnection.streamCount : 1
        let residualRowElements = D * residualStreams
        if let embeddingOverride {
            // The override spans the whole chunk — the planner emits image spans
            // as standalone chunks — so the INT4 gather it would cover is
            // skipped rather than encoded and fully overwritten.
            let rowBytes = D * MemoryLayout<Float16>.stride
            let bytes = t * rowBytes
            guard embeddingOverride.length >= bytes,
                  let blit = cb.makeBlitCommandEncoder() else {
                throw VisionRuntimeError.invalidInput(
                    "projected image feature buffer is too small")
            }
            if residualStreams == 1 {
                blit.copy(from: embeddingOverride, sourceOffset: 0,
                          to: scratch.hidden, destinationOffset: 0, size: bytes)
            } else {
                // Image features arrive packed; the residual keeps a token's
                // streams side by side, so each row lands on its own stride
                // and the tiling below fills the rest.
                let destinationStride = residualRowElements * MemoryLayout<Float16>.stride
                for token in 0..<t {
                    blit.copy(from: embeddingOverride,
                              sourceOffset: token * rowBytes,
                              to: scratch.hidden,
                              destinationOffset: token * destinationStride,
                              size: rowBytes)
                }
            }
            blit.endEncoding()
        } else if let prism {
            try prism.encodeEmbedding(commandBuffer: cb, model: model, weight: emb,
                                      tokens: tokenBuffer, output: scratch.hidden,
                                      width: D, vocabulary: cfg.vocabSize, count: t)
        } else {
            prefillEmbed.encode(commandBuffer: cb,
                                table: emb.buffer,
                                tableOffset: Int(emb.offset),
                                scales: emb.buffer,
                                scalesOffset: Int(emb.scaleOffset),
                                biases: emb.buffer,
                                biasesOffset: Int(emb.biasOffset),
                                tokens: tokenBuffer,
                                out: scratch.hidden,
                                t: UInt32(t),
                                d: UInt32(D),
                                outScale: embedOutScale,
                                outStrideElements: UInt32(residualRowElements))
        }

        if cfg.hasPerLayerInputs {
            let plan = PerLayerEmbeddingPlan(config: cfg)
            let identity = model.perLayerEmbedding
            prefillEmbed.encode(
                commandBuffer: cb,
                table: identity.buffer,
                tableOffset: Int(identity.offset),
                scales: identity.buffer,
                scalesOffset: Int(identity.scaleOffset),
                biases: identity.buffer,
                biasesOffset: Int(identity.biasOffset),
                tokens: tokenBuffer,
                out: scratch.pleIdentity,
                t: UInt32(t),
                d: UInt32(plan.packedWidth),
                outScale: plan.tokenIdentityScale)
            encodeInt4Projection(
                commandBuffer: cb,
                family: .shared,
                weights: model.perLayerModelProjection,
                x: scratch.hidden,
                y: scratch.pleContext,
                rows: plan.packedWidth,
                columns: D,
                tokenCount: t,
                xStrideElements: D,
                yStrideElements: plan.packedWidth)
        }

        // Four residual streams start from the same embedding and diverge only
        // through what each block injects, exactly as the decode path tiles a
        // single token's row.
        let streams = cfg.hyperConnection.streamCount
        if cfg.hyperConnection.isEnabled, let hc = prefillHyperConnection {
            hc.encodeTileEmbedding(commandBuffer: cb, hidden: scratch.hidden,
                                   tokens: t, hiddenSize: D, streamCount: streams)
        }

        /// The chunk-scale twin of `encodeHyperConnectionRead`: normalize every
        /// stream, mix them down through the low rank and back up, collapse to
        /// `hcMixed`, and leave the per-stream injection gate in `hcInject`.
        /// `layer: nil` selects the model-level mixer, which only collapses.
        func encodePrefillHyperConnectionRead(
            _ cb: MTLCommandBuffer,
            slot: Model.HyperConnectionSlot,
            layer L: Int?
        ) throws {
            guard let hc = prefillHyperConnection else {
                preconditionFailure("hyper-connection chunk encode without its kernels")
            }
            let lowRank = cfg.hyperConnection.lowRank
            let stacked = D * streams
            let norm = try model.hyperConnectionNorm(slot: slot, layer: L)
            hc.encodeGroupedCenteredNorm(
                commandBuffer: cb, x: scratch.hidden,
                weight: norm.buffer, weightOffset: Int(norm.offset),
                out: scratch.normed, tokens: t, hiddenSize: D,
                streamCount: streams, eps: eps)
            let down = try model.hyperConnectionMixDown(slot: slot, layer: L)
            encodeInt4Projection(commandBuffer: cb, family: .shared, weights: down,
                                 x: scratch.normed, y: scratch.hcLowRank,
                                 rows: lowRank, columns: stacked,
                                 tokenCount: t,
                                 xStrideElements: stacked,
                                 yStrideElements: lowRank)
            hc.encodeLowRankSilu(commandBuffer: cb, x: scratch.hcLowRank,
                                 tokens: t, lowRank: lowRank, streamCount: streams)
            let up = try model.hyperConnectionMixUp(slot: slot, layer: L)
            encodeInt4Projection(commandBuffer: cb, family: .shared, weights: up,
                                 x: scratch.hcLowRank, y: scratch.hcMixUp,
                                 rows: stacked, columns: lowRank,
                                 tokenCount: t,
                                 xStrideElements: lowRank,
                                 yStrideElements: stacked)
            hc.encodeCombine(commandBuffer: cb, up: scratch.hcMixUp,
                             normed: scratch.normed, mixed: scratch.hcMixed,
                             tokens: t, hiddenSize: D, streamCount: streams)
            guard let L else { return }
            let gate = try model.hyperConnectionInject(slot: slot, layer: L)
            encodeInt4Projection(commandBuffer: cb, family: .shared, weights: gate,
                                 x: scratch.normed, y: scratch.hcInject,
                                 rows: streams, columns: stacked,
                                 tokenCount: t,
                                 xStrideElements: stacked,
                                 yStrideElements: streams)
        }

        func encodePrefillHyperConnectionWrite(_ cb: MTLCommandBuffer,
                                               branch: MTLBuffer) {
            guard let hc = prefillHyperConnection else {
                preconditionFailure("hyper-connection chunk write without its kernels")
            }
            hc.encodeInject(commandBuffer: cb, hidden: scratch.hidden,
                            branch: branch, injectionRaw: scratch.hcInject,
                            tokens: t, hiddenSize: D, streamCount: streams)
        }

        // What a block reads. With hyper-connections it is the stream mixture;
        // otherwise the norm that precedes the block, as before.
        let usesHyperConnections = cfg.hyperConnection.isEnabled
        let blockInput = usesHyperConnections ? scratch.hcMixed : scratch.normed
        let ffnInput = usesHyperConnections ? scratch.hcMixed : scratch.routedX

        // A verification block commits its layers in groups, so the GPU
        // starts on the first layers while the CPU encodes the rest. Command
        // buffers on one queue run in order; errors are checked at the end.
        var verifyInFlight: [MTLCommandBuffer] = []
        // What a pipelined verification layer's routed buffers read (tile
        // fetches, argument and metadata buffers), held until the block ends.
        var verifyRetained: [Any] = []
        // Previous layer's routed buffers when normal prefill chains `tailCB`
        // into layer L+1's attention CB; drained right after L+1's CB commits.
        var prefillPrevInFlight: [MTLCommandBuffer] = []
        var prefillPrevRetained: [Any] = []
        // A throw leaves nothing reading freed scratch.
        defer {
            for buffer in prefillPrevInFlight { waitUntilCompleted(buffer) }
            withExtendedLifetime(prefillPrevRetained) {}
            for buffer in verifyInFlight { waitUntilCompleted(buffer) }
            withExtendedLifetime(verifyRetained) {}
        }
        func drainPrefillPrevLayer() throws {
            guard !prefillPrevInFlight.isEmpty else { return }
            let buffers = prefillPrevInFlight
            let retained = prefillPrevRetained
            prefillPrevInFlight.removeAll(keepingCapacity: true)
            prefillPrevRetained.removeAll(keepingCapacity: true)
            var firstError: Error?
            withExtendedLifetime(retained) {
                for buffer in buffers {
                    do {
                        try waitForCompletion(buffer)
                    } catch {
                        if firstError == nil { firstError = error }
                    }
                }
            }
            if let firstError { throw firstError }
        }
        func finishStagedDenseChunkLayer(_ layer: Int) throws {
            guard model.stagesDenseLayers || debugChunkLayerSink != nil else {
                if isSpeculativeVerification, verifyFlushLayers > 0,
                   (layer + 1) % verifyFlushLayers == 0, layer + 1 < cfg.numLayers,
                   let next = makePrefillCommandBuffer("verify layer \(layer + 1)") {
                    cb.commit()
                    verifyInFlight.append(cb)
                    cb = next
                }
                return
            }
            cb.commit()
            try waitForCompletion(cb)
            if let sink = debugChunkLayerSink {
                sink(layer, try readChunkResidualTail(scratch: scratch, tokens: t, streams: 1))
            }
            guard let next = makePrefillCommandBuffer("dense staged layer \(layer + 1)") else {
                throw ModelError.residentBufferWrapFailed
            }
            cb = next
        }

        for L in 0..<cfg.numLayers {
            if cfg.feedForwardKind == .mixtureOfExperts {
                model.beginOpeningRoutedExpertStreamer(layer: L)
            }
            if model.stagesDenseLayers {
                try drainPrefillPrevLayer()
            }
            try model.prepareDenseLayer(L)
            let views = layerViews[L]
            let isLinear = cfg.layerIsLinear(L)
            let isFull = cfg.fullAttentionLayerMask[L] == 1
            let headDim = isFull ? cfg.fullHeadDim : cfg.headDim
            let numKVHeads = isFull ? cfg.numFullKVHeads : cfg.numKVHeads
            let qDim = cfg.numHeads * headDim
            let kvDim = numKVHeads * headDim

            if usesHyperConnections {
                // The n-gram embedding joins the residual before the layer's
                // first hyper-connection reads it, one token at a time so the
                // dilated convolution sees the same window a sequential decode
                // would.
                if cfg.ngramEmbedding.isEnabled, L == cfg.ngramEmbedding.layer {
                    let rows = try ngramGather!.values()
                    let width = cfg.ngramEmbedding.embedDim
                    let stacked = D * streams
                    let canBatchNgram = Self.prefillNgramBatch
                        && !isSpeculativeVerification
                        && t >= 2
                        && prefillHyperConnection != nil
                        && ngramPLE != nil
                        && pleConvHistory != nil
                        && scratch.ngramEmbedding.length >= rows.count * MemoryLayout<Float16>.stride
                    if canBatchNgram,
                       let ple = ngramPLE,
                       let hc = prefillHyperConnection,
                       let history = pleConvHistory {
                        let ngram = cfg.ngramEmbedding
                        let capacity = scratch.ngramEmbedding.length / MemoryLayout<Float16>.stride
                        scratch.ngramEmbedding.contents().withMemoryRebound(
                            to: Float16.self, capacity: capacity
                        ) { destination in
                            rows.withUnsafeBufferPointer { source in
                                if let base = source.baseAddress {
                                    destination.update(from: base, count: rows.count)
                                }
                            }
                        }
                        // Reuse dead prefill scratch buffers (zero extra RAM):
                        // normed = keys [t, S*D], hcMixed = values [t, D],
                        // hcMixUp = queries [t, S*D], h1 = gated [t, S*D],
                        // h2 = normedConv [t, S*D], denseX = convOut [t, S*D].
                        // Keep the exact FP32 factored GEMV arithmetic decode
                        // uses for both n-gram projections so residual and conv
                        // history stay bit-identical to token-by-token decode.
                        func encodeNgramGEMV(_ weights: TensorView,
                                             x: MTLBuffer, y: MTLBuffer,
                                             rows: Int, columns: Int) {
                            let half = MemoryLayout<Float16>.stride
                            var offset = 0
                            while offset < t {
                                let count = min(DequantInt4GEMV.maximumSharedRows, t - offset)
                                let xOff = offset * columns * half
                                let yOff = offset * rows * half
                                if count >= 2,
                                   int4.encodeRows(commandBuffer: cb,
                                                   weights: weights.buffer,
                                                   weightsOffset: Int(weights.offset),
                                                   scales: weights.buffer,
                                                   scalesOffset: Int(weights.scaleOffset),
                                                   biases: weights.buffer,
                                                   biasesOffset: Int(weights.biasOffset),
                                                   x: x, xOffset: xOff, xStride: columns,
                                                   y: y, yOffset: yOff, yStride: rows,
                                                   m: UInt32(rows), n: UInt32(columns),
                                                   rowCount: count) {
                                    offset += count
                                } else {
                                    int4.encode(commandBuffer: cb,
                                                weights: weights.buffer,
                                                weightsOffset: Int(weights.offset),
                                                scales: weights.buffer,
                                                scalesOffset: Int(weights.scaleOffset),
                                                biases: weights.buffer,
                                                biasesOffset: Int(weights.biasOffset),
                                                x: x, xOffset: xOff,
                                                y: y, yOffset: yOff,
                                                m: UInt32(rows), n: UInt32(columns))
                                    offset += 1
                                }
                            }
                        }
                        let keyProjection = try model.ngramKeyProjection(layer: L)
                        encodeNgramGEMV(keyProjection, x: scratch.ngramEmbedding, y: scratch.normed,
                                        rows: stacked, columns: width)
                        let keyNorm = try model.ngramKeyNorm(layer: L)
                        hc.encodeGroupedCenteredNorm(commandBuffer: cb,
                                                     x: scratch.normed,
                                                     weight: keyNorm.buffer,
                                                     weightOffset: Int(keyNorm.offset),
                                                     out: scratch.normed,
                                                     tokens: t, hiddenSize: D,
                                                     streamCount: streams, eps: 1e-6)
                        let valueProjection = try model.ngramValueProjection(layer: L)
                        encodeNgramGEMV(valueProjection, x: scratch.ngramEmbedding, y: scratch.hcMixed,
                                        rows: D, columns: width)
                        let queryNorm = try model.ngramQueryNorm(layer: L)
                        hc.encodeGroupedCenteredNorm(commandBuffer: cb,
                                                     x: scratch.hidden,
                                                     weight: queryNorm.buffer,
                                                     weightOffset: Int(queryNorm.offset),
                                                     out: scratch.hcMixUp,
                                                     tokens: t, hiddenSize: D,
                                                     streamCount: streams, eps: 1e-6)
                        ple.encodeGateValuesRows(commandBuffer: cb,
                                                 keys: scratch.normed,
                                                 queries: scratch.hcMixUp,
                                                 values: scratch.hcMixed,
                                                 out: scratch.h1,
                                                 tokens: t, hiddenSize: D,
                                                 streamCount: streams)
                        let convNorm = try model.ngramConvNorm(layer: L)
                        hc.encodeGroupedCenteredNorm(commandBuffer: cb,
                                                     x: scratch.h1,
                                                     weight: convNorm.buffer,
                                                     weightOffset: Int(convNorm.offset),
                                                     out: scratch.h2,
                                                     tokens: t, hiddenSize: D,
                                                     streamCount: streams, eps: 1e-6)
                        let historyRows = (ngram.convKernelSize - 1) * ngram.ngramSize + 1
                        let convWeight = try model.ngramConv1D(layer: L)
                        ple.encodeDepthwiseConvPrefill(commandBuffer: cb,
                                                       history: history,
                                                       current: scratch.h2,
                                                       weight: convWeight.buffer,
                                                       weightOffset: Int(convWeight.offset),
                                                       out: scratch.denseX,
                                                       tokens: t, width: stacked,
                                                       taps: ngram.convKernelSize,
                                                       dilation: ngram.ngramSize,
                                                       historyLength: historyRows)
                        ple.encodeHistoryUpdate(commandBuffer: cb,
                                                history: history,
                                                current: scratch.h2,
                                                tokens: t, width: stacked,
                                                length: historyRows)
                        elementwise!.encodeResidualAdd(commandBuffer: cb,
                                                       hidden: scratch.hidden,
                                                       delta: scratch.h1,
                                                       count: t * stacked)
                        elementwise!.encodeResidualAdd(commandBuffer: cb,
                                                       hidden: scratch.hidden,
                                                       delta: scratch.denseX,
                                                       count: t * stacked)
                    } else {
                        let stride = D * streams * MemoryLayout<Float16>.stride
                        for index in tokens.indices.map({ $0 - tokens.startIndex }) {
                            try encodeNgramPLE(cb, layer: L,
                                               gathered: rows[(index * width)..<((index + 1) * width)],
                                               residual: scratch.hidden,
                                               residualOffset: index * stride,
                                               embeddingStaging: scratch.ngramEmbedding,
                                               embeddingRow: index)
                        }
                    }
                }
                // The two hyper-connection modules carry the only norms in the
                // layer; there is no `input_layernorm` to encode.
                try encodePrefillHyperConnectionRead(cb, slot: .attention, layer: L)
            } else if let prism {
                prism.encodeNorm(commandBuffer: cb, weight: views.inputNorm!,
                                 input: scratch.hidden, output: scratch.normed,
                                 width: D, rows: t, eps: eps)
            } else {
                prefillRMS.encodeBF16W(commandBuffer: cb,
                                       x: scratch.hidden,
                                       weight: views.inputNorm!.buffer,
                                       weightOffset: Int(views.inputNorm!.offset),
                                       out: scratch.normed,
                                       t: UInt32(t),
                                       d: UInt32(D),
                                       eps: eps)
            }
            if isLinear {
                // Gated-DeltaNet linear attention over the chunk: batched
                // projections, causal conv (+ tail carry), delta-rule
                // recurrence, gated norm, out_proj. No KV writes, no
                // attention, no blit.
                guard let gdn, let gdnState else {
                    preconditionFailure("linear-attention layer without GDN kernels")
                }
                let la = cfg.linearAttention
                if let prism, let prismGDN {
                    try prism.encode(commandBuffer: cb, model: model, weight: views.linQKV!,
                                     input: blockInput, output: scratch.q, columns: D,
                                     outputs: la.qkvDim, rows: t, inputStride: D, outputStride: la.qkvDim)
                    try prism.encode(commandBuffer: cb, model: model, weight: views.linZ!,
                                     input: blockInput, output: scratch.gdnZ, columns: D,
                                     outputs: la.valueDim, rows: t, inputStride: D, outputStride: la.valueDim)
                    // One dispatch per step for the whole chunk. Through 10.3
                    // these ran once per token: six dispatches per token per
                    // GDN layer, which dominated Bonsai's prefill.
                    if isSpeculativeVerification {
                        // The decode step's dual kernel, row by row.
                        prism.encodeFloatDualRows(commandBuffer: cb, weightA: views.linA!, weightB: views.linB!,
                                                  input: blockInput, outputA: scratch.gdnA,
                                                  outputB: scratch.gdnB, columns: D,
                                                  outputs: la.numVHeads, rows: t, inputStride: D)
                    } else {
                    prism.encodeFloatRows(commandBuffer: cb, weight: views.linA!, input: blockInput,
                                          output: scratch.gdnA, columns: D, outputs: la.numVHeads,
                                          rows: t, inputStride: D)
                    prism.encodeFloatRows(commandBuffer: cb, weight: views.linB!, input: blockInput,
                                          output: scratch.gdnB, columns: D, outputs: la.numVHeads,
                                          rows: t, inputStride: D)
                    }
                    if isSpeculativeVerification {
                        try journalGDNLayer(cb, layer: L, rows: t, qkv: scratch.q,
                                            a: scratch.gdnA, b: scratch.gdnB,
                                            conv: views.linConv!, aLog: views.linALog!,
                                            dtBias: views.linDtBias!)
                    }
                    prismGDN.encodeConvPrefill(commandBuffer: cb, tail: gdnState.convTailBuffer(layer: L),
                                               qkv: scratch.q, weight: views.linConv!,
                                               output: scratch.gdnConvOut, rows: t)
                    gdn.encodeQKNorm(commandBuffer: cb, convOut: scratch.gdnConvOut, rows: t)
                    prismGDN.encodeDeltaPrefill(commandBuffer: cb, convOut: scratch.gdnConvOut,
                                                a: scratch.gdnA, b: scratch.gdnB, aLog: views.linALog!,
                                                dtBias: views.linDtBias!, state: gdnState.stateBuffer(layer: L),
                                                output: scratch.gdnY, rows: t)
                    prismGDN.encodeGatedNormPrefill(commandBuffer: cb, y: scratch.gdnY, z: scratch.gdnZ,
                                                    weight: views.linNorm!, output: scratch.attentionOutput,
                                                    rows: t)
                    try prism.encode(commandBuffer: cb, model: model, weight: views.linOut!,
                                     input: scratch.attentionOutput, output: scratch.h1,
                                     columns: la.valueDim, outputs: D, rows: t,
                                     inputStride: la.valueDim, outputStride: D)
                } else {
                encodeConcurrentInt4Projections(
                    commandBuffer: cb,
                    x: blockInput,
                    columns: D,
                    tokenCount: t,
                    projections: [
                        (.q, views.linQKV!, scratch.q, la.qkvDim),
                        (.kv, views.linZ!, scratch.gdnZ, la.valueDim),
                        (.kv, views.linA!, scratch.gdnA, la.numVHeads),
                        (.kv, views.linB!, scratch.gdnB, la.numVHeads),
                    ])
                let convW = views.linConv!
                let tail = gdnState.convTailBuffer(layer: L)
                if isSpeculativeVerification {
                    try journalGDNLayer(cb, layer: L, rows: t, qkv: scratch.q,
                                        a: scratch.gdnA, b: scratch.gdnB,
                                        conv: convW, aLog: views.linALog!,
                                        dtBias: views.linDtBias!)
                }
                gdn.encodeConvPrefill(commandBuffer: cb,
                                      tail: tail,
                                      qkvRows: scratch.q,
                                      convWeight: convW.buffer,
                                      convWeightOffset: Int(convW.offset),
                                      out: scratch.gdnConvOut,
                                      rows: t,
                                      decodeOrder: isSpeculativeVerification)
                gdn.encodeConvTailUpdate(commandBuffer: cb,
                                         tail: tail,
                                         qkvRows: scratch.q,
                                         rows: t)
                gdn.encodeQKNorm(commandBuffer: cb,
                                 convOut: scratch.gdnConvOut,
                                 rows: t)
                let aLog = views.linALog!
                let dtBias = views.linDtBias!
                gdn.encodeDeltaStepPrefill(commandBuffer: cb,
                                           convOut: scratch.gdnConvOut,
                                           aProj: scratch.gdnA,
                                           bProj: scratch.gdnB,
                                           aLog: aLog.buffer,
                                           aLogOffset: Int(aLog.offset),
                                           dtBias: dtBias.buffer,
                                           dtBiasOffset: Int(dtBias.offset),
                                           state: gdnState.stateBuffer(layer: L),
                                           y: scratch.gdnY,
                                           rows: t)
                let gatedNormW = views.linNorm!
                gdn.encodeGatedNorm(commandBuffer: cb,
                                    y: scratch.gdnY,
                                    z: scratch.gdnZ,
                                    weight: gatedNormW.buffer,
                                    weightOffset: Int(gatedNormW.offset),
                                    out: scratch.attentionOutput,
                                    rows: t)
                encodeInt4Projection(commandBuffer: cb,
                                     family: .o,
                                     weights: views.linOut!,
                                     x: scratch.attentionOutput,
                                     y: scratch.h1,
                                     rows: D,
                                     columns: la.valueDim,
                                     tokenCount: t,
                                     xStrideElements: la.valueDim,
                                     yStrideElements: D)
                }
            } else {
                let qProjRows = cfg.attnOutputGate ? 2 * qDim : qDim
                if let prism {
                    for (weight, output, width) in [(views.q!, scratch.q, qProjRows),
                                                    (views.k!, scratch.kStage, kvDim),
                                                    (views.v!, scratch.vStage, kvDim)] {
                        try prism.encode(commandBuffer: cb, model: model, weight: weight,
                                         input: blockInput, output: output, columns: D,
                                         outputs: width, rows: t, inputStride: D, outputStride: width)
                    }
                } else {
                if !cfg.layerSharesKV(L) {
                    encodeConcurrentInt4Projections(
                        commandBuffer: cb,
                        x: blockInput,
                        columns: D,
                        tokenCount: t,
                        projections: [
                            (.q, views.q!, scratch.q, qProjRows),
                            (.kv, views.k!, scratch.kStage, kvDim),
                            (.kv, views.v!, scratch.vStage, kvDim),
                        ])
                } else {
                    encodeInt4Projection(commandBuffer: cb,
                                         family: .q,
                                         weights: views.q!,
                                         x: blockInput,
                                         y: scratch.q,
                                         rows: qProjRows,
                                         columns: D,
                                         tokenCount: t,
                                         xStrideElements: D,
                                         yStrideElements: qProjRows)
                }
                }

                // The attention input Q: the packed q_proj output is split
                // into per-head query/gate halves for gated architectures.
                let attnQ: MTLBuffer
                if cfg.attnOutputGate {
                    elementwise!.encodeSplitQGate(commandBuffer: cb,
                                                  packed: scratch.q,
                                                  q: scratch.attnQ,
                                                  gate: scratch.attnGate,
                                                  heads: cfg.numHeads,
                                                  dim: headDim,
                                                  rows: t)
                    attnQ = scratch.attnQ
                } else {
                    attnQ = scratch.q
                }

                if let prism {
                    prism.encodeNorm(commandBuffer: cb, weight: views.qNorm!, input: attnQ,
                                     output: attnQ, width: headDim, rows: t * cfg.numHeads, eps: eps)
                    prism.encodeNorm(commandBuffer: cb, weight: views.kNorm!, input: scratch.kStage,
                                     output: scratch.kStage, width: headDim, rows: t * numKVHeads, eps: eps)
                    for row in 0..<t {
                        let position = UInt32(startPosition + row)
                        let rotaryDim = UInt32(Double(headDim) * cfg.partialRotaryFactor)
                        rope!.encodeNeoxSubdim(commandBuffer: cb, data: attnQ,
                                               dataOffset: row * qDim * 2, position: position,
                                               headDim: UInt32(headDim), numHeads: UInt32(cfg.numHeads),
                                               rotaryDim: rotaryDim, theta: Float(cfg.fullRopeTheta))
                        rope!.encodeNeoxSubdim(commandBuffer: cb, data: scratch.kStage,
                                               dataOffset: row * kvDim * 2, position: position,
                                               headDim: UInt32(headDim), numHeads: UInt32(numKVHeads),
                                               rotaryDim: rotaryDim, theta: Float(cfg.fullRopeTheta))
                    }
                } else if cfg.layerSharesKV(L) {
                    let rotatedPairs = isFull
                        ? UInt32(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor / 2.0)
                        : UInt32(headDim / 2)
                    prefillQKVEpilogue.encodeGemmaQOnly(
                        commandBuffer: cb,
                        q: attnQ,
                        qWeight: views.qNorm!.buffer,
                        qWeightOffset: Int(views.qNorm!.offset),
                        startPosition: UInt32(startPosition),
                        queryCount: UInt32(t),
                        headDim: UInt32(headDim),
                        numQHeads: UInt32(cfg.numHeads),
                        qTokenStrideElements: UInt32(qDim),
                        theta: isFull ? Float(cfg.fullRopeTheta) : Float(cfg.ropeTheta),
                        rotatedPairs: rotatedPairs,
                        eps: eps)
                } else if cfg.usesProjectionWideQKNorm {
                    let rotaryDim = UInt32(Double(headDim) * cfg.partialRotaryFactor)
                    prefillRMS.encodeBF16W(
                        commandBuffer: cb,
                        x: attnQ,
                        weight: views.qNorm!.buffer,
                        weightOffset: Int(views.qNorm!.offset),
                        out: attnQ,
                        t: UInt32(t), d: UInt32(qDim), eps: eps)
                    prefillRMS.encodeBF16W(
                        commandBuffer: cb,
                        x: scratch.kStage,
                        weight: views.kNorm!.buffer,
                        weightOffset: Int(views.kNorm!.offset),
                        out: scratch.kStage,
                        t: UInt32(t), d: UInt32(kvDim), eps: eps)
                    prefillQKVEpilogue.encodeProjectionWideNeoxSubdimRoPE(
                        commandBuffer: cb,
                        q: attnQ, k: scratch.kStage,
                        startPosition: UInt32(startPosition),
                        queryCount: UInt32(t),
                        headDim: UInt32(headDim),
                        numQHeads: UInt32(cfg.numHeads),
                        numKVHeads: UInt32(numKVHeads),
                        qTokenStrideElements: UInt32(qDim),
                        kvTokenStrideElements: UInt32(kvDim),
                        theta: Float(cfg.fullRopeTheta),
                        rotaryDim: rotaryDim)
                } else if cfg.ropeNeoxSubdim {
                    let rotaryDim = UInt32(Double(headDim) * cfg.partialRotaryFactor)
                    if let mropeBuffers {
                        prefillQKVEpilogue.encodeMRoPENeoxSubdimNoVNorm(
                            commandBuffer: cb,
                            q: attnQ,
                            k: scratch.kStage,
                            qWeight: views.qNorm!.buffer,
                            qWeightOffset: Int(views.qNorm!.offset),
                            kWeight: views.kNorm!.buffer,
                            kWeightOffset: Int(views.kNorm!.offset),
                            queryCount: UInt32(t),
                            headDim: UInt32(headDim),
                            numQHeads: UInt32(cfg.numHeads),
                            numKVHeads: UInt32(numKVHeads),
                            qTokenStrideElements: UInt32(qDim),
                            kvTokenStrideElements: UInt32(kvDim),
                            theta: Float(cfg.fullRopeTheta),
                            rotaryDim: rotaryDim,
                            eps: eps,
                            temporalPositions: mropeBuffers.temporal,
                            heightPositions: mropeBuffers.height,
                            widthPositions: mropeBuffers.width,
                            centered: cfg.normWeightsCenteredAtZero)
                    } else {
                        prefillQKVEpilogue.encodeNeoxSubdimNoVNorm(
                        commandBuffer: cb,
                        q: attnQ,
                        k: scratch.kStage,
                        qWeight: views.qNorm!.buffer,
                        qWeightOffset: Int(views.qNorm!.offset),
                        kWeight: views.kNorm!.buffer,
                        kWeightOffset: Int(views.kNorm!.offset),
                        startPosition: UInt32(startPosition),
                        queryCount: UInt32(t),
                        headDim: UInt32(headDim),
                        numQHeads: UInt32(cfg.numHeads),
                        numKVHeads: UInt32(numKVHeads),
                        qTokenStrideElements: UInt32(qDim),
                        kvTokenStrideElements: UInt32(kvDim),
                        theta: Float(cfg.fullRopeTheta),
                        rotaryDim: rotaryDim,
                        eps: eps,
                        centered: cfg.normWeightsCenteredAtZero)
                    }
                } else {
                    let rotatedPairs = isFull
                        ? UInt32(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor / 2.0)
                        : UInt32(headDim / 2)
                    prefillQKVEpilogue.encode(commandBuffer: cb,
                                               q: attnQ,
                                               k: scratch.kStage,
                                               v: scratch.vStage,
                                               qWeight: views.qNorm!.buffer,
                                               qWeightOffset: Int(views.qNorm!.offset),
                                               kWeight: views.kNorm!.buffer,
                                               kWeightOffset: Int(views.kNorm!.offset),
                                               startPosition: UInt32(startPosition),
                                               queryCount: UInt32(t),
                                               headDim: UInt32(headDim),
                                               numQHeads: UInt32(cfg.numHeads),
                                               numKVHeads: UInt32(numKVHeads),
                                               qTokenStrideElements: UInt32(qDim),
                                               kvTokenStrideElements: UInt32(kvDim),
                                               theta: isFull ? Float(cfg.fullRopeTheta) : Float(cfg.ropeTheta),
                                               rotatedPairs: rotatedPairs,
                                               eps: eps)
                }

                if let kv, !cfg.layerSharesKV(L) {
                    let bytes = t * kvDim * MemoryLayout<Float16>.stride
                    try copyPrefillKVToCache(commandBuffer: cb,
                                             kv: kv,
                                             layer: L,
                                             startPosition: startPosition,
                                             tokenCount: t,
                                             keySource: scratch.kStage,
                                             valueSource: scratch.vStage,
                                             bytesPerToken: bytes / t)
                }
                let params = PrefillAttentionParams(
                        startPosition: UInt32(startPosition),
                        queryCount: UInt32(t),
                        headDim: UInt32(headDim),
                        numQHeads: UInt32(cfg.numHeads),
                        numKVHeads: UInt32(numKVHeads),
                        kvValidCount: UInt32(startPosition + t),
                        slidingWindow: isFull ? UInt32(startPosition + t) : UInt32(cfg.slidingWindow),
                        kvTokenStrideElements: UInt32(kvDim),
                        qTokenStrideElements: UInt32(qDim),
                        oTokenStrideElements: UInt32(qDim),
                        scale: Float(cfg.attentionScale),
                        bidirectionalBlockStart: UInt32(
                            bidirectionalBlock?.lowerBound ?? 0),
                        bidirectionalBlockEnd: UInt32(
                            bidirectionalBlock?.upperBound ?? 0))
                if let kv {
                        let kvLayer = cfg.kvSourceLayer(for: L) ?? L
                        let keyBuffer = kv.keyBuffer(layer: kvLayer, validTokenCount: startPosition + t)
                        let valueBuffer = kv.valueBuffer(layer: kvLayer, validTokenCount: startPosition + t)
                        let ringCapacity = kv.ringCapacity(layer: kvLayer)
                        let activeRingCapacity = ringCapacity > 0 && startPosition + t > ringCapacity
                            ? UInt32(ringCapacity)
                            : 0
                        if let qsa = qwenSparseAttention {
                            let weights = try model.resident(name:
                                "language_model.model.layers.\(L).self_attn.indexer.index_qk_proj.weight")
                            let projected = try qsa.projectionBuffer(tokens: t)
                            encodeInt4Projection(commandBuffer: cb, family: .q, weights: weights,
                                x: blockInput, y: projected,
                                rows: cfg.attentionIndexer.projectionRows, columns: D,
                                tokenCount: t, xStrideElements: D,
                                yStrideElements: cfg.attentionIndexer.projectionRows)
                            try qsa.encode(commandBuffer: cb, model: model, layer: L,
                                projected: projected, start: startPosition, tokens: t,
                                positions: positionIDs, ropeDelta: qwenMultimodalRopeDelta,
                                q: attnQ, k: keyBuffer, v: valueBuffer, out: scratch.attentionOutput)
                        }
                        if isSpeculativeVerification, qwenSparseAttention == nil,
                           (cfg.attnOutputGate && isFull && activeRingCapacity == 0)
                            || cfg.family == .gemma4 {
                            // Each verification row runs the decode step's
                            // attention over the positions before it, so its
                            // output is bit-identical to decoding that token.
                            // A sliding-window row reads the ring exactly as
                            // decode does at that length: the ring holds the
                            // window plus a whole block, so the block's later
                            // writes never reach a slot an earlier row reads.
                            let rows = (0..<t).map { row -> Attention.VerifyRow in
                                let length = startPosition + row + 1
                                return Attention.VerifyRow(
                                    qOffset: row * qDim * 2, outOffset: row * qDim * 2,
                                    seqLen: UInt32(length),
                                    ringCapacity: !isFull && ringCapacity > 0 && length > ringCapacity
                                        ? UInt32(ringCapacity) : 0)
                            }
                            try attention.encodeRows(commandBuffer: cb,
                                                     q: attnQ, k: keyBuffer, v: valueBuffer,
                                                     out: scratch.attentionOutput, rows: rows,
                                                     headDim: UInt32(headDim),
                                                     numQHeads: UInt32(cfg.numHeads),
                                                     numKVHeads: UInt32(numKVHeads),
                                                     window: isFull ? nil : UInt32(cfg.slidingWindow),
                                                     scale: Float(cfg.attentionScale))
                        } else if qwenSparseAttention?.usesSparseAttention(endPosition: startPosition + t) != true {
                        prefillAttention.encodeCausal(commandBuffer: cb,
                                                      q: attnQ,
                                                      k: keyBuffer,
                                                      v: valueBuffer,
                                                      out: scratch.attentionOutput,
                                                      params: params,
                                                      kvRingCapacity: activeRingCapacity,
                                                      layerKind: isFull ? .full : .slidingWindow,
                                                      allowsBidirectionalFullAttention:
                                                          cfg.variant == .gemma4_12B_QAT,
                                                      path: prefillAttentionPath)
                        }
                } else {
                    throw PrefillError.chunkedUnsupported(
                        "chunked prefill attention requires FP16 KV")
                }
                if cfg.attnOutputGate {
                    elementwise!.encodeSigmoidGateMul(commandBuffer: cb,
                                                      out: scratch.attentionOutput,
                                                      gate: scratch.attnGate,
                                                      count: t * qDim)
                }
                if let prism {
                    try prism.encode(commandBuffer: cb, model: model, weight: views.o!,
                                     input: scratch.attentionOutput, output: scratch.h1,
                                     columns: qDim, outputs: D, rows: t, inputStride: qDim, outputStride: D)
                } else {
                encodeInt4Projection(commandBuffer: cb,
                                         family: .o,
                                         weights: views.o!,
                                         x: scratch.attentionOutput,
                                         y: scratch.h1,
                                         rows: D,
                                         columns: qDim,
                                         tokenCount: t,
                                         xStrideElements: qDim,
                                         yStrideElements: D)
                }
            }
            if let prism {
                elementwise!.encodeResidualAdd(commandBuffer: cb, hidden: scratch.hidden,
                                               delta: scratch.h1, count: t * D)
                prism.encodeNorm(commandBuffer: cb, weight: views.postAttention!, input: scratch.hidden,
                                 output: scratch.denseX, width: D, rows: t, eps: eps)
                let gate = try model.sharedExpertGate(layer: L)
                let up = try model.sharedExpertUp(layer: L)
                let down = try model.sharedExpertDown(layer: L)
                let intermediate = Int(gate.shape.0)
                try prism.encode(commandBuffer: cb, model: model, weight: gate, input: scratch.denseX,
                                 output: scratch.sharedGateScratch, columns: D, outputs: intermediate,
                                 rows: t, inputStride: D, outputStride: intermediate)
                try prism.encode(commandBuffer: cb, model: model, weight: up, input: scratch.denseX,
                                 output: scratch.sharedUpScratch, columns: D, outputs: intermediate,
                                 rows: t, inputStride: D, outputStride: intermediate)
                prism.encodeSiluMul(commandBuffer: cb, gate: scratch.sharedGateScratch, up: scratch.sharedUpScratch,
                                    output: scratch.sharedActScratch, count: t * intermediate)
                try prism.encode(commandBuffer: cb, model: model, weight: down, input: scratch.sharedActScratch,
                                 output: scratch.h1, columns: intermediate, outputs: D,
                                 rows: t, inputStride: intermediate, outputStride: D)
                elementwise!.encodeResidualAdd(commandBuffer: cb, hidden: scratch.hidden,
                                               delta: scratch.h1, count: t * D)
                try finishStagedDenseChunkLayer(L)
                continue
            }
            if cfg.feedForwardKind == .dense && cfg.family == .qwen36 {
                elementwise!.encodeResidualAdd(commandBuffer: cb, hidden: scratch.hidden,
                                               delta: scratch.h1, count: t * D)
                prefillRMS.encodeBF16W(commandBuffer: cb, x: scratch.hidden,
                    weight: views.postAttention!.buffer,
                    weightOffset: Int(views.postAttention!.offset), out: scratch.denseX,
                    t: UInt32(t), d: UInt32(D), eps: eps)
                let projections = sharedExpertProjections[L]!
                try prefillSharedExpert.encodeBlock(commandBuffer: cb, x: scratch.denseX,
                    y: scratch.h1, gate: projections.gate, up: projections.up,
                    down: projections.down, scratchGate: scratch.sharedGateScratch,
                    scratchUp: scratch.sharedUpScratch, scratchAct: scratch.sharedActScratch,
                    queryCount: t, d: D, intermediate: cfg.intermediateSize,
                    xStrideElements: D, yStrideElements: D,
                    speculativeVerification: isSpeculativeVerification)
                elementwise!.encodeResidualAdd(commandBuffer: cb, hidden: scratch.hidden,
                                               delta: scratch.h1, count: t * D)
                try finishStagedDenseChunkLayer(L)
                continue
            }
            if cfg.feedForwardKind == .dense {
                // Official Gemma 4 dense order: post-normalized attention
                // residual, dense FFN sandwich, PLE mapping residual, scale.
                prefillRMS.encodeBF16W(
                    commandBuffer: cb,
                    x: scratch.h1,
                    weight: views.postAttention!.buffer,
                    weightOffset: Int(views.postAttention!.offset),
                    out: scratch.h2,
                    t: UInt32(t), d: UInt32(D), eps: eps)
                elementwise!.encodeResidualAdd(commandBuffer: cb,
                                               hidden: scratch.hidden,
                                               delta: scratch.h2,
                                               count: t * D)
                prefillRMS.encodeBF16W(
                    commandBuffer: cb,
                    x: scratch.hidden,
                    weight: views.preFFN!.buffer,
                    weightOffset: Int(views.preFFN!.offset),
                    out: scratch.denseX,
                    t: UInt32(t), d: UInt32(D), eps: eps)
                let denseProjections = sharedExpertProjections[L]!
                try prefillSharedExpert.encodeBlock(
                    commandBuffer: cb,
                    x: scratch.denseX,
                    y: scratch.h1,
                    gate: denseProjections.gate,
                    up: denseProjections.up,
                    down: denseProjections.down,
                    scratchGate: scratch.sharedGateScratch,
                    scratchUp: scratch.sharedUpScratch,
                    scratchAct: scratch.sharedActScratch,
                    queryCount: t,
                    d: D,
                    intermediate: cfg.ffnIntermediateSize(layer: L),
                    xStrideElements: D,
                    yStrideElements: D,
                    speculativeVerification: isSpeculativeVerification)
                prefillRMS.encodeBF16W(
                    commandBuffer: cb,
                    x: scratch.h1,
                    weight: views.postFFN!.buffer,
                    weightOffset: Int(views.postFFN!.offset),
                    out: scratch.h1,
                    t: UInt32(t), d: UInt32(D), eps: eps)
                elementwise!.encodeResidualAdd(commandBuffer: cb,
                                               hidden: scratch.hidden,
                                               delta: scratch.h1,
                                               count: t * D)

                let scalarView = views.layerScalar!
                let scalarBits = scalarView.buffer.contents()
                    .advanced(by: Int(scalarView.offset))
                    .assumingMemoryBound(to: UInt16.self)[0]
                let layerScale = Quantization.bf16ToFloat(scalarBits)
                guard cfg.hasPerLayerInputs else {
                    elementwise!.encodeScale(
                        commandBuffer: cb,
                        values: scratch.hidden,
                        count: t * D,
                        scale: layerScale)
                    try finishStagedDenseChunkLayer(L)
                    continue
                }

                let plePlan = PerLayerEmbeddingPlan(config: cfg)
                let pleNorm = model.perLayerProjectionNorm
                perLayerEmbeddingKernel!.encodePrepareLayer(
                    commandBuffer: cb,
                    identity: scratch.pleIdentity,
                    context: scratch.pleContext,
                    normWeight: pleNorm.buffer,
                    normWeightOffset: Int(pleNorm.offset),
                    out: scratch.pleLayer,
                    rows: t,
                    packedWidth: plePlan.packedWidth,
                    pleWidth: plePlan.perLayerHiddenSize,
                    layer: L,
                    contextScale: plePlan.contextProjectionScale,
                    combinedScale: plePlan.combinedScale,
                    eps: eps)
                encodeInt4Projection(
                    commandBuffer: cb,
                    family: .shared,
                    weights: views.perLayerInputGate!,
                    x: scratch.hidden,
                    y: scratch.pleGate,
                    rows: plePlan.perLayerHiddenSize,
                    columns: D,
                    tokenCount: t,
                    xStrideElements: D,
                    yStrideElements: plePlan.perLayerHiddenSize)
                elementwise!.encodeGELUMul(
                    commandBuffer: cb,
                    gate: scratch.pleGate,
                    value: scratch.pleLayer,
                    out: scratch.pleGate,
                    count: t * plePlan.perLayerHiddenSize)
                encodeInt4Projection(
                    commandBuffer: cb,
                    family: .shared,
                    weights: views.perLayerProjection!,
                    x: scratch.pleGate,
                    y: scratch.h1,
                    rows: D,
                    columns: plePlan.perLayerHiddenSize,
                    tokenCount: t,
                    xStrideElements: plePlan.perLayerHiddenSize,
                    yStrideElements: D)
                prefillRMS.encodeBF16W(
                    commandBuffer: cb,
                    x: scratch.h1,
                    weight: views.postPerLayerInputNorm!.buffer,
                    weightOffset: Int(views.postPerLayerInputNorm!.offset),
                    out: scratch.h1,
                    t: UInt32(t), d: UInt32(D), eps: eps)
                elementwise!.encodeResidualAddScale(
                    commandBuffer: cb,
                    hidden: scratch.hidden,
                    delta: scratch.h1,
                    count: t * D,
                    scale: layerScale)
                try finishStagedDenseChunkLayer(L)
                continue
            }
            if cfg.ffnSandwichNorms {
                prefillPostAttention.encode(commandBuffer: cb,
                                                hidden: scratch.hidden,
                                                attn: scratch.h1,
                                                denseX: scratch.denseX,
                                                routedX: scratch.routedX,
                                                routerX: scratch.routerX,
                                                postAttentionWeight: views.postAttention!.buffer,
                                                postAttentionWeightOffset: Int(views.postAttention!.offset),
                                                preFFNWeight: views.preFFN!.buffer,
                                                preFFNWeightOffset: Int(views.preFFN!.offset),
                                                preFFN2Weight: views.preFFN2!.buffer,
                                                preFFN2WeightOffset: Int(views.preFFN2!.offset),
                                                queryCount: UInt32(t),
                                                d: UInt32(D),
                                                hiddenStrideElements: UInt32(D),
                                                attnStrideElements: UInt32(D),
                                                denseStrideElements: UInt32(D),
                                                routedStrideElements: UInt32(D),
                                                routerStrideElements: UInt32(D),
                                                eps: eps)
            } else if usesHyperConnections {
                // The attention branch reaches every stream through its own
                // gate, and the layer's second hyper-connection — not a
                // post-attention norm — is what the feed-forward block reads.
                encodePrefillHyperConnectionWrite(cb, branch: scratch.h1)
                try encodePrefillHyperConnectionRead(cb, slot: .feedForward, layer: L)
            } else {
                // Plain pre-norm residual block: hidden += attention branch,
                // then one post-attention norm feeds router, shared expert,
                // and routed phase 1 (routedX doubles as moeX).
                elementwise!.encodeResidualAdd(commandBuffer: cb,
                                               hidden: scratch.hidden,
                                               delta: scratch.h1,
                                               count: t * D)
                prefillRMS.encodeBF16W(commandBuffer: cb,
                                       x: scratch.hidden,
                                       weight: views.postAttention!.buffer,
                                       weightOffset: Int(views.postAttention!.offset),
                                       out: scratch.routedX,
                                       t: UInt32(t),
                                       d: UInt32(D),
                                       eps: eps)
            }
            // Gemma 4 verification computes its routed experts with the
            // decode step's arithmetic; see `MoEVerifyRows`.
            let verifiesRoutedLikeDecode = isSpeculativeVerification && cfg.family == .gemma4
                && cfg.ffnSandwichNorms && t <= Self.maximumVerifyRows
            // Such a layer runs like a decode step: one wait, for the routes;
            // the shared expert, the tiles and the tail stay in flight, and
            // the tail opens the next layer's command buffer.
            let pipelinesVerifyRouted = verifiesRoutedLikeDecode && verifyPipelinesRouted
                && routedPhaseObserver == nil
            let perExpertScale: (buffer: MTLBuffer, offset: Int)
            if cfg.routerScaled {
                let view = views.routerPerExpertScale!
                perExpertScale = (view.buffer, Int(view.offset))
            } else {
                perExpertScale = (onesPerExpertScale!, 0)
            }
            if cfg.usesSigmoidCorrectionRouter {
                let correction = try model.routerCorrectionBias(layer: L)
                prefillRouter.encodeMiniMaxBlock(
                        commandBuffer: cb,
                        weights: views.router!.buffer,
                        weightsOffset: Int(views.router!.offset),
                        scales: views.router!.buffer,
                        scalesOffset: Int(views.router!.scaleOffset),
                        biases: views.router!.buffer,
                        biasesOffset: Int(views.router!.biasOffset),
                        hidden: ffnInput,
                        effectiveScale: effectiveScaleBuffers[L],
                        correctionBias: correction.buffer,
                        correctionBiasOffset: Int(correction.offset),
                        outIndices: scratch.routeIDs,
                        outWeights: scratch.routeWeights,
                        queryCount: UInt32(t),
                        numExperts: UInt32(cfg.numExperts),
                        d: UInt32(D),
                        topK: UInt32(cfg.topKExperts),
                        hiddenStrideElements: UInt32(D))
            } else if verifiesRoutedLikeDecode, let moe {
                // Decode's router per row: the block router sums each
                // expert's logit in another order, which can move a route
                // weight by one FP16 step or reorder near-tied experts.
                let router = views.router!
                for row in 0..<t {
                    moe.encodeRouterGemma4(commandBuffer: cb,
                        weights: router.buffer, weightsOffset: Int(router.offset),
                        scales: router.buffer, scalesOffset: Int(router.scaleOffset),
                        biases: router.buffer, biasesOffset: Int(router.biasOffset),
                        hidden: scratch.routerX, hiddenOffset: row * D * 2,
                        effectiveScale: effectiveScaleBuffers[L],
                        perExpertScale: perExpertScale.buffer,
                        perExpertScaleOffset: perExpertScale.offset,
                        outIndices: scratch.routeIDs,
                        outIndicesOffset: row * cfg.topKExperts * MemoryLayout<UInt32>.stride,
                        outWeights: scratch.routeWeights,
                        outWeightsOffset: row * cfg.topKExperts * MemoryLayout<Float16>.stride,
                        numExperts: UInt32(cfg.numExperts), d: UInt32(D),
                        topK: UInt32(cfg.topKExperts))
                }
            } else {
                prefillRouter.encodeGemma4Block(
                    commandBuffer: cb,
                    weights: views.router!.buffer,
                    weightsOffset: Int(views.router!.offset),
                    scales: views.router!.buffer,
                    scalesOffset: Int(views.router!.scaleOffset),
                    biases: views.router!.buffer,
                    biasesOffset: Int(views.router!.biasOffset),
                    hidden: cfg.ffnSandwichNorms ? scratch.routerX : ffnInput,
                    effectiveScale: effectiveScaleBuffers[L],
                    perExpertScale: perExpertScale.buffer,
                    perExpertScaleOffset: perExpertScale.offset,
                    outIndices: scratch.routeIDs,
                    outWeights: scratch.routeWeights,
                    queryCount: UInt32(t),
                    numExperts: UInt32(cfg.numExperts),
                    d: UInt32(D),
                    topK: UInt32(cfg.topKExperts),
                    hiddenStrideElements: UInt32(D))
            }
            // Prefill lookahead: layer L+1's router over this layer's input
            // predicts which experts the next layer reads, so those reads go
            // to the file cache while this layer's tiles run. On large chunks
            // where almost every expert in layer L+1 will be routed anyway
            // (t * topK >= 4 * numExperts), skip the lookahead router and read
            // the whole next layer sequentially in disk order instead.
            let wholeLayerLookahead = Self.prefillWholeLayerReadAhead
                && prefillReadsAhead
                && !isSpeculativeVerification
                && !model.stagesDenseLayers
                && L + 1 < cfg.numLayers
                && t * cfg.topKExperts >= 4 * cfg.numExperts
            var prefillLookahead: (ids: MTLBuffer, weights: MTLBuffer)?
            if !wholeLayerLookahead, prefillReadsAhead, !isSpeculativeVerification || pipelinesVerifyRouted,
               !model.stagesDenseLayers, L + 1 < cfg.numLayers,
               let nextRouter = try? model.router(layer: L + 1),
               let buffers = prefillLookaheadBuffers(ids: scratch.routeIDs, weights: scratch.routeWeights) {
                if cfg.usesSigmoidCorrectionRouter {
                    let correction = try model.routerCorrectionBias(layer: L + 1)
                    prefillRouter.encodeMiniMaxBlock(
                        commandBuffer: cb,
                        weights: nextRouter.buffer, weightsOffset: Int(nextRouter.offset),
                        scales: nextRouter.buffer, scalesOffset: Int(nextRouter.scaleOffset),
                        biases: nextRouter.buffer, biasesOffset: Int(nextRouter.biasOffset),
                        hidden: ffnInput,
                        effectiveScale: effectiveScaleBuffers[L + 1],
                        correctionBias: correction.buffer,
                        correctionBiasOffset: Int(correction.offset),
                        outIndices: buffers.ids, outWeights: buffers.weights,
                        queryCount: UInt32(t), numExperts: UInt32(cfg.numExperts),
                        d: UInt32(D), topK: UInt32(cfg.topKExperts),
                        hiddenStrideElements: UInt32(D))
                } else {
                    let nextScale: (buffer: MTLBuffer, offset: Int)
                    if cfg.routerScaled {
                        let view = try model.routerPerExpertScale(layer: L + 1)
                        nextScale = (view.buffer, Int(view.offset))
                    } else {
                        nextScale = (onesPerExpertScale!, 0)
                    }
                    if pipelinesVerifyRouted, let moe {
                        // A few rows: decode's router per row is far cheaper
                        // than the block router, and only predicts here.
                        for row in 0..<t {
                            moe.encodeRouterGemma4(commandBuffer: cb,
                                weights: nextRouter.buffer, weightsOffset: Int(nextRouter.offset),
                                scales: nextRouter.buffer, scalesOffset: Int(nextRouter.scaleOffset),
                                biases: nextRouter.buffer, biasesOffset: Int(nextRouter.biasOffset),
                                hidden: scratch.routerX, hiddenOffset: row * D * 2,
                                effectiveScale: effectiveScaleBuffers[L + 1],
                                perExpertScale: nextScale.buffer,
                                perExpertScaleOffset: nextScale.offset,
                                outIndices: buffers.ids,
                                outIndicesOffset: row * cfg.topKExperts * MemoryLayout<UInt32>.stride,
                                outWeights: buffers.weights,
                                outWeightsOffset: row * cfg.topKExperts * MemoryLayout<Float16>.stride,
                                numExperts: UInt32(cfg.numExperts), d: UInt32(D),
                                topK: UInt32(cfg.topKExperts))
                        }
                    } else {
                        prefillRouter.encodeGemma4Block(
                            commandBuffer: cb,
                            weights: nextRouter.buffer, weightsOffset: Int(nextRouter.offset),
                            scales: nextRouter.buffer, scalesOffset: Int(nextRouter.scaleOffset),
                            biases: nextRouter.buffer, biasesOffset: Int(nextRouter.biasOffset),
                            hidden: cfg.ffnSandwichNorms ? scratch.routerX : ffnInput,
                            effectiveScale: effectiveScaleBuffers[L + 1],
                            perExpertScale: nextScale.buffer, perExpertScaleOffset: nextScale.offset,
                            outIndices: buffers.ids, outWeights: buffers.weights,
                            queryCount: UInt32(t), numExperts: UInt32(cfg.numExperts),
                            d: UInt32(D), topK: UInt32(cfg.topKExperts),
                            hiddenStrideElements: UInt32(D))
                    }
                }
                prefillLookahead = buffers
            }

                    cb.commit()
                    do {
                        try drainPrefillPrevLayer()
                    } catch {
                        waitUntilCompleted(cb)
                        throw error
                    }
                    try waitForCompletion(cb)

                    let routeCount = t * cfg.topKExperts
                    let idPtr = scratch.routeIDs.contents()
                        .bindMemory(to: UInt32.self, capacity: routeCount)
                    let weightPtr = scratch.routeWeights.contents()
                        .bindMemory(to: Float16.self, capacity: routeCount)
                    var routeIDs = [UInt32]()
                    routeIDs.reserveCapacity(routeCount)
                    var routeWeights = [Float16]()
                    routeWeights.reserveCapacity(routeCount)
                    for i in 0..<routeCount {
                        routeIDs.append(min(idPtr[i], UInt32(cfg.numExperts - 1)))
                        routeWeights.append(weightPtr[i])
                    }
                    let pairs = PrefillRouter.makeTokenExpertPairs(indices: routeIDs,
                                                                   weights: routeWeights,
                                                                   queryCount: t,
                                                                   topK: cfg.topKExperts)
                    // A mapped layer binds its experts where they lie, so a
                    // pipelined tile can take many experts without conflicting
                    // on cache slots.
                    let verifyMapsExperts = try pipelinesVerifyRouted
                        && model.routedExpertsAreMapped(layer: L)
                    let prefillMapsBatched = try !isSpeculativeVerification
                        && !model.stagesDenseLayers
                        && Self.prefillMappedPipeline
                        && routedPhaseObserver == nil
                        && PrefillBatchingPolicy.batchesRoutedExperts(
                            tokenCount: tokens.count,
                            speculativeVerification: false)
                        && prefillBatchedRouted != nil
                        && prefillBatchedRoutedScratch != nil
                        && model.routedExpertsAreMapped(layer: L)
                    func readAheadNextLayer(lowPriority: Bool = true) throws {
                        if wholeLayerLookahead {
                            let offsets = model.routedExpertPhysicalOffsets(layer: L + 1)
                            let ordered = (0..<cfg.numExperts).sorted { offsets[$0] < offsets[$1] }
                            try model.readAheadRoutedExperts(
                                layer: L + 1, experts: ordered,
                                lowPriority: lowPriority)
                            return
                        }
                        guard let prefillLookahead, !isSpeculativeVerification || verifyReadsAheadNow else { return }
                        let predictedPtr = prefillLookahead.ids.contents()
                            .bindMemory(to: UInt32.self, capacity: routeCount)
                        // A verification block reads only each row's top
                        // predictions; see `verifyReadAheadRanks`.
                        let ranks = pipelinesVerifyRouted
                            ? min(cfg.topKExperts, Self.verifyReadAheadRanks) : cfg.topKExperts
                        let predicted = Set((0..<t).flatMap { row in
                            (0..<ranks).map {
                                min(Int(predictedPtr[row * cfg.topKExperts + $0]), cfg.numExperts - 1)
                            }
                        })
                        let offsets = model.routedExpertPhysicalOffsets(layer: L + 1)
                        let ordered = predicted.sorted { offsets[$0] < offsets[$1] }
                        if pipelinesVerifyRouted,
                           try model.routedExpertsAreMapped(layer: L + 1) {
                            // Mapped verification: ask storage to start the reads and go on.
                            try model.adviseAllRoutedExperts(layer: L + 1, experts: ordered)
                            return
                        }
                        try model.readAheadRoutedExperts(
                            layer: L + 1, experts: ordered,
                            lowPriority: lowPriority)
                    }
                    // A pipelined verification layer reads ahead after its own
                    // fetches. Normal prefill starts background read-ahead for
                    // layer L+1 at low priority right away so GPU command-buffer
                    // submission never stalls behind high-priority page fills.
                    if !pipelinesVerifyRouted { try readAheadNextLayer(lowPriority: true) }
                    let schedulerConfig = Self.prefillRoutedTileSchedulerConfig
                    let routeTileExpertCount: Int
                    if prefillMapsBatched {
                        routeTileExpertCount = 16
                    } else if let slotCount = model.routedExpertCacheSlotCount(layer: L) {
                        guard schedulerConfig.fitsSlotBudget(slotCount: slotCount) else {
                            throw PrefillError.chunkedUnsupported(
                                "prefill routed tile depth \(schedulerConfig.maxPendingDepth) with \(schedulerConfig.tileExperts) experts/tile needs \((schedulerConfig.maxPendingDepth + 1) * schedulerConfig.tileExperts) slots, has \(slotCount)")
                        }
                        routeTileExpertCount = verifyMapsExperts
                            ? min(MoEVerifyRows.maxTileExperts, slotCount)
                            : min(schedulerConfig.tileExperts, slotCount)
                    } else {
                        routeTileExpertCount = verifyMapsExperts
                            ? MoEVerifyRows.maxTileExperts : schedulerConfig.tileExperts
                    }
                    // Mapped layers put experts already in memory first, so
                    // their tiles run on the GPU while misses fault in from SSD.
                    var expertSortKeys = model.routedExpertPhysicalOffsets(layer: L)
                    var verifyMissing: Set<Int> = []
                    if verifyMapsExperts || prefillMapsBatched {
                        verifyMissing = Set(try model.uncachedRoutedExperts(
                            layer: L, experts: Array(Set(routeIDs.map { Int($0) })),
                            probes: Self.verifyResidencyProbes))
                        for expert in verifyMissing { expertSortKeys[expert] |= UInt64(1) << 62 }
                    }
                    let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
                        pairs,
                        queryCount: t,
                        topK: cfg.topKExperts,
                        numExperts: cfg.numExperts,
                        tileExpertCount: routeTileExpertCount,
                        expertSortKeys: expertSortKeys)

                    // With the overlap off the shared expert finishes before any
                    // routed preparation, as it always has. With it on, the
                    // shared buffer runs while the metadata is built and the
                    // first tile is fetched, and is joined just before the first
                    // routed dispatch. Speculative verification never overlaps.
                    let overlapSharedExpert = sharedExpertOverlap.admits(
                        speculativeVerification: isSpeculativeVerification)
                    guard let sharedCB = makePrefillCommandBuffer(
                        "prefill start=\(startPosition) count=\(tokens.count) layer=\(L) phase=shared_expert") else {
                        throw ModelError.residentBufferWrapFailed
                    }
                    if let sharedProj = sharedExpertProjections[L] {
                    if sharedGateBeforeHalf {
                        let view = sharedProj.scalarGate!
                        int8ScalarGate!.encodeScalarGateRows(
                            commandBuffer: sharedCB,
                            weights: view.buffer, weightsOffset: Int(view.offset),
                            scales: view.buffer, scalesOffset: Int(view.scaleOffset),
                            biases: view.buffer, biasesOffset: Int(view.biasOffset),
                            x: ffnInput, y: scratch.sharedScalarGate,
                            rows: UInt32(t), n: UInt32(D), xStride: UInt32(D))
                    }
                    try prefillSharedExpert.encodeBlock(commandBuffer: sharedCB,
                                                        x: cfg.ffnSandwichNorms
                                                            ? scratch.denseX
                                                            : ffnInput,
                                                        y: scratch.h1,
                                                        gate: sharedProj.gate,
                                                        up: sharedProj.up,
                                                        down: sharedProj.down,
                                                        scratchGate: scratch.sharedGateScratch,
                                                        scratchUp: scratch.sharedUpScratch,
                                                        scratchAct: scratch.sharedActScratch,
                                                        queryCount: t,
                                                        d: D,
                                                        intermediate: cfg.ffnIntermediateSize(layer: L),
                                                        xStrideElements: D,
                                                        yStrideElements: D,
                                                        speculativeVerification: isSpeculativeVerification,
                                                        outputGate: sharedGateBeforeHalf ? scratch.sharedScalarGate : nil)
                    if cfg.ffnSandwichNorms {
                        let postF1 = sharedProj.postF1!
                        prefillRMS.encodeBF16W(commandBuffer: sharedCB,
                                               x: scratch.h1,
                                               weight: postF1.buffer,
                                               weightOffset: Int(postF1.offset),
                                               out: scratch.h1,
                                               t: UInt32(t),
                                               d: UInt32(D),
                                               eps: eps)
                    } else if cfg.sharedExpertGated && !sharedGateBeforeHalf {
                        // out = sigmoid(shared_expert_gate(moeX)) * shared_mlp(moeX),
                        // batched across all chunk rows in two dispatches.
                        let gateView = sharedProj.scalarGate!
                        int8ScalarGate!.encodeScalarGateRows(
                            commandBuffer: sharedCB,
                            weights: gateView.buffer,
                            weightsOffset: Int(gateView.offset),
                            scales: gateView.buffer,
                            scalesOffset: Int(gateView.scaleOffset),
                            biases: gateView.buffer,
                            biasesOffset: Int(gateView.biasOffset),
                            x: ffnInput,
                            y: scratch.sharedScalarGate,
                            rows: UInt32(t), n: UInt32(D), xStride: UInt32(D))
                        elementwise!.encodeSigmoidScalarMulRows(
                            commandBuffer: sharedCB,
                            y: scratch.h1,
                            gate: scratch.sharedScalarGate,
                            rows: t, width: D)
                    }
                    }
                    sharedCB.commit()

                    struct PendingPrefillTile {
                        let tileIndex: Int
                        let commandBuffer: MTLCommandBuffer
                        let fetch: PrefillStreamedTileFetchResult
                        let argumentBuffer: PrefillStreamedTileArgumentBuffer
                    }
                    // Everything below that has been committed and not yet
                    // joined. Any failure joins all of it before the error
                    // leaves this layer.
                    // A pipelined verification layer never joins it: the
                    // queue runs it before the tail that reads it, and the
                    // block's end checks it.
                    var sharedInFlight: MTLCommandBuffer? = pipelinesVerifyRouted ? nil : sharedCB
                    if pipelinesVerifyRouted { verifyInFlight.append(sharedCB) }
                    var pendingTiles: [PendingPrefillTile] = []
                    var mappedPendingCBs: [MTLCommandBuffer] = []
                    let metadata: PrefillGroupedRoutedMoEStreamedMetadataBuffers
                    do {
                    try routedPhaseObserver?(.sharedSubmitted(layer: L))
                    func joinSharedExpert() throws {
                        guard let shared = sharedInFlight else { return }
                        sharedInFlight = nil
                        try waitForCompletion(shared)
                        try routedPhaseObserver?(.sharedJoined(layer: L))
                    }
                    if !overlapSharedExpert {
                        try joinSharedExpert()
                    }

                    metadata = try prefillGroupedMoE.makeStreamedMetadataBuffers(
                        device: ctx.device,
                        routes: routes)
                    try routedPhaseObserver?(.metadataPrepared(layer: L))
                    let routedOffsets = model.routedExpertOffsets(layer: L)
                    var tileLifetime = PrefillStreamedTileSlotLifetime()
                    func drainOldestPendingTile() throws {
                        guard !pendingTiles.isEmpty else { return }
                        let pending = pendingTiles.removeFirst()
                        try withExtendedLifetime((pending.fetch, pending.argumentBuffer)) {
                            try waitForCompletion(pending.commandBuffer)
                        }
                        try routedPhaseObserver?(.tileJoined(layer: L, tile: pending.tileIndex))
                        if !pending.fetch.plannedMissSlots.isEmpty {
                            try tileLifetime.complete(tileIndex: pending.tileIndex)
                        }
                    }

                    // The first tile's experts are read by its own fetch right
                    // away; the rest of the layer's go to the file cache in the
                    // background, in tile order, so later fetches copy from
                    // memory and the SSD keeps several reads in flight.
                    let mappedResidentCount = prefillMapsBatched
                        ? routes.groups.prefix { !verifyMissing.contains(Int($0.expert)) }.count
                        : 0
                    if prefillReadsAhead, !prefillMapsBatched,
                       !isSpeculativeVerification || pipelinesVerifyRouted,
                       routes.tiles.count > 1 {
                        let firstTile = Int(routes.tiles[0].groupCount)
                        try model.readAheadRoutedExperts(
                            layer: L, experts: routes.groups.dropFirst(firstTile).map { Int($0.expert) })
                    }
                    if verifyMapsExperts {
                        // Each tile in two parts, resident experts first: one
                        // command buffer per part, committed as soon as its
                        // experts are bound, none waited on here.
                        let routed = try verifyRoutedKernels()
                        let widths = model.routedExpertBitWidths(layer: L)
                        for tile in routes.tiles {
                            let groupStart = Int(tile.groupStart)
                            let groups = routes.groups[groupStart..<(groupStart + Int(tile.groupCount))]
                            let resident = groups.prefix { !verifyMissing.contains(Int($0.expert)) }.count
                            for part in [groups.prefix(resident), groups.dropFirst(resident)] where !part.isEmpty {
                                try Task.checkCancellation()
                                let plan = model.mappedRoutedExpertPlan(
                                    layer: L, experts: part.map { Int($0.expert) }, missing: verifyMissing)
                                let readStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                                let views = try await model.fetchRoutedExperts(plan: plan)
                                prefillClock.expertRead(nanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - readStart)
                                recordSpeculativeFetch(layer: L, misses: plan.misses.count, hits: plan.hits)
                                guard let partCB = makePrefillCommandBuffer(
                                    "verify start=\(startPosition) layer=\(L) phase=routed") else {
                                    throw ModelError.residentBufferWrapFailed
                                }
                                try routed.kernels.encodeTileExperts(
                                    commandBuffer: partCB,
                                    hidden: ffnInput, hiddenStride: D,
                                    sortedPairs: metadata.sortedPairs,
                                    groups: part, views: views,
                                    offsets: routedOffsets, bitWidths: widths,
                                    routeWeights: scratch.routeWeights,
                                    acts: routed.acts, partials: routed.partials,
                                    d: D, f: cfg.moeIntermediateSize, topK: cfg.topKExperts)
                                partCB.commit()
                                verifyInFlight.append(partCB)
                            }
                        }
                    }
                    if prefillMapsBatched,
                       let batchedRouted = prefillBatchedRouted,
                       let batchedScratch = prefillBatchedRoutedScratch {
                        // Mapped experts live in read-only mmap pages (no cache
                        // slots to conflict on), so every tile can be fetched
                        // and committed in sequence without draining the GPU
                        // between tiles. Submit all resident experts first so
                        // the GPU stays busy while missing experts read ahead
                        // asynchronously in the background.
                        let tileSize = Self.prefillMappedTileExperts
                        let residentSpan = routes.groups.prefix(mappedResidentCount)
                        let missingSpan = routes.groups.dropFirst(mappedResidentCount)
                        // Start background read-ahead for missing experts past
                        // the first missing tile (or all missing experts while
                        // resident experts run on GPU), avoiding blocking
                        // F_RDADVISE and double-reading tile 0.
                        if prefillReadsAhead && !missingSpan.isEmpty {
                            let aheadStart = residentSpan.isEmpty
                                ? min(tileSize, missingSpan.count)
                                : 0
                            let ahead = missingSpan.dropFirst(aheadStart)
                            if !ahead.isEmpty {
                                try model.readAheadRoutedExperts(
                                    layer: L, experts: ahead.map { Int($0.expert) })
                            }
                        }
                        for (spanIndex, span) in [residentSpan, missingSpan].enumerated() where !span.isEmpty {
                            var cursor = span.startIndex
                            while cursor < span.endIndex {
                                let end = min(cursor + tileSize, span.endIndex)
                                let part = span[cursor..<end]
                                cursor = end
                                try Task.checkCancellation()
                                let readStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                                let views: [TensorView]
                                if spanIndex == 0 {
                                    // Already verified resident above: bind straight
                                    // to mmap buffers without re-probing.
                                    let plan = model.mappedRoutedExpertPlan(
                                        layer: L, experts: part.map { Int($0.expert) }, missing: [])
                                    views = try model.routedExpertBuffers(for: plan)
                                } else {
                                    // Fresh residency check per tile so experts
                                    // already pulled in by read-ahead are zero-cost hits.
                                    views = try await model.fetchRoutedExperts(
                                        layer: L, experts: part.map { Int($0.expert) })
                                }
                                prefillClock.expertRead(nanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - readStart)
                                guard let tileCB = makePrefillCommandBuffer(
                                    "prefill start=\(startPosition) count=\(tokens.count) layer=\(L) phase=routed_tile") else {
                                    throw ModelError.residentBufferWrapFailed
                                }
                                try batchedRouted.encodeTile(
                                    commandBuffer: tileCB,
                                    hidden: ffnInput,
                                    hiddenStrideElements: D,
                                    sortedPairs: metadata.sortedPairs,
                                    groups: Array(part),
                                    views: views,
                                    offsets: routedOffsets,
                                    routePartials: scratch.routePartials,
                                    scratch: batchedScratch,
                                    d: D, f: cfg.moeIntermediateSize, topK: cfg.topKExperts)
                                tileCB.commit()
                                mappedPendingCBs.append(tileCB)
                            }
                        }
                        // Done with mapped batched tiles for layer L.
                    }
                    let routedTileScheduler = PrefillRoutedTileScheduler(config: schedulerConfig)
                    for (tileIndex, tile) in (verifyMapsExperts || prefillMapsBatched) ? [] : Array(routes.tiles.enumerated()) {
                        let expertIDs = try PrefillStreamedTileBinding.expertIDs(
                            forTile: tileIndex,
                            routes: routes)
                        var plannedFetch: RoutedExpertFetchPlan?
                        if !pendingTiles.isEmpty {
                            let pendingAssignedSlots = pendingTiles.flatMap(\.fetch.plannedAssignedSlots)
                            if !pendingAssignedSlots.isEmpty {
                                let pendingSlots = Set(pendingAssignedSlots)
                                let plan = try model.planRoutedExpertsIfPossible(
                                    layer: L,
                                    experts: expertIDs,
                                    avoidingSlots: pendingSlots)
                                let decision = routedTileScheduler.decide(
                                    PrefillRoutedTileSchedulerInput(
                                        hasPendingTile: true,
                                        pendingDepth: pendingTiles.count,
                                        pendingAssignedSlots: pendingAssignedSlots,
                                        avoidingSlotPlanAvailable: plan != nil))
                                switch decision {
                                case .prefetchNext:
                                    guard let plan else {
                                        throw ModelError.indexCorrupt(
                                            detail: "routed tile scheduler requested missing plan")
                                    }
                                    plannedFetch = plan
                                case .drainBeforeIssue:
                                    try drainOldestPendingTile()
                                case .issueWithoutPending:
                                    throw ModelError.indexCorrupt(
                                        detail: "routed tile scheduler ignored pending tile")
                                }
                            } else {
                                let decision = routedTileScheduler.decide(
                                    PrefillRoutedTileSchedulerInput(
                                        hasPendingTile: true,
                                        pendingDepth: pendingTiles.count,
                                        pendingAssignedSlots: [],
                                        avoidingSlotPlanAvailable: false))
                                switch decision {
                                case .drainBeforeIssue:
                                    try drainOldestPendingTile()
                                case .issueWithoutPending, .prefetchNext:
                                    throw ModelError.indexCorrupt(
                                        detail: "routed tile scheduler failed to drain empty-slot pending tile")
                                }
                            }
                        } else {
                            let decision = routedTileScheduler.decide(
                                PrefillRoutedTileSchedulerInput(
                                    hasPendingTile: false,
                                    pendingAssignedSlots: [],
                                    avoidingSlotPlanAvailable: false))
                            switch decision {
                            case .issueWithoutPending:
                                break
                            case .prefetchNext, .drainBeforeIssue:
                                throw ModelError.indexCorrupt(
                                    detail: "routed tile scheduler requested pending action without pending tile")
                            }
                        }
                        try Task.checkCancellation()
                        try routedPhaseObserver?(.fetchStarting(layer: L, tile: tileIndex))
                        let readStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                        defer { prefillClock.expertRead(nanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - readStart) }
                        let fetch = try await PrefillStreamedTileBinding.fetchBindingForTile(
                            model: model,
                            layer: L,
                            tileIndex: tileIndex,
                            routes: routes,
                            plannedFetch: plannedFetch,
                            avoidingSlots: Set(pendingTiles.flatMap(\.fetch.plannedAssignedSlots)))
                        try Task.checkCancellation()
                        recordSpeculativeFetch(layer: L, fetch: fetch)
                        try fetch.binding.validateCoversPairs(routes.sortedPairs,
                                                              pairStart: Int(tile.pairStart),
                                                              pairCount: Int(tile.pairCount))
                        try routedPhaseObserver?(.tileBound(layer: L, tile: tileIndex))
                        if !fetch.plannedMissSlots.isEmpty {
                            try tileLifetime.begin(tileIndex: tileIndex,
                                                   plannedSlots: fetch.plannedMissSlots)
                        }
                        let argumentBuffer = try prefillGroupedMoE.makeStreamedArgumentBuffer(
                            device: ctx.device,
                            binding: fetch.binding)
                        let streamedParams = PrefillGroupedRoutedMoEStreamedParams(
                            pairStart: tile.pairStart,
                            pairCount: tile.pairCount,
                            d: UInt32(D),
                            routedIntermediate: UInt32(cfg.moeIntermediateSize),
                            topK: UInt32(cfg.topKExperts),
                            hiddenStrideElements: UInt32(D),
                            binding: fetch.binding,
                            offsets: routedOffsets)
                        guard let tileCB = makePrefillCommandBuffer(
                            "prefill start=\(startPosition) count=\(tokens.count) layer=\(L) phase=routed_tile") else {
                            throw ModelError.residentBufferWrapFailed
                        }
                        if verifiesRoutedLikeDecode {
                            let routed = try verifyRoutedKernels()
                            let groupStart = Int(tile.groupStart)
                            try routed.kernels.encodeTileExperts(
                                commandBuffer: tileCB,
                                hidden: ffnInput, hiddenStride: D,
                                sortedPairs: metadata.sortedPairs,
                                groups: routes.groups[groupStart..<(groupStart + Int(tile.groupCount))],
                                views: fetch.binding.views,
                                offsets: routedOffsets,
                                bitWidths: model.routedExpertBitWidths(layer: L),
                                routeWeights: scratch.routeWeights,
                                acts: routed.acts, partials: routed.partials,
                                d: D, f: cfg.moeIntermediateSize, topK: cfg.topKExperts)
                        } else if PrefillBatchingPolicy.batchesRoutedExperts(
                               tokenCount: tokens.count,
                               speculativeVerification: isSpeculativeVerification),
                           let batchedRouted = prefillBatchedRouted,
                           let batchedScratch = prefillBatchedRoutedScratch {
                            let groupStart = Int(tile.groupStart)
                            try batchedRouted.encodeTile(
                                commandBuffer: tileCB,
                                hidden: ffnInput,
                                hiddenStrideElements: D,
                                sortedPairs: metadata.sortedPairs,
                                groups: Array(routes.groups[groupStart..<(groupStart + Int(tile.groupCount))]),
                                views: fetch.binding.views,
                                offsets: routedOffsets,
                                routePartials: scratch.routePartials,
                                scratch: batchedScratch,
                                d: D, f: cfg.moeIntermediateSize, topK: cfg.topKExperts)
                        } else {
                        try prefillGroupedMoE.encodeStreamedBatched(
                            commandBuffer: tileCB,
                            hidden: ffnInput,
                            sortedPairs: metadata.sortedPairs,
                            routePartials: scratch.routePartials,
                            gateUpActScratch: scratch.routedGateUpActScratch,
                            downScratch: scratch.routedDownScratch,
                            argumentBuffer: argumentBuffer,
                            binding: fetch.binding,
                            params: streamedParams,
                            pairMicrobatchRows: scratch.layout.routedPairMicrobatchRows)
                        }
                        // The shared expert must have finished without error
                        // before any routed work reaches the GPU.
                        try Task.checkCancellation()
                        try joinSharedExpert()
                        tileCB.commit()
                        pendingTiles.append(PendingPrefillTile(tileIndex: tileIndex,
                                                               commandBuffer: tileCB,
                                                               fetch: fetch,
                                                               argumentBuffer: argumentBuffer))
                        try routedPhaseObserver?(.tileDispatched(layer: L, tile: tileIndex))
                        while pendingTiles.count > schedulerConfig.maxPendingDepth {
                            try drainOldestPendingTile()
                        }
                    }
                    // Stop any remaining layer-L read-ahead now that all
                    // layer-L demand fetches (mapped or ordinary) have returned.
                    if prefillReadsAhead && !isSpeculativeVerification {
                        model.cancelRoutedExpertReadAhead(layer: L)
                    }
                    if pipelinesVerifyRouted {
                        try readAheadNextLayer()
                        // The next use of this layer's slots is the next
                        // block, after the block's final wait.
                        for pending in pendingTiles {
                            verifyInFlight.append(pending.commandBuffer)
                            verifyRetained.append(pending.fetch)
                            verifyRetained.append(pending.argumentBuffer)
                        }
                        pendingTiles.removeAll()
                    }
                    let chainTailIntoNextLayer = Self.prefillChainTail
                        && !model.stagesDenseLayers
                        && !isSpeculativeVerification
                        && debugChunkLayerSink == nil
                        && routedPhaseObserver == nil
                        && L + 1 < cfg.numLayers
                    if prefillMapsBatched && chainTailIntoNextLayer {
                        if let shared = sharedInFlight {
                            sharedInFlight = nil
                            prefillPrevInFlight.append(shared)
                        }
                        prefillPrevInFlight.append(contentsOf: mappedPendingCBs)
                        mappedPendingCBs.removeAll()
                        prefillPrevRetained.append(metadata)
                    } else {
                        // A layer with no routed tiles still joins the shared expert.
                        try joinSharedExpert()
                        for tileCB in mappedPendingCBs {
                            try waitForCompletion(tileCB)
                        }
                        mappedPendingCBs.removeAll()
                        while !pendingTiles.isEmpty {
                            try drainOldestPendingTile()
                        }
                    }
                    } catch {
                        // Join every buffer still submitted, retaining what it
                        // reads, before the original error leaves this layer.
                        var joins: [() throws -> Void] = []
                        if let shared = sharedInFlight {
                            joins.append { [self] in try waitForCompletion(shared) }
                        }
                        for tileCB in mappedPendingCBs {
                            joins.append { [self] in try waitForCompletion(tileCB) }
                        }
                        for pending in pendingTiles {
                            joins.append { [self] in
                                try withExtendedLifetime((pending.fetch, pending.argumentBuffer)) {
                                    try waitForCompletion(pending.commandBuffer)
                                }
                            }
                        }
                        sharedInFlight = nil
                        mappedPendingCBs.removeAll()
                        pendingTiles.removeAll()
                        PrefillSubmittedWorkDrain.joinAll(joins)
                        try? routedPhaseObserver?(.drainedAfterFailure(layer: L, buffers: joins.count))
                        throw error
                    }
                    guard let tailCB = makePrefillCommandBuffer(
                        "prefill start=\(startPosition) count=\(tokens.count) layer=\(L) phase=routed_tail") else {
                        throw ModelError.residentBufferWrapFailed
                    }
                    if verifiesRoutedLikeDecode {
                        // Decode's phase 2 starts Gemma's sum from a zero
                        // residual: the shared branch joins in the tail.
                        let routed = try verifyRoutedKernels()
                        routed.kernels.encodeReduce(
                            commandBuffer: tailCB, partials: routed.partials,
                            residual: zeroResidual, residualStride: 0, y: scratch.h2,
                            d: D, topK: cfg.topKExperts, rows: t)
                    } else {
                    prefillMoE.encodeReduceTokenMajor(commandBuffer: tailCB,
                                                      routePartials: scratch.routePartials,
                                                      routeWeights: scratch.routeWeights,
                                                      h2: scratch.h2,
                                                      queryCount: UInt32(t),
                                                      topK: UInt32(cfg.topKExperts),
                                                      d: UInt32(D))
                    }
                    if cfg.ffnSandwichNorms {
                        let layerScalarView = views.layerScalar!
                        let scalarBits = layerScalarView.buffer.contents()
                            .advanced(by: Int(layerScalarView.offset))
                            .assumingMemoryBound(to: UInt16.self)[0]
                        prefillLayerTail.encode(commandBuffer: tailCB,
                                                h2: scratch.h2,
                                                h1: scratch.h1,
                                                hidden: scratch.hidden,
                                                postFFN2Weight: views.postFFN2!.buffer,
                                                postFFN2WeightOffset: Int(views.postFFN2!.offset),
                                                postFFNWeight: views.postFFN!.buffer,
                                                postFFNWeightOffset: Int(views.postFFN!.offset),
                                                queryCount: UInt32(t),
                                                d: UInt32(D),
                                                h2StrideElements: UInt32(D),
                                                h1StrideElements: UInt32(D),
                                                hiddenStrideElements: UInt32(D),
                                                eps: eps,
                                                layerScalar: Quantization.bf16ToFloat(scalarBits))
                    } else if usesHyperConnections {
                        // The gate multiplies the whole feed-forward branch,
                        // so the shared and routed halves are summed before
                        // the injection rather than added to the residual
                        // separately.
                        if cfg.hasSharedExpert {
                            elementwise!.encodeResidualAdd(commandBuffer: tailCB,
                                                           hidden: scratch.h2,
                                                           delta: scratch.h1,
                                                           count: t * D)
                        }
                        encodePrefillHyperConnectionWrite(tailCB, branch: scratch.h2)
                    } else {
                        // Plain pre-norm tail: hidden += gated shared branch
                        // + routed branch.
                        if cfg.hasSharedExpert {
                            elementwise!.encodeResidualAdd(commandBuffer: tailCB,
                                                           hidden: scratch.hidden,
                                                           delta: scratch.h1,
                                                           count: t * D)
                        }
                        elementwise!.encodeResidualAdd(commandBuffer: tailCB,
                                                       hidden: scratch.hidden,
                                                       delta: scratch.h2,
                                                       count: t * D)
                    }
                    if pipelinesVerifyRouted {
                        verifyRetained.append(metadata)
                        if !model.stagesDenseLayers, debugChunkLayerSink == nil, L + 1 < cfg.numLayers {
                            cb = tailCB
                            continue
                        }
                        tailCB.commit()
                        if model.stagesDenseLayers {
                            try waitForCompletion(tailCB)
                        } else {
                            verifyInFlight.append(tailCB)
                        }
                        if let sink = debugChunkLayerSink {
                            // A test reading every layer waits for each.
                            if !model.stagesDenseLayers { try waitForCompletion(tailCB) }
                            sink(L, try readChunkResidualTail(scratch: scratch, tokens: t,
                                                              streams: residualStreams))
                        }
                        if model.stagesDenseLayers || debugChunkLayerSink != nil, L + 1 < cfg.numLayers {
                            guard let nextCB = makePrefillCommandBuffer(
                                "prefill start=\(startPosition) count=\(tokens.count) layer=\(L + 1) phase=attention") else {
                                throw ModelError.residentBufferWrapFailed
                            }
                            cb = nextCB
                        }
                        continue
                    }
                    if Self.prefillChainTail && !model.stagesDenseLayers && debugChunkLayerSink == nil
                        && routedPhaseObserver == nil && L + 1 < cfg.numLayers {
                        // Chain layer L's tail directly into layer L+1's
                        // attention/router command buffer so the GPU runs
                        // across the layer boundary without a CPU wait.
                        tailCB.label = "prefill start=\(startPosition) count=\(tokens.count) layer=\(L + 1) phase=attention"
                        cb = tailCB
                        continue
                    }
                    tailCB.commit()
                    try withExtendedLifetime(metadata) {
                        try waitForCompletion(tailCB)
                    }
                    if let sink = debugChunkLayerSink {
                        sink(L, try readChunkResidualTail(scratch: scratch,
                                                          tokens: t,
                                                          streams: residualStreams))
                    }
                    if L + 1 < cfg.numLayers {
                        guard let nextCB = makePrefillCommandBuffer(
                            "prefill start=\(startPosition) count=\(tokens.count) layer=\(L + 1) phase=attention") else {
                            throw ModelError.residentBufferWrapFailed
                        }
                        cb = nextCB
                    }
                    continue
        }

        if cfg.feedForwardKind == .dense {
            cb.commit()
            if isSpeculativeVerification {
                verifyInFlight.append(cb)
            } else {
                try waitForCompletion(cb)
            }
        }

        if mtpTap != nil, let tapCB = makePrefillCommandBuffer(
            "prefill start=\(startPosition) count=\(tokens.count) phase=mtp_tap") {
            encodeMTPTap(tapCB, source: scratch.hidden, firstPosition: startPosition, rows: t)
            tapCB.commit()
        }

        if writeFinalHead {
            let lm = model.lmHead
            guard let finalCB = makePrefillCommandBuffer(
                "prefill start=\(startPosition) count=\(tokens.count) phase=final_head") else {
                throw ModelError.residentBufferWrapFailed
            }
            if usesHyperConnections {
                // No `model.norm` here either: the mixer that collapses the
                // streams is the last thing before the head and carries the
                // only normalization left, so the head reads its output
                // directly rather than norming the residual. The fused greedy
                // head folds a final RMSNorm into the LM head and has nothing
                // to fold here, so a greedy seed is the argmax of these logits.
                try encodePrefillHyperConnectionRead(finalCB, slot: .attention,
                                                     layer: nil)
                int4.encode(commandBuffer: finalCB,
                            weights: lm.buffer, weightsOffset: Int(lm.offset),
                            scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                            biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                            x: scratch.hcMixed,
                            xOffset: (t - 1) * D * MemoryLayout<Float16>.stride,
                            y: logits,
                            m: UInt32(cfg.vocabSize), n: UInt32(D))
                let greedySeed = outputMode == .greedyIfAvailable && useFusedGreedyHead
                if greedySeed {
                    greedyArgmax.encode(commandBuffer: finalCB, values: logits,
                                        count: cfg.vocabSize, output: greedyTokenBuf)
                }
                finalCB.commit()
                try waitForCompletion(finalCB)
                if greedySeed {
                    lastGreedyToken = greedyTokenBuf.contents().load(as: UInt32.self)
                }
                kv?.advance(by: tokens.count)
                prefillChunkState.markCommitted()
                return
            }
            let finalNorm = model.finalNorm
            if let prism, let speculativeTargetTokens {
                // Verification needs the target's token after every row, not
                // only the last. Each row goes through the same norm, head and
                // argmax as a decode step.
                let vocab = cfg.vocabSize
                let rowLogits = try prismVerifyLogits(rows: t)
                prism.encodeNorm(commandBuffer: finalCB, weight: finalNorm, input: scratch.hidden,
                                 output: scratch.normed, width: D, rows: t, eps: eps)
                // With decode-exact rows set this is one weight pass that
                // repeats the single-row arithmetic for each token.
                try prism.encode(commandBuffer: finalCB, model: model, weight: lm,
                                 input: scratch.normed, output: rowLogits, columns: D,
                                 outputs: vocab, rows: t,
                                 inputStride: D, outputStride: vocab)
                for row in 0..<t {
                    greedyArgmax.encode(commandBuffer: finalCB, values: rowLogits,
                                        valuesOffset: row * vocab * 2, count: vocab,
                                        output: speculativeTargetTokens,
                                        outputOffset: row * MemoryLayout<UInt32>.stride)
                }
            } else if let prism {
                prism.encodeNorm(commandBuffer: finalCB, weight: finalNorm, input: scratch.hidden,
                                 output: scratch.normed, width: D, rows: 1, eps: eps,
                                 inputOffset: (t - 1) * D * 2)
                try prism.encode(commandBuffer: finalCB, model: model, weight: lm,
                                 input: scratch.normed, output: logits, columns: D,
                                 outputs: cfg.vocabSize, rows: 1, inputStride: D, outputStride: cfg.vocabSize)
                if outputMode == .greedyIfAvailable, useFusedGreedyHead {
                    greedyArgmax.encode(commandBuffer: finalCB, values: logits,
                                        count: cfg.vocabSize, output: greedyTokenBuf)
                }
            } else if speculativeTargetTokens != nil, let speculativeRowLogits {
                // A sampled request's rows: decode's logits head for each
                // one, the final norm row by row with decode's kernel and
                // then the INT4 GEMV whose rows equal its single-row encode.
                let rowBytes = D * MemoryLayout<Float16>.stride
                for row in 0..<t {
                    rms.encodeBF16W(commandBuffer: finalCB, x: scratch.hidden, xOffset: row * rowBytes,
                                    weight: finalNorm.buffer, weightOffset: Int(finalNorm.offset),
                                    out: scratch.normed, outOffset: row * rowBytes,
                                    d: UInt32(D), eps: eps)
                }
                hcGEMVRows(finalCB, lm, rows: t, x: scratch.normed, xStride: D,
                           y: speculativeRowLogits, yStride: cfg.vocabSize,
                           m: cfg.vocabSize, n: D)
            } else if let speculativeTargetTokens {
                fusionHead.encodeGreedyDecodeRows(
                    commandBuffer: finalCB,
                    hidden: scratch.hidden,
                    hiddenStride: D,
                    rowCount: t,
                    normWeight: finalNorm.buffer,
                    normOffset: Int(finalNorm.offset),
                    weights: lm.buffer,
                    weightsOffset: Int(lm.offset),
                    scales: lm.buffer,
                    scalesOffset: Int(lm.scaleOffset),
                    biases: lm.buffer,
                    biasesOffset: Int(lm.biasOffset),
                    outTokens: speculativeTargetTokens,
                    d: UInt32(D),
                    vocab: UInt32(cfg.vocabSize),
                    rmsEps: eps)
            } else if outputMode == .greedyIfAvailable, useFusedGreedyHead {
                fusionHead.encodeGreedyDecode(
                    commandBuffer: finalCB,
                    hidden: scratch.hidden,
                    hiddenOffset: (t - 1) * D * MemoryLayout<Float16>.stride,
                    normWeight: finalNorm.buffer,
                    normOffset: Int(finalNorm.offset),
                    weights: lm.buffer,
                    weightsOffset: Int(lm.offset),
                    scales: lm.buffer,
                    scalesOffset: Int(lm.scaleOffset),
                    biases: lm.buffer,
                    biasesOffset: Int(lm.biasOffset),
                    outToken: greedyTokenBuf,
                    d: UInt32(D),
                    vocab: UInt32(cfg.vocabSize),
                    rmsEps: eps)
            } else {
                prefillFinalRowHead.encodeLogits(commandBuffer: finalCB,
                                                 hiddenBlock: scratch.hidden,
                                                 row: t - 1,
                                                 rowStrideElements: D,
                                                 normWeight: finalNorm.buffer,
                                                 normWeightOffset: Int(finalNorm.offset),
                                                 weights: lm.buffer,
                                                 weightsOffset: Int(lm.offset),
                                                 scales: lm.buffer,
                                                 scalesOffset: Int(lm.scaleOffset),
                                                 biases: lm.buffer,
                                                 biasesOffset: Int(lm.biasOffset),
                                                 logits: logits,
                                                 d: UInt32(D),
                                                 vocab: UInt32(cfg.vocabSize),
                                                 rmsEps: eps)
            }
            finalCB.commit()
            try drainPrefillPrevLayer()
            try waitForCompletion(finalCB)
            for buffer in verifyInFlight {
                waitUntilCompleted(buffer)
                try checkCommandBufferError(buffer)
            }
            verifyInFlight.removeAll()
            if speculativeTargetTokens == nil,
               outputMode == .greedyIfAvailable, useFusedGreedyHead {
                lastGreedyToken = greedyTokenBuf.contents().load(as: UInt32.self)
            }
        }

        try drainPrefillPrevLayer()
        for buffer in verifyInFlight {
            waitUntilCompleted(buffer)
            try checkCommandBufferError(buffer)
        }
        kv?.advance(by: tokens.count)
        prefillChunkState.markCommitted()
    }

    /// A text-only follow-up still uses the position offset established by
    /// the previous image. Decode already applies it; chunked prefill must use
    /// the same positions when it appends several text tokens at once.
    private func textPositionIDs(given: MultimodalPositionIDs?, startPosition: Int,
                                 count: Int) throws -> MultimodalPositionIDs? {
        if let given { return given }
        guard cfg.family.usesQwenVisionTower, qwenMultimodalRopeDelta != 0 else { return nil }
        let values = (0..<count).map { Int32(startPosition + $0) + qwenMultimodalRopeDelta }
        return try MultimodalPositionIDs(temporal: values, height: values,
                                         width: values, ropeDelta: qwenMultimodalRopeDelta)
    }

    private func produceToken(token: Int32,
                              position: Int,
                              into logits: MTLBuffer,
                              emitHead: Bool,
                              outputMode: PrefillOutputMode,
                              epilogue: ((MTLCommandBuffer) -> Void)? = nil) async throws {
        let kvPosition = kv?.position ?? 0
        guard kvPosition == position else {
            throw PrefillError.prefillCursorMismatch(
                "produce cursor \(kvPosition) != position \(position)")
        }
        guard position < maxContext else {
            throw PrefillError.prefillCursorMismatch(
                "produce position \(position) exceeds maxContext \(maxContext)")
        }
        if let profiler = GPUOpProfiler.shared {
            profiler.install(device: ctx.device, queue: ctx.queue)
            profiler.beginStep()
        }
        try kv?.ensureCapacity(through: position + 1, on: ctx.queue)
        // Settle every read before returning or throwing to the lease owner.
        // A layer's own defer dispatches any registered read before this runs.
        // A staged read never crosses a token: an adopted one may still be
        // writing a slot if a layer threw before its fetch joined it.
        defer {
            _ = lookahead.drain()
            stagedRead?.drain()
        }
        let ngramGather = startNgramGather(tokens: [token])
        defer { ngramGather?.wait() }
        let D    = UInt32(cfg.hiddenSize)
        let FmoE = UInt32(cfg.moeIntermediateSize)
        let eps: Float = 1e-6
        let embedOutScale = cfg.embeddingScaledBySqrtHidden
            ? Float(cfg.hiddenSize).squareRoot()
            : 1.0
        struct PendingRoutedCommand {
            let cb: MTLCommandBuffer
            let sharedCB: MTLCommandBuffer?
            let phase1HitCB: MTLCommandBuffer?
            let encodeAndCommitNanos: UInt64
        }
        var pendingRoutedCommand: PendingRoutedCommand?
        var inflightLayerCBs: [MTLCommandBuffer] = []
        defer {
            for cb in inflightLayerCBs {
                waitUntilCompleted(cb)
            }
            if let pending = pendingRoutedCommand {
                if let sharedCB = pending.sharedCB { waitUntilCompleted(sharedCB) }
                if let phase1HitCB = pending.phase1HitCB { waitUntilCompleted(phase1HitCB) }
                waitUntilCompleted(pending.cb)
            }
        }

        func finishPendingRoutedCommand(_ pending: PendingRoutedCommand,
                                        waitIfNeeded: Bool) throws {
            if waitIfNeeded {
                if let sharedCB = pending.sharedCB {
                    waitUntilCompleted(sharedCB)
                }
                if let phase1HitCB = pending.phase1HitCB {
                    waitUntilCompleted(phase1HitCB)
                }
                waitUntilCompleted(pending.cb)
            }
            if let sharedCB = pending.sharedCB {
                try checkCommandBufferError(sharedCB)
            }
            if let phase1HitCB = pending.phase1HitCB {
                try checkCommandBufferError(phase1HitCB)
            }
            try checkCommandBufferError(pending.cb)
            totalGPURoutedNanos &+= UInt64(max(0, (pending.cb.gpuEndTime - pending.cb.gpuStartTime) * 1e9))
            if let sharedCB = pending.sharedCB {
                totalGPUSharedNanos &+= UInt64(max(0, (sharedCB.gpuEndTime - sharedCB.gpuStartTime) * 1e9))
            }
            totalCb2Nanos &+= pending.encodeAndCommitNanos
        }

        var routedGuess: RoutedGuess?
        var deferredLookahead: (() throws -> Void)?
        func writeActiveSlots(_ slots: [UInt32], into buffer: MTLBuffer) {
            let ptr = buffer.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0..<slots.count { ptr[i] = slots[i] }
        }

        func flintProjectionBits(_ view: TensorView, rows: UInt32, columns: UInt32) -> Int {
            let elements = UInt64(rows) * UInt64(columns)
            if view.length == elements { return 8 }
            precondition(view.length * 2 == elements, "invalid Flint affine projection length")
            return 4
        }

        func encodeFlintProjection(_ cb: MTLCommandBuffer, view: TensorView,
                                   x: MTLBuffer, y: MTLBuffer, yOffset: Int = 0,
                                   rows: UInt32, columns: UInt32) {
            if flintProjectionBits(view, rows: rows, columns: columns) == 8 {
                flintInt8!.encode(commandBuffer: cb,
                    weights: view.buffer, weightsOffset: Int(view.offset),
                    scales: view.buffer, scalesOffset: Int(view.scaleOffset),
                    biases: view.buffer, biasesOffset: Int(view.biasOffset),
                    x: x, y: y, yOffset: yOffset, m: rows, n: columns)
            } else {
                int4.encode(commandBuffer: cb,
                    weights: view.buffer, weightsOffset: Int(view.offset),
                    scales: view.buffer, scalesOffset: Int(view.scaleOffset),
                    biases: view.buffer, biasesOffset: Int(view.biasOffset),
                    x: x, y: y, yOffset: yOffset, m: rows, n: columns)
            }
        }

        // Embed lookup + sqrt(H) fused. Keep these encodes on the first
        // layer's command buffer: nothing on the CPU consumes `hidden` or the
        // optional PLE scratch before that layer, so the old standalone
        // command-buffer commit and synchronous wait were pure token overhead.
        let emb = model.embedding
        var firstLayerCommandBuffer: MTLCommandBuffer? = ctx.queue.makeCommandBuffer()!
        let shareDecodeEncoders = decodeSharedEncoderEnabled && cfg.feedForwardKind == .dense
        if prism != nil || shareDecodeEncoders {
            SharedComputeEncoding.share(firstLayerCommandBuffer!)
        }
        if let prism, let prismToken {
            prismToken.contents().storeBytes(of: token, as: Int32.self)
            try prism.encodeEmbedding(commandBuffer: firstLayerCommandBuffer!, model: model,
                                      weight: emb, tokens: prismToken, output: hidden,
                                      width: cfg.hiddenSize, vocabulary: cfg.vocabSize, count: 1)
        } else if let flintEmbedding {
            flintEmbedding.encode(commandBuffer: firstLayerCommandBuffer!, table: emb,
                                  output: hidden, residual: flintResidual!.values,
                                  token: UInt32(bitPattern: token), width: D)
        } else {
            embedInt4.encode(commandBuffer: firstLayerCommandBuffer!,
                             table: emb.buffer, tableOffset: Int(emb.offset),
                             scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                             biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                             out: hidden, tokenId: UInt32(bitPattern: token), d: D,
                             outScale: embedOutScale)
        }
        if cfg.hyperConnection.isEnabled {
            // The reference tiles the embedding across the streams, so each
            // starts from the same token vector and they diverge only through
            // what every block's gate injects.
            let streams = cfg.hyperConnection.streamCount
            let rowBytes = cfg.hiddenSize * MemoryLayout<Float16>.size
            if let blit = firstLayerCommandBuffer!.makeBlitCommandEncoder() {
                for stream in 1..<streams {
                    blit.copy(from: hidden, sourceOffset: 0,
                              to: hidden, destinationOffset: stream * rowBytes,
                              size: rowBytes)
                }
                blit.endEncoding()
            }
        }
        if cfg.hasPerLayerInputs {
            let plan = PerLayerEmbeddingPlan(config: cfg)
            let identity = model.perLayerEmbedding
            embedInt4.encode(
                commandBuffer: firstLayerCommandBuffer!,
                table: identity.buffer, tableOffset: Int(identity.offset),
                scales: identity.buffer, scalesOffset: Int(identity.scaleOffset),
                biases: identity.buffer, biasesOffset: Int(identity.biasOffset),
                out: pleIdentity!,
                tokenId: UInt32(bitPattern: token),
                d: UInt32(plan.packedWidth),
                outScale: plan.tokenIdentityScale)
            let projection = model.perLayerModelProjection
            int4.encode(
                commandBuffer: firstLayerCommandBuffer!,
                weights: projection.buffer, weightsOffset: Int(projection.offset),
                scales: projection.buffer, scalesOffset: Int(projection.scaleOffset),
                biases: projection.buffer, biasesOffset: Int(projection.biasOffset),
                x: hidden, y: pleContext!,
                m: UInt32(plan.packedWidth), n: D)
        }

        func drainForDebug() throws {
            if let pending = pendingRoutedCommand {
                try finishPendingRoutedCommand(pending, waitIfNeeded: true)
                pendingRoutedCommand = nil
            }
            if let first = firstLayerCommandBuffer {
                first.commit()
                waitUntilCompleted(first)
                try checkCommandBufferError(first)
                firstLayerCommandBuffer = nil
            }
        }

        // Flint: a branch output (shared/routed FFN) is added to the FP32
        // residual inside the next norm instead of by its own dispatch. Tests
        // that read the residual at layer boundaries get the eager add.
        let flintDefersResidualAdd = flintResidual != nil && debugLayerSink == nil
        var flintPendingDelta: MTLBuffer?
        // A dense Gemma layer can finish with the next layer's input norm
        // already encoded into `normed`.
        var inputNormEncodedForLayer: Int?

        for L in 0..<cfg.numLayers {
            if model.stagesDenseLayers {
                try drainForDebug()
                try model.prepareDenseLayer(L)
            }
            if let sink = debugLayerSink {
                try drainForDebug()
                sink(L)
            }
            let isLinear = cfg.layerIsLinear(L)
            let isFull = cfg.fullAttentionLayerMask[L] == 1
            let headDimL = isFull ? cfg.fullHeadDim : cfg.headDim
            let numKVL   = isFull ? cfg.numFullKVHeads : cfg.numKVHeads
            let qDim     = UInt32(cfg.numHeads * headDimL)
            let kvDim    = UInt32(numKVL * headDimL)
            let seqLen   = UInt32(position + 1)

            // A hyper-connection architecture has neither of these: its two
            // hyper-connection modules carry the only norms in the layer.
            let usesHyperConnections = cfg.hyperConnection.isEnabled
            let inNorm   = usesHyperConnections
                ? nil : try model.inputNorm(layer: L)
            let postAttn = usesHyperConnections
                ? nil : try model.postAttnNorm(layer: L)
            let sharedProj = sharedExpertProjections[L]

            let tCb1Start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            // Everything up to and including the router runs in a single CB:
            // the only reason to break is the CPU readback of router indices
            // needed to issue I/O for the routed-expert blobs.
            let cb: MTLCommandBuffer
            if let first = firstLayerCommandBuffer {
                cb = first
                firstLayerCommandBuffer = nil
            } else {
                cb = ctx.queue.makeCommandBuffer()!
                if shareDecodeEncoders { SharedComputeEncoding.share(cb) }
            }
            if usesHyperConnections {
                // The n-gram embedding joins the residual before the layer's
                // first hyper-connection reads it.
                if cfg.ngramEmbedding.isEnabled, L == cfg.ngramEmbedding.layer {
                    try encodeNgramPLE(cb, layer: L, gathered: try ngramGather!.values()[...])
                }
                try encodeHyperConnectionRead(cb, slot: .attention, layer: L)

            } else if let inNorm {
                if let prism {
                    prism.encodeNorm(commandBuffer: cb, weight: inNorm, input: hidden,
                                     output: normed, width: cfg.hiddenSize, rows: 1, eps: eps)
                } else if let flintResidual {
                    if let delta = flintPendingDelta {
                        flintResidual.addNorm(cb, delta: delta, mirror: hidden,
                                              weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                              output: normed, count: cfg.hiddenSize, eps: eps)
                        flintPendingDelta = nil
                    } else {
                        flintResidual.norm(cb, weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                           output: normed, count: cfg.hiddenSize, eps: eps)
                    }
                } else if inputNormEncodedForLayer != L {
                rms.encodeBF16W(commandBuffer: cb,
                                x: hidden,
                                weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                out: normed,
                                d: D, eps: eps)
                }
            }

            if isLinear {
                // Gated-DeltaNet linear attention: no KV slots, no RoPE — a
                // fixed-size recurrent state updated in place.
                try encodeLinearAttentionDecode(cb, layer: L)
            } else if cfg.attnOutputGate {
                // Qwen full attention: packed [query ; gate] q_proj, real
                // v_proj, no V norm, NeoX sub-dim RoPE, sigmoid output gate.
                try encodeGatedFullAttentionDecode(cb, layer: L,
                                                   position: position,
                                                   seqLen: seqLen)
            } else if let kvSourceLayer = cfg.kvSourceLayer(for: L) {
                guard let kv, let rope else {
                    preconditionFailure("shared-KV attention requires KV and RoPE kernels")
                }
                let q = try model.qProj(layer: L)
                let o = try model.oProj(layer: L)
                let qNorm = try model.qNorm(layer: L)
                int4.encode(commandBuffer: cb,
                            weights: q.buffer, weightsOffset: Int(q.offset),
                            scales: q.buffer, scalesOffset: Int(q.scaleOffset),
                            biases: q.buffer, biasesOffset: Int(q.biasOffset),
                            x: normed, y: qScratch, m: qDim, n: D)
                rms.encodeBF16WPerHead(commandBuffer: cb,
                                       x: qScratch,
                                       weight: qNorm.buffer,
                                       weightOffset: Int(qNorm.offset),
                                       out: qScratch,
                                       headDim: UInt32(headDimL),
                                       numHeads: cfg.numHeads,
                                       eps: eps)
                let rotated = isFull
                    ? UInt32(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor / 2.0)
                    : UInt32(headDimL / 2)
                if isFull {
                    rope.encodeProportionalNeox(
                        commandBuffer: cb, data: qScratch,
                        position: UInt32(position), headDim: UInt32(headDimL),
                        numHeads: UInt32(cfg.numHeads), rotatedPairs: rotated,
                        theta: Float(cfg.fullRopeTheta))
                } else {
                    rope.encodeDefaultNeox(
                        commandBuffer: cb, data: qScratch,
                        position: UInt32(position), headDim: UInt32(headDimL),
                        numHeads: UInt32(cfg.numHeads), theta: Float(cfg.ropeTheta))
                }
                let keyBuffer = kv.keyBuffer(layer: kvSourceLayer,
                                             validTokenCount: position + 1)
                let valueBuffer = kv.valueBuffer(layer: kvSourceLayer,
                                                 validTokenCount: position + 1)
                if isFull {
                    attention.encodeFull(commandBuffer: cb,
                                         q: qScratch,
                                         k: keyBuffer, kOffset: 0,
                                         v: valueBuffer, vOffset: 0,
                                         out: attnOut,
                                         headDim: UInt32(headDimL),
                                         numQHeads: UInt32(cfg.numHeads),
                                         numKVHeads: UInt32(numKVL),
                                         seqLen: seqLen,
                                         scale: Float(cfg.attentionScale))
                } else {
                    let ringCapacity = kv.ringCapacity(layer: kvSourceLayer)
                    let activeRingCapacity = ringCapacity > 0 && Int(seqLen) > ringCapacity
                        ? UInt32(ringCapacity) : 0
                    attention.encodeSWA(commandBuffer: cb,
                                        q: qScratch,
                                        k: keyBuffer, kOffset: 0,
                                        v: valueBuffer, vOffset: 0,
                                        out: attnOut,
                                        headDim: UInt32(headDimL),
                                        numQHeads: UInt32(cfg.numHeads),
                                        numKVHeads: UInt32(numKVL),
                                        seqLen: seqLen,
                                        window: UInt32(cfg.slidingWindow),
                                        scale: Float(cfg.attentionScale),
                                        ringCapacity: activeRingCapacity)
                }
                int4.encode(commandBuffer: cb,
                            weights: o.buffer, weightsOffset: Int(o.offset),
                            scales: o.buffer, scalesOffset: Int(o.scaleOffset),
                            biases: o.buffer, biasesOffset: Int(o.biasOffset),
                            x: attnOut, y: oOut, m: D, n: qDim)
            } else {
                let kSlot = kv?.kSlot(layer: L, position: position) ?? (buffer: kStage, offset: 0)
                let vSlot = kv?.vSlot(layer: L, position: position) ?? (buffer: vStage, offset: 0)
                let q     = try model.qProj(layer: L)
                let k     = try model.kProj(layer: L)
                // Under the K=V quirk full layers reuse k_proj; otherwise
                // v_proj is a real tensor.
                let vProj = (isFull && cfg.attentionKEqV) ? k : (try model.vProj(layer: L))
                let o     = try model.oProj(layer: L)
                let qNorm = try model.qNorm(layer: L)
                let kNorm = try model.kNorm(layer: L)

                if cfg.family == .flint &&
                    (flintProjectionBits(q, rows: qDim, columns: D) == 8 ||
                     flintProjectionBits(k, rows: kvDim, columns: D) == 8 ||
                     flintProjectionBits(vProj, rows: kvDim, columns: D) == 8) {
                    encodeFlintProjection(cb, view: q, x: blockInput, y: qScratch, rows: qDim, columns: D)
                    encodeFlintProjection(cb, view: k, x: blockInput, y: kSlot.buffer,
                                          yOffset: kSlot.offset, rows: kvDim, columns: D)
                    encodeFlintProjection(cb, view: vProj, x: blockInput, y: vSlot.buffer,
                                          yOffset: vSlot.offset, rows: kvDim, columns: D)
                } else {
                fusedQKVGEMV.encode(commandBuffer: cb,
                                    qWeights: q.buffer, qWeightsOffset: Int(q.offset),
                                    qScales: q.buffer, qScalesOffset: Int(q.scaleOffset),
                                    qBiases: q.buffer, qBiasesOffset: Int(q.biasOffset),
                                    kWeights: k.buffer, kWeightsOffset: Int(k.offset),
                                    kScales: k.buffer, kScalesOffset: Int(k.scaleOffset),
                                    kBiases: k.buffer, kBiasesOffset: Int(k.biasOffset),
                                    vWeights: vProj.buffer, vWeightsOffset: Int(vProj.offset),
                                    vScales: vProj.buffer, vScalesOffset: Int(vProj.scaleOffset),
                                    vBiases: vProj.buffer, vBiasesOffset: Int(vProj.biasOffset),
                                    x: blockInput,
                                    qOut: qScratch,
                                    kOut: kSlot.buffer, kOutOffset: kSlot.offset,
                                    vOut: vSlot.buffer, vOutOffset: vSlot.offset,
                                    qRows: qDim,
                                    kvRows: kvDim,
                                    n: D)
                }

                let rotated = isFull
                    ? UInt32(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor / 2.0)
                    : UInt32(headDimL / 2)
                if cfg.family == .flint {
                    guard let rope else { preconditionFailure("Flint requires RoPE kernels") }
                    rms.encodeBF16WPerHead(commandBuffer: cb, x: qScratch,
                        weight: qNorm.buffer, weightOffset: Int(qNorm.offset), out: qScratch,
                        headDim: UInt32(headDimL), numHeads: cfg.numHeads, eps: eps)
                    rms.encodeBF16WPerHead(commandBuffer: cb, x: kSlot.buffer, xOffset: kSlot.offset,
                        weight: kNorm.buffer, weightOffset: Int(kNorm.offset), out: kSlot.buffer,
                        outOffset: kSlot.offset, headDim: UInt32(headDimL), numHeads: numKVL, eps: eps)
                    if !isFull {
                        rope.encodeDefaultNeox(commandBuffer: cb, data: qScratch, position: UInt32(position),
                            headDim: UInt32(headDimL), numHeads: UInt32(cfg.numHeads), theta: Float(cfg.ropeTheta))
                        rope.encodeDefaultNeox(commandBuffer: cb, data: kSlot.buffer, dataOffset: kSlot.offset,
                            position: UInt32(position), headDim: UInt32(headDimL),
                            numHeads: UInt32(numKVL), theta: Float(cfg.ropeTheta))
                    }
                } else if cfg.usesProjectionWideQKNorm {
                    guard let rope else {
                        preconditionFailure("MiniMax attention requires RoPE kernels")
                    }
                    rms.encodeBF16W(commandBuffer: cb,
                                    x: qScratch,
                                    weight: qNorm.buffer,
                                    weightOffset: Int(qNorm.offset),
                                    out: qScratch,
                                    d: qDim, eps: eps)
                    rms.encodeBF16W(commandBuffer: cb,
                                    x: kSlot.buffer,
                                    xOffset: kSlot.offset,
                                    weight: kNorm.buffer,
                                    weightOffset: Int(kNorm.offset),
                                    out: kSlot.buffer,
                                    outOffset: kSlot.offset,
                                    d: kvDim, eps: eps)
                    let rotaryDim = UInt32(Double(headDimL) * cfg.partialRotaryFactor)
                    rope.encodeNeoxSubdim(
                        commandBuffer: cb, data: qScratch,
                        position: UInt32(position), headDim: UInt32(headDimL),
                        numHeads: UInt32(cfg.numHeads), rotaryDim: rotaryDim,
                        theta: Float(cfg.fullRopeTheta))
                    rope.encodeNeoxSubdim(
                        commandBuffer: cb, data: kSlot.buffer, dataOffset: kSlot.offset,
                        position: UInt32(position), headDim: UInt32(headDimL),
                        numHeads: UInt32(numKVL), rotaryDim: rotaryDim,
                        theta: Float(cfg.fullRopeTheta))
                } else {
                fusedQKVEpilogue.encode(commandBuffer: cb,
                                        q: qScratch,
                                        k: kSlot.buffer,
                                        kOffset: kSlot.offset,
                                        v: vSlot.buffer,
                                        vOffset: vSlot.offset,
                                        qWeight: qNorm.buffer,
                                        qWeightOffset: Int(qNorm.offset),
                                        kWeight: kNorm.buffer,
                                        kWeightOffset: Int(kNorm.offset),
                                        headDim: UInt32(headDimL),
                                        numQHeads: UInt32(cfg.numHeads),
                                        numKVHeads: UInt32(numKVL),
                                        position: UInt32(position),
                                        theta: isFull ? Float(cfg.fullRopeTheta) : Float(cfg.ropeTheta),
                                        rotatedPairs: rotated,
                                        eps: eps)
                }

                guard kv != nil else {
                    preconditionFailure("FP16 attention requires an FP16 KV cache")
                }
                let sinkView = cfg.family == .flint ? try model.attentionSinks(layer: L) : nil
                if isFull {
                    attention.encodeFull(commandBuffer: cb,
                                         q: qScratch,
                                         k: kSlot.buffer, kOffset: 0,
                                         v: vSlot.buffer, vOffset: 0,
                                         out: attnOut,
                                         headDim: UInt32(headDimL),
                                         numQHeads: UInt32(cfg.numHeads),
                                         numKVHeads: UInt32(numKVL),
                                         seqLen: seqLen,
                                         scale: Float(cfg.attentionScale),
                                         sinks: sinkView?.buffer, sinksOffset: Int(sinkView?.offset ?? 0))
                } else {
                    let ringCapacity = kv?.ringCapacity(layer: L) ?? 0
                    let activeRingCapacity = ringCapacity > 0 && Int(seqLen) > ringCapacity
                        ? UInt32(ringCapacity)
                        : 0
                    attention.encodeSWA(commandBuffer: cb,
                                        q: qScratch,
                                        k: kSlot.buffer, kOffset: 0,
                                        v: vSlot.buffer, vOffset: 0,
                                        out: attnOut,
                                        headDim: UInt32(headDimL),
                                        numQHeads: UInt32(cfg.numHeads),
                                        numKVHeads: UInt32(numKVL),
                                        seqLen: seqLen,
                                        window: UInt32(cfg.slidingWindow),
                                        scale: Float(cfg.attentionScale),
                                        sinks: sinkView?.buffer, sinksOffset: Int(sinkView?.offset ?? 0),
                                        ringCapacity: activeRingCapacity)
                }
                if cfg.family == .flint {
                    encodeFlintProjection(cb, view: o, x: attnOut, y: oOut, rows: D, columns: qDim)
                } else {
                    int4.encode(commandBuffer: cb,
                                weights: o.buffer, weightsOffset: Int(o.offset),
                                scales: o.buffer, scalesOffset: Int(o.scaleOffset),
                                biases: o.buffer, biasesOffset: Int(o.biasOffset),
                                x: attnOut, y: oOut, m: D, n: qDim)
                }
            }

            if cfg.feedForwardKind == .dense || (cfg.family == .flint && L < 2) {
                if cfg.family == .qwen36 || cfg.family == .flint {
                    // Flint folds this add into the post-attention norm below.
                    if flintResidual == nil {
                        elementwise!.encodeResidualAdd(commandBuffer: cb, hidden: hidden,
                                                       delta: oOut, count: cfg.hiddenSize)
                    }
                    if let prism {
                        prism.encodeNorm(commandBuffer: cb, weight: postAttn!, input: hidden,
                                         output: denseX, width: cfg.hiddenSize, rows: 1, eps: eps)
                        let gate = try model.sharedExpertGate(layer: L)
                        let up = try model.sharedExpertUp(layer: L)
                        let down = try model.sharedExpertDown(layer: L)
                        let intermediate = Int(gate.shape.0)
                        if prism.supportsDual(columns: cfg.hiddenSize, outputsA: intermediate) {
                            try prism.encodeDual(commandBuffer: cb, model: model, weightA: gate, weightB: up,
                                                 input: denseX, outputA: denseScratchGate, outputB: denseScratchUp,
                                                 columns: cfg.hiddenSize, outputsA: intermediate,
                                                 outputsB: Int(up.shape.0))
                        } else {
                            try prism.encode(commandBuffer: cb, model: model, weight: gate,
                                input: denseX, output: denseScratchGate, columns: cfg.hiddenSize,
                                outputs: intermediate, rows: 1, inputStride: cfg.hiddenSize, outputStride: intermediate)
                            try prism.encode(commandBuffer: cb, model: model, weight: up,
                                input: denseX, output: denseScratchUp, columns: cfg.hiddenSize,
                                outputs: intermediate, rows: 1, inputStride: cfg.hiddenSize, outputStride: intermediate)
                        }
                        prism.encodeSiluMul(commandBuffer: cb, gate: denseScratchGate,
                                            up: denseScratchUp, output: denseScratchAct, count: intermediate)
                        try prism.encode(commandBuffer: cb, model: model, weight: down,
                            input: denseScratchAct, output: h1Buf, columns: intermediate,
                            outputs: cfg.hiddenSize, rows: 1, inputStride: intermediate, outputStride: cfg.hiddenSize)
                    } else {
                    if let flintResidual {
                        flintResidual.addNorm(cb, delta: oOut, mirror: hidden,
                                              weight: postAttn!.buffer, weightOffset: Int(postAttn!.offset),
                                              output: denseX, count: cfg.hiddenSize, eps: eps)
                    } else {
                        rms.encodeBF16W(commandBuffer: cb, x: hidden,
                            weight: postAttn!.buffer, weightOffset: Int(postAttn!.offset),
                            out: denseX, d: D, eps: eps)
                    }
                    let projections = sharedProj!
                    try shared.encode(commandBuffer: cb, x: denseX,
                        gate: projections.gate, up: projections.up, down: projections.down,
                        y: h1Buf, scratchGate: denseScratchGate, scratchUp: denseScratchUp,
                        scratchAct: denseScratchAct)
                    }
                    if let flintResidual {
                        if flintDefersResidualAdd {
                            flintPendingDelta = h1Buf
                        } else {
                            flintResidual.add(cb, delta: h1Buf, mirror: hidden, count: cfg.hiddenSize)
                        }
                    } else {
                        elementwise!.encodeResidualAdd(commandBuffer: cb, hidden: hidden,
                                                       delta: h1Buf, count: cfg.hiddenSize)
                    }
                } else {
                    // The next layer's input norm joins this layer's last
                    // dispatch, unless something reads or stages between
                    // the layers.
                    let fuseNextInputNorm = L + 1 < cfg.numLayers
                        && !model.stagesDenseLayers && debugLayerSink == nil
                        && prism == nil && flintResidual == nil && !usesHyperConnections
                    let nextInputNorm = fuseNextInputNorm
                        ? try model.inputNorm(layer: L + 1) : nil
                    if try encodeDenseGemmaLayerDecode(
                        cb, layer: L, postAttention: postAttn!,
                        projections: sharedProj!, d: D, eps: eps,
                        nextInputNorm: nextInputNorm) {
                        inputNormEncodedForLayer = L + 1
                    }
                }
                // A dense layer produces nothing the CPU reads, so the whole
                // token stays on one command buffer: the layer's work is
                // handed to the next iteration instead of being committed and
                // waited on here. Each round trip cost ~130 us of wall time
                // against ~500 us of GPU work, so 35 of them per token were
                // most of the gap between GPU time and tokens per second.
                firstLayerCommandBuffer = cb
                totalCb1Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb1Start
                continue
            }

            if cfg.ffnSandwichNorms {
                let preFFN   = try model.preFFN(layer: L)
                let preFFN2  = try model.preFFN2(layer: L)
                fusedPostAttentionSetup.encode(commandBuffer: cb,
                                               hidden: hidden,
                                               attn: oOut,
                                               denseX: denseX,
                                               routedX: routedX,
                                               routerX: routerInput,
                                               postAttentionWeight: postAttn!.buffer,
                                               postAttentionWeightOffset: Int(postAttn!.offset),
                                               preFFNWeight: preFFN.buffer,
                                               preFFNWeightOffset: Int(preFFN.offset),
                                               preFFN2Weight: preFFN2.buffer,
                                               preFFN2WeightOffset: Int(preFFN2.offset),
                                               d: D,
                                               eps: eps)
            } else if usesHyperConnections {
                // The attention branch is injected into every residual stream
                // through its own gate, then the feed-forward hyper-connection
                // reads the updated streams and leaves the block's input in
                // `hcMixed`, which `ffnInput` resolves to. There is no
                // post-attention norm: this pair of modules is the only
                // normalization the layer has.
                if HyperConnection.fuseInjectNormEnabled {
                    try encodeHyperConnectionRead(cb, slot: .feedForward, layer: L, injectBranch: oOut)
                } else {
                    encodeHyperConnectionWrite(cb, branch: oOut)
                    try encodeHyperConnectionRead(cb, slot: .feedForward, layer: L)
                }
            } else {
                // Plain pre-norm residual block: hidden += attention branch,
                // then one post-attention norm feeds router, shared expert,
                // and routed phase 1 (routedX doubles as moeX).
                if let flintResidual {
                    flintResidual.addNorm(cb, delta: oOut, mirror: hidden,
                                          weight: postAttn!.buffer, weightOffset: Int(postAttn!.offset),
                                          output: routedX, count: cfg.hiddenSize, eps: eps)
                } else {
                    elementwise!.encodeResidualAdd(commandBuffer: cb, hidden: hidden,
                                                   delta: oOut, count: cfg.hiddenSize)
                    rms.encodeBF16W(commandBuffer: cb, x: hidden, weight: postAttn!.buffer,
                                    weightOffset: Int(postAttn!.offset), out: routedX, d: D, eps: eps)
                }
            }

            let moe = self.moe!
            let routerW = try model.router(layer: L)
            let perExpertScale: (buffer: MTLBuffer, offset: Int)
            if cfg.routerScaled {
                let view = try model.routerPerExpertScale(layer: L)
                perExpertScale = (view.buffer, Int(view.offset))
            } else {
                perExpertScale = (onesPerExpertScale!, 0)
            }

            if let flintRouter {
                flintRouter.encode(commandBuffer: cb, weight: routerW.buffer,
                    weightOffset: Int(routerW.offset), hidden: flintResidual!.normalized,
                    indices: outIndices, weights: outWeights, hiddenSize: cfg.hiddenSize,
                    experts: cfg.numExperts, topK: cfg.topKExperts, floatInput: true,
                    affineScalesOffset: routerW.dtype == 0 ? Int(routerW.scaleOffset) : nil,
                    affineBiasesOffset: routerW.dtype == 0 ? Int(routerW.biasOffset) : nil)
            } else if cfg.usesSigmoidCorrectionRouter {
                let correction = try model.routerCorrectionBias(layer: L)
                moe.encodeRouterMiniMax(commandBuffer: cb,
                    weights: routerW.buffer, weightsOffset: Int(routerW.offset),
                    scales: routerW.buffer, scalesOffset: Int(routerW.scaleOffset),
                    biases: routerW.buffer, biasesOffset: Int(routerW.biasOffset),
                    hidden: ffnInput,
                    effectiveScale: effectiveScaleBuffers[L],
                    correctionBias: correction.buffer,
                    correctionBiasOffset: Int(correction.offset),
                    outIndices: outIndices, outWeights: outWeights,
                    numExperts: UInt32(cfg.numExperts), d: D,
                    topK: UInt32(cfg.topKExperts))
            } else {
            moe.encodeRouterGemma4(commandBuffer: cb,
                weights: routerW.buffer, weightsOffset: Int(routerW.offset),
                scales:  routerW.buffer, scalesOffset:  Int(routerW.scaleOffset),
                biases:  routerW.buffer, biasesOffset:  Int(routerW.biasOffset),
                hidden: cfg.ffnSandwichNorms ? routerInput : ffnInput,
                effectiveScale: effectiveScaleBuffers[L],
                perExpertScale: perExpertScale.buffer,
                perExpertScaleOffset: perExpertScale.offset,
                outIndices: outIndices, outWeights: outWeights,
                numExperts: UInt32(cfg.numExperts), d: D, topK: UInt32(cfg.topKExperts))
            }
            // Lookahead: layer L+1's router over this layer's feed-forward
            // input predicts upcoming experts so their reads overlap GPU work.
            // See `ExpertLookahead`.
            var lookaheadEncoded = false
            var lookaheadDispatch: (() -> Void)?
            func fireLookahead() {
                lookaheadDispatch?()
                lookaheadDispatch = nil
            }
            // Whatever path leaves this layer, including a throw, releases a
            // read that was registered but not yet started, so no drain can
            // wait on it forever.
            defer { fireLookahead() }
            func encodeLookaheadRouter(into cb: MTLCommandBuffer, targetLayer: Int, indicesBuf: MTLBuffer, weightsBuf: MTLBuffer) throws -> Bool {
                guard targetLayer < cfg.numLayers,
                      let nextRouter = try? model.router(layer: targetLayer) else { return false }
                if let flintRouter {
                    // Flint routes on the FP32 normalized residual: this
                    // layer's post-attention norm is the predictor input.
                    flintRouter.encode(commandBuffer: cb, weight: nextRouter.buffer,
                        weightOffset: Int(nextRouter.offset), hidden: flintResidual!.normalized,
                        indices: indicesBuf, weights: weightsBuf,
                        hiddenSize: cfg.hiddenSize, experts: cfg.numExperts,
                        topK: cfg.topKExperts, floatInput: true,
                        affineScalesOffset: nextRouter.dtype == 0 ? Int(nextRouter.scaleOffset) : nil,
                        affineBiasesOffset: nextRouter.dtype == 0 ? Int(nextRouter.biasOffset) : nil)
                } else if cfg.usesSigmoidCorrectionRouter {
                    let correction = try model.routerCorrectionBias(layer: targetLayer)
                    moe.encodeRouterMiniMax(commandBuffer: cb,
                        weights: nextRouter.buffer, weightsOffset: Int(nextRouter.offset),
                        scales: nextRouter.buffer, scalesOffset: Int(nextRouter.scaleOffset),
                        biases: nextRouter.buffer, biasesOffset: Int(nextRouter.biasOffset),
                        hidden: ffnInput,
                        effectiveScale: effectiveScaleBuffers[targetLayer],
                        correctionBias: correction.buffer,
                        correctionBiasOffset: Int(correction.offset),
                        outIndices: indicesBuf, outWeights: weightsBuf,
                        numExperts: UInt32(cfg.numExperts), d: D,
                        topK: UInt32(cfg.topKExperts))
                } else {
                    let nextScale: (buffer: MTLBuffer, offset: Int)
                    if cfg.routerScaled {
                        let view = try model.routerPerExpertScale(layer: targetLayer)
                        nextScale = (view.buffer, Int(view.offset))
                    } else {
                        nextScale = (onesPerExpertScale!, 0)
                    }
                    moe.encodeRouterGemma4(commandBuffer: cb,
                        weights: nextRouter.buffer, weightsOffset: Int(nextRouter.offset),
                        scales: nextRouter.buffer, scalesOffset: Int(nextRouter.scaleOffset),
                        biases: nextRouter.buffer, biasesOffset: Int(nextRouter.biasOffset),
                        hidden: cfg.ffnSandwichNorms ? routerInput : ffnInput,
                        effectiveScale: effectiveScaleBuffers[targetLayer],
                        perExpertScale: nextScale.buffer,
                        perExpertScaleOffset: nextScale.offset,
                        outIndices: indicesBuf, outWeights: weightsBuf,
                        numExperts: UInt32(cfg.numExperts), d: D,
                        topK: UInt32(cfg.topKExperts))
                }
                return true
            }
            let defersLookahead = earlyExpertPrefetch && usesHyperConnections
                && sharedProj != nil && lookahead.enabled && !lookahead.staged && !model.stagesDenseLayers
            if lookahead.enabled, !model.stagesDenseLayers, !defersLookahead {
                lookaheadEncoded = try encodeLookaheadRouter(
                    into: cb, targetLayer: L + 1, indicesBuf: lookaheadIndices, weightsBuf: lookaheadWeights)
            }
            cb.commit()
            inflightLayerCBs.append(cb)
            let tWait = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            try deferredLookahead?()
            deferredLookahead = nil
            var earlySharedCB: MTLCommandBuffer?
            var usedGuess: RoutedGuess?
            if earlyExpertPrefetch, usesHyperConnections, let sharedProj {
                let early = ctx.queue.makeCommandBuffer()!
                encodeSharedBranch(into: early, projections: sharedProj)
                if defersLookahead {
                    lookaheadEncoded = try encodeLookaheadRouter(
                        into: early, targetLayer: L + 1,
                        indicesBuf: lookaheadIndices, weightsBuf: lookaheadWeights)
                }
                if let guess = routedGuess, guess.layer == L, !guess.ready.isEmpty {
                    writeActiveSlots(guess.ready, into: guessSlots)
                    moe.encodeRoutedPersistentPhase1SubsetU16Load(
                        commandBuffer: early,
                        routedArgBuffer: moe.makeGuessArgumentBuffer(
                            routedBlobs: guess.buffers, topK: UInt32(cfg.topKExperts)),
                        routedBlobs: guess.buffers,
                        routedOffsets: model.routedExpertOffsets(layer: L),
                        x: ffnInput, acts: guessActs,
                        activeSlots: guessSlots, activeSlotIndices: guess.ready,
                        activeCount: UInt32(guess.ready.count),
                        d: D, f: FmoE, topK: UInt32(cfg.topKExperts),
                        bitWidths: model.routedExpertBitWidths(layer: L))
                    usedGuess = guess
                    debugEarlyGuessUses += 1
                }
                routedGuess = nil
                early.commit()
                inflightLayerCBs.append(early)
                earlySharedCB = early
            }
            waitUntilCompleted(cb)
            let waitNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tWait
            if let pending = pendingRoutedCommand {
                try finishPendingRoutedCommand(pending, waitIfNeeded: false)
                pendingRoutedCommand = nil
            }
            try checkCommandBufferError(cb)
            totalGPULayerNanos &+= UInt64(max(0, (cb.gpuEndTime - cb.gpuStartTime) * 1e9))
            totalGPULayerCommandBuffers &+= 1
            totalCb1Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb1Start - waitNanos

            // CPU readback to fetch routed-expert blobs from disk.
            let idxPtr = outIndices.contents().bindMemory(to: UInt32.self,
                                                          capacity: cfg.topKExperts)
            var experts = [Int](repeating: 0, count: cfg.topKExperts)
            for i in 0..<cfg.topKExperts {
                experts[i] = min(Int(idxPtr[i]), cfg.numExperts - 1)
            }
            debugRouterSink?(L, experts)
            // The read issued for this layer during an earlier one must land
            // before this layer plans its own fetch.
            if let finished = lookahead.staged ? lookahead.drain() : lookahead.drain(layer: L),
               finished.layer == L {
                lookahead.record(predicted: finished.experts, actual: experts)
            }
            // Staged lookahead: one read into the staging buffer, started
            // only after this layer's own fetch succeeds. Never started on a
            // throw, so unlike `lookaheadDispatch` it needs no defer.
            var stagedIssue: (() -> Void)?
            if lookaheadEncoded && lookahead.staged {
                let predictedPtr = lookaheadIndices.contents()
                    .bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
                // The router emits its top-K best first.
                let predicted = (0..<cfg.topKExperts).map {
                    min(Int(predictedPtr[$0]), cfg.numExperts - 1)
                }
                // Reading which experts are resident plans nothing, so the
                // next layer's cache behaves exactly as with lookahead off.
                let nextStreamer = try model.routedExpertStreamer(layer: L + 1)
                if !nextStreamer.mapsExperts, let staged = stagedRead(for: nextStreamer),
                   nextStreamer.canAdopt(staged.staging),
                   let expert = StagedExpertRead.choose(
                       predicted: predicted, resident: nextStreamer.residentExperts()) {
                    let layer = L + 1
                    stagedIssue = {
                        staged.issue(layer: layer, expert: expert, streamer: nextStreamer)
                    }
                }
                // Scored like the slot lookahead, so its 35% rule still
                // turns a poor predictor off.
                lookahead.pending = ExpertLookahead.Pending(layer: L + 1, experts: predicted,
                                                            reads: nil)
            }
            func planLookahead() throws {
                func readPredicted(_ buf: MTLBuffer) -> [Int] {
                    if let override = debugPredictedExpertsOverride { return override }
                    let ptr = buf.contents().bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
                    return (0..<cfg.topKExperts).map { min(Int(ptr[$0]), cfg.numExperts - 1) }
                }
                var reads: [(operation: @Sendable () throws -> Void, group: DispatchGroup)] = []
                func planPrefetch(layer target: Int, experts predicted: [Int]) throws -> DispatchGroup? {
                    guard let plan = try model.planRoutedExperts(layer: target, experts: predicted, purpose: .prefetch) else { return nil }
                    if earlyExpertPrefetch, defersLookahead, predicted.count == cfg.topKExperts,
                       try model.routedExpertStreamer(layer: target).mapsExperts {
                        let missing = Set(plan.misses)
                        routedGuess = RoutedGuess(
                            layer: target, experts: predicted,
                            ready: predicted.indices.filter {
                                !missing.contains($0) && !debugUnreadExperts.contains(predicted[$0])
                            }.map { UInt32($0) },
                            buffers: try model.routedExpertBuffers(for: plan).map { $0.buffer })
                    }
                    guard !plan.misses.isEmpty else { return nil }
                    let group = DispatchGroup()
                    group.enter()
                    reads.append((try model.expertPrefetchOperation(plan: plan), group))
                    lookahead.noteRead()
                    return group
                }
                var observedGroup: DispatchGroup?
                let predicted = readPredicted(lookaheadIndices)
                if lookahead.isSettled(layer: L + 1) {
                    let group = try planPrefetch(layer: L + 1, experts: predicted)
                    observedGroup = group
                    lookahead.expect(layer: L + 1, experts: predicted, reads: group)
                }
                if !reads.isEmpty {
                    let queued = reads
                    // Entered now, dispatched after this layer's own fetch:
                    // started together, the two reads split the SSD's
                    // bandwidth, while after it the reads overlap GPU work.
                    lookaheadDispatch = {
                        DispatchQueue.global(qos: .userInitiated).async {
                            for read in queued {
                                try? read.operation()
                                read.group.leave()
                            }
                        }
                    }
                }
                if let observedGroup { try decodeLookaheadObserver?(observedGroup) }
            }
            if lookaheadEncoded, !lookahead.staged, !defersLookahead { try planLookahead() }

            let routedOffsets = model.routedExpertOffsets(layer: L)
            let routedBitWidths = model.routedExpertBitWidths(layer: L)
            let topK = UInt32(cfg.topKExperts)
            let canPlanPhase1HitSplit =
                cfg.topKExperts <= MoE.maxStreamedExperts
            let plannedFetch = canPlanPhase1HitSplit
                ? try model.planRoutedExperts(layer: L, experts: experts)
                : nil
            recordDecodeExpertFetch(layer: L, plan: plannedFetch)
            // Before any of the plan's buffers are bound: adopting swaps the
            // staging buffer into the slot the plan gave the staged expert.
            var adoptedStagedMisses: Set<Int> = []
            if let staged = stagedRead, let plannedFetch, !plannedFetch.misses.isEmpty {
                adoptedStagedMisses = staged.adopt(
                    into: plannedFetch, streamer: try model.routedExpertStreamer(layer: L))
            }
            var phase1HitCB: MTLCommandBuffer?
            var phase1HitSplitArgBuf: MTLBuffer?
            var phase1HitSplitRoutedBufs: [MTLBuffer] = []
            var phase1HitSlots: [UInt32] = []
            var phase1MissSlots: [UInt32] = []

            if let plan = plannedFetch {
                phase1HitSlots.reserveCapacity(cfg.topKExperts - plan.misses.count)
                for slot in 0..<cfg.topKExperts where !plan.misses.contains(slot) {
                    phase1HitSlots.append(UInt32(slot))
                }
                phase1MissSlots = plan.misses.map { UInt32($0) }
            }
            var guessed: [(from: Int, to: Int)] = []
            if let usedGuess, plannedFetch != nil {
                for slot in usedGuess.ready {
                    if let to = experts.firstIndex(of: usedGuess.experts[Int(slot)]) {
                        guessed.append((Int(slot), to))
                    }
                }
                let done = Set(guessed.map { UInt32($0.to) })
                phase1HitSlots.removeAll { done.contains($0) }
                phase1MissSlots.removeAll { done.contains($0) }
            }
            var slotOrder = Array(0..<cfg.topKExperts)
            if !guessed.isEmpty {
                var free = Array(Set(slotOrder).subtracting(guessed.map(\.from))).sorted()
                let places = Dictionary(uniqueKeysWithValues: guessed.map { ($0.to, $0.from) })
                slotOrder = slotOrder.map { places[$0] ?? free.removeFirst() }
                phase1HitSlots = phase1HitSlots.map { UInt32(slotOrder[Int($0)]) }
                phase1MissSlots = phase1MissSlots.map { UInt32(slotOrder[Int($0)]) }
            }
            let routedActs = guessed.isEmpty ? moeActs : guessActs
            func placed(_ buffers: [MTLBuffer]) -> [MTLBuffer] {
                guard !guessed.isEmpty else { return buffers }
                var result = buffers
                for (rank, slot) in slotOrder.enumerated() { result[slot] = buffers[rank] }
                return result
            }
            func encodeRoutedPhase1Full(
                _ cb: MTLCommandBuffer,
                argBuf: MTLBuffer,
                routedBufs: [MTLBuffer]
            ) {
                moe.encodeRoutedPersistentPhase1U16Load(commandBuffer: cb,
                                                        routedArgBuffer: argBuf,
                                                        routedBlobs: routedBufs,
                                                        routedOffsets: routedOffsets,
                                                        x: ffnInput,
                                                        acts: moeActs,
                                                        d: D,
                                                        f: FmoE,
                                                        topK: topK, bitWidths: routedBitWidths)
            }

            func encodeRoutedPhase1Subset(
                _ cb: MTLCommandBuffer,
                argBuf: MTLBuffer,
                routedBufs: [MTLBuffer],
                activeSlots: MTLBuffer,
                activeSlotIndices: [UInt32],
                activeCount: UInt32
            ) {
                moe.encodeRoutedPersistentPhase1SubsetU16Load(
                    commandBuffer: cb,
                    routedArgBuffer: argBuf,
                    routedBlobs: routedBufs,
                    routedOffsets: routedOffsets,
                    x: ffnInput,
                    acts: routedActs,
                    activeSlots: activeSlots,
                    activeSlotIndices: activeSlotIndices,
                    activeCount: activeCount,
                    d: D,
                    f: FmoE,
                    topK: topK, bitWidths: routedBitWidths)
            }

            // Cache-hit work and the shared expert use the same input and
            // can share a submission while the missing experts are read.
            let sharedCB: MTLCommandBuffer? = (sharedProj != nil && earlySharedCB == nil)
                ? ctx.queue.makeCommandBuffer()!
                : nil
            if let plan = plannedFetch,
               !phase1HitSlots.isEmpty,
               !plan.misses.isEmpty {
                let plannedBlobs = try model.routedExpertBuffers(for: plan)
                phase1HitSplitRoutedBufs = placed(plannedBlobs.map { $0.buffer })
                // The router readback above has drained the previous layer,
                // so its argument storage is safe to reuse for both subsets.
                phase1HitSplitArgBuf = moe.makeReusedRoutedArgumentBuffer(
                    routedBlobs: phase1HitSplitRoutedBufs,
                    topK: topK)
                if let argBuf = phase1HitSplitArgBuf {
                    writeActiveSlots(phase1HitSlots, into: moeHitActiveSlots)
                    let cb = sharedCB ?? ctx.queue.makeCommandBuffer()!
                    encodeRoutedPhase1Subset(
                        cb,
                        argBuf: argBuf,
                        routedBufs: phase1HitSplitRoutedBufs,
                        activeSlots: moeHitActiveSlots,
                        activeSlotIndices: phase1HitSlots,
                        activeCount: UInt32(phase1HitSlots.count))
                    if sharedCB == nil { phase1HitCB = cb }
                }
            }

            func encodeSharedBranch(into targetCB: MTLCommandBuffer,
                                    projections sharedProj: LayerSharedExpertProjections) {
                if sharedGateBeforeHalf {
                    let view = sharedProj.scalarGate!
                    int8ScalarGate!.encode(commandBuffer: targetCB,
                        weights: view.buffer, weightsOffset: Int(view.offset),
                        scales: view.buffer, scalesOffset: Int(view.scaleOffset),
                        biases: view.buffer, biasesOffset: Int(view.biasOffset),
                        x: ffnInput, y: sharedScalarGateBuf!, m: 1, n: D)
                }
                try! shared.encode(commandBuffer: targetCB,
                                   x: cfg.ffnSandwichNorms ? denseX : ffnInput,
                                   gate: sharedProj.gate,
                                   up: sharedProj.up,
                                   down: sharedProj.down,
                                   y: h1Buf,
                                   scratchGate: denseScratchGate,
                                   scratchUp: denseScratchUp,
                                   scratchAct: denseScratchAct,
                                   outputGate: sharedGateBeforeHalf ? sharedScalarGateBuf : nil)
                if cfg.ffnSandwichNorms {
                    let postF1 = sharedProj.postF1!
                    rms.encodeBF16W(commandBuffer: targetCB, x: h1Buf,
                                    weight: postF1.buffer,
                                    weightOffset: Int(postF1.offset),
                                    out: h1Buf, d: D, eps: eps)
                } else if cfg.sharedExpertGated && !sharedGateBeforeHalf {
                    // out = sigmoid(shared_expert_gate(moeX)) * shared_mlp(moeX)
                    let gateView = sharedProj.scalarGate!
                    int8ScalarGate!.encode(commandBuffer: targetCB,
                                           weights: gateView.buffer,
                                           weightsOffset: Int(gateView.offset),
                                           scales: gateView.buffer,
                                           scalesOffset: Int(gateView.scaleOffset),
                                           biases: gateView.buffer,
                                           biasesOffset: Int(gateView.biasOffset),
                                           x: ffnInput,
                                           y: sharedScalarGateBuf!,
                                           m: 1, n: D)
                    elementwise!.encodeSigmoidScalarMul(commandBuffer: targetCB,
                                                        y: h1Buf,
                                                        gate: sharedScalarGateBuf!,
                                                        count: cfg.hiddenSize)
                }
            }

            // The shared dense MLP depends only on its normed input, not on
            // the routed experts. Commit it without waiting so its GPU work
            // overlaps the routed-expert pread. The routed CB follows it on
            // the same queue, so the combine sees h1Buf.
            if let sharedCB, let sharedProj {
                encodeSharedBranch(into: sharedCB, projections: sharedProj)
                sharedCB.commit()
                inflightLayerCBs.append(sharedCB)
            }
            if let cb = phase1HitCB {
                cb.commit()
                inflightLayerCBs.append(cb)
            }
            if rdadviseEnabled && rdadvisePolicyMode != .off {
                let requestedMisses = plannedFetch?.misses.count ?? experts.count
                let estimatedAdviceBytes = try model.routedExpertAdviceByteEstimate(
                    layer: L,
                    missCount: requestedMisses)
                if let skipped = shouldSkipRDAdvice(position: position,
                                                    requestedMisses: requestedMisses,
                                                    estimatedBytes: estimatedAdviceBytes,
                                                    canOverlapUsefulGPUWork: true) {
                    recordRDAdvice(skipped, wallNanos: 0)
                } else {
                    let tAdvice = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                    let result: ExpertIOAdviceResult
                    if let plannedFetch, !adoptedStagedMisses.isEmpty {
                        // The adopted miss is already in memory: no advice.
                        var cachePlan = ExpertCachePlan(
                            experts: plannedFetch.experts,
                            assignedSlots: plannedFetch.assignedSlots,
                            misses: plannedFetch.misses.filter { !adoptedStagedMisses.contains($0) },
                            hits: plannedFetch.hits, purpose: plannedFetch.cachePlan.purpose)
                        cachePlan.usesSlots = plannedFetch.cachePlan.usesSlots
                        result = try model.adviseRoutedExperts(
                            plan: RoutedExpertFetchPlan(layer: L, cachePlan: cachePlan))
                    } else if let plannedFetch {
                        result = try model.adviseRoutedExperts(plan: plannedFetch)
                    } else {
                        result = try model.adviseRoutedExperts(layer: L, experts: experts)
                    }
                    let wallNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tAdvice
                    recordRDAdvice(result, wallNanos: wallNanos)
                    updateRDAdvicePolicy(after: result, position: position)
                }
            }

            // Routed-expert pread — overlaps the shared MLP GPU work above.
            let tIoStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let blobs: [TensorView]
            if let plannedFetch, let staged = stagedRead, !adoptedStagedMisses.isEmpty {
                blobs = try await model.fetchRoutedExperts(
                    plan: plannedFetch, skippingMisses: adoptedStagedMisses,
                    beforeAdmitting: { staged.waitForAdopted() })
            } else if let plannedFetch {
                blobs = try await model.fetchRoutedExperts(plan: plannedFetch)
            } else {
                blobs = try await model.fetchRoutedExperts(layer: L, experts: experts)
            }
            fireLookahead()
            // This layer's reads are done, so storage is idle until the next
            // layer's: start the staged read now.
            stagedIssue?()
            stagedIssue = nil
            let layerIo = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIoStart
            totalIoNanos &+= layerIo
            let routedBufs = placed(blobs.map { $0.buffer })
            let tCb2Start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let gTail: (MTLCommandBuffer) -> Void
            if cfg.ffnSandwichNorms {
                let postF2 = try model.postFFN2(layer: L)
                let postF = try model.postFFN(layer: L)
                let layerScalarView = try model.layerScalar(layer: L)
                let scalarPtr = layerScalarView.buffer.contents()
                    .advanced(by: Int(layerScalarView.offset))
                    .assumingMemoryBound(to: UInt16.self)
                let layerScalar = Quantization.bf16ToFloat(scalarPtr[0])
                gTail = { [self] cb in
                    fusedTail.encode(commandBuffer: cb,
                                     h2: h2Buf,
                                     h1: h1Buf,
                                     hidden: hidden,
                                     postFFN2Weight: postF2.buffer,
                                     postFFN2WeightOffset: Int(postF2.offset),
                                     postFFNWeight: postF.buffer,
                                     postFFNWeightOffset: Int(postF.offset),
                                     d: D,
                                     eps: eps,
                                     layerScalar: layerScalar)
                }
            } else if usesHyperConnections {
                // Same shape as the plain tail, but the feed-forward output
                // goes into all four streams through the gate the layer's
                // second hyper-connection produced.
                gTail = { [self] cb in
                    encodeHyperConnectionWrite(cb, branch: h2Buf)
                }
            } else {
                // The phase-2 reduce already folded the shared branch (h1Buf
                // as its residual); the tail is a plain residual add.
                gTail = { [self] cb in
                    if let flintResidual {
                        // The add joins the next norm (layer input or final head).
                        if flintDefersResidualAdd {
                            flintPendingDelta = h2Buf
                        } else {
                            flintResidual.add(cb, delta: h2Buf, mirror: hidden, count: cfg.hiddenSize)
                        }
                    } else {
                        elementwise!.encodeResidualAdd(commandBuffer: cb, hidden: hidden,
                                                       delta: h2Buf, count: cfg.hiddenSize)
                    }
                }
            }
            let routedCB = ctx.queue.makeCommandBuffer()!
            let splitArgBuf = phase1HitSplitArgBuf
            let remaining = splitArgBuf != nil ? phase1MissSlots : phase1HitSlots + phase1MissSlots
            let argBuf = splitArgBuf ?? moe.makeReusedRoutedArgumentBuffer(
                routedBlobs: routedBufs,
                topK: topK)
            if splitArgBuf != nil || !guessed.isEmpty {
                writeActiveSlots(remaining, into: moeMissActiveSlots)
                encodeRoutedPhase1Subset(
                    routedCB,
                    argBuf: argBuf,
                    routedBufs: routedBufs,
                    activeSlots: moeMissActiveSlots,
                    activeSlotIndices: remaining,
                    activeCount: UInt32(remaining.count))
            } else {
                encodeRoutedPhase1Full(routedCB,
                                       argBuf: argBuf,
                                       routedBufs: routedBufs)
            }
            moe.encodeRoutedPersistentPhase2Reduce(commandBuffer: routedCB,
                                                   routedArgBuffer: argBuf,
                                                   routedBlobs: routedBufs,
                                                   routedOffsets: routedOffsets,
                                                   acts: routedActs,
                                                   slotOrder: slotOrder.map { UInt32($0) },
                                                   routingWeights: outWeights,
                                                   residual: (!cfg.ffnSandwichNorms && cfg.hasSharedExpert)
                                                       ? h1Buf : zeroResidual,
                                                   y: h2Buf,
                                                   d: D,
                                                   f: FmoE,
                                                   topK: topK, bitWidths: routedBitWidths)
            gTail(routedCB)
            routedCB.commit()
            if defersLookahead, lookaheadEncoded, let earlySharedCB {
                func finishLookahead() throws {
                    defer { fireLookahead() }
                    waitUntilCompleted(earlySharedCB)
                    try checkCommandBufferError(earlySharedCB)
                    try planLookahead()
                }
                if plansAfterNextCommit {
                    deferredLookahead = finishLookahead
                } else {
                    try finishLookahead()
                }
            }
            precondition(pendingRoutedCommand == nil,
                         "routed command-buffer pipeline drained before queuing the next layer")
            inflightLayerCBs.removeAll(keepingCapacity: true)
            pendingRoutedCommand = PendingRoutedCommand(
                cb: routedCB,
                sharedCB: earlySharedCB ?? sharedCB,
                phase1HitCB: phase1HitCB,
                encodeAndCommitNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb2Start)
            continue
        }
        // Queue the final head directly behind the last layer's routed CB on
        // the same serial queue instead of stalling the CPU before encoding it.
        var trailingRoutedCommand: PendingRoutedCommand?
        defer {
            if let trailing = trailingRoutedCommand {
                try? finishPendingRoutedCommand(trailing, waitIfNeeded: true)
            }
        }
        if let pending = pendingRoutedCommand {
            if emitHead && debugLayerSink == nil {
                trailingRoutedCommand = pending
            } else {
                try finishPendingRoutedCommand(pending, waitIfNeeded: true)
            }
            pendingRoutedCommand = nil
        }

        // The fused head skips the vocab buffer and leaves a greedy token in
        // greedyTokenBuf; the logits path writes the complete vector.
        // A hyper-connection architecture has no `model.norm`: the mixer that
        // collapses its streams is the last thing before the head, and it
        // carries the only normalization left.
        let usesMixer = cfg.hyperConnection.isEnabled
        let fNorm = usesMixer ? nil : model.finalNorm
        let lm    = model.lmHead
        let headInput = usesMixer ? (hcMixed ?? normed) : normed
        let gFinalNorm: (MTLCommandBuffer) -> Void = { cb in
            if usesMixer {
                // `layer: nil` selects the model-level mixer, which has no
                // injection gate and only collapses.
                try? self.encodeHyperConnectionRead(cb, slot: .attention, layer: nil)
            } else if let fNorm {
                if let prism = self.prism {
                    prism.encodeNorm(commandBuffer: cb, weight: fNorm, input: self.hidden,
                                     output: self.normed, width: self.cfg.hiddenSize, rows: 1, eps: eps)
                } else if let flintResidual = self.flintResidual {
                    if let delta = flintPendingDelta {
                        flintResidual.addNorm(cb, delta: delta, mirror: self.hidden,
                                              weight: fNorm.buffer, weightOffset: Int(fNorm.offset),
                                              output: self.normed, count: self.cfg.hiddenSize, eps: eps)
                        flintPendingDelta = nil
                    } else {
                        flintResidual.norm(cb, weight: fNorm.buffer, weightOffset: Int(fNorm.offset),
                                           output: self.normed, count: self.cfg.hiddenSize, eps: eps)
                    }
                } else {
                self.rms.encodeBF16W(commandBuffer: cb, x: self.hidden,
                                     weight: fNorm.buffer, weightOffset: Int(fNorm.offset),
                                     out: self.normed, d: D, eps: eps)
                }
            }
        }
        let gLmHead: (MTLCommandBuffer) throws -> Void = { cb in
            if let prism = self.prism {
                try prism.encode(commandBuffer: cb, model: self.model, weight: lm,
                                 input: headInput, output: logits, columns: self.cfg.hiddenSize,
                                 outputs: self.cfg.vocabSize, rows: 1,
                                 inputStride: self.cfg.hiddenSize, outputStride: self.cfg.vocabSize)
            } else if self.cfg.family == .flint {
                encodeFlintProjection(cb, view: lm, x: headInput, y: logits,
                                      rows: UInt32(self.cfg.vocabSize), columns: D)
            } else {
            self.int4.encode(commandBuffer: cb,
                             weights: lm.buffer, weightsOffset: Int(lm.offset),
                             scales:  lm.buffer, scalesOffset:  Int(lm.scaleOffset),
                             biases:  lm.buffer, biasesOffset:  Int(lm.biasOffset),
                             x: headInput, y: logits,
                             m: UInt32(self.cfg.vocabSize), n: D)
            }
        }
        let gFusionHead: (MTLCommandBuffer) -> Void = { cb in
            // Flint norms its FP32 residual first; the fused kernel then takes
            // the already-normalized row instead of the half mirror.
            let flintNormed: MTLBuffer?
            if self.cfg.family == .flint {
                gFinalNorm(cb)
                flintNormed = self.normed
            } else {
                flintNormed = nil
            }
            self.fusionHead.encodeGreedyDecode(
                commandBuffer: cb,
                hidden: self.hidden,
                normedInput: flintNormed,
                normWeight: fNorm!.buffer, normOffset: Int(fNorm!.offset),
                weights: lm.buffer, weightsOffset: Int(lm.offset),
                scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                outToken: self.greedyTokenBuf,
                d: D, vocab: UInt32(self.cfg.vocabSize),
                rmsEps: eps)
        }
        if let sink = debugLayerSink {
            try drainForDebug()
            sink(cfg.numLayers)
        }
        // A dense token carries its layers on `firstLayerCommandBuffer`; the
        // head joins them so the token costs exactly one commit and one wait.
        let pendingTokenCommandBuffer = firstLayerCommandBuffer
        firstLayerCommandBuffer = nil
        if emitHead {
            let useFusedHeadForThisToken = useFusedGreedyHead && outputMode == .greedyIfAvailable
            let tHead = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            if !useFusedHeadForThisToken { flintFiniteLogits?.prepare() }
            let head: (MTLCommandBuffer) throws -> Void = { cb in
                if useFusedHeadForThisToken {
                    if self.prism != nil || usesMixer {
                        // Prism's head is a rotated Q2 projection; take the GPU argmax of its logits.
                        // A hyper-connection model has no final norm to fold, so it does the same.
                        gFinalNorm(cb)
                        try gLmHead(cb)
                        self.greedyArgmax.encode(commandBuffer: cb, values: logits,
                                                 count: self.cfg.vocabSize, output: self.greedyTokenBuf)
                    } else {
                        gFusionHead(cb)
                    }
                } else { gFinalNorm(cb); try gLmHead(cb) }
                // The fused head never writes logits, so there is nothing to check.
                if !useFusedHeadForThisToken {
                    try self.flintFiniteLogits?.encode(commandBuffer: cb, logits: logits, count: self.cfg.vocabSize)
                }
            }
            if let cb = pendingTokenCommandBuffer {
                encodeMTPTap(cb, source: hidden, firstPosition: position, rows: 1)
                try head(cb)
                if let epilogue {
                    SharedComputeEncoding.close(cb)
                    epilogue(cb)
                }
                cb.commit()
                waitUntilCompleted(cb)
                try checkCommandBufferError(cb)
                totalGPULayerNanos &+= UInt64(max(0, (cb.gpuEndTime - cb.gpuStartTime) * 1e9))
                totalGPULayerCommandBuffers &+= 1
            } else {
                try runSync { cb in
                    self.encodeMTPTap(cb, source: self.hidden, firstPosition: position, rows: 1)
                    try head(cb)
                    epilogue?(cb)
                }
            }
            if let trailing = trailingRoutedCommand {
                try finishPendingRoutedCommand(trailing, waitIfNeeded: false)
                trailingRoutedCommand = nil
            }
            if !useFusedHeadForThisToken { try flintFiniteLogits?.validate() }
            if useFusedHeadForThisToken {
                totalHeadFusedNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tHead
                lastGreedyToken = greedyTokenBuf.contents().load(as: UInt32.self)
            } else {
                totalHeadNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tHead
            }
        } else if let cb = pendingTokenCommandBuffer {
            cb.commit()
            waitUntilCompleted(cb)
            try checkCommandBufferError(cb)
            totalGPULayerNanos &+= UInt64(max(0, (cb.gpuEndTime - cb.gpuStartTime) * 1e9))
            totalGPULayerCommandBuffers &+= 1
        }

        if emitHead { GPUOpProfiler.shared?.endStep(kind: "decode") }
        kv?.advance()
    }

    /// Dense Gemma 4 tail, including the per-layer embedding mapping:
    /// post-attention sandwich, dense gated MLP, PLE residual, layer scale.
    private func encodeDenseGemmaLayerDecode(
        _ cb: MTLCommandBuffer,
        layer: Int,
        postAttention: TensorView,
        projections: LayerSharedExpertProjections,
        d: UInt32,
        eps: Float,
        nextInputNorm: TensorView? = nil
    ) throws -> Bool {
        guard let elementwise else {
            preconditionFailure("dense Gemma layer requires elementwise kernels")
        }
        let preFFN = try model.preFFN(layer: layer)
        // Post-attention norm, residual add and pre-FFN norm in one dispatch
        // when the fused kernel is available, else the three kernels.
        if !rms.encodeResidualAddFused(commandBuffer: cb, x: oOut,
                                       firstNorm: (postAttention.buffer, Int(postAttention.offset)),
                                       hidden: hidden,
                                       secondNorm: (preFFN.buffer, Int(preFFN.offset)),
                                       out: denseX, d: d, eps: eps) {
        rms.encodeBF16W(commandBuffer: cb,
                        x: oOut,
                        weight: postAttention.buffer,
                        weightOffset: Int(postAttention.offset),
                        out: h1Buf, d: d, eps: eps)
        elementwise.encodeResidualAdd(commandBuffer: cb,
                                      hidden: hidden, delta: h1Buf,
                                      count: cfg.hiddenSize)
        rms.encodeBF16W(commandBuffer: cb,
                        x: hidden,
                        weight: preFFN.buffer,
                        weightOffset: Int(preFFN.offset),
                        out: denseX, d: d, eps: eps)
        }
        try shared.encode(commandBuffer: cb,
                          x: denseX,
                          gate: projections.gate,
                          up: projections.up,
                          down: projections.down,
                          y: h1Buf,
                          scratchGate: denseScratchGate,
                          scratchUp: denseScratchUp,
                          scratchAct: denseScratchAct)
        let postFFN = projections.postF1!
        let layerScalar = try model.layerScalar(layer: layer)
        let scalarBits = layerScalar.buffer.contents()
            .advanced(by: Int(layerScalar.offset))
            .assumingMemoryBound(to: UInt16.self)[0]
        let layerScale = Quantization.bf16ToFloat(scalarBits)
        let next = nextInputNorm.map { ($0.buffer, Int($0.offset)) }
        if !cfg.hasPerLayerInputs,
           rms.encodeResidualAddFused(commandBuffer: cb, x: h1Buf,
                                      firstNorm: (postFFN.buffer, Int(postFFN.offset)),
                                      hidden: hidden, scale: .afterAdd(layerScale),
                                      secondNorm: next, out: next == nil ? nil : normed,
                                      d: d, eps: eps) {
            // The post-FFN norm, residual add, layer scale and, when given,
            // the next layer's input norm.
            return next != nil
        }
        // With per-layer inputs the residual feeds the PLE gate before the
        // layer scale, so only the norm and the add fuse here.
        if !cfg.hasPerLayerInputs
            || !rms.encodeResidualAddFused(commandBuffer: cb, x: h1Buf,
                                           firstNorm: (postFFN.buffer, Int(postFFN.offset)),
                                           hidden: hidden, secondNorm: nil, out: nil,
                                           d: d, eps: eps) {
        rms.encodeBF16W(commandBuffer: cb,
                        x: h1Buf,
                        weight: postFFN.buffer,
                        weightOffset: Int(postFFN.offset),
                        out: h1Buf, d: d, eps: eps)
        elementwise.encodeResidualAdd(commandBuffer: cb,
                                      hidden: hidden, delta: h1Buf,
                                      count: cfg.hiddenSize)
        }

        guard cfg.hasPerLayerInputs else {
            elementwise.encodeScale(commandBuffer: cb, values: hidden,
                                    count: cfg.hiddenSize, scale: layerScale)
            return false
        }
        guard let perLayerEmbeddingKernel,
              let pleIdentity, let pleContext, let pleLayer, let pleGate else {
            preconditionFailure("PLE architecture requires PLE kernels and scratch")
        }

        let plan = PerLayerEmbeddingPlan(config: cfg)
        let pleNorm = model.perLayerProjectionNorm
        perLayerEmbeddingKernel.encodePrepareLayer(
            commandBuffer: cb,
            identity: pleIdentity,
            context: pleContext,
            normWeight: pleNorm.buffer,
            normWeightOffset: Int(pleNorm.offset),
            out: pleLayer,
            rows: 1,
            packedWidth: plan.packedWidth,
            pleWidth: plan.perLayerHiddenSize,
            layer: layer,
            contextScale: plan.contextProjectionScale,
            combinedScale: plan.combinedScale,
            eps: eps)
        let inputGate = try model.perLayerInputGate(layer: layer)
        int4.encode(commandBuffer: cb,
                    weights: inputGate.buffer, weightsOffset: Int(inputGate.offset),
                    scales: inputGate.buffer, scalesOffset: Int(inputGate.scaleOffset),
                    biases: inputGate.buffer, biasesOffset: Int(inputGate.biasOffset),
                    x: hidden, y: pleGate,
                    m: UInt32(plan.perLayerHiddenSize), n: d)
        elementwise.encodeGELUMul(commandBuffer: cb,
                                  gate: pleGate, value: pleLayer, out: pleGate,
                                  count: plan.perLayerHiddenSize)
        let projection = try model.perLayerProjection(layer: layer)
        int4.encode(commandBuffer: cb,
                    weights: projection.buffer, weightsOffset: Int(projection.offset),
                    scales: projection.buffer, scalesOffset: Int(projection.scaleOffset),
                    biases: projection.buffer, biasesOffset: Int(projection.biasOffset),
                    x: pleGate, y: h2Buf,
                    m: d, n: UInt32(plan.perLayerHiddenSize))
        let postPLE = try model.postPerLayerInputNorm(layer: layer)
        if rms.encodeResidualAddFused(commandBuffer: cb, x: h2Buf,
                                      firstNorm: (postPLE.buffer, Int(postPLE.offset)),
                                      hidden: hidden, scale: .withAdd(layerScale),
                                      secondNorm: next, out: next == nil ? nil : normed,
                                      d: d, eps: eps) {
            return next != nil
        }
        rms.encodeBF16W(commandBuffer: cb,
                        x: h2Buf,
                        weight: postPLE.buffer,
                        weightOffset: Int(postPLE.offset),
                        out: h2Buf, d: d, eps: eps)
        elementwise.encodeResidualAddScale(
            commandBuffer: cb,
            hidden: hidden,
            delta: h2Buf,
            count: cfg.hiddenSize,
            scale: layerScale)
        return false
    }

    /// Gated-DeltaNet linear attention (layer mask 2), one decode step.
    /// Reads `normed`, updates the layer's recurrent state + conv tail in
    /// place, and leaves the attention-branch output in `oOut`.
    /// Encode the n-gram per-layer embedding for one token and add it to the
    /// residual streams.
    ///
    ///     embedding = table[hash(recent tokens)]        // read on the host
    ///     keys      = norm_key(key_proj(embedding))
    ///     values    = value_proj(embedding)
    ///     query     = norm_query(hidden)
    ///     gated     = sigmoid(signedSqrt(keys·query / sqrt(D))) * values
    ///     hidden   += gated + silu(conv(norm_conv(gated)))
    ///
    /// The rows are resolved and read on the host: sixteen rows of a hundred
    /// bytes, scattered by a hash across 320 million, is a latency problem
    /// rather than a bandwidth one.
    /// One token's n-gram per-layer embedding, folded into `residual` at
    /// `residualOffset`.
    ///
    /// The chunk path drives this per token rather than batching it: only the
    /// dilated convolution is sequential across tokens, the layer carrying it
    /// is one of forty-eight, and its projections are small — so a loop costs
    /// little and avoids a second, differently-shaped implementation of the
    /// history window.
    /// Starts reading `tokens`' n-gram rows on a background queue and
    /// advances the n-gram context past them. The rows depend only on the
    /// tokens, so their scattered SSD reads overlap the layers before the
    /// n-gram layer instead of stalling its encode. Callers wait before
    /// returning, so at most one read uses the table at a time.
    private func startNgramGather<C: Collection>(tokens: C) -> NgramGather?
        where C.Element == Int32 {
        guard cfg.ngramEmbedding.isEnabled, let rowIndex = ngramRows,
              let table = ngramTable, !tokens.isEmpty else { return nil }
        let (rows, nextContext) = rowIndex.rows(for: Array(tokens), context: ngramContext)
        ngramContext = nextContext
        let gather = NgramGather()
        nonisolated(unsafe) let reader = table
        ngramQueue.async {
            gather.finish { try reader.embedding(rows: rows) }
        }
        return gather
    }

    private func encodeNgramPLE(_ cb: MTLCommandBuffer,
                                layer L: Int,
                                gathered: ArraySlice<Float16>,
                                residual: MTLBuffer? = nil,
                                residualOffset: Int = 0,
                                embeddingStaging: MTLBuffer? = nil,
                                embeddingRow: Int = 0) throws {
        guard let ple = ngramPLE,
              let embedding = embeddingStaging ?? pleEmbedding, let keys = pleKeys,
              let values = pleValues, let queries = pleQueries,
              let gated = pleGated, let normedConv = pleNormed,
              let convOut = pleConvOut, let history = pleConvHistory else {
            preconditionFailure("n-gram encode without its scratch")
        }
        let ngram = cfg.ngramEmbedding
        let streams = cfg.hyperConnection.streamCount
        let width = UInt32(cfg.hiddenSize)
        let stacked = UInt32(streams * cfg.hiddenSize)

        guard gathered.count == ngram.embedDim else {
            throw ModelError.indexCorrupt(detail:
                "n-gram lookup produced \(gathered.count) values, expected "
                    + "\(ngram.embedDim)")
        }
        let embeddingOffset = embeddingRow * ngram.embedDim
        // A chunk stages one row per token, and an image span is a chunk of
        // its own pooled length rather than `maxChunkTokens`. Sizing this from
        // a constant wrote past the buffer and took the decode service down
        // with a bus error on the first photo large enough to matter.
        let capacity = embedding.length / MemoryLayout<Float16>.stride
        guard embeddingOffset + gathered.count <= capacity else {
            throw PrefillError.chunkedUnsupported(
                "n-gram staging holds \(capacity / max(ngram.embedDim, 1)) rows, "
                    + "needed row \(embeddingRow)")
        }
        embedding.contents().withMemoryRebound(
            to: Float16.self,
            capacity: capacity
        ) { destination in
            for (index, value) in gathered.enumerated() {
                destination[embeddingOffset + index] = value
            }
        }
        let embeddingByteOffset = embeddingOffset * MemoryLayout<Float16>.stride

        let keyProjection = try model.ngramKeyProjection(layer: L)
        int4.encode(commandBuffer: cb,
                    weights: keyProjection.buffer,
                    weightsOffset: Int(keyProjection.offset),
                    scales: keyProjection.buffer,
                    scalesOffset: Int(keyProjection.scaleOffset),
                    biases: keyProjection.buffer,
                    biasesOffset: Int(keyProjection.biasOffset),
                    x: embedding, xOffset: embeddingByteOffset, y: keys,
                    m: stacked, n: UInt32(ngram.embedDim))
        let keyNorm = try model.ngramKeyNorm(layer: L)
        rms.encodeBF16WGroupedCentered(
            commandBuffer: cb, x: keys,
            weight: keyNorm.buffer, weightOffset: Int(keyNorm.offset),
            out: keys, d: width, groups: streams, eps: 1e-6)

        let valueProjection = try model.ngramValueProjection(layer: L)
        int4.encode(commandBuffer: cb,
                    weights: valueProjection.buffer,
                    weightsOffset: Int(valueProjection.offset),
                    scales: valueProjection.buffer,
                    scalesOffset: Int(valueProjection.scaleOffset),
                    biases: valueProjection.buffer,
                    biasesOffset: Int(valueProjection.biasOffset),
                    x: embedding, xOffset: embeddingByteOffset, y: values,
                    m: width, n: UInt32(ngram.embedDim))

        let target = residual ?? hidden
        let queryNorm = try model.ngramQueryNorm(layer: L)
        rms.encodeBF16WGroupedCentered(
            commandBuffer: cb, x: target, xOffset: residualOffset,
            weight: queryNorm.buffer, weightOffset: Int(queryNorm.offset),
            out: queries, d: width, groups: streams, eps: 1e-6)

        ple.encodeGateValues(commandBuffer: cb, keys: keys, queries: queries,
                             values: values, out: gated,
                             hiddenSize: cfg.hiddenSize, streamCount: streams)

        let convNorm = try model.ngramConvNorm(layer: L)
        rms.encodeBF16WGroupedCentered(
            commandBuffer: cb, x: gated,
            weight: convNorm.buffer, weightOffset: Int(convNorm.offset),
            out: normedConv, d: width, groups: streams, eps: 1e-6)

        // The convolution is dilated by the n-gram size, so its taps read
        // every `ngramSize`-th row of the history.
        let historyRows = (ngram.convKernelSize - 1) * ngram.ngramSize + 1
        ple.encodeHistoryPush(commandBuffer: cb, history: history,
                              row: normedConv,
                              width: Int(stacked), length: historyRows)
        let convWeight = try model.ngramConv1D(layer: L)
        ple.encodeDepthwiseConv(commandBuffer: cb, history: history,
                                weight: convWeight.buffer,
                                weightOffset: Int(convWeight.offset),
                                out: convOut,
                                width: Int(stacked),
                                taps: ngram.convKernelSize,
                                dilation: ngram.ngramSize)

        elementwise!.encodeResidualAdd(commandBuffer: cb,
                                       hidden: target, hiddenOffset: residualOffset,
                                       delta: gated, count: Int(stacked))
        elementwise!.encodeResidualAdd(commandBuffer: cb,
                                       hidden: target, hiddenOffset: residualOffset,
                                       delta: convOut, count: Int(stacked))
    }

    /// Encode a hyper-connection's read side, leaving the block's input in
    /// `hcMixed` and the per-stream injection gate in `hcInject`.
    ///
    ///     normed = hc_norm(hidden)                 // grouped, centered
    ///     mixed  = mean_s sigmoid(W_up @ silu(W_down @ normed / S)) * normed
    ///     inject = W_inject @ normed               // gated in encodeInject
    ///
    /// `hidden` itself is untouched: the residual that survives the block is
    /// the unnormalized stream, and `normed` only feeds the mix and the gate.
    private func encodeHyperConnectionRead(
        _ cb: MTLCommandBuffer,
        slot: Model.HyperConnectionSlot,
        layer L: Int?,
        injectBranch: MTLBuffer? = nil
    ) throws {
        guard let hc = hyperConnection,
              let mixed = hcMixed, let lowRank = hcLowRank,
              let mixUp = hcMixUp else {
            preconditionFailure("hyper-connection encode without its scratch")
        }
        let config = cfg.hyperConnection
        let streams = config.streamCount
        let width = UInt32(cfg.hiddenSize)
        let stacked = UInt32(streams * cfg.hiddenSize)

        let norm = try model.hyperConnectionNorm(slot: slot, layer: L)
        if let injectBranch, let inject = hcInject {
            hc.encodeInjectAndGroupedNorm(
                commandBuffer: cb,
                hyper: hidden,
                branch: injectBranch,
                injectionRaw: inject,
                weight: norm.buffer, weightOffset: Int(norm.offset),
                out: normed,
                hiddenSize: cfg.hiddenSize, streamCount: streams, eps: 1e-6)
        } else {
            rms.encodeBF16WGroupedCentered(
                commandBuffer: cb,
                x: hidden,
                weight: norm.buffer, weightOffset: Int(norm.offset),
                out: normed,
                d: width, groups: streams, eps: 1e-6)
        }

        // The down and injection projections share one split-K pass that
        // also applies the SiLU; see `hc_down_inject_splitk`.
        let fused = hcFusedRead ? hcInject : nil
        if let inject = fused {
            let down = try model.hyperConnectionMixDown(slot: slot, layer: L)
            let gate = try L.map { try model.hyperConnectionInject(slot: slot, layer: $0) }
            hc.encodeDownInject(commandBuffer: cb, down: down, inject: gate,
                                normed: normed, lowRank: lowRank, injectOut: inject,
                                lowRankCount: config.lowRank, stackedWidth: Int(stacked),
                                streamCount: streams)
        } else {
            let down = try model.hyperConnectionMixDown(slot: slot, layer: L)
            int4.encode(commandBuffer: cb,
                        weights: down.buffer, weightsOffset: Int(down.offset),
                        scales: down.buffer, scalesOffset: Int(down.scaleOffset),
                        biases: down.buffer, biasesOffset: Int(down.biasOffset),
                        x: normed, y: lowRank,
                        m: UInt32(config.lowRank), n: stacked, splitK: true)
            hc.encodeLowRankSilu(commandBuffer: cb,
                                 x: lowRank, out: lowRank,
                                 count: config.lowRank,
                                 streamCount: streams)
        }

        let up = try model.hyperConnectionMixUp(slot: slot, layer: L)
        int4.encode(commandBuffer: cb,
                    weights: up.buffer, weightsOffset: Int(up.offset),
                    scales: up.buffer, scalesOffset: Int(up.scaleOffset),
                    biases: up.buffer, biasesOffset: Int(up.biasOffset),
                    x: lowRank, y: mixUp,
                    m: stacked, n: UInt32(config.lowRank))
        hc.encodeCombine(commandBuffer: cb,
                         up: mixUp, normed: normed, mixed: mixed,
                         hiddenSize: cfg.hiddenSize, streamCount: streams)

        // The model-level mixer only collapses; it has no injection gate.
        guard fused == nil, let L, let inject = hcInject else { return }
        let gate = try model.hyperConnectionInject(slot: slot, layer: L)
        int4.encode(commandBuffer: cb,
                    weights: gate.buffer, weightsOffset: Int(gate.offset),
                    scales: gate.buffer, scalesOffset: Int(gate.scaleOffset),
                    biases: gate.buffer, biasesOffset: Int(gate.biasOffset),
                    x: normed, y: inject,
                    m: UInt32(streams), n: stacked, splitK: true)
    }

    /// Accumulate a block's output into every residual stream through the gate
    /// `encodeHyperConnectionRead` left in `hcInject`.
    private func encodeHyperConnectionWrite(_ cb: MTLCommandBuffer,
                                            branch: MTLBuffer,
                                            branchOffset: Int = 0) {
        guard let hc = hyperConnection, let inject = hcInject else {
            preconditionFailure("hyper-connection write without its scratch")
        }
        hc.encodeInject(commandBuffer: cb,
                        hyper: hidden,
                        branch: branch, branchOffset: branchOffset,
                        injectionRaw: inject,
                        hiddenSize: cfg.hiddenSize,
                        streamCount: cfg.hyperConnection.streamCount)
    }

    private func encodeLinearAttentionDecode(_ cb: MTLCommandBuffer, layer L: Int) throws {
        guard let gdn, let gdnState, let gdnQKVRaw, let gdnConvOut,
              let gdnZ, let gdnA, let gdnB, let gdnY, let gdnOut else {
            preconditionFailure("linear-attention layer without GDN kernels")
        }
        let la = cfg.linearAttention
        let D = UInt32(cfg.hiddenSize)
        let qkvW = try model.linearInProjQKV(layer: L)
        let zW = try model.linearInProjZ(layer: L)
        let aW = try model.linearInProjA(layer: L)
        let bW = try model.linearInProjB(layer: L)
        let outW = try model.linearOutProj(layer: L)
        let convW = try model.linearConv1d(layer: L)
        let aLog = try model.linearALog(layer: L)
        let dtBias = try model.linearDtBias(layer: L)
        let gatedNormW = try model.linearNorm(layer: L)

        if let prism, let prismGDN {
            if prism.supportsDual(columns: cfg.hiddenSize, outputsA: la.qkvDim) {
                try prism.encodeDual(commandBuffer: cb, model: model, weightA: qkvW, weightB: zW,
                                     input: blockInput, outputA: gdnQKVRaw, outputB: gdnZ,
                                     columns: cfg.hiddenSize, outputsA: la.qkvDim, outputsB: la.valueDim)
            } else {
                try prism.encode(commandBuffer: cb, model: model, weight: qkvW,
                                 input: blockInput, output: gdnQKVRaw, columns: cfg.hiddenSize,
                                 outputs: la.qkvDim, rows: 1, inputStride: cfg.hiddenSize, outputStride: la.qkvDim)
                try prism.encode(commandBuffer: cb, model: model, weight: zW,
                                 input: blockInput, output: gdnZ, columns: cfg.hiddenSize,
                                 outputs: la.valueDim, rows: 1, inputStride: cfg.hiddenSize, outputStride: la.valueDim)
            }
            prism.encodeFloatDual(commandBuffer: cb, weightA: aW, weightB: bW, input: blockInput,
                                  outputA: gdnA, outputB: gdnB, columns: cfg.hiddenSize, outputs: la.numVHeads)
            prismGDN.encodeConv(commandBuffer: cb, tail: gdnState.convTailBuffer(layer: L),
                                qkv: gdnQKVRaw, weight: convW, output: gdnConvOut)
            gdn.encodeQKNorm(commandBuffer: cb, convOut: gdnConvOut)
            prismGDN.encodeDelta(commandBuffer: cb, convOut: gdnConvOut, a: gdnA, b: gdnB,
                                 aLog: aLog, dtBias: dtBias, state: gdnState.stateBuffer(layer: L), output: gdnY)
            prismGDN.encodeGatedNorm(commandBuffer: cb, y: gdnY, z: gdnZ, weight: gatedNormW, output: gdnOut)
            try prism.encode(commandBuffer: cb, model: model, weight: outW,
                             input: gdnOut, output: oOut, columns: la.valueDim,
                             outputs: cfg.hiddenSize, rows: 1, inputStride: la.valueDim, outputStride: cfg.hiddenSize)
            return
        }

        // One dispatch over the concatenated qkv/z/a/b row space instead of four
        // separate GEMVs (a and b were 4 threadgroups each).
        try gdn.encodeInputProjections(commandBuffer: cb,
                                   x: blockInput,
                                   qkv: qkvW, qkvOut: gdnQKVRaw,
                                   z: zW, zOut: gdnZ,
                                   a: aW, aOut: gdnA,
                                   b: bW, bOut: gdnB,
                                   hiddenSize: cfg.hiddenSize)

        gdn.encodeConvDecode(commandBuffer: cb,
                             tail: gdnState.convTailBuffer(layer: L),
                             qkv: gdnQKVRaw,
                             convWeight: convW.buffer,
                             convWeightOffset: Int(convW.offset),
                             out: gdnConvOut)
        gdn.encodeQKNorm(commandBuffer: cb, convOut: gdnConvOut)
        gdn.encodeDeltaAndGatedNormDecode(commandBuffer: cb,
                                          convOut: gdnConvOut,
                                          aProj: gdnA,
                                          bProj: gdnB,
                                          aLog: aLog.buffer, aLogOffset: Int(aLog.offset),
                                          dtBias: dtBias.buffer, dtBiasOffset: Int(dtBias.offset),
                                          state: gdnState.stateBuffer(layer: L),
                                          yScratch: gdnY,
                                          z: gdnZ,
                                          normWeight: gatedNormW.buffer,
                                          normWeightOffset: Int(gatedNormW.offset),
                                          out: gdnOut)
        int4.encode(commandBuffer: cb,
                    weights: outW.buffer, weightsOffset: Int(outW.offset),
                    scales: outW.buffer, scalesOffset: Int(outW.scaleOffset),
                    biases: outW.buffer, biasesOffset: Int(outW.biasOffset),
                    x: gdnOut, y: oOut, m: D, n: UInt32(la.valueDim))
    }

    /// Qwen full attention (attn_output_gate), one decode step: packed
    /// [query ; gate] q_proj split per head, weighted per-head q/k norms
    /// (no V norm), NeoX sub-dim RoPE, full attention with the configured
    /// scale, sigmoid output gate, then o_proj into `oOut`.
    /// Per-head Q/K RMSNorm, in whichever form the architecture stores its
    /// weights. Qwen3.6 centres them at one and scales by `w`; Qwen4-Exp
    /// centres them at zero and scales by `1 + w`, so the same tensor name
    /// means different arithmetic and using the wrong one leaves Q and K
    /// scaled by roughly zero.
    private func encodeHeadNorm(_ cb: MTLCommandBuffer,
                                x: MTLBuffer, xOffset: Int = 0,
                                weight: MTLBuffer, weightOffset: Int = 0,
                                out: MTLBuffer, outOffset: Int = 0,
                                headDim: UInt32, numHeads: Int,
                                eps: Float) {
        if cfg.normWeightsCenteredAtZero {
            rms.encodeBF16WPerHeadCentered(
                commandBuffer: cb, x: x, xOffset: xOffset,
                weight: weight, weightOffset: weightOffset,
                out: out, outOffset: outOffset,
                headDim: headDim, numHeads: numHeads, eps: eps)
        } else {
            rms.encodeBF16WPerHead(
                commandBuffer: cb, x: x, xOffset: xOffset,
                weight: weight, weightOffset: weightOffset,
                out: out, outOffset: outOffset,
                headDim: headDim, numHeads: numHeads, eps: eps)
        }
    }

    private func encodeGatedFullAttentionDecode(_ cb: MTLCommandBuffer,
                                                layer L: Int,
                                                position: Int,
                                                seqLen: UInt32) throws {
        guard let elementwise, let rope, let qPackedScratch, let attnGateScratch else {
            preconditionFailure("attn_output_gate layer without gate kernels")
        }
        guard let kv else {
            preconditionFailure("FP16 attention requires an FP16 KV cache")
        }
        let D = UInt32(cfg.hiddenSize)
        let eps: Float = 1e-6
        let headDim = cfg.fullHeadDim
        let numKV = cfg.numFullKVHeads
        let qDim = UInt32(cfg.numHeads * headDim)
        let kvDim = UInt32(numKV * headDim)
        let kSlot = kv.kSlot(layer: L, position: position)
        let vSlot = kv.vSlot(layer: L, position: position)
        let q = try model.qProj(layer: L)
        let k = try model.kProj(layer: L)
        let v = try model.vProj(layer: L)
        let o = try model.oProj(layer: L)
        let qNormW = try model.qNorm(layer: L)
        let kNormW = try model.kNorm(layer: L)
        let rotaryDim = UInt32(Double(headDim) * cfg.partialRotaryFactor)

        if let prism {
            for (weight, output, offset, count) in [
                (q, qPackedScratch, 0, Int(2 * qDim)),
                (k, kSlot.buffer, kSlot.offset, Int(kvDim)),
                (v, vSlot.buffer, vSlot.offset, Int(kvDim)),
            ] {
                try prism.encode(commandBuffer: cb, model: model, weight: weight,
                                 input: blockInput, output: output, columns: cfg.hiddenSize,
                                 outputs: count, rows: 1, outputOffset: offset,
                                 inputStride: cfg.hiddenSize, outputStride: count)
            }
        } else {
        fusedQKVGEMV.encode(commandBuffer: cb,
                            qWeights: q.buffer, qWeightsOffset: Int(q.offset),
                            qScales: q.buffer, qScalesOffset: Int(q.scaleOffset),
                            qBiases: q.buffer, qBiasesOffset: Int(q.biasOffset),
                            kWeights: k.buffer, kWeightsOffset: Int(k.offset),
                            kScales: k.buffer, kScalesOffset: Int(k.scaleOffset),
                            kBiases: k.buffer, kBiasesOffset: Int(k.biasOffset),
                            vWeights: v.buffer, vWeightsOffset: Int(v.offset),
                            vScales: v.buffer, vScalesOffset: Int(v.scaleOffset),
                            vBiases: v.buffer, vBiasesOffset: Int(v.biasOffset),
                            // With hyper-connections the block reads the
                            // stream mixture, not `normed` — which here holds
                            // all four normalized streams stacked, so a GEMV
                            // over the first D values would silently read
                            // stream 0 alone.
                            x: blockInput,
                            qOut: qPackedScratch,
                            kOut: kSlot.buffer, kOutOffset: kSlot.offset,
                            vOut: vSlot.buffer, vOutOffset: vSlot.offset,
                            qRows: 2 * qDim,
                            kvRows: kvDim,
                            n: D)
        }
        elementwise.encodeSplitQGate(commandBuffer: cb,
                                     packed: qPackedScratch,
                                     q: qScratch,
                                     gate: attnGateScratch,
                                     heads: cfg.numHeads,
                                     dim: headDim)
        if let prism {
            prism.encodeNorm(commandBuffer: cb, weight: qNormW, input: qScratch, output: qScratch,
                             width: headDim, rows: cfg.numHeads, eps: eps)
            prism.encodeNorm(commandBuffer: cb, weight: kNormW, input: kSlot.buffer, output: kSlot.buffer,
                             width: headDim, rows: numKV, eps: eps,
                             inputOffset: kSlot.offset, outputOffset: kSlot.offset)
        } else {
        encodeHeadNorm(cb,
                               x: qScratch,
                               weight: qNormW.buffer,
                               weightOffset: Int(qNormW.offset),
                               out: qScratch,
                               headDim: UInt32(headDim),
                               numHeads: cfg.numHeads,
                               eps: eps)
        encodeHeadNorm(cb,
                               x: kSlot.buffer, xOffset: kSlot.offset,
                               weight: kNormW.buffer,
                               weightOffset: Int(kNormW.offset),
                               out: kSlot.buffer, outOffset: kSlot.offset,
                               headDim: UInt32(headDim),
                               numHeads: numKV,
                               eps: eps)
        }
        let ropePosition = position + Int(qwenMultimodalRopeDelta)
        precondition(ropePosition >= 0, "Qwen multimodal RoPE position must be nonnegative")
        rope.encodeNeoxSubdim(commandBuffer: cb,
                              data: qScratch,
                              position: UInt32(ropePosition),
                              headDim: UInt32(headDim),
                              numHeads: UInt32(cfg.numHeads),
                              rotaryDim: rotaryDim,
                              theta: Float(cfg.fullRopeTheta))
        rope.encodeNeoxSubdim(commandBuffer: cb,
                              data: kSlot.buffer,
                              dataOffset: kSlot.offset,
                              position: UInt32(ropePosition),
                              headDim: UInt32(headDim),
                              numHeads: UInt32(numKV),
                              rotaryDim: rotaryDim,
                              theta: Float(cfg.fullRopeTheta))
        if let qsa = qwenSparseAttention {
            let weights = try model.resident(name:
                "language_model.model.layers.\(L).self_attn.indexer.index_qk_proj.weight")
            let projected = try qsa.projectionBuffer(tokens: 1)
            int4.encode(commandBuffer: cb,
                weights: weights.buffer, weightsOffset: Int(weights.offset),
                scales: weights.buffer, scalesOffset: Int(weights.scaleOffset),
                biases: weights.buffer, biasesOffset: Int(weights.biasOffset),
                x: blockInput, y: projected,
                m: UInt32(cfg.attentionIndexer.projectionRows), n: D)
            try qsa.encode(commandBuffer: cb, model: model, layer: L,
                projected: projected, start: position, tokens: 1,
                positions: nil, ropeDelta: qwenMultimodalRopeDelta,
                q: qScratch, k: kSlot.buffer, v: vSlot.buffer, out: attnOut)
        }
        if qwenSparseAttention?.usesSparseAttention(endPosition: position + 1) != true {
        attention.encodeFull(commandBuffer: cb,
                             q: qScratch,
                             k: kSlot.buffer, kOffset: 0,
                             v: vSlot.buffer, vOffset: 0,
                             out: attnOut,
                             headDim: UInt32(headDim),
                             numQHeads: UInt32(cfg.numHeads),
                             numKVHeads: UInt32(numKV),
                             seqLen: seqLen,
                             scale: Float(cfg.attentionScale))
        }
        elementwise.encodeSigmoidGateMul(commandBuffer: cb,
                                         out: attnOut,
                                         gate: attnGateScratch,
                                         count: Int(qDim))
        if let prism {
            try prism.encode(commandBuffer: cb, model: model, weight: o,
                             input: attnOut, output: oOut, columns: Int(qDim), outputs: cfg.hiddenSize,
                             rows: 1, inputStride: Int(qDim), outputStride: cfg.hiddenSize)
        } else {
        int4.encode(commandBuffer: cb,
                    weights: o.buffer, weightsOffset: Int(o.offset),
                    scales: o.buffer, scalesOffset: Int(o.scaleOffset),
                    biases: o.buffer, biasesOffset: Int(o.biasOffset),
                    x: attnOut, y: oOut, m: D, n: qDim)
        }
    }

    private func runSync(_ body: (MTLCommandBuffer) throws -> Void) throws {
        let cb = ctx.queue.makeCommandBuffer()!
        try body(cb)
        cb.commit()
        try waitForCompletion(cb)
        totalGPUHeadNanos &+= UInt64(max(0, (cb.gpuEndTime - cb.gpuStartTime) * 1e9))
    }

    private nonisolated func waitForCompletion(_ cb: MTLCommandBuffer) throws {
        let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        waitUntilCompleted(cb)
        prefillClock.waited(cb, wallNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start)
        try checkCommandBufferError(cb)
    }

    private nonisolated func waitUntilCompleted(_ cb: MTLCommandBuffer) {
        cb.waitUntilCompleted()
    }

}


extension RealForwardRunner: PrefixCheckpointingRunner {
    /// Rows that later tokens only append after stay where they are: Gemma
    /// and Qwen's full-attention KV and the sparse indexer's keys and
    /// completed blocks. A checkpoint copies what is overwritten in place:
    /// sliding-window rings, Qwen's Gated DeltaNet recurrent and convolution
    /// state, and Flash Next's n-gram history. An image RoPE offset would
    /// also have to be undone, so a runner holding one declines.
    public var supportsPrefixCheckpoints: Bool {
        kv != nil && qwenMultimodalRopeDelta == 0
    }

    public var prefixCheckpointByteEstimate: Int {
        checkpointBuilder(position: continuationPosition).byteCount
    }

    private func checkpointBuilder(position: Int) -> RunnerStateSnapshotBuilder {
        var builder = RunnerStateSnapshotBuilder()
        if let kv {
            kv.addSnapshotRanges(to: &builder, position: position,
                                 skipLayer: { [self] in snapshotSkipsLayer($0) || !kv.isRingLayer($0) })
        }
        gdnState?.addSnapshotRanges(to: &builder)
        if let pleConvHistory {
            builder.add("ngram.conv", pleConvHistory, length: pleConvHistory.length)
        }
        return builder
    }

    public func capturePrefixCheckpoint() throws -> RunnerStateSnapshot {
        guard supportsPrefixCheckpoints, speculativeStartPosition == nil else {
            throw RunnerStateSnapshotError.unsupported("this runner cannot take prefix checkpoints")
        }
        let position = continuationPosition
        return try checkpointBuilder(position: position).capture(
            owner: self, queue: ctx.queue,
            host: .init(position: position, ngramContext: ngramContext, ropeDelta: 0))
    }

    public func rewind(to checkpoint: RunnerStateSnapshot) throws {
        guard checkpoint.owner == ObjectIdentifier(self) else {
            throw RunnerStateSnapshotError.foreignSnapshot
        }
        let position = checkpoint.host.position
        do {
            guard supportsPrefixCheckpoints, let kv, speculativeStartPosition == nil,
                  position > 0, position <= kv.position,
                  checkpoint.host.ngramContext.count == ngramContext.count else {
                throw RunnerStateSnapshotError.layoutMismatch(
                    "checkpoint at \(position) cannot be reached from \(continuationPosition)")
            }
            try prefillChunkState.requireClean(operation: "rewind")
            try checkpointBuilder(position: position).restore(checkpoint, queue: ctx.queue)
            kv.rewind(to: position)
            ngramContext = checkpoint.host.ngramContext
            resetTransientState()
            if !rewindingSpeculativeBlock {
                // A resumed conversation may differ from the rows the tap
                // and the drafter last saw.
                for slot in mtpTapPositions.indices { mtpTapPositions[slot] = -1 }
                mtpDrafter?.reset()
                qwen4Drafter?.reset()
            }
        } catch {
            reset()
            throw error
        }
    }
}

extension RealForwardRunner: StateSnapshottingRunner {
    public var stateSnapshotByteEstimate: Int? {
        guard speculativeTransactionIsIdle else { return nil }
        let position = continuationPosition
        var total = kv?.snapshotBytes(position: position, skipLayer: snapshotSkipsLayerForEstimate) ?? 0
        total += gdnStateSnapshotBytes
        total += sparseIndexerSnapshotBytes(position: position)
        total += ngramHistorySnapshotBytes
        return total
    }

    public func captureState() throws -> RunnerStateSnapshot {
        guard speculativeTransactionIsIdle else {
            throw RunnerStateSnapshotError.unsupported("a speculative verification is in progress")
        }
        let position = continuationPosition
        return try snapshotBuilderForCapture(position: position).capture(
            owner: self, queue: commandQueueForSnapshots,
            host: .init(position: position, ngramContext: ngramContextForSnapshot,
                        ropeDelta: ropeDeltaForSnapshot))
    }

    public func restoreState(_ snapshot: RunnerStateSnapshot) throws {
        guard snapshot.owner == ObjectIdentifier(self) else {
            throw RunnerStateSnapshotError.foreignSnapshot
        }
        reset()
        do {
            try applySnapshot(snapshot)
        } catch {
            reset()
            throw error
        }
    }
}

// MARK: - Flint chunked prefill

/// Flint prefill batches a chunk of prompt rows per layer. Attention runs the
/// decode kernels row by row inside one command buffer, so a row's numerics
/// are a decode token's; the routed experts are grouped by expert so each is
/// read from SSD once per chunk rather than once per token. The last prompt
/// token goes through the ordinary decode path, which writes the logits and
/// any fused-greedy seed.
extension RealForwardRunner {
    func prefillFlintBatched(tokens: ArraySlice<Int32>,
                             startPosition: Int,
                             outputMode: PrefillOutputMode,
                             config: PrefillRuntimeConfig,
                             into logits: MTLBuffer,
                             chunkGate: PrefillChunkGate?,
                             onProgress: (Int) -> Void) async throws -> PrefillResult {
        let total = tokens.count
        let batched = total - 1
        if batched > 0 {
            let capacity = min(config.chunkTokens, prefillTextChunkCapacity)
            let state: FlintBatchedPrefillState
            if let existing = flintPrefill, existing.rows >= capacity {
                state = existing
            } else {
                state = try FlintBatchedPrefillState(context: ctx, config: cfg, rows: capacity,
                                                     silu: cfg.hiddenActivation == "silu")
                flintPrefill = state
            }
            var offset = 0
            while offset < batched {
                let count = min(capacity, batched - offset)
                let lower = tokens.index(tokens.startIndex, offsetBy: offset)
                let upper = tokens.index(lower, offsetBy: count)
                try Task.checkCancellation()
                func run() async throws {
                    try await encodeFlintPrefillChunk(tokens: tokens[lower..<upper],
                                                      startPosition: startPosition + offset,
                                                      state: state)
                }
                if let chunkGate { try await chunkGate(run) } else { try await run() }
                offset += count
                onProgress(offset)
            }
        }
        func finish() async throws {
            try await produceToken(token: tokens[tokens.index(before: tokens.endIndex)],
                                   position: startPosition + total - 1, into: logits,
                                   emitHead: true, outputMode: outputMode)
        }
        if let chunkGate { try await chunkGate(finish) } else { try await finish() }
        onProgress(total)
        if outputMode == .greedyIfAvailable, useFusedGreedyHead {
            return PrefillResult(newPosition: startPosition + total, seed: .greedyToken(lastGreedyToken))
        }
        return PrefillResult(newPosition: startPosition + total, seed: .logitsWritten)
    }

    private func encodeFlintPrefillChunk(tokens: ArraySlice<Int32>,
                                         startPosition: Int,
                                         state: FlintBatchedPrefillState) async throws {
        guard let kv, let rope, let flintEmbedding else {
            throw PrefillError.chunkedUnsupported("Flint chunked prefill requires KV, RoPE and embedding kernels")
        }
        let T = tokens.count
        precondition(T > 0 && T <= state.rows)
        let D = cfg.hiddenSize
        let K = cfg.topKExperts
        let F = cfg.moeIntermediateSize
        let half = MemoryLayout<Float16>.stride
        let eps: Float = 1e-6
        try kv.ensureCapacity(through: startPosition + T, on: ctx.queue)
        _ = lookahead.drain()
        if let ringLayer = (0..<cfg.numLayers).first(where: { kv.ringCapacity(layer: $0) > 0 }) {
            let required = min(maxContext, cfg.slidingWindow + T)
            guard required <= kv.ringCapacity(layer: ringLayer) else {
                throw PrefillError.chunkedUnsupported(
                    "FP16 KV ring capacity \(kv.ringCapacity(layer: ringLayer)) cannot hold \(required) rows for a Flint prefill chunk")
            }
        }
        let tokenPointer = state.tokens.contents().assumingMemoryBound(to: UInt32.self)
        for (row, token) in tokens.enumerated() { tokenPointer[row] = UInt32(bitPattern: token) }
        prefillChunkState.markDirty(startPosition: startPosition, tokenCount: T)

        func makeBuffer(_ label: String) throws -> MTLCommandBuffer {
            guard let cb = ctx.queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
            SharedComputeEncoding.share(cb)
            cb.label = "flint prefill start=\(startPosition) rows=\(T) \(label)"
            return cb
        }

        func bits(_ view: TensorView, rows: UInt32, columns: UInt32) -> Int {
            view.length == UInt64(rows) * UInt64(columns) ? 8 : 4
        }

        func project(_ cb: MTLCommandBuffer, _ view: TensorView,
                     x: MTLBuffer, xOffset: Int, y: MTLBuffer, yOffset: Int,
                     rows: UInt32, columns: UInt32) {
            if bits(view, rows: rows, columns: columns) == 8 {
                flintInt8!.encode(commandBuffer: cb,
                    weights: view.buffer, weightsOffset: Int(view.offset),
                    scales: view.buffer, scalesOffset: Int(view.scaleOffset),
                    biases: view.buffer, biasesOffset: Int(view.biasOffset),
                    x: x, xOffset: xOffset, y: y, yOffset: yOffset, m: rows, n: columns)
            } else {
                int4.encode(commandBuffer: cb,
                    weights: view.buffer, weightsOffset: Int(view.offset),
                    scales: view.buffer, scalesOffset: Int(view.scaleOffset),
                    biases: view.buffer, biasesOffset: Int(view.biasOffset),
                    x: x, xOffset: xOffset, y: y, yOffset: yOffset, m: rows, n: columns)
            }
        }

        var cb = try makeBuffer("layer=0")
        flintEmbedding.encodeRows(commandBuffer: cb, table: model.embedding,
                                  tokens: state.tokens, residual: state.residual.values,
                                  rows: T, width: UInt32(D))
        var pendingDelta: MTLBuffer?

        for L in 0..<cfg.numLayers {
            let isFull = cfg.fullAttentionLayerMask[L] == 1
            let isLast = L == cfg.numLayers - 1
            let headDim = isFull ? cfg.fullHeadDim : cfg.headDim
            let numKV = isFull ? cfg.numFullKVHeads : cfg.numKVHeads
            let qDim = UInt32(cfg.numHeads * headDim)
            let kvDim = UInt32(numKV * headDim)
            let inNorm = try model.inputNorm(layer: L)
            let postAttn = try model.postAttnNorm(layer: L)
            if let delta = pendingDelta {
                state.residual.addNorm(cb, delta: delta, mirror: state.attentionOut,
                                       weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                       output: state.normed, count: D, eps: eps, rows: T)
                pendingDelta = nil
            } else {
                state.residual.norm(cb, weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                    output: state.normed, count: D, eps: eps, rows: T)
            }

            let q = try model.qProj(layer: L)
            let k = try model.kProj(layer: L)
            let v = try model.vProj(layer: L)
            let o = try model.oProj(layer: L)
            let qNorm = try model.qNorm(layer: L)
            let kNorm = try model.kNorm(layer: L)
            let sinks = try model.attentionSinks(layer: L)
            let fusedProjection = bits(q, rows: qDim, columns: UInt32(D)) == 4
                && bits(k, rows: kvDim, columns: UInt32(D)) == 4
                && bits(v, rows: kvDim, columns: UInt32(D)) == 4
            for row in 0..<T {
                let position = startPosition + row
                let kSlot = kv.kSlot(layer: L, position: position)
                let vSlot = kv.vSlot(layer: L, position: position)
                let xOffset = row * D * half
                let qOffset = row * state.attentionStride * half
                if isLast {
                    // Only this layer's K/V rows are needed: nothing reads its output.
                    project(cb, k, x: state.normed, xOffset: xOffset, y: kSlot.buffer, yOffset: kSlot.offset,
                            rows: kvDim, columns: UInt32(D))
                    project(cb, v, x: state.normed, xOffset: xOffset, y: vSlot.buffer, yOffset: vSlot.offset,
                            rows: kvDim, columns: UInt32(D))
                } else if fusedProjection {
                    fusedQKVGEMV.encode(commandBuffer: cb,
                        qWeights: q.buffer, qWeightsOffset: Int(q.offset),
                        qScales: q.buffer, qScalesOffset: Int(q.scaleOffset),
                        qBiases: q.buffer, qBiasesOffset: Int(q.biasOffset),
                        kWeights: k.buffer, kWeightsOffset: Int(k.offset),
                        kScales: k.buffer, kScalesOffset: Int(k.scaleOffset),
                        kBiases: k.buffer, kBiasesOffset: Int(k.biasOffset),
                        vWeights: v.buffer, vWeightsOffset: Int(v.offset),
                        vScales: v.buffer, vScalesOffset: Int(v.scaleOffset),
                        vBiases: v.buffer, vBiasesOffset: Int(v.biasOffset),
                        x: state.normed, xOffset: xOffset,
                        qOut: state.queries, qOutOffset: qOffset,
                        kOut: kSlot.buffer, kOutOffset: kSlot.offset,
                        vOut: vSlot.buffer, vOutOffset: vSlot.offset,
                        qRows: qDim, kvRows: kvDim, n: UInt32(D))
                } else {
                    project(cb, q, x: state.normed, xOffset: xOffset, y: state.queries, yOffset: qOffset,
                            rows: qDim, columns: UInt32(D))
                    project(cb, k, x: state.normed, xOffset: xOffset, y: kSlot.buffer, yOffset: kSlot.offset,
                            rows: kvDim, columns: UInt32(D))
                    project(cb, v, x: state.normed, xOffset: xOffset, y: vSlot.buffer, yOffset: vSlot.offset,
                            rows: kvDim, columns: UInt32(D))
                }
                if !isLast {
                    rms.encodeBF16WPerHead(commandBuffer: cb, x: state.queries, xOffset: qOffset,
                        weight: qNorm.buffer, weightOffset: Int(qNorm.offset),
                        out: state.queries, outOffset: qOffset,
                        headDim: UInt32(headDim), numHeads: cfg.numHeads, eps: eps)
                }
                rms.encodeBF16WPerHead(commandBuffer: cb, x: kSlot.buffer, xOffset: kSlot.offset,
                    weight: kNorm.buffer, weightOffset: Int(kNorm.offset),
                    out: kSlot.buffer, outOffset: kSlot.offset,
                    headDim: UInt32(headDim), numHeads: numKV, eps: eps)
                if !isFull {
                    if !isLast {
                        rope.encodeDefaultNeox(commandBuffer: cb, data: state.queries, dataOffset: qOffset,
                            position: UInt32(position), headDim: UInt32(headDim),
                            numHeads: UInt32(cfg.numHeads), theta: Float(cfg.ropeTheta))
                    }
                    rope.encodeDefaultNeox(commandBuffer: cb, data: kSlot.buffer, dataOffset: kSlot.offset,
                        position: UInt32(position), headDim: UInt32(headDim),
                        numHeads: UInt32(numKV), theta: Float(cfg.ropeTheta))
                }
                if isLast { continue }
                if isFull {
                    attention.encodeFull(commandBuffer: cb,
                        q: state.queries, qOffset: qOffset,
                        k: kSlot.buffer, kOffset: 0, v: vSlot.buffer, vOffset: 0,
                        out: state.context, outOffset: qOffset,
                        headDim: UInt32(headDim), numQHeads: UInt32(cfg.numHeads),
                        numKVHeads: UInt32(numKV), seqLen: UInt32(position + 1),
                        scale: Float(cfg.attentionScale),
                        sinks: sinks.buffer, sinksOffset: Int(sinks.offset))
                } else {
                    let ringCapacity = kv.ringCapacity(layer: L)
                    let activeRing = ringCapacity > 0 && position + 1 > ringCapacity ? UInt32(ringCapacity) : 0
                    attention.encodeSWA(commandBuffer: cb,
                        q: state.queries, qOffset: qOffset,
                        k: kSlot.buffer, kOffset: 0, v: vSlot.buffer, vOffset: 0,
                        out: state.context, outOffset: qOffset,
                        headDim: UInt32(headDim), numQHeads: UInt32(cfg.numHeads),
                        numKVHeads: UInt32(numKV), seqLen: UInt32(position + 1),
                        window: UInt32(cfg.slidingWindow), scale: Float(cfg.attentionScale),
                        sinks: sinks.buffer, sinksOffset: Int(sinks.offset), ringCapacity: activeRing)
                }
                project(cb, o, x: state.context, xOffset: qOffset, y: state.attentionOut,
                        yOffset: row * D * half, rows: UInt32(D), columns: qDim)
            }
            if isLast {
                cb.commit()
                try waitForCompletion(cb)
                break
            }

            let sharedProjection = sharedExpertProjections[L]!
            func encodeSharedRows(_ target: MTLCommandBuffer, x: MTLBuffer) throws {
                for row in 0..<T {
                    try shared.encode(commandBuffer: target,
                        x: x, xOffset: row * D * half,
                        gate: sharedProjection.gate, up: sharedProjection.up, down: sharedProjection.down,
                        y: state.sharedOut, yOffset: row * D * half,
                        scratchGate: state.sharedGate, scratchGateOffset: row * state.sharedStride * half,
                        scratchUp: state.sharedUp, scratchUpOffset: row * state.sharedStride * half,
                        scratchAct: state.sharedAct, scratchActOffset: row * state.sharedStride * half)
                }
            }

            if L < 2 {
                state.residual.addNorm(cb, delta: state.attentionOut, mirror: state.denseX,
                                       weight: postAttn.buffer, weightOffset: Int(postAttn.offset),
                                       output: state.denseX, count: D, eps: eps, rows: T)
                try encodeSharedRows(cb, x: state.denseX)
                pendingDelta = state.sharedOut
                continue
            }

            // Moe layer: attention add + post-attention norm, route every row.
            state.residual.addNorm(cb, delta: state.attentionOut, mirror: state.routedX,
                                   weight: postAttn.buffer, weightOffset: Int(postAttn.offset),
                                   output: state.routedX, count: D, eps: eps, rows: T)
            let routerWeight = try model.router(layer: L)
            state.router.encode(commandBuffer: cb, weight: routerWeight.buffer,
                weightOffset: Int(routerWeight.offset), hidden: state.residual.normalized,
                indices: state.routeIDs, weights: state.routeWeights, hiddenSize: D,
                experts: cfg.numExperts, topK: K, floatInput: true,
                affineScalesOffset: routerWeight.dtype == 0 ? Int(routerWeight.scaleOffset) : nil,
                affineBiasesOffset: routerWeight.dtype == 0 ? Int(routerWeight.biasOffset) : nil,
                rows: T)
            cb.commit()
            try waitForCompletion(cb)

            let routeCount = T * K
            let idPointer = state.routeIDs.contents().bindMemory(to: UInt32.self, capacity: routeCount)
            let weightPointer = state.routeWeights.contents().bindMemory(to: Float16.self, capacity: routeCount)
            var routeIDs = [UInt32](), routeWeights = [Float16]()
            routeIDs.reserveCapacity(routeCount)
            routeWeights.reserveCapacity(routeCount)
            for i in 0..<routeCount {
                routeIDs.append(min(idPointer[i], UInt32(cfg.numExperts - 1)))
                routeWeights.append(weightPointer[i])
            }
            debugFlintPrefillRouteSink?(L, startPosition, routeIDs)
            let pairs = PrefillRouter.makeTokenExpertPairs(indices: routeIDs, weights: routeWeights,
                                                           queryCount: T, topK: K)
            let slotCount = model.routedExpertCacheSlotCount(layer: L) ?? 16
            let tileExperts = max(1, min(16, slotCount / 2))
            let schedulerConfig = PrefillRoutedTileSchedulerConfig(maxPendingDepth: 1, tileExperts: tileExperts)
            guard schedulerConfig.fitsSlotBudget(slotCount: slotCount) else {
                throw PrefillError.chunkedUnsupported(
                    "Flint prefill needs at least 2 expert-cache slots, has \(slotCount)")
            }
            let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
                pairs, queryCount: T, topK: K, numExperts: cfg.numExperts,
                tileExpertCount: tileExperts,
                expertSortKeys: model.routedExpertPhysicalOffsets(layer: L))
            let metadata = try prefillGroupedMoE.makeStreamedMetadataBuffers(device: ctx.device, routes: routes)
            let routedOffsets = model.routedExpertOffsets(layer: L)
            let routedWidths = model.routedExpertBitWidths(layer: L)

            // The shared expert has no dependence on the routed experts, so it
            // runs while the first tile is read.
            let sharedCB = try makeBuffer("layer=\(L) shared")
            try encodeSharedRows(sharedCB, x: state.routedX)
            sharedCB.commit()

            struct PendingTile {
                let index: Int
                let commandBuffer: MTLCommandBuffer
                let fetch: PrefillStreamedTileFetchResult
                let argument: PrefillStreamedTileArgumentBuffer
            }
            var inFlight: [PendingTile] = []
            var lifetime = PrefillStreamedTileSlotLifetime()
            func drainOldest() throws {
                guard !inFlight.isEmpty else { return }
                let tile = inFlight.removeFirst()
                try withExtendedLifetime((tile.fetch, tile.argument)) {
                    try waitForCompletion(tile.commandBuffer)
                }
                if !tile.fetch.plannedMissSlots.isEmpty { try lifetime.complete(tileIndex: tile.index) }
            }
            do {
                for (tileIndex, tile) in routes.tiles.enumerated() {
                    let expertIDs = try PrefillStreamedTileBinding.expertIDs(forTile: tileIndex, routes: routes)
                    var plannedFetch: RoutedExpertFetchPlan?
                    var avoiding = Set<Int>()
                    if !inFlight.isEmpty {
                        avoiding = Set(inFlight.flatMap { $0.fetch.plannedAssignedSlots })
                        if !avoiding.isEmpty,
                           let plan = try model.planRoutedExpertsIfPossible(
                               layer: L, experts: expertIDs, avoidingSlots: avoiding) {
                            plannedFetch = plan
                        } else {
                            while !inFlight.isEmpty { try drainOldest() }
                            avoiding = []
                        }
                    }
                    try Task.checkCancellation()
                    let fetch = try await PrefillStreamedTileBinding.fetchBindingForTile(
                        model: model, layer: L, tileIndex: tileIndex, routes: routes,
                        plannedFetch: plannedFetch, avoidingSlots: avoiding)
                    try fetch.binding.validateCoversPairs(routes.sortedPairs,
                                                          pairStart: Int(tile.pairStart),
                                                          pairCount: Int(tile.pairCount))
                    if !fetch.plannedMissSlots.isEmpty {
                        try lifetime.begin(tileIndex: tileIndex, plannedSlots: fetch.plannedMissSlots)
                    }
                    let argument = try prefillGroupedMoE.makeStreamedArgumentBuffer(
                        device: ctx.device, binding: fetch.binding)
                    let tileCB = try makeBuffer("layer=\(L) tile=\(tileIndex)")
                    state.experts.encodeTile(
                        commandBuffer: tileCB, argumentBuffer: argument.buffer,
                        views: fetch.binding.views, expertIDs: fetch.binding.expertIDs,
                        offsets: routedOffsets, widths: routedWidths,
                        x: state.routedX, sortedPairs: metadata.sortedPairs,
                        pairStart: Int(tile.pairStart), pairCount: Int(tile.pairCount),
                        d: D, f: F, topK: K,
                        acts: state.acts[tileIndex & 1], partials: state.partials)
                    tileCB.commit()
                    inFlight.append(PendingTile(index: tileIndex, commandBuffer: tileCB,
                                                fetch: fetch, argument: argument))
                    // Depth one: the next tile's read overlaps this tile's compute.
                    while inFlight.count > 1 { try drainOldest() }
                }
                while !inFlight.isEmpty { try drainOldest() }
            } catch {
                while !inFlight.isEmpty { try? drainOldest() }
                try? waitForCompletion(sharedCB)
                throw error
            }
            try waitForCompletion(sharedCB)
            let tailCB = try makeBuffer("layer=\(L) tail")
            state.experts.encodeReduce(commandBuffer: tailCB, partials: state.partials,
                                       sharedOut: state.sharedOut, y: state.routedOut,
                                       rows: T, d: D, topK: K)
            pendingDelta = state.routedOut
            cb = tailCB
        }
        kv.advance(by: T)
        prefillChunkState.markCommitted()
    }
}

/// One background n-gram row read: its values, or the error it threw.
final class NgramGather: @unchecked Sendable {
    private let done = DispatchGroup()
    private var result: Result<[Float16], any Error> = .success([])

    init() { done.enter() }

    func finish(_ body: () throws -> [Float16]) {
        result = Result { try body() }
        done.leave()
    }

    func wait() { done.wait() }

    func values() throws -> [Float16] {
        done.wait()
        return try result.get()
    }
}

// MARK: - Hyper-connection verification

/// Block buffers for `runHyperConnectionRows`, sized for the largest block.
/// Row `r` of each holds what decode would keep in the runner's one-row
/// buffer of the same role.
final class HyperConnectionVerifyScratch {
    let rows: Int
    let hidden: MTLBuffer       // rows x streams x D, the residual streams
    let normed: MTLBuffer       // rows x streams x D
    let lowRank: MTLBuffer      // rows x lowRank
    let mixUp: MTLBuffer        // rows x streams x D
    let mixed: MTLBuffer        // rows x D, the attention block's input; the final mixer's output
    let attnInject: MTLBuffer   // rows x streams, the attention write's gate
    let ffnInput: MTLBuffer     // rows x D
    let inject: MTLBuffer       // rows x streams, the feed-forward write's gate
    let branch: MTLBuffer       // rows x D, the attention block's output
    let gdnZ: MTLBuffer         // rows x valueDim
    let gdnConvOut: MTLBuffer   // rows x qkvDim
    let gdnY: MTLBuffer         // rows x valueDim
    let gdnOut: MTLBuffer       // rows x valueDim
    let qPacked: MTLBuffer      // rows x 2 * qDim
    let attn: MTLBuffer         // rows x qDim
    let qsaProjected: MTLBuffer // rows x indexer projection rows
    let sharedGate: MTLBuffer   // rows x shared intermediate
    let sharedUp: MTLBuffer
    let sharedAct: MTLBuffer
    let h1: MTLBuffer           // rows x D
    let h2: MTLBuffer           // rows x D
    let scalarGate: MTLBuffer   // rows FP16
    let routerLogits: MTLBuffer // rows x numExperts FP32
    let routeIDs: MTLBuffer     // rows x topK UInt32
    let routeWeights: MTLBuffer // rows x topK FP16
    /// The next layer's router over this layer's rows, which only predicts
    /// the experts to read ahead.
    let lookaheadLogits: MTLBuffer
    let lookaheadIDs: MTLBuffer
    let lookaheadWeights: MTLBuffer
    let sortedPairsBuffers: [MTLBuffer]
    let logits: MTLBuffer       // rows x vocab FP16
    let ngramStaging: MTLBuffer?  // rows x embedDim FP16
    /// The n-gram convolution history after each row.
    let ngramHistory: MTLBuffer?
    /// Each linear layer's GDN inputs: every row's qkv, then every row's a,
    /// then every row's b, so the prefill kernels read them as rows. The
    /// projections write here directly, and a partial accept replays from it.
    let gdnJournal: MTLBuffer?
    let gdnLayerBytes: Int
    let gdnLayerSlot: [Int: Int]
    /// Rows of the last verification block whose journal is complete. Zero
    /// after anything else ran through these buffers.
    var journalRows = 0

    init(device: MTLDevice, config cfg: ArchConfig, rows: Int, historyBytes: Int) throws {
        func make(_ count: Int, _ stride: Int = MemoryLayout<Float16>.stride,
                  _ options: MTLResourceOptions = .storageModePrivate) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: max(rows * count * stride, 16), options: options) else {
                throw ModelError.residentBufferWrapFailed
            }
            return buffer
        }
        let D = cfg.hiddenSize
        let streams = max(1, cfg.hyperConnection.streamCount)
        let qDim = cfg.numHeads * cfg.fullHeadDim
        let la = cfg.linearAttention
        self.rows = rows
        hidden = try make(streams * D, MemoryLayout<Float16>.stride, .storageModeShared)
        normed = try make(streams * D)
        lowRank = try make(max(1, cfg.hyperConnection.lowRank))
        mixUp = try make(streams * D)
        mixed = try make(D)
        attnInject = try make(streams)
        ffnInput = try make(D)
        inject = try make(streams)
        branch = try make(D)
        gdnZ = try make(max(1, la.valueDim))
        gdnConvOut = try make(max(1, la.qkvDim))
        gdnY = try make(max(1, la.valueDim))
        gdnOut = try make(max(1, la.valueDim))
        qPacked = try make(2 * qDim)
        attn = try make(qDim)
        qsaProjected = try make(max(1, cfg.attentionIndexer.projectionRows))
        let intermediate = max(1, cfg.maxFFNIntermediateSize)
        sharedGate = try make(intermediate)
        sharedUp = try make(intermediate)
        sharedAct = try make(intermediate)
        h1 = try make(D)
        h2 = try make(D)
        scalarGate = try make(2)
        routerLogits = try make(cfg.numExperts, MemoryLayout<Float>.stride)
        routeIDs = try make(cfg.topKExperts, MemoryLayout<UInt32>.stride, .storageModeShared)
        routeWeights = try make(cfg.topKExperts, MemoryLayout<Float16>.stride, .storageModeShared)
        lookaheadLogits = try make(cfg.numExperts, MemoryLayout<Float>.stride)
        lookaheadIDs = try make(cfg.topKExperts, MemoryLayout<UInt32>.stride, .storageModeShared)
        lookaheadWeights = try make(cfg.topKExperts, MemoryLayout<Float16>.stride)
        sortedPairsBuffers = [
            try make(max(1, cfg.topKExperts), MemoryLayout<PrefillTokenExpertPair>.stride, .storageModeShared),
            try make(max(1, cfg.topKExperts), MemoryLayout<PrefillTokenExpertPair>.stride, .storageModeShared),
        ]
        logits = try make(cfg.vocabSize, MemoryLayout<Float16>.stride, .storageModeShared)
        if cfg.ngramEmbedding.isEnabled {
            ngramStaging = try make(cfg.ngramEmbedding.embedDim, MemoryLayout<Float16>.stride, .storageModeShared)
            ngramHistory = try make(historyBytes, 1)
        } else {
            ngramStaging = nil
            ngramHistory = nil
        }
        let linear = (0..<cfg.numLayers).filter { cfg.layerIsLinear($0) }
        var slots: [Int: Int] = [:]
        for (slot, layer) in linear.enumerated() { slots[layer] = slot }
        gdnLayerSlot = slots
        gdnLayerBytes = rows * (la.qkvDim + 2 * la.numVHeads) * MemoryLayout<Float16>.stride
        gdnJournal = linear.isEmpty ? nil : try make(linear.count * gdnLayerBytes / rows, 1)
    }

    /// Where a linear layer's qkv, a and b rows start in `gdnJournal`.
    func gdnOffsets(layer: Int, config cfg: ArchConfig) -> (qkv: Int, a: Int, b: Int) {
        let half = MemoryLayout<Float16>.stride
        let base = gdnLayerSlot[layer]! * gdnLayerBytes
        let a = base + rows * cfg.linearAttention.qkvDim * half
        return (base, a, a + rows * cfg.linearAttention.numVHeads * half)
    }
}

extension RealForwardRunner {
    /// Pages probed per expert when verification sorts a layer's experts
    /// into resident and missing. A wrong answer costs time, not results: a
    /// missing page the GPU reads is faulted in.
    static let verifyResidencyProbes = 4
    /// Verification reads ahead each row's top predicted experts for the
    /// next layer, not all eight. On a 16 GB M2 under memory pressure,
    /// Qwen 4 35B-A3B two-row blocks: no read-ahead 34 misses a row, five
    /// ranks 20 and 8% faster blocks, eight ranks 15 but slower blocks, as
    /// the extra reads evict pages the GPU then needs.
    static let verifyReadAheadRanks = 5
    /// `TUFF_VERIFY_SPLIT=off` keeps a Qwen 4 layer's routed experts in one
    /// command buffer, committed after every read.
    static let hcVerifySplitsResidentSetting = ProcessInfo.processInfo.environment["TUFF_VERIFY_SPLIT"] != "off"
    var hcVerifySplitsResident: Bool { Self.hcVerifySplitsResidentSetting }

    /// `TUFF_VERIFY_READAHEAD=off` turns verification read-ahead off.
    static let verifyReadsAheadSetting = ProcessInfo.processInfo.environment["TUFF_VERIFY_READAHEAD"] != "off"
    var verifyReadsAheadNow: Bool { Self.verifyReadsAheadSetting }

    /// Qwen 4 35B-A3B verifies speculative blocks with decode's arithmetic.
    /// Other hyper-connection models keep the logits head and do not verify.
    /// `TUFF_HC_VERIFY=off` restores that for Qwen 4 as well.
    static func hyperConnectionVerifies(_ config: ArchConfig) -> Bool {
        config.hyperConnection.isEnabled && config.variant == .qwen4_35B_A3B && hcVerifyAllowed
    }
    // Environment switches are read once; each read builds the whole
    // environment dictionary, which a verification block cannot afford.
    private static let hcVerifyAllowed = ProcessInfo.processInfo.environment["TUFF_HC_VERIFY"] != "off"

    /// What `runHyperConnectionRows` needs beyond the greedy head.
    var hyperConnectionRowsAvailable: Bool {
        Self.hyperConnectionVerifies(cfg) && kv != nil && moe != nil && hyperConnection != nil
            && gdn != nil && cfg.feedForwardKind == .mixtureOfExperts && !cfg.usesSigmoidCorrectionRouter
            && flintRouter == nil && prism == nil && !cfg.hasPerLayerInputs
            && !cfg.ffnSandwichNorms && cfg.attnOutputGate && !sharedGateBeforeHalf
    }

    private func hyperConnectionVerifyScratch() throws -> HyperConnectionVerifyScratch {
        if let hcVerify { return hcVerify }
        let scratch = try HyperConnectionVerifyScratch(
            device: ctx.device, config: cfg, rows: Self.maximumVerifyRows,
            historyBytes: pleConvHistory?.length ?? 0)
        hcVerify = scratch
        return scratch
    }

    /// One plain INT4 GEMV per row, as decode encodes it, through one weight
    /// read when there are several rows (`DequantInt4GEMV.encodeRows`, whose
    /// rows equal `encode`'s). Strides are in elements.
    private func hcGEMVRows(_ cb: MTLCommandBuffer, _ w: TensorView, rows: Int,
                            x: MTLBuffer, xOffset: Int = 0, xStride: Int,
                            y: MTLBuffer, yOffset: Int = 0, yStride: Int,
                            m: Int, n: Int) {
        if rows >= 2, verifySharedWeightReads, int4.encodeRows(commandBuffer: cb,
            weights: w.buffer, weightsOffset: Int(w.offset),
            scales: w.buffer, scalesOffset: Int(w.scaleOffset),
            biases: w.buffer, biasesOffset: Int(w.biasOffset),
            x: x, xOffset: xOffset, xStride: xStride, y: y, yOffset: yOffset, yStride: yStride,
            m: UInt32(m), n: UInt32(n), rowCount: rows) {
            return
        }
        let half = MemoryLayout<Float16>.stride
        for row in 0..<rows {
            int4.encode(commandBuffer: cb,
                        weights: w.buffer, weightsOffset: Int(w.offset),
                        scales: w.buffer, scalesOffset: Int(w.scaleOffset),
                        biases: w.buffer, biasesOffset: Int(w.biasOffset),
                        x: x, xOffset: xOffset + row * xStride * half,
                        y: y, yOffset: yOffset + row * yStride * half,
                        m: UInt32(m), n: UInt32(n))
        }
    }

    /// `encodeHyperConnectionRead` for every row of `scratch.hidden`: the
    /// block input goes to `mixedOut` and the injection gate to `injectOut`.
    private func encodeHyperConnectionReadRows(_ cb: MTLCommandBuffer,
                                               scratch: HyperConnectionVerifyScratch,
                                               slot: Model.HyperConnectionSlot, layer L: Int?,
                                               rows: Int, mixedOut: MTLBuffer,
                                               injectOut: MTLBuffer?,
                                               injectBranch: (branch: MTLBuffer, gates: MTLBuffer)? = nil) throws {
        try encodeHyperConnectionReadRows(
            cb, scratch: scratch,
            views: Qwen4MTPHeadWeights.HyperConnectionRead(
                norm: try model.hyperConnectionNorm(slot: slot, layer: L),
                down: try model.hyperConnectionMixDown(slot: slot, layer: L),
                up: try model.hyperConnectionMixUp(slot: slot, layer: L),
                inject: try L.map { try model.hyperConnectionInject(slot: slot, layer: $0) }),
            rows: rows, mixedOut: mixedOut, injectOut: injectOut, injectBranch: injectBranch)
    }

    /// The same over explicit weights, which the MTP head uses for its own.
    private func encodeHyperConnectionReadRows(_ cb: MTLCommandBuffer,
                                               scratch: HyperConnectionVerifyScratch,
                                               views: Qwen4MTPHeadWeights.HyperConnectionRead,
                                               rows: Int, mixedOut: MTLBuffer,
                                               injectOut: MTLBuffer?,
                                               injectBranch: (branch: MTLBuffer, gates: MTLBuffer)? = nil) throws {
        guard let hc = hyperConnection else { preconditionFailure("hyper-connection rows without kernels") }
        let config = cfg.hyperConnection
        let streams = config.streamCount
        let D = cfg.hiddenSize
        let stacked = streams * D
        let half = MemoryLayout<Float16>.stride
        let norm = views.norm
        if let injectBranch {
            hc.encodeInjectAndGroupedNormRows(
                commandBuffer: cb, hyper: scratch.hidden,
                branch: injectBranch.branch, injectionRaw: injectBranch.gates,
                weight: norm.buffer, weightOffset: Int(norm.offset),
                out: scratch.normed, hiddenSize: D, streamCount: streams,
                rowCount: rows, eps: 1e-6)
        } else {
            hc.encodeGroupedNormRows(commandBuffer: cb, x: scratch.hidden,
                                     weight: norm.buffer, weightOffset: Int(norm.offset),
                                     out: scratch.normed, hiddenSize: D, streamCount: streams,
                                     rowCount: rows, eps: 1e-6)
        }
        let down = views.down
        if hcFusedRead {
            let gate = injectOut == nil ? nil : views.inject
            try hc.encodeDownInjectRows(commandBuffer: cb, down: down, inject: gate,
                                        normed: scratch.normed, lowRank: scratch.lowRank,
                                        injectOut: injectOut ?? scratch.lowRank,
                                        lowRankCount: config.lowRank, stackedWidth: stacked,
                                        streamCount: streams, rowCount: rows)
        } else {
            for row in 0..<rows {
                int4.encode(commandBuffer: cb,
                            weights: down.buffer, weightsOffset: Int(down.offset),
                            scales: down.buffer, scalesOffset: Int(down.scaleOffset),
                            biases: down.buffer, biasesOffset: Int(down.biasOffset),
                            x: scratch.normed, xOffset: row * stacked * half,
                            y: scratch.lowRank, yOffset: row * config.lowRank * half,
                            m: UInt32(config.lowRank), n: UInt32(stacked), splitK: true)
                hc.encodeLowRankSilu(commandBuffer: cb,
                                     x: scratch.lowRank, xOffset: row * config.lowRank * half,
                                     out: scratch.lowRank, outOffset: row * config.lowRank * half,
                                     count: config.lowRank, streamCount: streams)
                if let gate = views.inject, let injectOut {
                    int4.encode(commandBuffer: cb,
                                weights: gate.buffer, weightsOffset: Int(gate.offset),
                                scales: gate.buffer, scalesOffset: Int(gate.scaleOffset),
                                biases: gate.buffer, biasesOffset: Int(gate.biasOffset),
                                x: scratch.normed, xOffset: row * stacked * half,
                                y: injectOut, yOffset: row * streams * half,
                                m: UInt32(streams), n: UInt32(stacked), splitK: true)
                }
            }
        }
        let up = views.up
        hcGEMVRows(cb, up, rows: rows, x: scratch.lowRank, xStride: config.lowRank,
                   y: scratch.mixUp, yStride: stacked, m: stacked, n: config.lowRank)
        hc.encodeCombineRows(commandBuffer: cb, up: scratch.mixUp, normed: scratch.normed,
                             mixed: mixedOut, hiddenSize: D, streamCount: streams, rowCount: rows)
    }

    /// Adds each row's block output to its residual streams through its gate.
    private func encodeHyperConnectionWriteRows(_ cb: MTLCommandBuffer,
                                                scratch: HyperConnectionVerifyScratch, rows: Int,
                                                branch: MTLBuffer, gates: MTLBuffer) {
        guard let hc = hyperConnection else { preconditionFailure("hyper-connection rows without kernels") }
        let streams = cfg.hyperConnection.streamCount
        let D = cfg.hiddenSize
        hc.encodeInjectRows(commandBuffer: cb, hyper: scratch.hidden, branch: branch,
                            injectionRaw: gates, hiddenSize: D, streamCount: streams, rowCount: rows)
    }

    /// Runs `tokens` from `startPosition` through the model as consecutive
    /// decode steps would, and with `targets` writes each row's greedy token
    /// there. Every value a row computes uses decode's arithmetic, but a
    /// weight the rows share is read once per block: the plain INT4
    /// projections go through `DequantInt4GEMV.encodeRows`, the
    /// hyper-connection's down and injection pass through
    /// `hc_down_inject_splitk_rows`. Work that carries state from one
    /// position to the next (GDN, attention and the sparse indexer, the
    /// n-gram history) runs row after row, as decode would. Each layer waits
    /// once, for the routes.
    ///
    /// Without `targets` this is a partial accept's replay and writes no
    /// head. With them it also keeps the GDN inputs and the n-gram history,
    /// so a partial accept can skip the replay.
    func runHyperConnectionRows(tokens: [Int32], startPosition: Int,
                                targets: MTLBuffer?, rowLogits: MTLBuffer? = nil) async throws {
        guard let kv, let moe, let gdn, let gdnState,
              let elementwise, let rope, let qPackedScratch, let attnGateScratch,
              (1...Self.maximumVerifyRows).contains(tokens.count) else {
            throw PrefillError.chunkedUnsupported("hyper-connection rows need a KV cache, GDN and MoE kernels")
        }
        _ = qPackedScratch
        let scratch = try hyperConnectionVerifyScratch()
        scratch.journalRows = 0
        let rows = tokens.count
        let D = cfg.hiddenSize
        let streams = cfg.hyperConnection.streamCount
        let half = MemoryLayout<Float16>.stride
        let residualBytes = streams * D * half
        let topK = cfg.topKExperts
        let la = cfg.linearAttention
        let headDim = cfg.fullHeadDim
        let numKV = cfg.numFullKVHeads
        let qDim = cfg.numHeads * headDim
        let kvDim = numKV * headDim
        let rotaryDim = UInt32(Double(headDim) * cfg.partialRotaryFactor)
        let projectionRows = cfg.attentionIndexer.projectionRows
        let journals = targets != nil && !model.stagesDenseLayers
        guard let journal = scratch.gdnJournal else { throw ModelError.residentBufferWrapFailed }
        try kv.ensureCapacity(through: startPosition + rows, on: ctx.queue)
        let ngramGather = startNgramGather(tokens: tokens)
        defer {
            ngramGather?.wait()
            model.cancelRoutedExpertReadAhead()
        }

        func makeCB(_ label: String) throws -> MTLCommandBuffer {
            guard let cb = makePrefillCommandBuffer("hc rows start=\(startPosition) count=\(rows) " + label) else {
                throw ModelError.residentBufferWrapFailed
            }
            return cb
        }
        func copy(_ cb: MTLCommandBuffer, _ source: MTLBuffer, _ sourceOffset: Int,
                  _ target: MTLBuffer, _ targetOffset: Int, _ bytes: Int) throws {
            guard let blit = cb.makeBlitCommandEncoder() else { throw ModelError.residentBufferWrapFailed }
            blit.copy(from: source, sourceOffset: sourceOffset, to: target,
                      destinationOffset: targetOffset, size: bytes)
            blit.endEncoding()
        }
        // Buffers committed without a wait; a later wait covers them, since
        // the queue runs in order, and checks their errors.
        var unwaited: [MTLCommandBuffer] = []
        defer {
            for buffer in unwaited { waitUntilCompleted(buffer) }
        }
        func finish(_ cb: MTLCommandBuffer) throws {
            cb.commit()
            try waitForCompletion(cb)
            for earlier in unwaited { try checkCommandBufferError(earlier) }
            unwaited.removeAll()
        }

        // Embedding, tiled across the streams as decode does.
        var cb = try makeCB("embed")
        let emb = model.embedding
        let embedOutScale = cfg.embeddingScaledBySqrtHidden ? Float(D).squareRoot() : 1.0
        for row in 0..<rows {
            embedInt4.encode(commandBuffer: cb,
                             table: emb.buffer, tableOffset: Int(emb.offset),
                             scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                             biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                             out: hidden, tokenId: UInt32(bitPattern: tokens[row]), d: UInt32(D),
                             outScale: embedOutScale)
            for stream in 0..<streams {
                try copy(cb, hidden, 0, scratch.hidden, row * residualBytes + stream * D * half, D * half)
            }
        }

        var advised: Set<Int> = []
        var bubbleStart: UInt64?
        func endBubble() {
            if let start = bubbleStart {
                verifyCPUTrace.bubble &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start
                bubbleStart = nil
            }
        }
        for L in 0..<cfg.numLayers {
            let encodeStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            if model.stagesDenseLayers {
                try finish(cb)
                try model.prepareDenseLayer(L)
                cb = try makeCB("layer \(L)")
            }
            model.beginOpeningRoutedExpertStreamer(layer: L)
            let routerW = try model.router(layer: L)
            let perExpertScale: (buffer: MTLBuffer, offset: Int)
            if cfg.routerScaled {
                let view = try model.routerPerExpertScale(layer: L)
                perExpertScale = (view.buffer, Int(view.offset))
            } else {
                perExpertScale = (onesPerExpertScale!, 0)
            }

            // The n-gram embedding joins each row's streams in order: its
            // dilated convolution reads the rows before.
            if cfg.ngramEmbedding.isEnabled, L == cfg.ngramEmbedding.layer,
               let values = try ngramGather?.values(), let history = pleConvHistory,
               let staging = scratch.ngramStaging, let saved = scratch.ngramHistory {
                let width = cfg.ngramEmbedding.embedDim
                for row in 0..<rows {
                    try encodeNgramPLE(cb, layer: L,
                                       gathered: values[(row * width)..<((row + 1) * width)],
                                       residual: scratch.hidden, residualOffset: row * residualBytes,
                                       embeddingStaging: staging, embeddingRow: row)
                    if journals {
                        try copy(cb, history, 0, saved, row * history.length, history.length)
                    }
                }
            }

            try encodeHyperConnectionReadRows(cb, scratch: scratch, slot: .attention, layer: L,
                                              rows: rows, mixedOut: scratch.mixed,
                                              injectOut: scratch.attnInject)
            if cfg.layerIsLinear(L) {
                let qkvW = try model.linearInProjQKV(layer: L)
                let zW = try model.linearInProjZ(layer: L)
                let aW = try model.linearInProjA(layer: L)
                let bW = try model.linearInProjB(layer: L)
                let outW = try model.linearOutProj(layer: L)
                let convW = try model.linearConv1d(layer: L)
                let aLog = try model.linearALog(layer: L)
                let dtBias = try model.linearDtBias(layer: L)
                let gatedNormW = try model.linearNorm(layer: L)
                let offsets = scratch.gdnOffsets(layer: L, config: cfg)
                let tail = gdnState.convTailBuffer(layer: L)
                // `gdn_in_proj_gemv_simd` runs the plain GEMV body per row.
                hcGEMVRows(cb, qkvW, rows: rows, x: scratch.mixed, xStride: D,
                           y: journal, yOffset: offsets.qkv, yStride: la.qkvDim, m: la.qkvDim, n: D)
                hcGEMVRows(cb, zW, rows: rows, x: scratch.mixed, xStride: D,
                           y: scratch.gdnZ, yStride: la.valueDim, m: la.valueDim, n: D)
                hcGEMVRows(cb, aW, rows: rows, x: scratch.mixed, xStride: D,
                           y: journal, yOffset: offsets.a, yStride: la.numVHeads, m: la.numVHeads, n: D)
                hcGEMVRows(cb, bW, rows: rows, x: scratch.mixed, xStride: D,
                           y: journal, yOffset: offsets.b, yStride: la.numVHeads, m: la.numVHeads, n: D)
                // The decode-order conv and the prefill delta step do decode's
                // arithmetic per row, and the delta step keeps the state in
                // registers across the block.
                gdn.encodeConvPrefill(commandBuffer: cb, tail: tail,
                                      qkvRows: journal, qkvRowsOffset: offsets.qkv,
                                      convWeight: convW.buffer, convWeightOffset: Int(convW.offset),
                                      out: scratch.gdnConvOut, rows: rows, decodeOrder: true)
                gdn.encodeConvTailUpdate(commandBuffer: cb, tail: tail,
                                         qkvRows: journal, qkvRowsOffset: offsets.qkv, rows: rows)
                gdn.encodeQKNorm(commandBuffer: cb, convOut: scratch.gdnConvOut, rows: rows)
                gdn.encodeDeltaStepPrefill(commandBuffer: cb, convOut: scratch.gdnConvOut,
                                           aProj: journal, aProjOffset: offsets.a,
                                           bProj: journal, bProjOffset: offsets.b,
                                           aLog: aLog.buffer, aLogOffset: Int(aLog.offset),
                                           dtBias: dtBias.buffer, dtBiasOffset: Int(dtBias.offset),
                                           state: gdnState.stateBuffer(layer: L),
                                           y: scratch.gdnY, rows: rows)
                gdn.encodeGatedNorm(commandBuffer: cb, y: scratch.gdnY, z: scratch.gdnZ,
                                    weight: gatedNormW.buffer, weightOffset: Int(gatedNormW.offset),
                                    out: scratch.gdnOut, rows: rows)
                hcGEMVRows(cb, outW, rows: rows, x: scratch.gdnOut, xStride: la.valueDim,
                           y: scratch.branch, yStride: D, m: D, n: la.valueDim)
            } else {
                let q = try model.qProj(layer: L)
                let k = try model.kProj(layer: L)
                let v = try model.vProj(layer: L)
                let o = try model.oProj(layer: L)
                let qNormW = try model.qNorm(layer: L)
                let kNormW = try model.kNorm(layer: L)
                let kRange = kv.kRange(layer: L, start: startPosition, count: rows)
                let vRange = kv.vRange(layer: L, start: startPosition, count: rows)
                // `dequant_int4_qkv_gemv_simd` runs the plain GEMV body per row
                // of each projection, so the three go through separately.
                hcGEMVRows(cb, q, rows: rows, x: scratch.mixed, xStride: D,
                           y: scratch.qPacked, yStride: 2 * qDim, m: 2 * qDim, n: D)
                hcGEMVRows(cb, k, rows: rows, x: scratch.mixed, xStride: D,
                           y: kRange.buffer, yOffset: kRange.offset, yStride: kRange.stride / half,
                           m: kvDim, n: D)
                hcGEMVRows(cb, v, rows: rows, x: scratch.mixed, xStride: D,
                           y: vRange.buffer, yOffset: vRange.offset, yStride: vRange.stride / half,
                           m: kvDim, n: D)
                if qwenSparseAttention != nil {
                    let index = try model.resident(name:
                        "language_model.model.layers.\(L).self_attn.indexer.index_qk_proj.weight")
                    hcGEMVRows(cb, index, rows: rows, x: scratch.mixed, xStride: D,
                               y: scratch.qsaProjected, yStride: projectionRows, m: projectionRows, n: D)
                }
                for row in 0..<rows {
                    let position = startPosition + row
                    let kSlot = kv.kSlot(layer: L, position: position)
                    let vSlot = kv.vSlot(layer: L, position: position)
                    elementwise.encodeSplitQGate(commandBuffer: cb,
                                                 packed: scratch.qPacked, packedOffset: row * 2 * qDim * half,
                                                 q: qScratch, gate: attnGateScratch,
                                                 heads: cfg.numHeads, dim: headDim)
                    encodeHeadNorm(cb, x: qScratch, weight: qNormW.buffer, weightOffset: Int(qNormW.offset),
                                   out: qScratch, headDim: UInt32(headDim), numHeads: cfg.numHeads, eps: 1e-6)
                    encodeHeadNorm(cb, x: kSlot.buffer, xOffset: kSlot.offset,
                                   weight: kNormW.buffer, weightOffset: Int(kNormW.offset),
                                   out: kSlot.buffer, outOffset: kSlot.offset,
                                   headDim: UInt32(headDim), numHeads: numKV, eps: 1e-6)
                    let ropePosition = UInt32(position + Int(qwenMultimodalRopeDelta))
                    rope.encodeNeoxSubdim(commandBuffer: cb, data: qScratch, position: ropePosition,
                                          headDim: UInt32(headDim), numHeads: UInt32(cfg.numHeads),
                                          rotaryDim: rotaryDim, theta: Float(cfg.fullRopeTheta))
                    rope.encodeNeoxSubdim(commandBuffer: cb, data: kSlot.buffer, dataOffset: kSlot.offset,
                                          position: ropePosition, headDim: UInt32(headDim),
                                          numHeads: UInt32(numKV), rotaryDim: rotaryDim,
                                          theta: Float(cfg.fullRopeTheta))
                    let attnOffset = row * qDim * half
                    if let qsa = qwenSparseAttention {
                        try qsa.encode(commandBuffer: cb, model: model, layer: L,
                                       projected: scratch.qsaProjected,
                                       projectedOffset: row * projectionRows * half,
                                       start: position, tokens: 1, positions: nil,
                                       ropeDelta: qwenMultimodalRopeDelta,
                                       q: qScratch, k: kSlot.buffer, v: vSlot.buffer,
                                       out: scratch.attn, outOffset: attnOffset)
                    }
                    if qwenSparseAttention?.usesSparseAttention(endPosition: position + 1) != true {
                        attention.encodeFull(commandBuffer: cb, q: qScratch,
                                             k: kSlot.buffer, kOffset: 0, v: vSlot.buffer, vOffset: 0,
                                             out: scratch.attn, outOffset: attnOffset,
                                             headDim: UInt32(headDim), numQHeads: UInt32(cfg.numHeads),
                                             numKVHeads: UInt32(numKV), seqLen: UInt32(position + 1),
                                             scale: Float(cfg.attentionScale))
                    }
                    elementwise.encodeSigmoidGateMul(commandBuffer: cb, out: scratch.attn, outOffset: attnOffset,
                                                     gate: attnGateScratch, count: qDim)
                }
                hcGEMVRows(cb, o, rows: rows, x: scratch.attn, xStride: qDim,
                           y: scratch.branch, yStride: D, m: D, n: qDim)
            }
            if HyperConnection.fuseInjectNormEnabled {
                try encodeHyperConnectionReadRows(cb, scratch: scratch, slot: .feedForward, layer: L,
                                                  rows: rows, mixedOut: scratch.ffnInput,
                                                  injectOut: scratch.inject,
                                                  injectBranch: (scratch.branch, scratch.attnInject))
            } else {
                encodeHyperConnectionWriteRows(cb, scratch: scratch, rows: rows,
                                               branch: scratch.branch, gates: scratch.attnInject)
                try encodeHyperConnectionReadRows(cb, scratch: scratch, slot: .feedForward, layer: L,
                                                  rows: rows, mixedOut: scratch.ffnInput,
                                                  injectOut: scratch.inject)
            }
            if !moe.encodeRouterGemma4Rows(commandBuffer: cb,
                    weights: routerW.buffer, weightsOffset: Int(routerW.offset),
                    scales: routerW.buffer, scalesOffset: Int(routerW.scaleOffset),
                    biases: routerW.buffer, biasesOffset: Int(routerW.biasOffset),
                    hidden: scratch.ffnInput, effectiveScale: effectiveScaleBuffers[L],
                    perExpertScale: perExpertScale.buffer,
                    perExpertScaleOffset: perExpertScale.offset,
                    logits: scratch.routerLogits,
                    outIndices: scratch.routeIDs, outWeights: scratch.routeWeights,
                    numExperts: UInt32(cfg.numExperts), d: UInt32(D), topK: UInt32(topK),
                    rowCount: rows) {
                for row in 0..<rows {
                    moe.encodeRouterGemma4(commandBuffer: cb,
                        weights: routerW.buffer, weightsOffset: Int(routerW.offset),
                        scales: routerW.buffer, scalesOffset: Int(routerW.scaleOffset),
                        biases: routerW.buffer, biasesOffset: Int(routerW.biasOffset),
                        hidden: scratch.ffnInput, hiddenOffset: row * D * half,
                        effectiveScale: effectiveScaleBuffers[L],
                        perExpertScale: perExpertScale.buffer,
                        perExpertScaleOffset: perExpertScale.offset,
                        outIndices: scratch.routeIDs,
                        outIndicesOffset: row * topK * MemoryLayout<UInt32>.stride,
                        outWeights: scratch.routeWeights,
                        outWeightsOffset: row * topK * half,
                        numExperts: UInt32(cfg.numExperts), d: UInt32(D), topK: UInt32(topK))
                }
            }
            // Lookahead, as decode does: layer L+1's router over this layer's
            // rows predicts the next layer's experts. Their reads start after
            // this layer's own, so the two never split the SSD.
            var readsAhead = false
            if verifyReadsAheadNow, L + 1 < cfg.numLayers, !model.stagesDenseLayers,
               let nextRouter = try? model.router(layer: L + 1) {
                let nextScale: (buffer: MTLBuffer, offset: Int)
                if cfg.routerScaled {
                    let view = try model.routerPerExpertScale(layer: L + 1)
                    nextScale = (view.buffer, Int(view.offset))
                } else {
                    nextScale = (onesPerExpertScale!, 0)
                }
                readsAhead = moe.encodeRouterGemma4Rows(commandBuffer: cb,
                    weights: nextRouter.buffer, weightsOffset: Int(nextRouter.offset),
                    scales: nextRouter.buffer, scalesOffset: Int(nextRouter.scaleOffset),
                    biases: nextRouter.buffer, biasesOffset: Int(nextRouter.biasOffset),
                    hidden: scratch.ffnInput, effectiveScale: effectiveScaleBuffers[L + 1],
                    perExpertScale: nextScale.buffer, perExpertScaleOffset: nextScale.offset,
                    logits: scratch.lookaheadLogits,
                    outIndices: scratch.lookaheadIDs, outWeights: scratch.lookaheadWeights,
                    numExperts: UInt32(cfg.numExperts), d: UInt32(D), topK: UInt32(topK),
                    rowCount: rows)
            }
            let waitStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            verifyCPUTrace.encode &+= waitStart - encodeStart
            try finish(cb)
            bubbleStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            verifyCPUTrace.wait &+= bubbleStart! - waitStart
            func readAheadNextLayer() throws {
                guard readsAhead, try model.routedExpertsAreMapped(layer: L + 1) else { return }
                let predictedPointer = scratch.lookaheadIDs.contents()
                    .bindMemory(to: UInt32.self, capacity: rows * topK)
                let ranks = min(topK, Self.verifyReadAheadRanks)
                let predicted = Set((0..<rows).flatMap { row in
                    (0..<ranks).map { min(Int(predictedPointer[row * topK + $0]), cfg.numExperts - 1) }
                })
                advised = predicted
                verifyAdvised &+= predicted.count
                // Storage starts the reads and the call returns; the next
                // layer's fetch reads whatever is still missing.
                if Self.verifyAsyncReadAhead {
                    try model.readAheadRoutedExperts(
                        layer: L + 1, experts: Array(predicted),
                        concurrency: 4, lowPriority: true)
                } else {
                    try model.adviseAllRoutedExperts(layer: L + 1, experts: Array(predicted))
                }
            }

            // The routes, then the experts of every row.
            let idPointer = scratch.routeIDs.contents().bindMemory(to: UInt32.self, capacity: rows * topK)
            let rowExperts: [[Int]] = (0..<rows).map { row in
                (0..<topK).map { min(Int(idPointer[row * topK + $0]), cfg.numExperts - 1) }
            }
            let routedOffsets = model.routedExpertOffsets(layer: L)
            let routedBitWidths = model.routedExpertBitWidths(layer: L)
            let mapped = try model.routedExpertsAreMapped(layer: L)
            cb = try makeCB("layer \(L) routed")
            // The shared expert needs no experts, so it is encoded first.
            try encodeSharedExpertRows(cb, scratch: scratch, layer: L, rows: rows)
            let sharedEncoded = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            if mapped {
                // Mapped experts stay where they lie, so the block binds each
                // expert once and `MoEVerifyRows` reads it once for every row
                // that routes to it, with decode's per-row arithmetic. Experts
                // already in memory go first. A tile holds at most a slot
                // count of experts, as a fetch plan does.
                let routeCount = rows * topK
                let weightPointer = scratch.routeWeights.contents()
                    .bindMemory(to: Float16.self, capacity: routeCount)
                let pairs = PrefillRouter.makeTokenExpertPairs(
                    indices: rowExperts.joined().map { UInt32($0) },
                    weights: (0..<routeCount).map { weightPointer[$0] },
                    queryCount: rows, topK: topK)
                let union = Array(Set(rowExperts.joined()))
                verifyAdvisedUsed &+= advised.intersection(union).count
                advised = []
                let missing = Set(try model.uncachedRoutedExperts(
                    layer: L, experts: union, probes: Self.verifyResidencyProbes))
                var sortKeys = model.routedExpertPhysicalOffsets(layer: L)
                for expert in missing { sortKeys[expert] |= UInt64(1) << 62 }
                let tileWidth = min(MoEVerifyRows.maxTileExperts,
                                    model.routedExpertCacheSlotCount(layer: L) ?? MoEVerifyRows.maxTileExperts)
                let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
                    pairs, queryCount: rows, topK: topK, numExperts: cfg.numExperts,
                    tileExpertCount: tileWidth, expertSortKeys: sortKeys)
                let sortedPairs = scratch.sortedPairsBuffers[L & 1]
                routes.sortedPairs.withUnsafeBufferPointer { src in
                    if let base = src.baseAddress {
                        memcpy(sortedPairs.contents(), base,
                               src.count * MemoryLayout<PrefillTokenExpertPair>.stride)
                    }
                }
                let routed = try verifyRoutedKernels()
                verifyCPUTrace.prep &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - sharedEncoded
                // The shared expert and the experts in memory go to the GPU
                // before the rest are read, so the two overlap.
                var issuedReadAhead = false
                if missing.isEmpty {
                    model.cancelRoutedExpertReadAhead(layer: L)
                    try readAheadNextLayer()
                    issuedReadAhead = true
                }
                var committedResident = !hcVerifySplitsResident
                for tile in routes.tiles {
                    let first = Int(tile.groupStart)
                    let groups = routes.groups[first..<(first + Int(tile.groupCount))]
                    let resident = groups.prefix { !missing.contains(Int($0.expert)) }.count
                    let parts = committedResident ? [groups[...]]
                        : [groups.prefix(resident), groups.dropFirst(resident)]
                    for part in parts where !part.isEmpty {
                        if !committedResident, missing.contains(Int(part.first!.expert)) {
                            cb.commit()
                            endBubble()
                            unwaited.append(cb)
                            cb = try makeCB("layer \(L) routed misses")
                            committedResident = true
                        }
                        let plan = model.mappedRoutedExpertPlan(
                            layer: L, experts: part.map { Int($0.expert) }, missing: missing)
                        let readStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                        let views = try await model.fetchRoutedExperts(plan: plan)
                        verifyCPUTrace.io &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - readStart
                        recordSpeculativeFetch(layer: L, misses: plan.misses.count, hits: plan.hits)
                        try routed.kernels.encodeTileExperts(
                            commandBuffer: cb, hidden: scratch.ffnInput, hiddenStride: D,
                            sortedPairs: sortedPairs, groups: part, views: views,
                            offsets: routedOffsets, bitWidths: routedBitWidths,
                            routeWeights: scratch.routeWeights,
                            acts: routed.acts, partials: routed.partials,
                            d: D, f: cfg.moeIntermediateSize, topK: topK)
                    }
                }
                if !issuedReadAhead {
                    model.cancelRoutedExpertReadAhead(layer: L)
                    try readAheadNextLayer()
                }
                // Decode's phase 2 starts its sum from the shared expert.
                routed.kernels.encodeReduce(
                    commandBuffer: cb, partials: routed.partials,
                    residual: cfg.hasSharedExpert ? scratch.h1 : zeroResidual,
                    residualStride: cfg.hasSharedExpert ? D : 0,
                    y: scratch.h2, d: D, topK: topK, rows: rows)
            } else {
                for row in 0..<rows {
                    // Cache slots: a row's binding is only safe until the
                    // next fetch, so each row finishes before the next reads.
                    let blobs: [TensorView]
                    if let plan = try model.planRoutedExperts(layer: L, experts: rowExperts[row]) {
                        recordSpeculativeFetch(layer: L, misses: plan.misses.count, hits: plan.hits)
                        blobs = try await model.fetchRoutedExperts(plan: plan)
                    } else {
                        blobs = try await model.fetchRoutedExperts(layer: L, experts: rowExperts[row])
                    }
                    let routedBufs = blobs.map { $0.buffer }
                    guard let argBuf = moe.makeRoutedArgumentBuffer(routedBlobs: routedBufs,
                                                                    topK: UInt32(topK)) else {
                        throw ModelError.residentBufferWrapFailed
                    }
                    moe.encodeRoutedPersistentPhase1U16Load(commandBuffer: cb,
                        routedArgBuffer: argBuf, routedBlobs: routedBufs, routedOffsets: routedOffsets,
                        x: scratch.ffnInput, xOffset: row * D * half, acts: moeActs,
                        d: UInt32(D), f: UInt32(cfg.moeIntermediateSize),
                        topK: UInt32(topK), bitWidths: routedBitWidths)
                    moe.encodeRoutedPersistentPhase2Reduce(commandBuffer: cb,
                        routedArgBuffer: argBuf, routedBlobs: routedBufs, routedOffsets: routedOffsets,
                        acts: moeActs, routingWeights: scratch.routeWeights,
                        routingWeightsOffset: row * topK * half,
                        residual: cfg.hasSharedExpert ? scratch.h1 : zeroResidual,
                        residualOffset: cfg.hasSharedExpert ? row * D * half : 0,
                        y: scratch.h2, yOffset: row * D * half,
                        d: UInt32(D), f: UInt32(cfg.moeIntermediateSize),
                        topK: UInt32(topK), bitWidths: routedBitWidths)
                    try withExtendedLifetime(blobs) { try finish(cb) }
                    cb = try makeCB("layer \(L) routed row \(row + 1)")
                }
            }
            encodeHyperConnectionWriteRows(cb, scratch: scratch, rows: rows,
                                           branch: scratch.h2, gates: scratch.inject)
            if let sink = debugChunkLayerSink {
                try finish(cb)
                let pointer = scratch.hidden.contents().advanced(by: (rows - 1) * residualBytes)
                    .assumingMemoryBound(to: Float16.self)
                sink(L, (0..<(streams * D)).map { Float(pointer[$0]) })
                cb = try makeCB("layer \(L + 1)")
            }
            // The routed work goes ahead while the next layer is encoded, and
            // a layer costs one wait.
            if L + 1 < cfg.numLayers {
                cb.commit()
                endBubble()
                unwaited.append(cb)
                cb = try makeCB("layer \(L + 1)")
            }
        }

        // The final mixer, then the head over the whole block.
        if let mtpTap, let blit = cb.makeBlitCommandEncoder() {
            let slots = Self.mtpTapRows
            let rowBytes = residualBytes
            for row in max(0, rows - slots)..<rows {
                let position = startPosition + row
                blit.copy(from: scratch.hidden, sourceOffset: row * residualBytes,
                          to: mtpTap, destinationOffset: (position % slots) * rowBytes, size: rowBytes)
                mtpTapPositions[position % slots] = position
            }
            blit.endEncoding()
        }
        if let targets {
            try encodeHyperConnectionReadRows(cb, scratch: scratch, slot: .attention, layer: nil,
                                              rows: rows, mixedOut: scratch.mixed, injectOut: nil)
            let lm = model.lmHead
            let vocab = cfg.vocabSize
            // A sampled request takes every row's logits; decode's logits
            // head is this same GEMV, so they are decode's bits.
            hcGEMVRows(cb, lm, rows: rows, x: scratch.mixed, xStride: D,
                       y: rowLogits ?? scratch.logits, yStride: vocab, m: vocab, n: D)
            if rowLogits == nil {
                for row in 0..<rows {
                    greedyArgmax.encode(commandBuffer: cb, values: scratch.logits,
                                        valuesOffset: row * vocab * half, count: vocab,
                                        output: targets, outputOffset: row * MemoryLayout<UInt32>.stride)
                }
            }
        }
        try finish(cb)
        kv.advance(by: rows)
        if journals { scratch.journalRows = rows }
    }

    /// Decode's gated shared expert for every row: `ffnInput` rows in, `h1`
    /// rows out, its projections read once per block.
    private func encodeSharedExpertRows(_ cb: MTLCommandBuffer, scratch: HyperConnectionVerifyScratch,
                                        layer L: Int, rows: Int) throws {
        guard let sharedProj = sharedExpertProjections[L] else { return }
        try encodeSharedExpertRows(cb, scratch: scratch, projections: sharedProj, rows: rows)
    }

    private func encodeSharedExpertRows(_ cb: MTLCommandBuffer, scratch: HyperConnectionVerifyScratch,
                                        projections sharedProj: LayerSharedExpertProjections,
                                        rows: Int) throws {
        let D = cfg.hiddenSize
        let half = MemoryLayout<Float16>.stride
        let shared = rows >= 2 && verifySharedWeightReads ? try self.shared.encodeRows(
            commandBuffer: cb, x: scratch.ffnInput, xOffset: 0, xStride: D,
            gate: sharedProj.gate, up: sharedProj.up, down: sharedProj.down,
            y: scratch.h1, yOffset: 0, yStride: D,
            scratchGate: scratch.sharedGate, scratchGateOffset: 0,
            scratchUp: scratch.sharedUp, scratchUpOffset: 0,
            scratchAct: scratch.sharedAct, scratchActOffset: 0, rowCount: rows) : false
        if !shared {
            for row in 0..<rows {
                try self.shared.encode(commandBuffer: cb, x: scratch.ffnInput, xOffset: row * D * half,
                                       gate: sharedProj.gate, up: sharedProj.up, down: sharedProj.down,
                                       y: scratch.h1, yOffset: row * D * half,
                                       scratchGate: denseScratchGate, scratchUp: denseScratchUp,
                                       scratchAct: denseScratchAct)
            }
        }
        if cfg.sharedExpertGated {
            let gateView = sharedProj.scalarGate!
            int8ScalarGate!.encodeScalarGateRows(
                commandBuffer: cb,
                weights: gateView.buffer, weightsOffset: Int(gateView.offset),
                scales: gateView.buffer, scalesOffset: Int(gateView.scaleOffset),
                biases: gateView.buffer, biasesOffset: Int(gateView.biasOffset),
                x: scratch.ffnInput, y: scratch.scalarGate,
                rows: UInt32(rows), n: UInt32(D), xStride: UInt32(D))
            elementwise!.encodeSigmoidScalarMulRows(
                commandBuffer: cb,
                y: scratch.h1,
                gate: scratch.scalarGate,
                rows: rows, width: D)
        }
    }

    /// After a rewind to the block's start, brings GDN and the n-gram history
    /// forward over the first `accepted.count` rows of the last verification
    /// block. GDN reruns the saved projections through the same kernels the
    /// block used; the history is the copy taken after the last accepted row.
    func replayHyperConnectionJournal(accepted: [Int32]) throws {
        guard let scratch = hcVerify, accepted.count <= scratch.journalRows,
              let cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        let count = accepted.count
        if let gdn, let gdnState, let journal = scratch.gdnJournal {
            for layer in 0..<cfg.numLayers where cfg.layerIsLinear(layer) {
                let convW = try model.linearConv1d(layer: layer)
                let aLog = try model.linearALog(layer: layer)
                let dtBias = try model.linearDtBias(layer: layer)
                let offsets = scratch.gdnOffsets(layer: layer, config: cfg)
                let tail = gdnState.convTailBuffer(layer: layer)
                gdn.encodeConvPrefill(commandBuffer: cb, tail: tail,
                                      qkvRows: journal, qkvRowsOffset: offsets.qkv,
                                      convWeight: convW.buffer, convWeightOffset: Int(convW.offset),
                                      out: scratch.gdnConvOut, rows: count, decodeOrder: true)
                gdn.encodeConvTailUpdate(commandBuffer: cb, tail: tail,
                                         qkvRows: journal, qkvRowsOffset: offsets.qkv, rows: count)
                gdn.encodeQKNorm(commandBuffer: cb, convOut: scratch.gdnConvOut, rows: count)
                gdn.encodeDeltaStepPrefill(commandBuffer: cb, convOut: scratch.gdnConvOut,
                                           aProj: journal, aProjOffset: offsets.a,
                                           bProj: journal, bProjOffset: offsets.b,
                                           aLog: aLog.buffer, aLogOffset: Int(aLog.offset),
                                           dtBias: dtBias.buffer, dtBiasOffset: Int(dtBias.offset),
                                           state: gdnState.stateBuffer(layer: layer),
                                           y: scratch.gdnY, rows: count)
            }
        }
        if let history = pleConvHistory, let saved = scratch.ngramHistory,
           let blit = cb.makeBlitCommandEncoder() {
            blit.copy(from: saved, sourceOffset: (count - 1) * history.length,
                      to: history, destinationOffset: 0, size: history.length)
            blit.endEncoding()
        }
        cb.commit()
        try waitForCompletion(cb)
        scratch.journalRows = 0
        if let ngramRows {
            ngramContext = ngramRows.rows(for: accepted, context: ngramContext).nextContext
        }
    }

    /// Test-only: the logits a verification block's head wrote for `row`.
    func debugHyperConnectionVerifyLogits(row: Int) -> [Float16]? {
        guard let scratch = hcVerify, row < scratch.rows else { return nil }
        let vocab = cfg.vocabSize
        let pointer = scratch.logits.contents().advanced(by: row * vocab * MemoryLayout<Float16>.stride)
            .assumingMemoryBound(to: Float16.self)
        return Array(UnsafeBufferPointer(start: pointer, count: vocab))
    }
}

// MARK: - Qwen 4 multi-token prediction

extension RealForwardRunner {
    func makeQwen4Drafter(url: URL) throws -> Qwen4MTPDrafter {
        let shape = Qwen4MTPHeadWeights.Shape(
            hidden: cfg.hiddenSize, heads: cfg.numHeads, kvHeads: cfg.numFullKVHeads,
            headDim: cfg.fullHeadDim, streams: cfg.hyperConnection.streamCount,
            lowRank: cfg.hyperConnection.lowRank, experts: cfg.numExperts, topK: cfg.topKExperts,
            expertIntermediate: cfg.moeIntermediateSize, sharedIntermediate: cfg.intermediateSize,
            groupSize: cfg.int4GroupSize)
        let weights = try Qwen4MTPHeadWeights(url: url, device: ctx.device, shape: shape,
                                              expertSlots: MoEVerifyRows.maxTileExperts)
        return try Qwen4MTPDrafter(device: ctx.device, config: cfg, weights: weights)
    }

    /// The pending token, then drafts from the head. Catch-up rows run from
    /// the first position the head has not seen (or the oldest one whose
    /// target streams are still tapped) to the pending token's position,
    /// each pairing its token with the target's streams at the position
    /// before. Each further step feeds the last step's token and the head's
    /// own streams back in.
    func proposeQwen4Drafts(_ drafter: Qwen4MTPDrafter, history: [Int32], maxTokens: Int,
                            position: Int) async throws -> DraftProposal {
        guard maxTokens >= 2, let tap = mtpTap, position >= 1, history.count == position,
              kv?.position == position else {
            return DraftProposal(tokenIDs: [])
        }
        let slots = Self.mtpTapRows
        func tapped(_ p: Int) -> Bool { p >= 0 && mtpTapPositions[p % slots] == p }
        guard tapped(position - 1) else {
            drafter.reset()
            return DraftProposal(tokenIDs: [])
        }
        var first = max(drafter.validEnd ?? 0, position - Qwen4MTPDrafter.maximumRows + 1, 1)
        var probe = position - 1
        while probe >= first - 1, probe >= 0, tapped(probe) { probe -= 1 }
        first = min(max(first, probe + 2), position)
        let pending = Int32(bitPattern: lastGreedyToken)
        let tokens = Array(history[first..<position]) + [pending]
        let chainSteps = min(maxTokens - 2, Qwen4MTPDrafter.maximumDrafts - 1)
        drafter.beginDraft(first: first, lastPosition: position + chainSteps)
        let draftStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let readsBefore = drafter.weights.experts.reads
        drafter.weights.experts.bindNanos = 0
        defer {
            if Self.traceVerifyGPU {
                FileHandle.standardError.write(Data(String(format: "[qwen4 draft rows=%d steps=%d wall=%.2fms bind=%.2fms reads=%d]\n",
                    tokens.count, chainSteps + 1,
                    Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - draftStart) / 1e6,
                    Double(drafter.weights.experts.bindNanos) / 1e6,
                    drafter.weights.experts.reads - readsBefore).utf8))
            }
        }

        let pointer = drafter.tokens.contents().assumingMemoryBound(to: Int32.self)
        for (index, token) in tokens.enumerated() { pointer[index] = token }
        guard let copy = ctx.queue.makeCommandBuffer(), let blit = copy.makeBlitCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        copy.label = "Qwen 4 MTP streams"
        let rowBytes = mtpTapWidth * MemoryLayout<Float16>.stride
        for (row, p) in (first...position).enumerated() {
            blit.copy(from: tap, sourceOffset: ((p - 1) % slots) * rowBytes,
                      to: drafter.targetStreams, destinationOffset: row * rowBytes, size: rowBytes)
        }
        blit.endEncoding()
        copy.commit()

        var last = try await runQwen4MTPRows(drafter, rows: tokens.count, first: first,
                                             tokens: drafter.tokens, tokensOffset: 0,
                                             previous: drafter.targetStreams, step: 0)
        drafter.finishCatchUp(end: position + 1)
        for step in stride(from: 1, through: chainSteps, by: 1) {
            last = try await runQwen4MTPRows(drafter, rows: 1, first: position + step,
                                             tokens: drafter.drafted, tokensOffset: (step - 1) * 4,
                                             previous: drafter.chainStreams, step: step)
        }
        waitUntilCompleted(last)
        try checkCommandBufferError(last)
        let values = drafter.drafted.contents().assumingMemoryBound(to: Int32.self)
        let drafts = (0...chainSteps).map { values[$0] }
        guard drafts.allSatisfy({ $0 >= 0 && Int($0) < cfg.vocabSize }) else {
            drafter.reset()
            return DraftProposal(tokenIDs: [])
        }
        return DraftProposal(tokenIDs: [pending] + drafts)
    }

    /// The head's layer over `rows` positions from `first`: tokens are Int32
    /// at `tokensOffset` of `tokens`, and `previous` holds each row's input
    /// streams. Writes the last row's greedy token to `drafted[step]` and its
    /// streams to `chainStreams`. Waits once, for the routes; returns the
    /// last command buffer, committed.
    private func runQwen4MTPRows(_ drafter: Qwen4MTPDrafter, rows: Int, first: Int,
                                 tokens: MTLBuffer, tokensOffset: Int,
                                 previous: MTLBuffer, step: Int) async throws -> MTLCommandBuffer {
        guard let moe, let elementwise, let rope, let attnGateScratch, let hc = hyperConnection,
              (1...Qwen4MTPDrafter.maximumRows).contains(rows) else {
            throw ModelError.residentBufferWrapFailed
        }
        let w = drafter.weights
        let scratch = drafter.scratch
        let D = cfg.hiddenSize
        let streams = cfg.hyperConnection.streamCount
        let stacked = streams * D
        let half = MemoryLayout<Float16>.stride
        let headDim = cfg.fullHeadDim
        let heads = cfg.numHeads
        let kvHeads = cfg.numFullKVHeads
        let qDim = heads * headDim
        let kvDim = kvHeads * headDim
        let topK = cfg.topKExperts
        let eps: Float = 1e-6
        let slot = first - drafter.base
        precondition(slot >= 0 && slot + rows <= Qwen4MTPDrafter.window)
        func makeCB(_ label: String) throws -> MTLCommandBuffer {
            guard let cb = ctx.queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
            SharedComputeEncoding.share(cb)
            cb.label = "Qwen 4 MTP " + label
            return cb
        }

        // The head's input streams: per stream, the projected normed target
        // stream plus the projected normed embedding.
        var cb = try makeCB("step \(step) layer")
        let emb = model.embedding
        prefillEmbed.encode(commandBuffer: cb,
                            table: emb.buffer, tableOffset: Int(emb.offset),
                            scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                            biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                            tokens: tokens, tokensOffset: tokensOffset, out: drafter.embedded,
                            t: UInt32(rows), d: UInt32(D),
                            outScale: cfg.embeddingScaledBySqrtHidden ? Float(D).squareRoot() : 1,
                            outStrideElements: UInt32(D))
        hc.encodeGroupedNormRows(commandBuffer: cb, x: drafter.embedded,
                                 weight: w.embeddingNorm.buffer, weightOffset: Int(w.embeddingNorm.offset),
                                 out: drafter.embeddingNormed, hiddenSize: D, streamCount: 1,
                                 rowCount: rows, eps: eps)
        hcGEMVRows(cb, w.embeddingProjection.view, rows: rows, x: drafter.embeddingNormed, xStride: D,
                   y: drafter.embeddingProjected, yStride: D, m: D, n: D)
        hc.encodeGroupedNormRows(commandBuffer: cb, x: previous,
                                 weight: w.hiddenNorm.buffer, weightOffset: Int(w.hiddenNorm.offset),
                                 out: drafter.streamsNormed, hiddenSize: D, streamCount: streams,
                                 rowCount: rows, eps: eps)
        for chunk in stride(from: 0, to: rows * streams, by: 8) {
            let count = min(8, rows * streams - chunk)
            hcGEMVRows(cb, w.hiddenProjection.view, rows: count,
                       x: drafter.streamsNormed, xOffset: chunk * D * half, xStride: D,
                       y: scratch.hidden, yOffset: chunk * D * half, yStride: D, m: D, n: D)
        }
        hc.encodeInjectRows(commandBuffer: cb, hyper: scratch.hidden, branch: drafter.embeddingProjected,
                            injectionRaw: drafter.unitGates, hiddenSize: D, streamCount: streams,
                            rowCount: rows)

        // Gated full attention over the head's own KV window.
        try encodeHyperConnectionReadRows(cb, scratch: scratch, views: w.attentionRead, rows: rows,
                                          mixedOut: scratch.mixed, injectOut: scratch.attnInject)
        hcGEMVRows(cb, w.q.view, rows: rows, x: scratch.mixed, xStride: D,
                   y: scratch.qPacked, yStride: 2 * qDim, m: 2 * qDim, n: D)
        hcGEMVRows(cb, w.k.view, rows: rows, x: scratch.mixed, xStride: D,
                   y: drafter.keys, yOffset: slot * kvDim * half, yStride: kvDim, m: kvDim, n: D)
        hcGEMVRows(cb, w.v.view, rows: rows, x: scratch.mixed, xStride: D,
                   y: drafter.values, yOffset: slot * kvDim * half, yStride: kvDim, m: kvDim, n: D)
        let rotaryDim = UInt32(Double(headDim) * cfg.partialRotaryFactor)
        for row in 0..<rows {
            let keyOffset = (slot + row) * kvDim * half
            let attnOffset = row * qDim * half
            elementwise.encodeSplitQGate(commandBuffer: cb, packed: scratch.qPacked,
                                         packedOffset: row * 2 * qDim * half,
                                         q: qScratch, gate: attnGateScratch, heads: heads, dim: headDim)
            encodeHeadNorm(cb, x: qScratch, weight: w.qNorm.buffer, weightOffset: Int(w.qNorm.offset),
                           out: qScratch, headDim: UInt32(headDim), numHeads: heads, eps: eps)
            encodeHeadNorm(cb, x: drafter.keys, xOffset: keyOffset,
                           weight: w.kNorm.buffer, weightOffset: Int(w.kNorm.offset),
                           out: drafter.keys, outOffset: keyOffset,
                           headDim: UInt32(headDim), numHeads: kvHeads, eps: eps)
            let ropePosition = UInt32(first + row + Int(qwenMultimodalRopeDelta))
            rope.encodeNeoxSubdim(commandBuffer: cb, data: qScratch, position: ropePosition,
                                  headDim: UInt32(headDim), numHeads: UInt32(heads),
                                  rotaryDim: rotaryDim, theta: Float(cfg.fullRopeTheta))
            rope.encodeNeoxSubdim(commandBuffer: cb, data: drafter.keys, dataOffset: keyOffset,
                                  position: ropePosition, headDim: UInt32(headDim),
                                  numHeads: UInt32(kvHeads), rotaryDim: rotaryDim,
                                  theta: Float(cfg.fullRopeTheta))
            attention.encodeFull(commandBuffer: cb, q: qScratch,
                                 k: drafter.keys, kOffset: 0, v: drafter.values, vOffset: 0,
                                 out: scratch.attn, outOffset: attnOffset,
                                 headDim: UInt32(headDim), numQHeads: UInt32(heads),
                                 numKVHeads: UInt32(kvHeads), seqLen: UInt32(slot + row + 1),
                                 scale: Float(cfg.attentionScale))
            elementwise.encodeSigmoidGateMul(commandBuffer: cb, out: scratch.attn, outOffset: attnOffset,
                                             gate: attnGateScratch, count: qDim)
        }
        hcGEMVRows(cb, w.o.view, rows: rows, x: scratch.attn, xStride: qDim,
                   y: scratch.branch, yStride: D, m: D, n: qDim)
        encodeHyperConnectionWriteRows(cb, scratch: scratch, rows: rows,
                                       branch: scratch.branch, gates: scratch.attnInject)

        // The MoE block's input and routes.
        try encodeHyperConnectionReadRows(cb, scratch: scratch, views: w.feedForwardRead, rows: rows,
                                          mixedOut: scratch.ffnInput, injectOut: scratch.inject)
        let router = w.router.view
        if !moe.encodeRouterGemma4Rows(commandBuffer: cb,
                weights: router.buffer, weightsOffset: Int(router.offset),
                scales: router.buffer, scalesOffset: Int(router.scaleOffset),
                biases: router.buffer, biasesOffset: Int(router.biasOffset),
                hidden: scratch.ffnInput, effectiveScale: effectiveScaleBuffers[0],
                perExpertScale: onesPerExpertScale!, perExpertScaleOffset: 0,
                logits: scratch.routerLogits,
                outIndices: scratch.routeIDs, outWeights: scratch.routeWeights,
                numExperts: UInt32(cfg.numExperts), d: UInt32(D), topK: UInt32(topK),
                rowCount: rows) {
            for row in 0..<rows {
                moe.encodeRouterGemma4(commandBuffer: cb,
                    weights: router.buffer, weightsOffset: Int(router.offset),
                    scales: router.buffer, scalesOffset: Int(router.scaleOffset),
                    biases: router.buffer, biasesOffset: Int(router.biasOffset),
                    hidden: scratch.ffnInput, hiddenOffset: row * D * half,
                    effectiveScale: effectiveScaleBuffers[0],
                    perExpertScale: onesPerExpertScale!, perExpertScaleOffset: 0,
                    outIndices: scratch.routeIDs,
                    outIndicesOffset: row * topK * MemoryLayout<UInt32>.stride,
                    outWeights: scratch.routeWeights, outWeightsOffset: row * topK * half,
                    numExperts: UInt32(cfg.numExperts), d: UInt32(D), topK: UInt32(topK))
            }
        }
        cb.commit()
        waitUntilCompleted(cb)
        try checkCommandBufferError(cb)

        // Shared expert, routed experts (read into the head's slots a tile at
        // a time), then the write back into the streams.
        cb = try makeCB("step \(step) experts")
        func sharedProjection(_ view: TensorView) -> SharedExpertProjection {
            SharedExpertProjection(weights: view.buffer, scales: view.buffer, biases: view.buffer,
                                   weightsOffset: Int(view.offset), scalesOffset: Int(view.scaleOffset),
                                   biasesOffset: Int(view.biasOffset), rows: view.shape.0, cols: view.shape.1)
        }
        try encodeSharedExpertRows(cb, scratch: scratch, projections: LayerSharedExpertProjections(
            gate: sharedProjection(w.sharedGate.view), up: sharedProjection(w.sharedUp.view),
            down: sharedProjection(w.sharedDown.view), postF1: nil,
            scalarGate: w.sharedScalarGate.view), rows: rows)
        let routeCount = rows * topK
        let idPointer = scratch.routeIDs.contents().bindMemory(to: UInt32.self, capacity: routeCount)
        let weightPointer = scratch.routeWeights.contents().bindMemory(to: Float16.self, capacity: routeCount)
        let pairs = PrefillRouter.makeTokenExpertPairs(
            indices: (0..<routeCount).map { min(idPointer[$0], UInt32(cfg.numExperts - 1)) },
            weights: (0..<routeCount).map { weightPointer[$0] },
            queryCount: rows, topK: topK)
        let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
            pairs, queryCount: rows, topK: topK, numExperts: cfg.numExperts,
            tileExpertCount: w.experts.slotCount)
        guard let sortedPairs = routes.sortedPairs.withUnsafeBufferPointer({
            ctx.device.makeBuffer(bytes: $0.baseAddress!,
                                  length: $0.count * MemoryLayout<PrefillTokenExpertPair>.stride,
                                  options: .storageModeShared)
        }) else { throw ModelError.residentBufferWrapFailed }
        let routed = try verifyRoutedKernels()
        for (index, tile) in routes.tiles.enumerated() {
            if index > 0 {
                // The next tile reuses the slots this one reads.
                cb.commit()
                waitUntilCompleted(cb)
                try checkCommandBufferError(cb)
                cb = try makeCB("step \(step) experts tile \(index)")
            }
            let groupStart = Int(tile.groupStart)
            let groups = routes.groups[groupStart..<(groupStart + Int(tile.groupCount))]
            let views = try w.experts.bind(groups.map { Int($0.expert) })
            try routed.kernels.encodeTileExperts(
                commandBuffer: cb, hidden: scratch.ffnInput, hiddenStride: D,
                sortedPairs: sortedPairs, groups: groups, views: views,
                offsets: model.routedExpertOffsets(layer: 0),
                bitWidths: model.routedExpertBitWidths(layer: 0),
                routeWeights: scratch.routeWeights, acts: routed.acts, partials: routed.partials,
                d: D, f: cfg.moeIntermediateSize, topK: topK)
        }
        routed.kernels.encodeReduce(commandBuffer: cb, partials: routed.partials,
                                    residual: scratch.h1, residualStride: D,
                                    y: scratch.h2, d: D, topK: topK, rows: rows)
        encodeHyperConnectionWriteRows(cb, scratch: scratch, rows: rows,
                                       branch: scratch.h2, gates: scratch.inject)

        // The last row: its streams for the next step, then the head's mixer
        // and the target's LM head.
        guard let blit = cb.makeBlitCommandEncoder() else { throw ModelError.residentBufferWrapFailed }
        blit.copy(from: scratch.hidden, sourceOffset: (rows - 1) * stacked * half,
                  to: drafter.chainStreams, destinationOffset: 0, size: stacked * half)
        blit.endEncoding()
        try encodeHyperConnectionReadRows(cb, scratch: scratch, views: w.mixer, rows: rows,
                                          mixedOut: scratch.mixed, injectOut: nil)
        let lm = model.lmHead
        let vocab = cfg.vocabSize
        int4.encode(commandBuffer: cb,
                    weights: lm.buffer, weightsOffset: Int(lm.offset),
                    scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                    biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                    x: scratch.mixed, xOffset: (rows - 1) * D * half,
                    y: scratch.logits, m: UInt32(vocab), n: UInt32(D))
        greedyArgmax.encode(commandBuffer: cb, values: scratch.logits, count: vocab,
                            output: drafter.drafted, outputOffset: step * MemoryLayout<UInt32>.stride)
        cb.commit()
        return cb
    }
}
