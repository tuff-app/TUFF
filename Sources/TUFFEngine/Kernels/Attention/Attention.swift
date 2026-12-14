import Foundation
import Metal


struct AttentionSplitGeometry: Sendable, Equatable {
    let effectiveLength: Int
    let numChunks: Int
    let chunkLength: Int
    let partialThreadgroups: Int
    let useSWAGroupedPartial: Bool
    /// One SIMD group per query head, one threadgroup per (KV head, chunk).
    let useSIMDPerHeadPartial: Bool
    /// Threads in each pass-1 threadgroup.
    let partialThreadgroupWidth: Int
}


/// Swift wrapper for sliding-window and full-causal decode attention.
///
/// The kernels assume a single decoded query token (`M_q = 1`) and a
/// contiguous KV cache of length `seqLen`. The MPP-tensor-core prefill path
/// (`M_q > 1`) is separate.
///
/// Buffer contracts (FP16 throughout):
///   - `q`   : `[numQHeads, headDim]`
///   - `k`   : `[seqLen, numKVHeads, headDim]`
///   - `v`   : same shape as `k`. Full-layer K and V must remain distinct after
///             their separate per-head normalization and RoPE paths.
///   - `out` : `[numQHeads, headDim]`
final class Attention {
    private let ctx: MetalContext
    private let specializeCombine: Bool
    private let vectorLoads: Bool
    private let psoPartial: MTLComputePipelineState
    private let psoGQAPartial: MTLComputePipelineState
    private let psoCombine: MTLComputePipelineState
    private let psoPartialSWA: MTLComputePipelineState
    private let psoPartialFull: MTLComputePipelineState
    private let psoGQAPartialSWA: MTLComputePipelineState
    private let psoGQAPartialSWAChunks16: MTLComputePipelineState
    private let psoPartialFullChunks16: MTLComputePipelineState
    private let psoCombineSWA: MTLComputePipelineState
    private let psoCombineFull: MTLComputePipelineState
    private let psoCombineSWAChunks16: MTLComputePipelineState
    private let psoCombineFullChunks16: MTLComputePipelineState
    private let psoSIMDPartial: MTLComputePipelineState
    private var psoSIMDPartialSpecialized: [SIMDPartialShape: MTLComputePipelineState] = [:]
    private let specializedLock = NSLock()

    struct SIMDPartialShape: Hashable {
        var headDim: UInt32
        var numQHeads: UInt32
        var numKVHeads: UInt32
        var numChunks: UInt32
        var ringCapacity: UInt32
        var vectorLoads: Bool
    }

    /// Most query heads one SIMD-per-head threadgroup serves; it gives each
    /// query head one of the threadgroup's SIMD groups. Mirrors
    /// `kAttnSimdMaxQPerKV` in attention.metal.
    static let maxSIMDPerHeadQPerKV = 8

    /// How many threadgroups split one KV head's query heads, or nil when the
    /// heads cannot be divided into equal blocks of at most
    /// `maxSIMDPerHeadQPerKV`. 16 heads (Gemma 4 12B full layers) are two
    /// blocks of 8; 12 (Qwen 3.8 Flash Next) are two blocks of 6.
    static func simdPerHeadBlocks(qPerKV: Int) -> Int? {
        guard qPerKV > 0 else { return nil }
        let blocks = (qPerKV + maxSIMDPerHeadQPerKV - 1) / maxSIMDPerHeadQPerKV
        return qPerKV % blocks == 0 ? blocks : nil
    }


    /// Mirrors `kAttnThreads` in `attention.metal`. The kernel was authored
    /// with a hardcoded 256-thread group so its threadgroup-memory scratch
    /// (q_smem[512] + reduce[8] + bcast) sizes are correct.
    static let threadsPerGroup: Int = 256

    /// Project ceilings for the split-KV partial scratch. `kAttnMaxHeadDim` in
    /// attention.metal is 512; GPT-OSS has 64 Q heads; `maxChunks` bounds the
    /// split factor (and therefore the largest scratch: 64·64·512 FP32 ≈ 8 MB).
    static let maxQHeads = 64
    static let maxHeadDim = 512
    static let maxChunks = 64
    /// Full attention uses 16 base chunks by default.
    private static let defaultFullChunks = 16
    private static let defaultGQASWAChunks = 8

    // Partial state written by pass 1, read by pass 2. One shared allocation:
    // attention runs once per layer, serially, and pass 2 hazard-tracks pass 1
    // within the same command buffer — no race (mirrors MoE.routerLogits).
    private let mPartial: MTLBuffer
    private let dPartial: MTLBuffer
    private let oPartial: MTLBuffer

    init(context: MetalContext,
         environment: [String: String] = ProcessInfo.processInfo.environment) throws {
        specializeCombine = environment["TUFF_ATTENTION_SPECIALIZE_COMBINE"] != "0"
        vectorLoads = environment["TUFF_ATTENTION_VECTOR_LOADS"] != "0"
        self.ctx = context
        self.psoPartial = try context.pipeline("attention_decode_partial")
        self.psoSIMDPartial = try context.pipeline("attention_decode_simd_partial")
        self.psoGQAPartial = try context.pipeline("attention_decode_gqa_swa_partial")
        self.psoCombine = try context.pipeline("attention_decode_combine")
        self.psoPartialSWA = try Self.specializedPipeline(context,
                                                          "attention_decode_partial",
                                                          headDim: 256,
                                                          numQHeads: 16,
                                                          numKVHeads: 8)
        self.psoPartialFull = try Self.specializedPipeline(context,
                                                           "attention_decode_partial",
                                                           headDim: 512,
                                                           numQHeads: 16,
                                                           numKVHeads: 2)
        self.psoGQAPartialSWA = try Self.specializedPipeline(context,
                                                             "attention_decode_gqa_swa_partial",
                                                             headDim: 256,
                                                             numQHeads: 16,
                                                             numKVHeads: 8)
        self.psoGQAPartialSWAChunks16 = try Self.specializedPipeline(context,
                                                                     "attention_decode_gqa_swa_partial",
                                                                     headDim: 256,
                                                                     numQHeads: 16,
                                                                     numKVHeads: 8,
                                                                     numChunks: 16)
        self.psoPartialFullChunks16 = try Self.specializedPipeline(context,
                                                                   "attention_decode_partial",
                                                                   headDim: 512,
                                                                   numQHeads: 16,
                                                                   numKVHeads: 2,
                                                                   numChunks: 16)
        self.psoCombineSWA = try Self.specializedPipeline(context,
                                                          "attention_decode_combine",
                                                          headDim: 256,
                                                          numQHeads: 16,
                                                          numKVHeads: 8)
        self.psoCombineFull = try Self.specializedPipeline(context,
                                                           "attention_decode_combine",
                                                           headDim: 512,
                                                           numQHeads: 16,
                                                           numKVHeads: 2)
        self.psoCombineSWAChunks16 = try Self.specializedPipeline(context,
                                                                  "attention_decode_combine",
                                                                  headDim: 256,
                                                                  numQHeads: 16,
                                                                  numKVHeads: 8,
                                                                  numChunks: 16)
        self.psoCombineFullChunks16 = try Self.specializedPipeline(context,
                                                                   "attention_decode_combine",
                                                                   headDim: 512,
                                                                   numQHeads: 16,
                                                                   numKVHeads: 2,
                                                                   numChunks: 16)
        let md = Self.maxQHeads * Self.maxChunks
        guard let m = context.device.makeBuffer(length: md * MemoryLayout<Float>.size,
                                                options: .storageModeShared),
	              let d = context.device.makeBuffer(length: md * MemoryLayout<Float>.size,
	                                                options: .storageModeShared),
	              let o = context.device.makeBuffer(length: md * Self.maxHeadDim * MemoryLayout<Float>.size,
	                                                options: .storageModeShared) else {
            throw MetalError.missingFunction("attention split-KV scratch")
        }
        self.mPartial = m; self.dPartial = d; self.oPartial = o
    }

    /// Number of K/V chunks for a range of `effLen` positions — the split
    /// factor used by the production split path.
    static func chunkCount(effLen: Int, preferGQASWA: Bool = false) -> Int {
        let eff = max(1, effLen)
        let defaultChunks = preferGQASWA ? defaultGQASWAChunks : defaultFullChunks
        return max(1, min(defaultChunks, min(maxChunks, eff)))
    }

    static func splitGeometry(numQHeads: UInt32,
                                     numKVHeads: UInt32,
                                     seqLen: UInt32,
                                     kvStart: UInt32,
                                     preferGQASWA: Bool,
                                     headDim: UInt32 = 0) -> AttentionSplitGeometry {
        let qPerKV = Int(numQHeads / numKVHeads)
        // The SIMD-per-head kernel is the default wherever its shape rules
        // hold: it drops the per-position threadgroup barriers and lets the
        // query heads of one KV head share their K/V reads.
        let simdBlocks = Self.simdPerHeadBlocks(qPerKV: qPerKV)
        let useSIMDPerHead = headDim > 0
            && headDim % 32 == 0
            && Int(headDim) <= maxHeadDim
            && numQHeads % numKVHeads == 0
            && simdBlocks != nil
        let useSWAGQAPartial = !useSIMDPerHead && preferGQASWA && qPerKV <= 2
        let effectiveLength = Int(seqLen) - Int(kvStart)
        let baseChunks = Self.chunkCount(effLen: effectiveLength,
                                         preferGQASWA: useSWAGQAPartial)
        // Splitting the KV range further to raise the threadgroup count was
        // measured on E2B and made decode slower (41.0 against 42.8 tokens per
        // second, alternating builds): the extra partials cost more in pass 2
        // than the added parallelism wins in pass 1.
        let numChunks = useSWAGQAPartial
            ? max(baseChunks, min(Self.maxChunks, baseChunks * qPerKV))
            : baseChunks
        let chunkLength = (max(1, effectiveLength) + numChunks - 1) / numChunks
        let blocks = useSIMDPerHead ? simdBlocks! : 1
        let partialHeadGroups = useSIMDPerHead
            ? Int(numKVHeads) * blocks
            : (useSWAGQAPartial ? Int(numKVHeads) : Int(numQHeads))
        return AttentionSplitGeometry(effectiveLength: effectiveLength,
                                      numChunks: numChunks,
                                      chunkLength: chunkLength,
                                      partialThreadgroups: partialHeadGroups * numChunks,
                                      useSWAGroupedPartial: useSWAGQAPartial,
                                      useSIMDPerHeadPartial: useSIMDPerHead,
                                      partialThreadgroupWidth: useSIMDPerHead
                                          ? 32 * (qPerKV / blocks)
                                          : threadsPerGroup)
    }


    /// Sliding-window attention. `window` caps the K/V positions to the most
    /// recent `window` entries (`[max(0, seqLen-window), seqLen)`).
    /// `scale` defaults to `rsqrt(head_dim)` for generic callers;
    /// Gemma 4 callers pass 1.0 because the model's configured attention scale
    /// is 1.0.
    func encodeSWA(commandBuffer: MTLCommandBuffer,
                          q: MTLBuffer, qOffset: Int = 0,
                          k: MTLBuffer, kOffset: Int = 0,
                          v: MTLBuffer, vOffset: Int = 0,
                          out: MTLBuffer, outOffset: Int = 0,
                          headDim: UInt32,
                          numQHeads: UInt32,
                          numKVHeads: UInt32,
                          seqLen: UInt32,
                          window: UInt32,
                          scale: Float? = nil,
                          sinks: MTLBuffer? = nil,
                          sinksOffset: Int = 0,
                          ringCapacity: UInt32 = 0) {
        precondition(numQHeads % numKVHeads == 0,
                     "numQHeads must be a multiple of numKVHeads for GQA")
        precondition(headDim <= 512,
                     "head_dim must be <= 512 (kernel scratch is sized for the full-attn case)")
        let sc = scale ?? Self.defaultScale(headDim: headDim)
        let kvStart = seqLen > window ? seqLen - window : 0

        encodeSplit(commandBuffer: commandBuffer,
                    q: q, qOffset: qOffset, k: k, kOffset: kOffset,
                    v: v, vOffset: vOffset, out: out, outOffset: outOffset,
                    headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                    seqLen: seqLen, kvStart: kvStart, scale: sc,
                    preferGQASWA: true,
                    sinks: sinks,
                    sinksOffset: sinksOffset,
                    ringCapacity: ringCapacity)
    }

    /// Full attention. Gemma 4 reuses the raw K projection as raw V input, but
    /// separate normalization and RoPE make the cache streams distinct here.
    /// `scale` mirrors `encodeSWA`.
    func encodeFull(commandBuffer: MTLCommandBuffer,
                           q: MTLBuffer, qOffset: Int = 0,
                           k: MTLBuffer, kOffset: Int = 0,
                           v: MTLBuffer, vOffset: Int = 0,
                           out: MTLBuffer, outOffset: Int = 0,
                           headDim: UInt32,
                           numQHeads: UInt32,
                           numKVHeads: UInt32,
                           seqLen: UInt32,
                           scale: Float? = nil,
                           sinks: MTLBuffer? = nil,
                           sinksOffset: Int = 0) {
        precondition(numQHeads % numKVHeads == 0,
                     "numQHeads must be a multiple of numKVHeads for GQA")
        precondition(headDim <= 512,
                     "head_dim must be <= 512 (kernel scratch is sized for the full-attn case)")
        precondition(seqLen > 0, "full attention requires at least one KV position")
        let sc = scale ?? Self.defaultScale(headDim: headDim)


        encodeSplit(commandBuffer: commandBuffer,
                    q: q, qOffset: qOffset, k: k, kOffset: kOffset,
                    v: v, vOffset: vOffset, out: out, outOffset: outOffset,
                    headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                    seqLen: seqLen, kvStart: 0, scale: sc,
                    preferGQASWA: false,
                    sinks: sinks,
                    sinksOffset: sinksOffset)
    }


    /// Two-pass split-KV (Flash-Decoding) dispatch shared by SWA and full
    /// attention — they differ only by `kvStart`. Pass 1 fans the head's
    /// `[kvStart, seqLen)` range across `chunkCount` threadgroups per head;
    /// pass 2 merges the partials. Both encoders go on the same command buffer
    /// so pass 2 hazard-tracks the partial scratch written by pass 1.
    private func encodeSplit(commandBuffer: MTLCommandBuffer,
                             q: MTLBuffer, qOffset: Int,
                             k: MTLBuffer, kOffset: Int,
                             v: MTLBuffer, vOffset: Int,
                             out: MTLBuffer, outOffset: Int,
                             headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
                             seqLen: UInt32, kvStart: UInt32, scale: Float,
                             preferGQASWA: Bool,
                             sinks: MTLBuffer? = nil,
                             sinksOffset: Int = 0,
                             ringCapacity: UInt32 = 0) {
        let plan = splitPlan(headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                             seqLen: seqLen, kvStart: kvStart, preferGQASWA: preferGQASWA,
                             ringCapacity: ringCapacity, kOffset: kOffset, vOffset: vOffset)
        guard let p1 = commandBuffer.makeComputeCommandEncoder() else { return }
        encodePartial(p1, plan: plan, q: q, qOffset: qOffset, k: k, kOffset: kOffset,
                      v: v, vOffset: vOffset,
                      partials: (mPartial, dPartial, oPartial), partialOffsets: (0, 0, 0),
                      headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                      seqLen: seqLen, kvStart: kvStart, scale: scale)
        p1.endEncoding()

        guard let p2 = commandBuffer.makeComputeCommandEncoder() else { return }
        encodeCombine(p2, plan: plan,
                      partials: (mPartial, dPartial, oPartial), partialOffsets: (0, 0, 0),
                      out: out, outOffset: outOffset, headDim: headDim, numQHeads: numQHeads,
                      sinks: sinks, sinksOffset: sinksOffset)
        p2.endEncoding()
    }

    /// Pipelines and grid for one split-KV dispatch pair. Decode and the
    /// row-batched verification path take the same plan for the same length,
    /// which is what keeps their outputs identical.
    struct SplitPlan {
        let partialPSO: MTLComputePipelineState
        let partialGroups: Int
        let partialWidth: Int
        let combinePSO: MTLComputePipelineState
        let combineWidth: Int
        let numChunks: Int
        let chunkLength: Int
    }

    func splitPlan(headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
                   seqLen: UInt32, kvStart: UInt32, preferGQASWA: Bool,
                   ringCapacity: UInt32, kOffset: Int = 0, vOffset: Int = 0) -> SplitPlan {
        precondition(Int(numQHeads) <= Self.maxQHeads,
                     "numQHeads \(numQHeads) exceeds split-KV scratch (max \(Self.maxQHeads))")
        precondition(Int(headDim) <= Self.maxHeadDim,
                     "head_dim \(headDim) exceeds split-KV scratch (max \(Self.maxHeadDim))")
        precondition(ringCapacity == 0 || preferGQASWA,
                     "FP16 KV ring is only valid for SWA attention")
        let geometry = Self.splitGeometry(numQHeads: numQHeads,
                                          numKVHeads: numKVHeads,
                                          seqLen: seqLen,
                                          kvStart: kvStart,
                                          preferGQASWA: preferGQASWA,
                                          headDim: headDim)
        let useSWAGQAPartial = geometry.useSWAGroupedPartial
        let nChunks = geometry.numChunks
        // E2B and E4B sliding layers. Each lane reads eight halves, and
        // every row preserves the alignment of the two cache bindings.
        let vectorKV = vectorLoads && nChunks == 16 && headDim == 256 && numQHeads == 8
            && (numKVHeads == 1 || numKVHeads == 2)
            && kOffset.isMultiple(of: 8) && vOffset.isMultiple(of: 8)
        var partialPSO = geometry.useSIMDPerHeadPartial
            ? simdPartialPipeline(headDim: headDim,
                                  numQHeads: numQHeads,
                                  numKVHeads: numKVHeads,
                                  numChunks: nChunks,
                                  ringCapacity: ringCapacity, vectorLoads: vectorKV)
            : partialPipeline(headDim: headDim,
                              numQHeads: numQHeads,
                              numKVHeads: numKVHeads,
                              numChunks: nChunks,
                              useGQAPartial: useSWAGQAPartial,
                              ringCapacity: ringCapacity)
        var partialGroups = geometry.partialThreadgroups
        var tgWidth = geometry.partialThreadgroupWidth
        if vectorKV && partialPSO.maxTotalThreadsPerThreadgroup < tgWidth {
            // Keep the same SIMD reduction if the vector variant needs
            // more registers than this device can provide at this width.
            partialPSO = simdPartialPipeline(headDim: headDim, numQHeads: numQHeads,
                                              numKVHeads: numKVHeads, numChunks: nChunks,
                                              ringCapacity: ringCapacity, vectorLoads: false)
        }
        if geometry.useSIMDPerHeadPartial,
           partialPSO.maxTotalThreadsPerThreadgroup < tgWidth {
            // The SIMD-per-head kernel needs one SIMD group per query head in
            // the same threadgroup; a pipeline whose register pressure forces
            // a narrower threadgroup would leave some heads unwritten. Fall
            // back rather than produce partial results.
            partialPSO = partialPipeline(headDim: headDim,
                                         numQHeads: numQHeads,
                                         numKVHeads: numKVHeads,
                                         numChunks: nChunks,
                                         useGQAPartial: false,
                                         ringCapacity: ringCapacity)
            partialGroups = Int(numQHeads) * nChunks
            tgWidth = Self.threadsPerGroup
        }
        tgWidth = min(tgWidth, Int(partialPSO.maxTotalThreadsPerThreadgroup))
        let combinePSO = combinePipeline(headDim: headDim,
                                         numQHeads: numQHeads,
                                         numKVHeads: numKVHeads,
                                         numChunks: nChunks)
        return SplitPlan(partialPSO: partialPSO, partialGroups: partialGroups,
                         partialWidth: tgWidth, combinePSO: combinePSO,
                         combineWidth: min(Self.threadsPerGroup,
                                           Int(combinePSO.maxTotalThreadsPerThreadgroup)),
                         numChunks: nChunks, chunkLength: geometry.chunkLength)
    }

    private func encodePartial(_ p1: MTLComputeCommandEncoder, plan: SplitPlan,
                               q: MTLBuffer, qOffset: Int,
                               k: MTLBuffer, kOffset: Int,
                               v: MTLBuffer, vOffset: Int,
                               partials: (m: MTLBuffer, d: MTLBuffer, o: MTLBuffer),
                               partialOffsets: (m: Int, d: Int, o: Int),
                               headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
                               seqLen: UInt32, kvStart: UInt32, scale: Float) {
        p1.setComputePipelineState(plan.partialPSO)
        p1.setBuffer(q, offset: qOffset, index: 0)
        p1.setBuffer(k, offset: kOffset, index: 1)
        p1.setBuffer(v, offset: vOffset, index: 2)
        p1.setBuffer(partials.m, offset: partialOffsets.m, index: 3)
        p1.setBuffer(partials.d, offset: partialOffsets.d, index: 4)
        p1.setBuffer(partials.o, offset: partialOffsets.o, index: 5)
        var hd = headDim, nq = numQHeads, nkv = numKVHeads, sl = seqLen, ks = kvStart
        var cl = UInt32(plan.chunkLength), nc = UInt32(plan.numChunks), sc = scale
        p1.setBytes(&hd,  length: MemoryLayout<UInt32>.size, index: 6)
        p1.setBytes(&nq,  length: MemoryLayout<UInt32>.size, index: 7)
        p1.setBytes(&nkv, length: MemoryLayout<UInt32>.size, index: 8)
        p1.setBytes(&sl,  length: MemoryLayout<UInt32>.size, index: 9)
        p1.setBytes(&ks,  length: MemoryLayout<UInt32>.size, index: 10)
        p1.setBytes(&cl,  length: MemoryLayout<UInt32>.size, index: 11)
        p1.setBytes(&nc,  length: MemoryLayout<UInt32>.size, index: 12)
        p1.setBytes(&sc,  length: MemoryLayout<Float>.size,  index: 13)
        p1.dispatchThreadgroups(MTLSize(width: plan.partialGroups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: plan.partialWidth,
                                                               height: 1, depth: 1))
    }

    private func encodeCombine(_ p2: MTLComputeCommandEncoder, plan: SplitPlan,
                               partials: (m: MTLBuffer, d: MTLBuffer, o: MTLBuffer),
                               partialOffsets: (m: Int, d: Int, o: Int),
                               out: MTLBuffer, outOffset: Int,
                               headDim: UInt32, numQHeads: UInt32,
                               sinks: MTLBuffer?, sinksOffset: Int) {
        p2.setComputePipelineState(plan.combinePSO)
        p2.setBuffer(partials.m, offset: partialOffsets.m, index: 0)
        p2.setBuffer(partials.d, offset: partialOffsets.d, index: 1)
        p2.setBuffer(partials.o, offset: partialOffsets.o, index: 2)
        p2.setBuffer(out, offset: outOffset, index: 3)
        var hd2 = headDim, nc2 = UInt32(plan.numChunks)
        p2.setBytes(&hd2, length: MemoryLayout<UInt32>.size, index: 4)
        p2.setBytes(&nc2, length: MemoryLayout<UInt32>.size, index: 5)
        // Bind valid storage even when disabled so Metal validation never sees
        // an unbound pointer. The kernel reads it only when `hasSinks == 1`.
        p2.setBuffer(sinks ?? partials.m,
                     offset: sinks == nil ? partialOffsets.m : sinksOffset,
                     index: 6)
        var hasSinks: UInt32 = sinks == nil ? 0 : 1
        p2.setBytes(&hasSinks, length: MemoryLayout<UInt32>.size, index: 7)
        p2.dispatchThreadgroups(MTLSize(width: Int(numQHeads), height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: plan.combineWidth,
                                                               height: 1, depth: 1))
    }

    /// One verification row: its query and output offsets, the length decode
    /// had when it ran this token, and the ring capacity decode passed then.
    struct VerifyRow {
        let qOffset: Int
        let outOffset: Int
        let seqLen: UInt32
        let ringCapacity: UInt32
    }

    /// Per-row partial scratch for `encodeRows`, grown on demand.
    private var rowPartials: (m: MTLBuffer, d: MTLBuffer, o: MTLBuffer)?

    /// Decode attention for several query rows over one KV cache, each row
    /// exactly as `encodeSWA` (`window` set) or `encodeFull` (`window` nil)
    /// computes it at that row's length: the same plan, kernels and chunking.
    /// The rows go in one concurrent encoder, every row's pass 1, a barrier,
    /// then every pass 2, so a block costs two dependent steps rather than
    /// two per row. Rows have their own partial scratch.
    func encodeRows(commandBuffer: MTLCommandBuffer,
                    q: MTLBuffer, k: MTLBuffer, v: MTLBuffer, out: MTLBuffer,
                    rows: [VerifyRow],
                    headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
                    window: UInt32?, scale: Float) throws {
        precondition(numQHeads % numKVHeads == 0,
                     "numQHeads must be a multiple of numKVHeads for GQA")
        guard !rows.isEmpty else { return }
        let plans = rows.map { row -> (SplitPlan, UInt32) in
            precondition(row.seqLen > 0, "attention requires at least one KV position")
            let kvStart: UInt32
            if let window { kvStart = row.seqLen > window ? row.seqLen - window : 0 } else { kvStart = 0 }
            return (splitPlan(headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                              seqLen: row.seqLen, kvStart: kvStart,
                              preferGQASWA: window != nil,
                              ringCapacity: window != nil ? row.ringCapacity : 0), kvStart)
        }
        // Offsets in floats: each row's region holds its own chunk count.
        var offsets: [Int] = []
        var total = 0
        for (plan, _) in plans {
            offsets.append(total)
            total += Int(numQHeads) * plan.numChunks
        }
        let floats = MemoryLayout<Float>.stride
        if rowPartials == nil || rowPartials!.m.length < total * floats
            || rowPartials!.o.length < total * Int(headDim) * floats {
            let capacity = max(total, Self.maxQHeads * Self.maxChunks)
            guard let m = ctx.device.makeBuffer(length: capacity * floats, options: .storageModePrivate),
                  let d = ctx.device.makeBuffer(length: capacity * floats, options: .storageModePrivate),
                  let o = ctx.device.makeBuffer(length: capacity * Self.maxHeadDim * floats,
                                                options: .storageModePrivate) else {
                throw MetalError.missingFunction("attention verification row scratch")
            }
            rowPartials = (m, d, o)
        }
        let partials = rowPartials!
        SharedComputeEncoding.close(commandBuffer)
        guard let encoder = commandBuffer.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw MetalError.missingFunction("attention verification encoder")
        }
        for (index, row) in rows.enumerated() {
            let base = offsets[index]
            encodePartial(encoder, plan: plans[index].0, q: q, qOffset: row.qOffset,
                          k: k, kOffset: 0, v: v, vOffset: 0, partials: partials,
                          partialOffsets: (base * floats, base * floats,
                                           base * Int(headDim) * floats),
                          headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                          seqLen: row.seqLen, kvStart: plans[index].1, scale: scale)
        }
        encoder.memoryBarrier(scope: .buffers)
        for (index, row) in rows.enumerated() {
            let base = offsets[index]
            encodeCombine(encoder, plan: plans[index].0, partials: partials,
                          partialOffsets: (base * floats, base * floats,
                                           base * Int(headDim) * floats),
                          out: out, outOffset: row.outOffset,
                          headDim: headDim, numQHeads: numQHeads,
                          sinks: nil, sinksOffset: 0)
        }
        encoder.endEncoding()
    }

    /// `1 / sqrt(head_dim)` — the classic transformer scaling. Used as the
    /// default for non-Gemma callers (and for the existing tests that pre-date
    /// the runtime scale arg).
    static func defaultScale(headDim: UInt32) -> Float {
        Float(1.0) / Float(headDim).squareRoot()
    }

    private static func specializedPipeline(_ context: MetalContext,
                                            _ name: String,
                                            headDim: UInt32,
                                            numQHeads: UInt32,
                                            numKVHeads: UInt32,
                                            numChunks: UInt32? = nil,
                                            ringCapacity: UInt32? = nil,
                                            vectorLoads: Bool = false) throws -> MTLComputePipelineState {
        var constants = [
            MetalFunctionConstant(index: 60, value: .uint32(headDim)),
            MetalFunctionConstant(index: 61, value: .uint32(numQHeads)),
            MetalFunctionConstant(index: 62, value: .uint32(numKVHeads)),
            MetalFunctionConstant(index: 63, value: .bool(true)),
        ]
        if let numChunks {
            constants.append(MetalFunctionConstant(index: 65, value: .uint32(numChunks)))
        }
        if vectorLoads {
            constants.append(MetalFunctionConstant(index: 66, value: .bool(true)))
        }
        if let ringCapacity {
            constants.append(MetalFunctionConstant(index: 69, value: .uint32(ringCapacity)))
        }
        return try context.pipeline(name, constants: constants)
    }

    /// The SIMD-per-head kernel folds every shape parameter into function
    /// constants; the variants are compiled on first use and cached, since a
    /// model touches only a handful of (head geometry, chunk count) pairs.
    private func simdPartialPipeline(headDim: UInt32,
                                     numQHeads: UInt32,
                                     numKVHeads: UInt32,
                                     numChunks: Int,
                                     ringCapacity: UInt32,
                                     vectorLoads: Bool) -> MTLComputePipelineState {
        let shape = SIMDPartialShape(headDim: headDim,
                                     numQHeads: numQHeads,
                                     numKVHeads: numKVHeads,
                                     numChunks: UInt32(numChunks),
                                     ringCapacity: ringCapacity, vectorLoads: vectorLoads)
        specializedLock.lock()
        let cached = psoSIMDPartialSpecialized[shape]
        specializedLock.unlock()
        if let cached { return cached }
        do {
            let pipeline = try Self.specializedPipeline(
                ctx, "attention_decode_simd_partial",
                headDim: headDim,
                numQHeads: numQHeads,
                numKVHeads: numKVHeads,
                numChunks: UInt32(numChunks),
                ringCapacity: ringCapacity == 0 ? nil : ringCapacity, vectorLoads: vectorLoads)
            specializedLock.lock()
            psoSIMDPartialSpecialized[shape] = pipeline
            specializedLock.unlock()
            return pipeline
        } catch {
            if vectorLoads {
                return simdPartialPipeline(headDim: headDim, numQHeads: numQHeads,
                                           numKVHeads: numKVHeads, numChunks: numChunks,
                                           ringCapacity: ringCapacity, vectorLoads: false)
            }
            return psoSIMDPartial
        }
    }

    private func partialPipeline(headDim: UInt32,
                                 numQHeads: UInt32,
                                 numKVHeads: UInt32,
                                 numChunks: Int,
                                 useGQAPartial: Bool,
                                 ringCapacity: UInt32 = 0) -> MTLComputePipelineState {
        if ringCapacity > 0 {
            let name = useGQAPartial ? "attention_decode_gqa_swa_partial" : "attention_decode_partial"
            let specializedChunks = numChunks == 16 ? Optional(UInt32(numChunks)) : nil
            do {
                return try Self.specializedPipeline(ctx,
                                                    name,
                                                    headDim: headDim,
                                                    numQHeads: numQHeads,
                                                    numKVHeads: numKVHeads,
                                                    numChunks: specializedChunks,
                                                    ringCapacity: ringCapacity)
            } catch {
                preconditionFailure("failed to build FP16 KV ring attention pipeline: \(error)")
            }
        }
        if useGQAPartial && headDim == 256 && numQHeads == 16 && numKVHeads == 8 {
            if numChunks == 16 {
                return psoGQAPartialSWAChunks16
            }
            return psoGQAPartialSWA
        }
        if !useGQAPartial && headDim == 256 && numQHeads == 16 && numKVHeads == 8 {
            return psoPartialSWA
        }
        if !useGQAPartial && headDim == 512 && numQHeads == 16 && numKVHeads == 2 {
            if numChunks == 16 {
                return psoPartialFullChunks16
            }
            return psoPartialFull
        }
        return useGQAPartial ? psoGQAPartial : psoPartial
    }

    private func combinePipeline(headDim: UInt32,
                                 numQHeads: UInt32,
                                 numKVHeads: UInt32,
                                 numChunks: Int) -> MTLComputePipelineState {
        // Combine indexes one query head per group. Only the head dimension
        // and chunk count affect the kernel, so the same two pipelines serve
        // the other GQA ratios without changing either reduction order.
        if specializeCombine && numChunks == 16 && (numQHeads == 8 || numQHeads == 16)
            && (numKVHeads == 1 || numKVHeads == 2) {
            if headDim == 256 { return psoCombineSWAChunks16 }
            if headDim == 512 { return psoCombineFullChunks16 }
        }
        if headDim == 256 && numQHeads == 16 && numKVHeads == 8 {
            return numChunks == 16 ? psoCombineSWAChunks16 : psoCombineSWA
        }
        if headDim == 512 && numQHeads == 16 && numKVHeads == 2 {
            return numChunks == 16 ? psoCombineFullChunks16 : psoCombineFull
        }
        return psoCombine
    }
}
