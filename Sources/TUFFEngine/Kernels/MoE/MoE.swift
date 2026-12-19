import Foundation
import Metal
import Synchronization

@frozen
public struct MoEExpertOffsets {
    public var gateWOff: UInt32
    public var gateSOff: UInt32
    public var gateBOff: UInt32
    public var upWOff: UInt32
    public var upSOff: UInt32
    public var upBOff: UInt32
    public var downWOff: UInt32
    public var downSOff: UInt32
    public var downBOff: UInt32

    public init(gateWOff: UInt32, gateSOff: UInt32, gateBOff: UInt32,
                upWOff: UInt32, upSOff: UInt32, upBOff: UInt32,
                downWOff: UInt32, downSOff: UInt32, downBOff: UInt32) {
        self.gateWOff = gateWOff
        self.gateSOff = gateSOff
        self.gateBOff = gateBOff
        self.upWOff = upWOff
        self.upSOff = upSOff
        self.upBOff = upBOff
        self.downWOff = downWOff
        self.downSOff = downSOff
        self.downBOff = downBOff
    }
}

/// Affine packed widths for the three projections in one routed layer.
struct MoEExpertBitWidths {
    static let supported: Set<UInt32> = [2, 3, 4, 5, 6, 8]

    let gate: UInt32
    let up: UInt32
    let down: UInt32

    init(gate: UInt32 = 4, up: UInt32 = 4, down: UInt32 = 4) {
        precondition([gate, up, down].allSatisfy { Self.supported.contains($0) })
        self.gate = gate
        self.up = up
        self.down = down
    }
}


final class MoE {
    /// Routed experts the streamed kernels can hold blobs for. Matches
    /// `kMaxStreamedExperts` in `quant_group.metal`.
    static let maxStreamedExperts = 16

    enum ConfigurationError: Error, Equatable, LocalizedError {
        case invalidRoutedExpertCount(Int)

        var errorDescription: String? {
            switch self {
            case .invalidRoutedExpertCount(let count):
                return "Routed expert count \(count) must be between 1 and \(MoE.maxStreamedExperts)."
            }
        }
    }
    /// The count every checkpoint routed until Qwen3.8 Flash Next, which
    /// selects ten of its 512 experts.
    static let defaultStreamedExperts = 8

    private let realDecodeD: UInt32
    private let realDecodeF: UInt32
    private let realDecodeTopK: UInt32
    private let realDecodeNumExperts: UInt32
    /// Affine group size these pipelines decode.
    let groupSize: Int

    static let fastDecodeEnabled =
        ProcessInfo.processInfo.environment["TUFF_MOE_FAST_DECODE"] != "off"

    private let useFastDecode: Bool
    private let routerGemvPSO: MTLComputePipelineState
    private let routerGemvSpecializedPSO: MTLComputePipelineState
    private let routerSelectK8PSO: MTLComputePipelineState
    private let routerSelectK8SpecializedPSO: MTLComputePipelineState
    /// `router_topk_select_k8_ranked`, the same selection on a whole
    /// threadgroup; nil where it is unavailable or did not match on this GPU.
    private let routerSelectK8RankedPSO: MTLComputePipelineState?
    private let routerSelectK8RankedSpecializedPSO: MTLComputePipelineState?

    /// Whether the router's top-K runs as the ranked kernel.
    var usesRankedRouterSelection: Bool { routerSelectK8RankedPSO != nil }

    enum RouterSelection {
        /// The ranked kernel where it is available and matches the scan on
        /// this GPU. `TUFF_ROUTER_SELECT=serial` keeps the scan, for comparisons.
        case automatic
        case serial
        /// The ranked kernel without the comparison; the parity tests use it.
        case ranked
    }
    /// The specialized router pipelines' constants, for the rows variants.
    private let routerRowsConstants: [MetalFunctionConstant]
    private let routerRowsContext: MetalContext
    private lazy var routerRowsPSOs: (gemv: MTLComputePipelineState, select: MTLComputePipelineState)? = {
        guard let gemv = try? routerRowsContext.pipeline(
                  "router_gemv_gemma4_r4_rows", constants: routerRowsConstants,
                  maxTotalThreadsPerThreadgroup: 512),
              let select = try? routerRowsContext.pipeline(
                  "router_topk_select_k8_ranked_rows", constants: routerRowsConstants),
              select.maxTotalThreadsPerThreadgroup >= Self.maxStreamedExperts else { return nil }
        return (gemv, select)
    }()
    private let routerSelectMiniMaxK8PSO: MTLComputePipelineState
    private let routerSelectMiniMaxK8SpecializedPSO: MTLComputePipelineState
    private let routerLogits: MTLBuffer
    /// Experts `routerLogits` can hold.
    private let routerLogitCapacity: Int
    private let phase1U16PSO: MTLComputePipelineState
    private let phase1U16Aligned4PSO: MTLComputePipelineState
    private let phase1U16SpecializedPSO: MTLComputePipelineState
    private let phase1U16SpecializedAligned4PSO: MTLComputePipelineState
    private let phase1SubsetU16PSO: MTLComputePipelineState
    private let phase1SubsetU16Aligned4PSO: MTLComputePipelineState
    private let phase1SubsetU16SpecializedPSO: MTLComputePipelineState
    private let phase1SubsetU16SpecializedAligned4PSO: MTLComputePipelineState
    private let phase2ReduceK8PSO: MTLComputePipelineState
    private let phase2ReduceK8Aligned4PSO: MTLComputePipelineState
    private let phase2ReduceK8SpecializedPSO: MTLComputePipelineState
    private let phase2ReduceK8SpecializedAligned4PSO: MTLComputePipelineState
    private let routedArgEncoder: MTLArgumentEncoder
    private let reusableRoutedArgBuffer: MTLBuffer

    /// `specializedD`/`specializedF`/`specializedNumExperts` describe the
    /// production shape this instance specializes for (Gemma 4 by default;
    /// Qwen 3.6 passes 2048/512/256). `siluActivation` selects the expert
    /// FFN activation (false = gelu_pytorch_tanh, true = silu).
    init(context: MetalContext,
         siluActivation: Bool = false,
         specializedD: UInt32 = 2816,
         specializedF: UInt32 = 704,
         specializedNumExperts: UInt32 = 128,
         topKExperts: Int = MoE.defaultStreamedExperts,
         groupSize: Int = Quantization.groupSize,
         wideIntermediate: Bool = false,
         floatIntermediate: Bool = false,
         routerSelection: RouterSelection = .automatic) throws {
        precondition(Quantization.supportedGroupSizes.contains(groupSize),
                     "unsupported affine group size \(groupSize)")
        precondition(!floatIntermediate || wideIntermediate)
        guard (1...Self.maxStreamedExperts).contains(topKExperts) else {
            throw ConfigurationError.invalidRoutedExpertCount(topKExperts)
        }
        self.realDecodeD = specializedD
        self.realDecodeF = specializedF
        self.realDecodeNumExperts = specializedNumExperts
        self.realDecodeTopK = UInt32(topKExperts)
        self.groupSize = groupSize
        // Two independent knobs, and conflating them is a real bug rather
        // than untidiness: in the Qwen3.8 Flash Next checkpoint the group size
        // tracks the bit width, not the model. Its 4-bit tensors — attention,
        // shared expert, routed experts, the PLE table — are grouped at 32,
        // while its 8-bit router and shared-expert gate are grouped at 64,
        // exactly as every earlier checkpoint's are. So the group size belongs
        // only to the INT4 expert kernels; the INT8 router keeps the default.
        //
        // Both default to the historical values when left unset, so the
        // shipping models keep the exact pipelines they had.
        let int4GroupConstants: [MetalFunctionConstant] =
            groupSize == Quantization.groupSize
                ? []
                : [MetalFunctionConstant(
                    index: Quantization.groupSizeFunctionConstantIndex,
                    value: .uint32(UInt32(groupSize)))]
        // The routed-expert count reaches the top-k search and the phase-2
        // reduction, neither of which decodes anything.
        let expertCountConstants: [MetalFunctionConstant] =
            topKExperts == Self.defaultStreamedExperts
                ? []
                : [MetalFunctionConstant(
                    index: Quantization.streamedExpertsFunctionConstantIndex,
                    value: .uint32(UInt32(topKExperts)))]
        let expertConstants = int4GroupConstants + expertCountConstants
        let activationConstants: [MetalFunctionConstant] = siluActivation
            ? [MetalFunctionConstant(index: 4, value: .bool(true))]
            : []
        let moeConstants: [MetalFunctionConstant] = [
            MetalFunctionConstant(index: 0, value: .uint32(specializedD)),
            MetalFunctionConstant(index: 1, value: .uint32(specializedF)),
            MetalFunctionConstant(index: 2, value: .uint32(UInt32(topKExperts))),
            MetalFunctionConstant(index: 3, value: .bool(true)),
        ] + activationConstants + expertConstants
        let routerConstants: [MetalFunctionConstant] = [
            MetalFunctionConstant(index: 40, value: .uint32(specializedNumExperts)),
            MetalFunctionConstant(index: 41, value: .uint32(specializedD)),
            MetalFunctionConstant(index: 42, value: .uint32(UInt32(topKExperts))),
            MetalFunctionConstant(index: 43, value: .bool(true)),
        ] + expertCountConstants
        self.routerRowsConstants = routerConstants
        self.routerRowsContext = context
        let routerName = "router_gemv_gemma4_r4"
        self.routerGemvPSO = try context.pipeline(
            routerName,
            constants: expertCountConstants,
            maxTotalThreadsPerThreadgroup: 512)
        self.routerGemvSpecializedPSO = try context.pipeline(
            routerName,
            constants: routerConstants,
            maxTotalThreadsPerThreadgroup: 512)
        self.routerSelectK8PSO = try context.pipeline(
            "router_topk_select_k8", constants: expertCountConstants)
        self.routerSelectK8SpecializedPSO = try context.pipeline(
            "router_topk_select_k8",
            constants: routerConstants)
        let wantsRanked: Bool
        switch routerSelection {
        case .serial: wantsRanked = false
        case .ranked: wantsRanked = true
        case .automatic:
            wantsRanked = ProcessInfo.processInfo.environment["TUFF_ROUTER_SELECT"] != "serial"
        }
        if wantsRanked,
           specializedNumExperts <= 512,
           let ranked = try? context.pipeline(
               "router_topk_select_k8_ranked", constants: expertCountConstants),
           let rankedSpecialized = try? context.pipeline(
               "router_topk_select_k8_ranked", constants: routerConstants),
           // Every slot is cleared by its own thread.
           ranked.maxTotalThreadsPerThreadgroup >= Self.maxStreamedExperts,
           rankedSpecialized.maxTotalThreadsPerThreadgroup >= Self.maxStreamedExperts,
           routerSelection == .ranked || Self.rankedSelectionMatchesOnce(
               pairs: [(routerSelectK8PSO, ranked),
                       (routerSelectK8SpecializedPSO, rankedSpecialized)],
               device: context.device,
               numExperts: Int(specializedNumExperts), topK: topKExperts) {
            self.routerSelectK8RankedPSO = ranked
            self.routerSelectK8RankedSpecializedPSO = rankedSpecialized
        } else {
            self.routerSelectK8RankedPSO = nil
            self.routerSelectK8RankedSpecializedPSO = nil
        }
        self.routerSelectMiniMaxK8PSO = try context.pipeline(
            "router_topk_select_minimax_k8", constants: expertCountConstants)
        self.routerSelectMiniMaxK8SpecializedPSO = try context.pipeline(
            "router_topk_select_minimax_k8",
            constants: routerConstants)
        let useFast = Self.fastDecodeEnabled && !floatIntermediate && !wideIntermediate
        self.useFastDecode = useFast
        let phase1Name = floatIntermediate ? "flint_moe_phase1_float"
            : (wideIntermediate ? "flint_moe_phase1_bf16" : "moe_phase1_gate_up_act_u16load")
        let phase1SubsetName = floatIntermediate ? "flint_moe_phase1_subset_float"
            : (wideIntermediate ? "flint_moe_phase1_subset_bf16" : "moe_phase1_gate_up_act_subset_u16load")
        let phase2Name = floatIntermediate ? "flint_moe_phase2_float"
            : (wideIntermediate ? "flint_moe_phase2_bf16"
               : (useFast ? "moe_phase2_down_reduce_nobarrier_r2" : "moe_phase2_down_reduce_k8"))
        let alignedConst = [DequantInt4GEMV.aligned4Constant]
        self.phase1U16PSO = try context.pipeline(
            phase1Name,
            constants: activationConstants + expertConstants)
        self.phase1U16Aligned4PSO = try context.pipeline(
            phase1Name,
            constants: activationConstants + expertConstants + alignedConst)
        self.phase1U16SpecializedPSO = try context.pipeline(
            phase1Name,
            constants: moeConstants)
        self.phase1U16SpecializedAligned4PSO = try context.pipeline(
            phase1Name,
            constants: moeConstants + alignedConst)
        self.phase1SubsetU16PSO = try context.pipeline(
            phase1SubsetName,
            constants: activationConstants + expertConstants)
        self.phase1SubsetU16Aligned4PSO = try context.pipeline(
            phase1SubsetName,
            constants: activationConstants + expertConstants + alignedConst)
        self.phase1SubsetU16SpecializedPSO = try context.pipeline(
            phase1SubsetName,
            constants: moeConstants)
        self.phase1SubsetU16SpecializedAligned4PSO = try context.pipeline(
            phase1SubsetName,
            constants: moeConstants + alignedConst)
        self.phase2ReduceK8PSO = try context.pipeline(
            phase2Name, constants: expertConstants)
        self.phase2ReduceK8Aligned4PSO = try context.pipeline(
            phase2Name, constants: expertConstants + alignedConst)
        self.phase2ReduceK8SpecializedPSO = try context.pipeline(
            phase2Name,
            constants: moeConstants)
        self.phase2ReduceK8SpecializedAligned4PSO = try context.pipeline(
            phase2Name,
            constants: moeConstants + alignedConst)

        // One float per expert. Fixed at 256 while that was the most any
        // checkpoint routed over; Qwen3.8 Flash Next has 512 per layer, and a
        // buffer sized for 256 would have the router writing past its end.
        let routerLogitCapacity = max(256, Int(specializedNumExperts))
        guard let logits = context.device.makeBuffer(
            length: routerLogitCapacity * MemoryLayout<Float>.stride,
            options: .storageModeShared),
              let phase1Function = try? context.function(
                named: phase1Name) else {
            throw MetalError.noDevice
        }
        self.routerLogits = logits
        self.routerLogitCapacity = routerLogitCapacity
        self.routedArgEncoder = phase1Function.makeArgumentEncoder(bufferIndex: 0)
        guard let reusable = context.device.makeBuffer(
            length: routedArgEncoder.encodedLength,
            options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        self.reusableRoutedArgBuffer = reusable
    }

    /// The top-K search over router logits, as the scan or the ranked kernel.
    private static func encodeRouterSelect(_ encoder: MTLComputeCommandEncoder,
                                           pso: MTLComputePipelineState,
                                           ranked: Bool,
                                           logits: MTLBuffer,
                                           perExpertScale: MTLBuffer,
                                           perExpertScaleOffset: Int,
                                           outIndices: MTLBuffer,
                                           outIndicesOffset: Int = 0,
                                           outWeights: MTLBuffer,
                                           outWeightsOffset: Int = 0,
                                           numExperts: UInt32) {
        var expertCount = numExperts
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBuffer(perExpertScale, offset: perExpertScaleOffset, index: 1)
        encoder.setBuffer(outIndices, offset: outIndicesOffset, index: 2)
        encoder.setBuffer(outWeights, offset: outWeightsOffset, index: 3)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 4)
        // The ranked kernel uses every thread of its one group; the scan
        // only the first.
        let threads = ranked ? min(pso.maxTotalThreadsPerThreadgroup, 256) : 32
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    /// The selection alone, from logits already in a buffer, for the parity
    /// tests. `specialized` picks the pipeline built for this instance's
    /// expert count.
    func encodeRouterSelectForTesting(commandBuffer: MTLCommandBuffer,
                                      logits: MTLBuffer,
                                      perExpertScale: MTLBuffer,
                                      outIndices: MTLBuffer,
                                      outWeights: MTLBuffer,
                                      numExperts: UInt32,
                                      specialized: Bool) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        let ranked = numExperts <= 512
            ? (specialized ? routerSelectK8RankedSpecializedPSO : routerSelectK8RankedPSO)
            : nil
        Self.encodeRouterSelect(
            encoder,
            pso: ranked ?? (specialized ? routerSelectK8SpecializedPSO : routerSelectK8PSO),
            ranked: ranked != nil,
            logits: logits, perExpertScale: perExpertScale, perExpertScaleOffset: 0,
            outIndices: outIndices, outWeights: outWeights, numExperts: numExperts)
        encoder.endEncoding()
    }

    /// One comparison per set of compiled kernels, expert count and K. A
    /// context compiles each kernel once and hands every `MoE` the same
    /// pipeline objects, so a result is reused only for the pipelines it was
    /// measured on; another context's library is compared again. The entries
    /// keep their pipelines alive, so an identity cannot be reused.
    private static let rankedSelectionResults = Mutex<[RankedSelectionEntry]>([])

    private static let comparisonCacheLimit = 16

    private struct RankedSelectionEntry: @unchecked Sendable {
        let pipelines: [MTLComputePipelineState]
        let numExperts: Int
        let topK: Int
        let matches: Bool

        func covers(_ other: [MTLComputePipelineState], numExperts: Int, topK: Int) -> Bool {
            self.numExperts == numExperts && self.topK == topK
                && pipelines.count == other.count
                && zip(pipelines, other).allSatisfy { $0 === $1 }
        }
    }

    private static func rankedSelectionMatchesOnce(
        pairs: [(serial: MTLComputePipelineState, ranked: MTLComputePipelineState)],
        device: MTLDevice, numExperts: Int, topK: Int
    ) -> Bool {
        let pipelines = pairs.flatMap { [$0.serial, $0.ranked] }
        if let known = rankedSelectionResults.withLock({ entries in
            entries.first { $0.covers(pipelines, numExperts: numExperts, topK: topK) }?.matches
        }) { return known }
        let matches = autoreleasepool {
            rankedSelectionMatches(pairs: pairs, device: device,
                                   numExperts: numExperts, topK: topK)
        }
        rankedSelectionResults.withLock { entries in
            // Another caller may have finished the same comparison meanwhile.
            guard !entries.contains(where: {
                $0.covers(pipelines, numExperts: numExperts, topK: topK)
            }) else { return }
            // A process normally has one context and a few models. Contexts
            // made and dropped over and over would otherwise pin their
            // pipelines here for good; the oldest result is simply measured
            // again if it is ever wanted.
            if entries.count >= comparisonCacheLimit { entries.removeFirst() }
            entries.append(RankedSelectionEntry(pipelines: pipelines, numExperts: numExperts,
                                                topK: topK, matches: matches))
        }
        return matches
    }

    /// Runs several sets of router logits through the scan and the ranked
    /// kernel and compares the experts and weights they pick, byte for byte.
    /// The selection is the same by construction; the weights come from the
    /// same expressions compiled in another kernel, so a GPU or driver that
    /// rounds them differently keeps the scan. The parity tests cover more
    /// cases on the GPUs they run on.
    private static func rankedSelectionMatches(
        pairs: [(serial: MTLComputePipelineState, ranked: MTLComputePipelineState)],
        device: MTLDevice, numExperts: Int, topK: Int
    ) -> Bool {
        guard numExperts > 0, numExperts <= 512, topK > 0 else { return false }
        var state: UInt64 = 0xD1B5_4A32_D192_ED03 &+ UInt64(numExperts * 31 + topK)
        func unit() -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float((state >> 16) & 0xFFFF) / 65_536
        }
        // Distinct scores; many exact ties; scores the scan never takes
        // (minus infinity, NaN) among ordinary ones; fewer real scores than
        // slots; every score the same; zeros of both signs, which tie.
        // Every case leaves finite weights. Inputs that make both kernels
        // write NaN weights (no usable score, or plus infinity) are compared
        // in the parity tests instead: a NaN that differed only in its
        // payload there would say nothing about real router logits.
        let cases: [[Float]] = [
            (0..<numExperts).map { _ in (unit() - 0.5) * 8 },
            (0..<numExperts).map { _ in (unit() * 6).rounded() * 0.25 },
            (0..<numExperts).map { index in
                index % 5 == 1 ? -.infinity : (index % 7 == 3 ? .nan : (unit() - 0.5) * 8)
            },
            (0..<numExperts).map { index in index % 37 == 2 ? unit() : -.infinity },
            [Float](repeating: 0.5, count: numExperts),
            (0..<numExperts).map { index in
                index % 3 == 0 ? -0.0 : (index % 3 == 1 ? 0.0 : (unit() - 0.9) * 2)
            },
        ]
        let scales = (0..<numExperts).map { _ -> UInt16 in
            UInt16(truncatingIfNeeded: (0.6 + 0.8 * unit()).bitPattern >> 16)
        }
        let indexBytes = maxStreamedExperts * MemoryLayout<UInt32>.stride
        let weightBytes = maxStreamedExperts * MemoryLayout<Float16>.stride
        guard let scaleBuffer = device.makeBuffer(
                  bytes: scales, length: scales.count * 2, options: .storageModeShared),
              // Its own queue, so the probe leaves the model's queue untouched.
              let queue = device.makeCommandQueue() else { return false }
        for logits in cases {
            for pair in pairs {
                guard let input = device.makeBuffer(
                          bytes: logits, length: logits.count * MemoryLayout<Float>.stride,
                          options: .storageModeShared),
                      let serialIndices = device.makeBuffer(length: indexBytes, options: .storageModeShared),
                      let serialWeights = device.makeBuffer(length: weightBytes, options: .storageModeShared),
                      let rankedIndices = device.makeBuffer(length: indexBytes, options: .storageModeShared),
                      let rankedWeights = device.makeBuffer(length: weightBytes, options: .storageModeShared),
                      let commandBuffer = queue.makeCommandBuffer(),
                      let encoder = commandBuffer.makeComputeCommandEncoder()
                else { return false }
                // Different fills, so a kernel that writes nothing cannot pass.
                memset(serialIndices.contents(), 0x00, indexBytes)
                memset(serialWeights.contents(), 0x00, weightBytes)
                memset(rankedIndices.contents(), 0xFF, indexBytes)
                memset(rankedWeights.contents(), 0xFF, weightBytes)
                encodeRouterSelect(encoder, pso: pair.serial, ranked: false, logits: input,
                                   perExpertScale: scaleBuffer, perExpertScaleOffset: 0,
                                   outIndices: serialIndices, outWeights: serialWeights,
                                   numExperts: UInt32(numExperts))
                encodeRouterSelect(encoder, pso: pair.ranked, ranked: true, logits: input,
                                   perExpertScale: scaleBuffer, perExpertScaleOffset: 0,
                                   outIndices: rankedIndices, outWeights: rankedWeights,
                                   numExperts: UInt32(numExperts))
                encoder.endEncoding()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                let usedIndexBytes = topK * MemoryLayout<UInt32>.stride
                let usedWeightBytes = topK * MemoryLayout<Float16>.stride
                guard commandBuffer.status == .completed,
                      memcmp(serialIndices.contents(), rankedIndices.contents(), usedIndexBytes) == 0,
                      memcmp(serialWeights.contents(), rankedWeights.contents(), usedWeightBytes) == 0
                else { return false }
                // Equal bytes only count if they are a selection: experts
                // that exist, with finite weights.
                let indices = rankedIndices.contents().bindMemory(to: UInt32.self, capacity: topK)
                let weights = rankedWeights.contents().bindMemory(to: Float16.self, capacity: topK)
                for slot in 0..<topK {
                    guard Int(indices[slot]) < numExperts, weights[slot].isFinite else { return false }
                }
            }
        }
        return true
    }

    /// The offsets let speculative verification run decode's router on one
    /// row of a block at a time; decode leaves them at zero.
    /// `encodeRouterGemma4` for `rowCount` rows of `hidden` (`d` apart) in
    /// two dispatches, writing row `r`'s experts and weights at `r * topK`.
    /// `logits` holds `rowCount * numExperts` floats. Only where decode runs
    /// the specialized ranked pipelines, whose per-row code these share;
    /// returns false otherwise.
    func encodeRouterGemma4Rows(commandBuffer: MTLCommandBuffer,
                                weights: MTLBuffer, weightsOffset: Int,
                                scales: MTLBuffer, scalesOffset: Int,
                                biases: MTLBuffer, biasesOffset: Int,
                                hidden: MTLBuffer,
                                effectiveScale: MTLBuffer,
                                perExpertScale: MTLBuffer, perExpertScaleOffset: Int,
                                logits: MTLBuffer,
                                outIndices: MTLBuffer, outWeights: MTLBuffer,
                                numExperts: UInt32, d: UInt32, topK: UInt32,
                                rowCount: Int) -> Bool {
        guard numExperts == realDecodeNumExperts, numExperts <= 512, d == realDecodeD, topK == realDecodeTopK,
              routerSelectK8RankedSpecializedPSO != nil,
              logits.length >= rowCount * Int(numExperts) * MemoryLayout<Float>.stride,
              let pipelines = routerRowsPSOs,
              let gemv = commandBuffer.makeComputeCommandEncoder() else { return false }
        var expertCount = numExperts
        var dimension = d
        gemv.setComputePipelineState(pipelines.gemv)
        gemv.setBuffer(weights, offset: weightsOffset, index: 0)
        gemv.setBuffer(scales, offset: scalesOffset, index: 1)
        gemv.setBuffer(biases, offset: biasesOffset, index: 2)
        gemv.setBuffer(hidden, offset: 0, index: 3)
        gemv.setBuffer(effectiveScale, offset: 0, index: 4)
        gemv.setBuffer(logits, offset: 0, index: 5)
        gemv.setBytes(&expertCount, length: 4, index: 6)
        gemv.setBytes(&dimension, length: 4, index: 7)
        gemv.dispatchThreadgroups(
            MTLSize(width: (Int(numExperts) + 3) / 4, height: rowCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        gemv.endEncoding()
        guard let select = commandBuffer.makeComputeCommandEncoder() else { return false }
        select.setComputePipelineState(pipelines.select)
        select.setBuffer(logits, offset: 0, index: 0)
        select.setBuffer(perExpertScale, offset: perExpertScaleOffset, index: 1)
        select.setBuffer(outIndices, offset: 0, index: 2)
        select.setBuffer(outWeights, offset: 0, index: 3)
        select.setBytes(&expertCount, length: 4, index: 4)
        // The one-row encoder's width.
        let threads = min(routerSelectK8RankedSpecializedPSO!.maxTotalThreadsPerThreadgroup, 256)
        precondition(threads <= pipelines.select.maxTotalThreadsPerThreadgroup)
        select.dispatchThreadgroups(MTLSize(width: rowCount, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        select.endEncoding()
        return true
    }

    func encodeRouterGemma4(commandBuffer: MTLCommandBuffer,
                                   weights: MTLBuffer, weightsOffset: Int = 0,
                                   scales: MTLBuffer, scalesOffset: Int = 0,
                                   biases: MTLBuffer, biasesOffset: Int = 0,
                                   hidden: MTLBuffer, hiddenOffset: Int = 0,
                                   effectiveScale: MTLBuffer, effectiveScaleOffset: Int = 0,
                                   perExpertScale: MTLBuffer, perExpertScaleOffset: Int = 0,
                                   outIndices: MTLBuffer, outIndicesOffset: Int = 0,
                                   outWeights: MTLBuffer, outWeightsOffset: Int = 0,
                                   numExperts: UInt32,
                                   d: UInt32,
                                   topK: UInt32) {
        precondition(d.isMultiple(of: UInt32(Quantization.groupSize)))
        precondition(Int(numExperts) <= routerLogitCapacity,
                     "router logits hold \(routerLogitCapacity) experts, "
                        + "asked for \(numExperts)")
        precondition(topK == realDecodeTopK)

        var expertCount = numExperts
        var dimension = d
        let useSpecialized = numExperts == realDecodeNumExperts
            && d == realDecodeD
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(
                useSpecialized ? routerGemvSpecializedPSO : routerGemvPSO)
            encoder.setBuffer(weights, offset: weightsOffset, index: 0)
            encoder.setBuffer(scales, offset: scalesOffset, index: 1)
            encoder.setBuffer(biases, offset: biasesOffset, index: 2)
            encoder.setBuffer(hidden, offset: hiddenOffset, index: 3)
            encoder.setBuffer(effectiveScale, offset: effectiveScaleOffset, index: 4)
            encoder.setBuffer(routerLogits, offset: 0, index: 5)
            encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
            encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 7)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(numExperts) + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encoder.endEncoding()
        }

        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            let ranked = numExperts <= 512
                ? (useSpecialized ? routerSelectK8RankedSpecializedPSO : routerSelectK8RankedPSO)
                : nil
            Self.encodeRouterSelect(
                encoder,
                pso: ranked ?? (useSpecialized ? routerSelectK8SpecializedPSO : routerSelectK8PSO),
                ranked: ranked != nil,
                logits: routerLogits,
                perExpertScale: perExpertScale, perExpertScaleOffset: perExpertScaleOffset,
                outIndices: outIndices, outIndicesOffset: outIndicesOffset,
                outWeights: outWeights, outWeightsOffset: outWeightsOffset,
                numExperts: numExperts)
            encoder.endEncoding()
        }
    }

    func encodeRouterMiniMax(commandBuffer: MTLCommandBuffer,
                             weights: MTLBuffer, weightsOffset: Int = 0,
                             scales: MTLBuffer, scalesOffset: Int = 0,
                             biases: MTLBuffer, biasesOffset: Int = 0,
                             hidden: MTLBuffer,
                             effectiveScale: MTLBuffer,
                             correctionBias: MTLBuffer,
                             correctionBiasOffset: Int = 0,
                             outIndices: MTLBuffer,
                             outWeights: MTLBuffer,
                             numExperts: UInt32,
                             d: UInt32,
                             topK: UInt32) {
        precondition(d.isMultiple(of: UInt32(Quantization.groupSize)))
        precondition(Int(numExperts) <= routerLogitCapacity,
                     "router logits hold \(routerLogitCapacity) experts, "
                        + "asked for \(numExperts)")
        precondition(topK == realDecodeTopK)
        var expertCount = numExperts
        var dimension = d
        let useSpecialized = numExperts == realDecodeNumExperts && d == realDecodeD
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(
                useSpecialized ? routerGemvSpecializedPSO : routerGemvPSO)
            encoder.setBuffer(weights, offset: weightsOffset, index: 0)
            encoder.setBuffer(scales, offset: scalesOffset, index: 1)
            encoder.setBuffer(biases, offset: biasesOffset, index: 2)
            encoder.setBuffer(hidden, offset: 0, index: 3)
            encoder.setBuffer(effectiveScale, offset: 0, index: 4)
            encoder.setBuffer(routerLogits, offset: 0, index: 5)
            encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
            encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 7)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(numExperts) + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encoder.endEncoding()
        }
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(
                useSpecialized ? routerSelectMiniMaxK8SpecializedPSO
                    : routerSelectMiniMaxK8PSO)
            encoder.setBuffer(routerLogits, offset: 0, index: 0)
            encoder.setBuffer(correctionBias, offset: correctionBiasOffset, index: 1)
            encoder.setBuffer(outIndices, offset: 0, index: 2)
            encoder.setBuffer(outWeights, offset: 0, index: 3)
            encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            encoder.endEncoding()
        }
    }

    func makeRoutedArgumentBuffer(routedBlobs: [MTLBuffer],
                                         topK: UInt32) -> MTLBuffer? {
        validate(routedBlobs: routedBlobs, topK: topK)
        guard let buffer = routedBlobs.first?.device.makeBuffer(
            length: routedArgEncoder.encodedLength,
            options: .storageModeShared) else {
            return nil
        }
        encodeRoutedArgumentBuffer(buffer, routedBlobs: routedBlobs)
        return buffer
    }

    func makeReusedRoutedArgumentBuffer(routedBlobs: [MTLBuffer],
                                               topK: UInt32) -> MTLBuffer {
        validate(routedBlobs: routedBlobs, topK: topK)
        encodeRoutedArgumentBuffer(reusableRoutedArgBuffer, routedBlobs: routedBlobs)
        return reusableRoutedArgBuffer
    }

    private lazy var guessArgBuffer: MTLBuffer = reusableRoutedArgBuffer.device.makeBuffer(
        length: reusableRoutedArgBuffer.length, options: reusableRoutedArgBuffer.resourceOptions)!
    func makeGuessArgumentBuffer(routedBlobs: [MTLBuffer], topK: UInt32) -> MTLBuffer {
        validate(routedBlobs: routedBlobs, topK: topK)
        encodeRoutedArgumentBuffer(guessArgBuffer, routedBlobs: routedBlobs)
        return guessArgBuffer
    }

    func encodeRoutedPersistentPhase1U16Load(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        x: MTLBuffer,
        xOffset: Int = 0,
        acts: MTLBuffer,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        bitWidths: MoEExpertBitWidths = MoEExpertBitWidths()
    ) {
        validate(routedBlobs: routedBlobs, topK: topK)
        var dimension = d
        var intermediate = f
        var expertCount = topK
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        let aligned4 = DequantInt4GEMV.alignedU32Enabled
            && ((routedOffsets.gateWOff | routedOffsets.upWOff) & 3) == 0
            && routedBlobs.allSatisfy { ($0.gpuAddress & 3) == 0 }
        let spec = useRealDecodeConstants(d: d, f: f)
        encoder.setComputePipelineState(
            aligned4 ? (spec ? phase1U16SpecializedAligned4PSO : phase1U16Aligned4PSO)
                     : (spec ? phase1U16SpecializedPSO : phase1U16PSO))
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for buffer in routedBlobs { encoder.useResource(buffer, usage: .read) }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: xOffset, index: 2)
        encoder.setBuffer(acts, offset: 0, index: 3)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        var widths = bitWidths
        encoder.setBytes(&widths, length: MemoryLayout<MoEExpertBitWidths>.stride, index: 9)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(topK * f) + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeRoutedPersistentPhase1SubsetU16Load(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        x: MTLBuffer,
        acts: MTLBuffer,
        activeSlots: MTLBuffer,
        activeSlotIndices: [UInt32],
        activeCount: UInt32,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        bitWidths: MoEExpertBitWidths = MoEExpertBitWidths()
    ) {
        guard activeCount > 0 else { return }
        validate(routedBlobs: routedBlobs, topK: topK)
        precondition(activeSlotIndices.count == Int(activeCount))
        var dimension = d
        var intermediate = f
        var expertCount = topK
        var active = activeCount
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        let aligned4 = DequantInt4GEMV.alignedU32Enabled
            && ((routedOffsets.gateWOff | routedOffsets.upWOff) & 3) == 0
            && routedBlobs.allSatisfy { ($0.gpuAddress & 3) == 0 }
        let spec = useRealDecodeConstants(d: d, f: f)
        encoder.setComputePipelineState(
            aligned4 ? (spec ? phase1SubsetU16SpecializedAligned4PSO : phase1SubsetU16Aligned4PSO)
                     : (spec ? phase1SubsetU16SpecializedPSO : phase1SubsetU16PSO))
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for slot in activeSlotIndices {
            encoder.useResource(routedBlobs[Int(slot)], usage: .read)
        }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: 0, index: 2)
        encoder.setBuffer(acts, offset: 0, index: 3)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBuffer(activeSlots, offset: 0, index: 7)
        encoder.setBytes(&active, length: MemoryLayout<UInt32>.stride, index: 8)
        var widths = bitWidths
        encoder.setBytes(&widths, length: MemoryLayout<MoEExpertBitWidths>.stride, index: 9)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(activeCount * f) + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeRoutedPersistentPhase2Reduce(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        acts: MTLBuffer,
        slotOrder: [UInt32] = Array(0..<16),
        routingWeights: MTLBuffer,
        routingWeightsOffset: Int = 0,
        residual: MTLBuffer,
        residualOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        bitWidths: MoEExpertBitWidths = MoEExpertBitWidths()
    ) {
        validate(routedBlobs: routedBlobs, topK: topK)
        var dimension = d
        var intermediate = f
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        let aligned4 = DequantInt4GEMV.alignedU32Enabled
            && (routedOffsets.downWOff & 3) == 0
            && routedBlobs.allSatisfy { ($0.gpuAddress & 3) == 0 }
        let spec = useRealDecodeConstants(d: d, f: f)
        encoder.setComputePipelineState(
            aligned4 ? (spec ? phase2ReduceK8SpecializedAligned4PSO : phase2ReduceK8Aligned4PSO)
                     : (spec ? phase2ReduceK8SpecializedPSO : phase2ReduceK8PSO))
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for buffer in routedBlobs { encoder.useResource(buffer, usage: .read) }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(acts, offset: 0, index: 2)
        encoder.setBuffer(routingWeights, offset: routingWeightsOffset, index: 3)
        encoder.setBuffer(residual, offset: residualOffset, index: 4)
        encoder.setBuffer(y, offset: yOffset, index: 5)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 7)
        var widths = bitWidths
        encoder.setBytes(&widths, length: MemoryLayout<MoEExpertBitWidths>.stride, index: 8)
        encoder.setBytes(slotOrder, length: slotOrder.count * MemoryLayout<UInt32>.stride, index: 9)
        // One SIMD group per routed expert: the kernel indexes `partial` and
        // the blob array by `sg_idx`, so the threadgroup has to be exactly as
        // wide as the selection. This was 256 — eight SIMD groups — for as
        // long as eight was the only routed count, and at ten it left
        // `partial[8]` and `partial[9]` holding whatever the threadgroup
        // memory happened to contain while experts eight and nine were never
        // computed at all.
        if useFastDecode {
            // 4 SIMDs/TG, 2 output rows per SIMD (8 output rows per TG).
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(d) + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encoder.endEncoding()
            return
        }
        let simdWidth = 32
        let threads = Int(topKExpertCount) * simdWidth
        precondition(threads <= phase2ReduceK8PSO.maxTotalThreadsPerThreadgroup,
                     "routed top-k \(topKExpertCount) needs \(threads) threads")
        encoder.dispatchThreadgroups(
            MTLSize(width: Int(d), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Routed experts these pipelines were specialized for.
    var topKExpertCount: UInt32 { realDecodeTopK }

    private func validate(routedBlobs: [MTLBuffer], topK: UInt32) {
        precondition(topK == realDecodeTopK)
        precondition(routedBlobs.count == Int(topK))
    }

    private func encodeRoutedArgumentBuffer(_ buffer: MTLBuffer,
                                            routedBlobs: [MTLBuffer]) {
        routedArgEncoder.setArgumentBuffer(buffer, offset: 0)
        for (index, blob) in routedBlobs.enumerated() {
            routedArgEncoder.setBuffer(blob, offset: 0, index: index)
        }
    }

    private func useRealDecodeConstants(d: UInt32, f: UInt32) -> Bool {
        d == realDecodeD && f == realDecodeF
    }
}
