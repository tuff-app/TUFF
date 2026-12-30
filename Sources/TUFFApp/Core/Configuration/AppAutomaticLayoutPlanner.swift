import Foundation
import TUFFInferenceTypes
import TUFFModelCatalog
import TUFFModelMetadata
import TUFFRuntimeDescriptions

/// All resident mappings, all expert layers, state, scratch, staging and
/// overlapping growth are charged before a candidate is admitted. Byte counts
/// describe planned allocations, never a measured process footprint or speed.
enum AppAutomaticLayoutPlanner {
    /// Linear state must be copied in full even for a short conversation.
    /// Reserve enough for that state plus a useful short attention prefix.
    static func minimumUsefulRetention(config: ArchConfig, context: Int) -> UInt64 {
        let linear = config.fullAttentionLayerMask.filter { $0 == 2 }.count
        guard linear > 0 else { return 0 }
        let la = config.linearAttention
        let recurrent = linear * (la.numVHeads * la.valueHeadDim * la.keyHeadDim * 4
            + max(0, la.convKernelSize - 1) * la.qkvDim * 2)
        let full = config.fullAttentionLayerMask.filter { $0 == 1 }.count
        let prefix = full * config.numFullKVHeads * config.fullHeadDim * 4 * min(context, 512)
        return UInt64(recurrent + prefix)
    }
    /// What the engine allocates on this Mac. DeepSeek's layers share one set
    /// of expert buffers when a cache for each would not fit.
    static func runtimeWeights(_ summary: ModelWeightLayoutSummary, memoryBytes: UInt64) -> InferenceWeightLayout {
        let weights = summary.layout
        guard summary.architectureID == ModelVariant.deepseekV41Flash.rawValue,
              let layer = weights.expertLayers.first,
              DeepSeekConfig.sharesExpertBuffers(expertStride: layer.bytesPerExpert,
                  layers: weights.expertLayers.count, physicalMemory: memoryBytes) else { return weights }
        let totalExperts = weights.expertLayers.reduce(0) { $0 + $1.expertCount }
        return InferenceWeightLayout(fixedResidentBytes: weights.fixedResidentBytes,
            denseGroupBytes: weights.denseGroupBytes,
            expertLayers: [.init(bytesPerExpert: layer.bytesPerExpert, expertCount: totalExperts,
                minimumSlots: DeepSeekConfig.minimumSharedExperts(topK: layer.minimumSlots))],
            rowAccessTables: weights.rowAccessTables)
    }

    /// `count` layers to keep in memory, spread evenly, so each streamed layer
    /// is read while the ones between are computed.
    static func spreadLayers(_ count: Int, of total: Int) -> Set<Int> {
        let kept = min(count, total)
        return Set((0..<kept).map { $0 * total / kept })
    }

    /// Whether streamed layers are read ahead: dense models, and DeepSeek.
    private static func readsAhead(_ summary: ModelWeightLayoutSummary) -> Bool {
        summary.architectureID == ModelVariant.deepseekV41Flash.rawValue
            || (summary.layout.expertLayers.isEmpty && DenseResidencyPolicy.readsAhead)
    }

    /// Room for streamed layers. Reading ahead takes a second buffer.
    static func stagingBytes(_ summary: ModelWeightLayoutSummary, streamed: [UInt64]) -> UInt64 {
        guard let largest = streamed.max() else { return 0 }
        return max(summary.minimumDenseStagingBytes, largest * UInt64(readsAhead(summary) ? min(2, streamed.count) : 1))
    }

    static func estimate(catalog: TUFFModelDescriptor, summary: ModelWeightLayoutSummary,
                         context: Int, slots: Int, chunk: Int,
                         densePolicy: DenseResidencyPolicy, retainedBytes: UInt64 = ConversationRetentionBudget.defaultCapBytes,
                         memoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory) -> InferenceMemoryEstimate? {
        guard let variant = ModelVariant(rawValue: summary.architectureID),
              let config = ArchConfig.registeredArchitectures[variant], context > 0 else { return nil }
        let weights = runtimeWeights(summary, memoryBytes: memoryBytes)
        let layers: Set<Int>
        switch densePolicy {
        case .resident: layers = Set(weights.denseGroupBytes.indices)
        case .bounded(let selected): layers = selected
        case .automatic: return nil // Explicit groups are resolved before admission.
        }
        let kv = KVCacheMemoryPlan(config: config, maxContext: context, fp16RingEnabled: true,
            maxPrefillChunkTokens: max(chunk, config.family.acceptsImageInput
                ? min(context, VisionConfig(family: config.family).maximumPooledTokens) : chunk))
        let la = config.linearAttention
        let recurrent = UInt64(config.fullAttentionLayerMask.filter { $0 == 2 }.count
            * (la.numVHeads * la.valueHeadDim * la.keyHeadDim * 4
                + max(0, la.convKernelSize - 1) * la.qkvDim * 2))
        let scratch = InferenceMemoryPlan(descriptor: catalog, config: config,
            contextTokens: context, expertCacheSlots: slots, prefillChunkTokens: chunk,
            physicalMemory: memoryBytes).prefillScratchBytes
        let streamed = weights.denseGroupBytes.enumerated().filter { !layers.contains($0.offset) }.map(\.element)
        return try? InferenceMemoryEstimate.calculate(weights: weights,
            state: InferenceStateLayout(fullAttentionBytesPerToken: 0, fixedStateBytes: kv.totalBytes + recurrent),
            allocation: InferenceAllocation(residentDenseGroups: layers,
                expertSlotsByLayer: weights.expertLayers.map { min(slots, $0.expertCount) },
                contextTokens: context, scratchBytes: scratch,
                stagingBytes: stagingBytes(summary, streamed: streamed),
                retainedStateBytes: retainedBytes,
                hostAndHelperBytes: 1 << 30, transitionReserveBytes: kv.growthOverlapBytes,
                residentRowsByTable: weights.rowAccessTables.map { _ in 0 }))
    }
    /// Whether a dense model can't keep all its layers even at a short context.
    /// Context is the low-memory choice for such a model: it keeps none of them.
    static func mustStream(catalog: TUFFModelDescriptor, summary: ModelWeightLayoutSummary,
                           budget: UInt64, chunk: Int, memoryBytes: UInt64) -> Bool {
        guard summary.layout.expertLayers.isEmpty, DenseResidencyPolicy.readsAhead,
              let whole = estimate(catalog: catalog, summary: summary, context: 2_048,
                  slots: catalog.runtimeDefaults.expertCacheSlots, chunk: chunk, densePolicy: .resident,
                  retainedBytes: 0, memoryBytes: memoryBytes) else { return false }
        return whole.peakAllocatedBytes > budget
    }
    struct Candidate {
        let selection: InferencePlanCandidate
        let estimate: InferenceMemoryEstimate
        let denseLayers: Set<Int>
        let slots: Int
        let chunk: Int
        let retainedBytes: UInt64
    }

    static func candidates(catalog: TUFFModelDescriptor, descriptor: AppModelInstallDescriptor,
                           summary: ModelWeightLayoutSummary,
                           budget: UInt64, memoryBytes: UInt64, contextOverride: Int? = nil,
                           recommendedChunk: Int = 128,
                           retainConversation: Bool = true) -> [Candidate] {
        do { try summary.layout.validate() } catch { return [] }
        guard summary.architectureID == catalog.architecture.id.rawValue,
              let variant = ModelVariant(rawValue: summary.architectureID),
              let config = ArchConfig.registeredArchitectures[variant] else { return [] }
        let weights = runtimeWeights(summary, memoryBytes: memoryBytes)
        var minimumExpertBytes: UInt64 = 0
        for layer in weights.expertLayers {
            let bytes = layer.bytesPerExpert.multipliedReportingOverflow(by: UInt64(layer.minimumSlots))
            let total = minimumExpertBytes.addingReportingOverflow(bytes.partialValue)
            guard !bytes.overflow, !total.overflow else { return [] }
            minimumExpertBytes = total.partialValue
        }
        let cacheDominates = minimumExpertBytes > budget / 2
        let linearCount = config.fullAttentionLayerMask.filter { $0 == 2 }.count
        let la = config.linearAttention
        let recurrent = UInt64(linearCount * (la.numVHeads * la.valueHeadDim * la.keyHeadDim * 4
            + max(0, la.convKernelSize - 1) * la.qkvDim * 2))
        let contexts = contextOverride.map { [$0] } ?? AppContextLengthOption.options(for: descriptor).map(\.tokens)
        guard contexts.allSatisfy({ $0 > 0 && $0 <= catalog.maximumContextTokens }) else { return [] }
        let slots = weights.expertLayers.isEmpty ? [catalog.runtimeDefaults.expertCacheSlots]
            : descriptor.usefulExpertCacheSlotCounts
        let denseOrder = weights.denseGroupBytes.indices.sorted {
            weights.denseGroupBytes[$0] > weights.denseGroupBytes[$1]
        }
        let groupCounts = Array(0...denseOrder.count)
        var result: [Candidate] = []
        let chunks = Set(AppRuntimeOptions.allowedPrefillChunkTokens.filter { $0 <= recommendedChunk } + [recommendedChunk]).sorted()
        for context in contexts {
            for chunk in chunks.filter({ AppRuntimeOptions.allowedPrefillChunkTokens.contains($0) }) {
                let kv = KVCacheMemoryPlan(config: config, maxContext: context,
                    fp16RingEnabled: true, maxPrefillChunkTokens: max(chunk, config.family.acceptsImageInput
                        ? min(context, VisionConfig(family: config.family).maximumPooledTokens) : chunk))
                let state = InferenceStateLayout(fullAttentionBytesPerToken: 0,
                    fixedStateBytes: kv.totalBytes + recurrent)
                let scratch = InferenceMemoryPlan(descriptor: catalog, config: config,
                    contextTokens: context, expertCacheSlots: 16,
                    prefillChunkTokens: chunk, physicalMemory: memoryBytes).prefillScratchBytes
                for cache in slots {
                    for count in groupCounts {
                        // Dense layers kept beside streamed ones are wired, so
                        // those plans leave some room for other apps.
                        let wiresSome = weights.expertLayers.isEmpty && DenseResidencyPolicy.readsAhead
                            && count > 0 && count < denseOrder.count
                        let limit = wiresSome ? budget - min(budget, memoryBytes / 16) : budget
                        let layers = weights.expertLayers.isEmpty && DenseResidencyPolicy.readsAhead
                            ? spreadLayers(count, of: denseOrder.count) : Set(denseOrder.prefix(count))
                        // Whole-page accounting can exceed the compact staged
                        // span. Reserving the larger value is conservative.
                        let staging = stagingBytes(summary,
                            streamed: denseOrder.filter { !layers.contains($0) }.map { weights.denseGroupBytes[$0] })
                        func allocation(retained: UInt64) -> InferenceAllocation { InferenceAllocation(residentDenseGroups: layers,
                            expertSlotsByLayer: weights.expertLayers.map { min(cache, $0.expertCount) },
                            contextTokens: context, scratchBytes: scratch, stagingBytes: staging,
                            retainedStateBytes: retained,
                            hostAndHelperBytes: 1 << 30,
                            transitionReserveBytes: kv.growthOverlapBytes,
                            residentRowsByTable: weights.rowAccessTables.map { _ in 0 }) }
                        guard let base = try? InferenceMemoryEstimate.calculate(weights: weights,
                            state: state, allocation: allocation(retained: 0)), base.peakAllocatedBytes <= limit else { continue }
                        // Snapshots are expendable. Never force a dense pack to
                        // stream simply to reserve an unused 1 GiB cache.
                        let availableRetention = UInt64(ConversationRetentionBudget.budget(safeBudgetBytes: limit,
                            workingSetBytes: base.peakAllocatedBytes))
                        let minimumRetention = minimumUsefulRetention(config: config, context: context)
                        // A large mandatory expert cache needs breathing room
                        // for streamed pages. One useful snapshot is enough;
                        // reserving every spare byte defeats that reserve.
                        let retained = retainConversation && availableRetention >= minimumRetention
                            ? (cacheDominates ? minimumRetention : availableRetention) : 0
                        guard let estimate = try? InferenceMemoryEstimate.calculate(weights: weights,
                            state: state, allocation: allocation(retained: retained)) else { continue }
                        let id = "c\(context)-e\(cache)-d\(count)-p\(chunk)"
                        result.append(Candidate(selection: .init(id: id, contextTokens: context,
                            peakAllocatedBytes: estimate.peakAllocatedBytes), estimate: estimate,
                            denseLayers: layers, slots: cache, chunk: chunk, retainedBytes: retained))
                    }
                }
            }
        }
        return result
    }

    static func plan(catalog: TUFFModelDescriptor, descriptor: AppModelInstallDescriptor,
                     device: TUFFDeviceCapabilities, profile: AppAutomaticMemoryProfile,
                     summary: ModelWeightLayoutSummary, observations: [InferencePlanObservation],
                     workloadKey: String, contextOverride: Int? = nil,
                     imageInput: Bool = false) -> AppAutomaticMemoryPlan? {
        do { try summary.layout.validate() } catch { return nil }
        let weights = runtimeWeights(summary, memoryBytes: device.unifiedMemoryBytes)
        let minimumSlots = weights.expertLayers.map(\.minimumSlots).max() ?? 0
        var minimumExpertBytes: UInt64 = 0
        for layer in weights.expertLayers {
            let bytes = layer.bytesPerExpert.multipliedReportingOverflow(by: UInt64(layer.minimumSlots))
            let total = minimumExpertBytes.addingReportingOverflow(bytes.partialValue)
            guard !bytes.overflow, !total.overflow else { return nil }
            minimumExpertBytes = total.partialValue
        }
        // When even one routed working set occupies a quarter of this Mac,
        // leave more room for macOS, other apps and the streaming file cache.
        // On a roomier Mac the same layout naturally keeps the normal budget.
        // This is an allocation heuristic, not a promised SSD-write limit.
        let cacheDominates = minimumExpertBytes > device.unifiedMemoryBytes / 4
        let normalBudget = cacheDominates ? min(device.safeAppMemoryBudgetBytes,
            device.unifiedMemoryBytes / 2) : device.safeAppMemoryBudgetBytes
        let pressure = AppAutoMemoryPressureMonitor.shared.snapshot.pressure
        let budget = pressure == .normal ? normalBudget
            : normalBudget / 100 * (pressure == .critical ? 65 : 80)
        let all = candidates(catalog: catalog, descriptor: descriptor, summary: summary, budget: budget,
            memoryBytes: device.unifiedMemoryBytes, contextOverride: contextOverride, recommendedChunk: catalog.recommendedPrefillChunkTokens(on: device),
            retainConversation: profile != .speed && !cacheDominates)
        // Image spans only run under chunked prefill, which needs 16 expert
        // slots. Below that an image prompt fails partway through, so an
        // image workload only gets a smaller cache when nothing larger fits.
        let imageSlots = RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill
        let legal = imageInput && !weights.expertLayers.isEmpty
            && all.contains(where: { $0.slots >= imageSlots })
            ? all.filter { $0.slots >= imageSlots } : all
        guard !legal.isEmpty else { return nil }
        let sharesDeepSeekPool = summary.architectureID == ModelVariant.deepseekV41Flash.rawValue
            && weights.expertLayers.count == 1
        let defaultChunk = cacheDominates ? 32 : catalog.recommendedPrefillChunkTokens(on: device)
        let qualifiedSlots: Int
        if sharesDeepSeekPool, !cacheDominates, device.unifiedMemoryBytes > 16 * TUFFModelCatalog.oneGiB {
            // Roomier Macs that still share one global DeepSeek pool (24-36 GB)
            // benefit heavily from caching hot experts with LFU eviction once
            // all dense layers and target context fit with headroom.
            let targetContext = max(catalog.runtimeDefaults.contextTokens, contextOverride ?? 0)
            let headroom = 2 * TUFFModelCatalog.oneGiB
            let roomy = legal.filter {
                $0.chunk == defaultChunk && $0.denseLayers.count == weights.denseGroupBytes.count
                    && $0.selection.contextTokens >= targetContext
                    && $0.selection.peakAllocatedBytes + headroom <= budget
            }.map(\.slots).max()
            qualifiedSlots = max(minimumSlots, roomy ?? catalog.runtimeDefaults.expertCacheSlots)
        } else {
            qualifiedSlots = cacheDominates ? minimumSlots
                : max(minimumSlots, catalog.runtimeDefaults.expertCacheSlots)
        }
        let baseline = legal.filter { $0.slots == qualifiedSlots && $0.chunk == defaultChunk }
        let initialPool = baseline.isEmpty ? legal : baseline
        let reusable = initialPool.filter {
            guard let variant = ModelVariant(rawValue: summary.architectureID),
                  let config = ArchConfig.registeredArchitectures[variant] else { return false }
            let minimum = minimumUsefulRetention(config: config, context: $0.selection.contextTokens)
            return minimum > 0 && $0.retainedBytes >= minimum
        }
        // Balanced favors a usable conversation snapshot over a few extra
        // projection mappings. A tiny unusable reserve buys no prefix reuse.
        let pool = profile == .balanced && !reusable.isEmpty ? reusable : initialPool
        // A dense model that has to stream keeps its default context before it
        // keeps more layers: a layer is worth a percent or two of speed.
        let streamsDense = weights.expertLayers.isEmpty
            && !pool.contains { $0.denseLayers.count == weights.denseGroupBytes.count }
        let minimumContext = contextOverride ?? min(streamsDense && DenseResidencyPolicy.readsAhead
                                                        ? catalog.runtimeDefaults.contextTokens : 2_048,
                                                    pool.map { $0.selection.contextTokens }.max()!)
        let mustStream = mustStream(catalog: catalog, summary: summary, budget: budget,
            chunk: defaultChunk, memoryBytes: device.unifiedMemoryBytes)
        let keepsNoLayers = mustStream && profile == .context
        // Speed and Balanced first preserve as much dense residency as fits at
        // a useful context. Context may trade residency for a larger window.
        let affordablePool: [Candidate]
        if cacheDominates || keepsNoLayers || (streamsDense && !DenseResidencyPolicy.readsAhead) {
            // Mandatory expert caches and pageable dense layers can thrash when
            // partial residency nearly fills memory. Start with streaming;
            // comparable healthy observations may still select residency.
            affordablePool = pool.filter { $0.denseLayers.isEmpty }
        } else if profile != .context, let retained = pool.filter({ $0.selection.contextTokens >= minimumContext }).map({ $0.denseLayers.count }).max() {
            affordablePool = pool.filter { $0.denseLayers.count == retained }
        } else { affordablePool = pool }
        let affordable = affordablePool.map { $0.selection.contextTokens }.max() ?? minimumContext
        // Initial windows are useful defaults, not arbitrary fractions of the
        // affordable maximum. Actual requests may require a larger window.
        let target = profile == .context ? affordable
            : min(affordable, max(minimumContext,
                profile == .balanced && !cacheDominates ? 16_384 : catalog.runtimeDefaults.contextTokens))
        let required = contextOverride ?? AppContextLengthOption.options(for: descriptor).map(\.tokens).last { $0 <= target } ?? 2_048
        // Once a plan is ruled out for paging, step down to the next one this
        // order prefers that needs clearly less memory, rather than to the
        // smallest plan of all. For Ornith 1.5 122B on a 16 GB M2 that kept its
        // projection layers resident at 8 slots, 1.61 tokens per second
        // without paging, where the smallest plan streamed them at 0.97.
        // Paging at another context counts too when the context is named, or
        // naming it would bring back a plan this Mac had no room for.
        let seen = mustStream && contextOverride != nil && !observations.isEmpty
            ? candidates(catalog: catalog, descriptor: descriptor, summary: summary, budget: budget,
                         memoryBytes: device.unifiedMemoryBytes, recommendedChunk: defaultChunk,
                         retainConversation: profile != .speed) + legal
            : legal
        let ruledOut = seen.filter {
            InferencePlanSelector.isQuarantined($0.selection.id, observations: observations)
        }
        let ceiling = ruledOut.map(\.selection.peakAllocatedBytes).min().map { $0 / 10 * 9 }
        let belowCeiling: (Candidate) -> Bool = { candidate in
            ceiling.map { candidate.selection.peakAllocatedBytes <= $0 } ?? true
        }
        // Saved timings are shared by the profiles, and a measured plan beats
        // an unmeasured one. So Context considers no plan that keeps layers,
        // and Speed and Balanced consider the slow plans that keep none only
        // when nothing else is left.
        let selectable: [Candidate]
        let keepingNone = legal.filter { $0.denseLayers.isEmpty }
        if keepsNoLayers {
            selectable = keepingNone
        } else if mustStream {
            let healthy = legal.filter {
                $0.selection.contextTokens >= required && belowCeiling($0)
                    && !InferencePlanSelector.isQuarantined($0.selection.id, observations: observations)
            }
            let keeping = healthy.filter { !$0.denseLayers.isEmpty }
            selectable = [keeping, healthy].first { !$0.isEmpty } ?? keepingNone
        } else { selectable = legal }
        let chunkedPrefillFloor = RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill
        func preferred(_ candidates: [Candidate], steppingDown: Bool = false) -> Candidate? {
            candidates.filter { $0.selection.contextTokens == required && belowCeiling($0) }.sorted {
                if $0.denseLayers.count != $1.denseLayers.count { return $0.denseLayers.count > $1.denseLayers.count }
                if steppingDown {
                    let aChunked = $0.slots >= chunkedPrefillFloor
                    let bChunked = $1.slots >= chunkedPrefillFloor
                    if aChunked != bChunked { return aChunked }
                    if $0.chunk != $1.chunk { return $0.chunk > $1.chunk }
                    return $0.selection.peakAllocatedBytes > $1.selection.peakAllocatedBytes
                }
                return $0.selection.peakAllocatedBytes < $1.selection.peakAllocatedBytes
            }.first
        }
        // The usual pool holds only the qualified cache size, so a step down
        // may have to look at every legal plan.
        let fallback = preferred(affordablePool, steppingDown: ceiling != nil)
            ?? (ceiling == nil ? nil : preferred(selectable, steppingDown: true))
            ?? pool.min { $0.selection.peakAllocatedBytes < $1.selection.peakAllocatedBytes }!
        let objective = InferencePlanningObjective(rawValue: profile.rawValue) ?? .balanced
        guard let selected = try? InferencePlanSelector.select(candidates: selectable.map(\.selection),
            observations: observations, workloadKey: workloadKey, objective: objective,
            budgetBytes: budget, requiredContextTokens: required, expectedOutputTokens: 128,
            fallbackID: fallback.selection.id),
              let candidate = selectable.first(where: { $0.selection.id == selected.candidate.id }) else { return nil }
        let dense = !weights.denseGroupBytes.isEmpty
        return AppAutomaticMemoryPlan(profile: profile, contextTokens: candidate.selection.contextTokens,
            expertCacheSlots: candidate.slots, estimatedWorkingSetBytes: candidate.estimate.peakAllocatedBytes,
            safeBudgetBytes: budget,
            denseResidencyPolicy: dense && candidate.denseLayers.count < weights.denseGroupBytes.count
                ? .bounded(residentLayers: candidate.denseLayers) : .resident,
            residencyMode: candidate.estimate.mode,
            residentLayerCount: dense ? candidate.denseLayers.count : nil,
            streamedBytesPerToken: candidate.estimate.streamedDenseBytesPerToken,
            prefillChunkTokens: candidate.chunk, evidence: selected.evidence,
            candidateID: candidate.selection.id, retainedConversationBytes: Int(candidate.retainedBytes))
    }
}
