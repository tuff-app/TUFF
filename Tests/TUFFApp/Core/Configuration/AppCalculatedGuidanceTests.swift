import Testing
import TUFFModelCatalog
import TUFFInferenceTypes
import TUFFRuntimeDescriptions
@testable import TUFFAppCore

@Suite struct AppCalculatedGuidanceTests {
    @Test func sharedArchitectureCheckpointsKeepTheirOwnLayoutAndSettings() throws {
        let base = AppModelInstallDescriptor(catalog: TUFFModelCatalog.gemma4_26B_A4B)
        let derivative = AppModelInstallDescriptor(catalog: TUFFModelCatalog.gemma4_26B_Heretic)
        let baseLayout = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: base))
        let derivativeLayout = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: derivative))
        #expect(baseLayout.architectureID == derivativeLayout.architectureID)
        #expect(baseLayout.modelID != derivativeLayout.modelID)
        #expect(derivativeLayout.packedResidentPayloadBytes > baseLayout.packedResidentPayloadBytes)
        #expect(base.settingsProfileKey != derivative.settingsProfileKey)
        #expect(base.installDirectoryName != derivative.installDirectoryName)
        #expect(base.imageCompanion != nil)
        #expect(derivative.imageCompanion?.repoID == derivative.repoID)
        #expect(derivative.imageCompanion?.repoID != base.imageCompanion?.repoID)
    }
    private var device: TUFFDeviceCapabilities {
        .init(unifiedMemoryBytes: 16 << 30, macOSMajorVersion: 26, appleSiliconGeneration: 2)
    }
    @Test func everyCatalogModelHasPinnedPreinstallLayoutCounts() throws {
        for catalog in TUFFModelCatalog.all {
            let descriptor = AppModelInstallDescriptor(catalog: catalog)
            let layout = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
            #expect(layout.architectureID == catalog.architecture.id.rawValue)
            #expect(layout.packedResidentPayloadBytes > 0)
            try layout.layout.validate()
            if descriptor.usesExpertCache {
                #expect(!layout.layout.expertLayers.isEmpty)
                #expect(layout.layout.expertLayers.allSatisfy { $0.bytesPerExpert > 0 })
            } else {
                #expect(!layout.layout.denseGroupBytes.isEmpty)
                #expect(layout.minimumDenseStagingBytes > 0)
            }
        }
    }
    /// Kept layers are wired and streamed ones bypass the file cache, so a
    /// dense model larger than memory keeps every layer that fits.
    @Test func aDenseModelLargerThanMemoryKeepsTheLayersThatFit() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.qwen38_27B)
        let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device,
            profile: .speed, useBundledLayout: true, contextTokens: 2_048))
        let kept = try #require(plan.residentLayerCount)
        #expect(kept >= 32 && kept < 48)
        #expect(plan.residencyMode == .partial)
        #expect(plan.denseResidencyPolicy == .bounded(residentLayers: AppAutomaticLayoutPlanner.spreadLayers(kept, of: 64)))
        #expect(plan.estimatedWorkingSetBytes <= plan.safeBudgetBytes)
    }
    /// The default context comes before more layers, and some memory stays free.
    @Test func aStreamedDenseModelKeepsItsDefaultContextAndSomeRoom() throws {
        let catalog = TUFFModelCatalog.qwen38_27B
        for profile in [AppAutomaticMemoryProfile.speed, .balanced] {
            let plan = try #require(AppAutomaticMemoryPlanner.plan(for: AppModelInstallDescriptor(catalog: catalog),
                on: device, profile: profile, useBundledLayout: true))
            #expect(plan.contextTokens >= catalog.runtimeDefaults.contextTokens)
            #expect(plan.residencyMode == .partial)
            #expect(plan.estimatedWorkingSetBytes <= plan.safeBudgetBytes - device.unifiedMemoryBytes / 16)
        }
    }
    /// Context is the low-memory choice for a dense model larger than memory:
    /// no layers kept on any Mac that has to stream it, even when saved
    /// timings favor a plan that keeps some.
    @Test func contextKeepsNoLayersOfADenseModelLargerThanMemory() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.qwen38_27B)
        let summary = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
        for context in [nil, 8_192] as [Int?] {
            let observations = [0, 34].flatMap { layers in (0..<3).map { _ in
                InferencePlanObservation(candidateID: "c8192-e16-d\(layers)-p256", workloadKey: "fixture",
                    decodeTokens: 16, decodeSeconds: layers == 0 ? 80 : 16, timeToFirstTokenSeconds: 5)
            } }
            let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device, profile: .context,
                layoutSummary: summary, observations: observations, workloadKey: "fixture", contextTokens: context))
            #expect(plan.residentLayerCount == 0)
            #expect(plan.residencyMode == .streamed)
            #expect(plan.contextTokens >= 8_192)
            #expect(plan.estimatedWorkingSetBytes <= plan.safeBudgetBytes)
        }
    }
    /// Three slow answers on Context must not leave Speed and Balanced on its
    /// zero-layer plan, whether or not they have timings of their own.
    @Test func contextTimingsDoNotSlowTheOtherProfiles() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.qwen38_27B)
        let summary = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
        func plan(_ profile: AppAutomaticMemoryProfile, _ observations: [InferencePlanObservation]) throws -> AppAutomaticMemoryPlan {
            try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device, profile: profile,
                layoutSummary: summary, observations: observations, workloadKey: "fixture"))
        }
        let context = try plan(.context, [])
        let slow = (0..<3).map { _ in
            InferencePlanObservation(candidateID: context.candidateID!, workloadKey: "fixture",
                decodeTokens: 16, decodeSeconds: 80, timeToFirstTokenSeconds: 5)
        }
        for profile in [AppAutomaticMemoryProfile.speed, .balanced] {
            let fresh = try plan(profile, [])
            let after = try plan(profile, slow)
            #expect(try #require(fresh.residentLayerCount) >= 32)
            #expect(after.candidateID == fresh.candidateID)
            // Paging still steps it down.
            let paged = try plan(profile, slow + [.init(candidateID: fresh.candidateID!, workloadKey: "fixture",
                decodeTokens: 16, decodeSeconds: 16, timeToFirstTokenSeconds: 5, swapGrowthBytes: 3 << 30)])
            #expect(paged.estimatedWorkingSetBytes <= fresh.estimatedWorkingSetBytes / 10 * 9)
            #expect(try #require(paged.residentLayerCount) > 0)
        }
    }
    /// Paging on a plan that keeps three layers leaves room for none, so the
    /// good timings of a much larger plan must not bring that one back.
    @Test func theLastPagingStepKeepsNoLayers() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.qwen38_27B)
        let good = (0..<3).map { _ in
            InferencePlanObservation(candidateID: "c8192-e16-d34-p256", workloadKey: "fixture",
                decodeTokens: 16, decodeSeconds: 16, timeToFirstTokenSeconds: 5)
        }
        // The second ceiling is below even the plan that keeps none.
        for (paged, context) in [(["c8192-e16-d3-p256"], nil),
                                 (["c8192-e16-d3-p256", "c4096-e16-d3-p256"], 8_192)] as [([String], Int?)] {
            let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device, profile: .speed,
                layoutSummary: AppAutomaticMemoryPlanner.predictedLayout(for: descriptor),
                observations: good + paged.map { .init(candidateID: $0, workloadKey: "fixture", decodeTokens: 16,
                    decodeSeconds: 16, timeToFirstTokenSeconds: 5, swapGrowthBytes: 3 << 30) },
                workloadKey: "fixture", contextTokens: context))
            #expect(plan.residentLayerCount == 0)
        }
    }
    /// The last step down stays below the plan that paged, even when a roomier
    /// plan that keeps none has better timings.
    @Test func theLastPagingStepStaysBelowThePlanThatPaged() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.qwen38_27B)
        let good = ["c8192-e16-d1-p256", "c65536-e16-d0-p256"].flatMap { id in (0..<3).map { _ in
            InferencePlanObservation(candidateID: id, workloadKey: "fixture",
                decodeTokens: 16, decodeSeconds: id.contains("d1") ? 70 : 80, timeToFirstTokenSeconds: 5)
        } }
        let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device, profile: .speed,
            layoutSummary: AppAutomaticMemoryPlanner.predictedLayout(for: descriptor),
            observations: good + [.init(candidateID: "c8192-e16-d3-p256", workloadKey: "fixture", decodeTokens: 16,
                decodeSeconds: 16, timeToFirstTokenSeconds: 5, swapGrowthBytes: 3 << 30)],
            workloadKey: "fixture"))
        #expect(plan.candidateID == "c8192-e16-d0-p256")
    }
    /// Naming the context must not undo a step down caused at another one.
    @Test func pagingAtAnotherContextCountsWhenTheContextIsNamed() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.qwen38_27B)
        let observations = (0..<3).map { _ in
            InferencePlanObservation(candidateID: "c8192-e16-d0-p256", workloadKey: "fixture",
                decodeTokens: 16, decodeSeconds: 80, timeToFirstTokenSeconds: 5)
        } + [.init(candidateID: "c4096-e16-d5-p256", workloadKey: "fixture",
                   decodeTokens: 16, decodeSeconds: 80, timeToFirstTokenSeconds: 5, swapGrowthBytes: 3 << 30)]
        for context in [nil, 8_192] as [Int?] {
            let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device, profile: .speed,
                layoutSummary: AppAutomaticMemoryPlanner.predictedLayout(for: descriptor),
                observations: observations, workloadKey: "fixture", contextTokens: context))
            #expect(plan.candidateID == "c8192-e16-d0-p256")
        }
    }
    /// Timings of a model that fits count the same with and without a named context.
    @Test func timingsOfADenseModelThatFitsDoNotDependOnNamingTheContext() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.gemma4_12B_QAT)
        let summary = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
        let observations = (0..<3).map { _ in
            InferencePlanObservation(candidateID: "c204800-e16-d0-p256", workloadKey: "fixture",
                decodeTokens: 16, decodeSeconds: 16, timeToFirstTokenSeconds: 5)
        }
        for context in [nil, 204_800] as [Int?] {
            let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device, profile: .speed,
                layoutSummary: summary, observations: observations, workloadKey: "fixture", contextTokens: context))
            #expect(plan.candidateID == "c204800-e16-d0-p256")
        }
    }
    /// A dense model that fits at a short context still trades layers for the
    /// longest one, and asking for that context by name gives the same plan.
    @Test func contextStillKeepsLayersOfADenseModelThatFits() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.gemma4_12B_QAT)
        let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device,
            profile: .context, useBundledLayout: true))
        let named = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device,
            profile: .context, useBundledLayout: true, contextTokens: plan.contextTokens))
        #expect(try #require(plan.residentLayerCount) > 0)
        #expect(named.residentLayerCount == plan.residentLayerCount)
    }
    /// Saved timings can pick among plans, but no plan that wires layers may
    /// use the room left for other apps.
    @Test func noPlanThatKeepsSomeLayersUsesTheSpareRoom() throws {
        let catalog = TUFFModelCatalog.qwen38_27B
        let descriptor = AppModelInstallDescriptor(catalog: catalog)
        let summary = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
        let budget = device.safeAppMemoryBudgetBytes
        let partial = AppAutomaticLayoutPlanner.candidates(catalog: catalog, descriptor: descriptor, summary: summary,
            budget: budget, memoryBytes: device.unifiedMemoryBytes).filter { !$0.denseLayers.isEmpty }
        #expect(!partial.isEmpty)
        #expect(partial.allSatisfy { $0.estimate.peakAllocatedBytes <= budget - device.unifiedMemoryBytes / 16 })
    }
    @Test func keptLayersAreSpreadEvenly() {
        #expect(AppAutomaticLayoutPlanner.spreadLayers(0, of: 8) == [])
        #expect(AppAutomaticLayoutPlanner.spreadLayers(4, of: 8) == [0, 2, 4, 6])
        #expect(AppAutomaticLayoutPlanner.spreadLayers(9, of: 8) == Set(0..<8))
        for count in 0...64 { #expect(AppAutomaticLayoutPlanner.spreadLayers(count, of: 64).count == count) }
    }
    @Test func automaticCandidatesIncludeTheQualifiedLargePrefillChunk() throws {
        let descriptor = AppModelInstallDescriptor.gemma4_26B_A4B
        let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device,
            profile: .balanced, useBundledLayout: true))
        #expect(plan.expertCacheSlots == 16)
        #expect(plan.prefillChunkTokens == TUFFModelCatalog.gemma4_26B_A4B.recommendedPrefillChunkTokens(on: device))
        #expect(plan.estimatedWorkingSetBytes <= plan.safeBudgetBytes)
    }
    @Test func denseResidencyCanTakePriorityOverExpendableSnapshots() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.gemma4_12B_QAT)
        let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device,
            profile: .speed, useBundledLayout: true, contextTokens: 2_048))
        #expect(plan.residencyMode == .resident)
        #expect(plan.streamedBytesPerToken == 0)
        #expect(try #require(plan.retainedConversationBytes) < 1 << 30)
        #expect(plan.estimatedWorkingSetBytes <= plan.safeBudgetBytes)
    }
    @Test func oneTimingNeverOverridesRepeatedComparableEvidence() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.qwen38_27B)
        let summary = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
        let observations = (0..<3).map { _ in
            InferencePlanObservation(candidateID: "c2048-e16-d1-p128", workloadKey: "fixture",
                decodeTokens: 16, decodeSeconds: 16, timeToFirstTokenSeconds: 5)
        } + [.init(candidateID: "c2048-e16-d2-p128", workloadKey: "fixture",
                  decodeTokens: 16, decodeSeconds: 0.1, timeToFirstTokenSeconds: 0.1)]
        let selected = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device,
            layoutSummary: summary, observations: observations, workloadKey: "fixture", contextTokens: 2_048))
        #expect(selected.residentLayerCount == 1)
        #expect(selected.evidence == .observed)
    }
}
