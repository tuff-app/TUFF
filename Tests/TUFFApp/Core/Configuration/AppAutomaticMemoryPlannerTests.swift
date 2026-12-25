import Testing
import TUFFEngine
import TUFFModelCatalog
@testable import TUFFAppCore

@Suite struct AppAutomaticMemoryPlannerTests {
    @Test func aDominantCacheLeavesSnapshotsOffUntilThereIsRoom() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.ornith15_397B)
        let layout = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
        let balanced = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device(16),
            profile: .balanced, layoutSummary: layout))
        let speed = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device(16),
            profile: .speed, layoutSummary: layout))
        let minimum = AppAutomaticLayoutPlanner.minimumUsefulRetention(config: .ornith15_397B,
            context: balanced.contextTokens)
        #expect(balanced.retainedConversationBytes == 0)
        #expect(balanced.estimatedWorkingSetBytes <= balanced.safeBudgetBytes)
        #expect(speed.retainedConversationBytes == 0)
        #expect(balanced.residentLayerCount == 0)
        #expect(speed.residentLayerCount == 0)
        #expect(balanced.contextTokens == 2_048)
        let roomier = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device(32),
            profile: .balanced, layoutSummary: layout))
        #expect(UInt64(roomier.retainedConversationBytes ?? 0) >= minimum)
    }
    /// DeepSeek's 40 layers share one set of expert buffers on a small Mac.
    /// Charging a cache for each layer left no plan, or a tiny prompt block
    /// that read the whole model for every 32 tokens.
    @Test func deepSeekChargesSharedExpertBuffersOnSmallMacs() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.deepseekV41Flash)
        let layout = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
        for memory in [16, 24, 32] as [UInt64] {
            #expect(AppAutomaticLayoutPlanner.runtimeWeights(layout, memoryBytes: memory << 30).expertLayers.count == 1)
            for profile in [AppAutomaticMemoryProfile.speed, .balanced] {
                let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device(memory),
                    profile: profile, layoutSummary: layout))
                #expect(plan.prefillChunkTokens == 2_048)
                #expect(plan.expertCacheSlots == 16)
                #expect(plan.contextTokens >= 2_048)
                #expect(plan.estimatedWorkingSetBytes <= plan.safeBudgetBytes)
            }
        }
        #expect(AppAutomaticLayoutPlanner.runtimeWeights(layout, memoryBytes: 64 << 30) == layout.layout)
    }

    /// Two streamed layers are in memory at a time, and the ones that are
    /// streamed lie apart, so each is read while others are computed.
    @Test func deepSeekStreamsSmallLayersThatLieApart() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.deepseekV41Flash)
        let layout = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
        let bytes = layout.layout.denseGroupBytes, order = AppAutomaticLayoutPlanner.denseOrder(layout)
        #expect(order.sorted() == Array(bytes.indices))
        #expect(order.map { bytes[$0] } == bytes.sorted(by: >))
        for count in 2...12 {
            let streamed = order.suffix(count).sorted()
            #expect(zip(streamed, streamed.dropFirst()).allSatisfy { $1 - $0 > 1 }, "\(streamed)")
            #expect(AppAutomaticLayoutPlanner.stagingBytes(layout, streamed: streamed.map { bytes[$0] })
                    >= 2 * streamed.map { bytes[$0] }.max()!)
        }
        #expect(AppAutomaticLayoutPlanner.stagingBytes(layout, streamed: []) == 0)
        // The whole of it fits beside a useful context on a 16 GB Mac.
        let plan = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device(16),
            profile: .balanced, layoutSummary: layout))
        #expect(plan.residentLayerCount == bytes.count)
    }
    private func device(
        _ gibibytes: UInt64,
        availableGibibytes: UInt64? = nil
    ) -> TUFFDeviceCapabilities {
        TUFFDeviceCapabilities(
            unifiedMemoryBytes: gibibytes * TUFFModelCatalog.oneGiB,
            availableMemoryBytes: availableGibibytes.map {
                $0 * TUFFModelCatalog.oneGiB
            },
            macOSMajorVersion: 26,
            appleSiliconGeneration: 5)
    }

    /// Models already qualified at or above the chunked-prefill floor keep
    /// exactly their qualified count, whatever the Mac.
    @Test func autoKeepsEachModelsQualifiedSlotCount() throws {
        for descriptor in [AppModelInstallDescriptor.minimaxM27, .gemma4E4B] {
            let qualified = try #require(descriptor.catalogID
                .flatMap(TUFFModelCatalog.model(id:)))
                .runtimeDefaults.expertCacheSlots
            for gibibytes in [16 as UInt64, 128] {
                let plan = try #require(AppAutomaticMemoryPlanner.plan(
                    for: descriptor, on: device(gibibytes), profile: .speed))
                #expect(plan.expertCacheSlots == qualified)
            }
        }
    }

    // MARK: - Profiles

    @Test func profilesScaleWithAffordableModelContext() throws {
        for descriptor in [AppModelInstallDescriptor.gemma4E4B, .qwen38FlashNext, .minimaxM27] {
            let longest = try #require(AppAutomaticMemoryPlanner.plan(
                for: descriptor, on: device(64), profile: .context))
            for profile in [AppAutomaticMemoryProfile.speed, .balanced] {
                let plan = try #require(AppAutomaticMemoryPlanner.plan(
                    for: descriptor, on: device(64), profile: profile))
                let target = longest.contextTokens / profile.contextCapacityDivisor
                let expected = AppContextLengthOption.options(for: descriptor).last { $0.tokens <= target }
                #expect(plan.contextTokens == expected?.tokens)
            }
        }
    }

    @Test func moreRAMBuysMoreContextForTheSameCheckpoint() throws {
        let small = try #require(AppAutomaticMemoryPlanner.plan(
            for: .qwen38FlashNext, on: device(16), profile: .balanced))
        let large = try #require(AppAutomaticMemoryPlanner.plan(
            for: .qwen38FlashNext, on: device(64), profile: .balanced))
        #expect(large.contextTokens > small.contextTokens)
        #expect(small.contextTokens >= 16_384)
        #expect(small.estimatedWorkingSetBytes <= small.safeBudgetBytes)
    }

    @Test func contextTakesTheLongestWindowThatFits() throws {
        let balanced = try #require(AppAutomaticMemoryPlanner.plan(
            for: .gemma4E4B, on: device(128), profile: .balanced))
        let longest = try #require(AppAutomaticMemoryPlanner.plan(
            for: .gemma4E4B, on: device(128), profile: .context))

        #expect(longest.contextTokens > balanced.contextTokens)
        #expect(longest.contextTokens
            == TUFFModelCatalog.gemma4_E4B.maximumContextTokens)
        #expect(longest.estimatedWorkingSetBytes <= longest.safeBudgetBytes)
    }

    /// The three profiles order by context and stay inside the budget wherever
    /// the model's own minimum fits. On a Mac too small for the model at all,
    /// the plan is the minimum rather than nothing: hardware eligibility, not
    /// Auto, is what refuses that model.
    @Test(arguments: [8 as UInt64, 16, 64, 128])
    func profilesAreOrderedAndFitWhereverTheyCan(gibibytes: UInt64) throws {
        let capabilities = device(gibibytes)
        let minimum = try #require(AppAutomaticMemoryPlanner.plan(
            for: .minimaxM27, on: capabilities, profile: .speed))
        let modelFitsAtAll = minimum.estimatedWorkingSetBytes <= minimum.safeBudgetBytes
        var previous = 0
        for profile in [AppAutomaticMemoryProfile.speed, .balanced, .context] {
            let plan = try #require(AppAutomaticMemoryPlanner.plan(
                for: .minimaxM27, on: capabilities, profile: profile))
            #expect(plan.contextTokens >= previous)
            if modelFitsAtAll {
                #expect(plan.estimatedWorkingSetBytes <= plan.safeBudgetBytes)
            } else {
                #expect(plan.contextTokens
                    == TUFFModelCatalog.minimaxM27.runtimeDefaults.contextTokens)
            }
            previous = plan.contextTokens
        }
    }

    /// Gemma 4 12B reads all 11 GB of weights for every token. On 16 GB, Auto
    /// used to pick 131K of context for it, and the KV cache on top pushed
    /// the Mac into swapping. It now stops where the weights and KV fit.
    @Test func aDenseModelThatFillsMemoryKeepsAModestContext() throws {
        let plan = try #require(AppAutomaticMemoryPlanner.plan(
            for: AppModelInstallDescriptor(catalog: TUFFModelCatalog.gemma4_12B_QAT),
            on: device(16), profile: .balanced))
        #expect(plan.contextTokens
            >= TUFFModelCatalog.gemma4_12B_QAT.runtimeDefaults.contextTokens)
        #expect(plan.contextTokens <= 16_384)
        #expect(AppAutomaticMemoryPlanner.denseResidentBytes(
            TUFFModelCatalog.gemma4_12B_QAT, context: plan.contextTokens) <= plan.safeBudgetBytes
            || plan.contextTokens == TUFFModelCatalog.gemma4_12B_QAT.runtimeDefaults.contextTokens)
    }

    @Test func theSameDenseModelGetsLongContextWithRoomToSpare() throws {
        let plan = try #require(AppAutomaticMemoryPlanner.plan(
            for: AppModelInstallDescriptor(catalog: TUFFModelCatalog.gemma4_12B_QAT),
            on: device(64), profile: .balanced))
        #expect(plan.contextTokens >= 65_536)
    }

    // MARK: - Applying

    @Test func turningAutoOffPreservesManualMemorySettings() {
        let manual = AppModelSettingsProfile(
            automaticMemory: false,
            contextTokens: 32_768,
            expertCacheSlots: 24)

        let resolved = AppAutomaticMemoryPlanner.applying(
            manual,
            for: .qwen4_35B_A3B,
            on: device(64))

        #expect(resolved == manual)
    }

    @Test func applyingHonoursTheSelectedProfile() throws {
        var profile = AppModelSettingsProfile(automaticMemory: true)
        profile.automaticMemoryProfile = .context
        let resolved = AppAutomaticMemoryPlanner.applying(
            profile, for: .gemma4E4B, on: device(128))
        let expected = try #require(AppAutomaticMemoryPlanner.plan(
            for: .gemma4E4B, on: device(128), profile: .context))

        #expect(resolved.contextTokens == expected.contextTokens)
        #expect(resolved.expertCacheSlots == expected.expertCacheSlots)
    }

    @Test func autoEnablesPrefillWhenItCanAffordTheRequiredCache() throws {
        let descriptor = try #require(AppModelInstallDescriptor.descriptor(
            for: ModelVariant.gptOss_20B))
        var manual = AppModelSettingsProfile(
            automaticMemory: true,
            expertCacheSlots: 4,
            prefillEnabled: false)
        manual.automaticMemoryProfile = .speed

        let resolved = AppAutomaticMemoryPlanner.applying(
            manual,
            for: descriptor,
            on: device(128))

        // Raised to the chunked-prefill floor, not to the 32 Auto used to
        // grow to and not left at the 4 the checkpoint is qualified with.
        #expect(resolved.expertCacheSlots
            == RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill)
        #expect(resolved.prefillEnabled)
    }


    // MARK: - Budget

    @Test func safeBudgetIsAFixedShareOfInstalledMemory() {
        #expect(device(8).safeAppMemoryBudgetBytes == 6 * TUFFModelCatalog.oneGiB)
        #expect(device(16).safeAppMemoryBudgetBytes == 12 * TUFFModelCatalog.oneGiB)
        #expect(device(64).safeAppMemoryBudgetBytes == 48 * TUFFModelCatalog.oneGiB)
    }

    /// The budget used to be capped by whatever was reclaimable at launch,
    /// which made a 16 GB Mac refuse models qualified for 16 GB whenever
    /// something else was open. It now describes the machine, not the moment.
    @Test func launchTimeAvailabilityNoLongerShrinksTheBudget() throws {
        let idle = try #require(AppAutomaticMemoryPlanner.plan(
            for: .qwen4_35B_A3B, on: device(64), profile: .speed))
        let busy = try #require(AppAutomaticMemoryPlanner.plan(
            for: .qwen4_35B_A3B,
            on: device(64, availableGibibytes: 16),
            profile: .speed))

        #expect(busy.safeBudgetBytes == idle.safeBudgetBytes)
        #expect(busy.expertCacheSlots == idle.expertCacheSlots)
    }

    @Test func quarantineStepDownPreservesChunkedPrefillFloorWhenPossible() throws {
        let descriptor = AppModelInstallDescriptor.qwen4_35B_A3B
        let layout = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
        let base = try #require(AppAutomaticMemoryPlanner.plan(
            for: descriptor, on: device(16), profile: .balanced, layoutSummary: layout))
        let baseID = try #require(base.candidateID)
        let paged = InferencePlanObservation(
            candidateID: baseID,
            workloadKey: "default",
            decodeTokens: 32,
            decodeSeconds: 4,
            timeToFirstTokenSeconds: 1,
            pressure: .critical,
            swapGrowthBytes: 256 << 20)
        let stepped = try #require(AppAutomaticMemoryPlanner.plan(
            for: descriptor, on: device(16), profile: .balanced,
            layoutSummary: layout, observations: [paged, paged]))
        #expect(stepped.candidateID != base.candidateID)
        #expect(stepped.expertCacheSlots >= RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill)
        #expect(stepped.prefillChunkTokens > 32 || stepped.estimatedWorkingSetBytes < base.estimatedWorkingSetBytes)
    }
}
