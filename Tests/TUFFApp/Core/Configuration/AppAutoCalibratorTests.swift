import Foundation
import Synchronization
import Testing
import TUFFModelCatalog
import TUFFInferenceTypes
@testable import TUFFAppCore

@Suite(.serialized) struct AppAutoCalibratorTests {
    private static func withIsolatedAppSupport<T>(
        _ body: (URL) async throws -> T
    ) async throws -> T {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-auto-cal-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let previous = getenv("TUFF_APPLICATION_SUPPORT_ROOT").map { String(cString: $0) }
        setenv("TUFF_APPLICATION_SUPPORT_ROOT", root.path, 1)
        defer {
            if let previous {
                setenv("TUFF_APPLICATION_SUPPORT_ROOT", previous, 1)
            } else {
                unsetenv("TUFF_APPLICATION_SUPPORT_ROOT")
            }
            try? FileManager.default.removeItem(at: root)
        }
        return try await body(root)
    }

    @MainActor
    private static func withIsolatedAppSupportOnMain<T>(
        _ body: @MainActor (URL) async throws -> T
    ) async throws -> T {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-auto-cal-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let previous = getenv("TUFF_APPLICATION_SUPPORT_ROOT").map { String(cString: $0) }
        setenv("TUFF_APPLICATION_SUPPORT_ROOT", root.path, 1)
        defer {
            if let previous {
                setenv("TUFF_APPLICATION_SUPPORT_ROOT", previous, 1)
            } else {
                unsetenv("TUFF_APPLICATION_SUPPORT_ROOT")
            }
            try? FileManager.default.removeItem(at: root)
        }
        return try await body(root)
    }
    @Test func cancelledPrefillPreservesHealthButCannotBecomeATimingSample() {
        let empty = InferencePlanObservation(candidateID: "prefill", workloadKey: "cold-short",
            decodeTokens: 0, decodeSeconds: 0, timeToFirstTokenSeconds: 0)
        let paging = InferencePlanObservation(candidateID: "prefill", workloadKey: "cold-short",
            decodeTokens: 0, decodeSeconds: 0, timeToFirstTokenSeconds: 0, swapGrowthBytes: 4096)
        let pressured = InferencePlanObservation(candidateID: "prefill", workloadKey: "cold-short",
            decodeTokens: 0, decodeSeconds: 0, timeToFirstTokenSeconds: 0, pressure: .warning)
        #expect(!AppAutoPerformanceRecords.accepts(empty))
        #expect(AppAutoPerformanceRecords.accepts(paging))
        #expect(AppAutoPerformanceRecords.accepts(pressured))
        #expect(!AppAutoPerformanceRecords.accepts(.init(candidateID: "invalid", workloadKey: "cold-short",
            decodeTokens: -1, decodeSeconds: 0, timeToFirstTokenSeconds: 0, swapGrowthBytes: 4096)))
    }
    /// The app, `tuff prompt` and `tuff serve` name a run's settings the same
    /// way, in the form records written before 9.1.2 already use.
    @Test func candidateNamesMatchTheRecordedForm() {
        #expect(AppAutoPerformanceRecords.candidateID(contextTokens: 16_384, expertCacheSlots: 16,
            residentDenseLayers: 30, prefillChunkTokens: 512) == "c16384-e16-d30-p512")
    }

    @Test func pagingWritesCountEvenWhenNetSwapOccupancyFalls() {
        #expect(AppAutoMemoryPressureMonitor.pagingBytes(startUsed: 1_000, endUsed: 900,
            startWritten: 2_000, endWritten: 2_500) == 500)
        #expect(AppAutoMemoryPressureMonitor.pagingBytes(startUsed: 1_000, endUsed: 1_200,
            startWritten: 2_000, endWritten: 2_050) == 200)
        #expect(AppAutoMemoryPressureMonitor.pagingBytes(startUsed: 1_000, endUsed: 900,
            startWritten: 2_000, endWritten: 1_900) == 0)
    }
    @Test func smallerExpertCacheProbeCanBuyMoreResidentProjections() throws {
        let descriptor = AppModelInstallDescriptor(catalog: TUFFModelCatalog.ornith15_397B)
        let summary = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
        let device = TUFFDeviceCapabilities(unifiedMemoryBytes: 16 << 30, macOSMajorVersion: 26, appleSiliconGeneration: 2)
        let legal = AppAutomaticLayoutPlanner.candidates(catalog: TUFFModelCatalog.ornith15_397B,
            descriptor: descriptor, summary: summary, budget: device.safeAppMemoryBudgetBytes,
            memoryBytes: device.unifiedMemoryBytes, contextOverride: 2_048, recommendedChunk: 2_048)
        let baseline = try #require(legal.filter { $0.slots == 16 && $0.chunk == 2_048 }
            .max { $0.denseLayers.count < $1.denseLayers.count })
        let probe = try #require(AppAutoCalibrator.cacheTradeoff(legal,
            targetSlots: baseline.slots / 2, baselineChunk: baseline.chunk))
        #expect(probe.slots < baseline.slots)
        #expect(probe.denseLayers.count > baseline.denseLayers.count)
        #expect(probe.selection.peakAllocatedBytes <= device.safeAppMemoryBudgetBytes)
    }
    private final class Client: AppModelLifecycleClient, AppInferenceEngineReporting, @unchecked Sendable {
        let loaded = Mutex<AppRuntimeOptions?>(nil)
        let probeCount = Mutex<Int>(0)
        let probedOptions = Mutex<[AppRuntimeOptions]>([])
        let attachedEngineIdentity: String?
        let engineIdentity = Mutex<String?>(nil)
        let failLoadForSlots = Mutex<Int?>(nil)
        let injectedFailures = Mutex<Int>(0)
        let slowProbeDelayMs = Mutex<Int>(0)
        let preferredChunk = Mutex<Int?>(nil)

        init(attachedEngineIdentity: String? = nil) {
            self.attachedEngineIdentity = attachedEngineIdentity
        }

        var currentEngineIdentity: String? { engineIdentity.withLock { $0 } }
        var currentInferenceMemoryBytes: UInt64? { nil }
        var currentInferenceTowerBytes: UInt64? { nil }

        func ensureLoaded(modelDirectory: URL, maxContextTokens: Int, options: AppRuntimeOptions,
                          forceLogitsHead: Bool, onState: @escaping @Sendable (AppModelLoadState) -> Void) async throws {
            if let failSlots = failLoadForSlots.withLock({ $0 }), options.expertCacheSlots == failSlots {
                injectedFailures.withLock { $0 += 1 }
                throw AppInferenceError.modelLoadFailed("synthetic candidate failure")
            }
            if let attachedEngineIdentity {
                engineIdentity.withLock { $0 = attachedEngineIdentity }
            }
            loaded.withLock { $0 = options }
            onState(.ready(modelDirectory: modelDirectory, loadSeconds: 0.01))
        }
        func unload() async {
            engineIdentity.withLock { $0 = nil }
        }
        func cancel() {}
        func generate(_ request: AppGenerationRequest) -> AsyncThrowingStream<AppInferenceEvent, Error> {
            probeCount.withLock { $0 += 1 }
            probedOptions.withLock { $0.append(request.runtimeOptions) }
            let delayMs = slowProbeDelayMs.withLock { $0 }
            let fastChunk = preferredChunk.withLock { $0 }
            return AsyncThrowingStream { continuation in
                Task {
                    if delayMs > 0 {
                        try? await Task.sleep(for: .milliseconds(delayMs))
                        if Task.isCancelled { continuation.finish(); return }
                    }
                    let slots = request.runtimeOptions.expertCacheSlots
                    let chunk = request.runtimeOptions.prefillChunkTokens
                    let seconds: Double
                    if let fastChunk {
                        seconds = (chunk == fastChunk && slots == 16) ? 0.5 : 3.0
                    } else {
                        seconds = slots == 16 ? 1.0 : (slots > 16 ? 3.0 : 2.0)
                    }
                    continuation.yield(.finished(AppDiagnostics(generatedTokens: 16, stopReason: .maxTokens,
                        promptTokenCount: 24, prefillSeconds: 0.5, timeToFirstTokenSeconds: 0.1,
                        decodeSeconds: seconds, tokensPerSecond: 16 / seconds,
                        peakMemoryBytes: nil, runtimeOptions: request.runtimeOptions)))
                    continuation.finish()
                }
            }
        }
    }

    @Test func repeatedProbesRejectASlowerLargerCacheAndRestoreTheSelectedRuntime() async throws {
        try await Self.withIsolatedAppSupport { _ in
            let descriptor = AppModelInstallDescriptor.qwen36
            let summary = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
            let device = TUFFDeviceCapabilities(unifiedMemoryBytes: 16 << 30, macOSMajorVersion: 26, appleSiliconGeneration: 2)
            let baseline = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device,
                profile: .speed, layoutSummary: summary, contextTokens: 2_048))
            let client = Client()
            let records = Mutex<[InferencePlanObservation]>([])
            let selected = try await AppAutoCalibrator.run(client: client, lifecycle: client,
                directory: URL(fileURLWithPath: "/synthetic-fixture"), descriptor: descriptor, device: device,
                summary: summary, baseline: baseline, options: AppRuntimeOptions(), forceLogitsHead: true,
                record: { _, observation in records.withLock { $0.append(observation) } },
                observations: { _ in records.withLock { $0 } })
            #expect(selected.expertCacheSlots == 16)
            #expect(selected.evidence == .observed)
            #expect(records.withLock { $0.count } <= AppAutoCalibrator.maximumCandidates * 3)
            #expect(records.withLock { $0.filter { $0.candidateID == selected.candidateID }.count } >= 3)
            #expect(client.loaded.withLock { $0?.expertCacheSlots } == selected.expertCacheSlots)
            #expect(client.loaded.withLock { $0?.prefillChunkTokens } == selected.prefillChunkTokens)
            // Calibration must also probe a distinct prefill chunk size on MoE models.
            let distinctChunks = Set(client.probedOptions.withLock { $0.map(\.prefillChunkTokens) })
            #expect(distinctChunks.count >= 2)
        }
    }

    @Test func calibrationObservationsCarryIntoRealChatSelectionUntilRealRunsExist() throws {
        let a = InferencePlanCandidate(id: "plan-a", contextTokens: 8_192, peakAllocatedBytes: 4 << 30,
                                       estimatedSecondsPerDecodeToken: 0.05, estimatedTimeToFirstTokenSeconds: 0.5)
        let b = InferencePlanCandidate(id: "plan-b", contextTokens: 8_192, peakAllocatedBytes: 4 << 30,
                                       estimatedSecondsPerDecodeToken: 0.08, estimatedTimeToFirstTokenSeconds: 0.8)
        let calObservations: [InferencePlanObservation] = (0..<3).flatMap { _ in
            [
                InferencePlanObservation(candidateID: a.id, workloadKey: "calibration-short-t0",
                                         decodeTokens: 16, decodeSeconds: 2.0, timeToFirstTokenSeconds: 0.4),
                InferencePlanObservation(candidateID: b.id, workloadKey: "calibration-short-t0",
                                         decodeTokens: 16, decodeSeconds: 1.0, timeToFirstTokenSeconds: 0.2),
            ]
        }
        // Before any real-chat observations exist, calibration guides real chats.
        let fromCalibration = try InferencePlanSelector.select(
            candidates: [a, b], observations: calObservations,
            workloadKey: "text-cold-short-t0-s0", objective: .balanced,
            budgetBytes: 8 << 30, requiredContextTokens: 8_192, expectedOutputTokens: 64)
        #expect(fromCalibration.candidate.id == b.id)
        #expect(fromCalibration.evidence == .observed)

        // Thermal-matched calibration takes precedence when present.
        let thermalCal = calObservations + (0..<3).flatMap { _ in
            [
                InferencePlanObservation(candidateID: a.id, workloadKey: "calibration-short-t2",
                                         decodeTokens: 16, decodeSeconds: 1.1, timeToFirstTokenSeconds: 0.2),
                InferencePlanObservation(candidateID: b.id, workloadKey: "calibration-short-t2",
                                         decodeTokens: 16, decodeSeconds: 2.5, timeToFirstTokenSeconds: 0.5),
            ]
        }
        let thermalPicked = try InferencePlanSelector.select(
            candidates: [a, b], observations: thermalCal,
            workloadKey: "text-cold-short-t2-s0", objective: .balanced,
            budgetBytes: 8 << 30, requiredContextTokens: 8_192, expectedOutputTokens: 64)
        #expect(thermalPicked.candidate.id == a.id)

        // Once comparable real-chat observations exist, real chats take over cleanly.
        let withRealChats = calObservations + (0..<3).flatMap { _ in
            [
                InferencePlanObservation(candidateID: a.id, workloadKey: "text-cold-short-t0-s0",
                                         decodeTokens: 32, decodeSeconds: 1.2, timeToFirstTokenSeconds: 0.2),
                InferencePlanObservation(candidateID: b.id, workloadKey: "text-cold-short-t0-s0",
                                         decodeTokens: 32, decodeSeconds: 3.0, timeToFirstTokenSeconds: 0.5),
            ]
        }
        let fromReal = try InferencePlanSelector.select(
            candidates: [a, b], observations: withRealChats,
            workloadKey: "text-cold-short-t0-s0", objective: .balanced,
            budgetBytes: 8 << 30, requiredContextTokens: 8_192, expectedOutputTokens: 64)
        #expect(fromReal.candidate.id == a.id)
        #expect(fromReal.evidence == .observed)

        // Under `.context`, real runs on a smaller-context plan must not
        // suppress calibration evidence for the max-context candidates.
        let smallCtx = InferencePlanCandidate(id: "small-4k", contextTokens: 4_096, peakAllocatedBytes: 3 << 30,
                                              estimatedSecondsPerDecodeToken: 0.04, estimatedTimeToFirstTokenSeconds: 0.3)
        let largeA = InferencePlanCandidate(id: "large-a", contextTokens: 16_384, peakAllocatedBytes: 5 << 30,
                                            estimatedSecondsPerDecodeToken: 0.05, estimatedTimeToFirstTokenSeconds: 0.5)
        let largeB = InferencePlanCandidate(id: "large-b", contextTokens: 16_384, peakAllocatedBytes: 5 << 30,
                                            estimatedSecondsPerDecodeToken: 0.09, estimatedTimeToFirstTokenSeconds: 0.9)
        let mixedContextObs: [InferencePlanObservation] = (0..<3).flatMap { _ in
            [
                InferencePlanObservation(candidateID: smallCtx.id, workloadKey: "text-cold-short-t0-s0",
                                         decodeTokens: 32, decodeSeconds: 1.0, timeToFirstTokenSeconds: 0.2),
                InferencePlanObservation(candidateID: largeA.id, workloadKey: "calibration-short-t0",
                                         decodeTokens: 16, decodeSeconds: 2.5, timeToFirstTokenSeconds: 0.5),
                InferencePlanObservation(candidateID: largeB.id, workloadKey: "calibration-short-t0",
                                         decodeTokens: 16, decodeSeconds: 1.0, timeToFirstTokenSeconds: 0.2),
            ]
        }
        let contextSelected = try InferencePlanSelector.select(
            candidates: [smallCtx, largeA, largeB], observations: mixedContextObs,
            workloadKey: "text-cold-short-t0-s0", objective: .context,
            budgetBytes: 8 << 30, requiredContextTokens: 4_096, expectedOutputTokens: 64)
        #expect(contextSelected.candidate.id == largeB.id)
        #expect(contextSelected.evidence == .observed)
    }

    @Test func lowSlotMoEDoesNotProbeDuplicatePrefillChunksWhenPrefillIsDisabled() async throws {
        try await Self.withIsolatedAppSupport { _ in
            let descriptor = AppModelInstallDescriptor.qwen36
            let summary = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
            let device = TUFFDeviceCapabilities(unifiedMemoryBytes: 16 << 30, macOSMajorVersion: 26, appleSiliconGeneration: 2)
            let base = try #require(AppAutomaticMemoryPlanner.plan(for: descriptor, on: device,
                profile: .balanced, layoutSummary: summary, contextTokens: 2_048))
            let lowSlotBaseline = AppAutomaticMemoryPlan(
                profile: base.profile,
                contextTokens: base.contextTokens,
                expertCacheSlots: 8,
                estimatedWorkingSetBytes: base.estimatedWorkingSetBytes,
                safeBudgetBytes: base.safeBudgetBytes,
                denseResidencyPolicy: base.denseResidencyPolicy,
                residencyMode: base.residencyMode,
                residentLayerCount: base.residentLayerCount,
                streamedBytesPerToken: base.streamedBytesPerToken,
                prefillChunkTokens: base.prefillChunkTokens,
                evidence: .calculated,
                candidateID: AppAutoPerformanceRecords.candidateID(
                    contextTokens: base.contextTokens, expertCacheSlots: 8,
                    residentDenseLayers: base.residentLayerCount ?? summary.layout.denseGroupBytes.count,
                    prefillChunkTokens: base.prefillChunkTokens),
                retainedConversationBytes: base.retainedConversationBytes)
            let client = Client()
            let records = Mutex<[InferencePlanObservation]>([])
            _ = try await AppAutoCalibrator.run(client: client, lifecycle: client,
                directory: URL(fileURLWithPath: "/synthetic-fixture"), descriptor: descriptor, device: device,
                summary: summary, baseline: lowSlotBaseline, options: AppRuntimeOptions(expertCacheSlots: 8),
                forceLogitsHead: true,
                record: { _, observation in records.withLock { $0.append(observation) } },
                observations: { _ in records.withLock { $0 } })
            let lowSlotChunks = Set(client.probedOptions.withLock {
                $0.filter { $0.expertCacheSlots < 16 }.map(\.prefillChunkTokens)
            })
            #expect(lowSlotChunks.count <= 1)
        }
    }

    @Test func corruptPerformanceStoreSuppressesAutoCalibrationUntilRealReset() async throws {
        try await Self.withIsolatedAppSupport { root in
            let tuffDir = root.appendingPathComponent("TUFF", isDirectory: true)
            try FileManager.default.createDirectory(at: tuffDir, withIntermediateDirectories: true)
            let fileURL = tuffDir.appendingPathComponent("auto-performance.json")
            try Data("{not valid json".utf8).write(to: fileURL)
            let id = String(repeating: "a", count: 64)
            #expect(AppAutoPerformanceRecords.isCalibrated(identity: id))
            try AppAutoPerformanceRecords.reset()
            #expect(!AppAutoPerformanceRecords.isCalibrated(identity: id))
            AppAutoPerformanceRecords.markCalibrated(identity: id)
            #expect(AppAutoPerformanceRecords.isCalibrated(identity: id))
            try AppAutoPerformanceRecords.reset()
            #expect(!AppAutoPerformanceRecords.isCalibrated(identity: id))
        }
    }

    @Test @MainActor func firstLoadRunsAutoCalibrationOnceColdLaunchReusesLearnedPlanAndResetRetriggers() async throws {
        try await Self.withIsolatedAppSupportOnMain { _ in
            let descriptor = AppModelInstallDescriptor.gemma4_26B_A4B
            let summary = try #require(AppAutomaticMemoryPlanner.predictedLayout(for: descriptor))
            let directory = try makeCompleteModelInstall("auto-cal-first-load")
            defer { try? FileManager.default.removeItem(at: directory) }

            @MainActor func waitForLoadState(_ model: AppModel, _ predicate: (AppModelLoadState) -> Bool) async throws {
                for _ in 0..<400 {
                    if predicate(model.loadState) { return }
                    try await Task.sleep(for: .milliseconds(10))
                }
                Issue.record("Timed out waiting for loadState (current: \(model.loadState))")
            }

            // 1. Cold launch with unattached engine -> attaches to "host-build-v1",
            // runs calibration once, and learns that chunk=256 beats default.
            let client = Client(attachedEngineIdentity: "host-build-v1")
            client.preferredChunk.withLock { $0 = 256 }
            let model = makeAppModel(modelDirectory: directory, client: client,
                                     installer: RepackModelInstallerClient(descriptor: descriptor))
            model.autoCalibratesOnFirstLoad = true
            model.autoCalibrationIsOnBattery = { false }
            model.autoCalibrationLayoutProvider = { _ in summary }

            model.loadModel()
            try await waitForLoadState(model, \.isReady)
            #expect(client.probeCount.withLock { $0 } > 0)
            let learnedChunk = model.runtimeOptions.prefillChunkTokens
            let learnedSlots = model.runtimeOptions.expertCacheSlots
            #expect(learnedChunk == 256)

            // 2. Fresh cold launch (new AppModel & unattached Client): even if
            // a provisional identity is marked calibrated, defers until host
            // attachment, skips probes, and reloads the learned plan.
            let provisionalID = AppAutoPerformanceRecords.identity(
                summary: summary, device: model.deviceCapabilities,
                engineIdentity: nil, modelDirectory: directory)
            AppAutoPerformanceRecords.markCalibrated(identity: provisionalID)
            let coldClient = Client(attachedEngineIdentity: "host-build-v1")
            let coldModel = makeAppModel(modelDirectory: directory, client: coldClient,
                                         installer: RepackModelInstallerClient(descriptor: descriptor))
            coldModel.autoCalibratesOnFirstLoad = true
            coldModel.autoCalibrationIsOnBattery = { false }
            coldModel.autoCalibrationLayoutProvider = { _ in summary }
            coldModel.loadModel()
            try await waitForLoadState(coldModel, \.isReady)
            #expect(coldClient.probeCount.withLock { $0 } == 0)
            #expect(coldModel.runtimeOptions.prefillChunkTokens == 256)
            #expect(coldModel.runtimeOptions.expertCacheSlots == learnedSlots)
            #expect(coldClient.loaded.withLock { $0?.prefillChunkTokens } == 256)

            // 3. Real Reset Auto learning clears persisted state and re-triggers.
            try AppAutoPerformanceRecords.reset()
            coldModel.unloadModel()
            try await waitForLoadState(coldModel) { $0 == .notLoaded }
            coldModel.loadModel()
            try await waitForLoadState(coldModel, \.isReady)
            #expect(coldClient.probeCount.withLock { $0 } > 0)

            // 4. Candidate preparation failure during calibration fires and recovers.
            try AppAutoPerformanceRecords.reset()
            let flakyClient = Client(attachedEngineIdentity: "host-build-v1")
            flakyClient.failLoadForSlots.withLock { $0 = 32 }
            let flakyModel = makeAppModel(modelDirectory: directory, client: flakyClient,
                                          installer: RepackModelInstallerClient(descriptor: descriptor))
            flakyModel.autoCalibratesOnFirstLoad = true
            flakyModel.autoCalibrationIsOnBattery = { false }
            flakyModel.autoCalibrationLayoutProvider = { _ in summary }
            flakyModel.loadModel()
            try await waitForLoadState(flakyModel, \.isReady)
            #expect(flakyModel.loadState.isReady)
            #expect(flakyClient.injectedFailures.withLock { $0 } > 0)

            // 5. Cancelling during calibration marks calibrated so next load skips.
            try AppAutoPerformanceRecords.reset()
            let slowClient = Client(attachedEngineIdentity: "host-build-v1")
            slowClient.slowProbeDelayMs.withLock { $0 = 400 }
            let cancelModel = makeAppModel(modelDirectory: directory, client: slowClient,
                                           installer: RepackModelInstallerClient(descriptor: descriptor))
            cancelModel.autoCalibratesOnFirstLoad = true
            cancelModel.autoCalibrationIsOnBattery = { false }
            cancelModel.autoCalibrationLayoutProvider = { _ in summary }
            cancelModel.loadModel()
            try await waitForLoadState(cancelModel) {
                if case .loading(.calibratingAuto) = $0 { return true }
                return false
            }
            cancelModel.cancelLoad()
            try await waitForLoadState(cancelModel) { $0 == .notLoaded }
            slowClient.slowProbeDelayMs.withLock { $0 = 0 }
            slowClient.probeCount.withLock { $0 = 0 }
            cancelModel.loadModel()
            try await waitForLoadState(cancelModel, \.isReady)
            #expect(slowClient.probeCount.withLock { $0 } == 0)

            // 6. Manual memory (Auto off) never auto-calibrates on load.
            try AppAutoPerformanceRecords.reset()
            slowClient.probeCount.withLock { $0 = 0 }
            cancelModel.unloadModel()
            try await waitForLoadState(cancelModel) { $0 == .notLoaded }
            cancelModel.automaticMemory = false
            cancelModel.loadModel()
            try await waitForLoadState(cancelModel, \.isReady)
            #expect(slowClient.probeCount.withLock { $0 } == 0)
        }
    }
}
