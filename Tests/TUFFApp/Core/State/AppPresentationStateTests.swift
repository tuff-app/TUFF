import Foundation
import Testing
@testable import TUFFAppCore

@Suite struct AppPresentationStateTests {
    @Test func loadFailureIsVisibleAndRetryable() {
        let state = AppPresentationState.resolve(Self.installedSnapshot(
            loadState: .failed(.modelLoadFailed("synthetic"))))
        #expect(state.label == "Model load failed")
        #expect(state.detail == "Model load failed: synthetic")
        #expect(state.severity == .error)
    }

    @Test func readinessFailureIsStoppedNotActive() {
        var snapshot = Self.installedSnapshot(loadState: .notLoaded)
        snapshot.requiresInstallation = true
        snapshot.installReadiness = .failed("disk probe failed")
        let state = AppPresentationState.resolve(snapshot)
        #expect(state.label == "Storage check failed")
        #expect(state.detail == "disk probe failed")
        #expect(!state.showsActivity)
    }

    @Test func conversationActionOnlyExposesIdleRecovery() {
        var snapshot = Self.installedSnapshot(loadState: .notLoaded)
        #expect(AppPresentationState.resolve(snapshot).conversationAction == .load)

        snapshot.loadState = .failed(.modelLoadFailed("synthetic"))
        #expect(AppPresentationState.resolve(snapshot).conversationAction == .retryLoad)

        snapshot.loadState = .ready(
            modelDirectory: URL(fileURLWithPath: "/tmp/model.gturbo"),
            loadSeconds: 1)
        snapshot.hasStaleRuntime = true
        #expect(AppPresentationState.resolve(snapshot).conversationAction == .reload)

        snapshot.hasStaleRuntime = false
        #expect(AppPresentationState.resolve(snapshot).conversationAction == nil)

        snapshot.loadState = .loading(.tokenizer)
        #expect(AppPresentationState.resolve(snapshot).conversationAction == nil)

        snapshot.loadState = .unloading
        #expect(AppPresentationState.resolve(snapshot).conversationAction == nil)
    }

    @Test func lifecyclePriorityTable() {
        let ready = AppModelLoadState.ready(
            modelDirectory: URL(fileURLWithPath: "/tmp/model.gturbo"), loadSeconds: 1)
        var cases: [(AppPresentationSnapshot, String, Bool)] = []

        var snapshot = Self.installedSnapshot(loadState: .notLoaded)
        snapshot.requiresInstallation = true
        snapshot.installState = .checking
        cases.append((snapshot, "Checking installation", true))
        snapshot.installState = .cancelling
        cases.append((snapshot, "Cancelling installation", true))
        snapshot.installState = .cancelled
        cases.append((snapshot, "Download paused", false))
        snapshot.installState = .failed("network")
        cases.append((snapshot, "Installation failed", false))

        snapshot = Self.installedSnapshot(loadState: .cancelling)
        cases.append((snapshot, "Cancelling load", true))
        snapshot.loadState = .unloading
        cases.append((snapshot, "Unloading model", true))

        snapshot = Self.installedSnapshot(loadState: ready)
        snapshot.isRunning = true
        snapshot.generationPhase = .prefill
        cases.append((snapshot, "Prefill", false))
        snapshot.generationPhase = .decode
        cases.append((snapshot, "Generating", false))
        snapshot.isGenerationCancellationPending = true
        cases.append((snapshot, "Stopping", true))

        for (input, label, activity) in cases {
            let state = AppPresentationState.resolve(input)
            #expect(state.label == label)
            #expect(state.showsActivity == activity)
        }

        // A stale runtime precedes the last run.
        snapshot = Self.installedSnapshot(loadState: ready)
        snapshot.hasStaleRuntime = true
        snapshot.lastStopReason = .maxTokens
        #expect(AppPresentationState.resolve(snapshot).label == "Reload required")

        // Loading shows activity.
        snapshot = Self.installedSnapshot(loadState: .loading(.tokenizer))
        #expect(AppPresentationState.resolve(snapshot).showsActivity)

        // Installed and ready labels.
        snapshot = Self.installedSnapshot(loadState: .notLoaded)
        #expect(AppPresentationState.resolve(snapshot).label == "Installed · Not loaded")
        snapshot.loadState = ready
        #expect(AppPresentationState.resolve(snapshot).label == "Ready")

        // Prefill progress uses a compact fraction label.
        snapshot = Self.installedSnapshot(loadState: ready)
        snapshot.isRunning = true
        snapshot.generationPhase = .prefill
        snapshot.livePrefillDone = 128
        snapshot.livePrefillTotal = 514
        #expect(AppPresentationState.resolve(snapshot).label == "Prefill (128/514)")
    }

    private static func installedSnapshot(loadState: AppModelLoadState) -> AppPresentationSnapshot {
        AppPresentationSnapshot(requiresInstallation: false,
                                installState: .idle,
                                installReadiness: .checking,
                                loadState: loadState,
                                hasStaleRuntime: false,
                                isRunning: false,
                                isGenerationCancellationPending: false,
                                generationPhase: .idle)
    }
}
