@testable import TUFFEngineAdapter
import Foundation
import Testing
import TUFFEngine
@testable import TUFFAppCore

/// Model-free state coverage for the real client: load failure surfaces
/// before any network or Metal work, idle cancel is a no-op, and a bad
/// request fails the stream with a typed error.
@Suite struct RealInferenceClientStateTests {
    @Test func generationRegistryScopesTerminationToOwningID() async {
        let registry = GenerationTaskRegistry()
        let first = UUID()
        let second = UUID()
        #expect(registry.reserve(first))
        registry.clear(first)
        #expect(registry.reserve(second))
        let secondTask = Task<Void, Never> {
            do { try await Task.sleep(for: .seconds(10)) } catch {}
        }
        registry.attach(secondTask, to: second)

        #expect(registry.take(first) == nil)
        #expect(!secondTask.isCancelled)
        registry.take(second)?.cancel()
        #expect(secondTask.isCancelled)
    }

    @Test func generationRegistryRejectsConcurrentReservationAndClearsByOwner() {
        let registry = GenerationTaskRegistry()
        let first = UUID()
        let second = UUID()
        #expect(registry.reserve(first))
        #expect(!registry.reserve(second))
        registry.clear(second)
        #expect(!registry.reserve(second))
        registry.clear(first)
        #expect(registry.reserve(second))
        registry.clear(second)
    }

    @Test func generationRegistryCancelsTaskAttachedAfterReservationEnded() async {
        let registry = GenerationTaskRegistry()
        let id = UUID()
        #expect(registry.reserve(id))
        registry.clear(id)
        let task = Task<Void, Never> {
            do { try await Task.sleep(for: .seconds(10)) } catch {}
        }
        registry.attach(task, to: id)
        #expect(task.isCancelled)
        let next = UUID()
        #expect(registry.reserve(next))
        registry.clear(next)
    }

    @Test func generationRegistryRetainsCancelledProducerUntilCleanup() async {
        let registry = GenerationTaskRegistry()
        let id = UUID()
        let next = UUID()
        let cleanup = RegistryCleanupGate()
        #expect(registry.reserve(id))
        let producer = Task<Void, Never> {
            await cleanup.wait()
            registry.clear(id)
        }
        registry.attach(producer, to: id)
        registry.takeCurrent()?.cancel()

        #expect(producer.isCancelled)
        #expect(!registry.reserve(next))
        let drain = Task { await registry.waitUntilIdle() }
        // Only the producer's acknowledgement releases the reservation.
        registry.clear(next)
        #expect(!registry.reserve(next))
        await cleanup.open()
        await producer.value
        await drain.value
        #expect(registry.reserve(next))
        registry.clear(next)
    }

    @Test func generationRegistryRemembersCancellationBeforeTaskAttachment() async {
        let registry = GenerationTaskRegistry()
        let id = UUID()
        let next = UUID()
        let cleanup = RegistryCleanupGate()
        #expect(registry.reserve(id))
        #expect(registry.takeCurrent() == nil)
        let drain = Task { await registry.waitUntilIdle() }
        let producer = Task<Void, Never> {
            await cleanup.wait()
            registry.clear(id)
        }
        registry.attach(producer, to: id)

        #expect(producer.isCancelled)
        #expect(!registry.reserve(next))
        await cleanup.open()
        await producer.value
        await drain.value
        #expect(registry.reserve(next))
        registry.clear(next)
    }

    private actor RegistryCleanupGate {
        private var opened = false
        private var waiter: CheckedContinuation<Void, Never>?

        func wait() async {
            guard !opened else { return }
            await withCheckedContinuation { waiter = $0 }
        }

        func open() {
            opened = true
            waiter?.resume()
            waiter = nil
        }
    }

    @Test func generationRunnerPolicyKeepsFusionHeadForPureGreedyAndForcesLogitsForSampling() {
        let request = AppGenerationRequest(
            modelDirectory: URL(fileURLWithPath: "/tmp/model.gturbo"),
            prompt: "hello",
            temperature: 0,
            repetitionPenalty: 1)

        #expect(!RealInferenceSession.forceLogitsHead(for: request))

        // Sampling forces the logits head.
        let sampled = AppGenerationRequest(
            modelDirectory: URL(fileURLWithPath: "/tmp/model.gturbo"),
            prompt: "hello",
            temperature: 0.7,
            repetitionPenalty: 1)

        #expect(RealInferenceSession.forceLogitsHead(for: sampled))
    }

    @Test func generateWithoutLoadedModelFailsWithoutPartialDiagnostics() async throws {
        let client = RealInferenceClient()
        let modelDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-prefill-off-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: modelDirectory,
                                                withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: modelDirectory) }
        let request = AppGenerationRequest(
            modelDirectory: modelDirectory,
            prompt: "hello",
            runtimeOptions: AppRuntimeOptions(prefillEnabled: false))

        var failure: AppInferenceError?
        var partial: AppDiagnostics?
        do {
            for try await event in client.generate(request) {
                if case .failed(let error, let diagnostics) = event {
                    failure = error
                    partial = diagnostics
                }
            }
        } catch let error as AppInferenceError {
            failure = failure ?? error
        } catch {
            Issue.record("unexpected error type: \(error)")
        }

        #expect(failure != nil)
        #expect(partial == nil)
    }

    @Test func ensureLoadedFailsFastForMissingDirectory() async {
        let client = RealInferenceClient()
        var states: [AppModelLoadState] = []
        let recorder = StateRecorder()

        await #expect(throws: AppInferenceError.self) {
            try await client.ensureLoaded(
                modelDirectory: URL(fileURLWithPath: "/nonexistent/model.gturbo"),
                maxContextTokens: 1024,
                options: AppRuntimeOptions(),
                forceLogitsHead: false,
                onState: { recorder.append($0) })
        }
        states = recorder.snapshot()
        #expect(states.first == .loading(.validatingDirectory))
        #expect(states.last?.isFailed == true)
        #expect(!states.contains(.loading(.tokenizer)))
    }

    @Test func generateWithMissingDirectoryFailsStream() async {
        let client = RealInferenceClient()
        let request = AppGenerationRequest(
            modelDirectory: URL(fileURLWithPath: "/nonexistent/model.gturbo"),
            prompt: "hello")

        var failure: AppInferenceError?
        do {
            for try await event in client.generate(request) {
                if case .failed(let error, _) = event { failure = error }
            }
        } catch let error as AppInferenceError {
            failure = failure ?? error
        } catch {
            Issue.record("unexpected error type: \(error)")
        }
        #expect(failure == .modelNotFound("/nonexistent/model.gturbo"))
    }

    @Test func prefillFailureDiagnosticsMarksUnsupportedModeAndReason() {
        let config = PrefillRuntimeConfig.production(chunkTokens: 32)

        let diagnostics = RealInferenceSession.prefillFailureDiagnostics(
            config: config,
            kvStorageMode: .fp16,
            reason: "chunked prefill synthetic unsupported diagnostic")

        #expect(diagnostics.requestedMode == .chunked)
        #expect(diagnostics.executedMode == .unsupported)
        #expect(diagnostics.chunkCompleteness == .unsupported)
        #expect(diagnostics.kvStorageMode == .fp16)
        #expect(diagnostics.unsupportedReason?.contains("synthetic unsupported") == true)
    }
}

private final class StateRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var states: [AppModelLoadState] = []

    func append(_ state: AppModelLoadState) {
        lock.lock()
        states.append(state)
        lock.unlock()
    }

    func snapshot() -> [AppModelLoadState] {
        lock.lock()
        defer { lock.unlock() }
        return states
    }
}
