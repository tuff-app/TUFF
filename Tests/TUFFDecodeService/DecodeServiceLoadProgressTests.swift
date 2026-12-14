@testable import TUFFEngineAdapter
import Foundation
import Synchronization
import Testing
@testable import TUFFAppCore
@testable import TUFFDecodeServiceCore
import TUFFDecodeProtocol

/// Load phases reach a client that asks for them, and only that client.
@Suite(.serialized, .timeLimit(.minutes(1)))
struct DecodeServiceLoadProgressTests {
    private final class PhasedLoad: DecodeServiceInference, @unchecked Sendable {
        static let phases: [AppModelLoadPhase] = [
            .validatingDirectory, .tokenizer, .calibratingAuto, .verifyingWeights,
            .preparingRunner, .mappingImageTower,
        ]
        var currentVisionTowerBytes: UInt64? { nil }

        func ensureLoaded(modelDirectory: URL, maxContextTokens: Int,
                          options: AppRuntimeOptions, forceLogitsHead: Bool,
                          onState: @escaping @Sendable (AppModelLoadState) -> Void) async throws {
            for phase in Self.phases { onState(.loading(phase)) }
            onState(.ready(modelDirectory: modelDirectory, loadSeconds: 0))
        }

        func unload() async {}
        func waitUntilIdle() async {}
        func cancel() {}
        func generate(_ request: AppGenerationRequest)
            -> AsyncThrowingStream<AppInferenceEvent, Error> {
            AsyncThrowingStream { $0.finish() }
        }
    }

    /// Runs one load and returns every event the service wrote for it.
    private static func load(reportsProgress: Bool?) async throws -> (UUID, [DecodeServiceEvent]) {
        let input = Pipe()
        let output = Pipe()
        DecodeUnixSocket.disableSIGPIPE(on: output.fileHandleForWriting.fileDescriptor)
        let service = DecodeService(client: PhasedLoad(),
            input: input.fileHandleForReading, output: output.fileHandleForWriting)
        let run = Task { await service.run() }
        let request = DecodeLoadRequest(modelPath: "/tmp/tuff-fake-model", maxContextTokens: 1_024,
                                        reportsLoadProgress: reportsProgress)
        try input.fileHandleForWriting.write(contentsOf: DecodeFrameCodec.encode(
            DecodeServiceCommand.load(request)))
        let reader = output.fileHandleForReading
        let events = try await Task.detached {
            var events: [DecodeServiceEvent] = []
            while true {
                let event = try DecodeFrameCodec.read(DecodeServiceEvent.self, from: reader)
                events.append(event)
                if event.kind == .ready || event.kind == .failed { return events }
            }
        }.value
        try input.fileHandleForWriting.write(contentsOf: DecodeFrameCodec.encode(
            DecodeServiceCommand.shutdown))
        _ = await run.value
        return (request.requestID, events)
    }

    @Test func aClientThatAsksGetsEveryLoadPhaseBeforeReady() async throws {
        let (requestID, events) = try await Self.load(reportsProgress: true)
        #expect(events.allSatisfy { $0.generationID == requestID })
        #expect(events.map(\.kind) == Array(repeating: .loadProgress, count: 5) + [.ready])
        // Auto tuning runs in the app, so it has no wire name and is skipped.
        #expect(events.compactMap(\.loadPhase) == [
            "validatingDirectory", "tokenizer", "verifyingWeights",
            "preparingRunner", "mappingImageTower",
        ])
    }

    @Test func aClientThatDoesNotAskGetsOnlyTheTerminalEvent() async throws {
        let (_, events) = try await Self.load(reportsProgress: nil)
        #expect(events.map(\.kind) == [.ready])
    }

    @Test func olderFramesStillDecode() throws {
        // A load request and an event as clients and services before the
        // progress fields wrote them.
        let request = try JSONDecoder().decode(DecodeLoadRequest.self, from: Data("""
            {"modelPath":"/m","maxContextTokens":8,"forceLogitsHead":false,
             "requestID":"\(UUID().uuidString)","runtimeOptions":{"expertCacheSlots":16,
             "expertCachePolicy":"lfu","prefillEnabled":true,"prefillChunkTokens":128,
             "rdadvisePolicy":"off","modelVerification":"full-sha256"}}
            """.utf8))
        #expect(request.reportsLoadProgress == nil)
        let event = try JSONDecoder().decode(DecodeServiceEvent.self, from: Data("""
            {"kind":"ready","generationID":"\(UUID().uuidString)","sequence":0,
             "textDelta":"","tokenCount":0,"decodeSeconds":0,"tokensPerSecond":0}
            """.utf8))
        #expect(event.kind == .ready)
        #expect(event.loadPhase == nil)
    }
}
