import Foundation
import Synchronization
import Testing
import TUFFDecodeProtocol
@testable import TUFFAppCore

/// The client turns the service's load progress into load states, in order,
/// and still ends on the terminal event.
@Suite(.timeLimit(.minutes(1)))
struct DecodeServiceLoadProgressClientTests {
    private static func load(
        reply: @escaping @Sendable (DecodeLoadRequest) -> [DecodeServiceEvent]
    ) async -> (states: [AppModelLoadState], error: Error?, request: DecodeLoadRequest?) {
        let commands = Pipe()
        let responses = Pipe()
        let client = DecodeServiceInferenceClient(
            input: commands.fileHandleForWriting,
            output: responses.fileHandleForReading)
        let seen = Mutex<DecodeLoadRequest?>(nil)
        let service = Task.detached {
            let command = try DecodeFrameCodec.read(
                DecodeServiceCommand.self, from: commands.fileHandleForReading)
            guard case .load(let request) = command else {
                Issue.record("Expected a load command")
                return
            }
            seen.withLock { $0 = request }
            for event in reply(request) {
                try responses.fileHandleForWriting.write(contentsOf: DecodeFrameCodec.encode(event))
            }
        }
        let states = Mutex<[AppModelLoadState]>([])
        var failure: Error?
        do {
            try await client.ensureLoaded(
                modelDirectory: URL(fileURLWithPath: "/tmp/tuff-fake-model"),
                maxContextTokens: 1_024, options: AppRuntimeOptions(), forceLogitsHead: false
            ) { state in states.withLock { $0.append(state) } }
        } catch {
            failure = error
        }
        try? await service.value
        try? responses.fileHandleForWriting.close()
        return (states.withLock { $0 }, failure, seen.withLock { $0 })
    }

    private static func progress(_ phase: String, _ id: UUID) -> DecodeServiceEvent {
        var event = DecodeServiceEvent(kind: .loadProgress, generationID: id)
        event.loadPhase = phase
        return event
    }

    @Test func progressBecomesLoadPhasesUntilReady() async throws {
        let model = URL(fileURLWithPath: "/tmp/tuff-fake-model")
        let result = await Self.load { request in
            ["tokenizer", "verifyingWeights", "aPhaseFromANewerService", "preparingRunner",
             "mappingImageTower"].map { Self.progress($0, request.requestID) }
                + [DecodeServiceEvent(kind: .ready, generationID: request.requestID)]
        }
        #expect(result.error == nil)
        #expect(result.request?.reportsLoadProgress == true)
        // The first phase is the client's own; a phase it doesn't know is skipped.
        #expect(result.states == [
            .loading(.validatingDirectory), .loading(.tokenizer), .loading(.verifyingWeights),
            .loading(.preparingRunner), .loading(.mappingImageTower),
            .ready(modelDirectory: model, loadSeconds: 0),
        ])
    }

    @Test func anOlderServiceThatSendsOnlyReadyStillLoads() async throws {
        let result = await Self.load { request in
            [DecodeServiceEvent(kind: .ready, generationID: request.requestID)]
        }
        #expect(result.error == nil)
        #expect(result.states.last?.isReady == true)
    }

    @Test func aFailureAfterProgressFailsTheLoad() async throws {
        let result = await Self.load { request in
            [Self.progress("tokenizer", request.requestID),
             DecodeServiceEvent(kind: .failed, generationID: request.requestID,
                                error: "weights did not verify")]
        }
        #expect(result.error as? AppInferenceError == .modelLoadFailed("weights did not verify"))
        #expect(result.states.contains(.loading(.tokenizer)))
        #expect(result.states.last?.isReady != true)
    }
}
