import Foundation
import Synchronization

/// Chat with a provider model through the app's ordinary client interface,
/// so the tool loop, transcript and diagnostics work as they do for a local
/// model. One instance serves one answer: it keeps Claude's signed thinking
/// between that answer's tool rounds and nothing after.
public final class RemoteInferenceClient: AppInferenceClient, Sendable {
    private let task = Mutex<Task<Void, Never>?>(nil)
    private let client: RemoteProviderClient
    private let model: String
    private let maxTokens: Int?
    private let reasoning: RemoteReasoning
    private let loadImage: @Sendable (URL) throws -> RemoteImage

    public init(client: RemoteProviderClient, model: String, maxTokens: Int?,
                reasoning: RemoteReasoning,
                loadImage: @escaping @Sendable (URL) throws -> RemoteImage = { try RemoteImage.load($0) }) {
        self.client = client
        self.model = model
        self.maxTokens = maxTokens
        self.reasoning = reasoning
        self.loadImage = loadImage
    }

    public func cancel() { task.withLock { $0?.cancel() } }

    public func generate(_ request: AppGenerationRequest) -> AsyncThrowingStream<AppInferenceEvent, Error> {
        AsyncThrowingStream { continuation in
            task.withLock { active in
                guard active == nil else {
                    continuation.finish(throwing: AppInferenceError.generationInFlight)
                    return
                }
                active = Task {
                    do {
                        let remote = try RemoteChatRequest(app: request, maxTokens: self.maxTokens,
                                                           reasoning: self.reasoning, loadImage: self.loadImage)
                        try await self.run(remote, runtimeOptions: request.runtimeOptions,
                                           continuation: continuation)
                        self.task.withLock { $0 = nil }
                        continuation.finish()
                    } catch {
                        self.task.withLock { $0 = nil }
                        let mapped: Error
                        if Task.isCancelled || error is CancellationError {
                            mapped = AppInferenceError.cancelled
                        } else if let error = error as? RemoteProviderError {
                            mapped = error.appError
                        } else {
                            mapped = error
                        }
                        continuation.finish(throwing: mapped)
                    }
                }
            }
            continuation.onTermination = { [weak self] termination in
                if case .cancelled = termination { self?.cancel() }
            }
        }
    }

    private func run(_ request: RemoteChatRequest, runtimeOptions: AppRuntimeOptions,
                     continuation: AsyncThrowingStream<AppInferenceEvent, Error>.Continuation) async throws {
        let start = ContinuousClock.now
        var firstToken: ContinuousClock.Instant?
        var index = 0
        var calls: [AppToolCall] = []
        var reportedPreparingToolCall = false
        func seconds(_ duration: Duration) -> Double {
            Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
        }
        for try await event in client.stream(request, model: model) {
            try Task.checkCancellation()
            switch event {
            case .text(let text), .reasoning(let text):
                let now = ContinuousClock.now
                if firstToken == nil { firstToken = now }
                // Index counts streamed pieces; providers do not expose token IDs.
                let token = AppTokenEvent(index: index, textDelta: text,
                                          elapsedDecodeSeconds: seconds(firstToken!.duration(to: now)))
                index += 1
                if case .text = event { continuation.yield(.token(token)) }
                else { continuation.yield(.thinking(token)) }
            case .preparingToolCall:
                if !reportedPreparingToolCall {
                    reportedPreparingToolCall = true
                    continuation.yield(.preparingToolCall)
                }
            case .toolCall(let call):
                if !reportedPreparingToolCall {
                    reportedPreparingToolCall = true
                    continuation.yield(.preparingToolCall)
                }
                calls.append(AppToolCall(id: call.id, name: call.name, arguments: call.arguments))
            case .finished(let completion):
                try Task.checkCancellation()
                if !calls.isEmpty { continuation.yield(.toolCalls(calls)) }
                let decode = firstToken.map { seconds($0.duration(to: .now)) } ?? 0
                let generated = completion.outputTokens ?? index
                let stop: AppStopReason = switch completion.stopReason {
                case .endOfTurn, .refusal: .endOfTurn
                case .maxTokens: .maxTokens
                case .toolCalls: calls.isEmpty ? .endOfTurn : .toolCalls
                case .stopSequence: .stopString
                }
                continuation.yield(.finished(AppDiagnostics(
                    generatedTokens: generated, stopReason: stop,
                    promptTokenCount: completion.inputTokens,
                    timeToFirstTokenSeconds: firstToken.map { seconds(start.duration(to: $0)) },
                    decodeSeconds: decode,
                    tokensPerSecond: decode > 0 && completion.outputTokens != nil
                        ? Double(generated) / decode : 0,
                    peakMemoryBytes: nil, runtimeOptions: runtimeOptions)))
                return
            }
        }
        try Task.checkCancellation()
        throw RemoteProviderError.malformedStream("the response ended without finishing")
    }
}
