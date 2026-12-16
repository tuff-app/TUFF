import Foundation
import TUFFInferenceTypes
import TUFFDecodeProtocol

/// The app-request ↔ decode-event translation shared by every transport that
/// reaches a decode-service helper: the direct helper connection and the
/// serving host's private socket.
public enum DecodeGenerationTranslation {
    public static func decodeRequest(_ request: AppGenerationRequest,
                                     generationID: UUID) -> DecodeGenerationRequest {
        func image(_ attachment: AppImageAttachment) -> DecodeImageAttachment {
            DecodeImageAttachment(
                id: attachment.id, path: attachment.fileURL.path,
                displayName: attachment.displayName,
                encodedBytes: attachment.encodedBytes, sha256: attachment.sha256)
        }
        var command = DecodeGenerationRequest(
            prompt: request.prompt,
            systemPrompt: request.systemPrompt.isEmpty ? nil : request.systemPrompt,
            assistantPrefix: request.assistantPrefix.isEmpty ? nil : request.assistantPrefix,
            history: request.history.map { turn in
                DecodeChatTurn(
                    prompt: turn.prompt,
                    response: turn.response,
                    thinking: turn.thinking,
                    images: turn.images.isEmpty ? nil : turn.images.map(image),
                    toolRounds: turn.toolRounds.isEmpty
                        ? nil : turn.toolRounds.map(DecodeServiceInferenceClient.decodeToolRound))
            },
            imageAttachments: request.imageAttachments.map(image),
            maxNewTokens: request.maxNewTokens,
            maxContextTokens: request.maxContextTokens,
            reasoning: DecodeChatReasoning(rawValue: request.reasoning.rawValue) ?? .off,
            reasoningEffort: request.reasoningEffort.flatMap {
                DecodeModelReasoningEffort(rawValue: $0.rawValue)
            },
            preserveThinking: request.preserveThinking,
            temperature: request.temperature,
            topK: request.topK,
            topP: request.topP,
            repetitionPenalty: request.repetitionPenalty,
            seed: request.seed,
            runtimeOptions: DecodeServiceInferenceClient.decodeRuntimeOptions(request.runtimeOptions),
            generationID: generationID)
        command.presencePenalty = request.presencePenalty == 0 ? nil : request.presencePenalty
        command.tools = request.tools.isEmpty ? nil : request.tools
        command.currentRounds = request.currentRounds.isEmpty
            ? nil : request.currentRounds.map(DecodeServiceInferenceClient.decodeToolRound)
        command.conversationKey = request.conversationKey
        command.preservesFullHistory = request.preservesFullHistory
        command.ignoreEOS = request.ignoreEOS
        command.automaticSpeculation = request.automaticSpeculation ? nil : false
        return command
    }
}

/// Converts one generation's decode-service events into app events. Holds the
/// sequence check and the 0.5 s visible-text throttle that used to live inline
/// in the direct client's reader loop.
public struct DecodeGenerationEventTranslator {
    public enum Terminal {
        case finished
        case cancelled
        case failed(AppInferenceError)
    }

    public struct Output {
        public var events: [AppInferenceEvent] = []
        public var terminal: Terminal?
    }

    private let options: AppRuntimeOptions
    private let mailbox: GenerationTranscriptMailbox?
    private var expectedSequence: UInt64 = 1
    private var lastMetricYield = Date.distantPast
    private var hasYieldedVisibleText = false
    private var pendingVisibleText = ""
    private var lastTokenCount = 0
    private var lastDecodeSeconds = 0.0

    public init(options: AppRuntimeOptions, mailbox: GenerationTranscriptMailbox?) {
        self.options = options
        self.mailbox = mailbox
    }

    private mutating func flushPendingVisible(into output: inout Output,
                                              tokenCount: Int,
                                              decodeSeconds: Double,
                                              at now: Date = Date()) {
        guard !pendingVisibleText.isEmpty else { return }
        lastMetricYield = now
        output.events.append(.token(AppTokenEvent(
            index: max(0, tokenCount - 1), textDelta: pendingVisibleText,
            elapsedDecodeSeconds: decodeSeconds)))
        pendingVisibleText = ""
    }

    /// Throws only when the event sequence is inconsistent.
    public mutating func consume(_ event: DecodeServiceEvent) throws -> Output {
        var output = Output()
        if event.kind == .memory {
            // A silent gap (for instance while the model writes a tool call)
            // must not leave the last visible token buffered behind the throttle.
            flushPendingVisible(into: &output, tokenCount: lastTokenCount,
                                decodeSeconds: lastDecodeSeconds)
            output.events.append(.memorySample)
            return output
        }
        if event.kind == .prefill || event.kind == .snapshot {
            guard event.sequence == expectedSequence else {
                throw AppInferenceError.unknown(
                    "decode service event sequence changed from \(expectedSequence) to \(event.sequence)")
            }
            expectedSequence &+= 1
        }
        if event.kind == .prefill, let done = event.prefillDone, let total = event.prefillTotal {
            output.events.append(.prefillProgress(done: done, total: total))
            return output
        }
        if event.kind == .snapshot {
            let previousTokenCount = lastTokenCount
            let previousDecodeSeconds = lastDecodeSeconds
            if event.tokenCount > 0 || event.decodeSeconds > 0 {
                lastTokenCount = event.tokenCount
                lastDecodeSeconds = event.decodeSeconds
            }
            let effectiveTokenCount = event.tokenCount > 0 ? event.tokenCount : lastTokenCount
            let effectiveDecodeSeconds = event.decodeSeconds > 0 ? event.decodeSeconds : lastDecodeSeconds
            let now = Date()
            if let thinking = event.thinkingDelta, !thinking.isEmpty {
                // Flush any visible text emitted before the model switched back
                // to thinking, keeping the metrics captured when that text arrived.
                flushPendingVisible(into: &output, tokenCount: previousTokenCount,
                                    decodeSeconds: previousDecodeSeconds, at: now)
                output.events.append(.thinking(AppTokenEvent(
                    index: max(0, effectiveTokenCount - 1), textDelta: thinking,
                    elapsedDecodeSeconds: effectiveDecodeSeconds)))
            }
            mailbox?.append(event.textDelta)
            if !event.textDelta.isEmpty {
                pendingVisibleText += event.textDelta
                let beginsVisibleText = !hasYieldedVisibleText
                    && event.textDelta.contains { !$0.isWhitespace }
                // Without a separate mailbox, snapshots (already coalesced to
                // 100 ms by the decode service) are the UI's live stream:
                // forward them immediately instead of adding a 500 ms stall.
                if mailbox == nil || beginsVisibleText || event.preparingToolCall == true
                    || now.timeIntervalSince(lastMetricYield) >= 0.5 {
                    hasYieldedVisibleText = hasYieldedVisibleText || beginsVisibleText
                    flushPendingVisible(into: &output, tokenCount: effectiveTokenCount,
                                        decodeSeconds: effectiveDecodeSeconds, at: now)
                }
            } else if event.preparingToolCall == true {
                flushPendingVisible(into: &output, tokenCount: effectiveTokenCount,
                                    decodeSeconds: effectiveDecodeSeconds, at: now)
            }
            if event.preparingToolCall == true {
                output.events.append(.preparingToolCall)
            }
            return output
        }

        flushPendingVisible(into: &output, tokenCount: event.tokenCount,
                            decodeSeconds: event.decodeSeconds)
        let diagnostics = DecodeServiceInferenceClient.diagnostics(event, options: options)
        switch event.kind {
        case .finished:
            if let calls = event.toolCalls, !calls.isEmpty {
                output.events.append(.toolCalls(calls.map {
                    AppToolCall(id: $0.id, name: $0.name, arguments: $0.arguments)
                }))
            }
            output.events.append(.finished(diagnostics))
            output.terminal = .finished
        case .cancelled:
            output.events.append(.cancelled(diagnostics))
            output.terminal = .cancelled
        case .failed:
            let error = event.errorKind == "malformedToolCall"
                ? AppInferenceError.malformedToolCall(event.error ?? "")
                : AppInferenceError.unknown(event.error ?? "decode service failed")
            output.events.append(.failed(error, partial: diagnostics))
            output.terminal = .failed(error)
        default:
            break
        }
        return output
    }
}
