import Foundation
import TUFFDecodeProtocol
import TUFFInferenceTypes

/// `ValidatedChatRequest` ↔ the serving host's decode protocol.
///
/// The decode path renders conversations from a structured form: an optional
/// system prompt, completed turns (user message, tool rounds, assistant
/// reply), and the current message with its tool rounds. OpenAI messages map
/// onto that form directly when they alternate the way a real conversation
/// does. Two shapes agents often send are mapped onto it too. User messages in
/// a row become one user message, when at most one of them has images. A user
/// message straight after tool results starts a new turn, as if the assistant
/// had ended its own with nothing more to say. Anything else the form cannot
/// express is refused with `unsupported_value`.
enum HostServingTranslation {
    /// One staged image: where its bytes are, and what they hash to.
    struct ImageSource: Equatable {
        let id: UUID
        let fileURL: URL
        let sha256: String
    }

    /// The request's staged images in message order. `imageIdentities` lists
    /// each message's content hashes in the order its images appear.
    static func imageSources(_ request: ValidatedChatRequest) -> [ImageSource] {
        guard let messages = request.multimodalMessages else { return [] }
        var sources: [ImageSource] = []
        for (index, message) in messages.enumerated() {
            let hashes = index < request.imageIdentities.count ? request.imageIdentities[index] : []
            var position = 0
            for part in message.content {
                guard case .image(let id) = part, let url = request.imageFiles[id] else { continue }
                sources.append(ImageSource(
                    id: id, fileURL: url, sha256: position < hashes.count ? hashes[position] : ""))
                position += 1
            }
        }
        return sources
    }

    private static func unsupported(_ message: String) -> ServerRequestError {
        .invalid(message: message, param: "messages", code: "unsupported_value")
    }

    private struct OpenRound {
        var thinking: String?
        var content: String
        var calls: [InferenceToolCall]
        var results: [String: DecodeToolResult] = [:]
    }

    private struct OpenTurn {
        /// The user messages in a row that make up this turn's prompt.
        var texts: [String]
        var images: [DecodeImageAttachment]
        var rounds: [DecodeToolRound] = []
        var open: OpenRound?

        var prompt: String { texts.filter { !$0.isEmpty }.joined(separator: "\n\n") }
    }

    private static func completed(_ turn: OpenTurn, response: String, thinking: String?) -> DecodeChatTurn {
        DecodeChatTurn(
            prompt: turn.prompt, response: response, thinking: thinking,
            images: turn.images.isEmpty ? nil : turn.images,
            toolRounds: turn.rounds.isEmpty ? nil : turn.rounds)
    }

    /// - Parameter images: The host-readable attachment for each staged image.
    static func decodeRequest(
        _ request: ValidatedChatRequest, generationID: UUID,
        maxContextTokens: Int, runtimeOptions: DecodeRuntimeOptions,
        images: [UUID: DecodeImageAttachment],
        correction: String? = nil
    ) throws -> DecodeGenerationRequest {
        let messages = request.messages
        var index = 0
        var instructions: [String] = []
        // System and developer guidance becomes the single system prompt.
        while index < messages.count,
              messages[index].role == .system || messages[index].role == .developer {
            if let text = messages[index].content, !text.isEmpty { instructions.append(text) }
            index += 1
        }
        if let correction { instructions.append(correction) }

        func attachments(at position: Int) -> [DecodeImageAttachment] {
            guard let multimodal = request.multimodalMessages, position < multimodal.count else { return [] }
            return multimodal[position].content.compactMap { part in
                if case .image(let id) = part { return images[id] }
                return nil
            }
        }

        var turns: [DecodeChatTurn] = []
        var current: OpenTurn?
        var prefix: String?
        while index < messages.count {
            let message = messages[index]
            let isLast = index == messages.count - 1
            switch message.role {
            case .system, .developer:
                throw unsupported("system or developer guidance must precede the conversation")
            case .user:
                let attached = attachments(at: index)
                guard current?.open == nil else {
                    throw unsupported("an assistant message with tool calls must be followed by a tool result for each call")
                }
                if current?.rounds.isEmpty == true {
                    // A turn's images all come before its text, so joining two
                    // messages with images would part them from the words
                    // about each one.
                    guard attached.isEmpty || current?.images.isEmpty == true else {
                        throw unsupported(
                            "only one of several user messages in a row can have images; "
                                + "put the images and text in one message")
                    }
                    current?.texts.append(message.content ?? "")
                    current?.images += attached
                    break
                }
                if let turn = current { turns.append(completed(turn, response: "", thinking: nil)) }
                current = OpenTurn(texts: [message.content ?? ""], images: attached)
            case .assistant:
                guard var turn = current else {
                    throw unsupported("the conversation must begin with a user message")
                }
                guard turn.open == nil else {
                    throw unsupported("an assistant message with tool calls must be followed by a tool result for each call")
                }
                if !message.toolCalls.isEmpty {
                    turn.open = OpenRound(thinking: message.thinking, content: message.content ?? "",
                                          calls: message.toolCalls)
                    current = turn
                } else if isLast {
                    // A trailing assistant message is text the model continues.
                    guard message.thinking?.isEmpty ?? true else {
                        throw unsupported("reasoning_content on a trailing assistant message is not supported")
                    }
                    prefix = message.content ?? ""
                } else {
                    turns.append(completed(turn, response: message.content ?? "",
                                           thinking: message.thinking))
                    current = nil
                }
            case .tool:
                guard var turn = current, var round = turn.open,
                      let id = message.toolCallID,
                      let call = round.calls.first(where: { $0.id == id }),
                      round.results[id] == nil else {
                    throw unsupported("tool result must follow the assistant message that made the call")
                }
                round.results[id] = DecodeToolResult(
                    callID: id, name: call.name, content: message.content ?? "")
                if round.results.count == round.calls.count {
                    turn.rounds.append(DecodeToolRound(
                        thinking: round.thinking, content: round.content, calls: round.calls,
                        results: round.calls.compactMap { round.results[$0.id] }))
                    turn.open = nil
                } else {
                    turn.open = round
                }
                current = turn
            }
            index += 1
        }
        guard let final = current else {
            throw unsupported("the conversation must end with a user message or tool results")
        }
        guard final.open == nil else {
            throw unsupported("an assistant message with tool calls must be followed by a tool result for each call")
        }

        if let prefix, !prefix.isEmpty {
            // Neither renderer has anywhere to put it, so the model would
            // start its reply over. Only GPT-OSS requests carry a date.
            guard request.harmonyCurrentDate == nil else {
                throw unsupported("this model cannot continue an assistant message")
            }
            guard final.images.isEmpty, turns.allSatisfy({ $0.images?.isEmpty ?? true }) else {
                throw unsupported("a chat with images cannot end with an assistant message to continue")
            }
        }

        let config = request.generationConfig
        return DecodeGenerationRequest(
            prompt: final.prompt,
            systemPrompt: instructions.isEmpty ? nil : instructions.joined(separator: "\n\n"),
            assistantPrefix: (prefix?.isEmpty ?? true) ? nil : prefix,
            history: turns,
            imageAttachments: final.images.isEmpty ? nil : final.images,
            maxNewTokens: request.maximumCompletionTokens,
            maxContextTokens: maxContextTokens,
            reasoning: DecodeChatReasoning(rawValue: request.reasoning.rawValue) ?? .off,
            reasoningEffort: request.reasoningEffort.flatMap {
                DecodeModelReasoningEffort(rawValue: $0.rawValue)
            },
            preserveThinking: request.preserveThinking,
            temperature: config.temperature,
            topK: config.topK,
            topP: config.topP,
            repetitionPenalty: config.repetitionPenalty,
            presencePenalty: config.presencePenalty,
            seed: config.seed,
            runtimeOptions: runtimeOptions,
            generationID: generationID,
            tools: request.tools.isEmpty ? nil : request.tools,
            currentRounds: final.rounds.isEmpty ? nil : final.rounds,
            conversationKey: request.promptCacheKey,
            // The API refuses an over-long conversation; it never silently
            // drops its oldest turns to make it fit.
            preservesFullHistory: true, ignoreEOS: config.ignoreEOS == true)
    }

    /// The error a failed generation maps to.
    static func requestError(message: String, kind: String?) -> any Error {
        if kind == "unsupportedPresencePenalty" {
            return ServerRequestError.invalid(
                message: message, param: "presence_penalty", code: "unsupported_parameter")
        }
        if message.contains("-token context") || message.contains("exceeds this Auto context") {
            return ServerRequestError.invalid(
                message: message, param: "messages", code: "context_length_exceeded")
        }
        if message.contains(ServingMemoryPressure.phrase)
            || ServingMemoryPressure.isExclusiveBusy(message) {
            return ServerRequestError.modelMemoryBusy(message)
        }
        if message.contains("Load the model before generating")
            || message.contains("Reload the model before generating")
            || message.contains("Model is unavailable or session is already active") {
            return ServerRequestError.modelBusy(
                "The shared model changed while the request was starting. Retry the request.")
        }
        if kind == "malformedToolCall" {
            return ServerRequestError.malformedToolCall(message)
        }
        return HostServingError(message)
    }
}

/// Holds back the tail of streamed text that could still become a stop
/// string, so a stop sequence split across chunks is found and never emitted.
struct HostServingStopFilter {
    private struct Stop {
        let text: String
        let scalars: [Unicode.Scalar]
        let fallback: [Int]

        init(_ text: String) {
            self.text = text
            let scalars = Array(text.unicodeScalars)
            self.scalars = scalars
            var fallback = Array(repeating: 0, count: scalars.count)
            var matched = 0
            for index in scalars.indices.dropFirst() {
                while matched > 0 && scalars[index] != scalars[matched] {
                    matched = fallback[matched - 1]
                }
                if scalars[index] == scalars[matched] { matched += 1 }
                fallback[index] = matched
            }
            self.fallback = fallback
        }

        func partialMatch(atEndOf text: String) -> Int {
            var matched = 0
            // A future match can only start within the last patternLength - 1 scalars.
            for scalar in text.unicodeScalars.suffix(scalars.count - 1) {
                while matched > 0 && scalar != scalars[matched] {
                    matched = fallback[matched - 1]
                }
                if scalar == scalars[matched] { matched += 1 }
            }
            return matched
        }
    }

    private let stops: [Stop]
    private var buffer = ""
    private(set) var matched = false

    init(stops: [String]) {
        self.stops = stops.filter { !$0.isEmpty }.map(Stop.init)
    }

    var isActive: Bool { !stops.isEmpty }

    /// Text that is now safe to emit.
    mutating func push(_ text: String) -> String {
        guard isActive else { return text }
        guard !matched else { return "" }
        buffer += text
        var earliest: Range<String.Index>?
        for stop in stops {
            if let range = buffer.range(of: stop.text, options: .literal),
               earliest.map({ range.lowerBound < $0.lowerBound }) ?? true {
                earliest = range
            }
        }
        if let earliest {
            matched = true
            let output = String(buffer.unicodeScalars[..<earliest.lowerBound])
            buffer = ""
            return output
        }
        let retained = stops.map { $0.partialMatch(atEndOf: buffer) }.max() ?? 0
        let split = buffer.unicodeScalars.index(buffer.unicodeScalars.endIndex, offsetBy: -retained)
        let output = String(buffer.unicodeScalars[..<split])
        buffer = String(buffer.unicodeScalars[split...])
        return output
    }

    /// What was still held when the stream ended without a stop.
    mutating func flush() -> String {
        defer { buffer = "" }
        return matched ? "" : buffer
    }
}

/// Folds one generation's host events into API events and the completion.
struct HostServingEventTranslator {
    enum Terminal {
        case completed(ServerCompletion)
        /// The host cancelled the generation and no stop string asked for it.
        case cancelled
        case failed(any Error)
    }

    struct Output {
        var events: [ServerInferenceEvent] = []
        /// A stop string matched: the generation should be cancelled now.
        var requestStop = false
        var terminal: Terminal?
    }

    private var stop: HostServingStopFilter
    private var content = ""
    private var reasoning = ""

    init(stops: [String]) { stop = HostServingStopFilter(stops: stops) }

    mutating func consume(_ event: DecodeServiceEvent) -> Output {
        var output = Output()
        switch event.kind {
        case .snapshot:
            if let thinking = event.thinkingDelta, !thinking.isEmpty {
                reasoning += thinking
                output.events.append(.reasoning(thinking))
            }
            if !event.textDelta.isEmpty {
                let wasMatched = stop.matched
                let text = stop.push(event.textDelta)
                if !text.isEmpty {
                    content += text
                    output.events.append(.content(text))
                }
                if stop.matched, !wasMatched { output.requestStop = true }
            }
        case .finished:
            let tail = stop.flush()
            if !tail.isEmpty {
                content += tail
                output.events.append(.content(tail))
            }
            let calls = (event.toolCalls ?? []).map { call in
                ParsedToolCall(id: call.id, name: call.name, arguments: call.arguments,
                               argumentsJSON: (try? call.arguments.encoded()) ?? "{}")
            }
            for call in calls { output.events.append(.toolCall(call)) }
            let reason: String
            if !calls.isEmpty { reason = "tool_calls" }
            else if stop.matched { reason = "stop" }
            else { reason = event.stopReason == "maxTokens" ? "length" : "stop" }
            output.terminal = .completed(completion(event, calls: calls, reason: reason))
        case .cancelled:
            if stop.matched {
                output.terminal = .completed(completion(event, calls: [], reason: "stop"))
            } else {
                output.terminal = .cancelled
            }
        case .failed:
            output.terminal = .failed(HostServingTranslation.requestError(
                message: event.error ?? "generation failed", kind: event.errorKind))
        default:
            break
        }
        return output
    }

    private func completion(_ event: DecodeServiceEvent, calls: [ParsedToolCall],
                            reason: String) -> ServerCompletion {
        let prompt = event.promptTokenCount ?? 0
        var timings: [String: Double] = [:]
        if let seconds = event.prefillSeconds { timings["host_prefill"] = seconds }
        if let seconds = event.timeToFirstTokenSeconds { timings["host_first_token"] = seconds }
        if event.decodeSeconds > 0 { timings["host_decode"] = event.decodeSeconds }
        // The decode path reports no reasoning-token split, so the usage
        // omits `completion_tokens_details` rather than estimating it.
        var completion = ServerCompletion(
            content: content, reasoning: reasoning, toolCalls: calls, finishReason: reason,
            usage: OpenAIUsage(promptTokens: prompt, completionTokens: event.tokenCount,
                               totalTokens: prompt + event.tokenCount,
                               cachedTokens: event.cachedPromptTokens ?? 0),
            timingSeconds: timings)
        if let drafted = event.draftedTokens, let accepted = event.acceptedDraftTokens {
            completion.speculation = ["drafted_tokens": drafted, "accepted_tokens": accepted,
                                      "paused": event.speculationPaused == true ? 1 : 0]
        }
        return completion
    }
}
