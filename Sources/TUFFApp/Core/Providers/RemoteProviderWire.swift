import Foundation
import TUFFInferenceTypes

// The two provider protocols: request bodies, stream decoders and model
// lists. Pure functions over bytes, so tests cover them without a network.

extension JSONValue {
    subscript(remote key: String) -> JSONValue? { objectValue?[key] }

    var remoteString: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    var remoteInt: Int? {
        switch self {
        case .integer(let value): Int(exactly: value)
        case .unsignedInteger(let value): Int(exactly: value)
        case .number(let value): value.isFinite ? Int(value) : nil
        case .decimal(let value): Int(truncating: value as NSDecimalNumber)
        default: nil
        }
    }

    var remoteArray: [JSONValue]? {
        if case .array(let value) = self { return value }
        return nil
    }

    static func remoteNumber(_ value: Float) -> JSONValue {
        // Through the shortest decimal text, so 0.7 is sent as 0.7 and not as
        // the nearest double of the nearest float.
        Decimal(string: "\(value)").map { .decimal($0) } ?? .number(Double(value))
    }
}

public struct RemoteProviderModel: Equatable, Sendable, Identifiable {
    public var id: String
    public var displayName: String?

    public init(id: String, displayName: String? = nil) {
        self.id = id
        self.displayName = displayName
    }
}

enum RemoteWire {
    static func encode(_ body: [String: JSONValue]) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(JSONValue.object(body))
    }

    static func decode(_ text: String) throws -> JSONValue {
        do { return try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8)) } catch {
            throw RemoteProviderError.malformedStream("an event was not JSON")
        }
    }

    /// The provider's own explanation from an error body, shortened, with
    /// the key removed in case the provider echoed it.
    static func errorMessage(_ data: Data, redacting key: String?) -> String? {
        var message: String?
        if let json = try? JSONDecoder().decode(JSONValue.self, from: data) {
            message = json[remote: "error"]?[remote: "message"]?.remoteString
                ?? json[remote: "error"]?.remoteString
                ?? json[remote: "message"]?.remoteString
                ?? json[remote: "detail"]?.remoteString
        } else if let text = String(data: data.prefix(2_048), encoding: .utf8),
                  !text.contains("<") {
            message = text
        }
        return message.flatMap { clean($0, redacting: key) }
    }

    /// Provider text shown to the user: trimmed, control characters removed,
    /// at most 300 characters, and with the key replaced if it was echoed.
    static func clean(_ message: String, redacting key: String?) -> String? {
        var text = String(String.UnicodeScalarView(message.unicodeScalars.map {
            CharacterSet.controlCharacters.contains($0) ? " " : $0
        })).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return nil }
        if let key, !key.isEmpty, text.contains(key) {
            // A short key can't be replaced without mangling ordinary words,
            // so text that contains one is not shown at all.
            guard key.count >= 8 else { return nil }
            text = text.replacingOccurrences(of: key, with: "[key]")
        }
        if text.count > 300 { text = String(text.prefix(300)) + "…" }
        return text
    }

    /// The most streamed text one tool call's arguments may reach, and the
    /// most calls one response may make.
    static let maximumToolArgumentBytes = 1 << 20
    static let maximumToolCalls = 64

    /// Arguments as a provider streamed them, which must form a JSON object.
    static func toolArguments(_ text: String, name: String) throws -> JSONValue {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return .object([:]) }
        guard let value = try? JSONDecoder().decode(JSONValue.self, from: Data(trimmed.utf8)),
              case .object = value else {
            throw RemoteProviderError.malformedToolCall("the arguments for \(name) were not a JSON object")
        }
        return value
    }
}

// MARK: - OpenAI-compatible

public enum OpenAICompatibleWire {
    public static func chatRequest(base: URL, key: String?, body: Data) -> URLRequest {
        var request = URLRequest(url: RemoteProviderEndpoint.url(base, "/chat/completions"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        if let key { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        request.httpBody = body
        return request
    }

    public static func modelsRequest(base: URL, key: String?) -> URLRequest {
        var request = URLRequest(url: RemoteProviderEndpoint.url(base, "/models"))
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.timeoutInterval = 30
        if let key { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        return request
    }

    public static func parseModels(_ data: Data) throws -> [RemoteProviderModel] {
        guard let json = try? JSONDecoder().decode(JSONValue.self, from: data),
              let items = json[remote: "data"]?.remoteArray ?? json[remote: "models"]?.remoteArray else {
            throw RemoteProviderError.malformedStream("the model list was not in the expected format")
        }
        return items.compactMap { item in
            guard let id = item[remote: "id"]?.remoteString, RemoteModelID.isValidModel(id) else { return nil }
            return RemoteProviderModel(id: id, displayName: item[remote: "name"]?.remoteString)
        }
    }

    /// OpenAI's own API takes `max_completion_tokens` and refuses
    /// `max_tokens` for its reasoning models; other servers take `max_tokens`.
    static func maxTokensField(for base: URL) -> String {
        let host = base.host?.lowercased() ?? ""
        return host == "api.openai.com" || host.hasSuffix(".openai.azure.com")
            ? "max_completion_tokens" : "max_tokens"
    }

    public static func body(_ request: RemoteChatRequest, model: String,
                            maxTokensField: String = "max_tokens") throws -> Data {
        var body: [String: JSONValue] = [
            "model": .string(model),
            "stream": .bool(true),
            "stream_options": .object(["include_usage": .bool(true)]),
            "messages": .array(request.messages.map(message)),
        ]
        if !request.tools.isEmpty {
            body["tools"] = .array(request.tools.map { tool in
                .object(["type": .string("function"), "function": .object([
                    "name": .string(tool.name),
                    "description": .string(tool.description),
                    "parameters": tool.parameters,
                ])])
            })
        }
        if let maxTokens = request.maxTokens { body[maxTokensField] = .integer(Int64(maxTokens)) }
        if let temperature = request.temperature { body["temperature"] = .remoteNumber(temperature) }
        if let topP = request.topP { body["top_p"] = .remoteNumber(topP) }
        if let topK = request.topK { body["top_k"] = .integer(Int64(topK)) }
        if let seed = request.seed { body["seed"] = .unsignedInteger(seed) }
        if !request.stop.isEmpty { body["stop"] = .array(request.stop.map(JSONValue.string)) }
        switch request.reasoning {
        case .providerDefault, .on: break
        case .off: body["reasoning_effort"] = .string("none")
        case .effort(let level): body["reasoning_effort"] = .string(level)
        }
        return try RemoteWire.encode(body)
    }

    static func message(_ message: RemoteMessage) -> JSONValue {
        switch message.role {
        case .system:
            return .object(["role": .string("system"), "content": .string(message.text)])
        case .user:
            guard !message.images.isEmpty else {
                return .object(["role": .string("user"), "content": .string(message.text)])
            }
            var parts: [JSONValue] = []
            if !message.text.isEmpty {
                parts.append(.object(["type": .string("text"), "text": .string(message.text)]))
            }
            for image in message.images {
                parts.append(.object(["type": .string("image_url"), "image_url": .object([
                    "url": .string("data:\(image.mediaType);base64,\(image.base64)"),
                ])]))
            }
            return .object(["role": .string("user"), "content": .array(parts)])
        case .assistant:
            // Reasoning is not sent back: most servers ignore it, and some
            // refuse a request that includes it.
            var object: [String: JSONValue] = ["role": .string("assistant")]
            object["content"] = message.text.isEmpty && !message.toolCalls.isEmpty ? .null : .string(message.text)
            if !message.toolCalls.isEmpty {
                object["tool_calls"] = .array(message.toolCalls.map { call in
                    .object([
                        "id": .string(call.id),
                        "type": .string("function"),
                        "function": .object([
                            "name": .string(call.name),
                            "arguments": .string((try? call.arguments.encoded()) ?? "{}"),
                        ]),
                    ])
                })
            }
            return .object(object)
        case .tool:
            var object: [String: JSONValue] = [
                "role": .string("tool"),
                "tool_call_id": .string(message.toolCallID ?? ""),
                "content": .string(message.text),
            ]
            if let name = message.toolName { object["name"] = .string(name) }
            return .object(object)
        }
    }

    /// Chat-completion chunks to stream events. Reasoning arrives as
    /// `reasoning_content` (DeepSeek, LM Studio, vLLM) or `reasoning`
    /// (OpenRouter, Ollama, Groq). Tool calls arrive in pieces keyed by index
    /// and are emitted whole when the response ends.
    public struct StreamDecoder: Sendable {
        private struct PendingCall: Sendable { var id: String?; var name = ""; var arguments = "" }
        private let provider: String
        private var calls: [Int: PendingCall] = [:]
        private var emittedPreparingToolCall = false
        private var finishReason: String?
        private var inputTokens: Int?
        private var outputTokens: Int?
        public private(set) var isFinished = false

        public init(provider: String) { self.provider = provider }

        public mutating func consume(_ event: ServerSentEvent) throws -> [RemoteStreamEvent] {
            guard !isFinished else { return [] }
            let data = event.data.trimmingCharacters(in: .whitespacesAndNewlines)
            if data == "[DONE]" { return try complete() }
            if data.isEmpty { return [] }
            let json = try RemoteWire.decode(data)
            if let error = json[remote: "error"] {
                let message = error[remote: "message"]?.remoteString ?? error.remoteString ?? "unknown error"
                throw RemoteProviderError.streamError(provider: provider, message: message)
            }
            if let usage = json[remote: "usage"], usage.objectValue != nil {
                inputTokens = usage[remote: "prompt_tokens"]?.remoteInt ?? inputTokens
                outputTokens = usage[remote: "completion_tokens"]?.remoteInt ?? outputTokens
            }
            var events: [RemoteStreamEvent] = []
            for choice in json[remote: "choices"]?.remoteArray ?? [] {
                if let delta = choice[remote: "delta"] {
                    let reasoning = delta[remote: "reasoning_content"]?.remoteString
                        ?? delta[remote: "reasoning"]?.remoteString
                    if let reasoning, !reasoning.isEmpty { events.append(.reasoning(reasoning)) }
                    if let content = delta[remote: "content"]?.remoteString, !content.isEmpty {
                        events.append(.text(content))
                    }
                    for (position, call) in (delta[remote: "tool_calls"]?.remoteArray ?? []).enumerated() {
                        if !emittedPreparingToolCall {
                            emittedPreparingToolCall = true
                            events.append(.preparingToolCall)
                        }
                        let index = call[remote: "index"]?.remoteInt ?? position
                        guard calls[index] != nil || calls.count < RemoteWire.maximumToolCalls else {
                            throw RemoteProviderError.malformedToolCall("the response made too many tool calls")
                        }
                        var pending = calls[index] ?? PendingCall()
                        if let id = call[remote: "id"]?.remoteString, !id.isEmpty { pending.id = id }
                        if let function = call[remote: "function"] {
                            if let name = function[remote: "name"]?.remoteString { pending.name += name }
                            if let arguments = function[remote: "arguments"]?.remoteString {
                                pending.arguments += arguments
                            } else if let arguments = function[remote: "arguments"], arguments.objectValue != nil {
                                // Some local servers send the object itself.
                                pending.arguments = (try? arguments.encoded()) ?? ""
                            }
                        }
                        guard pending.arguments.utf8.count <= RemoteWire.maximumToolArgumentBytes,
                              pending.name.utf8.count <= 256 else {
                            throw RemoteProviderError.malformedToolCall("a tool call was too large")
                        }
                        calls[index] = pending
                    }
                }
                if let reason = choice[remote: "finish_reason"]?.remoteString { finishReason = reason }
            }
            return events
        }

        /// The connection closed. Without `[DONE]` this is still a complete
        /// response if a finish reason arrived; otherwise it was cut off.
        public mutating func finish() throws -> [RemoteStreamEvent] {
            guard !isFinished else { return [] }
            guard finishReason != nil else {
                throw RemoteProviderError.malformedStream("\(provider) closed the connection before the response finished")
            }
            return try complete()
        }

        private mutating func complete() throws -> [RemoteStreamEvent] {
            isFinished = true
            var events: [RemoteStreamEvent] = []
            for (offset, entry) in calls.sorted(by: { $0.key < $1.key }).enumerated() {
                let pending = entry.value
                guard !pending.name.isEmpty else {
                    throw RemoteProviderError.malformedToolCall("a tool call had no name")
                }
                let arguments = try RemoteWire.toolArguments(pending.arguments, name: pending.name)
                events.append(.toolCall(InferenceToolCall(
                    id: pending.id ?? "call_\(offset)", name: pending.name, arguments: arguments)))
            }
            let stop: RemoteCompletion.StopReason
            if !calls.isEmpty {
                stop = .toolCalls
            } else {
                switch finishReason {
                case "length": stop = .maxTokens
                case "content_filter": stop = .refusal
                case "tool_calls", "function_call": stop = .toolCalls
                default: stop = .endOfTurn
                }
            }
            events.append(.finished(RemoteCompletion(stopReason: stop, inputTokens: inputTokens,
                                                     outputTokens: outputTokens)))
            return events
        }
    }
}

// MARK: - Anthropic

public enum AnthropicWire {
    public static let version = "2023-06-01"
    /// Sent when the user set no response limit. The Messages API requires
    /// one, and this fits every current Claude model's output limit.
    public static let defaultMaxTokens = 32_000

    /// The API root without a trailing `/v1`, which is part of each path.
    static func root(_ base: URL) -> URL {
        var text = base.absoluteString
        if text.hasSuffix("/v1") { text.removeLast(3) }
        return URL(string: text) ?? base
    }

    static func headers(_ request: inout URLRequest, key: String?) {
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(version, forHTTPHeaderField: "anthropic-version")
        if let key { request.setValue(key, forHTTPHeaderField: "x-api-key") }
    }

    public static func messagesRequest(base: URL, key: String?, body: Data) -> URLRequest {
        var request = URLRequest(url: RemoteProviderEndpoint.url(root(base), "/v1/messages"))
        request.httpMethod = "POST"
        headers(&request, key: key)
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.httpBody = body
        return request
    }

    public static func modelsRequest(base: URL, key: String?) -> URLRequest {
        var request = URLRequest(url: RemoteProviderEndpoint.url(root(base), "/v1/models?limit=1000"))
        headers(&request, key: key)
        request.timeoutInterval = 30
        return request
    }

    public static func parseModels(_ data: Data) throws -> [RemoteProviderModel] {
        guard let json = try? JSONDecoder().decode(JSONValue.self, from: data),
              let items = json[remote: "data"]?.remoteArray else {
            throw RemoteProviderError.malformedStream("the model list was not in the expected format")
        }
        return items.compactMap { item in
            guard let id = item[remote: "id"]?.remoteString, RemoteModelID.isValidModel(id) else { return nil }
            return RemoteProviderModel(id: id, displayName: item[remote: "display_name"]?.remoteString)
        }
    }

    /// The request body. `replay` returns the thinking blocks, with their
    /// signatures, that Claude wrote before the given tool calls in this
    /// conversation; Claude needs them back to continue a tool loop with
    /// thinking on.
    public static func body(_ request: RemoteChatRequest, model: String,
                            replay: ([String]) -> [JSONValue]? = { _ in nil }) throws -> Data {
        var system: [String] = []
        var turns: [(role: String, blocks: [JSONValue])] = []
        func append(_ role: String, _ blocks: [JSONValue]) {
            guard !blocks.isEmpty else { return }
            if turns.last?.role == role { turns[turns.count - 1].blocks += blocks }
            else { turns.append((role, blocks)) }
        }
        // Whether the newest assistant tool round has its thinking to send.
        var lastToolRoundHasThinking = true
        for message in request.messages {
            switch message.role {
            case .system:
                if !message.text.isEmpty { system.append(message.text) }
            case .user:
                var blocks: [JSONValue] = message.images.map { image in
                    .object(["type": .string("image"), "source": .object([
                        "type": .string("base64"),
                        "media_type": .string(image.mediaType),
                        "data": .string(image.base64),
                    ])])
                }
                if !message.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    blocks.append(.object(["type": .string("text"), "text": .string(message.text)]))
                }
                append("user", blocks)
                // A new user message starts a new turn; only the tool loop
                // of the turn being answered needs its thinking back.
                if !blocks.isEmpty { lastToolRoundHasThinking = true }
            case .tool:
                append("user", [.object([
                    "type": .string("tool_result"),
                    "tool_use_id": .string(message.toolCallID ?? ""),
                    "content": .string(message.text.isEmpty ? "(no output)" : message.text),
                ])])
            case .assistant:
                var blocks: [JSONValue] = []
                if !message.toolCalls.isEmpty {
                    let thinking = replay(message.toolCalls.map(\.id))
                    blocks += thinking ?? []
                    lastToolRoundHasThinking = thinking?.isEmpty == false
                } else {
                    lastToolRoundHasThinking = true
                }
                if !message.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    blocks.append(.object(["type": .string("text"), "text": .string(message.text)]))
                }
                for call in message.toolCalls {
                    blocks.append(.object([
                        "type": .string("tool_use"),
                        "id": .string(call.id),
                        "name": .string(call.name),
                        "input": call.arguments,
                    ]))
                }
                append("assistant", blocks)
            }
        }
        var body: [String: JSONValue] = [
            "model": .string(model),
            "stream": .bool(true),
            "max_tokens": .integer(Int64(request.maxTokens ?? defaultMaxTokens)),
            "messages": .array(turns.map { .object(["role": .string($0.role), "content": .array($0.blocks)]) }),
        ]
        if !system.isEmpty { body["system"] = .string(system.joined(separator: "\n\n")) }
        if !request.tools.isEmpty {
            body["tools"] = .array(request.tools.map { tool in
                var object: [String: JSONValue] = [
                    "name": .string(tool.name),
                    "input_schema": tool.parameters,
                ]
                if !tool.description.isEmpty { object["description"] = .string(tool.description) }
                return .object(object)
            })
        }
        if let temperature = request.temperature { body["temperature"] = .remoteNumber(temperature) }
        if let topP = request.topP { body["top_p"] = .remoteNumber(topP) }
        if let topK = request.topK { body["top_k"] = .integer(Int64(topK)) }
        if !request.stop.isEmpty { body["stop_sequences"] = .array(request.stop.map(JSONValue.string)) }
        // Thinking is asked for only when wanted. Leaving it out is the one
        // setting every Claude model accepts: current models then think
        // adaptively on their own, and `disabled` is refused by several.
        // A tool round continued without its signed thinking cannot have
        // thinking on, so it goes out without the request for it.
        let thinkingAllowed = lastToolRoundHasThinking
        switch request.reasoning {
        case .providerDefault, .off:
            break
        case .on where thinkingAllowed:
            body["thinking"] = .object(["type": .string("adaptive"), "display": .string("summarized")])
        case .effort(let level) where thinkingAllowed:
            body["thinking"] = .object(["type": .string("adaptive"), "display": .string("summarized")])
            body["output_config"] = .object(["effort": .string(level)])
        case .on, .effort:
            break
        }
        return try RemoteWire.encode(body)
    }

    /// Messages stream events to stream events. Text and thinking stream as
    /// they arrive; a tool call is emitted when its block closes, once its
    /// streamed JSON is complete.
    public struct StreamDecoder: Sendable {
        private enum Block: Sendable {
            case text
            case thinking(text: String, signature: String)
            case redacted(String)
            case toolUse(id: String, name: String, json: String)
            case other
        }
        private let provider: String
        private var blocks: [Int: Block] = [:]
        private var stopReason: String?
        private var inputTokens: Int?
        private var outputTokens: Int?
        public private(set) var isFinished = false
        /// Thinking blocks this response wrote, exactly as they must be sent
        /// back, and the tool calls they preceded.
        public private(set) var thinkingBlocks: [JSONValue] = []
        public private(set) var toolCallIDs: [String] = []
        private var emittedPreparingToolCall = false

        public init(provider: String) { self.provider = provider }

        public mutating func consume(_ event: ServerSentEvent) throws -> [RemoteStreamEvent] {
            guard !isFinished else { return [] }
            let json = try RemoteWire.decode(event.data)
            let type = json[remote: "type"]?.remoteString ?? event.event ?? ""
            switch type {
            case "message_start":
                if let usage = json[remote: "message"]?[remote: "usage"] {
                    let parts = ["input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"]
                        .compactMap { usage[remote: $0]?.remoteInt }
                    if !parts.isEmpty { inputTokens = parts.reduce(0, +) }
                    outputTokens = usage[remote: "output_tokens"]?.remoteInt ?? outputTokens
                }
                return []
            case "content_block_start":
                guard let index = json[remote: "index"]?.remoteInt,
                      let block = json[remote: "content_block"] else { return [] }
                switch block[remote: "type"]?.remoteString {
                case "text":
                    blocks[index] = .text
                    if let text = block[remote: "text"]?.remoteString, !text.isEmpty { return [.text(text)] }
                case "thinking":
                    let text = block[remote: "thinking"]?.remoteString ?? ""
                    blocks[index] = .thinking(text: text, signature: block[remote: "signature"]?.remoteString ?? "")
                    if !text.isEmpty { return [.reasoning(text)] }
                case "redacted_thinking":
                    blocks[index] = .redacted(block[remote: "data"]?.remoteString ?? "")
                case "tool_use":
                    var json = ""
                    if let input = block[remote: "input"], input.objectValue?.isEmpty == false {
                        json = (try? input.encoded()) ?? ""
                    }
                    blocks[index] = .toolUse(id: block[remote: "id"]?.remoteString ?? "toolu_\(index)",
                                             name: block[remote: "name"]?.remoteString ?? "", json: json)
                    if !emittedPreparingToolCall {
                        emittedPreparingToolCall = true
                        return [.preparingToolCall]
                    }
                default:
                    blocks[index] = .other
                }
                return []
            case "content_block_delta":
                guard let index = json[remote: "index"]?.remoteInt,
                      let delta = json[remote: "delta"] else { return [] }
                switch (delta[remote: "type"]?.remoteString, blocks[index]) {
                case ("text_delta", _):
                    if let text = delta[remote: "text"]?.remoteString, !text.isEmpty { return [.text(text)] }
                case ("thinking_delta", .thinking(let text, let signature)?):
                    let piece = delta[remote: "thinking"]?.remoteString ?? ""
                    blocks[index] = .thinking(text: text + piece, signature: signature)
                    if !piece.isEmpty { return [.reasoning(piece)] }
                case ("signature_delta", .thinking(let text, let signature)?):
                    blocks[index] = .thinking(text: text, signature: signature
                        + (delta[remote: "signature"]?.remoteString ?? ""))
                case ("input_json_delta", .toolUse(let id, let name, let json)?):
                    let joined = json + (delta[remote: "partial_json"]?.remoteString ?? "")
                    guard joined.utf8.count <= RemoteWire.maximumToolArgumentBytes else {
                        throw RemoteProviderError.malformedToolCall("a tool call was too large")
                    }
                    blocks[index] = .toolUse(id: id, name: name, json: joined)
                default:
                    break
                }
                return []
            case "content_block_stop":
                guard let index = json[remote: "index"]?.remoteInt, let block = blocks[index] else { return [] }
                switch block {
                case .thinking(let text, let signature):
                    thinkingBlocks.append(.object(["type": .string("thinking"), "thinking": .string(text),
                                                   "signature": .string(signature)]))
                case .redacted(let data):
                    thinkingBlocks.append(.object(["type": .string("redacted_thinking"), "data": .string(data)]))
                case .toolUse(let id, let name, let json):
                    guard !name.isEmpty else { throw RemoteProviderError.malformedToolCall("a tool call had no name") }
                    let arguments = try RemoteWire.toolArguments(json, name: name)
                    guard toolCallIDs.count < RemoteWire.maximumToolCalls else {
                        throw RemoteProviderError.malformedToolCall("the response made too many tool calls")
                    }
                    toolCallIDs.append(id)
                    return [.toolCall(InferenceToolCall(id: id, name: name, arguments: arguments))]
                case .text, .other:
                    break
                }
                return []
            case "message_delta":
                if let reason = json[remote: "delta"]?[remote: "stop_reason"]?.remoteString { stopReason = reason }
                if let output = json[remote: "usage"]?[remote: "output_tokens"]?.remoteInt { outputTokens = output }
                return []
            case "message_stop":
                return complete()
            case "error":
                let message = json[remote: "error"]?[remote: "message"]?.remoteString ?? "unknown error"
                throw RemoteProviderError.streamError(provider: provider, message: message)
            default:
                return []  // ping, and event types added later
            }
        }

        public mutating func finish() throws -> [RemoteStreamEvent] {
            guard !isFinished else { return [] }
            guard stopReason != nil else {
                throw RemoteProviderError.malformedStream("\(provider) closed the connection before the response finished")
            }
            return complete()
        }

        private mutating func complete() -> [RemoteStreamEvent] {
            isFinished = true
            let stop: RemoteCompletion.StopReason
            switch stopReason {
            case "max_tokens", "model_context_window_exceeded": stop = .maxTokens
            case "tool_use": stop = .toolCalls
            case "stop_sequence": stop = .stopSequence
            case "refusal": stop = .refusal
            default: stop = toolCallIDs.isEmpty ? .endOfTurn : .toolCalls
            }
            return [.finished(RemoteCompletion(stopReason: stop, inputTokens: inputTokens,
                                               outputTokens: outputTokens))]
        }
    }
}
