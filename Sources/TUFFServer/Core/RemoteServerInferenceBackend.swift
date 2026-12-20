import Foundation
import TUFFAppCore
import TUFFInferenceTypes

/// Forwards a Background API request to a model provider the user added, and
/// streams its answer back. No TUFF engine is involved.
///
/// The provider's output is untrusted: its tool calls are passed back only
/// when they name a tool the client declared, and nothing it says runs here.
struct RemoteServerInferenceBackend: ServerInferenceBackend {
    let client: RemoteProviderClient
    let model: String

    var visionCapability: String { "ready" }

    static func request(_ request: ValidatedChatRequest,
                        loadImage: (URL) throws -> RemoteImage = RemoteImage.load) throws -> RemoteChatRequest {
        guard request.generationConfig.ignoreEOS != true else {
            throw ServerRequestError.invalid(message: "ignore_eos is not supported for provider models",
                                             param: "ignore_eos", code: "unsupported_parameter")
        }
        guard request.generationConfig.repetitionPenalty == 1 else {
            throw ServerRequestError.invalid(message: "repetition_penalty is not supported for provider models",
                                             param: "repetition_penalty", code: "unsupported_parameter")
        }
        guard request.generationConfig.presencePenalty == nil
                || request.generationConfig.presencePenalty == 0 else {
            throw ServerRequestError.invalid(message: "presence_penalty is not supported for provider models",
                                             param: "presence_penalty", code: "unsupported_parameter")
        }
        var messages: [RemoteMessage] = []
        if let multimodal = request.multimodalMessages {
            for message in multimodal {
                var text: [String] = []
                var images: [RemoteImage] = []
                for part in message.content {
                    switch part {
                    case .text(let value): text.append(value)
                    case .image(let id):
                        guard let url = request.imageFiles[id] else {
                            throw ServerRequestError.invalid(message: "an image could not be found",
                                                             param: "messages", code: "invalid_value")
                        }
                        images.append(try image(url, loadImage))
                    }
                }
                messages.append(try remoteMessage(role: message.role, text: text.joined(separator: "\n"),
                                                  images: images, thinking: message.thinking,
                                                  toolCalls: message.toolCalls, toolCallID: message.toolCallID,
                                                  name: message.name))
            }
        } else {
            for message in request.messages {
                messages.append(try remoteMessage(role: message.role, text: message.content ?? "", images: [],
                                                  thinking: message.thinking, toolCalls: message.toolCalls,
                                                  toolCallID: message.toolCallID, name: message.name))
            }
        }
        let forwarded = request.forwarded ?? ForwardedChatSettings()
        let reasoning: RemoteReasoning
        switch (forwarded.reasoningEffort, forwarded.enableThinking) {
        case ("none"?, _), (nil, false?): reasoning = .off
        case (let level?, _): reasoning = .effort(level)
        case (nil, true?): reasoning = .on
        case (nil, nil): reasoning = .providerDefault
        }
        return RemoteChatRequest(
            messages: messages, tools: request.tools, maxTokens: forwarded.maxTokens,
            temperature: forwarded.temperature, topP: forwarded.topP, topK: forwarded.topK,
            stop: request.generationConfig.stopStrings, seed: request.generationConfig.seed,
            reasoning: reasoning)
    }

    private static func image(_ url: URL, _ load: (URL) throws -> RemoteImage) throws -> RemoteImage {
        do { return try load(url) } catch {
            throw ServerRequestError.invalid(message: "an image could not be read",
                                             param: "messages", code: "invalid_value")
        }
    }

    private static func remoteMessage(role: InferenceChatRole, text: String, images: [RemoteImage],
                                      thinking: String?, toolCalls: [InferenceToolCall],
                                      toolCallID: String?, name: String?) throws -> RemoteMessage {
        switch role {
        case .system, .developer:
            return RemoteMessage(role: .system, text: text)
        case .user:
            return RemoteMessage(role: .user, text: text, images: images)
        case .assistant:
            return RemoteMessage(role: .assistant, text: text, thinking: thinking, toolCalls: toolCalls)
        case .tool:
            return RemoteMessage(role: .tool, text: text, toolCallID: toolCallID, toolName: name)
        }
    }

    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        _ = try Self.request(request)
        return ServerPreparedRequest(request: request)
    }

    func generate(_ request: ValidatedChatRequest,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion {
        let remote = try Self.request(request)
        let declared = Set(request.tools.map(\.name))
        var content = ""
        var reasoning = ""
        var calls: [ParsedToolCall] = []
        do {
            for try await event in client.stream(remote, model: model) {
                try Task.checkCancellation()
                switch event {
                case .text(let text):
                    content += text
                    onEvent(.content(text))
                case .reasoning(let text):
                    reasoning += text
                    onEvent(.reasoning(text))
                case .preparingToolCall:
                    break
                case .toolCall(let call):
                    // A call to a tool the client never declared is the
                    // provider's mistake, not something to pass on.
                    guard declared.contains(call.name) else {
                        throw ServerRequestError.malformedToolCall("the provider called an undeclared tool")
                    }
                    let parsed = ParsedToolCall(id: call.id, name: call.name, arguments: call.arguments,
                                                argumentsJSON: (try? call.arguments.encoded()) ?? "{}")
                    calls.append(parsed)
                    onEvent(.toolCall(parsed))
                case .finished(let completion):
                    let finish: String = switch completion.stopReason {
                    case .endOfTurn, .stopSequence: calls.isEmpty ? "stop" : "tool_calls"
                    case .maxTokens: "length"
                    case .toolCalls: calls.isEmpty ? "stop" : "tool_calls"
                    case .refusal: "content_filter"
                    }
                    let prompt = completion.inputTokens ?? 0
                    let output = completion.outputTokens ?? 0
                    return ServerCompletion(
                        content: content, reasoning: reasoning, toolCalls: calls, finishReason: finish,
                        usage: OpenAIUsage(promptTokens: prompt, completionTokens: output,
                                           totalTokens: prompt + output,
                                           tokenCountsAvailable: completion.inputTokens != nil
                                            && completion.outputTokens != nil))
                }
            }
        } catch let error as RemoteProviderError {
            throw Self.serverError(error)
        }
        try Task.checkCancellation()
        throw ServerRequestError.providerFailed("The provider's response ended without finishing.")
    }

    static func serverError(_ error: RemoteProviderError) -> ServerRequestError {
        switch error {
        case .malformedToolCall(let detail): .malformedToolCall(detail)
        case .missingKey, .unknownProvider, .unavailableModel, .endpoint: .modelUnavailable(error.userMessage)
        default: .providerFailed(error.userMessage)
        }
    }
}

/// The providers the Background API may forward to: those the user allowed
/// in the app, with the keys the app copied for them. Read again only when
/// the files change. With no providers file there is nothing to forward to.
public struct RemoteServerProviders: Sendable {
    public let settings: RemoteProviderSettingsSource
    public let keys: RemoteProviderServerKeySource
    public let transport: any RemoteHTTPTransport

    public init(settings: RemoteProviderSettingsSource, keys: RemoteProviderServerKeySource,
                transport: any RemoteHTTPTransport = URLSessionRemoteTransport.shared) {
        self.settings = settings
        self.keys = keys
        self.transport = transport
    }

    public static func standard(applicationSupport: URL) -> RemoteServerProviders {
        RemoteServerProviders(
            settings: RemoteProviderSettingsSource(
                url: RemoteProviderSettingsStore.fileURL(applicationSupport: applicationSupport)),
            keys: RemoteProviderServerKeySource(
                url: RemoteProviderServerKeys.fileURL(applicationSupport: applicationSupport)))
    }

    /// Providers allowed in the Background API.
    var served: [RemoteProvider] { settings.current.providers.filter(\.servesBackgroundAPI) }

    func resolve(_ id: RemoteModelID) -> RemoteProvider? {
        guard let provider = settings.current.resolve(id), provider.servesBackgroundAPI else { return nil }
        return provider
    }

    func client(for provider: RemoteProvider) -> RemoteProviderClient {
        RemoteProviderClient(provider: provider, key: provider.keyAccount.flatMap(keys.key(for:)),
                             transport: transport)
    }
}
