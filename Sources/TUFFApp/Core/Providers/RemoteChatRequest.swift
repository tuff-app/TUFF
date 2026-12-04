import Foundation
import ImageIO
import TUFFInferenceTypes
import UniformTypeIdentifiers

/// An image ready to send: encoded bytes and their media type.
public struct RemoteImage: Equatable, Sendable {
    public var data: Data
    public var mediaType: String

    public init(data: Data, mediaType: String) {
        self.data = data
        self.mediaType = mediaType
    }

    /// The formats every provider here accepts. Anything else is re-encoded
    /// as PNG on this Mac first.
    static let sendableTypes: Set<String> = ["image/png", "image/jpeg", "image/gif", "image/webp"]

    /// Reads a staged image. Formats providers do not take, such as HEIC, are
    /// converted to PNG; an unreadable file fails rather than being dropped.
    public static func load(_ url: URL) throws -> RemoteImage {
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw RemoteProviderError.unsupported("An attached image could not be read.")
        }
        return try make(data)
    }

    public static func make(_ data: Data) throws -> RemoteImage {
        if let type = sniff(data) { return RemoteImage(data: data, mediaType: type) }
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw RemoteProviderError.unsupported("An attached image is in a format TUFF cannot send.")
        }
        let output = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
                output, UTType.png.identifier as CFString, 1, nil) else {
            throw RemoteProviderError.unsupported("An attached image could not be converted.")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw RemoteProviderError.unsupported("An attached image could not be converted.")
        }
        return RemoteImage(data: output as Data, mediaType: "image/png")
    }

    static func sniff(_ data: Data) -> String? {
        let bytes = [UInt8](data.prefix(12))
        if bytes.starts(with: [0x89, 0x50, 0x4E, 0x47]) { return "image/png" }
        if bytes.starts(with: [0xFF, 0xD8, 0xFF]) { return "image/jpeg" }
        if bytes.starts(with: Array("GIF8".utf8)) { return "image/gif" }
        if bytes.count >= 12, bytes.starts(with: Array("RIFF".utf8)),
           Array(bytes[8..<12]) == Array("WEBP".utf8) { return "image/webp" }
        return nil
    }

    var base64: String { data.base64EncodedString() }
}

/// A chat message in the shape both provider protocols are built from.
public struct RemoteMessage: Equatable, Sendable {
    public enum Role: String, Sendable { case system, user, assistant, tool }
    public var role: Role
    public var text: String
    public var images: [RemoteImage]
    /// The assistant's reasoning. Sent back only where the provider can
    /// verify it (Anthropic, with a signature from this conversation).
    public var thinking: String?
    public var toolCalls: [InferenceToolCall]
    /// For `.tool`: the call this result answers.
    public var toolCallID: String?
    public var toolName: String?

    public init(role: Role, text: String, images: [RemoteImage] = [], thinking: String? = nil,
                toolCalls: [InferenceToolCall] = [], toolCallID: String? = nil, toolName: String? = nil) {
        self.role = role
        self.text = text
        self.images = images
        self.thinking = thinking
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
        self.toolName = toolName
    }
}

/// How much the provider should reason.
public enum RemoteReasoning: Equatable, Sendable {
    /// Send nothing: whatever the model does by default.
    case providerDefault
    /// Ask for no reasoning where the protocol can say so.
    case off
    case on
    /// A graded effort, such as `low`, `medium` or `high`.
    case effort(String)
}

/// One request to a provider. Every sampling field is optional: nil means it
/// is not sent, so the provider's default applies. Newer models refuse some
/// of these outright, so TUFF never invents them.
public struct RemoteChatRequest: Equatable, Sendable {
    public var messages: [RemoteMessage]
    public var tools: [InferenceFunctionDefinition]
    public var maxTokens: Int?
    public var temperature: Float?
    public var topP: Float?
    public var topK: Int?
    public var stop: [String]
    public var seed: UInt64?
    public var reasoning: RemoteReasoning

    public init(messages: [RemoteMessage], tools: [InferenceFunctionDefinition] = [],
                maxTokens: Int? = nil, temperature: Float? = nil, topP: Float? = nil,
                topK: Int? = nil, stop: [String] = [], seed: UInt64? = nil,
                reasoning: RemoteReasoning = .providerDefault) {
        self.messages = messages
        self.tools = tools
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.stop = stop
        self.seed = seed
        self.reasoning = reasoning
    }

    /// The app's request as provider messages: the system prompt, each
    /// earlier turn with its tool rounds, then the message being answered and
    /// the rounds already run for it.
    ///
    /// The app's sampling settings are tuned for the local engines and are
    /// not sent; only `maxTokens`, when the user set a response limit, and
    /// the chosen reasoning go with the request.
    public init(app request: AppGenerationRequest, maxTokens: Int?, reasoning: RemoteReasoning,
                loadImage: (URL) throws -> RemoteImage = RemoteImage.load) throws {
        guard request.assistantPrefix.isEmpty else {
            throw RemoteProviderError.unsupported("Continue is not available for provider models.")
        }
        var messages: [RemoteMessage] = []
        if !request.systemPrompt.isEmpty {
            messages.append(RemoteMessage(role: .system, text: request.systemPrompt))
        }
        for turn in request.history {
            messages.append(RemoteMessage(role: .user, text: turn.prompt,
                                          images: try turn.images.map { try loadImage($0.fileURL) }))
            messages.append(contentsOf: Self.roundMessages(turn.toolRounds))
            messages.append(RemoteMessage(role: .assistant, text: turn.response, thinking: turn.thinking))
        }
        messages.append(RemoteMessage(role: .user, text: request.prompt,
                                      images: try request.imageAttachments.map { try loadImage($0.fileURL) }))
        messages.append(contentsOf: Self.roundMessages(request.currentRounds))
        self.init(messages: messages, tools: request.tools, maxTokens: maxTokens, reasoning: reasoning)
    }

    static func roundMessages(_ rounds: [AppToolRound]) -> [RemoteMessage] {
        var messages: [RemoteMessage] = []
        for round in rounds where round.isComplete {
            messages.append(RemoteMessage(role: .assistant, text: round.content, thinking: round.thinking,
                                          toolCalls: round.calls.map(\.historical)))
            for result in round.results {
                messages.append(RemoteMessage(role: .tool, text: result.modelText,
                                              toolCallID: result.callID, toolName: result.name))
            }
        }
        return messages
    }
}

/// What a provider stream produces, in order.
public enum RemoteStreamEvent: Equatable, Sendable {
    case text(String)
    case reasoning(String)
    /// A complete call whose arguments parsed as a JSON object.
    case toolCall(InferenceToolCall)
    case finished(RemoteCompletion)
}

public struct RemoteCompletion: Equatable, Sendable {
    public enum StopReason: String, Sendable {
        case endOfTurn, maxTokens, toolCalls, stopSequence, refusal
    }
    public var stopReason: StopReason
    public var inputTokens: Int?
    public var outputTokens: Int?

    public init(stopReason: StopReason, inputTokens: Int? = nil, outputTokens: Int? = nil) {
        self.stopReason = stopReason
        self.inputTokens = inputTokens
        self.outputTokens = outputTokens
    }
}

public enum RemoteProviderError: Error, Equatable, Sendable, CustomStringConvertible {
    case missingKey(provider: String)
    case unknownProvider(String)
    case unavailableModel(String)
    case endpoint(RemoteProviderEndpointError)
    /// The provider answered with an error status. `message` is its own
    /// explanation, shortened, with the key removed if it was echoed.
    case http(provider: String, status: Int, message: String?, retryAfter: String?)
    case connection(provider: String, host: String, detail: String)
    case malformedStream(String)
    case malformedToolCall(String)
    case unsupported(String)
    /// The provider sent an error in the middle of a stream.
    case streamError(provider: String, message: String)
    /// Nothing arrived for `seconds`.
    case stalled(provider: String, seconds: Int)
    case responseTooLarge

    public var description: String { userMessage }

    public var userMessage: String {
        switch self {
        case .missingKey(let provider):
            return "\(provider) needs an API key. Add one in Settings > Providers."
        case .unknownProvider(let id):
            return "The provider \u{201C}\(id)\u{201D} is no longer set up in TUFF."
        case .unavailableModel(let model):
            return "\(model) is not one of this provider's models in TUFF."
        case .endpoint(let error):
            return error.description
        case .http(let provider, let status, let message, let retryAfter):
            let detail = message.map { " \($0)" } ?? ""
            switch status {
            case 401, 403:
                return "\(provider) rejected the API key (\(status)). Check it in Settings > Providers.\(detail)"
            case 404:
                return "\(provider) does not have that model or endpoint (404).\(detail)"
            case 408, 504:
                return "\(provider) timed out (\(status)). Try again.\(detail)"
            case 413:
                return "The request is too large for \(provider) (413).\(detail)"
            case 429:
                let wait = retryAfter.map { " Try again in \($0) seconds." } ?? " Try again shortly."
                return "\(provider) is limiting requests (429).\(wait)\(detail)"
            case 500...599:
                return "\(provider) had a server error (\(status)). Try again later.\(detail)"
            default:
                return "\(provider) refused the request (\(status)).\(detail)"
            }
        case .connection(let provider, let host, let detail):
            return "Could not reach \(provider) at \(host): \(detail)"
        case .malformedStream(let detail):
            return "The provider's response could not be read: \(detail)."
        case .malformedToolCall(let detail):
            return "The provider returned a tool call TUFF could not read: \(detail)."
        case .unsupported(let message):
            return message
        case .streamError(let provider, let message):
            return "\(provider) stopped with an error: \(message)"
        case .stalled(let provider, let seconds):
            return "\(provider) sent nothing for \(seconds) seconds, so TUFF stopped waiting."
        case .responseTooLarge:
            return "The provider's response was larger than TUFF accepts, so it was stopped."
        }
    }

    public var appError: AppInferenceError {
        switch self {
        case .malformedToolCall(let detail): .malformedToolCall(detail)
        case .missingKey, .unknownProvider, .unavailableModel, .endpoint, .unsupported:
            .invalidRequest(userMessage)
        default: .unknown(userMessage)
        }
    }
}
