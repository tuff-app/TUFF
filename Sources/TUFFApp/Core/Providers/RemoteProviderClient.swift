import Foundation
import Synchronization
import TUFFInferenceTypes

/// Claude's signed thinking from earlier responses in one answer, kept so a
/// tool loop can send it back. It lives only as long as the client that made
/// the requests and is never saved.
public final class RemoteThinkingLedger: Sendable {
    private let entries = Mutex<[String: [JSONValue]]>([:])
    public init() {}

    func record(_ blocks: [JSONValue], toolCallIDs: [String]) {
        guard !blocks.isEmpty, !toolCallIDs.isEmpty else { return }
        entries.withLock { $0[toolCallIDs.joined(separator: "\u{1F}")] = blocks }
    }

    func blocks(for toolCallIDs: [String]) -> [JSONValue]? {
        entries.withLock { $0[toolCallIDs.joined(separator: "\u{1F}")] }
    }
}

/// One configured provider: streams chats and lists models. Every request
/// checks the transport rule again, so an edited providers file cannot send
/// a key over plain http.
public struct RemoteProviderClient: Sendable {
    /// The most a streamed answer may send, in bytes.
    public static let maximumStreamBytes = 64 << 20
    /// The most a model list or error body may be.
    public static let maximumBodyBytes = 8 << 20

    public let provider: RemoteProvider
    let key: String?
    private let transport: any RemoteHTTPTransport
    private let ledger: RemoteThinkingLedger
    /// How long a stream may send nothing before it is stopped. Reasoning
    /// models can think quietly for a while, and a server on this Mac may be
    /// loading its model, so this is generous.
    let stallTimeout: Duration

    public init(provider: RemoteProvider, key: String?,
                transport: any RemoteHTTPTransport = URLSessionRemoteTransport.shared,
                ledger: RemoteThinkingLedger = RemoteThinkingLedger(),
                stallTimeout: Duration = .seconds(300)) {
        self.provider = provider
        let trimmed = key?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.key = trimmed?.isEmpty == false ? trimmed : nil
        self.transport = transport
        self.ledger = ledger
        self.stallTimeout = stallTimeout
    }

    private func base() throws -> URL {
        do { return try RemoteProviderEndpoint.validatedBaseURL(provider.baseURL) } catch let error as RemoteProviderEndpointError {
            throw RemoteProviderError.endpoint(error)
        }
    }

    private var host: String { URL(string: provider.baseURL)?.host ?? provider.baseURL }

    /// The request as sent, for tests and for the stream below.
    public func urlRequest(for request: RemoteChatRequest, model: String) throws -> URLRequest {
        let base = try base()
        if provider.kind.requiresKey, key == nil { throw RemoteProviderError.missingKey(provider: provider.name) }
        switch provider.kind {
        case .openAICompatible:
            return OpenAICompatibleWire.chatRequest(
                base: base, key: key, body: try OpenAICompatibleWire.body(
                    request, model: model, maxTokensField: OpenAICompatibleWire.maxTokensField(for: base)))
        case .anthropic:
            return AnthropicWire.messagesRequest(
                base: base, key: key,
                body: try AnthropicWire.body(request, model: model, replay: ledger.blocks(for:)))
        }
    }

    private enum Decoder {
        case openAI(OpenAICompatibleWire.StreamDecoder)
        case anthropic(AnthropicWire.StreamDecoder)

        var isFinished: Bool {
            switch self {
            case .openAI(let decoder): decoder.isFinished
            case .anthropic(let decoder): decoder.isFinished
            }
        }

        mutating func consume(_ event: ServerSentEvent) throws -> [RemoteStreamEvent] {
            switch self {
            case .openAI(var decoder):
                defer { self = .openAI(decoder) }
                return try decoder.consume(event)
            case .anthropic(var decoder):
                defer { self = .anthropic(decoder) }
                return try decoder.consume(event)
            }
        }

        mutating func finish() throws -> [RemoteStreamEvent] {
            switch self {
            case .openAI(var decoder):
                defer { self = .openAI(decoder) }
                return try decoder.finish()
            case .anthropic(var decoder):
                defer { self = .anthropic(decoder) }
                return try decoder.finish()
            }
        }
    }

    /// Streams one response. Cancelling the consuming task, or ending
    /// iteration, closes the HTTP connection. A stream that sends nothing for
    /// `stallTimeout`, or more than `maximumStreamBytes`, is stopped.
    public func stream(_ request: RemoteChatRequest, model: String)
        -> AsyncThrowingStream<RemoteStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let lastActivity = Mutex(ContinuousClock.now)
            let stalled = Mutex(false)
            let task = Task {
                do {
                    let urlRequest = try urlRequest(for: request, model: model)
                    let (response, body) = try await mapConnection { try await transport.stream(urlRequest) }
                    lastActivity.withLock { $0 = .now }
                    guard response.isSuccess else {
                        var data = Data()
                        for try await chunk in body {
                            data.append(chunk)
                            if data.count > 65_536 { break }
                        }
                        throw httpError(response, data)
                    }
                    var parser = ServerSentEventParser()
                    var decoder: Decoder = provider.kind == .anthropic
                        ? .anthropic(.init(provider: provider.name)) : .openAI(.init(provider: provider.name))
                    var received = 0
                    try await mapConnection {
                        reading: for try await chunk in body {
                            try Task.checkCancellation()
                            lastActivity.withLock { $0 = .now }
                            received += chunk.count
                            guard received <= Self.maximumStreamBytes else {
                                throw RemoteProviderError.responseTooLarge
                            }
                            for event in try parser.feed(chunk) {
                                for output in try decoder.consume(event) { continuation.yield(output) }
                                if decoder.isFinished { break reading }
                            }
                        }
                    }
                    try Task.checkCancellation()
                    if !decoder.isFinished {
                        for event in parser.finish() {
                            for output in try decoder.consume(event) { continuation.yield(output) }
                        }
                        for output in try decoder.finish() { continuation.yield(output) }
                    }
                    if case .anthropic(let anthropic) = decoder {
                        ledger.record(anthropic.thinkingBlocks, toolCallIDs: anthropic.toolCallIDs)
                    }
                    continuation.finish()
                } catch {
                    if stalled.withLock({ $0 }) {
                        continuation.finish(throwing: RemoteProviderError.stalled(
                            provider: provider.name, seconds: Int(stallTimeout.components.seconds)))
                    } else if Task.isCancelled {
                        continuation.finish(throwing: CancellationError())
                    } else {
                        continuation.finish(throwing: clean(error))
                    }
                }
            }
            let timeout = stallTimeout
            let watchdog = Task {
                let interval = min(timeout / 4, .seconds(5))
                while !task.isCancelled {
                    do { try await Task.sleep(for: interval) } catch { return }
                    if lastActivity.withLock({ $0.duration(to: .now) }) > timeout {
                        stalled.withLock { $0 = true }
                        task.cancel()
                        return
                    }
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
                watchdog.cancel()
            }
        }
    }

    /// The provider's models, for choosing which to show.
    public func listModels() async throws -> [RemoteProviderModel] {
        let base = try base()
        if provider.kind.requiresKey, key == nil { throw RemoteProviderError.missingKey(provider: provider.name) }
        let request = provider.kind == .anthropic
            ? AnthropicWire.modelsRequest(base: base, key: key)
            : OpenAICompatibleWire.modelsRequest(base: base, key: key)
        let (response, data) = try await mapConnection {
            try await transport.send(request, maximumBytes: Self.maximumBodyBytes)
        }
        guard response.isSuccess else { throw httpError(response, data) }
        let models = provider.kind == .anthropic
            ? try AnthropicWire.parseModels(data) : try OpenAICompatibleWire.parseModels(data)
        var seen = Set<String>()
        return models.filter { seen.insert($0.id).inserted }
    }

    /// Provider text in an error is shortened, and the key removed in case
    /// the provider echoed it.
    private func clean(_ error: Error) -> Error {
        guard case .streamError(let name, let message) = error as? RemoteProviderError else { return error }
        return RemoteProviderError.streamError(
            provider: name, message: RemoteWire.clean(message, redacting: key) ?? "unknown error")
    }

    private func httpError(_ response: RemoteHTTPResponse, _ data: Data) -> RemoteProviderError {
        .http(provider: provider.name, status: response.status,
              message: RemoteWire.errorMessage(data, redacting: key),
              retryAfter: response.headers["retry-after"])
    }

    private func mapConnection<T>(_ body: () async throws -> T) async throws -> T {
        do { return try await body() } catch let error as URLError {
            if error.code == .cancelled || Task.isCancelled { throw CancellationError() }
            throw RemoteProviderError.connection(provider: provider.name, host: host,
                                                 detail: error.localizedDescription)
        }
    }
}
