import Darwin
import Foundation
import NIOCore
import Testing
@testable import TUFFEngine
@testable import TUFFServerCore

private actor ScriptedServerBackend: ServerInferenceBackend {
    let delayNanoseconds: UInt64

    init(delayNanoseconds: UInt64 = 0) {
        self.delayNanoseconds = delayNanoseconds
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        if delayNanoseconds > 0 {
            try await Task.sleep(nanoseconds: delayNanoseconds)
        }
        onEvent(.content("hello"))
        let ignoresEOS = request.generationConfig.ignoreEOS == true
        let generated = ignoresEOS ? request.maximumCompletionTokens : 1
        return ServerCompletion(
            content: "hello",
            toolCalls: [],
            finishReason: ignoresEOS ? "length" : "stop",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: generated, totalTokens: 3 + generated))
    }
}

private actor MultipleToolBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let first = ParsedToolCall(
            id: "call_000000000000000000000001",
            name: "read",
            arguments: .object(["path": .string("/tmp/a")]),
            argumentsJSON: #"{"path":"/tmp/a"}"#)
        let second = ParsedToolCall(
            id: "call_000000000000000000000002",
            name: "read",
            arguments: .object(["path": .string("/tmp/b")]),
            argumentsJSON: #"{"path":"/tmp/b"}"#)
        onEvent(.toolCall(first))
        onEvent(.toolCall(second))
        return ServerCompletion(
            content: "",
            toolCalls: [first, second],
            finishReason: "tool_calls",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 8, totalTokens: 11))
    }
}

private actor ContentAndToolBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let content = "I will read it."
        let call = ParsedToolCall(
            id: "call_000000000000000000000003",
            name: "read",
            arguments: .object(["path": .string("/tmp/mixed")]),
            argumentsJSON: #"{"path":"/tmp/mixed"}"#)
        onEvent(.content(content))
        onEvent(.toolCall(call))
        return ServerCompletion(
            content: content,
            toolCalls: [call],
            finishReason: "tool_calls",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 8, totalTokens: 11))
    }
}

private actor PipelinedRequestBackend: ServerInferenceBackend {
    private var continuation: CheckedContinuation<Void, Never>?
    private(set) var generationCount = 0

    var isWaiting: Bool { continuation != nil }

    func release() {
        continuation?.resume()
        continuation = nil
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        generationCount += 1
        await withCheckedContinuation { continuation = $0 }
        onEvent(.content("first"))
        return ServerCompletion(
            content: "first",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 1, totalTokens: 4))
    }
}

private actor CancellableServerBackend: ServerInferenceBackend {
    private(set) var startedCount = 0
    private(set) var cancellationCount = 0

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        startedCount += 1
        do {
            try await Task.sleep(for: .seconds(30))
        } catch is CancellationError {
            cancellationCount += 1
            throw CancellationError()
        }
        return ServerCompletion(
            content: "unexpected",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 1, completionTokens: 1, totalTokens: 2))
    }
}

private actor QueueHeartbeatBackend: ServerInferenceBackend {
    private var firstContinuation: CheckedContinuation<Void, Never>?
    private(set) var startedCount = 0

    var firstIsWaiting: Bool { firstContinuation != nil }

    func releaseFirst() {
        firstContinuation?.resume()
        firstContinuation = nil
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        startedCount += 1
        if startedCount == 1 {
            await withCheckedContinuation { firstContinuation = $0 }
        }
        onEvent(.content("hello"))
        return ServerCompletion(
            content: "hello",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 1, totalTokens: 4))
    }
}

private actor CancellationIgnoringPreparationBackend: ServerInferenceBackend {
    let delay: Duration
    private(set) var preparationStarted = false
    private(set) var cancellationCount = 0
    private(set) var generationCount = 0

    init(delay: Duration = .seconds(30)) {
        self.delay = delay
    }

    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        preparationStarted = true
        do {
            try await Task.sleep(for: delay)
        } catch is CancellationError {
            cancellationCount += 1
        }
        return ServerPreparedRequest(request: request)
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        generationCount += 1
        return ServerCompletion(
            content: "unexpected",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 1, completionTokens: 1, totalTokens: 2))
    }
}

private actor InvalidRequestServerBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        throw ServerRequestError.invalid(
            message: "prompt exceeds the configured context",
            param: "messages",
            code: "context_length_exceeded")
    }
}

private actor PreflightRejectingServerBackend: ServerInferenceBackend {
    private(set) var generationCount = 0

    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        throw ServerRequestError.invalid(
            message: "prompt exceeds the configured context",
            param: "messages",
            code: "context_length_exceeded")
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        generationCount += 1
        return ServerCompletion(
            content: "unexpected",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 1, completionTokens: 1, totalTokens: 2))
    }
}

private actor AdmissionBlockingPreparationBackend: ServerInferenceBackend {
    private var continuations: [CheckedContinuation<Void, Never>] = []
    private var released = false
    private(set) var preparationCount = 0

    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        preparationCount += 1
        if !released {
            await withCheckedContinuation { continuations.append($0) }
        }
        try Task.checkCancellation()
        return ServerPreparedRequest(request: request)
    }

    func releaseAll() {
        released = true
        let waiting = continuations
        continuations.removeAll()
        for continuation in waiting {
            continuation.resume()
        }
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        ServerCompletion(
            content: "ready",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 1, completionTokens: 1, totalTokens: 2))
    }
}

private enum TestGenerationError: Error, Sendable {
    case sensitiveFailure
}

private actor FailingServerBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        throw TestGenerationError.sensitiveFailure
    }
}

/// Emits reasoning, then an answer, as a reasoning model does.
private actor ReasoningServerBackend: ServerInferenceBackend {
    let reasoning: String
    let calls: [ParsedToolCall]

    init(reasoning: String, calls: [ParsedToolCall] = []) {
        self.reasoning = reasoning
        self.calls = calls
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        if !reasoning.isEmpty {
            onEvent(.reasoning("Thinking about "))
            onEvent(.reasoning("it."))
        }
        for call in calls { onEvent(.toolCall(call)) }
        if calls.isEmpty { onEvent(.content("Answer.")) }
        return ServerCompletion(
            content: calls.isEmpty ? "Answer." : "",
            reasoning: reasoning,
            toolCalls: calls,
            finishReason: calls.isEmpty ? "stop" : "tool_calls",
            usage: OpenAIUsage(promptTokens: 5, completionTokens: 9, totalTokens: 14,
                               reasoningTokens: reasoning.isEmpty ? nil : 6))
    }
}

@Suite("OpenAI HTTP server", .serialized)
struct HTTPServerTests {
    @Test func healthModelsAndNonStreamingCompletion() async throws {
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let health = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/health")!).0
        #expect(String(decoding: health, as: UTF8.self).contains(#""status":"ok""#))
        #expect(String(decoding: health, as: UTF8.self).contains(#""loaded_model":"test-model""#))

        let models = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models")!).0
        #expect(String(decoding: models, as: UTF8.self).contains("test-model"))

        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}]}
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        let object = try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        let choices = try #require(object["choices"] as? [[String: Any]])
        let message = try #require(choices[0]["message"] as? [String: Any])
        #expect(message["content"] as? String == "hello")
        let timings = try #require(object["tuff_timings_seconds"] as? [String: Double])
        #expect(timings["time_to_first_event"] != nil)
        #expect(timings.values.allSatisfy { $0.isFinite && $0 >= 0 })
        let usage = try #require(object["usage"] as? [String: Any])
        let details = try #require(usage["prompt_tokens_details"] as? [String: Any])
        #expect(details["cached_tokens"] as? Int == 0)

        // A query string does not change the route.
        let queriedModels = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models?xcode=1")!)
        #expect((queriedModels.1 as? HTTPURLResponse)?.statusCode == 200)
        #expect(String(decoding: queriedModels.0, as: UTF8.self).contains("test-model"))
        request.url = URL(string: "http://127.0.0.1:\(port)/v1/chat/completions?client=xcode")!
        let queriedCompletion = try await URLSession.shared.data(for: request)
        #expect((queriedCompletion.1 as? HTTPURLResponse)?.statusCode == 200)
        #expect(String(decoding: queriedCompletion.0, as: UTF8.self).contains("hello"))

        // A wrong model uses the OpenAI error envelope.
        request.url = URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!
        request.httpBody = Data(#"""
        {"model":"wrong","messages":[{"role":"user","content":"hi"}]}
        """#.utf8)
        let (wrongData, wrongResponse) = try await URLSession.shared.data(for: request)
        #expect((wrongResponse as? HTTPURLResponse)?.statusCode == 404)
        #expect(String(decoding: wrongData, as: UTF8.self).contains("model_not_found"))

        try await server.shutdown()
    }

    @Test func streamingUsesStableShapeAndDoneMarker() async throws {
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":true,"stream_options":{"include_usage":true}}
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains(#""role":"assistant""#))
        #expect(text.contains(#""content":"hello""#))
        #expect(text.contains(#""finish_reason":"stop""#))
        #expect(text.contains(#""prompt_tokens":3"#))
        #expect(text.contains(#""cached_tokens":0"#))
        #expect(text.hasSuffix("data: [DONE]\n\n"))
        let chunks = try text.components(separatedBy: "\n\n").compactMap { line -> [String: Any]? in
            guard line.hasPrefix("data: {"), let data = line.dropFirst(6).data(using: .utf8) else { return nil }
            return try JSONSerialization.jsonObject(with: data) as? [String: Any]
        }
        let timingChunks = chunks.filter { $0["tuff_timings_seconds"] != nil }
        #expect(timingChunks.count == 1)
        let timings = try #require(timingChunks.first?["tuff_timings_seconds"] as? [String: Double])
        #expect(timings["time_to_first_event"] != nil)
        let choices = try #require(timingChunks.first?["choices"] as? [[String: Any]])
        #expect(choices.first?["finish_reason"] as? String == "stop")

        // The shape of gBench's serving and stress requests: `ignore_eos` and
        // `reasoning_effort: none` are always present and must not be refused.
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":true,"stream_options":{"include_usage":true},"max_tokens":64,
         "ignore_eos":true,"reasoning_effort":"none",
         "chat_template_kwargs":{"enable_thinking":false},"seed":0,"stop":["###"]}
        """#.utf8)
        let (benchmarkData, benchmarkResponse) = try await URLSession.shared.data(for: request)
        #expect((benchmarkResponse as? HTTPURLResponse)?.statusCode == 200)
        #expect((benchmarkResponse as? HTTPURLResponse)?.value(
            forHTTPHeaderField: "X-TUFF-Reasoning-Mode") == "off")
        let benchmarkText = String(decoding: benchmarkData, as: UTF8.self)
        #expect(benchmarkText.contains(#""content":"hello""#))
        #expect(benchmarkText.contains(#""finish_reason":"length""#))
        #expect(benchmarkText.contains(#""completion_tokens":64"#))
        #expect(benchmarkText.hasSuffix("data: [DONE]\n\n"))

        try await server.shutdown()
    }

    @Test func streamingPreflightErrorUsesHTTPStatusBeforeSSEStarts() async throws {
        let backend = PreflightRejectingServerBackend()
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":true}
        """#.utf8)

        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 400)
        #expect((response as? HTTPURLResponse)?.value(
            forHTTPHeaderField: "content-type") == "application/json")
        #expect(String(decoding: data, as: UTF8.self).contains(
            #""code":"context_length_exceeded""#))
        #expect(await backend.generationCount == 0)

        try await server.shutdown()
    }

    @Test func invalidRequestsReturnHTTP400BeforeSSEStarts() async throws {
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {
          "model":"test-model",
          "messages":[{"role":"user","content":"hi"}],
          "stream":true,
          "tools":[{"type":"function","function":{
            "name":"unsafe",
            "parameters":{"type":"object","properties":{
              "value":{"allOf":[{"type":"string"},{"type":"object"}]}
            }}
          }}]
        }
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 400)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains(#""code":"invalid_tool_schema""#))
        #expect(text.contains(#""param":"tools""#))
        #expect(!text.contains("data:"))

        // A misspelled field is refused the same way.
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":true,"max_token":16}
        """#.utf8)
        let (misspelledData, misspelledResponse) = try await URLSession.shared.data(for: request)
        #expect((misspelledResponse as? HTTPURLResponse)?.statusCode == 400)
        let misspelledText = String(decoding: misspelledData, as: UTF8.self)
        #expect(misspelledText.contains(#""code":"unknown_parameter""#))
        #expect(misspelledText.contains(#""param":"max_token""#))
        #expect(!misspelledText.contains("data:"))

        try await server.shutdown()
    }

    @Test func streamingRequestErrorUsesEnvelopeAndCompletesTransport() async throws {
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: InvalidRequestServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":true}
        """#.utf8)

        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains(#""code":"context_length_exceeded""#))
        #expect(text.contains(#""param":"messages""#))
        #expect(text.hasSuffix("data: [DONE]\n\n"))

        try await server.shutdown()
    }

    @Test func streamingInternalErrorIsMaskedAndCompletesTransport() async throws {
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: FailingServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":true}
        """#.utf8)

        let data = try await URLSession.shared.data(for: request).0
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains(#""type":"server_error""#))
        #expect(text.contains(#""code":"internal_error""#))
        #expect(!text.contains("sensitiveFailure"))
        #expect(text.hasSuffix("data: [DONE]\n\n"))

        try await server.shutdown()
    }

    @Test func streamingHeartbeatKeepsSlowFirstEventAlive() async throws {
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend(delayNanoseconds: 50_000_000),
            heartbeatInterval: .milliseconds(10))
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],"stream":true}
        """#.utf8)
        let data = try await URLSession.shared.data(for: request).0
        #expect(String(decoding: data, as: UTF8.self).contains(": ping\n\n"))

        try await server.shutdown()
    }

    @Test func queuedStreamingRequestReceivesHeartbeatBeforeItsTurn() async throws {
        let backend = QueueHeartbeatBackend()
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend,
            heartbeatInterval: .milliseconds(100))
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let firstSocket = try connectedSocket(port: port)
        let secondSocket = try connectedSocket(port: port)
        defer {
            Darwin.close(firstSocket)
            Darwin.close(secondSocket)
        }

        let blockingBody =
            #"{"model":"test-model","messages":[{"role":"user","content":"first"}]}"#
        let streamingBody =
            #"{"model":"test-model","messages":[{"role":"user","content":"second"}],"stream":true}"#
        try writeAll(socket: firstSocket, text: httpRequest(
            port: port, body: blockingBody, connection: "keep-alive"))
        let activeDeadline = ContinuousClock.now + .seconds(2)
        while await !backend.firstIsWaiting, ContinuousClock.now < activeDeadline {
            await Task.yield()
        }
        #expect(await backend.firstIsWaiting)

        try writeAll(socket: secondSocket, text: httpRequest(
            port: port, body: streamingBody, connection: "close"))
        let queuedDeadline = ContinuousClock.now + .seconds(2)
        while await server.queuedRequestCount != 1, ContinuousClock.now < queuedDeadline {
            await Task.yield()
        }
        #expect(await server.queuedRequestCount == 1)

        let queuedResponse: String
        do {
            queuedResponse = try readUntil(
                socket: secondSocket,
                timeoutMilliseconds: 1_000,
                condition: { $0.contains(": ping\n\n") })
        } catch {
            await backend.releaseFirst()
            try? await server.shutdown()
            throw error
        }
        #expect(queuedResponse.contains("HTTP/1.1 200 OK"))
        #expect(queuedResponse.contains(#""role":"assistant""#))
        #expect(queuedResponse.contains(": ping\n\n"))
        #expect(await backend.startedCount == 1)

        await backend.releaseFirst()
        let completed = queuedResponse + (try readUntil(
            socket: secondSocket,
            timeoutMilliseconds: 2_000,
            condition: { $0.contains("data: [DONE]\n\n") }))
        #expect(completed.contains("data: [DONE]\n\n"))
        #expect(await backend.startedCount == 2)

        try await server.shutdown()
    }

    @Test func queueLimitBoundsRequestsBeforePreparation() async throws {
        let backend = AdmissionBlockingPreparationBackend()
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let sockets = try (0..<3).map { _ in try connectedSocket(port: port) }
        defer { sockets.forEach { _ = Darwin.close($0) } }
        let body = #"{"model":"test-model","messages":[{"role":"user","content":"wait"}]}"#

        try writeAll(socket: sockets[0], text: httpRequest(
            port: port, body: body, connection: "close"))
        try writeAll(socket: sockets[1], text: httpRequest(
            port: port, body: body, connection: "close"))
        let preparationDeadline = ContinuousClock.now + .seconds(2)
        while await backend.preparationCount != 2,
              ContinuousClock.now < preparationDeadline {
            await Task.yield()
        }
        #expect(await backend.preparationCount == 2)

        try writeAll(socket: sockets[2], text: httpRequest(
            port: port, body: body, connection: "close"))
        let rejected = try readUntil(
            socket: sockets[2],
            timeoutMilliseconds: 1_000,
            condition: { $0.contains(#""code":"queue_full""#) })
        #expect(rejected.contains("HTTP/1.1 429 Too Many Requests"))
        #expect(await backend.preparationCount == 2)

        await backend.releaseAll()
        for socket in sockets.prefix(2) {
            _ = try readUntil(
                socket: socket,
                timeoutMilliseconds: 2_000,
                condition: { $0.contains(#""content":"ready""#) })
        }
        try await server.shutdown()
    }

    @Test func disconnectDuringPreparationNeverStartsGeneration() async throws {
        let backend = CancellationIgnoringPreparationBackend(delay: .milliseconds(100))
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let socket = try connectedSocket(port: port)
        let body = #"{"model":"test-model","messages":[{"role":"user","content":"wait"}],"stream":true}"#
        try writeAll(socket: socket, text: httpRequest(
            port: port, body: body, connection: "close"))

        let preparationDeadline = ContinuousClock.now + .seconds(2)
        while await !backend.preparationStarted,
              ContinuousClock.now < preparationDeadline {
            await Task.yield()
        }
        #expect(await backend.preparationStarted)
        abortSocket(socket)

        let completionDeadline = ContinuousClock.now + .seconds(2)
        while await server.acceptedConnectionCount != 0,
              ContinuousClock.now < completionDeadline {
            await Task.yield()
        }
        #expect(await backend.generationCount == 0)
        #expect(await server.acceptedConnectionCount == 0)

        try await server.shutdown()
        #expect(await !server.hasActiveRequest)
    }

    /// A body that is valid JSON but the wrong shape names the field.
    @Test func wrongShapeNamesTheField() {
        func envelope(_ json: String) -> OpenAIErrorEnvelope {
            do {
                _ = try InferenceAPI.chat.request(Data(json.utf8))
                return OpenAIErrorEnvelope(message: "decoded", code: "none")
            } catch {
                return OpenAIErrorEnvelope.decoding(error)
            }
        }
        #expect(envelope(#"{"model":"m"}"#).error.param == "messages")
        #expect(envelope(#"{"model":"m","messages":[],"max_tokens":"ten"}"#).error.param
            == "max_tokens")
        #expect(envelope(#"[1]"#).error.message == "the request body must be a JSON object")
        #expect(envelope(#"{"model":"m","messages":[],"seed":"x"}"#).error.param == "seed")
        #expect(envelope(#"{"model":"m","messages":[],"seed":-1}"#).error.code == "none")
        #expect(envelope(#"{"model":"#).error.code == "invalid_json")
    }

    /// A non-streamed answer writes nothing until it is done, so the server
    /// only learns the client left by reading. It must stop generating.
    @Test(arguments: [
        ("/v1/chat/completions", #"{"model":"test-model","messages":[{"role":"user","content":"wait"}]}"#),
        ("/mcp", #"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"chat","arguments":{"prompt":"wait","model":"test-model"}}}"#),
    ])
    func clientLeavingANonStreamedRequestCancelsIt(path: String, body: String) async throws {
        let backend = CancellableServerBackend()
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let socket = try connectedSocket(port: port)
        try writeAll(socket: socket, text: httpRequest(
            port: port, path: path, body: body, connection: "keep-alive"))

        let startDeadline = ContinuousClock.now + .seconds(2)
        while await backend.startedCount != 1, ContinuousClock.now < startDeadline {
            await Task.yield()
        }
        #expect(await backend.startedCount == 1)
        Darwin.close(socket)

        let cancelDeadline = ContinuousClock.now + .seconds(2)
        while await backend.cancellationCount != 1, ContinuousClock.now < cancelDeadline {
            await Task.yield()
        }
        #expect(await backend.cancellationCount == 1)
        try await server.shutdown()
    }

    @Test func shutdownDuringPreparationNeverStartsGeneration() async throws {
        let backend = CancellationIgnoringPreparationBackend()
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let socket = try connectedSocket(port: port)
        defer { Darwin.close(socket) }
        let body = #"{"model":"test-model","messages":[{"role":"user","content":"wait"}],"stream":true}"#
        try writeAll(socket: socket, text: httpRequest(
            port: port, body: body, connection: "keep-alive"))

        let preparationDeadline = ContinuousClock.now + .seconds(2)
        while await !backend.preparationStarted,
              ContinuousClock.now < preparationDeadline {
            await Task.yield()
        }
        #expect(await backend.preparationStarted)

        try await server.shutdown()
        #expect(await backend.cancellationCount == 1)
        #expect(await backend.generationCount == 0)
        #expect(await !server.hasActiveRequest)
        try await server.shutdown()
    }

    @Test func streamingMultipleToolsUseDistinctIndexes() async throws {
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: MultipleToolBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"read both"}],
         "stream":true}
        """#.utf8)
        let text = String(decoding: try await URLSession.shared.data(for: request).0,
                          as: UTF8.self)
        #expect(text.contains(#""index":0"#))
        #expect(text.contains(#""index":1"#))
        #expect(text.contains(#""finish_reason":"tool_calls""#))

        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"read both"}]}
        """#.utf8)
        let data = try await URLSession.shared.data(for: request).0
        let object = try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        let choices = try #require(object["choices"] as? [[String: Any]])
        let message = try #require(choices[0]["message"] as? [String: Any])
        #expect(message["content"] is NSNull)
        #expect((message["tool_calls"] as? [[String: Any]])?.count == 2)

        try await server.shutdown()
    }

    @Test func nonStreamingToolCallRetainsVisibleContent() async throws {
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ContentAndToolBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"read"}]}
        """#.utf8)

        let data = try await URLSession.shared.data(for: request).0
        let object = try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        let choices = try #require(object["choices"] as? [[String: Any]])
        let message = try #require(choices[0]["message"] as? [String: Any])
        #expect(message["content"] as? String == "I will read it.")
        #expect((message["tool_calls"] as? [[String: Any]])?.count == 1)
        #expect(choices[0]["finish_reason"] as? String == "tool_calls")

        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"read"}],"stream":true}
        """#.utf8)
        let stream = String(
            decoding: try await URLSession.shared.data(for: request).0,
            as: UTF8.self)
        #expect(stream.contains(#""content":"I will read it.""#))
        #expect(stream.contains(#""tool_calls""#))
        #expect(stream.contains(#""finish_reason":"tool_calls""#))

        try await server.shutdown()
    }

    @Test func pipelinedStreamingThenHealthResponsesRemainOrdered() async throws {
        let backend = PipelinedRequestBackend()
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend,
            heartbeatInterval: .seconds(10))
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let socket = try connectedSocket(port: port)

        let body = #"{"model":"test-model","messages":[{"role":"user","content":"hi"}],"stream":true}"#
        let firstRequest =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            + "Host: 127.0.0.1:\(port)\r\n"
            + "Content-Type: application/json\r\n"
            + "Content-Length: \(body.utf8.count)\r\n"
            + "Connection: keep-alive\r\n"
            + "\r\n"
            + body
        let secondRequest =
            "GET /health HTTP/1.1\r\n"
            + "Host: 127.0.0.1:\(port)\r\n"
            + "Connection: close\r\n"
            + "\r\n"
        try writeAll(socket: socket, text: firstRequest + secondRequest)
        let waitDeadline = ContinuousClock.now + .seconds(2)
        while await !backend.isWaiting, ContinuousClock.now < waitDeadline {
            try await Task.sleep(for: .milliseconds(1))
        }
        #expect(await backend.isWaiting)

        var response = try readAvailable(socket: socket, timeoutMilliseconds: 200)
        #expect(response.contains("text/event-stream"))
        #expect(response.components(separatedBy: "HTTP/1.1 200").count - 1 == 1)
        #expect(!response.contains(#""status":"ok""#))

        await backend.release()
        response += try readUntil(
            socket: socket,
            timeoutMilliseconds: 2_000,
            condition: { $0.contains(#""status":"ok""#) })
        #expect(response.components(separatedBy: "HTTP/1.1 200").count - 1 == 2)
        let done = try #require(response.range(of: "data: [DONE]"))
        let health = try #require(response.range(of: #""status":"ok""#))
        #expect(done.lowerBound < health.lowerBound)
        #expect(await backend.generationCount == 1)

        Darwin.close(socket)
        try await server.shutdown()
    }

    @Test func shutdownAfterListenerClosesIsIdempotent() async throws {
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)

        try await channel.close().get()
        try await server.shutdown()
        try await server.shutdown()
    }

    @Test func shutdownCancelsActiveAndQueuedRequestsBeforeReturning() async throws {
        let backend = CancellableServerBackend()
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let firstSocket = try connectedSocket(port: port)
        let secondSocket = try connectedSocket(port: port)
        defer {
            Darwin.close(firstSocket)
            Darwin.close(secondSocket)
        }
        let body =
            #"{"model":"test-model","messages":[{"role":"user","content":"wait"}]}"#
        let request =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            + "Host: 127.0.0.1:\(port)\r\n"
            + "Content-Type: application/json\r\n"
            + "Content-Length: \(body.utf8.count)\r\n"
            + "Connection: keep-alive\r\n"
            + "\r\n"
            + body

        try writeAll(socket: firstSocket, text: request)
        let activeDeadline = ContinuousClock.now + .seconds(2)
        while await backend.startedCount != 1, ContinuousClock.now < activeDeadline {
            await Task.yield()
        }
        #expect(await backend.startedCount == 1)

        try writeAll(socket: secondSocket, text: request)
        let queuedDeadline = ContinuousClock.now + .seconds(2)
        while await server.queuedRequestCount != 1, ContinuousClock.now < queuedDeadline {
            await Task.yield()
        }
        #expect(await server.queuedRequestCount == 1)
        #expect(await server.acceptedConnectionCount == 2)

        try await server.shutdown()

        #expect(await backend.cancellationCount == 1)
        #expect(await backend.startedCount == 1)
        #expect(await server.queuedRequestCount == 0)
        #expect(await !server.hasActiveRequest)
        #expect(await server.acceptedConnectionCount == 0)
        try await server.shutdown()
    }
    @Test func imageRequestLargerThanLegacyOneMiBLimitStreamsToBackend() async throws {
        let server = TUFFHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend(),
            visionCapability: "ready")
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let encoded = Data(repeating: 0x5a, count: 900_000).base64EncodedString()
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data("""
        {"model":"test-model","messages":[{"role":"user","content":[
          {"type":"image_url","image_url":{"url":"data:image/png;base64,\(encoded)"}},
          {"type":"text","text":"describe"}
        ]}]}
        """.utf8)
        #expect(try #require(request.httpBody?.count) > 1_048_576)

        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        #expect(String(decoding: data, as: UTF8.self).contains(#""content":"hello""#))

        try await server.shutdown()
    }

    // MARK: Reasoning in API responses

    private func post(_ backend: any ServerInferenceBackend, stream: Bool) async throws -> Data {
        let server = TUFFHTTPServer(modelID: "test-model", queueLimit: 1, backend: backend)
        let channel = try await server.start(port: 0)
        defer { Task { try? await server.shutdown() } }
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data("""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":\(stream),"stream_options":{"include_usage":true}}
        """.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        return data
    }

    @Test func aNonStreamingResponseCarriesReasoningApart() async throws {
        let data = try await post(ReasoningServerBackend(reasoning: "Thinking about it."), stream: false)
        let object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let message = try #require((object["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])
        #expect(message["content"] as? String == "Answer.")
        #expect(message["reasoning_content"] as? String == "Thinking about it.")
        let usage = try #require(object["usage"] as? [String: Any])
        let details = try #require(usage["completion_tokens_details"] as? [String: Any])
        #expect(details["reasoning_tokens"] as? Int == 6)
    }

    @Test func aStreamSendsReasoningDeltasBeforeTheAnswer() async throws {
        let text = String(decoding: try await post(
            ReasoningServerBackend(reasoning: "Thinking about it."), stream: true), as: UTF8.self)
        let reasoning = try #require(text.range(of: #""reasoning_content":"Thinking about ""#))
        let answer = try #require(text.range(of: #""content":"Answer.""#))
        #expect(reasoning.lowerBound < answer.lowerBound)
        #expect(text.contains(#""reasoning_tokens":6"#))
        #expect(!text.contains(#""content":"Thinking"#))
    }

    @Test func aToolCallAfterReasoningKeepsItsArgumentsSeparate() async throws {
        let call = ParsedToolCall(id: "call_1", name: "read",
                                  arguments: .object(["path": .string("a.txt")]),
                                  argumentsJSON: #"{"path":"a.txt"}"#)
        let text = String(decoding: try await post(
            ReasoningServerBackend(reasoning: "Thinking about it.", calls: [call]), stream: true),
            as: UTF8.self)
        #expect(text.contains(#""reasoning_content":"it.""#))
        #expect(text.contains(#""finish_reason":"tool_calls""#))
        for line in text.split(separator: "\n") where line.contains("reasoning_content") {
            #expect(!line.contains("a.txt"))
        }
    }

    @Test func withoutReasoningTheResponseIsUnchanged() async throws {
        let data = try await post(ReasoningServerBackend(reasoning: ""), stream: false)
        let object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let message = try #require((object["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])
        #expect(message["reasoning_content"] == nil)
        let usage = try #require(object["usage"] as? [String: Any])
        #expect(usage["completion_tokens_details"] == nil)
    }
}

enum RawSocketError: Error {
    case systemCall(String, Int32)
    case timeout
}

func connectedSocket(port: Int, host: String = "127.0.0.1") throws -> Int32 {
    let descriptor = Darwin.socket(AF_INET, SOCK_STREAM, 0)
    guard descriptor >= 0 else {
        throw RawSocketError.systemCall("socket", errno)
    }
    var address = sockaddr_in()
    address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    address.sin_family = sa_family_t(AF_INET)
    address.sin_port = in_port_t(port).bigEndian
    address.sin_addr = in_addr(s_addr: inet_addr(host))
    let result = withUnsafePointer(to: &address) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            Darwin.connect(descriptor, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
        }
    }
    guard result == 0 else {
        let code = errno
        Darwin.close(descriptor)
        throw RawSocketError.systemCall("connect", code)
    }
    return descriptor
}

func writeAll(socket: Int32, text: String) throws {
    let bytes = Array(text.utf8)
    var written = 0
    while written < bytes.count {
        let count = bytes.withUnsafeBytes {
            Darwin.send(socket, $0.baseAddress!.advanced(by: written),
                        bytes.count - written, 0)
        }
        guard count > 0 else {
            throw RawSocketError.systemCall("send", errno)
        }
        written += count
    }
}

func httpRequest(port: Int, path: String = "/v1/chat/completions", body: String,
                 connection: String) -> String {
    "POST \(path) HTTP/1.1\r\n"
        + "Host: 127.0.0.1:\(port)\r\n"
        + "Content-Type: application/json\r\n"
        + "Content-Length: \(body.utf8.count)\r\n"
        + "Connection: \(connection)\r\n"
        + "\r\n"
        + body
}

private func abortSocket(_ socket: Int32) {
    var option = linger(l_onoff: 1, l_linger: 0)
    withUnsafePointer(to: &option) {
        _ = Darwin.setsockopt(socket, SOL_SOCKET, SO_LINGER, $0,
                              socklen_t(MemoryLayout<linger>.size))
    }
    Darwin.close(socket)
}

func readAvailable(socket: Int32, timeoutMilliseconds: Int32) throws -> String {
    var result: [UInt8] = []
    var descriptor = pollfd(fd: socket, events: Int16(POLLIN), revents: 0)
    while Darwin.poll(&descriptor, 1, timeoutMilliseconds) > 0 {
        var buffer = [UInt8](repeating: 0, count: 4_096)
        let count = Darwin.recv(socket, &buffer, buffer.count, 0)
        guard count >= 0 else {
            throw RawSocketError.systemCall("recv", errno)
        }
        if count == 0 { break }
        result.append(contentsOf: buffer.prefix(count))
        descriptor.revents = 0
    }
    return String(decoding: result, as: UTF8.self)
}

func readUntil(
    socket: Int32,
    timeoutMilliseconds: Int32,
    condition: (String) -> Bool
) throws -> String {
    let deadline = Date().addingTimeInterval(Double(timeoutMilliseconds) / 1_000)
    var result = ""
    while Date() < deadline {
        result += try readAvailable(socket: socket, timeoutMilliseconds: 50)
        if condition(result) { return result }
    }
    throw RawSocketError.timeout
}
