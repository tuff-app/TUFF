import Foundation
import Testing
import TUFFInferenceTypes
@testable import TUFFAppCore

@Suite struct RemoteProviderEndpointTests {
    @Test func acceptsHTTPSAnywhereAndHTTPOnlyOnThisMacOrTheLocalNetwork() throws {
        for good in ["https://api.openai.com/v1", "https://openrouter.ai/api/v1/", "HTTPS://Example.com:8443/x",
                     "http://localhost:11434/v1", "http://127.0.0.1:1234/v1", "http://[::1]:1234",
                     "http://192.168.1.20:11434/v1", "http://10.0.0.2", "http://172.20.1.1",
                     "https://studio.local:1234/v1", "http://100.100.1.1", "http://[fd00::1]:8000",
                     "http://[fe80::1]"] {
            #expect((try? RemoteProviderEndpoint.validatedBaseURL(good)) != nil, "\(good)")
        }
        #expect(try RemoteProviderEndpoint.validatedBaseURL(" https://openrouter.ai/api/v1/ ").absoluteString
                == "https://openrouter.ai/api/v1")
        let cases: [(String, RemoteProviderEndpointError)] = [
            ("", .empty),
            ("http://api.openai.com/v1", .plainHTTPOffLocalNetwork),
            ("http://8.8.8.8", .plainHTTPOffLocalNetwork),
            ("http://172.32.0.1", .plainHTTPOffLocalNetwork),
            ("http://localhost.evil.com", .plainHTTPOffLocalNetwork),
            ("http://studio", .plainHTTPOffLocalNetwork),
            // A .local name can resolve to any address.
            ("http://studio.local:1234/v1", .plainHTTPOffLocalNetwork),
            ("http://[2001:db8::1]", .plainHTTPOffLocalNetwork),
            ("file:///etc/passwd", .unsupportedScheme),
            ("ftp://example.com", .unsupportedScheme),
            ("javascript:alert(1)", .unsupportedScheme),
            ("data:text/plain,hi", .unsupportedScheme),
            ("https://user:pass@example.com", .credentialsInURL),
            ("https://example.com/v1?key=1", .queryOrFragment),
            ("https://example.com/v1#x", .queryOrFragment),
            ("api.openai.com/v1", .unsupportedScheme),
            ("https://exa mple.com", .unparseable),
        ]
        for (text, expected) in cases {
            #expect(throws: expected, "\(text)") { try RemoteProviderEndpoint.validatedBaseURL(text) }
        }
    }

    @Test func loopbackIsTheOnlyOnThisMacHost() {
        #expect(RemoteProvider(id: "a", name: "A", kind: .openAICompatible, baseURL: "http://localhost:1/v1").isOnThisMac)
        #expect(!RemoteProvider(id: "a", name: "A", kind: .openAICompatible, baseURL: "http://192.168.0.2/v1").isOnThisMac)
        #expect(!RemoteProvider(id: "a", name: "A", kind: .anthropic, baseURL: "https://api.anthropic.com").isOnThisMac)
    }

    @Test func keyAccountsNameTheOrigin() {
        let provider = RemoteProvider(id: "openai", name: "OpenAI", kind: .openAICompatible,
                                      baseURL: "https://api.openai.com/v1")
        #expect(provider.keyAccount == "openai@https://api.openai.com")
        var moved = provider
        moved.baseURL = "https://proxy.example.com/v1"
        #expect(moved.keyAccount == "openai@https://proxy.example.com")
        moved.baseURL = "http://evil.example.com/v1"
        #expect(moved.keyAccount == nil)
        let local = RemoteProvider(id: "ollama", name: "Ollama", kind: .openAICompatible, baseURL: "http://[::1]:11434/v1")
        #expect(local.keyAccount == "ollama@http://[::1]:11434")
    }

    @Test func modelIDsRoundTripAndRejectJunk() {
        let id = RemoteModelID(providerID: "openrouter", modelID: "openai/gpt-5:free")
        #expect(id.rawValue == "provider:openrouter/openai/gpt-5:free")
        #expect(RemoteModelID(id.rawValue) == id)
        for bad in ["gemma", "provider:", "provider:x", "provider:Bad/m", "provider:x/", "provider:x/a b", "apple.on-device"] {
            #expect(RemoteModelID(bad) == nil, "\(bad)")
        }
        #expect(RemoteProvider.makeID(name: "My OpenAI!", existing: ["my-openai"]) == "my-openai-2")
        #expect(RemoteProvider.makeID(name: "日本", existing: []) == "provider")
    }
}

@Suite struct RemoteProviderClientTests {
    private let openAI = RemoteProvider(id: "openai", name: "OpenAI", kind: .openAICompatible,
                                        baseURL: "https://api.example.com/v1", models: ["gpt-x"])
    private let claude = RemoteProvider(id: "claude", name: "Anthropic", kind: .anthropic,
                                        baseURL: "https://api.anthropic.com", models: ["claude-x"])
    private let hello = RemoteChatRequest(messages: [RemoteMessage(role: .user, text: "Hi")])

    @Test func streamsFromTheConfiguredHostWithTheKey() async throws {
        let transport = RecordingRemoteTransport([.sse([
            #"{"choices":[{"delta":{"content":"Hello"},"finish_reason":"stop"}]}"#, "[DONE]"])])
        let client = RemoteProviderClient(provider: openAI, key: " sk-test-key ", transport: transport)
        let events = try await collect(client.stream(hello, model: "gpt-x"))
        #expect(events == [.text("Hello"), .finished(RemoteCompletion(stopReason: .endOfTurn))])
        let request = try #require(transport.requests.withLock { $0.first })
        #expect(request.url?.absoluteString == "https://api.example.com/v1/chat/completions")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer sk-test-key")
        #expect(try jsonObject(request.httpBody)["model"] as? String == "gpt-x")
    }

    @Test func aProviderOnThisMacNeedsNoKey() async throws {
        let local = RemoteProvider(id: "ollama", name: "Ollama", kind: .openAICompatible,
                                   baseURL: "http://localhost:11434/v1")
        let transport = RecordingRemoteTransport([.sse([#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#])])
        _ = try await collect(RemoteProviderClient(provider: local, key: nil, transport: transport)
            .stream(hello, model: "llama3.2"))
        #expect(transport.requests.withLock { $0.first?.value(forHTTPHeaderField: "Authorization") } == nil)
    }

    @Test func anthropicWithoutAKeyIsRefusedBeforeAnyRequest() async {
        let transport = RecordingRemoteTransport()
        let client = RemoteProviderClient(provider: claude, key: nil, transport: transport)
        await #expect(throws: RemoteProviderError.missingKey(provider: "Anthropic")) {
            _ = try await collect(client.stream(hello, model: "claude-x"))
        }
        await #expect(throws: RemoteProviderError.missingKey(provider: "Anthropic")) {
            _ = try await client.listModels()
        }
        #expect(transport.requestCount == 0)
    }

    @Test func aHandEditedPlainHTTPHostIsNeverSentTheKey() async {
        var edited = openAI
        edited.baseURL = "http://attacker.example.com/v1"
        let transport = RecordingRemoteTransport()
        let client = RemoteProviderClient(provider: edited, key: "sk-test-key", transport: transport)
        await #expect(throws: RemoteProviderError.endpoint(.plainHTTPOffLocalNetwork)) {
            _ = try await collect(client.stream(hello, model: "gpt-x"))
        }
        #expect(transport.requestCount == 0)
    }

    @Test func httpErrorsCarryTheProvidersReasonWithoutTheKey() async {
        let reply = RecordingRemoteTransport.Reply(
            status: 429, headers: ["retry-after": "7"],
            chunks: [Data(#"{"error":{"message":"Slow down, sk-test-key-1234"}}"#.utf8)])
        let client = RemoteProviderClient(provider: openAI, key: "sk-test-key-1234",
                                          transport: RecordingRemoteTransport([reply]))
        do {
            _ = try await collect(client.stream(hello, model: "gpt-x"))
            Issue.record("expected an error")
        } catch let error as RemoteProviderError {
            #expect(error == .http(provider: "OpenAI", status: 429, message: "Slow down, [key]", retryAfter: "7"))
            #expect(!error.userMessage.contains("sk-test-key"))
            #expect(error.userMessage.contains("Try again in 7 seconds"))
        } catch {
            Issue.record("unexpected \(error)")
        }
    }

    @Test func streamErrorTextIsShortenedAndRedacted() async {
        let long = String(repeating: "x", count: 500)
        let transport = RecordingRemoteTransport([.sse([#"{"error":{"message":"bad sk-test-key-1234 "#
                                                        + long + #""}}"#])])
        let client = RemoteProviderClient(provider: openAI, key: "sk-test-key-1234", transport: transport)
        do {
            _ = try await collect(client.stream(hello, model: "gpt-x"))
            Issue.record("expected an error")
        } catch let RemoteProviderError.streamError(_, message) {
            #expect(message.hasPrefix("bad [key] x"))
            #expect(message.count <= 301)
        } catch {
            Issue.record("unexpected \(error)")
        }
    }

    @Test func aStalledStreamIsStopped() async {
        var reply = RecordingRemoteTransport.sse([#"{"choices":[{"delta":{"content":"late"}}]}"#])
        reply.delay = .seconds(30)
        let client = RemoteProviderClient(provider: openAI, key: "k", transport: RecordingRemoteTransport([reply]),
                                          stallTimeout: .milliseconds(200))
        let started = ContinuousClock.now
        await #expect(throws: RemoteProviderError.stalled(provider: "OpenAI", seconds: 0)) {
            _ = try await collect(client.stream(hello, model: "gpt-x"))
        }
        #expect(started.duration(to: .now) < .seconds(10))
    }

    @Test func anOversizedResponseIsStopped() async {
        let chunk = Data(repeating: 0x3A, count: 1 << 20)  // comment lines
        var chunks = [Data](repeating: chunk + Data([0x0A]), count: RemoteProviderClient.maximumStreamBytes >> 20)
        chunks.append(chunk)
        let client = RemoteProviderClient(provider: openAI, key: "k",
                                          transport: RecordingRemoteTransport([.init(chunks: chunks)]))
        await #expect(throws: RemoteProviderError.responseTooLarge) {
            _ = try await collect(client.stream(hello, model: "gpt-x"))
        }
    }

    @Test func listsModelsAndDropsDuplicates() async throws {
        let transport = RecordingRemoteTransport([.init(chunks: [Data(
            #"{"data":[{"id":"claude-x","display_name":"X"},{"id":"claude-x"}]}"#.utf8)])])
        let models = try await RemoteProviderClient(provider: claude, key: "k", transport: transport).listModels()
        #expect(models == [RemoteProviderModel(id: "claude-x", displayName: "X")])
        #expect(transport.requests.withLock { $0.first?.url?.host } == "api.anthropic.com")
    }

    @Test func anthropicToolLoopSendsBackItsSignedThinking() async throws {
        let first = RecordingRemoteTransport.Reply(chunks: [
            #"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            #"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}"#,
            #"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}"#,
            #"{"type":"content_block_stop","index":0}"#,
            #"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"t","input":{}}}"#,
            #"{"type":"content_block_stop","index":1}"#,
            #"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#,
            #"{"type":"message_stop"}"#,
        ].map { Data(("data: " + $0 + "\n\n").utf8) })
        let second = RecordingRemoteTransport.sse([#"{"type":"message_delta","delta":{"stop_reason":"end_turn"}}"#,
                                                   #"{"type":"message_stop"}"#])
        let transport = RecordingRemoteTransport([first, second])
        let client = RemoteProviderClient(provider: claude, key: "k", transport: transport)
        let request = RemoteChatRequest(messages: [RemoteMessage(role: .user, text: "Go")], reasoning: .on)
        let events = try await collect(client.stream(request, model: "claude-x"))
        let call = try #require(events.compactMap { if case .toolCall(let c) = $0 { c } else { nil } }.first)
        var next = request
        next.messages += [RemoteMessage(role: .assistant, text: "", toolCalls: [call]),
                          RemoteMessage(role: .tool, text: "done", toolCallID: call.id)]
        _ = try await collect(client.stream(next, model: "claude-x"))
        let body = try jsonObject(transport.requests.withLock { $0[1].httpBody })
        let assistant = try #require((body["messages"] as? [[String: Any]])?[1]["content"] as? [[String: Any]])
        #expect(assistant.first?["type"] as? String == "thinking")
        #expect(assistant.first?["signature"] as? String == "sig")
        #expect((body["thinking"] as? [String: Any])?["type"] as? String == "adaptive")
    }
}

@Suite struct RemoteChatRequestTests {
    @Test func appRequestCarriesHistoryToolRoundsAndImages() throws {
        let call = AppToolCall(id: "c1", name: "web_search", arguments: .object(["query": .string("x")]))
        let result = AppToolResult(callID: "c1", name: "web_search", status: .succeeded, modelText: "found",
                                   summary: "found")
        let round = AppToolRound(thinking: "why", calls: [call], results: [result])
        let image = AppImageAttachment(id: UUID(), fileURL: URL(fileURLWithPath: "/tmp/image.png"),
                                       displayName: "image.png", encodedBytes: 4,
                                       sha256: String(repeating: "a", count: 64))
        let request = AppGenerationRequest(
            modelDirectory: URL(fileURLWithPath: "/"), prompt: "Now", systemPrompt: "Sys",
            history: [AppChatTurn(prompt: "Before", response: "Earlier answer")],
            imageAttachments: [image], tools: [], currentRounds: [round])
        let remote = try RemoteChatRequest(app: request, maxTokens: nil, reasoning: .providerDefault) { _ in
            RemoteImage(data: Data([0x89, 0x50, 0x4E, 0x47]), mediaType: "image/png")
        }
        let roles: [RemoteMessage.Role] = remote.messages.map(\.role)
        #expect(roles == [.system, .user, .assistant, .user, .assistant, .tool])
        #expect(remote.messages[3].images.count == 1)
        #expect(remote.messages[4].toolCalls.map { $0.id } == ["c1"])
        #expect(remote.messages[5].text == "found")
        #expect(remote.temperature == nil && remote.topP == nil && remote.topK == nil)

        var continued = request
        continued.assistantPrefix = "Partial"
        #expect(throws: RemoteProviderError.self) {
            try RemoteChatRequest(app: continued, maxTokens: nil, reasoning: .providerDefault) { _ in
                RemoteImage(data: Data(), mediaType: "image/png")
            }
        }
    }

    @Test func imagesAreSniffedOrConvertedAndUnreadableOnesFail() throws {
        #expect(try RemoteImage.make(Data([0xFF, 0xD8, 0xFF, 0xE0])).mediaType == "image/jpeg")
        #expect(throws: RemoteProviderError.self) { try RemoteImage.make(Data("not an image".utf8)) }
        #expect(throws: RemoteProviderError.self) {
            try RemoteImage.load(URL(fileURLWithPath: "/nonexistent-\(UUID().uuidString).png"))
        }
    }
}
