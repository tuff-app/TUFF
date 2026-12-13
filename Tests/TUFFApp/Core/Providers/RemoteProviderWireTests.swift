import Foundation
import Testing
import TUFFInferenceTypes
@testable import TUFFAppCore

@Suite struct ServerSentEventParserTests {
    @Test func eventsSplitAcrossChunksAndCharacters() throws {
        var parser = ServerSentEventParser()
        let text = "event: delta\ndata: {\"t\":\"é\"}\n\n: keep-alive\n\ndata: a\ndata: b\n\n"
        let bytes = Array(text.utf8)
        var events: [ServerSentEvent] = []
        // One byte at a time splits the two-byte é and every line.
        for byte in bytes { events += try parser.feed([byte]) }
        events += parser.finish()
        #expect(events == [ServerSentEvent(event: "delta", data: "{\"t\":\"é\"}"),
                           ServerSentEvent(data: "a\nb")])
    }

    @Test func carriageReturnsAndAMissingFinalBlankLine() throws {
        var parser = ServerSentEventParser()
        var events = try parser.feed(Array("data: one\r\n\r\ndata:two\r\rdata: three".utf8))
        events += parser.finish()
        #expect(events.map(\.data) == ["one", "two", "three"])
        #expect(events.allSatisfy { $0.event == nil })
    }

    @Test func ignoresIDRetryAndUnknownFields() throws {
        var parser = ServerSentEventParser()
        let events = try parser.feed(Array("id: 4\nretry: 10\nfoo: bar\ndata: x\n\n".utf8))
        #expect(events == [ServerSentEvent(data: "x")])
    }

    @Test func refusesAnEndlessLine() {
        var parser = ServerSentEventParser()
        let chunk = [UInt8](repeating: 0x61, count: ServerSentEventParser.maximumLineBytes + 1)
        #expect(throws: RemoteProviderError.self) { try parser.feed(chunk) }
    }
}

@Suite struct OpenAICompatibleWireTests {
    private let png = RemoteImage(data: Data([0x89, 0x50, 0x4E, 0x47, 1, 2]), mediaType: "image/png")

    @Test func bodyEncodesMessagesImagesToolsAndResults() throws {
        let call = InferenceToolCall(id: "call_1", name: "web_search", arguments: .object(["query": .string("swift")]))
        let request = RemoteChatRequest(
            messages: [
                RemoteMessage(role: .system, text: "Be brief"),
                RemoteMessage(role: .user, text: "Look", images: [png]),
                RemoteMessage(role: .assistant, text: "", thinking: "hmm", toolCalls: [call]),
                RemoteMessage(role: .tool, text: "result", toolCallID: "call_1", toolName: "web_search"),
            ],
            tools: [InferenceFunctionDefinition(name: "web_search", description: "Search",
                                                parameters: .object(["type": .string("object")]))],
            maxTokens: 100, temperature: 0.7, reasoning: .effort("low"))
        let body = try jsonObject(OpenAICompatibleWire.body(request, model: "gpt-x",
                                                            maxTokensField: "max_completion_tokens"))
        #expect(body["model"] as? String == "gpt-x")
        #expect(body["stream"] as? Bool == true)
        #expect(body["max_completion_tokens"] as? Int == 100)
        #expect(body["max_tokens"] == nil)
        #expect((body["temperature"] as? NSNumber)?.doubleValue == 0.7)
        #expect(body["reasoning_effort"] as? String == "low")
        #expect(body["top_p"] == nil && body["seed"] == nil)
        let messages = try #require(body["messages"] as? [[String: Any]])
        #expect(messages.map { $0["role"] as? String } == ["system", "user", "assistant", "tool"])
        let parts = try #require(messages[1]["content"] as? [[String: Any]])
        #expect(parts.first?["text"] as? String == "Look")
        let url = try #require((parts.last?["image_url"] as? [String: Any])?["url"] as? String)
        #expect(url.hasPrefix("data:image/png;base64,"))
        #expect(messages[2]["content"] is NSNull)
        #expect(messages[2]["reasoning_content"] == nil)
        let calls = try #require(messages[2]["tool_calls"] as? [[String: Any]])
        let function = try #require(calls.first?["function"] as? [String: Any])
        #expect(function["arguments"] as? String == #"{"query":"swift"}"#)
        #expect(messages[3]["tool_call_id"] as? String == "call_1")
        let tools = try #require(body["tools"] as? [[String: Any]])
        #expect((tools.first?["function"] as? [String: Any])?["name"] as? String == "web_search")
    }

    @Test func providerDefaultsAreNotInvented() throws {
        let body = try jsonObject(OpenAICompatibleWire.body(
            RemoteChatRequest(messages: [RemoteMessage(role: .user, text: "Hi")]), model: "m"))
        for field in ["max_tokens", "temperature", "top_p", "top_k", "seed", "stop", "reasoning_effort", "tools"] {
            #expect(body[field] == nil, "\(field) should not be sent")
        }
        #expect(OpenAICompatibleWire.maxTokensField(for: URL(string: "https://api.openai.com/v1")!)
                == "max_completion_tokens")
        #expect(OpenAICompatibleWire.maxTokensField(for: URL(string: "http://localhost:11434/v1")!) == "max_tokens")
    }

    @Test func streamTextReasoningAndUsage() throws {
        var decoder = OpenAICompatibleWire.StreamDecoder(provider: "Test")
        var events: [RemoteStreamEvent] = []
        for data in [
            #"{"choices":[{"delta":{"role":"assistant","reasoning_content":"think"}}]}"#,
            #"{"choices":[{"delta":{"reasoning":" more"}}]}"#,
            #"{"choices":[{"delta":{"content":"Hel"}}]}"#,
            #"{"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}"#,
            #"{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}"#,
            "[DONE]",
        ] {
            events += try decoder.consume(ServerSentEvent(data: data))
        }
        #expect(events == [.reasoning("think"), .reasoning(" more"), .text("Hel"), .text("lo"),
                           .finished(RemoteCompletion(stopReason: .endOfTurn, inputTokens: 12, outputTokens: 3))])
        #expect(decoder.isFinished)
    }

    @Test func toolCallDeltasAreJoinedByIndex() throws {
        var decoder = OpenAICompatibleWire.StreamDecoder(provider: "Test")
        var events: [RemoteStreamEvent] = []
        for data in [
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"read_","arguments":""}}]}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b","function":{"name":"list_files","arguments":"{}"}}]}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"file","arguments":"{\"path\":"}}]}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a.txt\"}"}}]},"finish_reason":"tool_calls"}]}"#,
        ] {
            events += try decoder.consume(ServerSentEvent(data: data))
        }
        #expect(events == [.preparingToolCall])
        events += try decoder.finish()
        #expect(events == [
            .preparingToolCall,
            .toolCall(InferenceToolCall(id: "call_a", name: "read_file", arguments: .object(["path": .string("a.txt")]))),
            .toolCall(InferenceToolCall(id: "call_b", name: "list_files", arguments: .object([:]))),
            .finished(RemoteCompletion(stopReason: .toolCalls)),
        ])
    }

    @Test func badToolArgumentsAndErrorsAndCutOffs() throws {
        var bad = OpenAICompatibleWire.StreamDecoder(provider: "Test")
        _ = try bad.consume(ServerSentEvent(data:
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"x","arguments":"[1]"}}]}}]}"#))
        #expect(throws: RemoteProviderError.malformedToolCall("the arguments for x were not a JSON object")) {
            try bad.consume(ServerSentEvent(data: "[DONE]"))
        }

        var failing = OpenAICompatibleWire.StreamDecoder(provider: "Test")
        #expect(throws: RemoteProviderError.streamError(provider: "Test", message: "overloaded")) {
            try failing.consume(ServerSentEvent(data: #"{"error":{"message":"overloaded"}}"#))
        }

        var cut = OpenAICompatibleWire.StreamDecoder(provider: "Test")
        _ = try cut.consume(ServerSentEvent(data: #"{"choices":[{"delta":{"content":"Hi"}}]}"#))
        #expect(throws: RemoteProviderError.self) { try cut.finish() }

        var length = OpenAICompatibleWire.StreamDecoder(provider: "Test")
        _ = try length.consume(ServerSentEvent(data: #"{"choices":[{"delta":{},"finish_reason":"length"}]}"#))
        #expect(try length.finish() == [.finished(RemoteCompletion(stopReason: .maxTokens))])

        var notJSON = OpenAICompatibleWire.StreamDecoder(provider: "Test")
        #expect(throws: RemoteProviderError.self) { try notJSON.consume(ServerSentEvent(data: "{oops")) }
    }

    @Test func oversizedToolArgumentsAreRefused() throws {
        var decoder = OpenAICompatibleWire.StreamDecoder(provider: "Test")
        let big = String(repeating: "a", count: RemoteWire.maximumToolArgumentBytes + 1)
        let event = ServerSentEvent(data: #"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"x","arguments":""#
            + big + #""}}]}}]}"#)
        #expect(throws: RemoteProviderError.malformedToolCall("a tool call was too large")) {
            try decoder.consume(event)
        }
    }

    @Test func modelListsAndErrorBodies() throws {
        let models = try OpenAICompatibleWire.parseModels(Data(
            #"{"object":"list","data":[{"id":"gpt-x"},{"id":"bad id"},{"id":"llama3.2:3b","name":"Llama"}]}"#.utf8))
        #expect(models == [RemoteProviderModel(id: "gpt-x"), RemoteProviderModel(id: "llama3.2:3b", displayName: "Llama")])
        #expect(throws: RemoteProviderError.self) { try OpenAICompatibleWire.parseModels(Data("<html>".utf8)) }
        let key = "sk-secret-123456"
        let message = RemoteWire.errorMessage(Data(#"{"error":{"message":"Incorrect API key sk-secret-123456\n"}}"#.utf8),
                                              redacting: key)
        #expect(message == "Incorrect API key [key]")
        #expect(RemoteWire.errorMessage(Data("<html>bad</html>".utf8), redacting: nil) == nil)
        // A short key can't be replaced safely, so the text is dropped.
        #expect(RemoteWire.clean("Bad key: abc1, header Bearer abc1", redacting: "abc1") == nil)
        #expect(RemoteWire.clean("Rate limited", redacting: "abc1") == "Rate limited")
    }
}

@Suite struct AnthropicWireTests {
    @Test func bodyMergesTurnsAndCarriesImagesToolsAndSystem() throws {
        let image = RemoteImage(data: Data([0xFF, 0xD8, 0xFF, 0]), mediaType: "image/jpeg")
        let call = InferenceToolCall(id: "toolu_1", name: "web_search", arguments: .object(["query": .string("q")]))
        let thinking: JSONValue = .object(["type": .string("thinking"), "thinking": .string("plan"),
                                           "signature": .string("sig")])
        let request = RemoteChatRequest(
            messages: [
                RemoteMessage(role: .system, text: "Rule one"),
                RemoteMessage(role: .system, text: "Rule two"),
                RemoteMessage(role: .user, text: "Look", images: [image]),
                RemoteMessage(role: .assistant, text: "Searching", toolCalls: [call]),
                RemoteMessage(role: .tool, text: "", toolCallID: "toolu_1"),
            ],
            tools: [InferenceFunctionDefinition(name: "web_search", description: "",
                                                parameters: .object(["type": .string("object")]))],
            stop: ["END"], reasoning: .effort("high"))
        let body = try jsonObject(AnthropicWire.body(request, model: "claude-x") { ids in
            ids == ["toolu_1"] ? [thinking] : nil
        })
        #expect(body["system"] as? String == "Rule one\n\nRule two")
        #expect(body["max_tokens"] as? Int == AnthropicWire.defaultMaxTokens)
        #expect(body["stop_sequences"] as? [String] == ["END"])
        #expect(body["temperature"] == nil && body["top_p"] == nil && body["top_k"] == nil)
        let thinkingConfig = try #require(body["thinking"] as? [String: Any])
        #expect(thinkingConfig["type"] as? String == "adaptive")
        #expect(thinkingConfig["display"] as? String == "summarized")
        #expect((body["output_config"] as? [String: Any])?["effort"] as? String == "high")
        let messages = try #require(body["messages"] as? [[String: Any]])
        #expect(messages.map { $0["role"] as? String } == ["user", "assistant", "user"])
        let user = try #require(messages[0]["content"] as? [[String: Any]])
        #expect(user.map { $0["type"] as? String } == ["image", "text"])
        #expect((user[0]["source"] as? [String: Any])?["media_type"] as? String == "image/jpeg")
        let assistant = try #require(messages[1]["content"] as? [[String: Any]])
        #expect(assistant.map { $0["type"] as? String } == ["thinking", "text", "tool_use"])
        #expect(assistant[0]["signature"] as? String == "sig")
        let result = try #require((messages[2]["content"] as? [[String: Any]])?.first)
        #expect(result["type"] as? String == "tool_result")
        #expect(result["tool_use_id"] as? String == "toolu_1")
        #expect(result["content"] as? String == "(no output)")
        let tool = try #require((body["tools"] as? [[String: Any]])?.first)
        #expect(tool["input_schema"] != nil && tool["description"] == nil)
    }

    @Test func thinkingIsNotRequestedWhenATurnLostItsSignedThinking() throws {
        let call = InferenceToolCall(id: "toolu_1", name: "x", arguments: .object([:]))
        let request = RemoteChatRequest(
            messages: [RemoteMessage(role: .user, text: "Hi"),
                       RemoteMessage(role: .assistant, text: "", toolCalls: [call]),
                       RemoteMessage(role: .tool, text: "ok", toolCallID: "toolu_1")],
            reasoning: .on)
        let body = try jsonObject(AnthropicWire.body(request, model: "claude-x"))
        #expect(body["thinking"] == nil)
        let off = try jsonObject(AnthropicWire.body(
            RemoteChatRequest(messages: [RemoteMessage(role: .user, text: "Hi")], reasoning: .off), model: "m"))
        #expect(off["thinking"] == nil)
    }

    @Test func requestsUseTheConfiguredHostAndVersion() throws {
        let base = try RemoteProviderEndpoint.validatedBaseURL("https://api.anthropic.com/v1/")
        let request = AnthropicWire.messagesRequest(base: base, key: "k", body: Data())
        #expect(request.url?.absoluteString == "https://api.anthropic.com/v1/messages")
        #expect(request.value(forHTTPHeaderField: "x-api-key") == "k")
        #expect(request.value(forHTTPHeaderField: "anthropic-version") == AnthropicWire.version)
        #expect(request.value(forHTTPHeaderField: "Authorization") == nil)
        let models = AnthropicWire.modelsRequest(base: base, key: nil)
        #expect(models.url?.absoluteString == "https://api.anthropic.com/v1/models?limit=1000")
        #expect(models.value(forHTTPHeaderField: "x-api-key") == nil)
    }

    @Test func streamThinkingTextAndToolUse() throws {
        var decoder = AnthropicWire.StreamDecoder(provider: "Claude")
        var events: [RemoteStreamEvent] = []
        for (name, data) in [
            ("message_start", #"{"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":5,"output_tokens":1}}}"#),
            ("content_block_start", #"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#),
            ("content_block_delta", #"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me"}}"#),
            ("content_block_delta", #"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"abc"}}"#),
            ("content_block_stop", #"{"type":"content_block_stop","index":0}"#),
            ("ping", #"{"type":"ping"}"#),
            ("content_block_start", #"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#),
            ("content_block_delta", #"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hi"}}"#),
            ("content_block_stop", #"{"type":"content_block_stop","index":1}"#),
            ("content_block_start", #"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_9","name":"read_file","input":{}}}"#),
            ("content_block_delta", #"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\": "}}"#),
            ("content_block_delta", #"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"a\"}"}}"#),
            ("content_block_stop", #"{"type":"content_block_stop","index":2}"#),
            ("message_delta", #"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":42}}"#),
            ("message_stop", #"{"type":"message_stop"}"#),
        ] {
            events += try decoder.consume(ServerSentEvent(event: name, data: data))
        }
        #expect(events == [
            .reasoning("Let me"), .text("Hi"),
            .preparingToolCall,
            .toolCall(InferenceToolCall(id: "toolu_9", name: "read_file", arguments: .object(["path": .string("a")]))),
            .finished(RemoteCompletion(stopReason: .toolCalls, inputTokens: 15, outputTokens: 42)),
        ])
        #expect(decoder.toolCallIDs == ["toolu_9"])
        #expect(decoder.thinkingBlocks == [.object(["type": .string("thinking"), "thinking": .string("Let me"),
                                                   "signature": .string("abc")])])
    }

    @Test func streamErrorsStopReasonsAndCutOffs() throws {
        var failing = AnthropicWire.StreamDecoder(provider: "Claude")
        #expect(throws: RemoteProviderError.streamError(provider: "Claude", message: "Overloaded")) {
            try failing.consume(ServerSentEvent(event: "error",
                data: #"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#))
        }
        for (reason, stop) in [("end_turn", RemoteCompletion.StopReason.endOfTurn), ("max_tokens", .maxTokens),
                               ("stop_sequence", .stopSequence), ("refusal", .refusal)] {
            var decoder = AnthropicWire.StreamDecoder(provider: "Claude")
            _ = try decoder.consume(ServerSentEvent(data: #"{"type":"message_delta","delta":{"stop_reason":""#
                + reason + #""}}"#))
            #expect(try decoder.finish() == [.finished(RemoteCompletion(stopReason: stop))])
        }
        var cut = AnthropicWire.StreamDecoder(provider: "Claude")
        _ = try cut.consume(ServerSentEvent(data: #"{"type":"message_start","message":{}}"#))
        #expect(throws: RemoteProviderError.self) { try cut.finish() }
        var badInput = AnthropicWire.StreamDecoder(provider: "Claude")
        _ = try badInput.consume(ServerSentEvent(data:
            #"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"x","input":{}}}"#))
        _ = try badInput.consume(ServerSentEvent(data:
            #"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"a\":"}}"#))
        #expect(throws: RemoteProviderError.self) {
            try badInput.consume(ServerSentEvent(data: #"{"type":"content_block_stop","index":0}"#))
        }
    }

    @Test func modelList() throws {
        let models = try AnthropicWire.parseModels(Data(
            #"{"data":[{"id":"claude-opus-5-5","display_name":"Claude Opus 5.5","type":"model"}],"has_more":false}"#.utf8))
        #expect(models == [RemoteProviderModel(id: "claude-opus-5-5", displayName: "Claude Opus 5.5")])
    }
}
