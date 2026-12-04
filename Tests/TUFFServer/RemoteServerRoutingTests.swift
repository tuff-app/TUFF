import Foundation
import Synchronization
import Testing
import TUFFAppCore
import TUFFInferenceTypes
@testable import TUFFServerCore

/// Answers provider requests from a script and records them. No test here
/// reaches the network.
private final class ScriptedProviderTransport: RemoteHTTPTransport, Sendable {
    let requests = Mutex<[URLRequest]>([])
    private let replies: Mutex<[[String]]>

    init(_ replies: [[String]] = []) { self.replies = Mutex(replies) }

    var count: Int { requests.withLock { $0.count } }

    func send(_ request: URLRequest, maximumBytes: Int) async throws -> (RemoteHTTPResponse, Data) {
        requests.withLock { $0.append(request) }
        return (RemoteHTTPResponse(status: 500, headers: [:]), Data())
    }

    func stream(_ request: URLRequest) async throws -> (RemoteHTTPResponse, AsyncThrowingStream<Data, Error>) {
        requests.withLock { $0.append(request) }
        let events = replies.withLock { $0.isEmpty ? [] : $0.removeFirst() }
        return (RemoteHTTPResponse(status: 200, headers: [:]), AsyncThrowingStream { continuation in
            for event in events { continuation.yield(Data(("data: " + event + "\n\n").utf8)) }
            continuation.finish()
        })
    }
}

@Suite(.serialized) struct RemoteServerRoutingTests {
    private static let served = RemoteProvider(
        id: "router", name: "Router", kind: .openAICompatible, baseURL: "https://openrouter.ai/api/v1",
        models: ["vendor/model-x"], servesBackgroundAPI: true)
    private static let appOnly = RemoteProvider(
        id: "private", name: "Private", kind: .openAICompatible, baseURL: "https://api.openai.com/v1",
        models: ["gpt-x"])

    private struct Fixture {
        let root: URL
        let transport: ScriptedProviderTransport
        let provider: HostRoutedModelProvider
    }

    private func fixture(_ providers: [RemoteProvider], keys: [String: String] = [:],
                         replies: [[String]] = []) throws -> Fixture {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("tuff-remote-\(UUID().uuidString)")
        let keyFile = RemoteProviderServerKeys.fileURL(applicationSupport: root)
        try RemoteProviderServerKeys.write(keys, to: keyFile)
        let transport = ScriptedProviderTransport(replies)
        let link = HostServingLink(launching: { throw CocoaError(.fileNoSuchFile) },
                                   existing: { throw CocoaError(.fileNoSuchFile) })
        let provider = HostRoutedModelProvider(
            installed: .init(modelsRoot: URL(fileURLWithPath: "/nonexistent-tuff-test-models")),
            settings: .init(url: nil, fallback: .init()), link: link,
            appleAvailability: { .intelligenceDisabled },
            remote: RemoteServerProviders(
                settings: RemoteProviderSettingsSource(url: nil, fallback: .init(providers: providers)),
                keys: RemoteProviderServerKeySource(url: keyFile), transport: transport))
        return Fixture(root: root, transport: transport, provider: provider)
    }

    private func chat(_ port: Int, model: String, extra: String = "",
                      headers: [String: String] = [:]) async throws -> (Int, String) {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        for (name, value) in headers { request.setValue(value, forHTTPHeaderField: name) }
        request.httpBody = Data(#"{"model":"\#(model)","messages":[{"role":"user","content":"hi"}]\#(extra)}"#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        return ((response as? HTTPURLResponse)?.statusCode ?? 0, String(decoding: data, as: UTF8.self))
    }

    @Test func noProviderMeansNoRemoteModelsAndNoNetwork() async throws {
        let setup = try fixture([])
        defer { try? FileManager.default.removeItem(at: setup.root) }
        #expect(setup.provider.modelList().data.isEmpty)
        #expect(setup.provider.parserVisionCapability == "missing")
        #expect(throws: ServerRequestError.unknownModel) { try setup.provider.route("provider:router/vendor/model-x") }
        #expect(setup.transport.count == 0)
        await setup.provider.shutdown()
    }

    @Test func onlyProvidersAllowedHereAreListedAndRouted() async throws {
        let setup = try fixture([Self.served, Self.appOnly])
        defer { try? FileManager.default.removeItem(at: setup.root) }
        #expect(setup.provider.modelList().data.map(\.id) == ["provider:router/vendor/model-x"])
        #expect(setup.provider.modelList().data.first?.ownedBy == "Router")
        let route = try setup.provider.route("provider:router/vendor/model-x")
        #expect(route.id == "provider:router/vendor/model-x")
        #expect(route.visionCapability == "ready")
        #expect(throws: ServerRequestError.unknownModel) { try setup.provider.route("provider:private/gpt-x") }
        #expect(throws: ServerRequestError.unknownModel) { try setup.provider.route("provider:router/other") }
        #expect(setup.transport.count == 0)
        await setup.provider.shutdown()
    }

    @Test func aRemoteRequestIsForwardedAndStreamedBack() async throws {
        let account = try #require(Self.served.keyAccount)
        let setup = try fixture([Self.served], keys: [account: "sk-router"], replies: [[
            #"{"choices":[{"delta":{"reasoning_content":"think"}}]}"#,
            #"{"choices":[{"delta":{"content":"forwarded"}}]}"#,
            #"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2}}"#,
            "[DONE]"]])
        defer { try? FileManager.default.removeItem(at: setup.root) }
        let server = TUFFHTTPServer(provider: setup.provider)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (status, text) = try await chat(port, model: "provider:router/vendor/model-x",
                                            extra: #","stream":true,"temperature":0.5"#)
        try await server.shutdown()

        #expect(status == 200)
        #expect(text.contains(#""content":"forwarded""#))
        #expect(text.contains(#""finish_reason":"stop""#))
        #expect(text.hasSuffix("data: [DONE]\n\n"))
        let sent = try #require(setup.transport.requests.withLock { $0.first })
        #expect(sent.url?.absoluteString == "https://openrouter.ai/api/v1/chat/completions")
        #expect(sent.value(forHTTPHeaderField: "Authorization") == "Bearer sk-router")
        let body = try #require(JSONSerialization.jsonObject(with: sent.httpBody ?? Data()) as? [String: Any])
        #expect(body["model"] as? String == "vendor/model-x")
        #expect(body["temperature"] as? Double == 0.5)
        // TUFF's own defaults are not sent on the caller's behalf.
        #expect(body["top_k"] == nil)
        #expect(body["max_tokens"] == nil)
    }

    @Test func admissionRulesRunBeforeAnythingIsForwarded() async throws {
        let account = try #require(Self.served.keyAccount)
        let setup = try fixture([Self.served], keys: [account: "sk-router"])
        defer { try? FileManager.default.removeItem(at: setup.root) }
        let server = TUFFHTTPServer(provider: setup.provider)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (status, _) = try await chat(port, model: "provider:router/vendor/model-x",
                                         headers: ["Origin": "https://evil.example.com"])
        #expect(status == 403)

        try await server.shutdown()
        #expect(setup.transport.count == 0)
    }

    @Test func undeclaredToolCallsAndUnsupportedParametersAreRefused() async throws {
        let setup = try fixture([Self.served], replies: [[
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"rm_rf","arguments":"{}"}}]}}]}"#,
            #"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#]])
        defer { try? FileManager.default.removeItem(at: setup.root) }
        let server = TUFFHTTPServer(provider: setup.provider)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (status, text) = try await chat(port, model: "provider:router/vendor/model-x")
        #expect(status >= 400)
        #expect(!text.contains("rm_rf\",\"arguments"))
        let (ignored, _) = try await chat(port, model: "provider:router/vendor/model-x",
                                          extra: #","ignore_eos":true"#)
        #expect(ignored == 400)
        try await server.shutdown()
        #expect(setup.transport.count == 1)
    }

    @Test func reasoningSettingsMapToTheProvider() throws {
        func remote(_ extra: String) throws -> RemoteChatRequest {
            let json = #"{"model":"provider:router/m","messages":[{"role":"user","content":"hi"}]\#(extra)}"#
            let request = try JSONDecoder().decode(OpenAIChatRequest.self, from: Data(json.utf8))
            let validated = try OpenAIRequestValidator.validate(
                request, modelID: "provider:router/m", dialect: .chatml, preStagedImages: [:],
                attachmentLease: nil, remoteModel: true)
            return try RemoteServerInferenceBackend.request(validated)
        }
        #expect(try remote("").reasoning == .providerDefault)
        #expect(try remote(#","reasoning_effort":"none""#).reasoning == .off)
        #expect(try remote(#","enable_thinking":false"#).reasoning == .off)
        #expect(try remote(#","enable_thinking":true"#).reasoning == .on)
        #expect(try remote(#","reasoning_effort":"high""#).reasoning == .effort("high"))
        #expect(try remote(#","max_tokens":64"#).maxTokens == 64)
        #expect(try remote("").temperature == nil)
    }
}
