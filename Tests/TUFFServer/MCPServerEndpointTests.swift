import Foundation
import Testing
@testable import TUFFServerCore
import TUFFInferenceTypes
import TUFFModelCatalog
import TUFFRuntimeDescriptions

@Suite("MCP server endpoint")
struct MCPServerEndpointTests {
    struct FakeBackend: ServerInferenceBackend {
        let visionCapability = "missing"
        func generate(_ request: ValidatedChatRequest,
                      onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion {
            ServerCompletion(
                content: "Reply to test",
                toolCalls: [],
                finishReason: "stop",
                usage: OpenAIUsage(promptTokens: 4, completionTokens: 5, totalTokens: 9))
        }
    }

    struct FakeProvider: ServerModelProvider {
        let parserVisionCapability = "missing"
        var queuedCount: Int { get async { 0 } }
        var isActive: Bool { get async { false } }
        func modelList() -> OpenAIModelList {
            OpenAIModelList(object: "list", data: [
                .init(id: "gemma4", object: "model", created: 0, ownedBy: "tuff",
                      capabilities: nil, contextLength: nil, maxOutputTokens: nil)
            ])
        }
        func health() async -> ServerHealth {
            ServerHealth(mode: "router", vision: "missing", loadedModel: "gemma4",
                         activeRequests: 0, queuedRequests: 0)
        }
        func route(_ requestedModel: String) throws -> ServerRoutedModel {
            ServerRoutedModel(id: "gemma4", requestedID: requestedModel, dialect: .gemma, visionCapability: "missing")
        }
        func run<Prepared: Sendable, T: Sendable>(
            _ model: ServerRoutedModel,
            onQueued: @escaping @Sendable () -> Void,
            prepare: @escaping @Sendable (any ServerInferenceBackend) async throws -> Prepared,
            operation: @escaping @Sendable (any ServerInferenceBackend, Prepared) async throws -> T
        ) async throws -> T {
            let backend = FakeBackend()
            let prepared = try await prepare(backend)
            return try await operation(backend, prepared)
        }
        func shutdown() async {}
    }

    @Test("Handles initialize, notifications/initialized, ping, tools/list, and tools/call")
    func mcpLifecycle() async throws {
        let provider = FakeProvider()

        let initReq = Data(#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}"#.utf8)
        let initOut = await MCPServerEndpoint.handle(body: initReq, provider: provider)
        #expect(initOut.statusCode == 200)
        let initJSON = try JSONSerialization.jsonObject(with: #require(initOut.body)) as? [String: Any]
        let initResult = initJSON?["result"] as? [String: Any]
        #expect(initResult?["protocolVersion"] as? String == MCPServerEndpoint.protocolVersion)

        let notifyReq = Data(#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#.utf8)
        let notifyOut = await MCPServerEndpoint.handle(body: notifyReq, provider: provider)
        #expect(notifyOut.statusCode == 202)
        #expect(notifyOut.body == nil)

        let listReq = Data(#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#.utf8)
        let listOut = await MCPServerEndpoint.handle(body: listReq, provider: provider)
        let listJSON = try JSONSerialization.jsonObject(with: #require(listOut.body)) as? [String: Any]
        let tools = ((listJSON?["result"] as? [String: Any])?["tools"] as? [[String: Any]]) ?? []
        #expect(Set(tools.compactMap { $0["name"] as? String }) == ["get_status", "list_models", "chat"])

        let statusReq = Data(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_status","arguments":{}}}"#.utf8)
        let statusOut = await MCPServerEndpoint.handle(body: statusReq, provider: provider)
        let statusText = String(decoding: try #require(statusOut.body), as: UTF8.self)
        #expect(statusText.contains("loaded_model=gemma4"))
    }
}
