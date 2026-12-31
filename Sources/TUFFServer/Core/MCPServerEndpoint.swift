import Foundation
import TUFFAppCore
import TUFFInferenceTypes
import TUFFModelCatalog

/// Handles Model Context Protocol (MCP) JSON-RPC 2.0 requests on `POST /mcp`
/// using the server's existing model provider and authentication policy.
public enum MCPServerEndpoint {
    public static let path = "/mcp"
    public static let protocolVersion = "2025-03-26"
    public static let maximumBodyBytes = 1_048_576

    public struct Outcome: Sendable {
        public let statusCode: Int
        public let body: Data?

        public init(statusCode: Int, body: Data?) {
            self.statusCode = statusCode
            self.body = body
        }
    }

    public static func handle(body: Data, provider: any ServerModelProvider) async -> Outcome {
        guard let object = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
              let jsonrpc = object["jsonrpc"] as? String, jsonrpc == "2.0",
              let method = object["method"] as? String else {
            return errorOutcome(id: NSNull(), code: -32600, message: "Invalid JSON-RPC 2.0 request")
        }
        let id = object["id"]
        let params = object["params"] as? [String: Any] ?? [:]

        // Notifications have no id and expect HTTP 202 Accepted with no body.
        guard let id else {
            return Outcome(statusCode: 202, body: nil)
        }

        switch method {
        case "initialize":
            return resultOutcome(id: id, result: [
                "protocolVersion": protocolVersion,
                "capabilities": ["tools": [String: Any]()],
                "serverInfo": [
                    "name": "tuff",
                    "version": TUFFVersion.current,
                ],
                "instructions": "Local TUFF inference server. Use list_models to see installed models and chat to generate a reply.",
            ])
        case "ping":
            return resultOutcome(id: id, result: [String: Any]())
        case "tools/list":
            return resultOutcome(id: id, result: ["tools": toolDefinitions()])
        case "tools/call":
            guard let name = params["name"] as? String else {
                return errorOutcome(id: id, code: -32602, message: "Missing tool name")
            }
            // Some clients send null for an optional argument they leave out.
            let args = (params["arguments"] as? [String: Any] ?? [:]).filter { !($0.value is NSNull) }
            return await callTool(id: id, name: name, arguments: args, provider: provider)
        default:
            return errorOutcome(id: id, code: -32601, message: "Method not found: \(method)")
        }
    }

    private static func toolDefinitions() -> [[String: Any]] {
        [
            [
                "name": "get_status",
                "description": "Return TUFF server health, version, loaded model, and queue counts.",
                "inputSchema": [
                    "type": "object",
                    "properties": [String: Any](),
                ],
            ],
            [
                "name": "list_models",
                "description": "List installed models served by TUFF.",
                "inputSchema": [
                    "type": "object",
                    "properties": [String: Any](),
                ],
            ],
            [
                "name": "chat",
                "description": "Generate a reply using a local model hosted by TUFF.",
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "prompt": ["type": "string", "description": "User prompt to send to the model."],
                        "model": ["type": "string", "description": "Model ID from list_models, or 'default'."],
                        "system_prompt": ["type": "string", "description": "Optional system instruction."],
                        "max_tokens": ["type": "integer", "description": "Maximum tokens to generate."],
                        "temperature": ["type": "number", "description": "Sampling temperature (0 to 2)."],
                    ],
                    "required": ["prompt"],
                ],
            ],
        ]
    }

    private static func callTool(
        id: Any,
        name: String,
        arguments: [String: Any],
        provider: any ServerModelProvider
    ) async -> Outcome {
        switch name {
        case "get_status":
            let health = await provider.health()
            let loaded = health.loadedModel ?? "none"
            let text = "status=\(health.status) version=\(TUFFVersion.current) loaded_model=\(loaded) active=\(health.activeRequests) queued=\(health.queuedRequests)"
            return toolTextOutcome(id: id, text: text, isError: false)
        case "list_models":
            let list = provider.modelList()
            let lines = list.data.map { "- \($0.id)" }
            let text = lines.isEmpty ? "No models installed." : lines.joined(separator: "\n")
            return toolTextOutcome(id: id, text: text, isError: false)
        case "chat":
            guard let prompt = arguments["prompt"] as? String,
                  !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return toolTextOutcome(id: id, text: "prompt must be a non-empty string.", isError: true)
            }
            // A setting of the wrong type is an error, not a silent default.
            // The API's own checks report the numbers.
            for name in ["model", "system_prompt"] where !((arguments[name] ?? "") is String) {
                return toolTextOutcome(id: id, text: "\(name) must be a string.", isError: true)
            }
            // JSON's true and false are numbers to Foundation.
            for name in ["max_tokens", "temperature"]
            where ((arguments[name] ?? 0) as? NSNumber).map({ CFGetTypeID($0) == CFBooleanGetTypeID() }) ?? true {
                return toolTextOutcome(id: id, text: "\(name) must be a number.", isError: true)
            }
            let requestedModel = (arguments["model"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            var messages: [[String: Any]] = []
            if let system = arguments["system_prompt"] as? String,
               !system.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                messages.append(["role": "system", "content": system])
            }
            messages.append(["role": "user", "content": prompt])
            var payload: [String: Any] = [
                "model": requestedModel.isEmpty ? "default" : requestedModel,
                "messages": messages,
                "stream": false,
            ]
            payload["max_tokens"] = arguments["max_tokens"]
            payload["temperature"] = arguments["temperature"]
            do {
                let raw = try JSONSerialization.data(withJSONObject: payload)
                let decoded = try InferenceAPI.chat.request(raw)
                let target = try provider.route(decoded.model)
                try InferenceAPI.chat.validateNativeHistory(decoded, dialect: target.dialect)
                let request = try OpenAIRequestValidator.validate(
                    decoded,
                    modelID: target.requestedID,
                    dialect: target.dialect,
                    preStagedImages: [:],
                    attachmentLease: nil,
                    appleModel: target.id == "apple.on-device",
                    remoteModel: RemoteModelID(target.id) != nil)
                let completion = try await provider.run(target, onQueued: {}, prepare: { backend in
                    try await backend.prepare(request)
                }, operation: { (backend: any ServerInferenceBackend, prepared: ServerPreparedRequest) in
                    try await backend.generate(prepared, onEvent: { _ in })
                })
                if completion.finishReason == "length",
                   completion.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    return toolTextOutcome(
                        id: id,
                        text: "The model reached its token limit before it wrote an answer. Try a higher max_tokens.",
                        isError: true)
                }
                return toolTextOutcome(id: id, text: completion.content, isError: false)
            } catch let error as ServerRequestError {
                return toolTextOutcome(id: id, text: "Error: \(error.envelope.error.message)", isError: true)
            } catch {
                return toolTextOutcome(id: id, text: "Error: \(error)", isError: true)
            }
        default:
            return errorOutcome(id: id, code: -32602, message: "Unknown tool: \(name)")
        }
    }

    private static func toolTextOutcome(id: Any, text: String, isError: Bool) -> Outcome {
        resultOutcome(id: id, result: [
            "content": [["type": "text", "text": text]],
            "isError": isError,
        ])
    }

    private static func resultOutcome(id: Any, result: [String: Any]) -> Outcome {
        let envelope: [String: Any] = ["jsonrpc": "2.0", "id": id, "result": result]
        let data = (try? JSONSerialization.data(withJSONObject: envelope, options: [.sortedKeys])) ?? Data("{}".utf8)
        return Outcome(statusCode: 200, body: data)
    }

    private static func errorOutcome(id: Any, code: Int, message: String) -> Outcome {
        let envelope: [String: Any] = [
            "jsonrpc": "2.0",
            "id": id,
            "error": ["code": code, "message": message],
        ]
        let data = (try? JSONSerialization.data(withJSONObject: envelope, options: [.sortedKeys])) ?? Data("{}".utf8)
        return Outcome(statusCode: 200, body: data)
    }
}
