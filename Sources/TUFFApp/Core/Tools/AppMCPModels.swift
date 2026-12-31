import CryptoKit
import Foundation
import TUFFInferenceTypes
import TUFFModelCatalog

public struct AppMCPTimeouts: Equatable, Sendable {
    public var launch: TimeInterval
    public var initialize: TimeInterval
    public var listTools: TimeInterval
    public var callTool: TimeInterval

    public init(launch: TimeInterval = 5, initialize: TimeInterval = 60,
                listTools: TimeInterval = 10, callTool: TimeInterval = 30) {
        self.launch = launch
        self.initialize = initialize
        self.listTools = listTools
        self.callTool = callTool
    }

    /// `TUFF_MCP_CALL_TIMEOUT` lets slow third-party tools get more than the
    /// default 30 seconds without a rebuild. Invalid or non-positive values
    /// are ignored.
    public static let standard = AppMCPTimeouts(
        callTool: {
            guard let raw = ProcessInfo.processInfo.environment["TUFF_MCP_CALL_TIMEOUT"],
                  let seconds = Double(raw), seconds > 0 else { return 30 }
            return seconds
        }())
}

public struct AppMCPServerConfig: Codable, Equatable, Sendable {
    public var command: String
    public var args: [String]?
    public var env: [String: String]?

    public init(command: String, args: [String]? = nil, env: [String: String]? = nil) {
        self.command = command
        self.args = args
        self.env = env
    }

    public var arguments: [String] { args ?? [] }
    public var environment: [String: String] { env ?? [:] }
}

public enum AppMCPServerStatus: Equatable, Sendable {
    case disabled
    case ready
    case failed(String)
}

public struct AppMCPTool: Equatable, Sendable {
    public let server: String
    public let originalName: String
    public let exposedName: String
    public let description: String
    public let inputSchema: JSONValue

    public init(server: String, originalName: String, exposedName: String,
                description: String, inputSchema: JSONValue) {
        self.server = server
        self.originalName = originalName
        self.exposedName = exposedName
        self.description = description
        self.inputSchema = inputSchema
    }

    public var definition: InferenceFunctionDefinition {
        InferenceFunctionDefinition(name: exposedName, description: description, parameters: inputSchema)
    }
}

public struct AppMCPToolSnapshot: Equatable, Sendable, Identifiable {
    public let server: String
    public let tool: AppMCPTool
    public let isEnabled: Bool
    public let isAlwaysAllowed: Bool
    public var id: String { tool.exposedName }
}

public struct AppMCPServerSnapshot: Equatable, Sendable, Identifiable {
    public let name: String
    public let command: String
    public let args: [String]
    public let isEnabled: Bool
    public let status: AppMCPServerStatus
    public let tools: [AppMCPToolSnapshot]
    public var id: String { name }
    public let allowedTools: [String]
}

public struct AppMCPConfigurationSnapshot: Equatable, Sendable {
    public let configPath: String
    public let configError: String?
    public let servers: [AppMCPServerSnapshot]

    public init(configPath: String, configError: String? = nil,
                servers: [AppMCPServerSnapshot] = []) {
        self.configPath = configPath
        self.configError = configError
        self.servers = servers
    }

    public static let empty = AppMCPConfigurationSnapshot(configPath: "")

    public var enabledTools: [AppMCPTool] {
        var tools: [AppMCPTool] = []
        for server in servers where server.isEnabled {
            for entry in server.tools where entry.isEnabled {
                tools.append(entry.tool)
            }
        }
        return tools
    }

    public var enabledToolCount: Int { enabledTools.count }

    public static func exposedName(server: String, tool: String) -> String {
        "mcp_" + clean(server) + "_" + clean(tool)
    }

    public static func clean(_ value: String) -> String {
        let cleaned = value.map { character -> Character in
            if character.isASCII && (character.isLetter || character.isNumber || character == "_" || character == "-") {
                return character
            }
            return "_"
        }
        return String(cleaned)
    }

    public static func uniqueExposedName(server: String, tool: String) -> String {
        let base = exposedName(server: server, tool: tool)
        let digest = SHA256.hash(data: Data((server + "\u{0}" + tool).utf8))
        let suffix = "_" + digest.prefix(3).map { String(format: "%02x", $0) }.joined()
        let maximumBase = 64 - suffix.count
        return String(base.prefix(maximumBase)) + suffix
    }

    public static func isMCPToolName(_ name: String) -> Bool {
        name.hasPrefix("mcp_")
    }
}

public enum AppMCPApprovalDecision: Sendable, Equatable {
    case allowOnce
    case alwaysAllow
    case deny
}

public struct AppMCPApprovalRequest: Equatable, Sendable, Identifiable {
    public let id: UUID
    public let server: String
    public let tool: String
    public let originalName: String
    public let arguments: JSONValue
    public let argumentsText: String
    public let conversationID: UUID?

    /// The whole call is shown. A person approving a tool has to see every
    /// argument; the sheet scrolls, so nothing needs to be cut here.
    /// Characters that are invisible or reverse the text around them are
    /// spelled out, so the call cannot look like a different one.
    public var displayArgumentsText: String { AppFileNameText.safe(argumentsText) }

    public var question: String {
        "\(AppFileNameText.safe(server)) wants to run \(AppFileNameText.safe(originalName)) with arguments:\n\(displayArgumentsText)"
    }

    public init(id: UUID = UUID(), server: String, tool: String,
                originalName: String, arguments: JSONValue,
                conversationID: UUID? = nil) {
        self.id = id
        self.server = server
        self.tool = tool
        self.originalName = originalName
        self.arguments = arguments
        self.argumentsText = (try? arguments.encoded(sortedKeys: true)) ?? "{}"
        self.conversationID = conversationID
    }
}

public enum AppMCPError: Error, Equatable, Sendable, CustomStringConvertible {
    case configuration(String)
    case disabled(String)
    case unknownTool(String)
    case denied(server: String, tool: String)
    case timeout(String)
    case protocolError(String)
    case serverStopped(String)
    case malformedMessage(String)
    case nonTextResult(String)
    case toolFailed(String)
    case toolDisabled(String)
    case launchFailed(String)

    public var description: String {
        switch self {
        case .configuration(let detail): "MCP configuration error: \(detail)"
        case .disabled(let name): "MCP server \(name) is disabled."
        case .unknownTool(let name): "Unknown MCP tool \(name)."
        case .denied(let server, let tool):
            "The user denied MCP tool \(tool) from server \(server)."
        case .timeout(let what): "MCP \(what) timed out."
        case .protocolError(let detail): "MCP protocol error: \(detail)"
        case .serverStopped(let detail): "MCP server stopped: \(detail)"
        case .malformedMessage(let detail): "MCP server sent a malformed message: \(detail)"
        case .nonTextResult(let detail): "MCP tool returned non-text content: \(detail)"
        case .toolFailed(let detail): detail
        case .toolDisabled(let name): "MCP tool \(name) is disabled."
        case .launchFailed(let detail): "MCP server could not start: \(detail)"
        }
    }
}
