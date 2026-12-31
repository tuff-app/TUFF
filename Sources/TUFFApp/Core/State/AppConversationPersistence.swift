import Darwin
import Foundation
import TUFFModelCatalog

public struct AppConversationAttachment: Codable, Equatable, Sendable, Identifiable {
    public let id: UUID
    public let relativePath: String
    public let displayName: String
    public let encodedBytes: Int
    public let sha256: String

    public init(
        id: UUID,
        relativePath: String,
        displayName: String,
        encodedBytes: Int,
        sha256: String
    ) {
        self.id = id
        self.relativePath = relativePath
        self.displayName = displayName
        self.encodedBytes = encodedBytes
        self.sha256 = sha256
    }
}

public struct AppPersistedChatTurn: Codable, Equatable, Sendable, Identifiable {
    public let id: UUID
    public var prompt: String
    public var response: String
    public var thinking: String?
    public var attachments: [AppConversationAttachment]
    /// Attached files, stored with their extracted text: a saved chat that is
    /// continued has to send the same document text the first answer saw.
    public var documents: [AppDocumentAttachment]
    /// The model that produced `response`, so a chat that switched models
    /// mid-way still says which answer came from which.
    public var modelID: String?
    /// Tool calls and results that came before `response`, with the exact
    /// text the model read, so a continued chat renders the same prompt.
    public var toolRounds: [AppToolRound]
    /// What was retrieved, with the excerpts the answer used.
    public var sources: [AppSource]
    public var capabilities: AppChatCapabilities

    public init(
        id: UUID = UUID(),
        prompt: String,
        response: String,
        thinking: String? = nil,
        attachments: [AppConversationAttachment] = [],
        documents: [AppDocumentAttachment] = [],
        modelID: String? = nil,
        toolRounds: [AppToolRound] = [],
        sources: [AppSource] = [],
        capabilities: AppChatCapabilities = .none
    ) {
        self.id = id
        self.prompt = prompt
        self.response = response
        self.thinking = thinking
        self.attachments = attachments
        self.documents = documents
        self.modelID = modelID
        self.toolRounds = toolRounds
        self.sources = sources
        self.capabilities = capabilities
    }

    /// Decoded field by field so a schema-1 archive — written before turns
    /// carried documents or a model name — still loads rather than failing the
    /// whole file and putting the store into read-only mode.
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(UUID.self, forKey: .id)
        prompt = try container.decode(String.self, forKey: .prompt)
        response = try container.decode(String.self, forKey: .response)
        thinking = try container.decodeIfPresent(String.self, forKey: .thinking)
        attachments = try container.decodeIfPresent(
            [AppConversationAttachment].self, forKey: .attachments) ?? []
        documents = try container.decodeIfPresent(
            [AppDocumentAttachment].self, forKey: .documents) ?? []
        modelID = try container.decodeIfPresent(String.self, forKey: .modelID)
        toolRounds = try container.decodeIfPresent([AppToolRound].self, forKey: .toolRounds) ?? []
        sources = try container.decodeIfPresent([AppSource].self, forKey: .sources) ?? []
        capabilities = try container.decodeIfPresent(
            AppChatCapabilities.self, forKey: .capabilities) ?? .none
    }

    /// The in-memory turn, without its images: only the store can resolve those
    /// from relative paths, so it fills them in.
    public var chatTurn: AppChatTurn {
        AppChatTurn(
            id: id,
            prompt: prompt,
            response: response,
            thinking: thinking,
            documents: documents,
            modelID: modelID,
            toolRounds: toolRounds,
            sources: sources,
            capabilities: capabilities)
    }
}

public enum AppConversationSidebarState: String, Codable, Equatable, Hashable, Sendable, CaseIterable {
    case working
    case settled
    case done
}

public enum AppSubagentStatus: String, Codable, Equatable, Hashable, Sendable {
    case queued
    case running
    case waiting
    case finished
    case failed
    case cancelled

    /// The one word for this state, wherever it is shown.
    public var label: String {
        self == .cancelled ? "Stopped" : rawValue.capitalized
    }
}

public struct AppConversationRecord: Codable, Equatable, Sendable, Identifiable {
    public let id: UUID
    public var title: String
    public var modelID: String
    public let createdAt: Date
    public var updatedAt: Date
    public var turns: [AppPersistedChatTurn]
    /// Sidebar workflow bucket (Settled or Done; Working is derived while live).
    public var sidebarState: AppConversationSidebarState
    /// Parent chat id when this conversation is a sub-agent.
    public var parentConversationID: UUID?
    /// Last persisted status for a sub-agent chat.
    public var subagentStatus: AppSubagentStatus?
    /// Whether this sub-agent inherited local file/chat context from its parent.
    public var inheritedLocalContext: Bool?
    /// Whether this sub-agent inherited untrusted web/MCP content from its parent.
    public var inheritedWebContent: Bool?

    public var isSubagent: Bool { parentConversationID != nil }

    public init(
        id: UUID = UUID(),
        title: String = "New Chat",
        modelID: String,
        createdAt: Date = Date(),
        updatedAt: Date = Date(),
        turns: [AppPersistedChatTurn] = [],
        sidebarState: AppConversationSidebarState = .settled,
        parentConversationID: UUID? = nil,
        subagentStatus: AppSubagentStatus? = nil,
        inheritedLocalContext: Bool? = nil,
        inheritedWebContent: Bool? = nil
    ) {
        self.id = id
        self.title = title
        self.modelID = modelID
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.turns = turns
        self.sidebarState = sidebarState
        self.parentConversationID = parentConversationID
        self.subagentStatus = subagentStatus
        self.inheritedLocalContext = inheritedLocalContext
        self.inheritedWebContent = inheritedWebContent
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(UUID.self, forKey: .id)
        title = try container.decode(String.self, forKey: .title)
        modelID = try container.decode(String.self, forKey: .modelID)
        createdAt = try container.decode(Date.self, forKey: .createdAt)
        updatedAt = try container.decode(Date.self, forKey: .updatedAt)
        turns = try container.decodeIfPresent([AppPersistedChatTurn].self, forKey: .turns) ?? []
        sidebarState = try container.decodeIfPresent(AppConversationSidebarState.self, forKey: .sidebarState) ?? .settled
        parentConversationID = try container.decodeIfPresent(UUID.self, forKey: .parentConversationID)
        subagentStatus = try container.decodeIfPresent(AppSubagentStatus.self, forKey: .subagentStatus)
        inheritedLocalContext = try container.decodeIfPresent(Bool.self, forKey: .inheritedLocalContext)
        inheritedWebContent = try container.decodeIfPresent(Bool.self, forKey: .inheritedWebContent)
    }
}

public struct AppConversationArchive: Codable, Equatable, Sendable {
    /// 2 adds per-turn documents and the answering model to each turn. 3 adds
    /// tool rounds, sources and the turn's capabilities. 4 adds sidebar state,
    /// parent/child sub-agent links and cross-chat references. Every addition
    /// decodes as absent, so older archives load unchanged.
    public static let currentSchemaVersion = 4

    public var schemaVersion: Int
    public var selectedConversationID: UUID?
    public var conversations: [AppConversationRecord]

    public init(
        schemaVersion: Int = currentSchemaVersion,
        selectedConversationID: UUID? = nil,
        conversations: [AppConversationRecord] = []
    ) {
        self.schemaVersion = schemaVersion
        self.selectedConversationID = selectedConversationID
        self.conversations = conversations
    }

    /// The oldest schema that holds everything in this archive.
    public var requiredSchemaVersion: Int {
        let usesAgentTree = conversations.contains { conversation in
            conversation.parentConversationID != nil
                || conversation.subagentStatus != nil
                || conversation.turns.contains { turn in
                    turn.capabilities.mcp || turn.capabilities.subagent || turn.capabilities.crossChatContext
                        || turn.toolRounds.contains { round in
                            round.results.contains {
                                $0.subagentConversationID != nil || $0.subagentRounds != nil
                                    || $0.referencedConversationIDs != nil
                            }
                        }
                }
        }
        if usesAgentTree { return 4 }
        let usesTools = conversations.contains { conversation in
            conversation.turns.contains {
                !$0.toolRounds.isEmpty || !$0.sources.isEmpty || $0.capabilities != .none
            }
        }
        return usesTools ? 3 : 2
    }
}

public enum AppConversationPersistenceError: Error, Equatable, LocalizedError {
    case newerSchema(found: Int, supported: Int)
    case invalidAttachmentPath(String)
    case missingAttachment(String)

    public var errorDescription: String? {
        switch self {
        case .newerSchema(let found, let supported):
            return "The chat archive uses schema \(found), but this version supports \(supported)."
        case .invalidAttachmentPath(let path):
            return "The chat archive contains an invalid attachment path: \(path)"
        case .missingAttachment(let name):
            return "A saved attachment is missing: \(name)"
        }
    }
}

/// Versioned, atomic storage for named chats and their managed attachments.
/// The archive contains relative paths only, so moving Application Support or
/// restoring it from a backup does not leave absolute paths behind.
public struct AppConversationRepository: Sendable {
    public static var defaultRootURL: URL {
        defaultRootURL(environment: ProcessInfo.processInfo.environment)
    }

    static func defaultRootURL(environment: [String: String]) -> URL {
        let support = TUFFApplicationDirectories.applicationSupportURL(environment: environment)
        return support.appendingPathComponent("TUFF/Chats/v1", isDirectory: true)
    }

    public let rootURL: URL

    public init(rootURL: URL = AppConversationRepository.defaultRootURL) {
        self.rootURL = rootURL.standardizedFileURL
    }

    public var archiveURL: URL {
        rootURL.appendingPathComponent("conversations.json")
    }

    public var attachmentsRootURL: URL {
        rootURL.appendingPathComponent("attachments", isDirectory: true)
    }

    var hasArchive: Bool { FileManager.default.fileExists(atPath: archiveURL.path) }

    public func load() throws -> AppConversationArchive {
        guard hasArchive else {
            return AppConversationArchive()
        }
        let data = try Data(contentsOf: archiveURL)
        let header = try JSONDecoder().decode(SchemaHeader.self, from: data)
        guard header.schemaVersion <= AppConversationArchive.currentSchemaVersion else {
            throw AppConversationPersistenceError.newerSchema(
                found: header.schemaVersion,
                supported: AppConversationArchive.currentSchemaVersion)
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(AppConversationArchive.self, from: data)
    }

    public func save(_ archive: AppConversationArchive) throws {
        try FileManager.default.createDirectory(
            at: rootURL, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var archive = archive
        archive.schemaVersion = archive.requiredSchemaVersion
        let data = try encoder.encode(archive)
        // Foundation's atomic option writes a sibling temporary file and
        // renames it over the archive. A crash therefore leaves either the old
        // complete archive or the new complete archive, never half of either.
        try data.write(to: archiveURL, options: [.atomic])
    }

    public func persistAttachments(
        _ attachments: [AppImageAttachment],
        conversationID: UUID
    ) throws -> [AppConversationAttachment] {
        guard !attachments.isEmpty else { return [] }
        let directory = attachmentsRootURL.appendingPathComponent(
            conversationID.uuidString, isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)

        var persisted: [AppConversationAttachment] = []
        var createdFiles: [URL] = []
        var activeTemporary: URL?
        do {
            for attachment in attachments {
                guard FileManager.default.fileExists(atPath: attachment.fileURL.path) else {
                    throw AppConversationPersistenceError.missingAttachment(
                        attachment.displayName)
                }
                let fileName = attachment.id.uuidString
                let destination = directory.appendingPathComponent(fileName)
                if !FileManager.default.fileExists(atPath: destination.path) {
                    let temporary = directory.appendingPathComponent(
                        ".\(fileName).\(UUID().uuidString).partial")
                    activeTemporary = temporary
                    try FileManager.default.copyItem(
                        at: attachment.fileURL, to: temporary)
                    guard chmod(temporary.path, S_IRUSR) == 0 else {
                        try? FileManager.default.removeItem(at: temporary)
                        throw CocoaError(.fileWriteNoPermission)
                    }
                    try FileManager.default.moveItem(at: temporary, to: destination)
                    activeTemporary = nil
                    createdFiles.append(destination)
                }
                persisted.append(AppConversationAttachment(
                    id: attachment.id,
                    relativePath: "attachments/\(conversationID.uuidString)/\(fileName)",
                    displayName: attachment.displayName,
                    encodedBytes: attachment.encodedBytes,
                    sha256: attachment.sha256))
            }
        } catch {
            // The conversation has not referenced this directory yet, so a
            // failed save owns every file it just created. Existing files may
            // belong to an earlier saved turn and are deliberately preserved.
            if let activeTemporary {
                try? FileManager.default.removeItem(at: activeTemporary)
            }
            for url in createdFiles { try? FileManager.default.removeItem(at: url) }
            if (try? FileManager.default.contentsOfDirectory(atPath: directory.path))?.isEmpty
                == true { try? FileManager.default.removeItem(at: directory) }
            throw error
        }
        return persisted
    }

    public func resolve(
        _ attachment: AppConversationAttachment
    ) throws -> AppImageAttachment {
        let components = NSString(string: attachment.relativePath).pathComponents
        guard !attachment.relativePath.hasPrefix("/"),
              !components.contains(".."),
              components.first == "attachments" else {
            throw AppConversationPersistenceError.invalidAttachmentPath(
                attachment.relativePath)
        }
        let url = rootURL.appendingPathComponent(attachment.relativePath)
            .standardizedFileURL.resolvingSymlinksInPath()
        let rootComponents = attachmentsRootURL.standardizedFileURL
            .resolvingSymlinksInPath().pathComponents
        guard Array(url.pathComponents.prefix(rootComponents.count)) == rootComponents,
              FileManager.default.fileExists(atPath: url.path) else {
            throw AppConversationPersistenceError.missingAttachment(
                attachment.displayName)
        }
        return AppImageAttachment(
            id: attachment.id,
            fileURL: url,
            displayName: attachment.displayName,
            encodedBytes: attachment.encodedBytes,
            sha256: attachment.sha256)
    }

    public func deleteAttachments(conversationID: UUID) throws {
        let directory = attachmentsRootURL.appendingPathComponent(
            conversationID.uuidString, isDirectory: true)
        guard FileManager.default.fileExists(atPath: directory.path) else { return }
        try FileManager.default.removeItem(at: directory)
    }

    private struct SchemaHeader: Decodable {
        let schemaVersion: Int
    }
}
