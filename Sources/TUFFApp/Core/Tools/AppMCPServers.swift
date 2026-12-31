import CryptoKit
import Foundation
import TUFFInferenceTypes
import TUFFModelCatalog

public final class AppMCPServers: @unchecked Sendable {
    public let configURL: URL?
    public let stateURL: URL?
    private let timeouts: AppMCPTimeouts
    private let processEnvironment: [String: String]
    private let executableExists: @Sendable (String) -> Bool
    private let stateLock = NSLock()
    private var connections: [String: AppMCPConnection] = [:]
    private var listedTools: [String: [AppMCPRawTool]] = [:]
    private var serverErrors: [String: String] = [:]
    private var listingTasks: [String: (signature: String, task: Task<[AppMCPRawTool], any Error>)] = [:]
    private var snapshotCache: AppMCPConfigurationSnapshot?
    private var persisted = PersistedState()
    private var approvalHandler: (@Sendable (AppMCPApprovalRequest) async -> AppMCPApprovalDecision)?

    private struct PersistedState: Codable, Equatable {
        var servers: [String: ServerState] = [:]
        var allowedTools: Set<String> = []
        var disabledTools: Set<String> = []
    }

    private struct ServerState: Codable, Equatable {
        var signature: String
        var enabled: Bool
    }

    private final class ListingAwaitBox: @unchecked Sendable {
        private let lock = NSLock()
        private var continuation: CheckedContinuation<[AppMCPRawTool], any Error>?
        private var cancelled = false

        func setContinuation(_ continuation: CheckedContinuation<[AppMCPRawTool], any Error>) {
            lock.withLock {
                if cancelled {
                    continuation.resume(throwing: CancellationError())
                } else {
                    self.continuation = continuation
                }
            }
        }

        func cancel() {
            lock.withLock {
                cancelled = true
                if let continuation = continuation {
                    self.continuation = nil
                    continuation.resume(throwing: CancellationError())
                }
            }
        }

        func complete(returning result: Result<[AppMCPRawTool], any Error>) {
            lock.withLock {
                if cancelled {
                    continuation = nil
                    return
                }
                guard let continuation = continuation else { return }
                self.continuation = nil
                switch result {
                case .success(let tools):
                    continuation.resume(returning: tools)
                case .failure(let error):
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private let writeState: @Sendable (Data, URL) throws -> Void

    private static func toolKey(server: String, tool: String) -> String {
        server + "\u{0}" + tool
    }

    private static let passedEnvironmentKeys = [
        "PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER", "LOGNAME", "SHELL",
    ]

    public init(configURL: URL?,
                stateURL: URL? = nil,
                timeouts: AppMCPTimeouts = .standard,
                environment: [String: String] = ProcessInfo.processInfo.environment,
                executableExists: @escaping @Sendable (String) -> Bool = {
                    FileManager.default.isExecutableFile(atPath: $0)
                },
                writeState: @escaping @Sendable (Data, URL) throws -> Void = {
                    try $0.write(to: $1, options: .atomic)
                }) {
        self.configURL = configURL
        self.writeState = writeState
        self.stateURL = stateURL ?? configURL?.deletingLastPathComponent()
            .appendingPathComponent("mcp-permissions.json")
        self.timeouts = timeouts
        self.processEnvironment = environment
        self.executableExists = executableExists
        if let stateURL = self.stateURL, let data = try? Data(contentsOf: stateURL),
           let state = try? JSONDecoder().decode(PersistedState.self, from: data) {
            persisted = state
        }
    }

    public static func defaultConfigURL(environment: [String: String] = ProcessInfo.processInfo.environment) -> URL {
        TUFFApplicationDirectories.applicationSupportURL(environment: environment)
            .appendingPathComponent("TUFF/mcp.json")
    }

    public func setApprovalHandler(_ handler: (@Sendable (AppMCPApprovalRequest) async -> AppMCPApprovalDecision)?) {
        stateLock.withLock { approvalHandler = handler }
    }

    public var snapshot: AppMCPConfigurationSnapshot {
        stateLock.withLock { snapshotCache ?? buildSnapshotLocked() }
    }

    public var definitions: [InferenceFunctionDefinition] {
        snapshot.enabledTools.map(\.definition)
    }

    public func hasTool(_ name: String) -> Bool {
        snapshot.enabledTools.contains { $0.exposedName == name }
    }

    public func tool(forExposedName name: String) -> AppMCPTool? {
        snapshot.enabledTools.first { $0.exposedName == name }
    }

    private func readConfigLocked() -> (servers: [String: AppMCPServerConfig], error: String?) {
        guard let configURL else { return ([:], nil) }
        guard FileManager.default.fileExists(atPath: configURL.path) else { return ([:], nil) }
        do {
            let data = try Data(contentsOf: configURL)
            guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let raw = root["mcpServers"] else {
                return ([:], "mcp.json has no mcpServers object.")
            }
            guard let serverObjects = raw as? [String: Any] else {
                return ([:], "mcpServers must be an object.")
            }
            var servers: [String: AppMCPServerConfig] = [:]
            for (name, value) in serverObjects {
                guard let object = value as? [String: Any],
                      let command = object["command"] as? String,
                      !command.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                    return ([:], "MCP server \(shortName(name)) has no command.")
                }
                if let args = object["args"], !(args is [String]) {
                    return ([:], "MCP server \(shortName(name)) args must be strings.")
                }
                if let env = object["env"], !(env is [String: String]) {
                    return ([:], "MCP server \(shortName(name)) env must be string values.")
                }
                servers[name] = AppMCPServerConfig(
                    command: command,
                    args: object["args"] as? [String],
                    env: object["env"] as? [String: String])
            }
            return (servers, nil)
        } catch {
            return ([:], "mcp.json could not be read: \(error.localizedDescription)")
        }
    }

    private func shortName(_ name: String) -> String {
        let shown = name.count > 40 ? String(name.prefix(40)) + "..." : name
        return String(reflecting: shown)
    }

    private struct SignaturePayload: Codable {
        var command: String
        var args: [String]
        var env: [String: String]
    }

    private static func signature(for config: AppMCPServerConfig) -> String {
        let payload = SignaturePayload(command: config.command,
                                       args: config.arguments,
                                       env: config.environment)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = (try? encoder.encode(payload)) ?? Data()
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func buildSnapshotLocked() -> AppMCPConfigurationSnapshot {
        let path = configURL?.path ?? ""
        let (configs, error) = readConfigLocked()
        if let error {
            return AppMCPConfigurationSnapshot(configPath: path, configError: error, servers: [])
        }
        let reserved = Set(AppToolName.allCases.map(\.rawValue))
        var nameCounts: [String: Int] = [:]
        for (name, _) in configs {
            for item in listedTools[name] ?? [] {
                nameCounts[AppMCPConfigurationSnapshot.exposedName(server: name, tool: item.name), default: 0] += 1
            }
        }
        var exposedByServer: [String: [String: String]] = [:]
        for (name, _) in configs {
            for item in listedTools[name] ?? [] {
                let base = AppMCPConfigurationSnapshot.exposedName(server: name, tool: item.name)
                let exposed = base.count > 64
                    || (nameCounts[base] ?? 0) > 1
                    || reserved.contains(base)
                    ? AppMCPConfigurationSnapshot.uniqueExposedName(server: name, tool: item.name)
                    : base
                exposedByServer[name, default: [:]][item.name] = exposed
            }
        }
        var servers: [AppMCPServerSnapshot] = []
        for (name, config) in configs.sorted(by: { $0.key < $1.key }) {
            let sig = Self.signature(for: config)
            let saved = persisted.servers[name]
            let enabled = saved?.signature == sig && saved?.enabled == true
            var tools: [AppMCPToolSnapshot] = []
            var status: AppMCPServerStatus = enabled ? .ready : .disabled
            if enabled {
                if let message = serverErrors[name] {
                    status = .failed(message)
                }
                let raw = listedTools[name] ?? []
                for item in raw {
                    let key = Self.toolKey(server: name, tool: item.name)
                    let exposed = exposedByServer[name]?[item.name]
                        ?? AppMCPConfigurationSnapshot.exposedName(server: name, tool: item.name)
                    if reserved.contains(exposed) { continue }
                    let tool = AppMCPTool(
                        server: name, originalName: item.name, exposedName: exposed,
                        description: item.description, inputSchema: item.inputSchema)
                    tools.append(AppMCPToolSnapshot(
                        server: name, tool: tool,
                        isEnabled: !persisted.disabledTools.contains(key),
                        isAlwaysAllowed: persisted.allowedTools.contains(key)))
                }
            }
            let allowed = (listedTools[name] ?? []).compactMap { item -> String? in
                let key = Self.toolKey(server: name, tool: item.name)
                return persisted.allowedTools.contains(key) ? exposedByServer[name]?[item.name] : nil
            }.sorted()
            servers.append(AppMCPServerSnapshot(
                name: name, command: config.command, args: config.arguments,
                isEnabled: enabled, status: status, tools: tools,
                allowedTools: allowed))
        }
        return AppMCPConfigurationSnapshot(configPath: path, configError: nil, servers: servers)
    }

    /// After a change that takes something away, `narrowing` removes the file
    /// if it can't be written, as on a full disk. Servers and approvals are
    /// then off when TUFF opens again, where the old file would bring back
    /// what the user just turned off.
    private func persistLocked(narrowing: Bool = false) {
        guard let stateURL else { return }
        let data = try? JSONEncoder().encode(persisted)
        try? FileManager.default.createDirectory(
            at: stateURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        do {
            if let data { try writeState(data, stateURL) }
        } catch {
            if narrowing { try? FileManager.default.removeItem(at: stateURL) }
        }
    }

    public func refresh() async {
        let (configs, error, closing) = stateLock.withLock {
            () -> ([String: AppMCPServerConfig], String?, [AppMCPConnection]) in
            let read = readConfigLocked()
            if read.error == nil {
                for name in persisted.servers.keys where read.servers[name] == nil {
                    persisted.servers.removeValue(forKey: name)
                    persisted.allowedTools = persisted.allowedTools.filter {
                        !$0.hasPrefix(name + "\u{0}")
                    }
                    persisted.disabledTools = persisted.disabledTools.filter {
                        !$0.hasPrefix(name + "\u{0}")
                    }
                }
                for (name, config) in read.servers {
                    let sig = Self.signature(for: config)
                    if let saved = persisted.servers[name], saved.signature != sig {
                        persisted.servers[name] = ServerState(signature: sig, enabled: false)
                        persisted.allowedTools = persisted.allowedTools.filter {
                            !$0.hasPrefix(name + "\u{0}")
                        }
                        persisted.disabledTools = persisted.disabledTools.filter {
                            !$0.hasPrefix(name + "\u{0}")
                        }
                    }
                }
                persistLocked()
            }
            serverErrors = [:]
            var removed: [AppMCPConnection] = []
            for name in connections.keys where read.servers[name] == nil
                || persisted.servers[name]?.enabled != true {
                if let connection = connections.removeValue(forKey: name) { removed.append(connection) }
                listedTools[name] = nil
            }
            for name in listingTasks.keys where read.servers[name] == nil
                || persisted.servers[name]?.enabled != true {
                listingTasks.removeValue(forKey: name)?.task.cancel()
            }
            snapshotCache = nil
            return (read.servers, read.error, removed)
        }
        for connection in closing { connection.shutdown() }
        guard error == nil else {
            stateLock.withLock { snapshotCache = buildSnapshotLocked() }
            return
        }
        let enabled: [(String, AppMCPServerConfig, String)] = stateLock.withLock {
            configs.compactMap { name, config in
                let sig = Self.signature(for: config)
                guard persisted.servers[name] == ServerState(signature: sig, enabled: true) else {
                    return nil
                }
                return (name, config, sig)
            }
        }.sorted { $0.0 < $1.0 }
        await withTaskGroup(of: (String, Result<[AppMCPRawTool], any Error>).self) { group in
            for (name, config, sig) in enabled {
                group.addTask { [self] in
                    do {
                        let tools = try await ensureListed(name: name, config: config, signature: sig)
                        return (name, .success(tools))
                    } catch {
                        if error is CancellationError { return (name, .failure(error)) }
                        let message = "\(error)"
                        stateLock.withLock {
                            serverErrors[name] = message
                            listedTools[name] = nil
                            snapshotCache = buildSnapshotLocked()
                        }
                        return (name, .failure(error))
                    }
                }
            }
            for await _ in group {}
        }
        stateLock.withLock { snapshotCache = buildSnapshotLocked() }
    }

    private func ensureListed(name: String, config: AppMCPServerConfig,
                              signature: String) async throws -> [AppMCPRawTool] {
        if let connection = stateLock.withLock({ connections[name] }),
           connection.signature == signature, !connection.isClosed {
            if let tools = stateLock.withLock({ listedTools[name] }) {
                return tools
            }
        }
        let task: Task<[AppMCPRawTool], any Error> = stateLock.withLock {
            if let existing = listingTasks[name], existing.signature == signature {
                return existing.task
            }
            let created = Task { [self] in
                try await self.startAndList(name: name, config: config, signature: signature)
            }
            listingTasks[name] = (signature, created)
            return created
        }
        let tools: [AppMCPRawTool]
        do {
            tools = try await awaitListingTask(task)
        } catch {
            if !Task.isCancelled {
                stateLock.withLock {
                    if listingTasks[name]?.signature == signature {
                        listingTasks[name] = nil
                    }
                }
            }
            throw error
        }
        stateLock.withLock {
            if listingTasks[name]?.signature == signature {
                listingTasks[name] = nil
            }
        }
        return tools
    }

    private func awaitListingTask(_ task: Task<[AppMCPRawTool], any Error>) async throws -> [AppMCPRawTool] {
        let box = ListingAwaitBox()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                box.setContinuation(continuation)
                Task {
                    do {
                        let tools = try await task.value
                        box.complete(returning: .success(tools))
                    } catch {
                        box.complete(returning: .failure(error))
                    }
                }
            }
        } onCancel: {
            box.cancel()
        }
    }

    private func startAndList(name: String, config: AppMCPServerConfig,
                              signature: String) async throws -> [AppMCPRawTool] {
        let stale = stateLock.withLock { () -> Bool in
            guard persisted.servers[name] == ServerState(signature: signature, enabled: true) else {
                persisted.allowedTools = persisted.allowedTools.filter { !$0.hasPrefix(name + "\u{0}") }
                persisted.disabledTools = persisted.disabledTools.filter { !$0.hasPrefix(name + "\u{0}") }
                persistLocked()
                snapshotCache = buildSnapshotLocked()
                return true
            }
            return false
        }
        if stale { throw AppMCPError.disabled(name) }
        guard let executable = resolveExecutable(config.command, config: config) else {
            throw AppMCPError.launchFailed("command not found: \(config.command)")
        }
        let environment = filteredEnvironment(for: config)
        let connection: AppMCPConnection
        do {
            connection = try await withTimeout(timeouts.initialize) {
                try await AppMCPConnection.start(
                    serverName: name, config: config, signature: signature,
                    environment: environment,
                    executable: URL(fileURLWithPath: executable),
                    timeouts: self.timeouts)
            }
        } catch let error as AppMCPError {
            throw error
        } catch {
            throw AppMCPError.launchFailed("\(error)")
        }
        let registration: (allowed: Bool, previous: AppMCPConnection?) = stateLock.withLock {
            let allowed = !Task.isCancelled
                && persisted.servers[name] == ServerState(signature: signature, enabled: true)
            guard allowed else { return (false, nil) }
            let previous = connections[name]
            connections[name] = connection
            return (true, previous)
        }
        registration.previous?.shutdown()
        guard registration.allowed else {
            connection.shutdown()
            if Task.isCancelled { throw CancellationError() }
            throw AppMCPError.disabled(name)
        }
        do {
            let tools = try await connection.listTools()
            let stillAllowed = stateLock.withLock {
                guard persisted.servers[name] == ServerState(signature: signature, enabled: true),
                      !Task.isCancelled else { return false }
                listedTools[name] = tools
                serverErrors[name] = nil
                snapshotCache = buildSnapshotLocked()
                return true
            }
            guard stillAllowed else {
                let closing = stateLock.withLock {
                    connections[name] === connection ? connections.removeValue(forKey: name) : nil
                }
                closing?.shutdown()
                if Task.isCancelled { throw CancellationError() }
                throw AppMCPError.disabled(name)
            }
            return tools
        } catch {
            let closing = stateLock.withLock { () -> AppMCPConnection? in
                listedTools[name] = nil
                return connections[name] === connection ? connections.removeValue(forKey: name) : nil
            }
            closing?.shutdown()
            throw error
        }
    }

    private func filteredEnvironment(for config: AppMCPServerConfig) -> [String: String] {
        var environment: [String: String] = [:]
        for key in Self.passedEnvironmentKeys {
            if let value = processEnvironment[key] { environment[key] = value }
        }
        for (key, value) in config.environment { environment[key] = value }
        if config.environment["PATH"] == nil {
            var path = environment["PATH"] ?? "/usr/bin:/bin"
            let parts = path.split(separator: ":").map(String.init)
            for directory in ["/opt/homebrew/bin", "/usr/local/bin"] where !parts.contains(directory) {
                path += ":" + directory
            }
            environment["PATH"] = path
        }
        return environment
    }

    private func resolveExecutable(_ command: String, config: AppMCPServerConfig) -> String? {
        if command.contains("/") {
            return executableExists(command) ? command : nil
        }
        var directories: [String] = []
        if let configured = config.environment["PATH"] {
            directories += configured.split(separator: ":").map(String.init)
        }
        if let path = processEnvironment["PATH"] {
            directories += path.split(separator: ":").map(String.init)
        }
        directories += ["/opt/homebrew/bin", "/usr/local/bin"]
        for directory in directories {
            let candidate = directory.hasSuffix("/") ? directory + command : directory + "/" + command
            if executableExists(candidate) { return candidate }
        }
        return nil
    }

    private func withTimeout<T: Sendable>(_ seconds: TimeInterval,
                                          _ operation: @escaping @Sendable () async throws -> T) async throws -> T {
        try await withThrowingTaskGroup(of: T?.self) { group in
            group.addTask { try await operation() }
            group.addTask {
                try? await Task.sleep(for: .seconds(seconds))
                return nil
            }
            guard let first = try await group.next() ?? nil else {
                group.cancelAll()
                throw AppMCPError.timeout("request")
            }
            group.cancelAll()
            return first
        }
    }

    private func toolKeyLocked(forExposedName exposedName: String) -> String? {
        let entries = (snapshotCache ?? buildSnapshotLocked()).servers.flatMap(\.tools)
        guard let entry = entries.first(where: { $0.tool.exposedName == exposedName }) else { return nil }
        return Self.toolKey(server: entry.server, tool: entry.tool.originalName)
    }

    public func setServerEnabled(_ name: String, enabled: Bool) async {
        let closing: AppMCPConnection? = stateLock.withLock {
            let (configs, error) = readConfigLocked()
            guard error == nil, let config = configs[name] else { return nil }
            let sig = Self.signature(for: config)
            if let saved = persisted.servers[name], saved.signature != sig {
                persisted.allowedTools = persisted.allowedTools.filter {
                    !$0.hasPrefix(name + "\u{0}")
                }
                persisted.disabledTools = persisted.disabledTools.filter {
                    !$0.hasPrefix(name + "\u{0}")
                }
            }
            persisted.servers[name] = ServerState(signature: sig, enabled: enabled)
            serverErrors[name] = nil
            var removed: AppMCPConnection?
            if !enabled {
                removed = connections.removeValue(forKey: name)
                listedTools[name] = nil
                listingTasks.removeValue(forKey: name)?.task.cancel()
            }
            persistLocked(narrowing: !enabled)
            snapshotCache = buildSnapshotLocked()
            return removed
        }
        closing?.shutdown()
        guard enabled else { return }
        let target: (AppMCPServerConfig, String)? = stateLock.withLock {
            guard let config = readConfigLocked().servers[name],
                  persisted.servers[name] == ServerState(signature: Self.signature(for: config), enabled: true) else {
                return nil
            }
            return (config, Self.signature(for: config))
        }
        guard let (config, sig) = target else { return }
        do {
            _ = try await ensureListed(name: name, config: config, signature: sig)
        } catch {
            if error is CancellationError { return }
            let message = "\(error)"
            stateLock.withLock {
                serverErrors[name] = message
                snapshotCache = buildSnapshotLocked()
            }
            return
        }
        stateLock.withLock { snapshotCache = buildSnapshotLocked() }
    }

    public func setToolEnabled(_ exposedName: String, enabled: Bool) {
        stateLock.withLock {
            guard let key = toolKeyLocked(forExposedName: exposedName) else { return }
            if enabled {
                persisted.disabledTools.remove(key)
            } else {
                persisted.disabledTools.insert(key)
            }
            persistLocked(narrowing: !enabled)
            snapshotCache = buildSnapshotLocked()
        }
    }

    public func allowAlways(_ exposedName: String) {
        stateLock.withLock {
            guard let key = toolKeyLocked(forExposedName: exposedName) else { return }
            persisted.allowedTools.insert(key)
            persistLocked()
            snapshotCache = buildSnapshotLocked()
        }
    }

    public func revokeAllPermissions() {
        stateLock.withLock {
            persisted.allowedTools.removeAll()
            persistLocked(narrowing: true)
            snapshotCache = buildSnapshotLocked()
        }
    }

    public func call(_ exposedName: String, arguments: JSONValue,
                     webContentPresent: Bool = false,
                     conversationID: UUID? = nil,
                     isAllowed: @Sendable () async -> Bool = { true }) async throws -> String {
        try Task.checkCancellation()
        guard let tool = tool(forExposedName: exposedName) else {
            let entry = snapshot.servers.flatMap(\.tools).first { $0.tool.exposedName == exposedName }
            if entry != nil { throw AppMCPError.toolDisabled(exposedName) }
            throw AppMCPError.unknownTool(exposedName)
        }
        let key = Self.toolKey(server: tool.server, tool: tool.originalName)
        let (alreadyAllowed, asked) = stateLock.withLock {
            (persisted.allowedTools.contains(key), persisted.servers[tool.server])
        }
        // A page in this answer can contain text that drives an always-allowed
        // tool, and MCP servers run outside the sandbox. Ask again in that
        // case; the stored approval only covers answers without web content.
        let answered = !alreadyAllowed || webContentPresent
        if answered {
            let request = AppMCPApprovalRequest(
                server: tool.server, tool: exposedName,
                originalName: tool.originalName, arguments: arguments,
                conversationID: conversationID)
            let handler = stateLock.withLock { approvalHandler }
            let decision: AppMCPApprovalDecision
            if let handler {
                decision = await handler(request)
            } else {
                decision = .deny
            }
            if Task.isCancelled { throw CancellationError() }
            guard decision != .deny else {
                throw AppMCPError.denied(server: tool.server, tool: tool.originalName)
            }
            // The sheet can stay open for a long time. The answer covers the
            // server and tool it showed, not what has replaced them since.
            try stateLock.withLock {
                guard let asked, asked.enabled, persisted.servers[tool.server] == asked,
                      readConfigLocked().servers[tool.server].map(Self.signature(for:)) == asked.signature else {
                    throw AppMCPError.disabled(tool.server)
                }
                guard !persisted.disabledTools.contains(key) else { throw AppMCPError.toolDisabled(exposedName) }
                if decision == .alwaysAllow {
                    persisted.allowedTools.insert(key)
                    persistLocked()
                    snapshotCache = buildSnapshotLocked()
                }
            }
        }
        try Task.checkCancellation()
        let (connection, config): (AppMCPConnection?, AppMCPServerConfig?) = stateLock.withLock {
            (connections[tool.server], readConfigLocked().servers[tool.server])
        }
        guard let config else {
            throw AppMCPError.disabled(tool.server)
        }
        let sig = Self.signature(for: config)
        let current = stateLock.withLock {
            persisted.servers[tool.server] == ServerState(signature: sig, enabled: true)
        }
        if !current {
            let closing: AppMCPConnection? = stateLock.withLock {
                persisted.allowedTools = persisted.allowedTools.filter {
                    !$0.hasPrefix(tool.server + "\u{0}")
                }
                persisted.disabledTools = persisted.disabledTools.filter {
                    !$0.hasPrefix(tool.server + "\u{0}")
                }
                persistLocked()
                let removed = connections.removeValue(forKey: tool.server)
                listedTools[tool.server] = nil
                snapshotCache = buildSnapshotLocked()
                return removed
            }
            closing?.shutdown()
            throw AppMCPError.disabled(tool.server)
        }
        let active: AppMCPConnection
        if let connection, !connection.isClosed, connection.signature == sig {
            active = connection
        } else {
            do {
                _ = try await ensureListed(name: tool.server, config: config, signature: sig)
            } catch {
                if !(error is CancellationError) {
                    let message = "\(error)"
                    stateLock.withLock {
                        serverErrors[tool.server] = message
                        snapshotCache = buildSnapshotLocked()
                    }
                }
                throw error
            }
            try Task.checkCancellation()
            guard let reopened = stateLock.withLock({ connections[tool.server] }), reopened.signature == sig else {
                throw AppMCPError.serverStopped(tool.server)
            }
            active = reopened
        }
        // Starting the server again can take a while. Whatever the user turned
        // off or revoked meanwhile counts.
        guard await isAllowed() else { throw AppMCPError.disabled(tool.server) }
        try Task.checkCancellation()
        try stateLock.withLock {
            guard persisted.servers[tool.server] == ServerState(signature: sig, enabled: true) else {
                throw AppMCPError.disabled(tool.server)
            }
            guard !persisted.disabledTools.contains(key) else { throw AppMCPError.toolDisabled(exposedName) }
            guard answered || persisted.allowedTools.contains(key) else {
                throw AppMCPError.denied(server: tool.server, tool: tool.originalName)
            }
        }
        do {
            return try await active.callTool(name: tool.originalName, arguments: arguments)
        } catch {
            if case AppMCPError.nonTextResult = error { throw error }
            if case AppMCPError.toolFailed = error { throw error }
            if case AppMCPError.protocolError = error { throw error }
            let closing: AppMCPConnection? = stateLock.withLock {
                let removed = connections[tool.server] === active
                    ? connections.removeValue(forKey: tool.server) : nil
                if error is CancellationError { return removed }
                if case AppMCPError.timeout = error {} else {
                    serverErrors[tool.server] = "\(error)"
                }
                snapshotCache = buildSnapshotLocked()
                return removed
            }
            closing?.shutdown()
            throw error
        }
    }

    public func shutdown() {
        let closing: [AppMCPConnection] = stateLock.withLock {
            let all = Array(connections.values)
            connections.removeAll()
            for task in listingTasks.values { task.task.cancel() }
            listingTasks.removeAll()
            return all
        }
        for connection in closing { connection.shutdown() }
    }
}
