import Foundation
import Synchronization
import TUFFInferenceTypes

/// The operations tools run. Production wires the search provider, the page
/// reader and the local index; tests pass fixtures.
public struct AppSubagentResult: Sendable {
    public let report: String
    public let conversationID: UUID?
    public let rounds: [AppToolRound]

    public init(report: String, conversationID: UUID? = nil, rounds: [AppToolRound] = []) {
        self.report = report
        self.conversationID = conversationID
        self.rounds = rounds
    }
}

public struct AppSubagentContext: Sendable {
    public var hasLocalContext: Bool
    public var userText: String
    public var localTexts: [String]
    public var readableURLs: Set<String>
    public var takeUserQueryCandidate: @Sendable (String) -> Bool
    public var recordToolSeconds: @Sendable (Double) -> Void
    /// Child generation time, so it shows in the answer's stats.
    public var recordGenerationSeconds: @Sendable (Double) -> Void = { _ in }
    /// Child tool activity forwarded to the chat while the sub-agent runs.
    public var onActivity: @Sendable (AppToolActivity) async -> Void = { _ in }
    /// Adds the child's sources to the parent's list and returns the
    /// child-id to parent-id mapping used to rewrite citations.
    public var absorbSources: @Sendable ([AppSource]) -> [Int: Int] = { _ in [:] }
    /// Keeps the child's tool rounds with the call that started it.
    public var recordRounds: @Sendable ([AppToolRound]) -> Void = { _ in }
    /// Keeps the child conversation id associated with the call that started it.
    public var recordConversationID: @Sendable (UUID) -> Void = { _ in }
    /// Propagates local-context taint from the child back to the parent.
    public var markLocalContext: @Sendable () -> Void = {}
    /// Whether web content has entered the parent conversation.
    public var hasWebContent: Bool = false
    /// Propagates web-content taint from the child back to the parent.
    public var markWebContent: @Sendable () -> Void = {}
    /// Prefix for forwarded activity IDs so child and parent calls stay apart.
    public var activityPrefix: String = "subagent"

    public static func activityPrefix(callID: String) -> String { "\(callID)-sub" }
}

public struct AppCrossChatResult: Sendable {
    public let text: String
    public let summary: String
    public let referencedIDs: [UUID]

    public init(text: String, summary: String, referencedIDs: [UUID] = []) {
        self.text = text
        self.summary = summary
        self.referencedIDs = referencedIDs
    }
}

/// MCP calls that timed out, which may still have done their work, and ones
/// the user denied. Neither runs again in the same answer, whether the answer
/// or one of its sub-agents asks.
final class AppClosedMCPCalls: Sendable {
    private let calls = Mutex<[(name: String, arguments: JSONValue)]>([])
    func close(_ call: AppToolCall) { calls.withLock { $0.append((call.name, call.arguments)) } }
    func contains(_ call: AppToolCall) -> Bool {
        calls.withLock { $0.contains { $0.name == call.name && $0.arguments == call.arguments } }
    }
}

/// Made for one answer and shared with the sub-agents it starts.
public struct AppToolbox: Sendable {
    let closedMCPCalls = AppClosedMCPCalls()
    public var webSearch: @Sendable (_ query: String, _ count: Int) async throws -> AppWebSearchResponse
    public var readWebpage: @Sendable (_ url: URL) async throws -> AppWebPage
    public var searchFiles: @Sendable (_ query: String, _ count: Int) async throws -> [AppFilePassage]
    public var coding: @Sendable (AppValidatedToolCall) async throws -> String
    public var crossChat: @Sendable (AppValidatedToolCall) async throws -> AppCrossChatResult = { _ in
        throw AppToolValidationError("Cross-chat context is unavailable.")
    }
    public var subagent: @Sendable (_ task: String, _ context: AppSubagentContext) async throws -> String = { _, _ in
        throw AppToolValidationError("Sub-agents are unavailable.")
    }
    public var mcpTools: [AppMCPTool]
    public var callMCP: @Sendable (_ tool: AppMCPTool, _ arguments: JSONValue, _ hasWebContent: Bool) async throws -> String = { _, _, _ in
        throw AppMCPError.configuration("MCP tools are unavailable.")
    }

    public init(webSearch: @escaping @Sendable (String, Int) async throws -> AppWebSearchResponse,
                readWebpage: @escaping @Sendable (URL) async throws -> AppWebPage,
                searchFiles: @escaping @Sendable (String, Int) async throws -> [AppFilePassage],
                coding: @escaping @Sendable (AppValidatedToolCall) async throws -> String = { _ in throw AppToolValidationError("Workspace tools are unavailable.") },
                crossChat: @escaping @Sendable (AppValidatedToolCall) async throws -> AppCrossChatResult = { _ in throw AppToolValidationError("Cross-chat context is unavailable.") },
                mcpTools: [AppMCPTool] = [],
                callMCP: @escaping @Sendable (AppMCPTool, JSONValue, Bool) async throws -> String = { _, _, _ in throw AppMCPError.configuration("MCP tools are unavailable.") }) {
        self.webSearch = webSearch
        self.readWebpage = readWebpage
        self.searchFiles = searchFiles
        self.coding = coding
        self.crossChat = crossChat
        self.mcpTools = mcpTools
        self.callMCP = callMCP
    }
}

/// What the transcript shows while a tool runs and after it finishes.
public struct AppToolActivity: Equatable, Sendable, Identifiable {
    public enum State: String, Equatable, Sendable { case running, succeeded, failed, refused, cancelled }
    public let id: String
    public let name: String
    public let title: String
    public let detail: String
    public var state: State
    public var summary: String
    /// Bounded text returned to the model, available on demand in the UI.
    public var resultText: String = ""
    /// Child conversation linked to a `delegate_task` activity row.
    public var subagentConversationID: UUID?
    /// Other conversations referenced by a cross-chat activity row.
    public var referencedConversationIDs: [UUID] = []

    public static func title(for name: String) -> String {
        if name == AppToolCatalog.delegateTaskName { return "Running a sub-agent" }
        if AppMCPConfigurationSnapshot.isMCPToolName(name) { return "Calling an MCP tool" }
        return switch AppToolName(rawValue: name) {
        case .webSearch?: "Searching the web"
        case .readWebpage?: "Reading a web page"
        case .searchFiles?: "Searching your files"
        case .listFiles?: "Listing files"
        case .readFile?: "Reading a file"
        case .writeFile?: "Writing a file"
        case .editFile?: "Editing a file"
        case .deleteFile?: "Deleting a file"
        case .runCommand?: "Running a command"
        case .listChats?: "Listing other chats"
        case .searchChats?: "Searching other chats"
        case .readChat?: "Reading another chat"
        case nil: "Using a tool"
        }
    }
}

/// One answer's tool use: what has run, the sources it found, and the limits
/// still left. Owned by the task generating that answer; not shared.
public final class AppToolAnswerSession: @unchecked Sendable {
    public let capabilities: AppChatCapabilities
    public let limits: AppToolLimits
    private let toolbox: AppToolbox
    private var completedToolSeconds = 0.0
    private var activeToolStart: ContinuousClock.Instant?
    private var subagentWallSeconds = 0.0
    private var activeSubagentStart: ContinuousClock.Instant?
    private var subagentToolSeconds = 0.0
    public private(set) var subagentGenerationSeconds = 0.0
    private var delegateTasks = 0
    private var subagentRounds: [AppToolRound]?
    private var subagentConversationID: UUID?
    private static let maximumDelegateTasks = 3
    private let clock = ContinuousClock()

    public private(set) var rounds: [AppToolRound] = []
    public private(set) var sources: [AppSource] = []
    private var nextSourceID: Int
    private var webRequests = 0
    private var fileSearches = 0
    private var consecutiveRefusedRounds = 0
    private var failedCodingCalls: [AppToolCall] = []
    /// URLs the model may read: those search returned and those the user
    /// wrote. A page's own links are not added, so retrieved text cannot send
    /// the reader somewhere new.
    private var readableURLs: Set<String>
    /// Local text the model has seen in this answer. A web query that copies
    /// a long run of it is refused, so file contents are not sent to a
    /// search provider.
    private var localTexts: [String] = []
    private var hasLocalContext: Bool
    private var hasWebContent: Bool
    private let userText: String
    private let markParentLocalContext: (@Sendable () -> Void)?
    private let markParentWebContent: (@Sendable () -> Void)?
    /// Search texts the user wrote as the whole message, a whole line or a
    /// quoted phrase. Each may be sent once after local context exists.
    private var userQueryCandidates: Set<String>
    private let takeUserQueryCandidateOverride: (@Sendable (String) -> Bool)?
    private static let minimumUserQueryCharacters = 4

    public init(capabilities: AppChatCapabilities, limits: AppToolLimits = .standard,
                toolbox: AppToolbox, firstSourceID: Int = 1, userText: String,
                hasLocalContext: Bool = false, hasWebContent: Bool = false,
                localTexts: [String] = [], readableURLs: Set<String> = [],
                takeUserQueryCandidate: (@Sendable (String) -> Bool)? = nil,
                markParentLocalContext: (@Sendable () -> Void)? = nil,
                markParentWebContent: (@Sendable () -> Void)? = nil) {
        self.capabilities = capabilities
        self.limits = limits
        self.toolbox = toolbox
        self.hasLocalContext = hasLocalContext
        self.hasWebContent = hasWebContent
        self.localTexts = localTexts
        self.userText = userText
        self.markParentLocalContext = markParentLocalContext
        self.markParentWebContent = markParentWebContent
        self.userQueryCandidates = Self.userQueryCandidates(in: userText)
        self.takeUserQueryCandidateOverride = takeUserQueryCandidate
        self.nextSourceID = max(1, firstSourceID)
        self.readableURLs = readableURLs.union(Self.urls(in: userText).map(Self.normalized))
    }

    private func taintLocalContext() {
        hasLocalContext = true
        markParentLocalContext?()
    }

    private func taintWebContent() {
        hasWebContent = true
        markParentWebContent?()
    }

    public var elapsedSeconds: Double {
        var total = completedToolSeconds
        if let activeToolStart {
            let elapsed = clock.now - activeToolStart
            total += Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        }
        var subagentWall = subagentWallSeconds
        if let activeSubagentStart {
            let elapsed = clock.now - activeSubagentStart
            subagentWall += Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        }
        return max(0, total - subagentWall + subagentToolSeconds)
    }

    /// The model has used its rounds, or keeps making calls that are refused:
    /// the next generation is told to answer.
    public var mustAnswer: Bool {
        rounds.count >= limits.maximumToolRounds || consecutiveRefusedRounds >= 2
            || elapsedSeconds >= limits.maximumToolSeconds
    }

    /// Runs one round's calls in order. Calls beyond the per-round limit, or
    /// after the model has used its rounds, are refused without running.
    /// `characterBudget` is the total result text the context can still take.
    public func execute(calls: [AppToolCall], thinking: String?, content: String,
                        characterBudget: Int,
                        onActivity: @escaping @Sendable (AppToolActivity) async -> Void) async -> AppToolRound {
        activeToolStart = clock.now
        defer {
            completedToolSeconds += {
                guard let activeToolStart else { return 0.0 }
                let elapsed = clock.now - activeToolStart
                return Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
            }()
            activeToolStart = nil
        }
        var round = AppToolRound(thinking: thinking?.isEmpty == false ? thinking : nil,
                                 content: content, calls: calls)
        let answering = mustAnswer
        let contextFull = characterBudget < limits.minimumResultCharacters * max(1, calls.count)
        let perCall = max(limits.minimumResultCharacters,
                          min(limits.maximumResultCharacters, characterBudget / max(1, calls.count)))
        for (index, call) in calls.enumerated() {
            var activity = AppToolActivity(
                id: call.id, name: call.name, title: AppToolActivity.title(for: call.name),
                detail: Self.detail(for: call), state: .running, summary: "")
            let result: AppToolResult
            if Task.isCancelled {
                result = .init(callID: call.id, name: call.name, status: .cancelled,
                               modelText: "Stopped by the user.", summary: "Stopped")
            } else if answering {
                result = refused(call, "Tool limit reached. Answer now with the information you already have.")
            } else if contextFull {
                result = refused(call, "The context is nearly full. Answer now with the information you already have.")
            } else if index >= limits.maximumCallsPerRound {
                result = refused(call, "Only \(limits.maximumCallsPerRound) tool calls run per step. Make this call again later if you still need it.")
            } else {
                await onActivity(activity)
                result = await run(call, characterLimit: perCall, onActivity: onActivity)
            }
            activity.state = switch result.status {
            case .succeeded: .succeeded
            case .failed: .failed
            case .refused: .refused
            case .cancelled: .cancelled
            }
            activity.summary = result.summary
            activity.resultText = result.modelText
            activity.subagentConversationID = result.subagentConversationID
            activity.referencedConversationIDs = result.referencedConversationIDs ?? []
            await onActivity(activity)
            round.results.append(result)
        }
        let allRefused = !round.results.isEmpty
            && round.results.allSatisfy { $0.status == .refused }
        consecutiveRefusedRounds = allRefused ? consecutiveRefusedRounds + 1 : 0
        rounds.append(round)
        return round
    }

    private func refused(_ call: AppToolCall, _ reason: String) -> AppToolResult {
        AppToolResult(callID: call.id, name: call.name, status: .refused,
                      modelText: "Not run: \(reason)", summary: reason)
    }

    private func run(_ call: AppToolCall, characterLimit: Int,
                     onActivity: @escaping @Sendable (AppToolActivity) async -> Void) async -> AppToolResult {
        let validated: AppValidatedToolCall
        do {
            validated = try AppToolCatalog.validate(call, capabilities: capabilities, mcpTools: toolbox.mcpTools)
        } catch {
            return refused(call, "\(error)")
        }
        if elapsedSeconds >= limits.maximumToolSeconds {
            return refused(call, "The time allowed for tools in one answer is used up.")
        }
        let isCoding: Bool
        switch validated {
        case .listFiles, .readFile, .writeFile, .editFile, .deleteFile, .runCommand: isCoding = true
        default: isCoding = false
        }
        if isCoding, failedCodingCalls.contains(where: {
            $0.name == call.name && $0.arguments == call.arguments
        }) {
            return refused(call, "This identical workspace call already failed. Inspect the error and change the approach before retrying.")
        }
        if toolbox.closedMCPCalls.contains(call) {
            return refused(call, "This identical call timed out or was denied. Do not repeat it. Continue without it.")
        }
        do {
            switch validated {
            case .webSearch(let query, let count):
                guard webRequests < limits.maximumWebRequests else {
                    return refused(call, "The web request limit for this answer is reached.")
                }
                if hasLocalContext {
                    let allowed = takeUserQueryCandidateOverride?(query)
                        ?? (userQueryCandidates.remove(query) != nil)
                    guard allowed else {
                        return refused(call, "This chat contains local files or images. To search the web, write the exact search terms as your whole message, on a line of their own, or in double quotes. Each phrase can be used once. TUFF does not send model-derived queries from local material.")
                    }
                }
                if let copied = copiedLocalText(in: query) {
                    return refused(call, "The query repeats text from the user's files (\"\(copied)...\"). File contents are not sent to search providers.")
                }
                webRequests += 1
                // Before the call: an error can carry the site's words too.
                taintWebContent()
                let response = try await toolbox.webSearch(query, count)
                return searchResult(call, query: query, response: response,
                                    characterLimit: characterLimit)
            case .readWebpage(let url):
                guard webRequests < limits.maximumWebRequests else {
                    return refused(call, "The web request limit for this answer is reached.")
                }
                guard readableURLs.contains(Self.normalized(url)) else {
                    return refused(call, "Only pages returned by web_search or written by the user can be read.")
                }
                webRequests += 1
                taintWebContent()
                let page = try await toolbox.readWebpage(url)
                return pageResult(call, requested: url, page: page, characterLimit: characterLimit)
            case .searchFiles(let query, let count):
                guard fileSearches < limits.maximumFileSearches else {
                    return refused(call, "The file search limit for this answer is reached.")
                }
                fileSearches += 1
                let passages = try await toolbox.searchFiles(query, count)
                if !passages.isEmpty { taintLocalContext() }
                return fileResult(call, query: query, passages: passages,
                                  characterLimit: characterLimit)
            case .listFiles, .readFile, .writeFile, .editFile, .deleteFile, .runCommand:
                let text = try await toolbox.coding(validated)
                switch validated {
                case .writeFile, .editFile, .deleteFile, .runCommand: failedCodingCalls.removeAll()
                default: break
                }
                taintLocalContext()
                if case .runCommand = validated, capabilities.commandNetwork {
                    taintWebContent()
                }
                localTexts.append(text)
                let limited = String(text.prefix(characterLimit))
                return .init(callID: call.id, name: call.name, status: .succeeded,
                             modelText: limited + (text.count > characterLimit ? "\n[Output truncated.]" : ""),
                             summary: "Completed")
            case .listChats, .searchChats, .readChat:
                let cross = try await toolbox.crossChat(validated)
                taintLocalContext()
                // Other chats may contain quoted web content.
                taintWebContent()
                localTexts.append(cross.text)
                let limited = String(cross.text.prefix(characterLimit))
                return .init(callID: call.id, name: call.name, status: .succeeded,
                             modelText: limited + (cross.text.count > characterLimit ? "\n[Output truncated.]" : ""),
                             summary: cross.summary,
                             referencedConversationIDs: cross.referencedIDs.isEmpty ? nil : cross.referencedIDs)
            case .mcp(let tool, let arguments):
                let text = try await toolbox.callMCP(tool, arguments, hasWebContent)
                taintLocalContext()
                // External MCP tools can return untrusted web/remote content.
                taintWebContent()
                localTexts.append(text)
                let limited = String(text.prefix(characterLimit))
                return .init(callID: call.id, name: call.name, status: .succeeded,
                             modelText: limited + (text.count > characterLimit ? "\n[Output truncated.]" : ""),
                             summary: "MCP: \(tool.originalName)")
            case .delegateTask(let task):
                guard delegateTasks < Self.maximumDelegateTasks else {
                    return refused(call, "At most \(Self.maximumDelegateTasks) sub-agent tasks can run per answer.")
                }
                delegateTasks += 1
                subagentRounds = nil
                subagentConversationID = nil
                let context = AppSubagentContext(
                    hasLocalContext: hasLocalContext,
                    userText: userText,
                    localTexts: localTexts,
                    readableURLs: readableURLs,
                    takeUserQueryCandidate: { [weak self] query in
                        guard let self else { return false }
                        if let take = self.takeUserQueryCandidateOverride { return take(query) }
                        return self.userQueryCandidates.remove(query) != nil
                    },
                    recordToolSeconds: { [weak self] seconds in
                        self?.subagentToolSeconds += seconds
                    },
                    recordGenerationSeconds: { [weak self] seconds in
                        self?.subagentGenerationSeconds += seconds
                    },
                    onActivity: onActivity,
                    absorbSources: { [weak self] childSources in
                        self?.absorb(childSources) ?? [:]
                    },
                    recordRounds: { [weak self] rounds in
                        self?.subagentRounds = rounds
                    },
                    recordConversationID: { [weak self] id in
                        self?.subagentConversationID = id
                    },
                    markLocalContext: { [weak self] in
                        self?.taintLocalContext()
                    },
                    hasWebContent: hasWebContent,
                    markWebContent: { [weak self] in
                        self?.taintWebContent()
                    },
                    activityPrefix: AppSubagentContext.activityPrefix(callID: call.id))
                activeSubagentStart = clock.now
                defer {
                    if let activeSubagentStart {
                        let elapsed = clock.now - activeSubagentStart
                        subagentWallSeconds += Double(elapsed.components.seconds)
                            + Double(elapsed.components.attoseconds) / 1e18
                    }
                    activeSubagentStart = nil
                }
                let report = try await toolbox.subagent(task, context)
                if !report.isEmpty {
                    localTexts.append(report)
                }
                let limited = String(report.prefix(characterLimit))
                return .init(
                    callID: call.id, name: call.name, status: .succeeded,
                    modelText: limited + (report.count > characterLimit ? "\n[Output truncated.]" : ""),
                    summary: "Sub-agent finished",
                    subagentRounds: subagentRounds,
                    subagentConversationID: subagentConversationID)
            }
        } catch is CancellationError {
            return .init(callID: call.id, name: call.name, status: .cancelled,
                         modelText: "Stopped by the user.", summary: "Stopped",
                         subagentRounds: call.name == AppToolCatalog.delegateTaskName ? subagentRounds : nil,
                         subagentConversationID: call.name == AppToolCatalog.delegateTaskName ? subagentConversationID : nil)
        } catch AppHTTPError.cancelled, AppWebSearchError.transport(_, .cancelled),
                AppWebPageError.transport(.cancelled) {
            return .init(callID: call.id, name: call.name, status: .cancelled,
                         modelText: "Stopped by the user.", summary: "Stopped")
        } catch let failure as AppCommandFailure {
            failedCodingCalls.append(call)
            taintLocalContext()
            if capabilities.commandNetwork { taintWebContent() }
            let text = failure.description
            localTexts.append(text)
            let limited = String(text.prefix(characterLimit))
            return .init(callID: call.id, name: call.name, status: .failed,
                         modelText: limited + (text.count > characterLimit ? "\n[Output truncated.]" : ""),
                         summary: failure.summary)
        } catch let error as AppMCPError {
            switch error {
            case .timeout, .denied: toolbox.closedMCPCalls.close(call)
            default: break
            }
            taintLocalContext()
            taintWebContent()
            let text = "Failed: \(error)"
            localTexts.append(text)
            let limited = String(text.prefix(characterLimit))
            let summary = String(error.description.prefix(200))
            return .init(callID: call.id, name: call.name, status: .failed,
                         modelText: limited + (text.count > characterLimit ? "\n[Output truncated.]" : ""),
                         summary: summary)
        } catch {
            switch validated {
            case .listFiles, .readFile, .writeFile, .editFile, .deleteFile, .runCommand,
                 .listChats, .searchChats, .readChat, .mcp:
                failedCodingCalls.append(call)
                taintLocalContext()
            case .webSearch, .readWebpage, .searchFiles, .delegateTask: break
            }
            let message = "\(error)"
            return .init(callID: call.id, name: call.name, status: .failed,
                         modelText: "Failed: \(message) No information was retrieved; do not invent any.",
                         summary: message,
                         subagentRounds: call.name == AppToolCatalog.delegateTaskName ? subagentRounds : nil,
                         subagentConversationID: call.name == AppToolCatalog.delegateTaskName ? subagentConversationID : nil)
        }
    }

    private func absorb(_ childSources: [AppSource]) -> [Int: Int] {
        var mapping: [Int: Int] = [:]
        for child in childSources {
            if let existing = sources.first(where: {
                $0.kind == child.kind && $0.url == child.url && $0.filePath == child.filePath && $0.location == child.location
            }) {
                mapping[child.id] = existing.id
            } else {
                let added = addSource { id in
                    AppSource(id: id, kind: child.kind, title: child.title,
                              url: child.url, filePath: child.filePath, page: child.page,
                              location: child.location, excerpt: child.excerpt, origin: child.origin)
                }
                mapping[child.id] = added.id
            }
        }
        return mapping
    }

    // MARK: Results

    private func addSource(_ make: (Int) -> AppSource) -> AppSource {
        let source = make(nextSourceID)
        nextSourceID += 1
        sources.append(source)
        return source
    }

    private func searchResult(_ call: AppToolCall, query: String, response: AppWebSearchResponse,
                              characterLimit: Int) -> AppToolResult {
        var lines: [String] = []
        var ids: [Int] = []
        var remaining = characterLimit
        for result in response.results {
            let key = Self.normalized(result.url)
            readableURLs.insert(key)
            let existing = sources.first { $0.kind == .web && $0.url.flatMap(URL.init(string:)).map(Self.normalized) == key }
            let source = existing ?? addSource { id in
                AppSource(id: id, kind: .web, title: result.title, url: result.url.absoluteString,
                          excerpt: result.excerpt, origin: response.provider.displayName)
            }
            let block = "[\(source.id)] \(result.title)\n\(result.url.absoluteString)\n\(result.excerpt)"
            guard block.count <= remaining || lines.isEmpty else { break }
            lines.append(String(block.prefix(remaining)))
            remaining -= block.count + 2
            ids.append(source.id)
        }
        let text = "Web results from \(response.provider.displayName) for \"\(query)\":\n\n"
            + lines.joined(separator: "\n\n")
        return AppToolResult(callID: call.id, name: call.name, status: .succeeded,
                             modelText: text,
                             summary: "\(ids.count) result\(ids.count == 1 ? "" : "s") from \(response.provider.displayName)",
                             sourceIDs: ids)
    }

    private func pageResult(_ call: AppToolCall, requested: URL, page: AppWebPage,
                            characterLimit: Int) -> AppToolResult {
        let title = page.title ?? page.finalURL.host ?? requested.absoluteString
        let header = "\(title)\n\(page.finalURL.absoluteString)\n"
        let room = max(0, characterLimit - header.count - 16)
        let excerpt = page.text.count > room
            ? String(page.text.prefix(room)) + "\n[Page text cut at \(room) of \(page.text.count) characters.]"
            : page.text
        let key = Self.normalized(requested)
        let source: AppSource
        if let index = sources.firstIndex(where: { $0.kind == .web && $0.url.flatMap(URL.init(string:)).map(Self.normalized) == key }) {
            // The page replaces the search snippet as what the answer used.
            let old = sources[index]
            source = AppSource(id: old.id, kind: .web, title: old.title, url: old.url,
                               excerpt: excerpt, origin: old.origin)
            sources[index] = source
        } else {
            source = addSource { id in
                AppSource(id: id, kind: .web, title: title, url: page.finalURL.absoluteString,
                          excerpt: excerpt, origin: "Web page")
            }
        }
        return AppToolResult(callID: call.id, name: call.name, status: .succeeded,
                             modelText: "[\(source.id)] \(header)\(excerpt)",
                             summary: "Read \(page.finalURL.host ?? title)",
                             sourceIDs: [source.id])
    }

    private func fileResult(_ call: AppToolCall, query: String, passages: [AppFilePassage],
                            characterLimit: Int) -> AppToolResult {
        guard !passages.isEmpty else {
            return AppToolResult(callID: call.id, name: call.name, status: .succeeded,
                                 modelText: "No local files matched \"\(query)\".",
                                 summary: "No matching files")
        }
        var blocks: [String] = []
        var ids: [Int] = []
        let perPassage = max(200, characterLimit / passages.count - 80)
        for passage in passages {
            let text = passage.text.count > perPassage
                ? String(passage.text.prefix(perPassage)) + "..." : passage.text
            localTexts.append(passage.text)
            let label = [passage.displayName, passage.location].compactMap { $0 }
                .joined(separator: ", ")
            let source = addSource { id in
                AppSource(id: id, kind: .file, title: passage.displayName,
                          filePath: passage.filePath, page: passage.page,
                          location: passage.location, excerpt: text, origin: "Local files")
            }
            blocks.append("[\(source.id)] \(label)\n\(text)")
            ids.append(source.id)
        }
        let files = Set(passages.map(\.filePath)).count
        return AppToolResult(callID: call.id, name: call.name, status: .succeeded,
                             modelText: "Local file results for \"\(query)\":\n\n"
                                + blocks.joined(separator: "\n\n"),
                             summary: "\(passages.count) passage\(passages.count == 1 ? "" : "s") from \(files) file\(files == 1 ? "" : "s")",
                             sourceIDs: ids)
    }

    // MARK: Guards

    /// The first 40 characters of a run of at least 48 that `query` copies
    /// from local text this answer has seen, ignoring case and spacing.
    func copiedLocalText(in query: String) -> String? {
        let normalizedQuery = AppHTML.collapse(query.lowercased())
        let window = 48
        guard normalizedQuery.count >= window, !localTexts.isEmpty else { return nil }
        let haystacks = localTexts.map { AppHTML.collapse($0.lowercased()) }
        let characters = Array(normalizedQuery)
        for start in 0...(characters.count - window) {
            let piece = String(characters[start..<(start + window)])
            if haystacks.contains(where: { $0.contains(piece) }) {
                return String(piece.prefix(40))
            }
        }
        return nil
    }

    static func normalized(_ url: URL) -> String {
        guard var components = URLComponents(url: url, resolvingAgainstBaseURL: false) else {
            return url.absoluteString
        }
        components.fragment = nil
        components.scheme = components.scheme?.lowercased()
        components.host = components.host?.lowercased()
        if components.path.isEmpty { components.path = "/" }
        return components.string ?? url.absoluteString
    }

    /// The whole message, each whole line and each double-quoted phrase that
    /// is long enough to be a deliberate search.
    static func userQueryCandidates(in text: String) -> Set<String> {
        var found: Set<String> = []
        func add(_ raw: String) {
            let value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if value.count >= minimumUserQueryCharacters, value.count <= AppToolCatalog.maximumQueryCharacters {
                found.insert(value)
            }
        }
        add(text)
        for line in text.split(whereSeparator: \.isNewline) { add(String(line)) }
        let quoted = [("\"", "\""), ("\u{201C}", "\u{201D}")]
        for (open, close) in quoted {
            var rest = Substring(text)
            while let start = rest.range(of: open) {
                let after = rest[start.upperBound...]
                guard let end = after.range(of: close) else { break }
                add(String(after[..<end.lowerBound]))
                rest = after[end.upperBound...]
            }
        }
        return found
    }

    static func urls(in text: String) -> [URL] {
        guard let detector = try? NSDataDetector(types: NSTextCheckingResult.CheckingType.link.rawValue)
        else { return [] }
        return detector.matches(in: text, range: NSRange(text.startIndex..., in: text))
            .compactMap(\.url)
            .filter { ["http", "https"].contains($0.scheme?.lowercased() ?? "") }
    }

    public static func detail(for call: AppToolCall) -> String {
        guard case .object(let arguments) = call.arguments else { return "" }
        let value: String?
        switch arguments["task"] ?? arguments["query"] ?? arguments["url"] ?? arguments["path"] ?? arguments["command"] ?? arguments["chat_id"] {
        case .string(let text)?: value = text
        default: value = nil
        }
        guard let value else { return "" }
        return value.count > 120 ? String(value.prefix(120)) + "..." : value
    }
}
