import Foundation
import Testing
@testable import TUFFAppCore
import TUFFInferenceTypes

@Suite("Agent 14.0.0: delete, cross-chat, sidebar state & tree")
struct AppAgent14Tests {
    @Test("Archive v3 loads unchanged and v4 saves sidebar state and sub-agent links")
    func archiveMigrationAndTree() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-archive-14-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let repo = AppConversationRepository(rootURL: dir)
        let parentID = UUID()
        let v3JSON = """
        {
          "schemaVersion": 3,
          "selectedConversationID": "\(parentID.uuidString)",
          "conversations": [
            {
              "id": "\(parentID.uuidString)",
              "title": "Legacy chat",
              "modelID": "gemma4-26b-a4b",
              "createdAt": "2026-12-01T10:00:00Z",
              "updatedAt": "2026-12-01T10:05:00Z",
              "turns": [
                { "id": "\(UUID().uuidString)", "prompt": "Hello", "response": "Hi there" }
              ]
            }
          ]
        }
        """
        try Data(v3JSON.utf8).write(to: repo.archiveURL)

        let loaded = try repo.load()
        #expect(loaded.conversations.count == 1)
        #expect(loaded.conversations[0].title == "Legacy chat")
        #expect(loaded.conversations[0].sidebarState == .settled)
        #expect(loaded.conversations[0].parentConversationID == nil)

        var updated = loaded
        updated.conversations[0].sidebarState = .done
        let child = AppConversationRecord(
            title: "Check build",
            modelID: "gemma4-26b-a4b",
            turns: [AppPersistedChatTurn(prompt: "Run checks", response: "Passed")],
            sidebarState: .settled,
            parentConversationID: parentID,
            subagentStatus: .finished)
        updated.conversations.append(child)
        #expect(updated.requiredSchemaVersion == 4)
        try repo.save(updated)

        let reloaded = try repo.load()
        #expect(reloaded.schemaVersion == 4)
        #expect(reloaded.conversations.first(where: { $0.id == parentID })?.sidebarState == .done)
        #expect(reloaded.conversations.first(where: { $0.id == child.id })?.parentConversationID == parentID)
        #expect(reloaded.conversations.first(where: { $0.id == child.id })?.subagentStatus == .finished)
    }

    @Test("delete_file removes regular file, refuses directories, and review mode defers deletion")
    func workspaceDeleteAndReview() throws {
        let rawRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-ws-14-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: rawRoot.appendingPathComponent("sub"), withIntermediateDirectories: true)
        let rootPath = try #require(canonicalPath(rawRoot.path))
        let root = URL(fileURLWithPath: rootPath, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let target = root.appendingPathComponent("temp.txt")
        try Data("line1\nline2\n".utf8).write(to: target)

        let files = AppWorkspaceFiles(root: root.path)
        let listing = try files.list(".")
        #expect(listing.contains("sub/"))
        #expect(listing.contains("temp.txt"))

        #expect(throws: Error.self) { try files.delete("sub") }

        var review = AppWorkspaceReview()
        _ = try review.proposeDelete(root: root.path, path: "temp.txt")
        #expect(FileManager.default.fileExists(atPath: target.path))
        #expect(review.edits.count == 1)
        #expect(review.edits[0].isDeletion == true)
        let diff = review.edits[0].diff()
        #expect(diff.allSatisfy { $0.kind == .removed })

        try review.resolve(review.edits[0].id, apply: true)
        #expect(!FileManager.default.fileExists(atPath: target.path))
    }

    @Test("Cross-chat tools are gated by capability and return bounded results")
    @MainActor
    func crossChatContextGating() async throws {
        let store = AppConversationStore()
        store.recordCompletedTurn(
            AppChatTurn(prompt: "Pick a release name", response: "We picked Granite Harbor."),
            attachments: [], modelID: "gemma4-26b-a4b")
        let firstID = try #require(store.selectedConversationID)
        store.startNewConversation(modelID: "gemma4-26b-a4b")
        let currentID = try #require(store.selectedConversationID)

        let listCall = AppToolCall(id: "c1", name: "list_chats", arguments: .object([:]))
        #expect(throws: AppToolValidationError.self) {
            try AppToolCatalog.validate(listCall, capabilities: .none)
        }

        let validated = try AppToolCatalog.validate(listCall, capabilities: AppChatCapabilities(crossChatContext: true))
        #expect(validated == .listChats(limit: 12))

        let listed = store.listOtherChats(excluding: currentID, limit: 10)
        #expect(listed.referencedIDs == [firstID])

        let searched = store.searchOtherChats(query: "Granite", excluding: currentID, limit: 5)
        #expect(searched.referencedIDs == [firstID])
        #expect(searched.text.contains("Granite Harbor"))

        let read = store.readOtherChat(id: firstID, excluding: currentID, turnLimit: 5)
        #expect(read.text.contains("We picked Granite Harbor."))
    }

    @Test("Deleting parent conversation cascades to its sub-agent children")
    @MainActor
    func deleteParentCascadesChildren() {
        let store = AppConversationStore()
        store.recordCompletedTurn(
            AppChatTurn(prompt: "Parent", response: "Done"),
            attachments: [], modelID: "gemma4-26b-a4b")
        let parentID = store.selectedConversationID!
        let childID = store.createSubagentConversation(
            parentID: parentID, task: "Child task", modelID: "gemma4-26b-a4b", capabilities: .none)
        #expect(store.children(of: parentID).map(\.id) == [childID])
        #expect(store.topLevelConversations.map(\.id) == [parentID])

        store.deleteConversation(id: parentID)
        #expect(store.conversations.isEmpty)
    }

    @Test("Stale running sub-agent status is cleared on archive reload")
    @MainActor
    func staleSubagentStatusClearedOnReload() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-stale-14-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let repo = AppConversationRepository(rootURL: dir)
        let parentID = UUID()
        let childID = UUID()
        let archive = AppConversationArchive(conversations: [
            AppConversationRecord(id: parentID, title: "Parent", modelID: "gemma4-26b-a4b"),
            AppConversationRecord(id: childID, title: "Child", modelID: "gemma4-26b-a4b",
                                  parentConversationID: parentID, subagentStatus: .running),
        ])
        try repo.save(archive)
        let store = AppConversationStore(repository: repo)
        #expect(store.conversations.first(where: { $0.id == childID })?.subagentStatus == .cancelled)
    }

    @Test("A late update from a stopped sub-agent leaves an edited chat alone")
    @MainActor
    func lateSubagentUpdateKeepsTheNewTurn() throws {
        let store = AppConversationStore()
        store.recordCompletedTurn(AppChatTurn(prompt: "Parent", response: "Done"), attachments: [], modelID: "m")
        let parentID = try #require(store.selectedConversationID)
        let childID = store.createSubagentConversation(
            parentID: parentID, task: "Child task", modelID: "m", capabilities: .none)
        store.setSubagentStatus(.cancelled, for: childID)

        // The stopped task's message is edited and sent again before the old
        // runner has finished unwinding.
        store.selectConversation(id: childID)
        let first = try #require(store.conversations.first { $0.id == childID }?.turns.first)
        _ = store.truncate(from: first.id)
        store.beginTurn(AppChatTurn(prompt: "Edited", response: ""), attachments: [], modelID: "m")
        store.setSubagentStatus(.running, for: childID)
        store.updateSubagentTurn(childID: childID, status: .cancelled, response: "old", thinking: "",
                                 toolRounds: [], sources: [])
        var child = try #require(store.conversations.first { $0.id == childID })
        #expect(child.turns.map(\.prompt) == ["Edited"])
        #expect(child.turns.map(\.response) == [""])
        #expect(child.subagentStatus == .running)
        store.completeTurn(response: "new", thinking: nil)
        child = try #require(store.conversations.first { $0.id == childID })
        #expect(child.turns.map(\.response) == ["new"])
    }

    @Test("A late update from a stopped sub-agent leaves a finished follow-up's status alone")
    @MainActor
    func lateSubagentUpdateKeepsTheFollowUpStatus() throws {
        let store = AppConversationStore()
        store.recordCompletedTurn(AppChatTurn(prompt: "Parent", response: "Done"), attachments: [], modelID: "m")
        let parentID = try #require(store.selectedConversationID)
        let childID = store.createSubagentConversation(
            parentID: parentID, task: "Child task", modelID: "m", capabilities: .none)
        store.selectConversation(id: childID)
        store.recordCompletedTurn(AppChatTurn(prompt: "More", response: "answer"), attachments: [], modelID: "m")
        store.setSubagentStatus(.finished, for: childID)
        store.updateSubagentTurn(childID: childID, status: .cancelled, response: "partial", thinking: "",
                                 toolRounds: [], sources: [])
        let child = try #require(store.conversations.first { $0.id == childID })
        #expect(child.turns.map(\.response) == ["partial", "answer"])
        #expect(child.subagentStatus == .finished)
    }

    @Test("Stop in a running sub-agent's chat stops the answer it works for")
    @MainActor
    func stopFromTheSubagentsOwnChat() async throws {
        let client = HangingChildClient()
        let model = makeAppModel(client: client)
        let folder = FileManager.default.temporaryDirectory
        model.modelPathText = folder.path
        model.loadState = .ready(modelDirectory: folder, loadSeconds: 1)
        model.subagentEnabled = true
        model.promptText = "Delegate it"
        model.run()
        let parentID = try #require(model.conversationStore.selectedConversationID)
        for _ in 0..<400 where !client.childIsRunning { try await Task.sleep(for: .milliseconds(5)) }
        let child = try #require(model.conversationStore.children(of: parentID).first)
        model.conversationStore.selectConversation(id: child.id)
        #expect(model.canCancel)
        model.cancel()
        for _ in 0..<400 where model.isRunning { try await Task.sleep(for: .milliseconds(5)) }
        #expect(!model.isRunning)
        #expect(model.conversationStore.children(of: parentID).first?.subagentStatus == .cancelled)
        client.finish()
    }

    @Test("Deleting a parent ends its sub-agents' sessions too")
    @MainActor
    func deletingAParentEndsChildSessions() async throws {
        let store = AppConversationStore(), client = FakePooledInferenceClient()
        store.recordCompletedTurn(AppChatTurn(prompt: "Parent", response: "Done"), attachments: [], modelID: "m")
        let parent = try #require(store.selectedConversation)
        let childID = store.createSubagentConversation(
            parentID: parent.id, task: "Child", modelID: "m", capabilities: .none)
        store.setSubagentStatus(.finished, for: childID)
        let sessions = Set([store.sessionID(for: parent.id), store.sessionID(for: childID)])
        let model = makeAppModel(client: client, conversationStore: store)
        model.deleteConversation(parent)
        for _ in 0..<200 where client.ended.count < 2 { try await Task.sleep(for: .milliseconds(5)) }
        #expect(Set(client.ended) == sessions)
    }

    @Test("Web content flag flows through sub-agents and cross-chat reads")
    func webContentPropagation() async throws {
        let sawWebFlag = RecorderFlag()
        let parentCaps = AppChatCapabilities(web: true, mcp: true, subagent: true, crossChatContext: true)
        let tool = AppMCPTool(server: "s", originalName: "t", exposedName: "mcp_s_t",
                              description: "d", inputSchema: .object(["type": .string("object")]))
        let toolbox = AppToolbox(
            webSearch: { _, _ in
                AppWebSearchResponse(provider: .duckDuckGo, results: [
                    AppWebResult(title: "Doc", url: URL(string: "https://example.com")!, excerpt: "hi")
                ])
            },
            readWebpage: { _ in throw AppToolValidationError("unused") },
            searchFiles: { _, _ in [] },
            crossChat: { _ in AppCrossChatResult(text: "Quoted page", summary: "Read", referencedIDs: []) },
            mcpTools: [tool],
            callMCP: { _, _, hasWeb in
                sawWebFlag.set(hasWeb)
                return "ok"
            })
        let session = AppToolAnswerSession(
            capabilities: parentCaps, toolbox: toolbox, userText: "search then call")
        _ = await session.execute(
            calls: [
                AppToolCall(id: "1", name: "list_chats", arguments: .object([:])),
                AppToolCall(id: "2", name: "mcp_s_t", arguments: .object([:])),
            ],
            thinking: nil, content: "", characterBudget: 4000) { _ in }
        #expect(sawWebFlag.value == true)
    }
}

/// Delegates once, then holds the sub-agent's generation until stopped.
private final class HangingChildClient: AppInferenceClient, @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    private var held: AsyncThrowingStream<AppInferenceEvent, Error>.Continuation?
    var childIsRunning: Bool { lock.withLock { held != nil } }
    func generate(_ request: AppGenerationRequest) -> AsyncThrowingStream<AppInferenceEvent, Error> {
        AsyncThrowingStream { continuation in
            let first = lock.withLock { count += 1; return count == 1 }
            guard first else { lock.withLock { held = continuation }; return }
            for event in ToolLoopFixtures.callRound([AppToolCall(
                id: "d", name: AppToolCatalog.delegateTaskName, arguments: .object(["task": .string("Look")]))]) {
                continuation.yield(event)
            }
            continuation.finish()
        }
    }
    func cancel() { finish() }
    func finish() { lock.withLock { held }?.finish() }
}

private final class RecorderFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var flag = false
    var value: Bool { lock.withLock { flag } }
    func set(_ newValue: Bool) { lock.withLock { flag = newValue } }
}
