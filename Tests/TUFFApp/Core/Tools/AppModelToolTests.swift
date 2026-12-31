import Foundation
import Testing
import TUFFEngine
@testable import TUFFAppCore

/// The app's real run path with a scripted model and a fixture web
/// transport: a web answer runs its search, feeds the result back as a tool
/// round, and records the round and its sources with the turn.
@Suite(.serialized) struct AppModelToolTests {
    @MainActor
    private func readyModel(client: ScriptedInferenceClient,
                            transport: FixtureHTTPTransport) -> AppModel {
        let model = makeAppModel(client: client,
                                 toolStore: .inMemory(transport: transport))
        model.modelPathText = FileManager.default.temporaryDirectory.path
        model.loadState = .ready(modelDirectory: FileManager.default.temporaryDirectory,
                                 loadSeconds: 1)
        return model
    }

    @MainActor
    private func waitUntilIdle(_ model: AppModel) async throws {
        for _ in 0..<500 where model.isRunning {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(!model.isRunning)
    }

    @MainActor
    @Test func aWebAnswerRecordsItsRoundAndSources() async throws {
        let transport = FixtureHTTPTransport { _ in .html(DuckDuckGoFixtures.ordinary) }
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([ToolLoopFixtures.search("swift actors")]),
            ToolLoopFixtures.answer("Actors isolate mutable state [1]."),
        ])
        let model = readyModel(client: client, transport: transport)
        model.webSearchEnabled = true
        #expect(model.effectiveChatCapabilities == .init(web: true))
        model.promptText = "What are Swift actors?"
        model.run()
        try await waitUntilIdle(model)

        #expect(model.error == nil)
        let turn = try #require(model.conversation.first)
        #expect(turn.response == "Actors isolate mutable state [1].")
        #expect(turn.capabilities == .init(web: true))
        #expect(turn.toolRounds.count == 1)
        #expect(turn.toolRounds.first?.results.first?.status == .succeeded)
        #expect(turn.sources.map(\.url) == [
            "https://docs.example.org/actors", "https://blog.example.net/post?id=4",
            "https://docs.example.org/reentrancy"])
        #expect(AppCitations.check(turn.response, sources: turn.sources).valid == [1])
        #expect(model.outputToolActivities.map(\.state) == [.succeeded])
        #expect(model.diagnostics?.toolRounds == 1)

        let requests = client.requests
        #expect(requests.count == 2)
        #expect(requests[0].tools.map(\.name) == ["web_search", "read_webpage"])
        #expect(requests[0].systemPrompt.contains("cite them by number, like [1]"))
        #expect(requests[0].conversationKey != nil)
        #expect(requests[1].conversationKey == requests[0].conversationKey)
        #expect(requests[1].currentRounds.count == 1)
        #expect(transport.requests.count == 1)
        #expect(!model.toolStore.inferenceActivity.isActive)
    }

    @MainActor
    @Test func withToolsOffNothingIsDeclaredOrRun() async throws {
        let transport = FixtureHTTPTransport { _ in .html(DuckDuckGoFixtures.ordinary) }
        let client = ScriptedInferenceClient([ToolLoopFixtures.answer("Plain.")])
        let model = readyModel(client: client, transport: transport)
        model.webSearchEnabled = false
        model.fileSearchEnabled = true
        // Files is on but there is no folder to search.
        #expect(model.effectiveChatCapabilities == .none)
        model.promptText = "Hello"
        model.run()
        try await waitUntilIdle(model)
        #expect(client.requests.first?.tools.isEmpty == true)
        #expect(client.requests.first?.systemPrompt.contains("Cite") == false)
        #expect(transport.requests.isEmpty)
    }

    @MainActor
    @Test func localFilesWithoutAWorkspaceGrantsNoRawFileTools() async throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-legacy-files-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try "note".write(to: folder.appendingPathComponent("a.txt"), atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: folder) }
        let transport = FixtureHTTPTransport { _ in .html(DuckDuckGoFixtures.ordinary) }
        let model = readyModel(client: ScriptedInferenceClient([]), transport: transport)
        model.toolStore.addFolders([folder])
        model.fileSearchEnabled = true
        // The upgrade path: Local Files on, a folder added, no workspace ever chosen.
        #expect(model.selectedCodingFolder == nil)
        #expect(model.effectiveChatCapabilities.files)
        #expect(!model.effectiveChatCapabilities.workspaceRead)
        #expect(AppToolCatalog.definitions(for: model.effectiveChatCapabilities).map(\.name) == ["search_files"])
        model.codingFolderID = try #require(model.toolStore.folders.first).id.uuidString
        #expect(model.effectiveChatCapabilities.workspaceRead)
        model.codingFolderID = ""
        #expect(!model.effectiveChatCapabilities.workspaceRead)
        model.toolStore.cancelIndexing()
    }

    #if os(macOS)
    @MainActor
    @Test func wholeMacUsesExistingToolsWithReviewOrImmediateWrites() async throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-file-mode-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let root = try #require(canonicalPath(folder.path))
        let existing = folder.appendingPathComponent("existing.txt")
        try "before".write(to: existing, atomically: true, encoding: .utf8)
        let existingPath = String(root.dropFirst()) + "/existing.txt"
        let newPath = String(root.dropFirst()) + "/new.txt"
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([
                AppToolCall(id: "change", name: "edit_file", arguments: .object([
                    "path": .string("/" + existingPath), "old_text": .string("before"), "new_text": .string("after")])),
                AppToolCall(id: "create", name: "write_file", arguments: .object([
                    "path": .string(newPath), "content": .string("proposed")])),
            ]),
            ToolLoopFixtures.answer("Two changes are ready for review."),
            ToolLoopFixtures.callRound([
                AppToolCall(id: "write", name: "write_file", arguments: .object([
                    "path": .string(newPath), "content": .string("applied immediately")])),
            ]),
            ToolLoopFixtures.answer("File written."),
        ])
        let model = readyModel(client: client, transport: FixtureHTTPTransport { _ in .html("") })
        model.fileSearchEnabled = true
        model.codingEditMode = .immediate
        model.codingCommandEnabled = true
        model.codingFolderID = AppModel.wholeMacWorkspaceID
        #expect(model.codingEditMode == .readOnly)
        #expect(model.effectiveChatCapabilities == .init(files: true, workspaceRead: true))

        model.codingEditMode = .review
        model.promptText = "Propose edits to two files."
        model.run()
        try await waitUntilIdle(model)
        #expect(try String(contentsOf: existing, encoding: .utf8) == "before")
        let created = folder.appendingPathComponent("new.txt")
        #expect(!FileManager.default.fileExists(atPath: created.path))
        let edit = try #require(model.workspaceEdits.first { $0.path == existingPath })
        let proposal = try #require(model.workspaceEdits.first { $0.path == newPath })
        #expect(edit.diff().map(\.kind) == [.removed, .added])
        try model.resolveWorkspaceEdit(edit, apply: true)
        try model.resolveWorkspaceEdit(proposal, apply: false)
        #expect(try String(contentsOf: existing, encoding: .utf8) == "after")
        #expect(!FileManager.default.fileExists(atPath: created.path))
        #expect(model.workspaceEdits.isEmpty)

        model.codingEditMode = .immediate
        model.promptText = "Write the new file."
        model.run()
        try await waitUntilIdle(model)
        #expect(try String(contentsOf: created, encoding: .utf8) == "applied immediately")
        #expect(model.workspaceEdits.isEmpty)
    }
    #endif

    @MainActor
    @Test func stoppingDuringASearchStopsTheAnswer() async throws {
        let transport = FixtureHTTPTransport { _ in
            try await Task.sleep(for: .seconds(30))
            return .html(DuckDuckGoFixtures.ordinary)
        }
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([ToolLoopFixtures.search("slow")]),
            ToolLoopFixtures.answer("never"),
        ])
        let model = readyModel(client: client, transport: transport)
        model.webSearchEnabled = true
        model.promptText = "Search slowly"
        model.run()
        for _ in 0..<200 where model.outputToolActivities.isEmpty {
            try await Task.sleep(for: .milliseconds(10))
        }
        model.cancel()
        try await waitUntilIdle(model)
        #expect(model.error == .cancelled)
        #expect(client.requests.count == 1)
        #expect(model.conversation.first?.toolRounds.first?.results.first?.status == .cancelled)
    }

    /// Continue sends only the partial text again, so a cut-off answer that
    /// read a web page would come back as if it hadn't.
    @MainActor
    @Test func continueIsNotOfferedForAnAnswerThatUsedTools() async throws {
        let transport = FixtureHTTPTransport { _ in .html(DuckDuckGoFixtures.ordinary) }
        let cutOff: [AppInferenceEvent] = [
            ToolLoopFixtures.token("Actors isolate"),
            .finished(ToolLoopFixtures.diagnostics(stop: .maxTokens))]
        let client = ScriptedInferenceClient([
            cutOff,
            ToolLoopFixtures.answer(" mutable state."),
            ToolLoopFixtures.callRound([ToolLoopFixtures.search("swift actors")]),
            cutOff,
        ])
        let model = readyModel(client: client, transport: transport)
        model.webSearchEnabled = true
        model.promptText = "What are Swift actors?"
        model.run()
        try await waitUntilIdle(model)
        #expect(model.canContinueLastAnswer)
        model.continueLastAnswer()
        try await waitUntilIdle(model)
        #expect(client.requests.last?.assistantPrefix == "Actors isolate")
        #expect(model.conversation.count == 1)

        model.promptText = "Look it up"
        model.run()
        try await waitUntilIdle(model)
        let turn = try #require(model.conversation.last)
        #expect(turn.response == "Actors isolate")
        #expect(turn.toolRounds.count == 1)
        #expect(!model.canContinueLastAnswer)
        model.continueLastAnswer()
        try await waitUntilIdle(model)
        #expect(model.conversation.last == turn)
        #expect(client.requests.count == 4)
    }

    /// The part already written counts toward the context, is saved with the
    /// new turn before the first token, and follows its own thinking.
    @MainActor
    @Test func aContinuedAnswerIsSavedAndCountedFromTheStart() async throws {
        let start = String(repeating: "A long start. ", count: 200)
        let client = ScriptedInferenceClient([
            [ToolLoopFixtures.token(start),
             .finished(ToolLoopFixtures.diagnostics(stop: .maxTokens))],
            [ToolLoopFixtures.token("End."), .finished(ToolLoopFixtures.diagnostics())]])
        let model = readyModel(client: client,
                               transport: FixtureHTTPTransport { _ in .html(DuckDuckGoFixtures.ordinary) })
        model.reasoning = .on
        model.promptText = "First"
        model.run()
        try await waitUntilIdle(model)
        let before = model.contextUsage.estimatedTokens
        model.pendingAssistantPrefix = start
        #expect(model.contextUsage.estimatedTokens > before + 500)
        model.pendingAssistantPrefix = nil
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-continue-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try "old".write(to: folder.appendingPathComponent("a.txt"), atomically: true, encoding: .utf8)
        var review = AppWorkspaceReview()
        _ = try review.proposeDelete(root: "/private" + folder.path, path: "a.txt")
        model.workspaceReviews[try #require(model.conversationStore.selectedConversationID)] = review

        model.continueLastAnswer()
        // Quitting here must not lose what was already saved.
        #expect(model.isRunning)
        #expect(model.conversationStore.selectedConversation?.turns.map(\.response) == [start])
        try await waitUntilIdle(model)
        #expect(client.requests.map(\.reasoning) == [.on, .off])
        #expect(model.reasoning == .on)
        #expect(model.conversation.map(\.response) == [start + "End."])
        #expect(model.workspaceEdits.map(\.id) == review.edits.map(\.id) && !review.edits.isEmpty)
    }

    /// Once a continued answer calls a tool, its start belongs to that round
    /// and isn't said again after the results.
    @MainActor
    @Test func aContinuedAnswerThatCallsAToolSaysItsStartOnce() async throws {
        let client = ScriptedInferenceClient([
            [ToolLoopFixtures.token("Let me check. "),
             .finished(ToolLoopFixtures.diagnostics(stop: .maxTokens))],
            ToolLoopFixtures.callRound([ToolLoopFixtures.search("swift actors")], text: "Searching."),
            ToolLoopFixtures.answer("Found it.")])
        let model = readyModel(client: client,
                               transport: FixtureHTTPTransport { _ in .html(DuckDuckGoFixtures.ordinary) })
        model.webSearchEnabled = true
        model.promptText = "First"
        model.run()
        try await waitUntilIdle(model)
        model.continueLastAnswer()
        try await waitUntilIdle(model)
        #expect(client.requests.map(\.assistantPrefix) == ["", "Let me check. ", ""])
        #expect(client.requests.last?.currentRounds.map(\.content) == ["Let me check. Searching."])
        let turn = try #require(model.conversation.last)
        #expect(turn.toolRounds.map(\.content) == ["Let me check. Searching."])
        #expect(turn.response == "Found it.")
    }

    /// A Continue that can't start must leave the answer where it is, and its
    /// text must not reach whatever is sent next.
    @MainActor
    @Test func aContinueThatCannotStartKeepsTheAnswerAndItsText() async throws {
        let client = ScriptedInferenceClient([
            [ToolLoopFixtures.token("A private start"),
             .finished(ToolLoopFixtures.diagnostics(stop: .maxTokens))],
            ToolLoopFixtures.answer("Fresh."),
        ])
        let model = readyModel(client: client,
                               transport: FixtureHTTPTransport { _ in .html(DuckDuckGoFixtures.ordinary) })
        model.promptText = "First"
        model.run()
        try await waitUntilIdle(model)
        let turn = try #require(model.conversation.last)
        let chat = try #require(model.conversationStore.selectedConversationID)
        #expect(model.canContinueLastAnswer)

        // Nothing can run while image support downloads.
        model.visionInstallState = .discarding
        #expect(!model.canContinueLastAnswer)
        model.continueLastAnswer()
        #expect(model.conversation == [turn])
        model.visionInstallState = .idle

        // The run itself refuses this one, after the button was offered.
        model.maxNewTokensOverride = 0
        #expect(model.canContinueLastAnswer)
        model.continueLastAnswer()
        #expect(model.error != nil)
        #expect(model.conversation == [turn])
        #expect(model.promptText.isEmpty)
        #expect(model.canContinueLastAnswer)
        model.maxNewTokensOverride = nil
        #expect(client.requests.count == 1)

        model.clearOutput()
        model.promptText = "Unrelated"
        model.run()
        try await waitUntilIdle(model)
        #expect(client.requests.last?.prompt == "Unrelated")
        #expect(client.requests.last?.assistantPrefix == "")
        #expect(model.conversation.last?.response == "Fresh.")
        let saved = try #require(model.conversationStore.conversations.first { $0.id == chat })
        #expect(saved.turns.map(\.response) == ["A private start"])
    }

    @MainActor
    @Test func offlinePausePreservesIntent() throws {
        let model = readyModel(client: ScriptedInferenceClient([]),
            transport: FixtureHTTPTransport { _ in .html(DuckDuckGoFixtures.ordinary) })
        model.webSearchEnabled = true
        model.networkStatus.isOffline = true
        // Opt-in: existing settings continue to permit web tools.
        #expect(model.effectiveChatCapabilities.web)
        model.pauseWebSearchWhenOffline = true
        #expect(model.isWebSearchPaused)
        #expect(!model.effectiveChatCapabilities.web)
        #expect(model.webSearchEnabled)
        model.networkStatus.isOffline = false
        #expect(model.effectiveChatCapabilities.web)
        model.networkStatus.isOffline = true
        model.webSearchEnabled = false
        model.networkStatus.isOffline = false
        #expect(!model.effectiveChatCapabilities.web)
        #expect(!model.webSearchEnabled)
        model.webSearchEnabled = true
        model.networkStatus.isOffline = true
        model.pauseWebSearchWhenOffline = false
        #expect(model.effectiveChatCapabilities.web)
    }

    @MainActor
    @Test func offlineMessageDoesNotDeclareOrExecuteWebTools() async throws {
        let transport = FixtureHTTPTransport { _ in .html(DuckDuckGoFixtures.ordinary) }
        let client = ScriptedInferenceClient([ToolLoopFixtures.answer("Offline answer.")])
        let model = readyModel(client: client, transport: transport)
        model.webSearchEnabled = true
        model.pauseWebSearchWhenOffline = true
        model.networkStatus.isOffline = true
        model.promptText = "Hello"
        model.run()
        try await waitUntilIdle(model)
        #expect(client.requests.first?.tools.isEmpty == true)
        #expect(transport.requests.isEmpty)
        #expect(model.conversation.first?.capabilities.web == false)
        #expect(model.webSearchEnabled)
    }

    @MainActor
    @Test func uncheckedModelsSaySo() {
        #expect(AppToolSupport.forModel(.gemma4_26B_A4B) == .validated)
        #expect(AppToolSupport.forModel(.qwen38FlashNext) == .validated)
        #expect(AppToolSupport.forModel(.minimaxM27) == .untested)
        #expect(AppToolSupport.forModel(.minimaxM27).note != nil)
        #expect(AppToolSupport.forModel(.gptOss_120B).allowsTools)
        #expect(!AppToolSupport.unavailable("x").allowsTools)
    }

    @MainActor
    @Test func preparingToolCallShowsRunningActivityImmediatelyAndReplacesInPlace() async throws {
        let transport = FixtureHTTPTransport { _ in .html(DuckDuckGoFixtures.ordinary) }
        let client = ScriptedInferenceClient([
            [ToolLoopFixtures.token("Checking now."), .preparingToolCall,
             .toolCalls([ToolLoopFixtures.search("swift actors")]),
             .finished(ToolLoopFixtures.diagnostics(stop: .toolCalls))],
            ToolLoopFixtures.answer("Done [1]."),
        ])
        let model = readyModel(client: client, transport: transport)
        model.webSearchEnabled = true
        model.promptText = "What are Swift actors?"
        model.run()
        try await waitUntilIdle(model)

        #expect(model.outputToolActivities.count == 1)
        #expect(model.outputToolActivities.first?.name == "web_search")
        #expect(model.outputToolActivities.first?.state == .succeeded)
        #expect(model.conversation.first?.toolRounds.first?.content == "Checking now.")
    }
}
