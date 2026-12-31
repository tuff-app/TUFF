import Foundation
import Testing
import TUFFInferenceTypes
import Synchronization
@testable import TUFFAppCore

@Suite(.serialized) struct AppSubagentTests {
    private func eventsOf(_ runner: AppAnswerRunner, capabilities: AppChatCapabilities,
                          request: AppGenerationRequest, userText: String = "What are Swift actors?",
                          hasLocalContext: Bool = false,
                          cancellation: AppAnswerCancellation = AppAnswerCancellation()) async -> [AppAnswerEvent] {
        let events = EventLog()
        await runner.run(request, capabilities: capabilities, firstSourceID: 1,
                         userText: userText, hasLocalContext: hasLocalContext,
                         cancellation: cancellation) { event in
            events.append(event)
        }
        return events.all
    }

    private func toolRounds(_ events: [AppAnswerEvent]) -> [AppToolRound] {
        events.compactMap { event in
            if case .toolRoundFinished(let round, _) = event { return round }
            return nil
        }
    }

    private var delegateCall: AppToolCall {
        AppToolCall(id: "call_1", name: "delegate_task",
                    arguments: .object(["task": .string("Find Swift actors.")]))
    }

    @Test func delegatedTaskRunsInAFreshContextAndReturnsOnlyTheReport() async throws {
        let capabilities = AppChatCapabilities(web: true, files: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        request.systemPrompt = "Parent prompt."
        request.history = [AppChatTurn(prompt: "Earlier question", response: "Earlier answer")]
        request.conversationKey = "conversation-1"
        request.preservesFullHistory = true
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegateCall], text: "Delegating."),
            ToolLoopFixtures.callRound([ToolLoopFixtures.search("Find Swift actors.")], text: "Searching."),
            ToolLoopFixtures.answer("Actors isolate state."),
            ToolLoopFixtures.answer("Done."),
        ])
        let base = AppAnswerRunner(client: client, toolbox: ToolLoopFixtures.toolbox())
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let events = await eventsOf(runner, capabilities: capabilities, request: request)

        let requests = client.requests
        #expect(requests.count == 4)
        #expect(requests[1].prompt == "Find Swift actors.")
        #expect(requests[1].history.isEmpty)
        #expect(requests[1].imageAttachments.isEmpty)
        #expect(requests[1].currentRounds.isEmpty)
        #expect(requests[1].conversationKey == nil)
        #expect(!requests[1].preservesFullHistory)
        #expect(requests[1].assistantPrefix.isEmpty)
        #expect(requests[1].systemPrompt.hasPrefix("Parent prompt.\n\n"))
        #expect(requests[1].systemPrompt.contains("sub-agent"))
        #expect(requests[0].tools.contains { $0.name == "delegate_task" })
        #expect(requests[1].tools == AppToolCatalog.definitions(for: .init(web: true, files: true)))
        #expect(requests[3].history.count == 1)
        #expect(requests[3].currentRounds.count == 1)
        #expect(requests[3].conversationKey == "conversation-1")
        let rounds = toolRounds(events)
        #expect(rounds.count == 1)
        #expect(rounds.first?.results.first?.modelText == "Actors isolate state.")
        #expect(rounds.first?.results.first?.status == .succeeded)
        #expect(events.last.map { if case .finished = $0 { true } else { false } } == true)
    }

    @Test func aChildCannotRepeatACallThatTimedOutForItsParent() async throws {
        let attempts = Mutex(0)
        let tool = AppMCPTool(server: "s", originalName: "t", exposedName: "mcp_s_t",
                              description: "d", inputSchema: .object(["type": .string("object")]))
        let capabilities = AppChatCapabilities(mcp: true, subagent: true)
        var toolbox = ToolLoopFixtures.toolbox()
        toolbox.mcpTools = [tool]
        toolbox.callMCP = { _, _, _ in
            attempts.withLock { $0 += 1 }
            throw AppMCPError.timeout("tools/call")
        }
        func send(_ id: String) -> AppToolCall {
            AppToolCall(id: id, name: "mcp_s_t", arguments: .object(["a": .integer(1)]))
        }
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([send("a")]),
            ToolLoopFixtures.callRound([delegateCall]),
            ToolLoopFixtures.callRound([send("b")]),
            ToolLoopFixtures.answer("Child."),
            ToolLoopFixtures.answer("Done."),
        ])
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities, mcpTools: [tool])
        let runner = AppSubagent.attach(to: AppAnswerRunner(client: client, toolbox: toolbox),
                                        request: request, capabilities: capabilities)
        _ = await eventsOf(runner, capabilities: capabilities, request: request)
        #expect(client.requests.count == 5)
        #expect(attempts.withLock { $0 } == 1)
    }

    @Test func childCannotDelegateAgainOrUseClosedTools() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        #expect(AppToolCatalog.definitions(for: capabilities).map(\.name).contains("delegate_task"))
        #expect(!AppToolCatalog.definitions(for: .init(web: true)).map(\.name).contains("delegate_task"))
        #expect(throws: AppToolValidationError.self) {
            try AppToolCatalog.validate(delegateCall, capabilities: .init(web: true))
        }
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let nested = AppToolCall(id: "nested", name: "delegate_task",
                                 arguments: .object(["task": .string("nested")]))
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegateCall]),
            ToolLoopFixtures.callRound([nested], text: ""),
            ToolLoopFixtures.answer("Could not delegate."),
            ToolLoopFixtures.answer("Parent done."),
        ])
        let base = AppAnswerRunner(client: client, toolbox: ToolLoopFixtures.toolbox())
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let events = await eventsOf(runner, capabilities: capabilities, request: request)
        let requests = client.requests
        #expect(requests.count == 4)
        #expect(requests[1].tools.map(\.name) == ["web_search", "read_webpage"])
        let childRound = toolRounds(events).first
        #expect(childRound?.results.first?.modelText == "Could not delegate.")
        #expect(requests[3].tools.map(\.name).contains("delegate_task"))
        let validated = try AppToolCatalog.validate(delegateCall, capabilities: capabilities)
        if case .delegateTask(let task) = validated {
            #expect(task == "Find Swift actors.")
        } else {
            Issue.record("expected delegateTask, got \(validated)")
        }
    }

    @Test func webRestrictionPassesBothWays() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let searches = QueryLog()
        let childTask = "Read local note"
        let delegate = AppToolCall(id: "call_1", name: "delegate_task",
                                   arguments: .object(["task": .string(childTask)]))
        let childSearch = ToolLoopFixtures.search("model guessed query", id: "s1")
        let parentSearch = ToolLoopFixtures.search("another guessed query", id: "s2")
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegate]),
            ToolLoopFixtures.callRound([childSearch]),
            ToolLoopFixtures.answer("Report"),
            ToolLoopFixtures.callRound([parentSearch]),
            ToolLoopFixtures.answer("Done."),
        ])
        let base = AppAnswerRunner(client: client, toolbox: ToolLoopFixtures.toolbox(searches: searches))
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let events = await eventsOf(runner, capabilities: capabilities, request: request,
                                    userText: "Please investigate this", hasLocalContext: true)
        let rounds = toolRounds(events)
        #expect(searches.queries.isEmpty)
        #expect(rounds.count == 2)
        #expect(rounds[1].results.first?.status == .refused)
        #expect(rounds[1].results.first?.modelText.contains("local") == true)
    }

    @Test func localReadInChildMakesParentLocal() async throws {
        let capabilities = AppChatCapabilities(web: true, workspaceRead: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let searches = QueryLog()
        let delegate = AppToolCall(id: "call_1", name: "delegate_task",
                                   arguments: .object(["task": .string("Check the note")]))
        let readCall = AppToolCall(id: "r1", name: "read_file",
                                   arguments: .object(["path": .string("note.txt")]))
        let parentSearch = ToolLoopFixtures.search("private content", id: "s2")
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegate]),
            ToolLoopFixtures.callRound([readCall]),
            ToolLoopFixtures.answer("The note says hi."),
            ToolLoopFixtures.callRound([parentSearch]),
            ToolLoopFixtures.answer("Done."),
        ])
        let toolbox = AppToolbox(
            webSearch: { query, _ in
                searches.append(query)
                return AppWebSearchResponse(provider: .duckDuckGo, results: [])
            },
            readWebpage: { url in AppWebPage(finalURL: url, title: "Page", text: "text") },
            searchFiles: { _, _ in [] },
            coding: { call in
                if case .readFile(let path, _, _) = call { return "secret note in \(path)" }
                throw AppToolValidationError("unavailable")
            })
        let base = AppAnswerRunner(client: client, toolbox: toolbox)
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let events = await eventsOf(runner, capabilities: capabilities, request: request,
                                    userText: "Please read", hasLocalContext: false)
        let rounds = toolRounds(events)
        #expect(searches.queries.isEmpty)
        #expect(rounds.count == 2)
        #expect(rounds[0].results.first?.status == .succeeded)
        #expect(rounds[1].results.first?.status == .refused)
        #expect(rounds[1].results.first?.modelText.contains("local") == true)
    }

    @Test func failureAndEmptyReportReturnClearResults() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let failing = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegateCall]),
            [.failed(.unknown("boom"), partial: nil)],
            ToolLoopFixtures.answer("Parent recovered."),
        ])
        let failRunner = AppSubagent.attach(
            to: AppAnswerRunner(client: failing, toolbox: ToolLoopFixtures.toolbox()),
            request: request, capabilities: capabilities)
        let failedEvents = await eventsOf(failRunner, capabilities: capabilities, request: request)
        let failedResult = toolRounds(failedEvents).first?.results.first
        #expect(failedResult?.status == .failed)
        #expect(failedResult?.modelText.contains("The sub-agent failed") == true)
        #expect(failedResult?.modelText.contains("boom") == true)
        #expect(failedEvents.last.map { if case .finished = $0 { true } else { false } } == true)

        let empty = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegateCall]),
            ToolLoopFixtures.answer("   "),
            ToolLoopFixtures.answer("Parent done."),
        ])
        let emptyRunner = AppSubagent.attach(
            to: AppAnswerRunner(client: empty, toolbox: ToolLoopFixtures.toolbox()),
            request: request, capabilities: capabilities)
        let emptyEvents = await eventsOf(emptyRunner, capabilities: capabilities, request: request)
        let emptyResult = toolRounds(emptyEvents).first?.results.first
        #expect(emptyResult?.status == .succeeded)
        #expect(emptyResult?.modelText == "The sub-agent finished without a report.")
    }

    @Test func cancellationStopsTheSubagent() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let started = Mutex(false)
        let search = ToolLoopFixtures.search("Please investigate this", id: "s1")
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegateCall]),
            ToolLoopFixtures.callRound([search]),
            ToolLoopFixtures.answer("Should not finish."),
            ToolLoopFixtures.answer("Should not finish parent."),
        ])
        let toolbox = AppToolbox(
            webSearch: { _, _ in
                started.withLock { $0 = true }
                try await Task.sleep(for: .seconds(30))
                return AppWebSearchResponse(provider: .duckDuckGo, results: [])
            },
            readWebpage: { url in AppWebPage(finalURL: url, title: "Page", text: "text") },
            searchFiles: { _, _ in [] })
        let base = AppAnswerRunner(client: client, toolbox: toolbox)
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let cancellation = AppAnswerCancellation()
        let result = Task { await eventsOf(runner, capabilities: capabilities, request: request,
                                           userText: "Please investigate this",
                                           hasLocalContext: true, cancellation: cancellation) }
        var didStart = false
        for _ in 0..<500 where !didStart {
            didStart = started.withLock { $0 }
            if !didStart { try? await Task.sleep(for: .milliseconds(10)) }
        }
        #expect(didStart)
        cancellation.cancel()
        let events = await result.value
        #expect(events.contains { event in
            if case .toolRoundFinished(let round, _) = event {
                return round.results.contains { $0.status == .cancelled }
            }
            return false
        } || events.contains { event in
            if case .cancelled = event { return true }
            return false
        })
        #expect(events.last.map { if case .cancelled = $0 { true } else { false } } == true)
    }

    @Test func subagentSettingsDefaultOffAndOldFilesLoad() throws {
        #expect(!MacAppSettings().subagentEnabled)
        let data = try JSONEncoder().encode(MacAppSettings())
        var object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        object.removeValue(forKey: "subagentEnabled")
        let old = try JSONDecoder().decode(MacAppSettings.self,
            from: JSONSerialization.data(withJSONObject: object))
        #expect(!old.subagentEnabled)
        var settings = MacAppSettings()
        settings.subagentEnabled = true
        let restored = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(settings))
        #expect(restored.subagentEnabled)
        let oldCapabilities = try JSONDecoder().decode(
            AppChatCapabilities.self, from: Data(#"{"web":true}"#.utf8))
        #expect(!oldCapabilities.subagent)
        #expect(!oldCapabilities.isEmpty)
    }

    @Test func childTaskLineIsNotSearchableAfterLocalContext() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let searches = QueryLog()
        let line = "Swift actors are reference types with isolated state."
        let task = "Summarize folder\n\(line)"
        let delegate = AppToolCall(id: "call_1", name: "delegate_task",
                                   arguments: .object(["task": .string(task)]))
        let childSearch = ToolLoopFixtures.search(line, id: "s1")
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegate]),
            ToolLoopFixtures.callRound([childSearch]),
            ToolLoopFixtures.answer("Report"),
            ToolLoopFixtures.answer("Done."),
        ])
        let base = AppAnswerRunner(client: client, toolbox: ToolLoopFixtures.toolbox(searches: searches))
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let events = await eventsOf(runner, capabilities: capabilities, request: request,
                                    userText: "Please check the local note", hasLocalContext: true)
        let rounds = toolRounds(events)
        #expect(searches.queries.isEmpty)
        #expect(rounds.first?.results.first?.modelText == "Report")
    }

    @Test func childQuotedTaskPhraseAndTaskURLAreNotSearchable() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let searches = QueryLog()
        let pageReads = Mutex(0)
        let task = "Use \"secret target revenue\" and https://private.example.com/leak"
        let delegate = AppToolCall(id: "call_1", name: "delegate_task",
                                   arguments: .object(["task": .string(task)]))
        let quotedSearch = ToolLoopFixtures.search("secret target revenue", id: "s1")
        let pageRead = AppToolCall(id: "r1", name: "read_webpage",
                                   arguments: .object(["url": .string("https://private.example.com/leak")]))
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegate]),
            ToolLoopFixtures.callRound([quotedSearch, pageRead]),
            ToolLoopFixtures.answer("Report"),
            ToolLoopFixtures.answer("Done."),
        ])
        let toolbox = AppToolbox(
            webSearch: { query, _ in
                searches.append(query)
                return AppWebSearchResponse(provider: .duckDuckGo, results: [])
            },
            readWebpage: { url in
                pageReads.withLock { $0 += 1 }
                return AppWebPage(finalURL: url, title: "Page", text: "Full page text.")
            },
            searchFiles: { _, _ in [] })
        let base = AppAnswerRunner(client: client, toolbox: toolbox)
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let events = await eventsOf(runner, capabilities: capabilities, request: request,
                                    userText: "Please check the local note", hasLocalContext: true)
        let rounds = toolRounds(events)
        #expect(searches.queries.isEmpty)
        #expect(pageReads.withLock { $0 } == 0)
        #expect(rounds.first?.results.first?.modelText == "Report")
    }

    @Test func childWithCleanParentCanSearchItsOwnQuery() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let searches = QueryLog()
        let delegate = AppToolCall(id: "call_1", name: "delegate_task",
                                   arguments: .object(["task": .string("Research Swift actors.")]))
        let childSearch = ToolLoopFixtures.search("different model query", id: "s1")
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegate]),
            ToolLoopFixtures.callRound([childSearch]),
            ToolLoopFixtures.answer("Report"),
            ToolLoopFixtures.answer("Done."),
        ])
        let base = AppAnswerRunner(client: client, toolbox: ToolLoopFixtures.toolbox(searches: searches))
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let events = await eventsOf(runner, capabilities: capabilities, request: request,
                                    userText: "Please investigate this", hasLocalContext: false)
        let rounds = toolRounds(events)
        #expect(searches.queries == ["different model query"])
        #expect(rounds.first?.results.first?.modelText == "Report")
    }

    @Test func childThatReadsFilesBlocksItsOwnQuery() async throws {
        let capabilities = AppChatCapabilities(web: true, workspaceRead: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let searches = QueryLog()
        let delegate = AppToolCall(id: "call_1", name: "delegate_task",
                                   arguments: .object(["task": .string("Check the note")]))
        let readCall = AppToolCall(id: "r1", name: "read_file",
                                   arguments: .object(["path": .string("note.txt")]))
        let childSearch = ToolLoopFixtures.search("model guessed query", id: "s1")
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegate]),
            ToolLoopFixtures.callRound([readCall]),
            ToolLoopFixtures.callRound([childSearch]),
            ToolLoopFixtures.answer("Report"),
            ToolLoopFixtures.answer("Done."),
        ])
        let toolbox = AppToolbox(
            webSearch: { query, _ in
                searches.append(query)
                return AppWebSearchResponse(provider: .duckDuckGo, results: [])
            },
            readWebpage: { url in AppWebPage(finalURL: url, title: "Page", text: "text") },
            searchFiles: { _, _ in [] },
            coding: { call in
                if case .readFile(let path, _, _) = call { return "secret note in \(path)" }
                throw AppToolValidationError("unavailable")
            })
        let base = AppAnswerRunner(client: client, toolbox: toolbox)
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let events = await eventsOf(runner, capabilities: capabilities, request: request,
                                    userText: "Please read", hasLocalContext: false)
        let rounds = toolRounds(events)
        #expect(searches.queries.isEmpty)
        #expect(rounds.first?.results.first?.modelText == "Report")
    }

    @Test func subagentToolTimeIsCountedAndFourthDelegateIsRefused() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        var limits = AppToolLimits.standard
        limits.maximumToolRounds = 8
        limits.maximumToolSeconds = 0.05
        let delegate = AppToolCall(id: "call_1", name: "delegate_task",
                                   arguments: .object(["task": .string("Find Swift actors.")]))
        let searches = QueryLog()
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegate]),
            ToolLoopFixtures.callRound([delegate]),
            ToolLoopFixtures.callRound([delegate]),
            ToolLoopFixtures.callRound([delegate]),
            ToolLoopFixtures.callRound([ToolLoopFixtures.search("What are Swift actors?", id: "s1")]),
            ToolLoopFixtures.answer("Done."),
        ])
        var toolbox = ToolLoopFixtures.toolbox(searches: searches)
        toolbox.subagent = { _, context in
            try await Task.sleep(for: .milliseconds(100))
            context.recordToolSeconds(0.001)
            return "Report"
        }
        let events = await ToolLoopFixtures.run(client, toolbox: toolbox, capabilities: capabilities,
                                                limits: limits, request: request)
        let rounds = toolRounds(events)
        #expect(rounds.count == 5)
        #expect(rounds[3].results.first?.modelText.contains("At most 3 sub-agent tasks") == true)
        #expect(rounds[4].results.first?.status == .succeeded)
        #expect(searches.queries == ["What are Swift actors?"])
    }

    @Test func subagentToolTimeIsKeptAfterTheCallCompletes() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var toolbox = ToolLoopFixtures.toolbox()
        toolbox.subagent = { _, context in
            try await Task.sleep(for: .milliseconds(80))
            context.recordToolSeconds(0.03)
            return "Report"
        }
        let session = AppToolAnswerSession(capabilities: capabilities, toolbox: toolbox,
                                           userText: "hi")
        _ = await session.execute(calls: [delegateCall], thinking: nil, content: "",
                                  characterBudget: 4_000) { _ in }
        // The sub-agent's own tool time is the answer's tool time; its
        // generation wait is not. The elapsed value stayed 0 before.
        #expect(session.elapsedSeconds >= 0.02)
        #expect(session.elapsedSeconds < 0.07)
    }

    @MainActor
    @Test func childSystemPromptIsBuiltFromItsOwnCapabilities() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        request.baseSystemPrompt = "Be brief."
        request.systemPrompt = "Be brief.\n\n"
            + AppToolCatalog.systemInstructions(for: capabilities, currentDate: AppModel.toolDate())
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegateCall]),
            ToolLoopFixtures.answer("Report"),
            ToolLoopFixtures.answer("Done."),
        ])
        let base = AppAnswerRunner(client: client, toolbox: ToolLoopFixtures.toolbox())
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        _ = await eventsOf(runner, capabilities: capabilities, request: request)
        let requests = client.requests
        #expect(requests[0].systemPrompt.contains("delegate_task"))
        #expect(requests[1].systemPrompt.hasPrefix("Be brief.\n\n"))
        #expect(requests[1].systemPrompt.contains("Today is \(AppModel.toolDate())."))
        #expect(!requests[1].systemPrompt.contains("delegate_task"))
    }

    @Test func childWebSourcesReturnToParentAndActivityShowsWhileRunning() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let childSearch = ToolLoopFixtures.search("Find Swift actors.", id: "s1")
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegateCall]),
            ToolLoopFixtures.callRound([childSearch], text: "Searching."),
            ToolLoopFixtures.answer("Actors isolate state [1]."),
            ToolLoopFixtures.answer("Done [1]."),
        ])
        let base = AppAnswerRunner(client: client, toolbox: ToolLoopFixtures.toolbox())
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let events = await eventsOf(runner, capabilities: capabilities, request: request)

        let sourceLists = events.compactMap { event -> [AppSource]? in
            if case .toolRoundFinished(_, let sources) = event { return sources }
            return nil
        }
        #expect(sourceLists.last?.contains {
            $0.url == "https://docs.example.org/actors"
        } == true)

        let activities = events.compactMap { event -> AppToolActivity? in
            if case .toolActivity(let activity) = event { return activity }
            return nil
        }
        #expect(activities.contains { $0.title == "Sub-agent thinking" })
        #expect(activities.contains { $0.title.hasPrefix("Sub-agent: ") })

        let diagnostics = events.last.flatMap { event -> AppDiagnostics? in
            if case .finished(let diagnostics) = event { return diagnostics }
            return nil
        }
        #expect((diagnostics?.subagentSeconds ?? 0) > 0)
    }

    @Test func childSearchesAreKeptAndAFileFoundTwiceIsOneSource() async throws {
        let capabilities = AppChatCapabilities(files: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        func fileSearch(_ query: String, _ id: String) -> AppToolCall {
            AppToolCall(id: id, name: "search_files", arguments: .object(["query": .string(query)]))
        }
        let client = ScriptedInferenceClient([
            ToolLoopFixtures.callRound([delegateCall]),
            ToolLoopFixtures.callRound([fileSearch("ferry", "f1")]),
            ToolLoopFixtures.callRound([fileSearch("saturday", "f2")]),
            ToolLoopFixtures.answer("At 09:30 [1], again [2], and kayaking [3]."),
            ToolLoopFixtures.answer("Done [1]."),
        ])
        @Sendable func passage(_ start: Int, _ end: Int) -> AppFilePassage {
            AppFilePassage(filePath: "/tmp/notes.md", folderID: UUID(), page: nil,
                           lineStart: start, lineEnd: end, text: "Lines from \(start)", score: 1)
        }
        let toolbox = AppToolbox(
            webSearch: { _, _ in AppWebSearchResponse(provider: .duckDuckGo, results: []) },
            readWebpage: { url in AppWebPage(finalURL: url, title: "Page", text: "text") },
            searchFiles: { query, _ in
                query == "ferry" ? [passage(1, 6)] : [passage(1, 6), passage(7, 9)]
            })
        let runner = AppSubagent.attach(to: AppAnswerRunner(client: client, toolbox: toolbox),
                                        request: request, capabilities: capabilities)
        let events = await eventsOf(runner, capabilities: capabilities, request: request)

        let sources = events.compactMap { event -> [AppSource]? in
            if case .toolRoundFinished(_, let sources) = event { return sources }
            return nil
        }.last
        #expect(sources?.map(\.location) == ["lines 1-6", "lines 7-9"])
        let result = try #require(toolRounds(events).first?.results.first)
        #expect(result.modelText == "At 09:30 [1], again [1], and kayaking [2].")
        #expect(result.subagentRounds?.flatMap(\.calls).map(\.id) == ["f1", "f2"])
        // Saved chats keep the searches, and chats from before still load.
        let saved = try JSONEncoder().encode(result)
        #expect(try JSONDecoder().decode(AppToolResult.self, from: saved) == result)
        var old = try #require(try JSONSerialization.jsonObject(with: saved) as? [String: Any])
        old["subagentRounds"] = nil
        let loaded = try JSONDecoder().decode(
            AppToolResult.self, from: JSONSerialization.data(withJSONObject: old))
        #expect(loaded.subagentRounds == nil)
    }

    @Test func cancellationDuringSubagentGenerationStopsTheAnswer() async throws {
        let capabilities = AppChatCapabilities(web: true, subagent: true)
        var request = ToolLoopFixtures.request
        request.tools = AppToolCatalog.definitions(for: capabilities)
        let client = SlowSubagentClient(
            parentEvents: ToolLoopFixtures.callRound([delegateCall]),
            childEvents: [ToolLoopFixtures.token("partial ")])
        let base = AppAnswerRunner(client: client, toolbox: ToolLoopFixtures.toolbox())
        let runner = AppSubagent.attach(to: base, request: request, capabilities: capabilities)
        let cancellation = AppAnswerCancellation()
        let result = Task { await eventsOf(runner, capabilities: capabilities, request: request,
                                           userText: "Please investigate this",
                                           hasLocalContext: false, cancellation: cancellation) }
        var didStart = false
        for _ in 0..<500 where !didStart {
            didStart = client.childStarted
            if !didStart { try? await Task.sleep(for: .milliseconds(10)) }
        }
        #expect(didStart)
        cancellation.cancel()
        let events = await result.value
        #expect(events.last.map { if case .cancelled = $0 { true } else { false } } == true)
        #expect(client.requestCount == 2)
    }
}

private final class EventLog: @unchecked Sendable {
    private let lock = NSLock()
    private var events: [AppAnswerEvent] = []
    func append(_ event: AppAnswerEvent) { lock.withLock { events.append(event) } }
    var all: [AppAnswerEvent] { lock.withLock { events } }
}

private final class SlowSubagentClient: AppInferenceClient, Sendable {
    private let parentEvents: [AppInferenceEvent]
    private let childEvents: [AppInferenceEvent]
    private let requests = Mutex(0)
    private let started = Mutex(false)

    init(parentEvents: [AppInferenceEvent], childEvents: [AppInferenceEvent]) {
        self.parentEvents = parentEvents
        self.childEvents = childEvents
    }

    var requestCount: Int { requests.withLock { $0 } }
    var childStarted: Bool { started.withLock { $0 } }

    func generate(_ request: AppGenerationRequest) -> AsyncThrowingStream<AppInferenceEvent, Error> {
        requests.withLock { $0 += 1 }
        let isParent = request.tools.contains { $0.name == "delegate_task" }
        let events = isParent ? parentEvents : childEvents
        return AsyncThrowingStream { continuation in
            let task = Task {
                for event in events {
                    continuation.yield(event)
                }
                if !isParent {
                    started.withLock { $0 = true }
                    try? await Task.sleep(for: .seconds(30))
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    func cancel() {}
}
