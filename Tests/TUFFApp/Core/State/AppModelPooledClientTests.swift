import Foundation
import Testing
@testable import TUFFAppCore

/// Chats keep generating on their own models while the selection moves.
@Suite struct AppModelPooledClientTests {
    @MainActor
    private func twoModelApp(client: any AppInferenceClient) throws
        -> (model: AppModel, first: URL, second: URL, secondInstall: ModelInstallCoordinator) {
        let first = try makeCompleteModelInstall("pool-a")
        let second = try makeCompleteModelInstall("pool-b", stampedAs: .qwen36)
        let install = ModelInstallCoordinator(
            descriptor: .qwen36, directoryURL: second,
            client: MockModelInstallerClient(descriptor: .qwen36))
        let model = makeAppModel(modelDirectory: first, client: client, otherInstalls: [install])
        return (model, first, second, install)
    }

    @MainActor
    private func waitUntil(_ condition: @MainActor () -> Bool) async {
        for _ in 0..<400 where !condition() { try? await Task.sleep(for: .milliseconds(5)) }
    }

    @MainActor
    @Test func switchingModelsNeverCancelsOrUnloadsABackgroundRun() async throws {
        let client = FakePooledInferenceClient()
        let (model, first, second, secondInstall) = try twoModelApp(client: client)
        defer { try? FileManager.default.removeItem(at: first); try? FileManager.default.removeItem(at: second) }
        model.loadModel()
        await waitUntil { model.loadState.isReady }
        #expect(model.loadState.isReady)

        model.promptText = "first chat"
        model.run()
        await waitUntil { client.activeCount == 1 }
        let firstChat = try #require(model.conversationStore.selectedConversationID)
        #expect(model.isSelectedConversationRunning)
        // The running chat's own model cannot be swapped under it.
        #expect(!model.canSelectModel(secondInstall))

        // A new chat is idle, so the selection can move to another model
        // while the first chat keeps generating.
        model.clearOutput()
        #expect(!model.isSelectedConversationRunning)
        #expect(model.isRunning)
        #expect(model.canSelectModel(secondInstall))
        model.selectModel(secondInstall)
        #expect(model.selectedModelID == secondInstall.id)
        #expect(model.loadState == .notLoaded)
        #expect(client.targetedUnloads.isEmpty && client.globalUnloads == 0,
                "the previous model stays resident for the background chat")
        #expect(client.activeCount(for: first) == 1)

        // Loading the second model is allowed while the first model's run is live.
        #expect(model.canLoadModel)
        model.loadModel()
        await waitUntil { model.loadState.isReady }
        #expect(model.loadState.isReady)
        #expect(client.isResident(first) && client.isResident(second))
        #expect(client.activeCount(for: first) == 1, "the background run was not interrupted")

        // Both chats generate at once, each on its own model.
        model.promptText = "second chat"
        #expect(model.canRun)
        model.run()
        await waitUntil { client.activeCount == 2 }
        #expect(client.activeCount(for: first) == 1 && client.activeCount(for: second) == 1)
        #expect(Set(client.started.map(\.sessionID)).count == 2)

        // The background chat finishes into its own conversation.
        client.release(directory: first, text: "answer one")
        await waitUntil { client.activeCount == 1 }
        let record = try #require(model.conversationStore.conversations.first { $0.id == firstChat })
        for _ in 0..<200 where record.turns.last?.response.isEmpty != false {
            try? await Task.sleep(for: .milliseconds(5))
        }
        let finished = try #require(model.conversationStore.conversations.first { $0.id == firstChat })
        #expect(finished.turns.last?.response == "answer one")
        #expect(model.isSelectedConversationRunning, "the selected chat is still answering")
        #expect(model.lastFinishedAnswer?.conversationID == firstChat, "each answer is reported as it ends")

        client.release(directory: second, text: "answer two")
        await waitUntil { !model.isRunning }
        #expect(!model.isRunning)

        // Selecting the first model again finds it resident in the pool.
        let firstInstall = try #require(model.installs.first { $0.directoryURL.standardizedFileURL == first.standardizedFileURL })
        model.clearOutput()
        model.selectModel(firstInstall)
        #expect(model.loadState.isReady)
    }

    /// The user can ask a finished sub-agent something themselves. That
    /// answer is not part of the parent's work.
    @MainActor
    @Test func stoppingAParentLeavesTheUsersOwnQuestionToItsSubagent() async throws {
        let client = FakePooledInferenceClient()
        let (model, first, second, _) = try twoModelApp(client: client)
        defer { try? FileManager.default.removeItem(at: first); try? FileManager.default.removeItem(at: second) }
        model.loadModel()
        await waitUntil { model.loadState.isReady }
        let store = model.conversationStore
        model.promptText = "Parent"
        model.run()
        await waitUntil { client.activeCount == 1 }
        let parent = try #require(store.selectedConversation)
        let child = store.createSubagentConversation(
            parentID: parent.id, task: "Look", modelID: parent.modelID, capabilities: .none)
        store.setSubagentStatus(.finished, for: child)
        store.selectConversation(id: child)
        model.promptText = "A question of my own"
        model.run()
        await waitUntil { client.activeCount == 2 }
        #expect(client.activeCount == 2)
        store.selectConversation(id: parent.id)
        model.cancel()
        await waitUntil { client.activeCount < 2 }
        try await Task.sleep(for: .milliseconds(50))
        #expect(client.activeCount == 1)
        store.selectConversation(id: child)
        #expect(!model.isCancellationPending)
        model.cancel()
        await waitUntil { !model.isRunning }
        #expect(!model.isRunning)
    }

    @MainActor
    @Test func aSingleModelClientStillRefusesToSwitchModelsUnderARunningChat() async throws {
        let client = MockLifecycleInferenceClient()
        let (model, first, second, secondInstall) = try twoModelApp(client: client)
        defer { try? FileManager.default.removeItem(at: first); try? FileManager.default.removeItem(at: second) }
        model.loadModel()
        await client.waitForLoadStart()
        for _ in 0..<200 where !model.loadState.isReady { try? await Task.sleep(for: .milliseconds(5)) }
        model.promptText = "go"
        model.run()
        #expect(!model.canSelectModel(secondInstall))
    }

    /// On a slow model with room for one session, a message sent while the
    /// title was being written used to fail for lack of memory.
    @MainActor
    @Test func aMessageStopsTheTitleBeingWrittenAndTheNextAnswerRetriesIt() async throws {
        let client = FakePooledInferenceClient()
        let (model, first, second, _) = try twoModelApp(client: client)
        defer { try? FileManager.default.removeItem(at: first); try? FileManager.default.removeItem(at: second) }
        model.autoTitleGenerationEnabled = true
        model.loadModel()
        await waitUntil { model.loadState.isReady }

        model.promptText = "What is a prime number, exactly?"
        model.run()
        await waitUntil { client.started.count == 1 }
        client.release(directory: first, text: "answer one")
        await waitUntil { client.started.count == 2 }
        let title = client.started[1].sessionID
        #expect(title != client.started[0].sessionID)

        await waitUntil { !model.isRunning }
        model.promptText = "And a composite one?"
        model.run()
        await waitUntil { client.started.count == 3 }
        #expect(client.started.count == 3 && client.cancelledRequests.count == 1)
        #expect(client.started[2].sessionID == client.started[0].sessionID)
        #expect(client.endedAtStart[2].contains(title), "the title's session is closed before the answer starts")

        client.release(directory: first, text: "answer two")
        await waitUntil { client.started.count == 4 }
        client.release(directory: first, text: "Prime Numbers")
        await waitUntil { model.conversationStore.selectedConversation?.title == "Prime Numbers" }
        #expect(model.conversationStore.selectedConversation?.title == "Prime Numbers")

        // One title is enough.
        await waitUntil { !model.isRunning }
        model.promptText = "Thanks"
        model.run()
        await waitUntil { client.started.count == 5 }
        client.release(directory: first, text: "answer three")
        await waitUntil { !model.isRunning }
        try await Task.sleep(for: .milliseconds(50))
        #expect(client.started.count == 5)
    }

    @MainActor
    @Test func aTitleWrittenFirstEndsBeforeTheAnswerStartsAndStopReachesIt() async throws {
        let client = FakePooledInferenceClient()
        let (model, first, second, _) = try twoModelApp(client: client)
        defer { try? FileManager.default.removeItem(at: first); try? FileManager.default.removeItem(at: second) }
        model.autoTitleGenerationEnabled = true
        model.titleGenerationTiming = .beforeFirstReply
        model.loadModel()
        await waitUntil { model.loadState.isReady }

        model.promptText = "What is a prime number, exactly?"
        model.run()
        await waitUntil { client.started.count == 1 }
        try await Task.sleep(for: .milliseconds(50))
        #expect(client.started.count == 1, "the answer waits for the title")
        client.release(directory: first, text: "Prime Numbers")
        await waitUntil { client.started.count == 2 }
        #expect(client.endedAtStart[1] == [client.started[0].sessionID])
        #expect(model.conversationStore.selectedConversation?.title == "Prime Numbers")
        client.release(directory: first, text: "answer")
        await waitUntil { !model.isRunning }

        model.clearOutput()
        let finished = try #require(model.lastFinishedAnswer)
        model.promptText = "Another chat, please"
        model.run()
        await waitUntil { client.started.count == 3 }
        model.cancel()
        await waitUntil { !model.isRunning }
        #expect(!model.isRunning && client.activeCount == 0)
        #expect(model.lastFinishedAnswer == finished, "a stopped answer did not finish")

        // An answer to a message written in a sub-agent's chat counts too.
        let childID = model.conversationStore.createSubagentConversation(
            parentID: finished.conversationID, task: "Child task",
            modelID: try #require(model.conversationStore.conversations.first).modelID, capabilities: .none)
        model.conversationStore.setSubagentStatus(.finished, for: childID)
        model.openConversation(id: childID)
        model.autoTitleGenerationEnabled = false
        model.promptText = "And one more thing"
        model.run()
        await waitUntil { client.started.count == 4 }
        client.release(directory: first, text: "answer")
        await waitUntil { !model.isRunning }
        #expect(model.lastFinishedAnswer?.conversationID == childID)
    }

    @MainActor
    @Test func unloadingStopsTheTitleBeingWritten() async throws {
        let client = FakePooledInferenceClient()
        let (model, first, second, _) = try twoModelApp(client: client)
        defer { try? FileManager.default.removeItem(at: first); try? FileManager.default.removeItem(at: second) }
        model.autoTitleGenerationEnabled = true
        model.loadModel()
        await waitUntil { model.loadState.isReady }
        model.promptText = "What is a prime number, exactly?"
        model.run()
        await waitUntil { client.started.count == 1 }
        client.release(directory: first, text: "answer")
        await waitUntil { client.started.count == 2 && !model.isRunning }

        model.unloadModel()
        await waitUntil { model.loadState == .notLoaded }
        #expect(model.loadState == .notLoaded)
        #expect(client.openAtUnload == [0] && client.ended == [client.started[1].sessionID])
    }
}
