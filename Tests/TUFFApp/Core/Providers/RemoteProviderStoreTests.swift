import Foundation
import Testing
import TUFFInferenceTypes
@testable import TUFFAppCore

/// The real Keychain, under a service name only these tests use. Every item
/// is removed afterwards.
@Suite(.serialized) struct RemoteProviderKeychainTests {
    @Test func setReadReplaceAndRemove() throws {
        let service = "com.rexmhall09.TUFF.tests.provider-key.\(UUID().uuidString)"
        let items = AppKeychainPasswords(service: service)
        defer { for account in items.accounts() { try? items.remove(account) } }
        let store = KeychainRemoteProviderKeyStore(service: service)
        let account = "openai@https://api.openai.com"
        #expect(store.key(for: account) == nil)
        try store.setKey("sk-first", for: account)
        #expect(store.key(for: account) == "sk-first")
        try store.setKey("sk-second", for: account)
        #expect(store.key(for: account) == "sk-second")
        #expect(store.key(for: "openai@https://proxy.example.com") == nil)
        #expect(items.accounts() == [account])
        try store.removeKey(for: account)
        #expect(store.key(for: account) == nil)
        try store.removeKey(for: account)
        #expect(items.accounts().isEmpty)
    }
}

@Suite(.serialized) @MainActor struct AppRemoteProviderStoreTests {
    private func temporaryRoot() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("tuff-providers-\(UUID().uuidString)")
    }

    private func store(_ root: URL, keys: InMemoryRemoteProviderKeyStore = .init(),
                       transport: RecordingRemoteTransport = .init()) -> AppRemoteProviderStore {
        AppRemoteProviderStore(
            settingsURL: RemoteProviderSettingsStore.fileURL(applicationSupport: root),
            serverKeysURL: RemoteProviderServerKeys.fileURL(applicationSupport: root),
            keyStore: keys, transport: transport)
    }

    @Test func noProviderMeansNoFilesNoKeysAndNoNetwork() async throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let transport = RecordingRemoteTransport()
        let providers = store(root, transport: transport)
        providers.backgroundAPIEnabled = true
        providers.syncServerKeys()
        providers.refreshKeyPresence()
        #expect(providers.providers.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: root.path))

        let model = makeAppModel(providerStore: providers)
        #expect(model.remoteModelChoices.isEmpty)
        model.selectRemoteModel(RemoteModelID(providerID: "openai", modelID: "gpt-x"))
        #expect(!model.isRemoteSelected)
        #expect(model.usesLocalRuntime)
        #expect(transport.requestCount == 0)
    }

    @Test func savingValidatesAndBindsTheKeyToTheOrigin() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let keys = InMemoryRemoteProviderKeyStore()
        let providers = store(root, keys: keys)
        let draft = RemoteProvider(id: "", name: "  ", kind: .anthropic, baseURL: "https://api.anthropic.com")
        #expect(throws: AppRemoteProviderStore.ChangeError.invalidName) { try providers.save(draft, key: "k") }
        var named = draft
        named.name = "Anthropic"
        #expect(throws: AppRemoteProviderStore.ChangeError.missingKey) { try providers.save(named, key: nil) }
        named.baseURL = "http://api.anthropic.com"
        #expect(throws: AppRemoteProviderStore.ChangeError.endpoint(.plainHTTPOffLocalNetwork)) {
            try providers.save(named, key: "k")
        }
        named.baseURL = "https://api.anthropic.com/"
        named.models = ["claude-x", " claude-x ", "bad model"]
        #expect(throws: AppRemoteProviderStore.ChangeError.invalidModel("bad model")) {
            try providers.save(named, key: "k")
        }
        named.models = ["claude-x", " claude-x "]
        let saved = try providers.save(named, key: " sk-ant ")
        #expect(saved.id == "anthropic")
        #expect(saved.baseURL == "https://api.anthropic.com")
        #expect(saved.models == ["claude-x"])
        #expect(keys.key(for: "anthropic@https://api.anthropic.com") == "sk-ant")
        #expect(providers.keyPresence["anthropic"] == true)

        // The file holds no key, and a second store reads the provider back.
        let text = try String(contentsOf: RemoteProviderSettingsStore.fileURL(applicationSupport: root), encoding: .utf8)
        #expect(!text.contains("sk-ant"))
        #expect(store(root, keys: keys).providers == [saved])

        // Moving the base URL to another host drops the old key and needs a
        // new one.
        var moved = saved
        moved.baseURL = "https://proxy.example.com"
        #expect(throws: AppRemoteProviderStore.ChangeError.missingKey) { try providers.save(moved, key: nil) }
        let movedSaved = try providers.save(moved, key: "sk-proxy")
        #expect(keys.key(for: "anthropic@https://api.anthropic.com") == nil)
        #expect(keys.key(for: "anthropic@https://proxy.example.com") == "sk-proxy")
        #expect(providers.client(for: movedSaved).key == "sk-proxy")

        try providers.remove(id: "anthropic")
        #expect(providers.providers.isEmpty)
        #expect(keys.key(for: "anthropic@https://proxy.example.com") == nil)
    }

    @Test func serverKeyFileHoldsOnlyAllowedProvidersWhileTheAPIIsOn() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let keys = InMemoryRemoteProviderKeyStore()
        let providers = store(root, keys: keys)
        let file = RemoteProviderServerKeys.fileURL(applicationSupport: root)
        var allowed = try providers.save(RemoteProvider(id: "", name: "Router", kind: .openAICompatible,
                                                        baseURL: "https://openrouter.ai/api/v1",
                                                        servesBackgroundAPI: true), key: "sk-router")
        try providers.save(RemoteProvider(id: "", name: "Private", kind: .openAICompatible,
                                          baseURL: "https://api.openai.com/v1"), key: "sk-private")
        #expect(!FileManager.default.fileExists(atPath: file.path))

        providers.backgroundAPIEnabled = true
        providers.syncServerKeys()
        #expect(RemoteProviderServerKeys.read(at: file) == ["router@https://openrouter.ai": "sk-router"])
        let mode = try #require(FileManager.default.attributesOfItem(atPath: file.path)[.posixPermissions] as? Int)
        #expect(mode == 0o600)

        allowed.servesBackgroundAPI = false
        try providers.save(allowed, key: nil)
        #expect(!FileManager.default.fileExists(atPath: file.path))

        allowed.servesBackgroundAPI = true
        try providers.save(allowed, key: nil)
        #expect(FileManager.default.fileExists(atPath: file.path))
        providers.backgroundAPIEnabled = false
        providers.syncServerKeys()
        #expect(!FileManager.default.fileExists(atPath: file.path))
    }

    @Test func aKeyFileOthersCanReadIsIgnored() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = RemoteProviderServerKeys.fileURL(applicationSupport: root)
        try RemoteProviderServerKeys.write(["a@https://x.example": "k"], to: file)
        #expect(RemoteProviderServerKeySource(url: file).key(for: "a@https://x.example") == "k")
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: file.path)
        #expect(RemoteProviderServerKeys.read(at: file).isEmpty)
    }

    @Test func aSymlinkedKeyFileIsIgnored() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = RemoteProviderServerKeys.fileURL(applicationSupport: root)
        let elsewhere = root.appendingPathComponent("elsewhere.json")
        try RemoteProviderServerKeys.write(["a@https://x.example": "k"], to: elsewhere)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: file, withDestinationURL: elsewhere)
        #expect(RemoteProviderServerKeys.read(at: elsewhere) == ["a@https://x.example": "k"])
        #expect(RemoteProviderServerKeys.read(at: file).isEmpty)
    }

    @Test func aKeyFileThatCannotBeDeletedIsReported() throws {
        let root = temporaryRoot()
        let file = RemoteProviderServerKeys.fileURL(applicationSupport: root)
        let folder = file.deletingLastPathComponent()
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: folder.path)
            try? FileManager.default.removeItem(at: root)
        }
        let providers = store(root)
        try providers.save(RemoteProvider(id: "", name: "Router", kind: .openAICompatible,
                                          baseURL: "https://openrouter.ai/api/v1",
                                          servesBackgroundAPI: true), key: "sk-router")
        providers.backgroundAPIEnabled = true
        providers.syncServerKeys()
        #expect(providers.serverKeysProblem == nil)
        try FileManager.default.setAttributes([.posixPermissions: 0o500], ofItemAtPath: folder.path)
        providers.backgroundAPIEnabled = false
        providers.syncServerKeys()
        #expect(providers.serverKeysProblem != nil)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: folder.path)
        providers.syncServerKeys()
        #expect(providers.serverKeysProblem == nil)
        #expect(!FileManager.default.fileExists(atPath: file.path))
    }

    @Test func checkingAConnectionNeverSendsASavedKeyToANewHost() async throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let transport = RecordingRemoteTransport([
            .init(chunks: [Data(#"{"data":[{"id":"m"}]}"#.utf8)]),
            .init(chunks: [Data(#"{"data":[{"id":"m"}]}"#.utf8)]),
        ])
        let providers = store(root, transport: transport)
        let saved = try providers.save(RemoteProvider(id: "", name: "OpenAI", kind: .openAICompatible,
                                                      baseURL: "https://api.openai.com/v1"), key: "sk-saved")
        #expect(try await providers.checkConnection(saved, typedKey: nil).map(\.id) == ["m"])
        var moved = saved
        moved.baseURL = "https://elsewhere.example.com/v1"
        _ = try await providers.checkConnection(moved, typedKey: nil)
        let headers = transport.requests.withLock { $0.map { $0.value(forHTTPHeaderField: "Authorization") } }
        #expect(headers == ["Bearer sk-saved", nil])
    }
}

@Suite(.serialized) @MainActor struct RemoteModelSelectionTests {
    private let provider = RemoteProvider(id: "router", name: "Router", kind: .openAICompatible,
                                          baseURL: "https://openrouter.ai/api/v1", models: ["vendor/model-x"])

    @Test func aRemoteModelIsChosenMarkedAndRequestedWithItsTools() throws {
        let model = makeAppModel(providerStore: .inMemory([provider]))
        let id = provider.modelID("vendor/model-x")
        #expect(model.remoteModelChoices.map(\.model) == [id])
        model.selectRemoteModel(id)
        #expect(model.isRemoteSelected)
        #expect(!model.usesLocalRuntime)
        #expect(!model.requiresModelInstallation)
        #expect(!model.canLoadModel)
        #expect(model.isImageInputAvailable)
        #expect(model.selectedRemoteLabel == "Remote · Router")
        #expect(model.selectedModelName == "vendor/model-x")
        #expect(model.conversationStore.selectedConversation?.modelID == id.rawValue)
        model.modelSystemPrompt = "Be brief."
        model.promptText = "Hello"
        #expect(model.canRun)
        let request = try model.makeRequest()
        #expect(request.systemPrompt.contains("Be brief."))
        #expect(request.prompt == "Hello")

        model.selectModel(model.selectedInstall)
        #expect(model.usesLocalRuntime)
        #expect(model.modelSystemPrompt != "Be brief.")
    }

    @Test func onThisMacProvidersAreLabelledSo() {
        let local = RemoteProvider(id: "ollama", name: "Ollama", kind: .openAICompatible,
                                   baseURL: "http://localhost:11434/v1", models: ["llama3.2"])
        let model = makeAppModel(providerStore: .inMemory([local]))
        model.selectRemoteModel(local.modelID("llama3.2"))
        #expect(model.selectedRemoteLabel == "On this Mac · Ollama")
    }

    @Test func aRunStreamsFromTheProviderThroughTheNormalAnswerPath() async throws {
        let transport = RecordingRemoteTransport([.sse([
            #"{"choices":[{"delta":{"reasoning_content":"hm"}}]}"#,
            #"{"choices":[{"delta":{"content":"Hi there"},"finish_reason":"stop"}]}"#,
            "[DONE]"])])
        let keys = InMemoryRemoteProviderKeyStore([provider.keyAccount!: "sk-router"])
        let model = makeAppModel(providerStore: .inMemory([provider], keyStore: keys, transport: transport))
        model.selectRemoteModel(provider.modelID("vendor/model-x"))
        model.promptText = "Hello"
        model.run()
        for _ in 0..<200 where model.isRunning { try await Task.sleep(for: .milliseconds(25)) }
        #expect(!model.isRunning)
        #expect(model.error == nil)
        #expect(model.outputText == "Hi there")
        let request = try #require(transport.requests.withLock { $0.first })
        #expect(request.url?.host == "openrouter.ai")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer sk-router")
        let body = try jsonObject(request.httpBody)
        #expect(body["model"] as? String == "vendor/model-x")
        #expect(body["temperature"] == nil)
    }
}
