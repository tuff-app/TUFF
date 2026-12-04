import Foundation
import Observation
import TUFFModelCatalog

/// The model providers the user added, and their keys.
///
/// Nothing here reaches the network until the user adds a provider and then
/// chats with one of its models or checks its connection. With no provider,
/// the Keychain is not read and no file is written.
@MainActor
@Observable
public final class AppRemoteProviderStore {
    public private(set) var settings: RemoteProviderSettings
    /// Set when the providers file could not be used, so the page can say
    /// why the list is empty and changes are not saved over it.
    public private(set) var loadProblem: String?
    /// Set when the Background API's copy of the keys could not be updated
    /// or deleted. It is tried again on the next change and at launch.
    public private(set) var serverKeysProblem: String?
    /// Which providers have a saved key, by provider ID. Filled on request.
    public private(set) var keyPresence: [String: Bool] = [:]

    @ObservationIgnored let keyStore: any RemoteProviderKeyStore
    @ObservationIgnored let settingsURL: URL?
    @ObservationIgnored let serverKeysURL: URL?
    @ObservationIgnored let transport: any RemoteHTTPTransport
    /// Whether the Background API is on. The app sets it and then calls
    /// `syncServerKeys`; while it is on, the keys of providers allowed there
    /// are copied for the API to read.
    @ObservationIgnored public var backgroundAPIEnabled = false

    public init(settingsURL: URL?, serverKeysURL: URL?, keyStore: any RemoteProviderKeyStore,
                transport: any RemoteHTTPTransport) {
        self.settingsURL = settingsURL
        self.serverKeysURL = serverKeysURL
        self.keyStore = keyStore
        self.transport = transport
        switch settingsURL.map(RemoteProviderSettingsStore.load(from:)) ?? .missing {
        case .missing: settings = RemoteProviderSettings()
        case .loaded(let loaded): settings = loaded
        case .newer(let version):
            settings = RemoteProviderSettings()
            loadProblem = "The providers file was written by a newer TUFF (version \(version)). "
                + "Update TUFF to use those providers."
        case .unreadable:
            settings = RemoteProviderSettings()
            loadProblem = "The providers file could not be read, so no providers are available."
        }
    }

    #if os(macOS)
    /// The app's store: providers in Application Support, keys in the
    /// Keychain.
    public static func standard() -> AppRemoteProviderStore {
        let support = TUFFApplicationDirectories.applicationSupportURL()
        return AppRemoteProviderStore(
            settingsURL: RemoteProviderSettingsStore.fileURL(applicationSupport: support),
            serverKeysURL: RemoteProviderServerKeys.fileURL(applicationSupport: support),
            keyStore: KeychainRemoteProviderKeyStore(), transport: URLSessionRemoteTransport.shared)
    }
    #endif

    /// Nothing saved and nothing read from the Keychain.
    public static func inMemory(_ providers: [RemoteProvider] = [],
                                keyStore: any RemoteProviderKeyStore = InMemoryRemoteProviderKeyStore(),
                                transport: any RemoteHTTPTransport = URLSessionRemoteTransport.shared)
        -> AppRemoteProviderStore {
        let store = AppRemoteProviderStore(settingsURL: nil, serverKeysURL: nil, keyStore: keyStore,
                                           transport: transport)
        store.settings.providers = providers
        return store
    }

    public var providers: [RemoteProvider] { settings.providers }

    /// The provider a model ID names, when it is set up and offers the model.
    public func resolve(_ id: RemoteModelID) -> RemoteProvider? { settings.resolve(id) }

    /// The display name of a remote model: its own ID, which is what
    /// providers show too.
    public func displayName(_ id: RemoteModelID) -> String { id.modelID }

    public func refreshKeyPresence() {
        keyPresence = Dictionary(uniqueKeysWithValues: providers.map { provider in
            (provider.id, provider.keyAccount.flatMap(keyStore.key(for:)) != nil)
        })
    }

    /// A client for a saved provider, with its key from the Keychain.
    public func client(for provider: RemoteProvider) -> RemoteProviderClient {
        RemoteProviderClient(provider: provider, key: provider.keyAccount.flatMap(keyStore.key(for:)),
                             transport: transport)
    }

    /// Lists a provider's models: a saved one, or one being edited. A typed
    /// key is used as is; with none, the saved key is used only when the
    /// draft still points at the same origin.
    public func checkConnection(_ draft: RemoteProvider, typedKey: String?) async throws -> [RemoteProviderModel] {
        let typed = typedKey?.trimmingCharacters(in: .whitespacesAndNewlines)
        let key = typed?.isEmpty == false ? typed : draft.keyAccount.flatMap(keyStore.key(for:))
        return try await RemoteProviderClient(provider: draft, key: key, transport: transport).listModels()
    }

    public enum ChangeError: Error, Equatable, CustomStringConvertible {
        case invalidName
        case endpoint(RemoteProviderEndpointError)
        case invalidModel(String)
        case missingKey
        case notSaved(String)

        public var description: String {
            switch self {
            case .invalidName: "Give the provider a name."
            case .endpoint(let error): error.description
            case .invalidModel(let model): "\u{201C}\(model)\u{201D} is not a model ID TUFF can use."
            case .missingKey: "This provider needs an API key."
            case .notSaved(let reason): reason
            }
        }
    }

    /// Adds or replaces a provider. `key` nil keeps the saved key when the
    /// origin did not change; an empty `key` removes it. A key saved for an
    /// old origin is removed when the base URL moves to another host.
    @discardableResult
    public func save(_ draft: RemoteProvider, key: String?) throws -> RemoteProvider {
        guard loadProblem == nil else { throw ChangeError.notSaved(loadProblem ?? "") }
        var provider = draft
        provider.name = provider.name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !provider.name.isEmpty, provider.name.count <= 60 else { throw ChangeError.invalidName }
        do {
            provider.baseURL = try RemoteProviderEndpoint.validatedBaseURL(provider.baseURL).absoluteString
        } catch let error as RemoteProviderEndpointError {
            throw ChangeError.endpoint(error)
        }
        var seen = Set<String>()
        provider.models = provider.models.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && seen.insert($0).inserted }
        if let bad = provider.models.first(where: { !RemoteModelID.isValidModel($0) }) {
            throw ChangeError.invalidModel(bad)
        }
        let existing = settings.provider(id: provider.id)
        if existing == nil {
            provider.id = RemoteProvider.makeID(name: provider.name, existing: Set(providers.map(\.id)))
        }
        guard let account = provider.keyAccount else { throw ChangeError.endpoint(.unparseable) }
        let typed = key?.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasKey = typed.map { !$0.isEmpty } ?? (keyStore.key(for: account) != nil)
        if provider.kind.requiresKey, !hasKey { throw ChangeError.missingKey }

        var next = settings
        if let index = next.providers.firstIndex(where: { $0.id == provider.id }) {
            next.providers[index] = provider
        } else {
            next.providers.append(provider)
        }
        try write(next)
        do {
            if let old = existing?.keyAccount, old != account { try keyStore.removeKey(for: old) }
            if let typed { try keyStore.setKey(typed, for: account) }
        } catch {
            throw ChangeError.notSaved("The provider was saved, but its key was not: \(error)")
        }
        settings = next
        refreshKeyPresence()
        syncServerKeys()
        return provider
    }

    /// Removes a provider and its key.
    public func remove(id: String) throws {
        guard loadProblem == nil, let provider = settings.provider(id: id) else { return }
        var next = settings
        next.providers.removeAll { $0.id == id }
        try write(next)
        if let account = provider.keyAccount { try? keyStore.removeKey(for: account) }
        settings = next
        refreshKeyPresence()
        syncServerKeys()
    }

    private func write(_ next: RemoteProviderSettings) throws {
        guard let settingsURL else { return }
        do { try RemoteProviderSettingsStore.save(next, to: settingsURL) } catch {
            throw ChangeError.notSaved("The providers file could not be saved: \(error.localizedDescription)")
        }
    }

    /// Copies the keys the Background API may use to its key file, or
    /// deletes the file when there are none. Reads nothing with no providers.
    public func syncServerKeys() {
        guard let serverKeysURL else { return }
        let keys = providers.isEmpty ? [:] : RemoteProviderServerKeys.keys(
            for: settings, backgroundAPIEnabled: backgroundAPIEnabled, store: keyStore)
        do {
            try RemoteProviderServerKeys.write(keys, to: serverKeysURL)
            serverKeysProblem = nil
        } catch {
            // A copy that should be gone is the case that matters: try the
            // plain unlink before reporting it.
            if keys.isEmpty, unlink(serverKeysURL.path) == 0 || errno == ENOENT {
                serverKeysProblem = nil
                return
            }
            serverKeysProblem = keys.isEmpty
                ? "TUFF could not delete the Background API's copy of your provider keys at \(serverKeysURL.path). Delete that file, or TUFF will try again when it next opens."
                : "TUFF could not update the Background API's copy of your provider keys, so the API may use an old key or none."
        }
    }
}
