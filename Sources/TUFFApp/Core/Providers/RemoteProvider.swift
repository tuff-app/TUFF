import Darwin
import Foundation
import Synchronization
import TUFFModelCatalog

/// The wire protocol a provider speaks.
public enum RemoteProviderKind: String, Codable, CaseIterable, Sendable, Identifiable {
    /// `POST {base}/chat/completions` and `GET {base}/models`: OpenAI,
    /// OpenRouter, Groq, Ollama, LM Studio and most other servers.
    case openAICompatible = "openai-compatible"
    /// Anthropic's Messages API.
    case anthropic

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .openAICompatible: "OpenAI-compatible"
        case .anthropic: "Anthropic"
        }
    }

    public var defaultBaseURL: String {
        switch self {
        case .openAICompatible: ""
        case .anthropic: "https://api.anthropic.com"
        }
    }

    /// Anthropic always needs a key. An OpenAI-compatible server on this Mac
    /// usually does not.
    public var requiresKey: Bool { self == .anthropic }
}

/// A model provider the user added. Nothing here is secret: the API key lives
/// in the Keychain under `id`.
public struct RemoteProvider: Codable, Equatable, Sendable, Identifiable {
    /// Stable and never shown. Remote model IDs and saved chats refer to it,
    /// so renaming a provider keeps them working.
    public var id: String
    public var name: String
    public var kind: RemoteProviderKind
    public var baseURL: String
    /// The provider's model IDs offered in TUFF, in the order shown.
    public var models: [String]
    /// Whether the Background API may forward requests to this provider. Off
    /// until the user turns it on; its key is handed to the server only while
    /// this is on.
    public var servesBackgroundAPI: Bool

    public init(id: String, name: String, kind: RemoteProviderKind, baseURL: String,
                models: [String] = [], servesBackgroundAPI: Bool = false) {
        self.id = id
        self.name = name
        self.kind = kind
        self.baseURL = baseURL
        self.models = models
        self.servesBackgroundAPI = servesBackgroundAPI
    }

    enum CodingKeys: String, CodingKey { case id, name, kind, baseURL, models, servesBackgroundAPI }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        name = try container.decode(String.self, forKey: .name)
        kind = try container.decode(RemoteProviderKind.self, forKey: .kind)
        baseURL = try container.decode(String.self, forKey: .baseURL)
        models = try container.decodeIfPresent([String].self, forKey: .models) ?? []
        servesBackgroundAPI = try container.decodeIfPresent(Bool.self, forKey: .servesBackgroundAPI) ?? false
    }

    /// Whether requests leave this Mac. A server on loopback is still an
    /// external provider, but it is not off the Mac.
    public var isOnThisMac: Bool {
        guard let host = URL(string: baseURL)?.host else { return false }
        return RemoteProviderEndpoint.isLoopbackHost(host)
    }

    /// Where the key may be sent: the validated base URL's scheme, host and
    /// port. Nil when the base URL breaks the transport rule.
    public var origin: String? {
        guard let url = try? RemoteProviderEndpoint.validatedBaseURL(baseURL),
              let scheme = url.scheme, let host = url.host else { return nil }
        let shownHost = host.contains(":") ? "[\(host)]" : host
        return "\(scheme)://\(shownHost)" + (url.port.map { ":\($0)" } ?? "")
    }

    /// The Keychain account that holds this provider's key. It names the
    /// origin as well as the provider, so a key saved for one host is never
    /// found, and never sent, once the base URL points somewhere else, even
    /// if the providers file is edited by hand.
    public var keyAccount: String? { origin.map { id + "@" + $0 } }

    public func modelID(_ model: String) -> RemoteModelID {
        RemoteModelID(providerID: id, modelID: model)
    }

    /// A provider ID derived from a name: lowercase letters, digits and
    /// hyphens, unique among `existing`.
    public static func makeID(name: String, existing: Set<String>) -> String {
        var slug = ""
        for scalar in name.lowercased().unicodeScalars {
            if ("a"..."z").contains(scalar) || ("0"..."9").contains(scalar) {
                slug.unicodeScalars.append(scalar)
            } else if !slug.isEmpty, slug.last != "-" {
                slug.append("-")
            }
        }
        while slug.hasSuffix("-") { slug.removeLast() }
        slug = String(slug.prefix(24))
        if slug.isEmpty { slug = "provider" }
        var candidate = slug
        var suffix = 2
        while existing.contains(candidate) {
            candidate = "\(slug)-\(suffix)"
            suffix += 1
        }
        return candidate
    }

    public static func isValidID(_ id: String) -> Bool {
        !id.isEmpty && id.count <= 40 && id.unicodeScalars.allSatisfy {
            ("a"..."z").contains($0) || ("0"..."9").contains($0) || $0 == "-"
        }
    }
}

/// A remote model as TUFF names it everywhere a model ID is a string: the
/// chat's selection, a saved conversation, and the Background API's `model`.
///
/// `provider:<provider ID>/<model ID>`. The provider ID never contains a
/// slash, so everything after the first one is the provider's own model ID,
/// which may contain slashes and colons (`openai/gpt-5`, `llama3.2:3b`).
public struct RemoteModelID: Hashable, Sendable, CustomStringConvertible {
    public static let prefix = "provider:"
    public let providerID: String
    public let modelID: String

    public init(providerID: String, modelID: String) {
        self.providerID = providerID
        self.modelID = modelID
    }

    public init?(_ rawValue: String) {
        guard rawValue.hasPrefix(Self.prefix) else { return nil }
        let rest = rawValue.dropFirst(Self.prefix.count)
        guard let slash = rest.firstIndex(of: "/") else { return nil }
        let provider = String(rest[..<slash])
        let model = String(rest[rest.index(after: slash)...])
        guard RemoteProvider.isValidID(provider), Self.isValidModel(model) else { return nil }
        providerID = provider
        modelID = model
    }

    public var rawValue: String { Self.prefix + providerID + "/" + modelID }
    public var description: String { rawValue }

    /// A provider's model ID as typed or listed: printable, no whitespace,
    /// and short enough to be a name.
    public static func isValidModel(_ model: String) -> Bool {
        !model.isEmpty && model.utf8.count <= 256 && model.unicodeScalars.allSatisfy {
            $0.value > 0x20 && $0.value != 0x7F && !CharacterSet.whitespacesAndNewlines.contains($0)
        }
    }
}

public enum RemoteProviderEndpointError: Error, Equatable, Sendable, CustomStringConvertible {
    case empty
    case unparseable
    case unsupportedScheme
    case plainHTTPOffLocalNetwork
    case credentialsInURL
    case queryOrFragment

    public var description: String {
        switch self {
        case .empty: "Enter the provider's base URL."
        case .unparseable: "That is not a URL TUFF can use."
        case .unsupportedScheme: "The URL must start with https://, or http:// for a server on this Mac or your local network."
        case .plainHTTPOffLocalNetwork: "Plain http:// is only allowed for localhost or a local network address such as 192.168.1.20. Use https:// for anything else."
        case .credentialsInURL: "Put the key in the API key field, not in the URL."
        case .queryOrFragment: "The base URL cannot have a query or fragment."
        }
    }
}

/// The transport rule for providers. It is separate from the web tools'
/// public-host check on purpose: a provider may be a server on this Mac or
/// the local network, which web search must never reach.
public enum RemoteProviderEndpoint {
    /// The URL a provider's paths are appended to, without a trailing slash.
    /// https everywhere; plain http only for this Mac and local-network hosts.
    public static func validatedBaseURL(_ text: String) throws -> URL {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw RemoteProviderEndpointError.empty }
        guard trimmed.unicodeScalars.allSatisfy({ $0.value > 0x20 && $0.value != 0x7F }) else {
            throw RemoteProviderEndpointError.unparseable
        }
        guard let components = URLComponents(string: trimmed) else {
            throw RemoteProviderEndpointError.unparseable
        }
        // No scheme at all ("api.openai.com/v1") gets the same answer as a
        // wrong one: say which schemes work.
        guard let scheme = components.scheme?.lowercased(), scheme == "https" || scheme == "http" else {
            throw RemoteProviderEndpointError.unsupportedScheme
        }
        guard let host = components.host, !host.isEmpty else {
            throw RemoteProviderEndpointError.unparseable
        }
        guard components.user == nil, components.password == nil else {
            throw RemoteProviderEndpointError.credentialsInURL
        }
        guard components.query == nil, components.fragment == nil else {
            throw RemoteProviderEndpointError.queryOrFragment
        }
        if scheme == "http", !isLocalNetworkHost(host) {
            throw RemoteProviderEndpointError.plainHTTPOffLocalNetwork
        }
        var normalized = components
        normalized.scheme = scheme
        while normalized.path.hasSuffix("/") { normalized.path.removeLast() }
        guard let url = normalized.url, url.host != nil else { throw RemoteProviderEndpointError.unparseable }
        return url
    }

    /// `localhost`, 127.0.0.0/8 and ::1. Names other than `localhost` are not
    /// resolved, so a DNS answer can never turn plain http on.
    public static func isLoopbackHost(_ host: String) -> Bool {
        let name = bare(host)
        if name == "localhost" || name == "localhost." { return true }
        return TUFFBackgroundServerSettings.isLoopback(name)
    }

    /// This Mac, or an address only reachable on a local network: private
    /// IPv4 (10/8, 172.16/12, 192.168/16), link-local, the 100.64/10 range
    /// that Tailscale and carrier NAT use, IPv6 unique-local and link-local
    /// addresses. Names other than `localhost` are not accepted: a name
    /// such as `nas.local` can resolve anywhere, and plain http would then
    /// send the key and the chat in the clear.
    public static func isLocalNetworkHost(_ host: String) -> Bool {
        if isLoopbackHost(host) { return true }
        let name = bare(host)
        var v4 = in_addr()
        if inet_pton(AF_INET, name, &v4) == 1 {
            let address = UInt32(bigEndian: v4.s_addr)
            let a = address >> 24, b = (address >> 16) & 0xFF
            return a == 10 || (a == 172 && (16...31).contains(b)) || (a == 192 && b == 168)
                || (a == 169 && b == 254) || (a == 100 && (64...127).contains(b))
        }
        var v6 = in6_addr()
        let unscoped = name.split(separator: "%", maxSplits: 1).first.map(String.init) ?? name
        guard inet_pton(AF_INET6, unscoped, &v6) == 1 else { return false }
        return withUnsafeBytes(of: &v6) { bytes in
            (bytes[0] & 0xFE) == 0xFC || (bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0x80)
        }
    }

    private static func bare(_ host: String) -> String {
        var name = host.lowercased()
        if name.hasPrefix("["), name.hasSuffix("]") { name = String(name.dropFirst().dropLast()) }
        return name
    }

    /// `base` + `path`, where `path` starts with a slash. The result always
    /// has the base's scheme, host and port, so a key can only go there.
    static func url(_ base: URL, _ path: String) -> URL {
        URL(string: base.absoluteString + path) ?? base
    }
}

/// The providers file. The app writes it and the Background API reads it, so
/// it lives in Application Support rather than in the app's preferences. It
/// holds no keys.
public struct RemoteProviderSettings: Codable, Equatable, Sendable {
    public static let currentVersion = 1
    public var version: Int
    public var providers: [RemoteProvider]

    public init(providers: [RemoteProvider] = []) {
        version = Self.currentVersion
        self.providers = providers
    }

    public func provider(id: String) -> RemoteProvider? {
        providers.first { $0.id == id }
    }

    /// The provider and model a model ID names, when the provider exists and
    /// offers that model.
    public func resolve(_ id: RemoteModelID) -> RemoteProvider? {
        guard let provider = provider(id: id.providerID), provider.models.contains(id.modelID) else {
            return nil
        }
        return provider
    }
}

public enum RemoteProviderSettingsStore {
    public enum LoadResult: Equatable, Sendable {
        case missing
        case loaded(RemoteProviderSettings)
        case newer(version: Int)
        case unreadable
    }

    public enum SaveError: Error, Equatable {
        case newerVersionOnDisk(Int)
    }

    public static func fileURL(applicationSupport: URL = TUFFApplicationDirectories.applicationSupportURL()) -> URL {
        applicationSupport.appendingPathComponent("TUFF/Providers/providers.json", isDirectory: false)
    }

    public static func load(from url: URL) -> LoadResult {
        guard let data = try? Data(contentsOf: url) else {
            return FileManager.default.fileExists(atPath: url.path) ? .unreadable : .missing
        }
        struct Stamp: Decodable { let version: Int }
        guard let stamp = try? JSONDecoder().decode(Stamp.self, from: data) else { return .unreadable }
        guard stamp.version <= RemoteProviderSettings.currentVersion else { return .newer(version: stamp.version) }
        guard let settings = try? JSONDecoder().decode(RemoteProviderSettings.self, from: data) else {
            return .unreadable
        }
        // A hand-edited entry that breaks the rules is dropped rather than
        // trusted: the transport check runs again before every request too.
        var valid = settings
        valid.providers = settings.providers.filter {
            RemoteProvider.isValidID($0.id) && (try? RemoteProviderEndpoint.validatedBaseURL($0.baseURL)) != nil
        }
        return .loaded(valid)
    }

    public static func save(_ settings: RemoteProviderSettings, to url: URL) throws {
        if case .newer(let version) = load(from: url) { throw SaveError.newerVersionOnDisk(version) }
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700])
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        var data = try encoder.encode(settings)
        data.append(0x0A)
        try data.write(to: url, options: .atomic)
    }
}

/// Reads the providers file again only when it changed. The Background API
/// keeps one, so a provider added in the app is served without a restart.
public final class RemoteProviderSettingsSource: Sendable {
    private struct State { var settings = RemoteProviderSettings(); var modified: Date?; var loaded = false }
    public let url: URL?
    private let state: Mutex<State>

    public init(url: URL?, fallback: RemoteProviderSettings = RemoteProviderSettings()) {
        self.url = url
        state = Mutex(State(settings: fallback))
    }

    public var current: RemoteProviderSettings {
        guard let url else { return state.withLock { $0.settings } }
        let modified = (try? FileManager.default.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date
        return state.withLock { state in
            if !state.loaded || modified != state.modified {
                state.loaded = true
                state.modified = modified
                switch RemoteProviderSettingsStore.load(from: url) {
                case .loaded(let settings): state.settings = settings
                case .missing: state.settings = RemoteProviderSettings()
                case .newer, .unreadable: break
                }
            }
            return state.settings
        }
    }
}
