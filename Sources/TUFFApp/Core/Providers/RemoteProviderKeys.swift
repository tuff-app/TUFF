import Darwin
import Foundation
import Synchronization

/// Where provider API keys live, by `RemoteProvider.keyAccount`. The app uses
/// the login Keychain; tests use memory or a test-only Keychain service, so
/// no test reads or writes a real key.
public protocol RemoteProviderKeyStore: Sendable {
    func key(for account: String) -> String?
    func setKey(_ key: String, for account: String) throws
    func removeKey(for account: String) throws
}

public enum RemoteProviderKeyStoreError: Error, Equatable, CustomStringConvertible {
    case keychain(Int32)
    public var description: String {
        switch self {
        case .keychain(let status): "The Keychain refused the change (\(status))."
        }
    }
}

#if os(macOS)
/// One Keychain item per provider, readable only on this Mac while it is
/// unlocked and never synchronized. Keys are sent only to their provider:
/// never to the model, chats, settings, logs, bug reports or diagnostics.
public struct KeychainRemoteProviderKeyStore: RemoteProviderKeyStore {
    public static let service = "com.rexmhall09.TUFF.model-provider-key"
    private let items: AppKeychainPasswords

    /// Tests pass their own service name so they never touch the real items.
    public init(service: String = KeychainRemoteProviderKeyStore.service) {
        items = AppKeychainPasswords(service: service)
    }

    public func key(for account: String) -> String? { items.read(account) }

    public func setKey(_ key: String, for account: String) throws {
        do { try items.write(key, account: account, label: "TUFF model provider key") } catch {
            throw RemoteProviderKeyStoreError.keychain(error.status)
        }
    }

    public func removeKey(for account: String) throws {
        do { try items.remove(account) } catch { throw RemoteProviderKeyStoreError.keychain(error.status) }
    }
}
#endif

public final class InMemoryRemoteProviderKeyStore: RemoteProviderKeyStore, Sendable {
    private let keys: Mutex<[String: String]>
    public init(_ keys: [String: String] = [:]) { self.keys = Mutex(keys) }
    public func key(for account: String) -> String? { keys.withLock { $0[account] } }
    public func setKey(_ key: String, for account: String) throws {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        keys.withLock { $0[account] = trimmed.isEmpty ? nil : trimmed }
    }
    public func removeKey(for account: String) throws { _ = keys.withLock { $0.removeValue(forKey: account) } }
}

/// How the Background API gets provider keys.
///
/// The server is a separate launch agent with its own ad-hoc signature, so
/// reading the app's Keychain items from it can raise a Keychain prompt with
/// nobody there to answer it, or fail outright after an update changes the
/// signature. Handing keys over the control channel would not survive the
/// server starting at login before the app runs.
///
/// So the app copies the keys of providers allowed in the Background API to
/// this file, the same way the server's own API key is kept: in Application
/// Support/TUFF/Server, a 0700 folder, in a file only this user can read
/// (0600, written through a temporary file created 0600). The file exists only
/// while the Background API is on and at least one such provider has a key;
/// turning the API off, removing the provider or its key, or turning off its
/// Background API switch rewrites or deletes it. The Keychain stays the
/// source of truth.
public enum RemoteProviderServerKeys {
    public static func fileURL(applicationSupport: URL) -> URL {
        applicationSupport.appendingPathComponent("TUFF/Server/provider-keys.json", isDirectory: false)
    }

    /// Writes `keys`, or deletes the file when there are none.
    public static func write(_ keys: [String: String], to url: URL) throws {
        let fileManager = FileManager.default
        guard !keys.isEmpty else {
            if fileManager.fileExists(atPath: url.path) { try fileManager.removeItem(at: url) }
            return
        }
        let directory = url.deletingLastPathComponent()
        try fileManager.createDirectory(at: directory, withIntermediateDirectories: true,
                                        attributes: [.posixPermissions: 0o700])
        try? fileManager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(keys)
        let temporary = directory.appendingPathComponent(".provider-keys-\(UUID().uuidString)")
        let descriptor = temporary.path.withCString {
            Darwin.open($0, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0o600)
        }
        guard descriptor >= 0 else { throw CocoaError(.fileWriteNoPermission) }
        var written = 0
        let failed = data.withUnsafeBytes { buffer -> Bool in
            while written < buffer.count {
                let count = Darwin.write(descriptor, buffer.baseAddress! + written, buffer.count - written)
                if count < 0 { if errno == EINTR { continue }; return true }
                written += count
            }
            return false
        }
        fsync(descriptor)
        Darwin.close(descriptor)
        guard !failed, rename(temporary.path, url.path) == 0 else {
            unlink(temporary.path)
            throw CocoaError(.fileWriteUnknown)
        }
    }

    /// The keys, when the file exists, is a regular file owned by this user
    /// and readable by nobody else. Anything else is ignored.
    /// The checks run on the open file itself, so the path cannot be
    /// swapped for a symlink or another file between checking and reading.
    public static func read(at url: URL) -> [String: String] {
        let descriptor = url.path.withCString { Darwin.open($0, O_RDONLY | O_NOFOLLOW | O_CLOEXEC) }
        guard descriptor >= 0 else { return [:] }
        let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        var status = stat()
        guard fstat(descriptor, &status) == 0, (status.st_mode & S_IFMT) == S_IFREG,
              status.st_uid == getuid(), status.st_mode & 0o077 == 0,
              status.st_size <= maximumFileBytes,
              let data = try? handle.read(upToCount: maximumFileBytes + 1),
              data.count <= maximumFileBytes,
              let keys = try? JSONDecoder().decode([String: String].self, from: data) else { return [:] }
        return keys
    }

    static let maximumFileBytes = 1 << 20

    /// The keys the server should hold: providers allowed in the Background
    /// API that have a key, and only while the API is on.
    public static func keys(for settings: RemoteProviderSettings, backgroundAPIEnabled: Bool,
                            store: any RemoteProviderKeyStore) -> [String: String] {
        guard backgroundAPIEnabled else { return [:] }
        var keys: [String: String] = [:]
        for provider in settings.providers where provider.servesBackgroundAPI {
            if let account = provider.keyAccount, let key = store.key(for: account) { keys[account] = key }
        }
        return keys
    }
}

/// Re-reads the server's key file only when it changed. Never touches the
/// disk while no provider needs a key.
public final class RemoteProviderServerKeySource: Sendable {
    private struct State { var keys: [String: String] = [:]; var modified: Date?; var loaded = false }
    public let url: URL?
    private let state = Mutex(State())

    public init(url: URL?) { self.url = url }

    /// The key for `account` (a `RemoteProvider.keyAccount`).
    public func key(for account: String) -> String? {
        guard let url else { return nil }
        let modified = (try? FileManager.default.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date
        return state.withLock { state in
            if !state.loaded || modified != state.modified {
                state.loaded = true
                state.modified = modified
                state.keys = RemoteProviderServerKeys.read(at: url)
            }
            return state.keys[account]
        }
    }
}
