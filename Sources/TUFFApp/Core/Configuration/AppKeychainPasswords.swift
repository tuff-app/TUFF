import Foundation
#if os(macOS)
import Security

/// Generic-password items in the login Keychain under one service, one item
/// per account. Readable only on this Mac while it is unlocked, and never
/// synchronized. Search keys and model provider keys both live here.
public struct AppKeychainPasswords: Sendable {
    public let service: String

    public init(service: String) {
        self.service = service
    }

    private func query(_ account: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: service,
         kSecAttrAccount as String: account]
    }

    public func read(_ account: String) -> String? {
        var request = query(account)
        request[kSecReturnData as String] = true
        request[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        guard SecItemCopyMatching(request as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data,
              let value = String(data: data, encoding: .utf8), !value.isEmpty else { return nil }
        return value
    }

    /// Saves `value`, trimmed. An empty value removes the item. Throws the
    /// Keychain's status when it refuses.
    public func write(_ value: String, account: String, label: String) throws(KeychainStatus) {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return try remove(account) }
        let data = Data(trimmed.utf8)
        let update = SecItemUpdate(query(account) as CFDictionary,
                                   [kSecValueData as String: data] as CFDictionary)
        if update == errSecSuccess { return }
        guard update == errSecItemNotFound else { throw KeychainStatus(update) }
        var item = query(account)
        item[kSecValueData as String] = data
        item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        item[kSecAttrLabel as String] = label
        let status = SecItemAdd(item as CFDictionary, nil)
        guard status == errSecSuccess else { throw KeychainStatus(status) }
    }

    public func remove(_ account: String) throws(KeychainStatus) {
        let status = SecItemDelete(query(account) as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else { throw KeychainStatus(status) }
    }

    /// Every account with an item under this service. Used to clean up.
    public func accounts() -> [String] {
        var request: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                      kSecAttrService as String: service,
                                      kSecReturnAttributes as String: true,
                                      kSecMatchLimit as String: kSecMatchLimitAll]
        request[kSecReturnData as String] = false
        var items: CFTypeRef?
        guard SecItemCopyMatching(request as CFDictionary, &items) == errSecSuccess,
              let list = items as? [[String: Any]] else { return [] }
        return list.compactMap { $0[kSecAttrAccount as String] as? String }
    }

    public struct KeychainStatus: Error, Equatable, Sendable {
        public let status: OSStatus
        public init(_ status: OSStatus) { self.status = status }
    }
}
#endif
