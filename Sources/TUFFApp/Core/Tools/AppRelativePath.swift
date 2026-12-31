/// Splits paths the way the file system does.
enum AppRelativePath {
    /// The names in a relative path, or nil if it has an empty one, `.` or
    /// `..`. Split by byte: "/" and a combining mark after it are one Swift
    /// character that does not equal "/".
    static func names(in path: some StringProtocol) -> [String]? {
        let names = path.utf8.split(separator: UInt8(ascii: "/"), omittingEmptySubsequences: false)
        guard !path.utf8.contains(0), names.allSatisfy({ !$0.isEmpty }) else { return nil }
        let strings = names.map { String(decoding: $0, as: UTF8.self) }
        return strings.contains(".") || strings.contains("..") ? nil : strings
    }

    /// `path` below `root`, which ends in "/", or nil if it is not there.
    static func below(_ root: String, _ path: String) -> String? {
        guard path.utf8.starts(with: root.utf8) else { return nil }
        return String(decoding: path.utf8.dropFirst(root.utf8.count), as: UTF8.self)
    }
}
