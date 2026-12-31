#if os(macOS)
import Darwin
import Foundation
import TUFFModelCatalog

/// File operations relative to a selected directory. Every component is opened
/// without following symlinks; an open directory descriptor anchors the walk.
struct AppWorkspaceFiles: Sendable {
    let root: String
    private static let maximumBytes = 128 * 1024

    /// Where TUFF keeps the files that govern its tools: mcp.json, MCP
    /// approvals, settings and chats. `TUFF` may be a link to another drive.
    static func protectedFolders() -> [String] {
        let support = TUFFApplicationDirectories.applicationSupportURL().standardizedFileURL
        var folders: [String] = []
        for path in [support.path, support.appendingPathComponent("TUFF").path] {
            let real = canonicalPath(path) ?? path
            if !folders.contains(where: { real == $0 || real.hasPrefix($0 + "/") }) { folders.append(real) }
        }
        return folders
    }

    func relativePath(_ path: String) -> String {
        root == "/" && path.utf8.first == UInt8(ascii: "/") ? String(decoding: path.utf8.dropFirst(), as: UTF8.self) : path
    }

    /// The names in a relative path, or nil if it has an empty one, `.` or
    /// `..`. Split by byte, as the file system does: "/" and a combining mark
    /// after it are one Swift character that does not equal "/".
    private static func names(in path: String) -> [String]? {
        let names = path.utf8.split(separator: UInt8(ascii: "/"), omittingEmptySubsequences: false)
        guard !path.utf8.contains(0), names.allSatisfy({ !$0.isEmpty }) else { return nil }
        let strings = names.map { String(decoding: $0, as: UTF8.self) }
        return strings.contains(".") || strings.contains("..") ? nil : strings
    }

    private func openParent(_ requestedPath: String, writing: Bool = false) throws -> (Int32, String) {
        let path = relativePath(requestedPath)
        guard let components = Self.names(in: path), let name = components.last,
              canonicalPath(root) == root else {
            throw Failure("Use a relative path inside the selected folder, without symlinks.")
        }
        if writing, components.contains(where: { $0.lowercased() == ".git" }) {
            throw Failure("Writing inside .git is not allowed.")
        }
        let protectedIDs: [(dev: dev_t, ino: ino_t)] = writing ? {
            var ids: [(dev: dev_t, ino: ino_t)] = []
            for folder in Self.protectedFolders() {
                var s = stat()
                if stat(folder, &s) == 0 { ids.append((s.st_dev, s.st_ino)) }
            }
            let prefs = (NSHomeDirectory() as NSString)
                .appendingPathComponent("Library/Preferences/\(TUFFApplicationDirectories.preferencesSuiteName()).plist")
            var p = stat()
            if stat(prefs, &p) == 0 { ids.append((p.st_dev, p.st_ino)) }
            return ids
        }() : []
        let protectedPrefsPath: String? = writing ? (NSHomeDirectory() as NSString)
            .appendingPathComponent("Library/Preferences/\(TUFFApplicationDirectories.preferencesSuiteName()).plist") : nil
        func isProtected(_ info: stat) -> Bool {
            protectedIDs.contains { info.st_dev == $0.dev && info.st_ino == $0.ino }
        }
        func isProtected(_ fd: Int32) -> Bool {
            var info = stat()
            return fstat(fd, &info) == 0 && isProtected(info)
        }
        var parent = Darwin.open(root, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard parent >= 0 else { throw Failure("The selected folder is unavailable.") }
        // The selected folder may itself be somewhere inside TUFF's data.
        var ancestor = root, insideProtected = isProtected(parent)
        while !protectedIDs.isEmpty, !insideProtected, ancestor != "/" {
            ancestor = (ancestor as NSString).deletingLastPathComponent
            var info = stat()
            insideProtected = stat(ancestor, &info) == 0 && isProtected(info)
        }
        if insideProtected {
            close(parent)
            throw Failure("TUFF's own files cannot be changed from a chat.")
        }
        for component in components.dropLast() {
            let next = component.withCString { openat(parent, $0, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC) }
            close(parent)
            guard next >= 0 else { throw Failure("A directory is missing or is a symbolic link.") }
            if isProtected(next) {
                close(next)
                throw Failure("TUFF's own files cannot be changed from a chat.")
            }
            parent = next
        }
        if !protectedIDs.isEmpty {
            var targetInfo = stat()
            if name.withCString({ fstatat(parent, $0, &targetInfo, AT_SYMLINK_NOFOLLOW) }) == 0,
               isProtected(targetInfo) {
                close(parent)
                throw Failure("TUFF's own files cannot be changed from a chat.")
            }
        }
        if let protectedPrefsPath {
            let resolved = ((root as NSString).appendingPathComponent(path) as NSString).standardizingPath
            if resolved.caseInsensitiveCompare(protectedPrefsPath) == .orderedSame
                || resolved.caseInsensitiveCompare("/System/Volumes/Data" + protectedPrefsPath) == .orderedSame {
                close(parent)
                throw Failure("TUFF's own files cannot be changed from a chat.")
            }
        }
        return (parent, name)
    }

    private func openReadable(_ name: String, in parent: Int32) throws -> Int32? {
        var expected = stat()
        let status = name.withCString { fstatat(parent, $0, &expected, AT_SYMLINK_NOFOLLOW) }
        if status != 0, errno == ENOENT { return nil }
        guard status == 0, (expected.st_mode & S_IFMT) == S_IFREG, expected.st_nlink == 1 else {
            throw Failure("Only regular files without symbolic or hard links can be accessed.")
        }
        let fd = name.withCString { openat(parent, $0, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC) }
        guard fd >= 0 else { throw Failure("The file could not be opened; check its path and permissions.") }
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG, info.st_nlink == 1,
              info.st_ino == expected.st_ino, info.st_dev == expected.st_dev else {
            close(fd)
            throw Failure("Only regular files without hard links can be accessed.")
        }
        return fd
    }

    func isReadable(_ path: String) -> Bool {
        guard let (parent, name) = try? openParent(path) else { return false }
        defer { close(parent) }
        guard let fd = try? openReadable(name, in: parent) else { return false }
        close(fd)
        return true
    }

    func list(_ requestedPath: String) throws -> String {
        let path = requestedPath == "/" && root == "/" ? "." : relativePath(requestedPath)
        guard canonicalPath(root) == root else { throw Failure("The selected folder is unavailable.") }
        var directory = Darwin.open(root, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard directory >= 0 else { throw Failure("The selected folder is unavailable.") }
        if path != "." {
            guard let components = Self.names(in: path) else {
                close(directory); throw Failure("Use a relative directory inside the selected folder.")
            }
            for component in components {
                let next = component.withCString { openat(directory, $0, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC) }
                close(directory)
                guard next >= 0 else { throw Failure("A directory is missing or is a symbolic link.") }
                directory = next
            }
        }
        guard let stream = fdopendir(directory) else { close(directory); throw Failure("Could not list directory.") }
        defer { closedir(stream) }
        var entries: [String] = []
        while let entry = readdir(stream) {
            let name = withUnsafePointer(to: &entry.pointee.d_name) {
                $0.withMemoryRebound(to: CChar.self, capacity: Int(MAXNAMLEN) + 1) { String(cString: $0) }
            }
            if name == "." || name == ".." { continue }
            var label = AppFileNameText.safe(name)
            var info = stat()
            if name.withCString({ fstatat(directory, $0, &info, AT_SYMLINK_NOFOLLOW) }) == 0,
               (info.st_mode & S_IFMT) == S_IFDIR {
                label += "/"
            }
            entries.append(label)
            if entries.count >= 500 { break }
        }
        return entries.sorted().joined(separator: "\n") + (entries.count == 500 ? "\n[Listing limited to 500 entries.]" : "")
    }

    func read(_ path: String) throws -> String {
        let (parent, name) = try openParent(path)
        defer { close(parent) }
        guard let text = try read(name, in: parent) else { throw Failure("The file does not exist.") }
        return text
    }

    func editBase(_ path: String) throws -> String? {
        let (parent, name) = try openParent(path, writing: true)
        defer { close(parent) }
        return try read(name, in: parent)
    }

    private func read(_ name: String, in parent: Int32) throws -> String? {
        guard let fd = try openReadable(name, in: parent) else { return nil }
        defer { close(fd) }
        var bytes = [UInt8](repeating: 0, count: Self.maximumBytes + 1)
        var count = 0
        let capacity = bytes.count
        while count < capacity {
            let n = bytes.withUnsafeMutableBytes { Darwin.read(fd, $0.baseAddress!.advanced(by: count), capacity - count) }
            if n < 0 { if errno == EINTR { continue }; throw Failure("Could not read file.") }
            if n == 0 { break }; count += n
        }
        guard count <= Self.maximumBytes else { throw Failure("File exceeds the 128 KiB read limit.") }
        guard let text = String(bytes: bytes.prefix(count), encoding: .utf8) else { throw Failure("File is not UTF-8 text.") }
        return text
    }

    enum WriteCondition {
        case unconditional
        case matching(String?)
    }

    static func validateContent(_ content: String) throws {
        guard content.utf8.count <= maximumBytes else { throw Failure("Content exceeds the 128 KiB write limit.") }
    }

    func write(_ path: String, content: String, condition: WriteCondition = .unconditional) throws {
        try Self.validateContent(content)
        let bytes = Array(content.utf8)
        let (parent, name) = try openParent(path, writing: true)
        defer { close(parent) }
        var info = stat()
        let found = name.withCString { fstatat(parent, $0, &info, AT_SYMLINK_NOFOLLOW) }
        if found == 0 {
            guard (info.st_mode & S_IFMT) == S_IFREG, info.st_nlink == 1 else {
                throw Failure("Only regular files without hard links can be written.")
            }
        } else if errno != ENOENT { throw Failure("Could not inspect the destination.") }
        let temporary = ".tuff-write-" + UUID().uuidString
        let fd = temporary.withCString { openat(parent, $0, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600) }
        guard fd >= 0 else { throw Failure("Could not create the replacement file.") }
        var removesTemporary = true
        defer { close(fd); if removesTemporary { _ = temporary.withCString { unlinkat(parent, $0, 0) } } }
        if found == 0 { _ = fchmod(fd, info.st_mode & 0o777) }
        var offset = 0
        while offset < bytes.count {
            let n = bytes.withUnsafeBytes { Darwin.write(fd, $0.baseAddress!.advanced(by: offset), bytes.count - offset) }
            if n < 0 { if errno == EINTR { continue }; throw Failure("Could not write file.") }
            guard n > 0 else { throw Failure("Could not write file.") }; offset += n
        }
        let conflict = Failure("The file changed on disk. Discard this proposal and ask TUFF to try again.")
        let flags: UInt32
        switch condition {
        case .unconditional:
            flags = found == 0 ? 0 : UInt32(RENAME_EXCL)
        case .matching(let original):
            let current = try read(name, in: parent)
            if let original {
                guard let current, current.utf8.elementsEqual(original.utf8) else { throw conflict }
                var latest = stat()
                guard found == 0, name.withCString({ fstatat(parent, $0, &latest, AT_SYMLINK_NOFOLLOW) }) == 0,
                      latest.st_dev == info.st_dev, latest.st_ino == info.st_ino,
                      latest.st_mtimespec.tv_sec == info.st_mtimespec.tv_sec,
                      latest.st_mtimespec.tv_nsec == info.st_mtimespec.tv_nsec,
                      latest.st_ctimespec.tv_sec == info.st_ctimespec.tv_sec,
                      latest.st_ctimespec.tv_nsec == info.st_ctimespec.tv_nsec else { throw conflict }
            } else if current != nil {
                throw conflict
            }
            // Swapping instead of replacing keeps the file that was on disk,
            // so a save that lands after the checks above is put back rather
            // than lost.
            flags = UInt32(original == nil ? RENAME_EXCL : RENAME_SWAP)
        }
        let renamed = temporary.withCString { source in
            name.withCString { target in
                if flags == 0 { return renameat(parent, source, parent, target) }
                return renameatx_np(parent, source, parent, target, flags)
            }
        }
        if renamed != 0, errno == EEXIST || errno == ENOENT { throw conflict }
        guard renamed == 0 else { throw Failure("Could not replace the file.") }
        if case .matching(let original?) = condition {
            // The temporary name now holds the file that was replaced.
            var replaced = stat()
            let previous = try? read(temporary, in: parent)
            let unchanged = temporary.withCString { fstatat(parent, $0, &replaced, AT_SYMLINK_NOFOLLOW) } == 0
                && replaced.st_dev == info.st_dev && replaced.st_ino == info.st_ino
                && replaced.st_mtimespec.tv_sec == info.st_mtimespec.tv_sec
                && replaced.st_mtimespec.tv_nsec == info.st_mtimespec.tv_nsec
                && previous?.utf8.elementsEqual(original.utf8) == true
            if !unchanged {
                // Put the newer file back. Another save may still be landing,
                // so whatever ends up under the temporary name is kept rather
                // than deleted; this only happens in a narrow race.
                removesTemporary = false
                _ = temporary.withCString { source in
                    name.withCString { target in renameatx_np(parent, source, parent, target, UInt32(RENAME_SWAP)) }
                }
                throw Failure("The file changed on disk while applying. Check it; another version was kept as \(String(reflecting: temporary)) next to it.")
            }
        }
    }

    func edit(_ path: String, old: String, new: String) throws {
        let text = try read(path)
        try write(path, content: Self.replacing(old, with: new, in: text), condition: .matching(text))
    }

    func delete(_ path: String, matching original: String? = nil) throws {
        let (parent, name) = try openParent(path, writing: true)
        defer { close(parent) }
        var info = stat()
        let found = name.withCString { fstatat(parent, $0, &info, AT_SYMLINK_NOFOLLOW) }
        guard found == 0 else {
            if errno == ENOENT { throw Failure("The file does not exist.") }
            throw Failure("Could not inspect the file.")
        }
        guard (info.st_mode & S_IFMT) == S_IFREG, info.st_nlink == 1 else {
            throw Failure("Only regular files without symbolic or hard links can be deleted.")
        }
        guard let original else {
            guard name.withCString({ unlinkat(parent, $0, 0) }) == 0 else { throw Failure("Could not delete the file.") }
            return
        }
        // Moved aside before it is compared, so a save that lands meanwhile
        // is either in the file that is checked or safe under its own name.
        let conflict = Failure("The file changed on disk. Discard this proposal and ask TUFF to try again.")
        guard try read(name, in: parent)?.utf8.elementsEqual(original.utf8) == true else { throw conflict }
        let temporary = ".tuff-delete-" + UUID().uuidString
        func move(_ source: String, to target: String) -> Bool {
            source.withCString { from in
                target.withCString { renameatx_np(parent, from, parent, $0, UInt32(RENAME_EXCL)) }
            } == 0
        }
        guard move(name, to: temporary) else { throw Failure("Could not delete the file.") }
        guard (try? read(temporary, in: parent))?.utf8.elementsEqual(original.utf8) == true else {
            if move(temporary, to: name) { throw conflict }
            throw Failure("The file changed on disk while deleting. Check it; another version was kept as \(String(reflecting: temporary)) next to it.")
        }
        guard temporary.withCString({ unlinkat(parent, $0, 0) }) == 0 else {
            _ = move(temporary, to: name)
            throw Failure("Could not delete the file.")
        }
    }

    static func replacing(_ old: String, with new: String, in text: String) throws -> String {
        guard !old.isEmpty else { throw Failure("The old text must not be empty.") }
        let parts = text.components(separatedBy: old)
        guard parts.count == 2 else { throw Failure("The old text must occur exactly once; read the file and try again.") }
        return parts[0] + new + parts[1]
    }

    struct Failure: Error, CustomStringConvertible { let description: String; init(_ s: String) { description = s } }
}
#endif
