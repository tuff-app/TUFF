import CryptoKit
import Darwin
import Foundation
import Security
import TUFFModelCatalog

/// Stable identity and private filesystem paths for one installed TUFF
/// Application Support root. Local preview builds naturally get separate hosts.
public struct ServingHostProfile: Sendable, Equatable {
    public let applicationSupportURL: URL
    public let profileIdentity: String
    public let serverDirectoryURL: URL
    /// `Application Support/TUFF` as it was found: a real folder, or the
    /// symlink someone left there after moving the folder to another drive.
    let tuffFolderURL: URL
    public let socketURL: URL
    public let lockURL: URL
    public let tokenURL: URL
    public let clientIDURL: URL
    public let clientDirectoryURL: URL
    public let identityURL: URL
    /// The identifier the profile was derived from; a host launched for this
    /// profile must be given the same one.
    public let bundleIdentifier: String

    public init(applicationSupportURL: URL, bundleIdentifier: String) throws {
        let support = applicationSupportURL.resolvingSymlinksInPath().standardizedFileURL
        guard support.isFileURL, !bundleIdentifier.isEmpty else {
            throw ServingHostProfileError.invalidProfile
        }
        self.applicationSupportURL = support
        self.bundleIdentifier = bundleIdentifier
        let material = "\(getuid())\n\(bundleIdentifier)\n\(support.path)"
        let digest = SHA256.hash(data: Data(material.utf8))
            .map { String(format: "%02x", $0) }.joined()
        profileIdentity = digest
        // The identity above stays bound to the Application Support path, so a
        // folder moved behind a symlink keeps its profile, token and clients.
        tuffFolderURL = support.appendingPathComponent("TUFF", isDirectory: true)
        let base = Self.followingOwnLink(tuffFolderURL)
            .appendingPathComponent("Server", isDirectory: true)
        serverDirectoryURL = base
        lockURL = base.appendingPathComponent("serving-host.lock")
        tokenURL = base.appendingPathComponent("serving-host-token")
        clientIDURL = base.appendingPathComponent("serving-client-id")
        clientDirectoryURL = base.appendingPathComponent("client-identities", isDirectory: true)
        identityURL = base.appendingPathComponent("serving-profile-identity")

        // macOS limits sun_path to a little over 100 bytes. Keep the live socket
        // in a private temporary directory named by a digest of this profile;
        // persistent ownership and identity remain in Application Support.
        let shortID = String(digest.prefix(24))
        let socketDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-serving-\(getuid())-\(shortID)", isDirectory: true)
        socketURL = socketDirectory.appendingPathComponent("s")
        guard socketURL.path.utf8.count < MemoryLayout<sockaddr_un>.size else {
            throw ServingHostProfileError.socketPathTooLong
        }
    }

    /// The profile of the Application Support root this process runs against.
    /// The bundle identifier comes from, in order: the caller, the environment,
    /// the main bundle, or the `.app` that contains this executable. A local
    /// preview therefore never shares a host with another installation.
    public static func forCurrentProcess(
        bundleIdentifier: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> ServingHostProfile {
        let identifier = bundleIdentifier
            ?? environment["TUFF_SERVING_BUNDLE_ID"]
            ?? Bundle.main.bundleIdentifier
            ?? enclosingAppBundleIdentifier()
            ?? "tuff.unbundled"
        return try ServingHostProfile(
            applicationSupportURL: TUFFApplicationDirectories.applicationSupportURL(
                environment: environment),
            bundleIdentifier: identifier)
    }

    private static func enclosingAppBundleIdentifier() -> String? {
        var url = (Bundle.main.executableURL
            ?? URL(fileURLWithPath: CommandLine.arguments.first ?? "")).resolvingSymlinksInPath()
        while url.path != "/" {
            if url.pathExtension == "app" { return Bundle(url: url)?.bundleIdentifier }
            url.deleteLastPathComponent()
        }
        return nil
    }

    /// Creates or verifies the private profile directory and its identity file.
    /// An identity mismatch or a symlink substitution fails closed.
    public func prepare() throws {
        try Self.verifyLinkResolves(tuffFolderURL)
        let followedFolder = serverDirectoryURL.deletingLastPathComponent()
        if followedFolder != tuffFolderURL {
            // Before anything is created there.
            try Self.verifyTrustedPath(followedFolder)
            try Self.verifyVolumeKeepsOwnership(followedFolder)
        }
        try Self.makePrivateDirectory(serverDirectoryURL)
        try Self.verifyOwnedDirectory(serverDirectoryURL.deletingLastPathComponent())
        try Self.verifyPrivateDirectory(serverDirectoryURL)
        if followedFolder != tuffFolderURL, Self.aclGrants(serverDirectoryURL, anyOf: nil) {
            throw ServingHostProfileError.untrustedFolder(serverDirectoryURL.path)
        }
        try Self.verifyVolumeKeepsOwnership(serverDirectoryURL)
        try Self.makePrivateDirectory(clientDirectoryURL)
        try Self.verifyPrivateDirectory(clientDirectoryURL)
        if let stored = try Self.readPrivateFile(identityURL) {
            guard stored == profileIdentity else {
                throw ServingHostProfileError.profileIdentityMismatch
            }
        } else {
            try Self.createPrivateFile(identityURL, contents: profileIdentity)
            guard try Self.readPrivateFile(identityURL) == profileIdentity else {
                throw ServingHostProfileError.profileIdentityMismatch
            }
        }
        let socketDirectory = socketURL.deletingLastPathComponent()
        try Self.makePrivateDirectory(socketDirectory)
        try Self.verifyPrivateDirectory(socketDirectory)
    }

    /// Returns the stable ID used by this app client across host restarts.
    public func clientID() throws -> UUID {
        try clientID(for: "gui")
    }

    /// Stable identity per client surface in this profile. Distinct clients
    /// can attach concurrently, while reconnects retain their session namespace.
    public func clientID(for clientName: String) throws -> UUID {
        try prepare()
        guard !clientName.isEmpty, clientName.utf8.count <= 32,
              clientName.utf8.allSatisfy({
                  (48...57).contains($0) || (97...122).contains($0) || $0 == 45
              }) else { throw ServingHostProfileError.invalidClientName }
        let url = clientName == "gui" ? clientIDURL
            : clientDirectoryURL.appendingPathComponent("\(clientName).id")
        if let text = try Self.readPrivateFile(url), let id = UUID(uuidString: text) {
            return id
        }
        let id = UUID()
        try Self.createPrivateFile(url, contents: id.uuidString)
        guard let saved = try Self.readPrivateFile(url),
              let resolved = UUID(uuidString: saved) else {
            throw ServingHostProfileError.unsafeFile(url.lastPathComponent)
        }
        return resolved
    }

    /// Reads or creates the 256-bit authentication token without following a
    /// symlink and verifies owner, file type, mode and link count.
    public func token() throws -> String {
        try prepare()
        if let existing = try Self.readPrivateFile(tokenURL) {
            guard existing.utf8.count == 64,
                  existing.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
            else { throw ServingHostProfileError.invalidToken }
            return existing
        }
        var bytes = [UInt8](repeating: 0, count: 32)
        guard SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes) == errSecSuccess else {
            throw ServingHostProfileError.randomUnavailable
        }
        let value = bytes.map { String(format: "%02x", $0) }.joined()
        try Self.createPrivateFile(tokenURL, contents: value)
        guard let saved = try Self.readPrivateFile(tokenURL), saved == value
                || (saved.utf8.count == 64
                    && saved.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }))
        else { throw ServingHostProfileError.invalidToken }
        return saved
    }

    public func acquireHostLease() throws -> ServingHostLease? {
        try prepare()
        let fd = lockURL.path.withCString {
            open($0, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, mode_t(0o600))
        }
        guard fd >= 0 else { throw ServingHostProfileError.systemCall("open host lock", errno) }
        var info = stat()
        guard fstat(fd, &info) == 0,
              (info.st_mode & S_IFMT) == S_IFREG,
              info.st_uid == getuid(), info.st_nlink == 1,
              (info.st_mode & 0o077) == 0 else {
            close(fd)
            throw ServingHostProfileError.unsafeFile("serving-host.lock")
        }
        if flock(fd, LOCK_EX | LOCK_NB) == 0 { return ServingHostLease(fd: fd) }
        let code = errno
        close(fd)
        if code == EWOULDBLOCK || code == EAGAIN { return nil }
        throw ServingHostProfileError.systemCall("lock host", code)
    }

    /// People with little internal storage move `Application Support/TUFF` to
    /// another drive and leave a symlink in its place. A link this user made
    /// is followed to the folder it names, which then has to pass the same
    /// checks as an ordinary folder: a real directory this user owns, holding a
    /// real `Server` directory (a symlinked `Server` is still refused). A link
    /// owned by anyone else, or one that does not resolve, is left as it is
    /// and refused by `prepare()`.
    static func followingOwnLink(_ url: URL) -> URL {
        var info = stat()
        guard url.path.withCString({ lstat($0, &info) }) == 0,
              (info.st_mode & S_IFMT) == S_IFLNK, info.st_uid == getuid(),
              let resolved = realpath(url.path, nil) else { return url }
        defer { free(resolved) }
        return URL(fileURLWithPath: String(cString: resolved), isDirectory: true)
    }

    /// A link to a drive that is not connected gets its own message rather
    /// than a generic refusal, and nothing is created in its place.
    private static func verifyLinkResolves(_ url: URL) throws {
        var info = stat()
        guard url.path.withCString({ lstat($0, &info) }) == 0,
              (info.st_mode & S_IFMT) == S_IFLNK else { return }
        guard info.st_uid == getuid() else {
            throw ServingHostProfileError.unsafeDirectory(url.lastPathComponent)
        }
        if followingOwnLink(url) == url {
            let destination = (try? FileManager.default.destinationOfSymbolicLink(atPath: url.path))
                ?? url.path
            throw ServingHostProfileError.linkedFolderUnavailable(destination)
        }
    }

    /// Owning the folder a link leads to is not enough: whoever can rename
    /// entries in it or in a folder above it can swap `Server` or the path
    /// after these checks, and every later open walks the path again. So, as
    /// for SSH's StrictModes, the folder and each folder above it must belong
    /// to root or this user and must not be writable by anyone else, unless
    /// its sticky bit stops others renaming what they don't own (as on /tmp).
    /// Inside the home folder this always holds; it matters for a folder on
    /// another drive. `url` is a realpath, so no component is a symlink.
    /// Access control lists count too: an entry can let another user add,
    /// rename or delete in a folder whose mode looks private, and an
    /// inheritable one can open the 0600 files later created inside. So the
    /// folder itself may carry no entry that grants anything, and the folders
    /// above it none that grants changing their contents. Deny entries, such
    /// as the "everyone deny delete" on home folders, are fine.
    private static func verifyTrustedPath(_ url: URL) throws {
        var folder = url
        while true {
            var info = stat()
            guard folder.path.withCString({ lstat($0, &info) }) == 0,
                  (info.st_mode & S_IFMT) == S_IFDIR,
                  info.st_uid == 0 || info.st_uid == getuid(),
                  (info.st_mode & 0o022) == 0 || (info.st_mode & S_ISVTX) != 0,
                  !aclGrants(folder, anyOf: folder == url ? nil : changingContents) else {
                throw ServingHostProfileError.untrustedFolder(folder.path)
            }
            if folder.path == "/" { return }
            folder.deleteLastPathComponent()
        }
    }

    private static let changingContents: [acl_perm_t] = [
        ACL_WRITE_DATA, ACL_APPEND_DATA, ACL_DELETE, ACL_DELETE_CHILD,
        ACL_WRITE_ATTRIBUTES, ACL_WRITE_EXTATTRIBUTES, ACL_WRITE_SECURITY, ACL_CHANGE_OWNER,
    ]

    /// Whether `url` has an allow entry granting any of `permissions`, or any
    /// allow entry at all when `permissions` is nil. Unreadable ACLs count as
    /// granting.
    static func aclGrants(_ url: URL, anyOf permissions: [acl_perm_t]?) -> Bool {
        guard let acl = url.path.withCString({ acl_get_link_np($0, ACL_TYPE_EXTENDED) }) else {
            return errno != ENOENT
        }
        defer { acl_free(UnsafeMutableRawPointer(acl)) }
        var entry: acl_entry_t?
        var id = ACL_FIRST_ENTRY.rawValue
        while acl_get_entry(acl, id, &entry) == 0, let current = entry {
            id = ACL_NEXT_ENTRY.rawValue
            var tag = ACL_UNDEFINED_TAG
            guard acl_get_tag_type(current, &tag) == 0 else { return true }
            guard tag == ACL_EXTENDED_ALLOW else { continue }
            guard let permissions else { return true }
            var permset: acl_permset_t?
            guard acl_get_permset(current, &permset) == 0, let permset else { return true }
            if permissions.contains(where: { acl_get_perm_np(permset, $0) != 0 }) { return true }
        }
        return false
    }

    /// Owner and mode checks mean nothing on a volume that ignores ownership:
    /// every user sees its files as their own. That is the default for many
    /// external drives, and exFAT keeps no permissions at all, so the serving
    /// token could be read by anyone else on the Mac.
    private static func verifyVolumeKeepsOwnership(_ url: URL) throws {
        var volume = statfs()
        guard url.path.withCString({ statfs($0, &volume) }) == 0 else {
            throw ServingHostProfileError.systemCall("check the volume of \(url.lastPathComponent)", errno)
        }
        guard volume.f_flags & UInt32(MNT_IGNORE_OWNERSHIP) == 0 else {
            let mountPoint = withUnsafeBytes(of: volume.f_mntonname) {
                String(decoding: $0.prefix(while: { $0 != 0 }), as: UTF8.self)
            }
            throw ServingHostProfileError.volumeIgnoresOwnership(
                FileManager.default.displayName(atPath: mountPoint))
        }
    }

    /// Creates `url` (and any missing parents) so that it is never visible with
    /// looser permissions: concurrent processes preparing one profile must not
    /// observe a half-configured directory. Existing directories are verified
    /// by the caller.
    fileprivate static func makePrivateDirectory(_ url: URL) throws {
        let parent = url.deletingLastPathComponent()
        if !FileManager.default.fileExists(atPath: parent.path) {
            try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        }
        if url.path.withCString({ mkdir($0, 0o700) }) != 0, errno != EEXIST {
            throw ServingHostProfileError.systemCall("create \(url.lastPathComponent)", errno)
        }
    }

    /// TUFF 9.x created `TUFF/Server` with the default 0755 for its control
    /// token and Background API settings, so an updated profile already has
    /// it. A real directory this user owns is tightened to 0700 in place
    /// (through a descriptor, so a swapped-in symlink is never followed);
    /// anything else is still refused.
    fileprivate static func verifyPrivateDirectory(_ url: URL) throws {
        var info = stat()
        guard url.path.withCString({ lstat($0, &info) }) == 0,
              (info.st_mode & S_IFMT) == S_IFDIR,
              info.st_uid == getuid() else {
            throw ServingHostProfileError.unsafeDirectory(url.lastPathComponent)
        }
        if (info.st_mode & 0o077) == 0 { return }
        let fd = url.path.withCString { open($0, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC) }
        guard fd >= 0 else { throw ServingHostProfileError.unsafeDirectory(url.lastPathComponent) }
        defer { close(fd) }
        var opened = stat()
        guard fstat(fd, &opened) == 0,
              opened.st_dev == info.st_dev, opened.st_ino == info.st_ino,
              opened.st_uid == getuid(), fchmod(fd, 0o700) == 0,
              fstat(fd, &opened) == 0, (opened.st_mode & 0o077) == 0 else {
            throw ServingHostProfileError.unsafeDirectory(url.lastPathComponent)
        }
    }

    private static func verifyOwnedDirectory(_ url: URL) throws {
        var info = stat()
        guard url.path.withCString({ lstat($0, &info) }) == 0,
              (info.st_mode & S_IFMT) == S_IFDIR,
              info.st_uid == getuid() else {
            throw ServingHostProfileError.unsafeDirectory(url.lastPathComponent)
        }
    }

    fileprivate static func readPrivateFile(_ url: URL) throws -> String? {
        let fd = url.path.withCString { open($0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW) }
        if fd < 0 {
            if errno == ENOENT { return nil }
            throw ServingHostProfileError.systemCall("open \(url.lastPathComponent)", errno)
        }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0,
              (info.st_mode & S_IFMT) == S_IFREG,
              info.st_uid == getuid(), info.st_nlink == 1,
              (info.st_mode & 0o077) == 0,
              info.st_size <= 4096 else {
            throw ServingHostProfileError.unsafeFile(url.lastPathComponent)
        }
        var data = Data(count: Int(info.st_size))
        var offset = 0
        while offset < data.count {
            let count = data.withUnsafeMutableBytes { buffer in
                Darwin.read(fd, buffer.baseAddress!.advanced(by: offset), buffer.count - offset)
            }
            if count < 0, errno == EINTR { continue }
            guard count > 0 else { throw ServingHostProfileError.unsafeFile(url.lastPathComponent) }
            offset += count
        }
        guard let text = String(data: data, encoding: .utf8) else {
            throw ServingHostProfileError.unsafeFile(url.lastPathComponent)
        }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Publishes `contents` atomically: the file appears complete or not at
    /// all, so a process racing to read the profile never sees an empty or
    /// half-written identity, token or client ID. An existing file wins.
    fileprivate static func createPrivateFile(_ url: URL, contents: String) throws {
        let temporary = url.deletingLastPathComponent()
            .appendingPathComponent(".\(url.lastPathComponent).\(getpid()).\(UInt32.random(in: 0...UInt32.max))")
        let fd = temporary.path.withCString {
            open($0, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, mode_t(0o600))
        }
        guard fd >= 0 else {
            throw ServingHostProfileError.systemCall("create \(url.lastPathComponent)", errno)
        }
        var published = false
        defer {
            close(fd)
            if !published { _ = temporary.path.withCString { unlink($0) } }
        }
        let bytes = Array(contents.utf8)
        var offset = 0
        while offset < bytes.count {
            let count = bytes.withUnsafeBytes {
                Darwin.write(fd, $0.baseAddress!.advanced(by: offset), bytes.count - offset)
            }
            if count < 0, errno == EINTR { continue }
            guard count > 0 else {
                throw ServingHostProfileError.systemCall("write \(url.lastPathComponent)", errno)
            }
            offset += count
        }
        guard fsync(fd) == 0 else {
            throw ServingHostProfileError.systemCall("sync \(url.lastPathComponent)", errno)
        }
        let result = temporary.path.withCString { source in
            url.path.withCString { renamex_np(source, $0, UInt32(RENAME_EXCL)) }
        }
        if result == 0 { published = true; return }
        if errno == EEXIST { return }
        throw ServingHostProfileError.systemCall("publish \(url.lastPathComponent)", errno)
    }
}

public final class ServingHostLease: @unchecked Sendable {
    private let lock = NSLock()
    private var descriptor: Int32?

    fileprivate init(fd: Int32) { descriptor = fd }

    public func release() {
        lock.lock()
        let fd = descriptor
        descriptor = nil
        lock.unlock()
        if let fd { close(fd) }
    }

    deinit { release() }
}

public enum ServingHostProfileError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidProfile
    case socketPathTooLong
    case profileIdentityMismatch
    case invalidToken
    case invalidClientName
    case randomUnavailable
    case unsafeDirectory(String)
    case unsafeFile(String)
    case linkedFolderUnavailable(String)
    case untrustedFolder(String)
    case volumeIgnoresOwnership(String)
    case systemCall(String, Int32)

    public var description: String {
        switch self {
        case .invalidProfile: "Invalid TUFF serving profile"
        case .socketPathTooLong: "TUFF private socket path exceeds the macOS Unix socket limit"
        case .profileIdentityMismatch: "TUFF serving profile identity does not match this support root"
        case .invalidToken: "TUFF serving authentication token is invalid"
        case .invalidClientName: "TUFF serving client name is invalid"
        case .randomUnavailable: "Could not create a TUFF serving authentication token"
        case .unsafeDirectory(let name): "TUFF serving directory is unsafe: \(name)"
        case .unsafeFile(let name): "TUFF serving file is unsafe: \(name)"
        case .linkedFolderUnavailable(let path):
            "TUFF's folder links to \(path), which isn't available. Connect the drive that holds it and try again."
        case .untrustedFolder(let path):
            "TUFF's folder is inside \(path), which other users can change, so TUFF can't keep its private files private. "
            + "Move TUFF's folder somewhere only you can change, such as a folder at the top of your drive."
        case .volumeIgnoresOwnership(let volume):
            "TUFF's folder is on \(volume), which ignores file ownership, so TUFF can't keep its private files private. "
            + "Select the drive in Finder, choose File > Get Info and turn off \"Ignore ownership on this volume\", "
            + "or use a drive formatted as APFS or Mac OS Extended."
        case .systemCall(let operation, let code): "\(operation) failed (errno \(code))"
        }
    }
}
