import Darwin
import Foundation
import TUFFModelCatalog

/// Where a model's multi-token prediction head lives: `<name>.mtp` beside
/// `<name>.gturbo`, on whatever volume the model is on. The engine looks for
/// `head.safetensors` there.
public enum MTPHeadLocation {
    public static func directory(forTextModel textModel: URL) throws -> URL {
        let standard = textModel.standardizedFileURL
        guard standard.pathExtension == "gturbo" else {
            throw RepackError.installPathUnsafe(
                path: standard.path, detail: "only a .gturbo model can have a .mtp head beside it")
        }
        return standard.deletingPathExtension().appendingPathExtension("mtp")
    }

    public static func headFile(forTextModel textModel: URL) throws -> URL {
        try directory(forTextModel: textModel).appendingPathComponent(MTPHeadConverter.headFileName)
    }
}

public enum MTPHeadInstallStatus: Equatable, Sendable {
    /// The model has no head TUFF installs, or its folder cannot carry one.
    case unavailable
    case missing
    /// A download was started and can be resumed.
    case partial
    case installed
}

/// What the installer records beside the head.
public struct MTPHeadInstallReceipt: Codable, Equatable, Sendable {
    public static let fileName = "install.json"
    public var schema = 1
    public let repoID: String
    public let revision: String
    public let format: TUFFMTPHeadFormat
    public let sha256: String
    public let bytes: UInt64
}

/// The saved download: the source and the byte ranges planned against it.
/// A range is complete when its file in `source/` exists at full length.
struct MTPHeadDownloadState: Codable, Equatable {
    var schema = 1
    let repoID: String
    let revision: String
    let format: TUFFMTPHeadFormat
    let resolvedCommit: String
    let chunks: [MTPSourceRange]
}

public struct MTPHeadInstallOptions: Sendable {
    public let source: TUFFMTPHeadSource
    public let textModelDirectory: URL
    public let token: String?
    public let minFreeReserveBytes: UInt64
    public let chunkBytes: Int
    public let concurrentRanges: Int
    public let downloadSession: RemoteDownloadSession
    public let baseURL: URL
    public let retryPolicy: RemoteRetryPolicy

    public init(source: TUFFMTPHeadSource,
                textModelDirectory: URL,
                token: String? = nil,
                minFreeReserveBytes: UInt64 = 1_073_741_824,
                chunkBytes: Int = RemoteChunkPolicy.defaultBytes,
                concurrentRanges: Int = 4,
                downloadSession: RemoteDownloadSession = RemoteDownloadSession(
                    policy: RemoteDownloadSessionPolicy(maximumConnectionsPerHost: 4)),
                baseURL: URL = URL(string: "https://huggingface.co")!,
                retryPolicy: RemoteRetryPolicy = RemoteRetryPolicy()) {
        self.source = source
        self.textModelDirectory = textModelDirectory
        self.token = token
        self.minFreeReserveBytes = minFreeReserveBytes
        self.chunkBytes = chunkBytes
        self.concurrentRanges = concurrentRanges
        self.downloadSession = downloadSession
        self.baseURL = baseURL
        self.retryPolicy = retryPolicy
    }
}

/// Downloads the upstream tensors a head is made from, converts them, and
/// moves the finished `.mtp` folder into place in one rename.
///
/// Range downloads resume: each finished range is a file in the partial
/// folder, and a new run keeps every one that is complete. Conversion always
/// starts over, as it takes seconds.
public final class MTPHeadInstaller: Sendable {
    public let options: MTPHeadInstallOptions

    public init(options: MTPHeadInstallOptions) { self.options = options }

    public static func status(textModelDirectory: URL,
                              source: TUFFMTPHeadSource?) -> MTPHeadInstallStatus {
        guard source != nil,
              let directory = try? MTPHeadLocation.directory(forTextModel: textModelDirectory) else {
            return .unavailable
        }
        let head = directory.appendingPathComponent(MTPHeadConverter.headFileName).path
        if (try? Posix.entryKind(head)) == .regular { return .installed }
        let manager = FileManager.default
        if manager.fileExists(atPath: directory.path + ".partial")
            || manager.fileExists(atPath: directory.path + ".resume.json") {
            return .partial
        }
        return .missing
    }

    public static func discardPartial(textModelDirectory: URL) throws {
        let directory = try MTPHeadLocation.directory(forTextModel: textModelDirectory)
        let lock = try InstallLock.acquire(outputDirectory: directory.path)
        try withExtendedLifetime(lock) {
            for path in [lock.paths.partialDirectory, lock.paths.checkpointFile]
            where try Posix.entryKind(path) != .absent {
                try FileManager.default.removeItem(atPath: path)
            }
            try Posix.fsyncDirectory(lock.paths.parentDirectory)
        }
    }

    /// Removes the head and any saved download. A missing head is not an error.
    public static func removeInstalled(textModelDirectory: URL) throws {
        _ = try removeInstalled(textModelDirectory: textModelDirectory, onlyIf: { true })
    }

    /// Removes the head only if `stillWanted` agrees once its install lock is
    /// held, so the decision cannot go stale before the removal. Returns
    /// whether it removed anything.
    public static func removeInstalled(textModelDirectory: URL,
                                       onlyIf stillWanted: () -> Bool) throws -> Bool {
        let directory = try MTPHeadLocation.directory(forTextModel: textModelDirectory)
        return try removeInstalled(headDirectory: directory, onlyIf: stillWanted)
    }

    /// The same for a head folder found on disk, under its own name: on a
    /// case-sensitive volume `<name>.MTP` and `<name>.mtp` are different
    /// folders, and the one checked must be the one removed.
    public static func removeInstalled(headDirectory directory: URL,
                                       onlyIf stillWanted: () -> Bool) throws -> Bool {
        guard FileManager.default.fileExists(atPath: directory.deletingLastPathComponent().path) else { return false }
        let lock = try InstallLock.acquire(outputDirectory: directory.path)
        return try withExtendedLifetime(lock) {
            guard stillWanted() else { return false }
            for path in [lock.paths.finalDirectory, lock.paths.partialDirectory, lock.paths.checkpointFile]
            where try Posix.entryKind(path) != .absent {
                try FileManager.default.removeItem(atPath: path)
            }
            try Posix.fsyncDirectory(lock.paths.parentDirectory)
            // The lock file stays, as every installer's does: removing it
            // would let two installers lock different files for one folder.
            return true
        }
    }

    @discardableResult
    public func run(progress: @escaping @Sendable (ModelInstallProgress) -> Void = { _ in }) async throws -> URL {
        let source = options.source
        let directory = try MTPHeadLocation.directory(forTextModel: options.textModelDirectory)
        let lock = try InstallLock.acquire(outputDirectory: directory.path)
        defer { withExtendedLifetime(lock) {} }
        let paths = lock.paths
        let manager = FileManager.default

        // A saved download is kept only for the same source.
        var saved: MTPHeadDownloadState?
        if try Posix.entryKind(paths.checkpointFile) == .regular {
            saved = try? JSONDecoder().decode(MTPHeadDownloadState.self, from: Data(
                contentsOf: URL(fileURLWithPath: paths.checkpointFile)))
            if let state = saved, state.repoID != source.repoID || state.revision != source.revision
                || state.format != source.format {
                saved = nil
            }
        }
        if saved == nil {
            for path in [paths.partialDirectory, paths.checkpointFile] where try Posix.entryKind(path) != .absent {
                try manager.removeItem(atPath: path)
            }
        }
        try Posix.mkdirP(paths.partialDirectory)
        let cache = (paths.partialDirectory as NSString).appendingPathComponent("source")
        let metadataDirectory = (paths.partialDirectory as NSString).appendingPathComponent("metadata")
        try Posix.mkdirP(cache)

        progress(.downloadingMetadata)
        let remote = HuggingFaceRemoteSource(
            repoID: source.repoID, requestedRevision: source.revision,
            resolvedCommit: saved?.resolvedCommit, token: options.token,
            downloadSession: options.downloadSession, baseURL: options.baseURL,
            tempDirectory: metadataDirectory, retryPolicy: options.retryPolicy)
        let fetcher = RemoteMTPMetadataFetcher(remote: remote, directory: metadataDirectory)
        let metadata = try await MTPHeadConverter.loadMetadata(format: source.format, fetcher: fetcher)
        let commit = try fetcher.commit()
        if source.revision.count == 40, commit != source.revision {
            throw RepackError.remoteProtocolInvalid(
                detail: "\(source.repoID) resolved to \(commit), not the pinned \(source.revision)")
        }
        let plan = try MTPHeadConverter.plan(format: source.format, metadata: metadata,
                                             sourceLabel: "\(source.repoID)@\(source.revision)")
        let chunks = Self.split(plan.sourceRanges, chunkBytes: options.chunkBytes)
        let state = MTPHeadDownloadState(repoID: source.repoID, revision: source.revision,
                                         format: source.format, resolvedCommit: commit, chunks: chunks)
        if saved != state {
            // A different plan cannot reuse ranges named by index.
            if saved != nil {
                try manager.removeItem(atPath: cache)
                try Posix.mkdirP(cache)
            }
            try Posix.atomicWrite(try JSONEncoder().encode(state), to: paths.checkpointFile,
                                  durableIn: paths.parentDirectory)
        }

        let total = chunks.reduce(UInt64(0)) { $0 + $1.length }
        var pending: [Int] = []
        var reused: UInt64 = 0
        for (index, chunk) in chunks.enumerated() {
            let path = Self.chunkPath(cache, index)
            if let size = try? manager.attributesOfItem(atPath: path)[.size] as? UInt64, size == chunk.length {
                reused += chunk.length
            } else {
                pending.append(index)
            }
        }
        progress(.planning(downloadBytes: total, outputBytes: plan.fileSize))
        let requirement = try DiskSpaceChecker.requireAvailable(
            path: paths.parentDirectory, bytes: (total - reused) + plan.fileSize,
            reserveBytes: options.minFreeReserveBytes)
        progress(.checkingDisk(requirement))
        progress(.copyingPayload(reusedBytes: reused, downloadedThisRunBytes: 0, totalBytes: total))

        let reusedBytes = reused
        let pinned = remote.pinned(commit: commit)
        let counter = MTPDownloadCounter(count: chunks.count)
        try await withThrowingTaskGroup(of: Void.self) { group in
            var queue = pending[...]
            func start() throws {
                guard let index = queue.popFirst() else { return }
                let chunk = chunks[index]
                let info = try fetcher.info(chunk.file)
                group.addTask {
                    let target = Self.chunkPath(cache, index)
                    let part = target + ".part"
                    try? FileManager.default.removeItem(atPath: part)
                    _ = try await pinned.downloadRangeToTempFile(
                        filename: chunk.file, info: info, offset: chunk.offset, length: Int(chunk.length),
                        targetPath: part,
                        progress: { bytes in
                            let downloaded = counter.update(index, bytes)
                            progress(.copyingPayload(reusedBytes: reusedBytes, downloadedThisRunBytes: downloaded,
                                                     totalBytes: total))
                        })
                    try Posix.rename(from: part, to: target)
                }
            }
            for _ in 0..<max(1, options.concurrentRanges) { try start() }
            while try await group.next() != nil {
                try Task.checkCancellation()
                try start()
            }
        }
        try Task.checkCancellation()

        progress(.finalizing)
        let output = (paths.partialDirectory as NSString).appendingPathComponent(MTPHeadConverter.headFileName)
        if try Posix.entryKind(output) != .absent { try manager.removeItem(atPath: output) }
        let reader = try MTPChunkCacheReader(directory: cache, chunks: chunks)
        try MTPHeadConverter.convert(plan: plan, reader: reader, outputPath: output)
        progress(.hashingOutput(MTPHeadConverter.headFileName))
        let sha = try Sha256Stream.hashFile(path: output, tileBytes: 1 << 20, noFollow: true)
        let receipt = MTPHeadInstallReceipt(repoID: source.repoID, revision: source.revision,
                                            format: source.format, sha256: sha, bytes: plan.fileSize)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try Posix.atomicWrite(try encoder.encode(receipt),
                              to: (paths.partialDirectory as NSString).appendingPathComponent(MTPHeadInstallReceipt.fileName),
                              durableIn: paths.partialDirectory)
        for name in try manager.contentsOfDirectory(atPath: paths.partialDirectory)
        where name != MTPHeadConverter.headFileName && name != MTPHeadInstallReceipt.fileName {
            try manager.removeItem(atPath: (paths.partialDirectory as NSString).appendingPathComponent(name))
        }
        try Posix.fsyncDirectory(paths.partialDirectory)
        try Task.checkCancellation()

        // One rename makes the head appear whole. A loaded engine keeps the
        // file it mapped; the next load picks up the new one.
        if try Posix.entryKind(paths.finalDirectory) == .directory {
            try Posix.renameSwap(paths.partialDirectory, paths.finalDirectory)
            try Posix.fsyncDirectory(paths.parentDirectory)
            try manager.removeItem(atPath: paths.partialDirectory)
        } else {
            try Posix.rename(from: paths.partialDirectory, to: paths.finalDirectory)
        }
        try manager.removeItem(atPath: paths.checkpointFile)
        try Posix.fsyncDirectory(paths.parentDirectory)
        return URL(fileURLWithPath: paths.finalDirectory, isDirectory: true)
    }

    static func chunkPath(_ cache: String, _ index: Int) -> String {
        (cache as NSString).appendingPathComponent("\(index).bin")
    }

    /// Splits ranges so no request is larger than `chunkBytes`.
    static func split(_ ranges: [MTPSourceRange], chunkBytes: Int) -> [MTPSourceRange] {
        let size = UInt64(max(1, chunkBytes))
        return ranges.flatMap { range in
            stride(from: UInt64(0), to: range.length, by: Int(size)).map { start in
                MTPSourceRange(file: range.file, offset: range.offset + start,
                               length: min(size, range.length - start))
            }
        }
    }
}

/// Bytes downloaded this run, summed over the ranges in flight.
private final class MTPDownloadCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var bytes: [UInt64]

    init(count: Int) { bytes = Array(repeating: 0, count: count) }

    func update(_ index: Int, _ value: UInt64) -> UInt64 {
        lock.lock(); defer { lock.unlock() }
        bytes[index] = value
        return bytes.reduce(0, +)
    }
}

/// Fetches config, index and shard headers through the pinned remote.
private final class RemoteMTPMetadataFetcher: MTPHeadMetadataFetcher, @unchecked Sendable {
    let remote: HuggingFaceRemoteSource
    let directory: String
    private let lock = NSLock()
    private var infos: [String: RemoteFileInfo] = [:]

    init(remote: HuggingFaceRemoteSource, directory: String) {
        self.remote = remote
        self.directory = directory
    }

    func info(_ name: String) throws -> RemoteFileInfo {
        lock.lock(); defer { lock.unlock() }
        guard let info = infos[name] else {
            throw RepackError.remoteProtocolInvalid(detail: "no metadata for \(name)")
        }
        return info
    }

    func commit() throws -> String {
        lock.lock(); defer { lock.unlock() }
        let commits = Set(infos.values.map(\.resolvedCommit))
        guard commits.count == 1, let commit = commits.first else {
            throw RepackError.remoteProtocolInvalid(detail: "source files resolved to different commits")
        }
        return commit
    }

    private func resolve(_ name: String) async throws -> RemoteFileInfo {
        if let known = (lock.withLock { infos[name] }) { return known }
        let info = try await remote.resolveFileInfo(filename: name)
        lock.withLock { infos[name] = info }
        return info
    }

    func file(_ name: String) async throws -> Data? {
        let info: RemoteFileInfo
        do {
            info = try await resolve(name)
        } catch RepackError.remoteHTTPStatus(_, 404), RepackError.remoteHTTPResponse(_, 404, _) {
            return nil
        }
        let path = (directory as NSString).appendingPathComponent(name.replacingOccurrences(of: "/", with: "_"))
        try? FileManager.default.removeItem(atPath: path)
        try await remote.fetchSmallFile(filename: name, info: info,
                                        capBytes: UInt64(MTPHeadConverter.maxConfigBytes), outputPath: path)
        defer { try? FileManager.default.removeItem(atPath: path) }
        return try Data(contentsOf: URL(fileURLWithPath: path))
    }

    func range(_ name: String, offset: UInt64, count: Int) async throws -> Data {
        let info = try await resolve(name)
        try Posix.mkdirP(directory)
        let file = try await remote.downloadRangeToTempFile(filename: name, info: info, offset: offset,
                                                           length: count)
        defer { try? FileManager.default.removeItem(atPath: file.path) }
        return try Data(contentsOf: URL(fileURLWithPath: file.path))
    }
}

/// Reads source ranges back from the downloaded range files.
struct MTPChunkCacheReader: MTPHeadSourceReader {
    let directory: String
    let chunks: [(index: Int, range: MTPSourceRange)]

    init(directory: String, chunks: [MTPSourceRange]) throws {
        self.directory = directory
        self.chunks = chunks.enumerated().map { ($0.offset, $0.element) }
    }

    func read(file: String, offset: UInt64, count: Int, into buffer: UnsafeMutableRawPointer) throws {
        var position = offset
        let end = offset + UInt64(count)
        for chunk in chunks where chunk.range.file == file
            && chunk.range.offset < end && chunk.range.offset + chunk.range.length > position {
            guard chunk.range.offset <= position else { break }
            let take = min(end, chunk.range.offset + chunk.range.length) - position
            let path = MTPHeadInstaller.chunkPath(directory, chunk.index)
            let fd = try Posix.openReadNoFollow(path)
            defer { close(fd) }
            try Posix.preadAll(fd: fd, path: path, buf: buffer.advanced(by: Int(position - offset)),
                               count: Int(take), offset: position - chunk.range.offset)
            position += take
            if position == end { return }
        }
        guard position == end else {
            throw RepackError.configurationInvalid(
                detail: "downloaded ranges do not cover \(file) bytes \(position)..<\(end)")
        }
    }
}
