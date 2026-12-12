import Darwin
import Foundation

/// How much of a model's files is in RAM right now.
///
/// TUFF maps the weights read-only and reads experts from the files, so most
/// of a loaded model lives in the file cache. macOS lists those pages under
/// Cached Files and charges none of them to the process, which is why the
/// footprint alone showed under 1 GB for a 31 GB model running from RAM. No
/// per-process counter attributes them either: the GPU reads the mapped pages
/// without faulting them into the process. `mincore` on a fresh read-only
/// mapping asks the file's pages directly, whoever brought them in.
public enum AppModelFileResidency {
    /// The model folder plus the add-ons that live beside it
    /// (`<name>.vision.gturbo`, `<name>.mtp`).
    public static func directories(forModelDirectory directory: URL) -> [URL] {
        let model = directory.standardizedFileURL
        let parent = model.deletingLastPathComponent()
        let stem = model.deletingPathExtension().lastPathComponent
        return [model,
                parent.appendingPathComponent(stem + ".vision.gturbo", isDirectory: true),
                parent.appendingPathComponent(stem + ".mtp", isDirectory: true)]
    }

    /// Resident bytes of every regular file under `directories`. A file
    /// reached twice, by a repeated folder or a hard link, counts once: the
    /// pages belong to the file, not the path. Missing folders count as zero.
    /// Costs about 16 ns a page, about half a second for a 31 GB model, so
    /// callers throttle it.
    public static func residentBytes(in directories: [URL]) -> UInt64 {
        var seen = Set<FileIdentity>()
        var total: UInt64 = 0
        for directory in directories {
            for file in regularFiles(under: directory) {
                total &+= residentBytes(ofFileAt: file, seen: &seen)
            }
        }
        return total
    }

    struct FileIdentity: Hashable {
        let device: Int32
        let inode: UInt64
    }

    static func residentBytes(ofFileAt path: String, seen: inout Set<FileIdentity>) -> UInt64 {
        let fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else { return 0 }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG, info.st_size > 0,
              seen.insert(FileIdentity(device: info.st_dev, inode: info.st_ino)).inserted
        else { return 0 }
        let length = Int(info.st_size)
        // Mapping does not read anything; `mincore` only looks at the pages.
        guard let base = mmap(nil, length, PROT_READ, MAP_SHARED, fd, 0),
              base != MAP_FAILED else { return 0 }
        defer { munmap(base, length) }
        let page = max(1, Int(sysconf(_SC_PAGESIZE)))
        let pages = (length + page - 1) / page
        var states = [CChar](repeating: 0, count: pages)
        guard mincore(base, length, &states) == 0 else { return 0 }
        var resident = 0
        for state in states where Int32(state) & MINCORE_INCORE != 0 { resident += 1 }
        return UInt64(min(resident * page, length))
    }

    private static func regularFiles(under directory: URL) -> [String] {
        let keys: [URLResourceKey] = [.isRegularFileKey]
        // The enumerator does not descend into linked folders, and links to
        // files are not regular files, so nothing outside the folder counts.
        guard let walker = FileManager.default.enumerator(
            at: directory, includingPropertiesForKeys: keys) else { return [] }
        var files: [String] = []
        for case let url as URL in walker {
            guard (try? url.resourceValues(forKeys: Set(keys)))?.isRegularFile == true else { continue }
            files.append(url.path)
        }
        return files
    }
}

/// Measures model file residency off the main thread, at most once per
/// `minimumInterval`, so sampling on every token costs nothing.
public final class AppModelFileResidencyMonitor: @unchecked Sendable {
    public typealias Completion = @MainActor @Sendable ([URL], UInt64) -> Void

    private struct Request {
        let directories: [URL]
        let completion: Completion
    }

    private let lock = NSLock()
    private var running: [URL]?
    /// The newest request for other folders that arrived during a
    /// measurement. It runs as soon as that measurement ends, so a model
    /// loaded mid-scan is never left unmeasured.
    private var pending: Request?
    private var lastStart: ContinuousClock.Instant?
    private var lastDirectories: [URL] = []
    private let minimumInterval: Duration
    private let measure: @Sendable ([URL]) -> UInt64

    public init(minimumInterval: Duration = .seconds(5),
                measure: @escaping @Sendable ([URL]) -> UInt64 = AppModelFileResidency.residentBytes(in:)) {
        self.minimumInterval = minimumInterval
        self.measure = measure
    }

    /// Starts a measurement unless the last one for the same folders began
    /// less than `minimumInterval` ago. New folders always measure, right away
    /// or after the measurement in progress. `completion` runs on the main
    /// actor with the folders it measured, so a caller can drop a result for a
    /// model that is no longer loaded.
    /// Returns whether a measurement started or was queued.
    @discardableResult
    public func refresh(directories: [URL], completion: @escaping Completion) -> Bool {
        let request = Request(directories: directories, completion: completion)
        lock.lock()
        defer { lock.unlock() }
        if let running {
            guard directories != running else { return false }
            pending = request
            return true
        }
        let due = lastStart.map { ContinuousClock.now - $0 >= minimumInterval } ?? true
        guard due || directories != lastDirectories else { return false }
        begin(request)
        return true
    }

    /// Called with `lock` held.
    private func begin(_ request: Request) {
        running = request.directories
        lastStart = ContinuousClock.now
        lastDirectories = request.directories
        let measure = measure
        DispatchQueue.global(qos: .utility).async { [self] in
            let bytes = measure(request.directories)
            lock.lock()
            running = nil
            if let next = pending {
                pending = nil
                begin(next)
            }
            lock.unlock()
            Task { @MainActor in request.completion(request.directories, bytes) }
        }
    }
}
