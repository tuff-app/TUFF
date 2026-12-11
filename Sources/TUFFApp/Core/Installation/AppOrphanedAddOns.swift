import Darwin
import Foundation
import TUFFRepackCore

/// Image packs and multi-token prediction heads whose model is gone.
///
/// An add-on lives beside its model (`<name>.vision.gturbo`, `<name>.mtp`
/// next to `<name>.gturbo`) and is removed with it. One can still be left
/// behind: a model deleted by an older TUFF, or a model download discarded
/// after its add-on had finished. Nothing uses it again, and an image pack
/// is close to a gigabyte.
public enum AppOrphanedAddOns {
    /// Removes add-ons in `folders` whose model folder, partial download and
    /// resume record are all missing, and that have not changed since
    /// `cutoff`. A folder in `models` is never touched, whatever its name.
    /// Each removal holds the model's install lock and the add-on's own
    /// locks, and checks again under them, so an install that starts in the
    /// meantime keeps its add-on. Returns how many were removed.
    @discardableResult
    public static func remove(in folders: Set<URL>, protecting models: Set<URL>,
                              unchangedSince cutoff: Date) -> Int {
        let protected = Set(models.compactMap { identity(of: $0.path, followingLinks: true) })
        var removed = 0
        for folder in folders {
            for orphan in orphans(in: folder, protecting: protected, unchangedSince: cutoff) {
                if remove(orphan, protecting: protected, unchangedSince: cutoff) { removed += 1 }
            }
        }
        return removed
    }

    enum Kind: Equatable { case imagePack, predictionHead }

    struct Orphan: Equatable {
        let url: URL
        let textModel: URL
        let kind: Kind
        let identity: FileIdentity
    }

    struct FileIdentity: Hashable {
        let device: dev_t
        let inode: ino_t
    }

    static func orphans(in folder: URL, protecting protected: Set<FileIdentity> = [],
                        unchangedSince cutoff: Date) -> [Orphan] {
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: folder.path) else { return [] }
        return names.sorted().compactMap { orphan(named: $0, in: folder, protecting: protected,
                                                  unchangedSince: cutoff) }
    }

    private static func orphan(named name: String, in folder: URL, protecting protected: Set<FileIdentity>,
                               unchangedSince cutoff: Date) -> Orphan? {
        let lowered = name.lowercased()
        let kind: Kind
        let stem: String
        if lowered.hasSuffix(".vision.gturbo"), name.count > ".vision.gturbo".count {
            kind = .imagePack
            stem = String(name.dropLast(".vision.gturbo".count))
        } else if lowered.hasSuffix(".mtp"), name.count > ".mtp".count {
            kind = .predictionHead
            stem = String(name.dropLast(".mtp".count))
        } else {
            return nil
        }
        // Ask the file system, not the listing, so a model that differs only
        // in case still counts on a case-insensitive volume. Any entry at all,
        // even a broken link, keeps the add-on.
        let model = folder.appendingPathComponent(stem + ".gturbo", isDirectory: true)
        for path in [model.path, model.path + ".partial", model.path + ".resume.json"] where exists(path) {
            return nil
        }
        let url = folder.appendingPathComponent(name, isDirectory: true)
        // Only real folders, never a link, never a model TUFF knows about, and
        // only once they have sat unchanged for a while: an add-on can finish
        // before its model.
        guard let values = try? url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey,
                                                              .contentModificationDateKey]),
              values.isDirectory == true, values.isSymbolicLink != true,
              let changed = values.contentModificationDate, changed < cutoff,
              let identity = identity(of: url.path, followingLinks: false),
              !protected.contains(identity),
              looksLike(kind, at: url) else { return nil }
        return Orphan(url: url, textModel: model, kind: kind, identity: identity)
    }

    /// The name alone is not enough: a model folder can be called anything.
    /// A head folder holds only the head file and its receipt; an image pack
    /// holds the image weights.
    private static func looksLike(_ kind: Kind, at url: URL) -> Bool {
        guard let contents = try? FileManager.default.contentsOfDirectory(atPath: url.path) else { return false }
        let names = Set(contents).subtracting([".DS_Store"])
        switch kind {
        case .predictionHead:
            // The head, and the receipt a newer install writes beside it.
            return names.contains("head.safetensors")
                && names.isSubset(of: ["head.safetensors", "install.json"])
        case .imagePack:
            return names.contains("vision_weights.bin") && !names.contains("model.safetensors.index.json")
                && !names.contains { $0.hasSuffix(".gturbo") }
        }
    }

    private static func remove(_ candidate: Orphan, protecting protected: Set<FileIdentity>,
                               unchangedSince cutoff: Date) -> Bool {
        // The model's lock first: a model install that starts now waits for
        // it, and one already running holds it and keeps the add-on.
        guard let modelLock = try? InstallLock.acquire(outputDirectory: candidate.textModel.path) else { return false }
        return withExtendedLifetime(modelLock) {
            let folder = candidate.url.deletingLastPathComponent()
            let stillOrphaned = {
                orphan(named: candidate.url.lastPathComponent, in: folder, protecting: protected,
                       unchangedSince: cutoff)?.identity == candidate.identity
            }
            do {
                switch candidate.kind {
                case .imagePack:
                    return try RemoteVisionPackInstaller.removeInstalled(outputDirectory: candidate.url.path,
                                                                         onlyIf: stillOrphaned)
                case .predictionHead:
                    return try MTPHeadInstaller.removeInstalled(headDirectory: candidate.url,
                                                                onlyIf: stillOrphaned)
                }
            } catch {
                return false
            }
        }
    }

    private static func exists(_ path: String) -> Bool {
        var info = stat()
        return lstat(path, &info) == 0
    }

    static func identity(of path: String, followingLinks: Bool) -> FileIdentity? {
        var info = stat()
        let status = followingLinks ? stat(path, &info) : lstat(path, &info)
        guard status == 0 else { return nil }
        return FileIdentity(device: info.st_dev, inode: info.st_ino)
    }
}
