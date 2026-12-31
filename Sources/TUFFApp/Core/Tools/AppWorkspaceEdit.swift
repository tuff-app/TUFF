#if os(macOS)
import Foundation

public struct AppWorkspaceEdit: Identifiable, Sendable {
    public let id: UUID
    public let root: String
    public let path: String
    let original: String?
    let proposed: String
    public let isDeletion: Bool

    public init(id: UUID = UUID(), root: String, path: String,
                original: String?, proposed: String, isDeletion: Bool = false) {
        self.id = id
        self.root = root
        self.path = path
        self.original = original
        self.proposed = proposed
        self.isDeletion = isDeletion
    }

    public struct Line: Sendable {
        public enum Kind: Sendable, Equatable { case unchanged, added, removed, omitted }
        public let kind: Kind
        public let text: String
    }

    /// Lines this edit adds and removes. The shown diff of a long deletion
    /// stops early, so its own lines can't be counted for that.
    public func changeCounts(in lines: [Line]) -> (added: Int, removed: Int) {
        if isDeletion { return (0, original.map { $0.components(separatedBy: "\n").count } ?? 0) }
        return (lines.count { $0.kind == .added }, lines.count { $0.kind == .removed })
    }

    public func diff() -> [Line] {
        let before = original.map { $0.components(separatedBy: "\n") } ?? []
        if isDeletion {
            return before.prefix(200).map { Line(kind: .removed, text: $0) }
                + (before.count > 200 ? [Line(kind: .omitted, text: "Later lines")] : [])
        }
        let after = proposed.components(separatedBy: "\n")
        let prefix = zip(before, after).prefix { $0.utf8.elementsEqual($1.utf8) }.count
        let suffix = zip(before.dropFirst(prefix).reversed(), after.dropFirst(prefix).reversed())
            .prefix { $0.utf8.elementsEqual($1.utf8) }.count
        let removed = before.dropFirst(prefix).dropLast(suffix)
        let added = after.dropFirst(prefix).dropLast(suffix)
        var lines = before.prefix(prefix).suffix(3).map { Line(kind: .unchanged, text: $0) }
        if prefix > 3 { lines.insert(Line(kind: .omitted, text: "Earlier lines"), at: 0) }

        // Keep the expensive part bounded. For a large rewrite, display the
        // entire changed block as removed and added instead.
        if removed.count + added.count <= 1_000 {
            let old = Array(removed)
            let new = Array(added)
            let changes = new.map { Data($0.utf8) }.difference(from: old.map { Data($0.utf8) })
            var removals = Set<Int>()
            var insertions = Set<Int>()
            for change in changes {
                switch change {
                case .remove(let index, _, _): removals.insert(index)
                case .insert(let index, _, _): insertions.insert(index)
                }
            }
            var i = 0
            var j = 0
            while i < old.count || j < new.count {
                if removals.contains(i) {
                    lines.append(Line(kind: .removed, text: old[i]))
                    i += 1
                } else if insertions.contains(j) {
                    lines.append(Line(kind: .added, text: new[j]))
                    j += 1
                } else {
                    lines.append(Line(kind: .unchanged, text: new[j]))
                    i += 1
                    j += 1
                }
            }
        } else {
            lines += removed.map { Line(kind: .removed, text: $0) }
            lines += added.map { Line(kind: .added, text: $0) }
        }

        lines += before.suffix(suffix).prefix(3).map { Line(kind: .unchanged, text: $0) }
        if suffix > 3 { lines.append(Line(kind: .omitted, text: "Later lines")) }
        return lines
    }
}

/// Pending writes belong to one conversation. A later edit of the same file
/// sees and updates the proposal while retaining the original disk contents.
struct AppWorkspaceReview {
    private(set) var edits: [AppWorkspaceEdit] = []

    func proposedText(root: String, path: String) -> String? {
        let path = AppWorkspaceFiles(root: root).relativePath(path)
        guard let edit = edits.first(where: { $0.root == root && $0.path == path }), !edit.isDeletion else { return nil }
        return edit.proposed
    }

    mutating func proposeDelete(root: String, path requestedPath: String) throws -> String {
        let workspace = AppWorkspaceFiles(root: root)
        let path = workspace.relativePath(requestedPath)
        guard !path.hasPrefix("/") else { throw AppWorkspaceFiles.Failure("Use a valid workspace path.") }
        let index = edits.firstIndex { $0.root == root && $0.path == path }
        let existing = index.map { edits[$0] }
        let original: String?
        if let existing { original = existing.original }
        else { original = try workspace.editBase(path) }
        guard let original else {
            if let index { edits.remove(at: index); return "Removed pending creation for \(path)." }
            throw AppWorkspaceFiles.Failure("The file does not exist.")
        }
        let edit = AppWorkspaceEdit(root: root, path: path, original: original, proposed: "", isDeletion: true)
        if let index { edits[index] = edit }
        else {
            guard edits.count < 32 else {
                throw AppWorkspaceFiles.Failure("Review or discard pending edits before proposing more files.")
            }
            edits.append(edit)
        }
        return "Proposed deleting \(path). Pending user review."
    }

    mutating func propose(root: String, path requestedPath: String, replacing old: String? = nil,
                          with new: String) throws -> String {
        let workspace = AppWorkspaceFiles(root: root)
        let path = workspace.relativePath(requestedPath)
        guard !path.hasPrefix("/") else { throw AppWorkspaceFiles.Failure("Use a valid workspace path.") }
        let index = edits.firstIndex { $0.root == root && $0.path == path }
        let existing = index.map { edits[$0] }
        let original: String?
        if let existing { original = existing.original }
        else { original = try AppWorkspaceFiles(root: root).editBase(path) }
        var proposed = new
        if let old {
            guard let current = (existing?.isDeletion == true ? nil : existing?.proposed) ?? original else {
                throw AppWorkspaceFiles.Failure("The file does not exist.")
            }
            proposed = try AppWorkspaceFiles.replacing(old, with: new, in: current)
        }
        try AppWorkspaceFiles.validateContent(proposed)
        if original?.utf8.elementsEqual(proposed.utf8) == true {
            if let index { edits.remove(at: index) }
            return "No pending changes for \(path)."
        }
        let edit = AppWorkspaceEdit(id: UUID(), root: root, path: path,
                                    original: original, proposed: proposed)
        if let index {
            edits[index] = edit
        } else {
            guard edits.count < 32 else {
                throw AppWorkspaceFiles.Failure("Review or discard pending edits before proposing more files.")
            }
            edits.append(edit)
        }
        return "Proposed changes to \(path). They are pending user review."
    }

    mutating func resolve(_ id: UUID, apply: Bool) throws {
        guard let index = edits.firstIndex(where: { $0.id == id }) else {
            throw AppWorkspaceFiles.Failure("This proposal has changed. Open the current diff to review it.")
        }
        let edit = edits[index]
        if apply {
            let files = AppWorkspaceFiles(root: edit.root)
            if edit.isDeletion {
                try files.delete(edit.path, matching: edit.original)
            } else {
                try files.write(edit.path, content: edit.proposed,
                                condition: .matching(edit.original))
            }
        }
        edits.remove(at: index)
    }
}
#endif
