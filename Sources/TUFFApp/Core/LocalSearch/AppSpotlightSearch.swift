#if os(macOS)
import Foundation

enum AppSpotlightSearch {
    private static let scopeID = UUID()

    static func search(_ query: String, limit: Int,
                       runner: any SandboxProcessRunning = FoundationSandboxProcessRunner()) async throws -> [AppFilePassage] {
        let terms = Array(query.split { !$0.isLetter && !$0.isNumber }.prefix(8))
        guard !terms.isEmpty, limit > 0 else { return [] }
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let isFilename = !(needle as NSString).pathExtension.isEmpty && needle.allSatisfy {
            $0.isLetter || $0.isNumber || " ._-()@+".contains($0)
        }
        if isFilename {
            let exactPaths = try await paths(matching: #"kMDItemFSName == "\#(needle)"cd"#, runner: runner)
            let exactResults = passages(from: exactPaths, query: needle, limit: limit)
            if !exactResults.isEmpty { return exactResults }
        }
        let words = terms.map {
            #"(kMDItemFSName == "*\#($0)*"cd || kMDItemTextContent == "*\#($0)*"cd)"#
        }
        let matches = try await paths(matching: words.joined(separator: " && "), runner: runner)
        return passages(from: matches, query: needle, limit: limit)
    }

    private static func paths(matching criteria: String, runner: any SandboxProcessRunning) async throws -> [Substring] {
        let result = try await runner.run(executable: "/usr/bin/mdfind", arguments: ["-0", criteria], timeout: 6)
        try Task.checkCancellation()
        guard result.status == 0, !result.timedOut else {
            throw AppLocalSearchError.index("Spotlight search could not finish. Try a more specific query.")
        }
        return Array(result.output.split(separator: "\0", omittingEmptySubsequences: false).dropLast())
    }

    private static func passages(from paths: [Substring], query needle: String, limit: Int) -> [AppFilePassage] {
        let workspace = AppWorkspaceFiles(root: "/")
        let ranked: [(index: Int, path: String, score: Int)] = paths.enumerated().map { index, rawPath in
            let path = String(rawPath)
            let name = (path as NSString).lastPathComponent
            let exact = name.compare(needle, options: [.caseInsensitive, .diacriticInsensitive]) == .orderedSame
            let score = exact ? 2 : (name.localizedStandardContains(needle) ? 1 : 0)
            return (index, path, score)
        }
        let sorted = ranked.sorted { lhs, rhs in
            lhs.score == rhs.score ? lhs.index < rhs.index : lhs.score > rhs.score
        }
        var seen = Set<String>()
        var passages: [AppFilePassage] = []
        for (_, path, score) in sorted {
            guard path.hasPrefix("/"), seen.insert(path).inserted,
                  workspace.isReadable(String(path.dropFirst())) else { continue }
            passages.append(AppFilePassage(filePath: path, folderID: scopeID, page: nil, lineStart: nil,
                                           lineEnd: nil, text: "Path: \(String(reflecting: path))", score: Double(score)))
            if passages.count == limit { break }
        }
        return passages
    }
}
#endif
