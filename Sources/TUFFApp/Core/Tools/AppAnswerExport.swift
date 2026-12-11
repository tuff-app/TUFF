import Foundation

/// An answer written to a file the person chose: the question, the answer as
/// the model wrote it, and the sources it was given, so the citations in the
/// saved text still resolve. Nothing is written without that explicit choice.
public enum AppAnswerExport {
    public static func markdown(prompt: String, response: String, modelName: String,
                                sources: [AppSource], date: Date = Date()) -> String {
        var lines = ["# \(title(prompt))", ""]
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withFullDate]
        lines.append("*\(modelName), \(formatter.string(from: date))*")
        lines += ["", "**Question**", "", prompt, "", "**Answer**", "", response]
        return withSources(lines.joined(separator: "\n"), sources: sources, includePaths: true) + "\n"
    }

    /// Clipboard citations keep page and line references without sharing local paths.
    public static func withSources(_ response: String, sources: [AppSource], includePaths: Bool = false) -> String {
        guard !sources.isEmpty else { return response }
        var lines = [response, "", "**Sources**", ""]
        for source in sources {
            let title = literal(source.title)
            switch source.kind {
            case .web:
                var label = title
                if let url = source.openURL, url.host?.isEmpty == false {
                    // Unbalanced parentheses can end a Markdown destination early.
                    let destination = url.absoluteString
                        .replacingOccurrences(of: "(", with: "%28")
                        .replacingOccurrences(of: ")", with: "%29")
                    label = "[\(title)](\(destination))"
                }
                lines.append("\(source.id). \(label) (\(literal(source.origin)))")
            case .file:
                let place = [includePaths ? source.filePath : nil, source.location].compactMap { $0.map(literal) }
                    .joined(separator: ", ")
                lines.append("\(source.id). \(title)" + (place.isEmpty ? "" : ": \(place)"))
            }
        }
        return lines.joined(separator: "\n")
    }

    private static func literal(_ text: String) -> String {
        var result = ""
        for character in AppFileNameText.safe(text) {
            if "\\[]*_~`<>!&".contains(character) { result.append("\\") }
            result.append(character)
        }
        return result
    }

    /// A file name from the question: its first words, with characters that
    /// are awkward in file names removed.
    public static func suggestedFileName(prompt: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(.whitespacesAndNewlines).union(CharacterSet(charactersIn: "-"))
        let cleaned = String(prompt.unicodeScalars.filter { allowed.contains($0) })
        let words = cleaned.split(whereSeparator: \.isWhitespace).prefix(8).joined(separator: " ")
        // Eight words can still be a long pasted identifier or unspaced text.
        var stem = ""
        for character in words {
            guard stem.utf8.count + character.utf8.count <= 252 else { break }
            stem.append(character)
        }
        return (stem.isEmpty ? "TUFF answer" : stem.trimmingCharacters(in: .whitespaces)) + ".md"
    }

    private static func title(_ prompt: String) -> String {
        let firstLine = prompt.split(whereSeparator: \.isNewline)
            .lazy.map { $0.trimmingCharacters(in: .whitespaces) }.first { !$0.isEmpty } ?? "Answer"
        return firstLine.count > 80 ? String(firstLine.prefix(77)) + "..." : firstLine
    }
}
