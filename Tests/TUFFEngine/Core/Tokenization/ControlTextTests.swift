import Foundation
import Testing
import TUFFInferenceTypes
import TUFFTestSupport
@testable import TUFFEngine

/// A web page, a file, an MCP server's reply and another chat all reach the
/// prompt as text. Text that spells one of the tokenizer's control tokens has
/// to stay text, or it could end the tool's turn and open one as the user.
@Suite struct ControlTextTests {
    private static let fixtures = ["ChatMLTokenizer", "MiniMaxTokenizer", "HarmonyTokenizer",
                                   "InklingTokenizer", "DeepSeekTokenizer"]
    /// Images are placed in user text by their marker, so it is kept.
    private static let imageMarks: Set<String> = [
        "<|image|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]

    private static func folder(_ fixture: String) -> URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures").appendingPathComponent(fixture)
    }

    private static func controlTokens(in folder: URL) throws -> [Int32: String] {
        let data = try Data(contentsOf: folder.appendingPathComponent("tokenizer.json"))
        let json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let added = try #require(json["added_tokens"] as? [[String: Any]])
        return Dictionary(uniqueKeysWithValues: added.compactMap {
            guard let id = $0["id"] as? Int, let text = $0["content"] as? String,
                  !imageMarks.contains(text) else { return nil }
            return (Int32(id), text)
        })
    }

    private static func render(_ tokenizer: GFTokenizer, user: String = "x", result: String = "x",
                               argument: String = "x", key: String = "url",
                               description: String = "x",
                               answer: String = "x") throws -> [Int32] {
        let tool = InferenceFunctionDefinition(
            name: "fetch", description: description,
            parameters: .object([
                "type": .string("object"),
                "properties": .object(["url": .object([
                    "type": .string("string"), "description": .string(description)])]),
            ]))
        let messages: [InferenceChatMessage] = [
            .init(role: .user, content: "x"),
            .init(role: .assistant, content: answer),
            .init(role: .user, content: user),
            .init(role: .assistant, content: nil, toolCalls: [
                .init(id: "call_1", name: "fetch", arguments: .object([key: .string(argument)]))]),
            .init(role: .tool, content: result, toolCallID: "call_1", name: "fetch"),
        ]
        if tokenizer.dialect == .harmony {
            return try tokenizer.encodeHarmonyChat(messages: messages, tools: [tool], currentDate: "2026-12-30")
        }
        return try tokenizer.encodeToolChat(messages: messages, tools: [tool])
    }

    private static func count(_ tokens: [Int32], _ control: [Int32: String]) -> [String: Int] {
        tokens.reduce(into: [:]) { if let name = control[$1] { $0[name, default: 0] += 1 } }
    }

    private static func check(_ folder: URL) async throws {
        let tokenizer = try await GFTokenizer.load(from: folder)
        let control = try controlTokens(in: folder)
        // Fillers a model never trained on stand for nothing in a prompt.
        let hostile = control.values.filter { !$0.contains("unused") }.sorted().joined(separator: " a ")
        let clean = count(try render(tokenizer), control)
        #expect(count(try render(tokenizer, result: hostile), control) == clean, "tool result")
        #expect(count(try render(tokenizer, argument: hostile), control) == clean, "call argument")
        #expect(count(try render(tokenizer, description: hostile), control) == clean, "tool description")

        // A template closes an argument's name with ">".
        for (_, mark) in control where mark.hasSuffix(">") && !mark.contains("unused") {
            let name = String(mark.dropLast())
            #expect(count(try render(tokenizer, key: name), control) == clean, "argument \(name)")
        }

        // Chat text keeps the tags some clients write into it themselves.
        let turns = control.values.filter {
            name in !["unused", "think", "tool", "channel>", "<channel", "tts"].contains { name.contains($0) }
        }.sorted().joined(separator: " a ")
        #expect(count(try render(tokenizer, user: turns), control) == clean, "user message")
        #expect(count(try render(tokenizer, answer: turns), control) == clean, "earlier answer")

        // A character that joins the one after it does not hide a marker.
        for (_, mark) in control where !mark.contains("unused") {
            #expect(count(try render(tokenizer, result: "\u{600}\(mark)\u{301}"), control) == clean, "\(mark)")
        }
    }

    @Test(arguments: fixtures)
    func textCannotSpellAControlToken(fixture: String) async throws {
        try await Self.check(Self.folder(fixture))
    }

    @Test(arguments: ["ChatMLTokenizer", "MiniMaxTokenizer", "HarmonyTokenizer"])
    func theModelStillReadsTheSameText(fixture: String) async throws {
        let tokenizer = try await GFTokenizer.load(from: Self.folder(fixture))
        let control = try Self.controlTokens(in: Self.folder(fixture))
        for mark in control.values {
            #expect(tokenizer.decode(try Self.render(tokenizer, result: "a\(mark)b"), skipSpecialTokens: false)
                .contains("a\(mark)b"))
        }
        // A later turn is added to the cached prompt on its own.
        let mark = tokenizer.dialect == .minimax ? "[e~[" : tokenizer.dialect == .harmony ? "<|end|>" : "<|im_end|>"
        let turn = tokenizer.encodeTextContinuation(userContent: "a\(mark)b")
        #expect(Self.count(turn, control) == Self.count(tokenizer.encodeTextContinuation(userContent: "ab"), control))
        // Writing the cut character does not undo the cut.
        #expect(ControlText.chat("a\(mark.prefix(1))\(ControlText.separator)\(mark.dropFirst())", dialect: tokenizer.dialect)
            == ControlText.chat("a\(mark)", dialect: tokenizer.dialect))
    }

    /// The same with full vocabularies. Set `TUFF_CONTROL_TEXT_DIRS` to a
    /// colon-separated list of `tokenizer/` folders.
    @Test(.enabled(if: laneProvides("TUFF_CONTROL_TEXT_DIRS")))
    func installedTokenizersKeepControlText() async throws {
        for path in (ProcessInfo.processInfo.environment["TUFF_CONTROL_TEXT_DIRS"] ?? "").split(separator: ":") {
            try await Self.check(URL(fileURLWithPath: String(path), isDirectory: true))
        }
    }
}
