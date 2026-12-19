import Foundation
import Testing
import TUFFInferenceTypes
@testable import TUFFEngine
import TUFFTestSupport

@Suite struct ThinkingLevelsTests {
    private typealias Message = GFTokenizer.Message
    private static let tool = InferenceFunctionDefinition(
        name: "get_weather", description: "Weather for a city.",
        parameters: .object(["type": .string("object"),
                             "properties": .object(["city": .object(["type": .string("string")])])]))

    private static let xhigh = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
    private static let low = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."

    private func templateTokenizer(_ template: String, fixture: URL? = nil) async throws -> GFTokenizer {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let source = try fixture ?? ChatMLTemplateTests.fixtureFolder()
        try FileManager.default.copyItem(at: source, to: folder)
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appendingPathComponent("chat_template.jinja")
        try? FileManager.default.removeItem(at: file)
        try template.write(to: file, atomically: true, encoding: .utf8)
        return try await GFTokenizer.load(from: folder)
    }

    private func qwen4Tokenizer() async throws -> GFTokenizer {
        try await templateTokenizer("{{- 'Reasoning effort is set to high.' }}{#- Supported efforts are xhigh, high, low and off #}")
    }

    private func bonsaiTokenizer() async throws -> GFTokenizer {
        let fixture = try ChatMLTemplateTests.fixtureFolder()
            .appendingPathComponent("chat_template.jinja")
        let base = try String(contentsOf: fixture, encoding: .utf8)
        let prefix = """
        {%- set effort = reasoning_effort|default('xhigh') %}
        {%- set instruction = '' %}
        {%- if effort == 'xhigh' %}{%- set instruction = "\(Self.xhigh)" %}{%- elif effort == 'low' %}{%- set instruction = "\(Self.low)" %}{%- endif %}
        {%- if enable_thinking and instruction %}
        {%- if messages[0].role == 'system' %}
        {%- set messages = [{'role': 'system', 'content': instruction ~ '\\n\\n' ~ messages[0].content}] + messages[1:] %}
        {%- else %}
        {%- set messages = [{'role': 'system', 'content': instruction}] + messages %}
        {%- endif %}
        {%- endif %}
        """
        return try await templateTokenizer(prefix + base)
    }

    @Test(arguments: [
        (ModelReasoningEffort?.none, "high"),
        (ModelReasoningEffort?.some(.low), "low"),
        (ModelReasoningEffort?.some(.medium), "high"),
        (ModelReasoningEffort?.some(.high), "xhigh"),
    ])
    func qwen4LevelsInTextAndToolPaths(level: ModelReasoningEffort?, expected: String) async throws {
        let tok = try await qwen4Tokenizer()
        let messages: [Message] = [.init(role: .user, content: "Hi")]
        let text = try tok.applyChatTemplate(messages, reasoning: .on, preserveThinking: false,
                                             reasoningEffort: level)
        #expect(text.hasPrefix("<|im_start|>system\nReasoning effort is set to \(expected)."))
        let textTokens = tok.encode(text, addBOS: false)
        let toolTokens = try tok.encodeToolChat(messages: messages, tools: [], reasoning: .on,
                                                preserveThinking: false, reasoningEffort: level)
        #expect(textTokens == toolTokens)
        let withTools = try tok.encodeToolChat(messages: messages, tools: [Self.tool], reasoning: .on,
                                               preserveThinking: false, reasoningEffort: level)
        let withToolsText = tok.decode(withTools, skipSpecialTokens: false)
        #expect(withToolsText.contains("# Tools"))
        #expect(withToolsText.contains("Reasoning effort is set to \(expected)."))
    }

    @Test(arguments: [
        (ModelReasoningEffort?.none, ThinkingLevelsTests.xhigh),
        (ModelReasoningEffort?.some(.low), ThinkingLevelsTests.low),
        (ModelReasoningEffort?.some(.medium), ""),
        (ModelReasoningEffort?.some(.high), ThinkingLevelsTests.xhigh),
    ])
    func bonsaiLevelsInTextAndToolPaths(level: ModelReasoningEffort?, instruction: String) async throws {
        let tok = try await bonsaiTokenizer()
        let user: [Message] = [.init(role: .user, content: "Hi")]
        for messages in [user, [Message(role: .system, content: "Be brief."), user[0]]] {
            let expected: String
            if instruction.isEmpty {
                expected = messages.count == 1 ? "" : "Be brief."
            } else if messages.count == 1 {
                expected = instruction
            } else {
                expected = instruction + "\n\nBe brief."
            }
            let text = try tok.applyChatTemplate(messages, reasoning: .on, preserveThinking: false,
                                                 reasoningEffort: level)
            if expected.isEmpty {
                #expect(!text.contains("<|im_start|>system"))
            } else {
                #expect(text.contains("<|im_start|>system\n\(expected)<|im_end|>"))
            }
            let textTokens = tok.encode(text, addBOS: false)
            let toolTokens = try tok.encodeToolChat(messages: messages, tools: [], reasoning: .on,
                                                    preserveThinking: false, reasoningEffort: level)
            #expect(textTokens == toolTokens)
            let withTools = try tok.encodeToolChat(messages: messages, tools: [Self.tool], reasoning: .on,
                                                   preserveThinking: false, reasoningEffort: level)
            #expect(!withTools.isEmpty)
        }
        let off = try tok.applyChatTemplate(user, reasoning: .off, preserveThinking: false,
                                            reasoningEffort: level)
        #expect(!off.contains("Reasoning effort is set to"))
    }

    @Test func toolChatCacheIdentityIncludesTheLevel() async throws {
        let tok = try await bonsaiTokenizer()
        let messages: [Message] = [.init(role: .user, content: "Hi")]
        let lowTokens = try tok.encodeToolChat(messages: messages, tools: [], reasoning: .on,
                                               preserveThinking: false, reasoningEffort: .low)
        let highTokens = try tok.encodeToolChat(messages: messages, tools: [], reasoning: .on,
                                                preserveThinking: false, reasoningEffort: .high)
        #expect(lowTokens != highTokens)
        #expect(tok.encodingCacheStatistics.misses == 2)
        _ = try tok.encodeToolChat(messages: messages, tools: [], reasoning: .on,
                                   preserveThinking: false, reasoningEffort: .low)
        #expect(tok.encodingCacheStatistics.hits >= 1)
    }

    @Test(arguments: [ModelReasoningEffort.low, .medium, .high])
    func inklingLevelsInTextAndToolPaths(level: ModelReasoningEffort) throws {
        let messages: [InferenceChatMessage] = [.init(role: .user, content: "Hi")]
        let text = try InklingPrompt.render(messages: messages, tools: [], reasoning: .on,
                                            reasoningEffort: level)
        let tool = try InklingPrompt.render(messages: messages, tools: [Self.tool], reasoning: .on,
                                            reasoningEffort: level)
        let number = InklingPrompt.effort(.on, level: level)
        #expect(text.contains("Thinking effort level: \(number)"))
        #expect(tool.contains("Thinking effort level: \(number)"))
    }

    @Test(arguments: [ModelReasoningEffort.low, .medium, .high])
    func otherQwen36TemplatesDoNotSwallowALevel(level: ModelReasoningEffort) async throws {
        let base = try String(contentsOf: ChatMLTemplateTests.fixtureFolder()
            .appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        let tok = try await templateTokenizer(base)
        let messages: [Message] = [.init(role: .user, content: "Hi")]
        #expect(throws: GFTokenizerError.self) {
            _ = try tok.applyChatTemplate(messages, reasoning: .on, preserveThinking: false,
                                          reasoningEffort: level)
        }
        #expect(throws: GFTokenizerError.self) {
            _ = try tok.encodeToolChat(messages: messages, tools: [], reasoning: .on,
                                       preserveThinking: false, reasoningEffort: level)
        }
    }

    /// Bonsai 2.5 27B and Qwen 3.8 27B ship the same template. These use the
    /// folders the models lane provides, as ChatMLEffortTests does.
    @Test(.enabled(if: laneProvides("TUFF_PRISM_27B_OUTPUT")))
    func installedBonsaiPackMatchesItsTemplateAtEveryLevel() async throws {
        try await installedPackMatchesItsTemplateAtEveryLevel("TUFF_PRISM_27B_OUTPUT")
    }

    @Test(.enabled(if: laneProvides("TUFF_QWEN_DENSE_OUTPUT")))
    func installedQwen38PackMatchesItsTemplateAtEveryLevel() async throws {
        try await installedPackMatchesItsTemplateAtEveryLevel("TUFF_QWEN_DENSE_OUTPUT")
    }

    private func installedPackMatchesItsTemplateAtEveryLevel(_ variable: String) async throws {
        let pack = try #require(ProcessInfo.processInfo.environment[variable])
        let tok = try await GFTokenizer.load(forModelDirectory: URL(fileURLWithPath: pack))
        #expect(!tok.rendersQwen4Prompt)
        #expect(tok.rendersXhighEffort)
        let conversations: [[Message]] = [
            [.init(role: .user, content: "Hi")],
            [.init(role: .system, content: "Be brief."), .init(role: .user, content: "Hi")],
            [.init(role: .user, content: "Hi"), .init(role: .assistant, content: "Hello."),
             .init(role: .user, content: "Bye")],
        ]
        for messages in conversations {
            for reasoning in [ChatReasoning.on, .off] {
                for level in [ModelReasoningEffort?.none, .low, .medium, .high] {
                    let native = tok.encode(try tok.applyChatTemplate(
                        messages, reasoning: reasoning, preserveThinking: false,
                        reasoningEffort: level), addBOS: false)
                    let publisher = try tok.encodeToolChat(
                        messages: messages, tools: [], reasoning: reasoning,
                        preserveThinking: false, reasoningEffort: level)
                    #expect(native == publisher)
                }
            }
        }
    }
}
