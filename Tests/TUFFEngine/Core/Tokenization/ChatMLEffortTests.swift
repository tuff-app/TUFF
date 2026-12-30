import Foundation
import Testing
import TUFFInferenceTypes
@testable import TUFFEngine
import TUFFTestSupport

@Suite("ChatML reasoning effort")
struct ChatMLEffortTests {
    private typealias Message = GFTokenizer.Message

    private static let bonsaiTemplate =
        "{%- set effort = reasoning_effort|default('xhigh') %}{{- 'Reasoning effort is set to ' + effort + '.' }}"
    private static let qwen4Template =
        "{{- 'Reasoning effort is set to high.' }}{#- Supported efforts are xhigh, high, low and off #}"
    private static let instruction = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."

    private func tokenizer(template: String) async throws -> GFTokenizer {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.copyItem(at: ChatMLTemplateTests.fixtureFolder(), to: folder)
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appendingPathComponent("chat_template.jinja")
        try FileManager.default.removeItem(at: file)
        try template.write(to: file, atomically: true, encoding: .utf8)
        return try await GFTokenizer.load(from: folder)
    }

    @Test("Only the Qwen 4 template selects the Qwen 4 prompt")
    func detection() async throws {
        #expect(try await tokenizer(template: Self.qwen4Template).rendersQwen4Prompt)
        #expect(try await !tokenizer(template: Self.bonsaiTemplate).rendersQwen4Prompt)
    }

    @Test("Thinking on states the default effort in the system turn")
    func thinkingOn() async throws {
        let tok = try await tokenizer(template: Self.bonsaiTemplate)
        let tail = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
        let user = Message(role: .user, content: "Hi")
        #expect(try tok.applyChatTemplate([user], reasoning: .on)
            == "<|im_start|>system\n\(Self.instruction)<|im_end|>\n" + tail)
        #expect(try tok.applyChatTemplate([Message(role: .system, content: " Be brief. "), user], reasoning: .on)
            == "<|im_start|>system\n\(Self.instruction)\n\nBe brief.<|im_end|>\n" + tail)
        #expect(try tok.applyChatTemplate([Message(role: .system, content: " "), user], reasoning: .on)
            == "<|im_start|>system\n\(Self.instruction)<|im_end|>\n" + tail)
    }

    @Test("Thinking off adds no effort")
    func thinkingOff() async throws {
        let tok = try await tokenizer(template: Self.bonsaiTemplate)
        #expect(try tok.applyChatTemplate([Message(role: .user, content: "Hi")], reasoning: .off)
            == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }

    /// Bonsai 2.5 27B and Qwen 3.8 27B ship the same template, so both are
    /// checked against it when the models lane provides them.
    @Test(.enabled(if: laneProvides("TUFF_PRISM_27B_OUTPUT")))
    func installedBonsaiPack() async throws { try await installedPack("TUFF_PRISM_27B_OUTPUT") }

    @Test(.enabled(if: laneProvides("TUFF_QWEN_DENSE_OUTPUT")))
    func installedQwen38Pack() async throws { try await installedPack("TUFF_QWEN_DENSE_OUTPUT") }

    private func installedPack(_ variable: String) async throws {
        let pack = try #require(ProcessInfo.processInfo.environment[variable])
        let tok = try await GFTokenizer.load(forModelDirectory: URL(fileURLWithPath: pack))
        #expect(!tok.rendersQwen4Prompt)
        let user = Message(role: .user, content: "Hi")
        let conversations = [
            [user],
            [Message(role: .system, content: "Be brief."), user],
            [user, Message(role: .assistant, content: "Hello."), Message(role: .user, content: "Bye")],
        ]
        for messages in conversations {
            for reasoning in [ChatReasoning.on, .off] {
                // With thinking off, TUFF keeps the empty thinking block in
                // earlier answers, as a continued chat has it. The template drops it.
                if reasoning == .off, messages.contains(where: { $0.role == .assistant }) { continue }
                let native = tok.encode(
                    try tok.applyChatTemplate(messages, reasoning: reasoning), addBOS: false)
                let publisher = try tok.encodeToolChat(messages: messages, tools: [], reasoning: reasoning)
                #expect(native == publisher)
            }
        }
    }
}
