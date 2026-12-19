import Foundation
import Testing
@testable import TUFFEngine

/// ChatML (Qwen) dialect coverage against a synthetic tokenizer fixture: a
/// byte-level BPE vocab plus the nine ChatML special tokens at their real
/// Qwen3.6 IDs, with the model's `chat_template.jinja` alongside.
@Suite("ChatML template")
struct ChatMLTemplateTests {
    let tok: GFTokenizer

    init() async throws {
        self.tok = try await GFTokenizer.load(from: Self.fixtureFolder())
    }

    static func fixtureFolder() throws -> URL {
        try #require(Bundle.module.url(
            forResource: "ChatMLTokenizer",
            withExtension: nil,
            subdirectory: "Fixtures"))
    }

    private typealias Message = GFTokenizer.Message

    @Test("Leading system and developer messages render as one system turn")
    func leadingInstructionsAreJoined() throws {
        let split = try tok.applyChatTemplate([
            Message(role: .system, content: "Be brief."),
            Message(role: .developer, content: "  Answer in French. "),
            Message(role: .user, content: "Hi"),
        ])
        let single = try tok.applyChatTemplate([
            Message(role: .system, content: "Be brief.\n\nAnswer in French."),
            Message(role: .user, content: "Hi"),
        ])
        #expect(split == single)
        #expect(throws: GFTokenizerError.self) {
            try tok.applyChatTemplate([
                Message(role: .user, content: "Hi"),
                Message(role: .system, content: "Late."),
            ])
        }
    }

    @Test("Special-token IDs match the Qwen3.6 contract")
    func specialTokenIDs() {
        #expect(tok.endOfTurnID == 248046)
        #expect(tok.eosID == 248044)
        #expect(tok.toolCallStartID == 248058)
        #expect(tok.toolCallEndID == 248059)
        #expect(tok.toolResponseID == 248066)
        #expect(tok.toolResponseEndID == 248067)
        #expect(tok.thinkStartID == 248068)
        #expect(tok.thinkEndID == 248069)
    }

    @Test("Stop tokens are im_end and endoftext only")
    func stopTokens() {
        #expect(tok.stopTokenIDs == [tok.endOfTurnID, tok.eosID])
        #expect(tok.stopTokenIDs.count == 2)
    }

    @Test("Logits vocab is the model's padded row count")
    func vocabSize() {
        #expect(tok.vocabSize == 248_320)
    }

    @Test("Encode never prepends a BOS")
    func noBOS() {
        let with = tok.encode("hi", addBOS: true)
        let without = tok.encode("hi", addBOS: false)
        #expect(with == without)
    }

    @Test("Single user turn renders the exact ChatML string")
    func singleUserTurn() throws {
        let p = try tok.applyChatTemplate([Message(role: .user, content: "Hi")])
        #expect(p == "<|im_start|>user\nHi<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }

    @Test("Thinking on leaves the ChatML thought block open")
    func thinkingOn() throws {
        let p = try tok.applyChatTemplate(
            [Message(role: .user, content: "Hi")], reasoning: .on)
        #expect(p == "<|im_start|>user\nHi<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n")
    }

    @Test("Multi-turn renders roles verbatim with assistant unrenamed")
    func multiTurn() throws {
        let p = try tok.applyChatTemplate([
            Message(role: .system, content: "Be terse."),
            Message(role: .user, content: "A"),
            Message(role: .assistant, content: "B"),
            Message(role: .user, content: "C"),
        ])
        #expect(p == "<|im_start|>system\nBe terse.<|im_end|>\n"
            + "<|im_start|>user\nA<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\nB<|im_end|>\n"
            + "<|im_start|>user\nC<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }

    @Test("A fresh render matches a continued chat with thinking off")
    func freshRenderMatchesContinuedChat() throws {
        // What the model has seen after one answer and a second question.
        let continued = try tok.applyChatTemplate([Message(role: .user, content: "A")])
            + "B"
            + tok.decode(tok.encodeTextContinuation(userContent: "C"), skipSpecialTokens: false)
        let messages = [
            Message(role: .user, content: "A"),
            Message(role: .assistant, content: "B"),
            Message(role: .user, content: "C"),
        ]
        #expect(try tok.applyChatTemplate(messages) == continued)

        // With thinking on, an earlier answer has no empty thought block.
        let thinking = try tok.applyChatTemplate(messages, reasoning: .on)
        #expect(thinking.contains("<|im_start|>assistant\nB<|im_end|>"))
    }

    @Test("Thinking history is preserved only when requested")
    func thinkingHistoryPreservation() throws {
        let messages = [
            Message(role: .user, content: "A"),
            Message(role: .assistant, content: "B", thinking: "private chain"),
            Message(role: .user, content: "C"),
        ]
        let normal = try tok.applyChatTemplate(messages)
        let preserved = try tok.applyChatTemplate(messages, preserveThinking: true)

        #expect(!normal.contains("private chain"))
        #expect(preserved.contains(
            "<|im_start|>assistant\n<think>\nprivate chain\n</think>\n\nB<|im_end|>"))
    }

    @Test("Prompt encodes turn boundaries to the special IDs")
    func encodesToSpecialIDs() throws {
        let p = try tok.applyChatTemplate([Message(role: .user, content: "Hi")])
        let ids = tok.encode(p, addBOS: false)
        #expect(ids.first == 248045, "expected <|im_start|> first, got \(String(describing: ids.first))")
        #expect(ids.contains(tok.endOfTurnID))
        #expect(ids.contains(tok.thinkStartID ?? -1))
        #expect(ids.contains(tok.thinkEndID ?? -1))
        #expect(tok.decode(ids, skipSpecialTokens: false) == p)
    }

    @Test("Text continuation bridges from im_end into the next user turn")
    func textContinuation() throws {
        let ids = tok.encodeTextContinuation(userContent: " Next \n")
        #expect(ids.first == tok.endOfTurnID)
        let text = tok.decode(ids, skipSpecialTokens: false)
        #expect(text == "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }

    @Test("Tool-result KV continuation is unsupported for chatml")
    func toolResultContinuationUnsupported() {
        #expect(throws: GFTokenizerError.self) {
            _ = try tok.encodeToolResultContinuation(
                cachedMessages: [Message(role: .user, content: "Hi")],
                assistant: Message(role: .assistant, content: nil, toolCalls: [
                    .init(id: "call_1", name: "lookup", arguments: .object([:])),
                ]),
                incomingMessages: [Message(role: .user, content: "Hi")],
                tools: [])
        }
    }

    @Test("Tool chat renders the bundled Jinja template with thinking disabled")
    func toolChatRendersJinja() throws {
        let ids = try tok.encodeToolChat(
            messages: [
                Message(role: .system, content: "Be helpful."),
                Message(role: .user, content: "Weather in Paris?"),
            ],
            tools: [
                .init(name: "get_weather",
                      description: "Look up weather",
                      parameters: .object([
                        "type": .string("object"),
                        "properties": .object([
                            "city": .object(["type": .string("string")]),
                        ]),
                      ])),
            ])
        let text = tok.decode(ids, skipSpecialTokens: false)
        #expect(text.hasPrefix("<|im_start|>system\n# Tools"))
        #expect(text.contains("get_weather"))
        #expect(text.contains("Be helpful."))
        #expect(text.contains("<|im_start|>user\nWeather in Paris?<|im_end|>\n"))
        let suffix = String(text.suffix(80))
        #expect(text.hasSuffix("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
                "expected enable_thinking=false generation prompt, got suffix: \(suffix)")
    }
}
