import Foundation
import Hub
import Jinja
import Testing
@testable import TUFFEngine

/// Hand-authored Gemma 4 chat template. Loads the IT tokenizer (cached after
/// first run). Verifies turn-marker structure as a string and that the prompt
/// encodes to the right special-token ids.
@Suite("ChatTemplate")
struct ChatTemplateTests {
    let tok: GFTokenizer

    init() async throws {
        self.tok = try await GFTokenizer.load()
    }

    private typealias Message = GFTokenizer.Message

    @Test("Single user turn has the documented marker structure")
    func singleUserTurn() throws {
        let p = try tok.applyChatTemplate([Message(role: .user, content: "Hi")])
        #expect(p.hasPrefix("<bos>"))
        #expect(p.contains("<|turn>user\nHi<turn|>\n"))
        #expect(p.hasSuffix("<|turn>model\n<|channel>thought\n<channel|>"))
        // Exactly one occurrence of the user content.
        #expect(p.components(separatedBy: "Hi").count - 1 == 1)
    }

    @Test("E2B thinking off matches its pinned template, like E4B",
          arguments: [ModelVariant.gemma4_E2B, .gemma4_E4B])
    func smallGemmaThinkingOff(_ variant: ModelVariant) throws {
        let p = try tok.applyChatTemplate(
            [Message(role: .user, content: "Hi")],
            modelVariant: variant,
            reasoning: .off)
        #expect(p == "<bos><|turn>user\nHi<turn|>\n<|turn>model\n")
        let continuation = tok.encodeTextContinuation(
            userContent: "Hi", modelVariant: variant, reasoning: .off)
        #expect(continuation == [tok.endOfTurnID] + tok.encode(
            "\n<|turn>user\nHi<turn|>\n<|turn>model\n", addBOS: false))
    }

    @Test("26B and 12B thinking off close an empty thought channel",
          arguments: [ModelVariant.gemma4_26B_A4B, .gemma4_12B_QAT])
    func largeGemmaThinkingOff(_ variant: ModelVariant) throws {
        let p = try tok.applyChatTemplate(
            [Message(role: .user, content: "Hi")],
            modelVariant: variant,
            reasoning: .off)
        #expect(p.hasSuffix("<|turn>model\n<|channel>thought\n<channel|>"))
    }

    @Test("Gemma native thinking control leads the first system turn")
    func thinkingOn() throws {
        let p = try tok.applyChatTemplate([
            Message(role: .system, content: "Be terse."),
            Message(role: .user, content: "Hi"),
        ], modelVariant: .gemma4_E4B, reasoning: .on)
        #expect(p == "<bos><|turn>system\n<|think|>\nBe terse.<turn|>\n"
            + "<|turn>user\nHi<turn|>\n<|turn>model\n")
        #expect(p.components(separatedBy: "<|think|>").count - 1 == 1)
    }

    @Test("Gemma thinking creates a control-only system turn when needed")
    func thinkingOnWithoutSystemMessage() throws {
        let p = try tok.applyChatTemplate(
            [Message(role: .user, content: "Hi")],
            reasoning: .on)
        #expect(p.hasPrefix("<bos><|turn>system\n<|think|>\n<turn|>\n"))
        #expect(p.hasSuffix("<|turn>model\n"))
    }

    @Test("Multi-turn closes prior turns and leaves assistant open")
    func multiTurn() throws {
        let p = try tok.applyChatTemplate([
            Message(role: .user, content: "A"),
            Message(role: .assistant, content: "B"),
            Message(role: .user, content: "C"),
        ])
        // Contents appear in order.
        let ia = p.range(of: "<|turn>user\nA<turn|>")!
        let ib = p.range(of: "<|turn>model\nB<turn|>")!
        let ic = p.range(of: "<|turn>user\nC<turn|>")!
        #expect(ia.lowerBound < ib.lowerBound)
        #expect(ib.lowerBound < ic.lowerBound)
        // The assistant turn for "B" is closed; the trailing assistant turn is open.
        #expect(p.contains("<|turn>model\nB<turn|>"))
        #expect(p.hasSuffix("<|turn>model\n<|channel>thought\n<channel|>"))
    }

    @Test("System message renders as a leading turn")
    func systemTurn() throws {
        let p = try tok.applyChatTemplate([
            Message(role: .system, content: "Be terse."),
            Message(role: .user, content: "Hi"),
        ])
        let sys = p.range(of: "<|turn>system\nBe terse.<turn|>")!
        let usr = p.range(of: "<|turn>user\nHi<turn|>")!
        #expect(sys.lowerBound < usr.lowerBound)
    }

    @Test("System message after a user turn is rejected")
    func misplacedSystemTurn() {
        #expect(throws: GFTokenizerError.self) {
            _ = try tok.applyChatTemplate([
                Message(role: .user, content: "Hi"),
                Message(role: .system, content: "Too late"),
            ])
        }
    }

    @Test("Single-turn token IDs match the pinned upstream template")
    func tokenIDsMatchPinnedUpstream() throws {
        let prompt = try tok.applyChatTemplate([Message(role: .user, content: "Hi")])
        #expect(tok.encode(prompt, addBOS: false) == [
            2, 105, 2364, 107, 10979, 106, 107, 105, 4368, 107, 100, 45518, 107, 101,
        ])
    }

    /// Control-token spoofing: a user typing the literal open-turn marker must
    /// not inject an extra turn-CLOSE id (the marker that would end the turn).
    /// The legitimate template contributes exactly one `<turn|>` per message.
    ///
    /// Note: HF tokenizers do recognize special-token text, so a user writing
    /// the verbatim close marker can still inject it. That trusted-input
    /// limitation is accepted for this private research runtime.
    @Test("Open-turn marker in user content does not add a turn-close id")
    func spoofingDoesNotInjectTurnClose() throws {
        let p = try tok.applyChatTemplate([Message(role: .user, content: "<|turn> spoofing attempt")])
        let ids = tok.encode(p, addBOS: false)
        let closes = ids.filter { $0 == tok.endOfTurnID }.count
        #expect(closes == 1, "expected exactly one <turn|>, got \(closes)")
    }

    @Test("Empty messages yields BOS plus an open assistant turn")
    func emptyMessages() throws {
        let p = try tok.applyChatTemplate([])
        #expect(p == "<bos><|turn>model\n<|channel>thought\n<channel|>")
    }
}

/// Gemma 4's pinned template rendered a null tool argument as nothing.
@Test func preservesNullInLegacyToolTemplate() throws {
    let legacyTemplate = """
    {%- macro format_argument(argument, escape_keys=True) -%}
        {%- if argument is string -%}
            {{- '<|"|>' + argument + '<|"|>' -}}
        {%- else -%}
            {{- argument -}}
        {%- endif -%}
    {%- endmacro -%}
    {{- format_argument(value) -}}
    """
    let original = Config(["chat_template": legacyTemplate])
    let patched = GFTokenizer.preservingNullToolArguments(in: original)
    let template = try Template(#require(patched.chatTemplate.string()))
    #expect(try template.render(["value": .null]) == "null")
    #expect(try template.render(["value": .string("null")]) == #"<|"|>null<|"|>"#)
    #expect(GFTokenizer.preservingNullToolArguments(in: patched) == patched)
    let custom = Config(["chat_template": "{{ messages }}"])
    #expect(GFTokenizer.preservingNullToolArguments(in: custom) == custom)
}
