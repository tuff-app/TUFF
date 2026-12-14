import Foundation
import Hub
import Testing
import TUFFTestSupport
@testable import TUFFEngine

/// The fast local tokenizer read must give the library's exact `Config` trees
/// and therefore the exact same tokenizer.
@Suite("Tokenizer files")
struct TokenizerFilesTests {
    static let fixtures = ["ChatMLTokenizer", "HarmonyTokenizer", "InklingTokenizer", "MiniMaxTokenizer"]

    static func fixture(_ name: String) throws -> URL {
        try #require(Bundle.module.url(forResource: name, withExtension: nil, subdirectory: "Fixtures"))
    }

    static let fast: [String: String] = [:]
    static let library = ["TUFF_FAST_TOKENIZER_LOAD": "off"]

    @Test("Fixture configs are identical to the library's", arguments: fixtures)
    func fixtureConfigsMatch(name: String) async throws {
        try await Self.expectIdenticalConfigs(in: try Self.fixture(name))
    }

    @Test("Fixture tokenizers encode and decode identically", arguments: fixtures)
    func fixtureTokenizersMatch(name: String) async throws {
        try await Self.expectIdenticalTokenizers(in: try Self.fixture(name), vocabularySample: 20_000)
    }

    @Test("Large vocabularies and merge lists convert identically in parallel")
    func largeContainersMatch() async throws {
        let folder = try Self.temporaryCopy(of: try Self.fixture("ChatMLTokenizer"))
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("tokenizer.json")
        var json = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        var model = try #require(json["model"] as? [String: Any])
        var vocab = try #require(model["vocab"] as? [String: Int])
        var merges: [Any] = []
        let pieces = ["a", "é", "e\u{301}", "中", "🎉", "👩‍💻", "\u{200B}", " ", "Ġ", "<", "\\", "\"", "ا", "ব"]
        for index in 0..<(TokenizerFiles.parallelThreshold * 3) {
            let left = pieces[index % pieces.count] + String(index, radix: 36)
            let right = pieces[(index / pieces.count) % pieces.count]
            vocab[left + right] = 100_000 + index
            merges.append(index.isMultiple(of: 2) ? [left, right] : "\(left) \(right)")
        }
        model["vocab"] = vocab
        model["merges"] = merges
        json["model"] = model
        json["numbers"] = [0, -1, 1.5, 1e40, Int.max, -Int.max, true, false, NSNull()] as [Any]
        try JSONSerialization.data(withJSONObject: json).write(to: url)

        try await Self.expectIdenticalConfigs(in: folder)
        let data = try #require(TokenizerFiles.parse(url))
        #expect(data.model.vocab.dictionary()?.count == vocab.count)
        #expect(data.model.merges.array()?.count == merges.count)
    }

    @Test("A repeated key keeps its last value, as the library's does")
    func repeatedKeys() throws {
        let folder = try Self.temporaryCopy(of: try Self.fixture("ChatMLTokenizer"))
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("repeated.json")
        let entries = (0..<(TokenizerFiles.parallelThreshold + 10)).map { "\"k\($0 % 5000)\": \($0)" }
        try Data("{\(entries.joined(separator: ",")), \"small\": {\"x\": 1, \"x\": 2,}}".utf8).write(to: url)
        let fast = try #require(TokenizerFiles.parse(url))
        let library = try HubApi.shared.configuration(fileURL: url)
        #expect(Self.identical(fast, library))
        #expect(fast["k5"].integer() == 5005)
        #expect(fast.small.x.integer() == 2)
    }

    @Test("TUFF_FAST_TOKENIZER_LOAD=off selects the library path")
    func offSwitch() {
        #expect(TokenizerFiles.isEnabled(environment: [:]))
        #expect(TokenizerFiles.isEnabled(environment: ["TUFF_FAST_TOKENIZER_LOAD": "on"]))
        for value in ["off", "OFF", "0", "false", "no"] {
            #expect(!TokenizerFiles.isEnabled(environment: ["TUFF_FAST_TOKENIZER_LOAD": value]))
        }
    }

    @Test("Layouts the library resolves differently are left to it")
    func unsupportedLayoutsFallBack() throws {
        let source = try Self.fixture("ChatMLTokenizer")
        func variant(_ change: (URL) throws -> Void) throws -> URL {
            let folder = try Self.temporaryCopy(of: source)
            try change(folder)
            return folder
        }
        let cases: [URL] = [
            try variant { try FileManager.default.removeItem(at: $0.appendingPathComponent("tokenizer_config.json")) },
            try variant { try Data(#"{"model_max_length": 8}"#.utf8)
                .write(to: $0.appendingPathComponent("tokenizer_config.json")) },
            try variant { try Data("[]".utf8).write(to: $0.appendingPathComponent("tokenizer_config.json")) },
            try variant {
                try FileManager.default.removeItem(at: $0.appendingPathComponent("chat_template.jinja"))
                try Data(#"{"chat_template": "x"}"#.utf8).write(to: $0.appendingPathComponent("chat_template.json"))
            },
            try variant { try Data("{".utf8).write(to: $0.appendingPathComponent("config.json")) },
            try variant { try Data().write(to: $0.appendingPathComponent("config.json")) },
            try variant { try Data(#"{"model": "#.utf8).write(to: $0.appendingPathComponent("tokenizer.json")) },
            try variant { try Data().write(to: $0.appendingPathComponent("tokenizer.json")) },
            try variant { try FileManager.default.removeItem(at: $0.appendingPathComponent("tokenizer.json")) },
        ]
        defer { for folder in cases { try? FileManager.default.removeItem(at: folder) } }
        for folder in cases {
            #expect(TokenizerFiles.load(folder: folder) == nil, "\(folder.lastPathComponent)")
        }
    }

    @Test("A corrupt tokenizer is refused with the library's error")
    func corruptTokenizerIsRefused() async throws {
        let folder = try Self.temporaryCopy(of: try Self.fixture("ChatMLTokenizer"))
        defer { try? FileManager.default.removeItem(at: folder) }
        try Data(#"{"model": {"type": "BPE", "vocab": {"#.utf8).write(to: folder.appendingPathComponent("tokenizer.json"))
        let fast = await Self.errorDescription { try await GFTokenizer.loadUncached(from: folder, environment: Self.fast) }
        let library = await Self.errorDescription { try await GFTokenizer.loadUncached(from: folder, environment: Self.library) }
        #expect(fast != nil)
        #expect(fast == library)
    }

    @Test("A foreign decoder is still refused")
    func foreignDecoderIsRefused() async throws {
        let folder = try Self.temporaryCopy(of: try Self.fixture("ChatMLTokenizer"))
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("tokenizer.json")
        var json = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        json["decoder"] = ["type": "WordPiece", "prefix": "##"]
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        #expect(TokenizerFiles.load(folder: folder) != nil)
        await #expect(throws: GFTokenizerError.self) {
            try await GFTokenizer.loadUncached(from: folder, environment: Self.fast)
        }
    }

    /// Installed tokenizers, compared entry by entry. Set
    /// `TUFF_TOKENIZER_PARITY_DIRS` to a colon-separated list of `tokenizer/`
    /// folders, for example the installed Qwen 4 and Gemma 4 ones.
    @Test("Installed tokenizers load identically",
          .enabled(if: laneProvides("TUFF_TOKENIZER_PARITY_DIRS")))
    func installedTokenizersMatch() async throws {
        let folders = (ProcessInfo.processInfo.environment["TUFF_TOKENIZER_PARITY_DIRS"] ?? "")
            .split(separator: ":").map { URL(fileURLWithPath: String($0), isDirectory: true) }
        for folder in folders {
            #expect(TokenizerFiles.load(folder: folder) != nil, "\(folder.path) should take the fast path")
            try await Self.expectIdenticalConfigs(in: folder)
            try await Self.expectIdenticalTokenizers(in: folder, vocabularySample: 20_000)
        }
    }

    // MARK: - Comparison

    static func expectIdenticalConfigs(in folder: URL) async throws {
        let loaded = try #require(TokenizerFiles.load(folder: folder))
        let hub = LanguageModelConfigurationFromHub(modelFolder: folder)
        let tokenizerConfig = try #require(try await hub.tokenizerConfig)
        let tokenizerData = try await hub.tokenizerData
        #expect(identical(loaded.tokenizerConfig, tokenizerConfig), "tokenizer config in \(folder.path)")
        #expect(identical(loaded.tokenizerData, tokenizerData), "tokenizer.json in \(folder.path)")
    }

    static func expectIdenticalTokenizers(in folder: URL, vocabularySample: Int?) async throws {
        let fast = try await GFTokenizer.loadUncached(from: folder, environment: Self.fast)
        let library = try await GFTokenizer.loadUncached(from: folder, environment: Self.library)

        #expect(fast.dialect == library.dialect)
        #expect(fast.decoding == library.decoding)
        #expect(fast.bosID == library.bosID)
        #expect(fast.eosID == library.eosID)
        #expect(fast.padID == library.padID)
        #expect(fast.endOfTurnID == library.endOfTurnID)
        #expect(fast.toolCallStartID == library.toolCallStartID)
        #expect(fast.toolCallEndID == library.toolCallEndID)
        #expect(fast.toolResponseID == library.toolResponseID)
        #expect(fast.toolResponseEndID == library.toolResponseEndID)
        #expect(fast.channelStartID == library.channelStartID)
        #expect(fast.channelEndID == library.channelEndID)
        #expect(fast.thinkStartID == library.thinkStartID)
        #expect(fast.thinkEndID == library.thinkEndID)
        #expect(fast.stopTokenIDs == library.stopTokenIDs)
        #expect(fast.structuralMarkerIDs == library.structuralMarkerIDs)
        #expect(fast.specialTokenIDs == library.specialTokenIDs)
        #expect(fast.vocabSize == library.vocabSize)
        #expect(fast.rendersQwen4Prompt == library.rendersQwen4Prompt)
        #expect(fast.tokenizer.bosTokenId == library.tokenizer.bosTokenId)
        #expect(fast.tokenizer.eosTokenId == library.tokenizer.eosTokenId)
        #expect(fast.tokenizer.unknownTokenId == library.tokenizer.unknownTokenId)
        #expect(fast.tokenizer.hasChatTemplate == library.tokenizer.hasChatTemplate)

        var texts = parityPrompts
        for id in fast.specialTokenIDs.sorted() {
            if let token = library.tokenizer.convertIdToToken(Int(id)) {
                texts.append(token)
                texts.append("before\(token)after \(token)\n")
            }
        }
        if let vocabularySample {
            // Every n-th vocabulary entry, as text, through both tokenizers.
            let limit = min(library.vocabSize, 1_000_000)
            let stride = max(1, limit / vocabularySample)
            for id in Swift.stride(from: 0, to: limit, by: stride) {
                if let token = library.tokenizer.convertIdToToken(id) {
                    texts.append(token)
                    #expect(fast.tokenizer.convertTokenToId(token) == library.tokenizer.convertTokenToId(token))
                }
                #expect(fast.tokenizer.convertIdToToken(id) == library.tokenizer.convertIdToToken(id))
            }
        }
        var mismatches = 0
        for text in texts {
            let ids = library.encode(text, addBOS: true)
            if fast.encode(text, addBOS: true) != ids
                || fast.tokenizer.encode(text: text, addSpecialTokens: true)
                    != library.tokenizer.encode(text: text, addSpecialTokens: true)
                || fast.decode(ids, skipSpecialTokens: true) != library.decode(ids, skipSpecialTokens: true)
                || fast.decode(ids, skipSpecialTokens: false) != library.decode(ids, skipSpecialTokens: false) {
                mismatches += 1
                if mismatches <= 5 { Issue.record("mismatch for \(text.debugDescription) in \(folder.path)") }
            }
        }
        #expect(mismatches == 0, "\(mismatches) of \(texts.count) texts differ in \(folder.path)")

        if library.tokenizer.hasChatTemplate {
            let messages: [[String: any Sendable]] = [
                ["role": "system", "content": "Be brief."],
                ["role": "user", "content": "What's 2+2? 🎉 <tool_call>{\"name\": \"x\"}</tool_call>"],
            ]
            let fastRendered = try? fast.tokenizer.applyChatTemplate(messages: messages)
            let libraryRendered = try? library.tokenizer.applyChatTemplate(messages: messages)
            #expect(fastRendered == libraryRendered)
        }
    }

    /// Structural equality that tells strings, integers, floats, booleans and
    /// null apart, unlike `Config ==`.
    static func identical(_ lhs: Config, _ rhs: Config) -> Bool {
        if let left = lhs.dictionary() {
            guard let right = rhs.dictionary(), left.count == right.count else { return false }
            return left.allSatisfy { key, value in right[key].map { identical(value, $0) } ?? false }
        }
        if let left = lhs.array() {
            guard let right = rhs.array(), left.count == right.count else { return false }
            return zip(left, right).allSatisfy { identical($0, $1) }
        }
        if let left = lhs.binaryDistinctString() {
            return rhs.binaryDistinctString()?.value == left.value
        }
        guard rhs.dictionary() == nil, rhs.array() == nil, rhs.binaryDistinctString() == nil else { return false }
        return lhs.description == rhs.description
    }

    static let parityPrompts: [String] = [
        "",
        " ",
        "Hello, world!",
        "  leading and trailing spaces  ",
        "tabs\tand\nnewlines\r\nand\r carriage returns\n\n\n",
        "The quick brown fox jumps over the lazy dog. THE QUICK BROWN FOX!",
        "I'm sure they'll say we've done what you'd've done. Don't.",
        "Ünïcödé façade naïve café résumé Ångström",
        "e\u{301} vs é, n\u{303}, combining \u{301}\u{302}\u{303} marks",
        "日本語のテキストと中文文本，还有한국어 텍스트。",
        "العربية مع أرقام ١٢٣ والإنجليزية mixed",
        "বাংলা লেখা এবং हिन्दी पाठ और தமிழ்",
        "Emoji: 🎉🔥👍🏽 👩‍💻 🏳️‍🌈 🇯🇵 ❤️ 🫠",
        "Zero\u{200B}width\u{200D}joiner\u{FEFF}bom\u{00A0}nbsp",
        "Numbers 0 1 12 123 1234 12345 3.14159 -42 1e10 0xFF ½ ² ⅞",
        "func main() {\n    let x = [1, 2, 3].map { $0 * 2 }\n    print(\"\\(x)\")\n}\n",
        "def f(x):\n\treturn {'a': [1, 2], \"b\": None}  # comment\n",
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"unit\": null}}\n</tool_call>",
        "<function=search>\n<parameter=query>swift tokenizer</parameter>\n</function>",
        "{\"key\": \"value\", \"nested\": {\"array\": [true, false, null, 1.5e-3]}}",
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello",
        "<start_of_turn>user\nhi<end_of_turn><|turn>model\n<turn|>",
        "<|start|>assistant<|channel|>analysis<|message|>thinking<|end|>",
        "]~!b[]~b]user\nhello[e~[",
        "<<<>>> &&& ||| ::: ;;; ``` ~~~ ^^^ %%% $$$ ### @@@ !!!",
        String(repeating: "a", count: 300),
        String(repeating: "ab ", count: 200),
        String(repeating: "🎉", count: 50),
        "\u{1}\u{7}\u{1B}[31mred\u{1B}[0m\u{7F}",
        "mañana—«quotes» „low“ ‘single’ …ellipsis… ‰ ‱ ∑ ∫ √ ∞ ≈ ≠",
        "URL https://example.com/path?q=a+b&x=%20#frag and email a.b@c.de",
    ]

    // MARK: - Helpers

    static func temporaryCopy(of folder: URL) throws -> URL {
        let copy = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-tokenizer-files-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.copyItem(at: folder, to: copy)
        return copy
    }

    static func errorDescription(_ body: () async throws -> GFTokenizer) async -> String? {
        do {
            _ = try await body()
            return nil
        } catch {
            return "\(type(of: error)): \(error)"
        }
    }
}
