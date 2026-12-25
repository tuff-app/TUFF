import CryptoKit
import Foundation
import Testing
import TUFFRuntimeDescriptions
@testable import TUFFEngine
import TUFFTestSupport

/// Which rows of the Engram tables a token reads. A wrong row is still a
/// valid row, so nothing later would notice.
@Suite struct DeepSeekEngramTests {
    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// The released model's primes, offsets and multipliers, against the
    /// publisher's `NgramHashState`.
    @Test func rowsMatchThePublisherHash() throws {
        let config = try #require(ArchConfig.registeredArchitectures[.deepseekV41Flash]).deepseek
        let index = try DeepSeekEngramIndex(
            config: config, tokenMap: (0..<129_280).map { Int32($0 % config.engramCompressedVocab) })
        let tokens = (0..<20).map { Int32(($0 * $0 * 7919 + 13) % 129_280) }
        let expected = [
            ([762_556, 18_016_262, 38_494_153, 58_317_688] as [Int64],
             "3660cbd6ca9bad5950a0473cc38b541ba442ff81a4285da1019c8326abb2f686"),
            ([392_065_462, 402_374_155, 417_945_704, 438_994_360],
             "a2e0a7c45bdbad654d02dd40bd2488d985a4b56fe0544853603cb08bdf37fd34"),
        ]
        for (layer, golden) in expected.enumerated() {
            let rows = index.rows(layer: layer, tokens: tokens, context: [])
            #expect(rows.count == 20 * config.engramRowsPerToken)
            #expect(Array(rows.prefix(4)) == golden.0)
            #expect(Self.sha256(rows.withUnsafeBytes { Data($0) }) == golden.1)
            // The same rows whether the tokens come at once or one by one.
            let split = tokens.indices.flatMap { at in
                index.rows(layer: layer, tokens: [tokens[at]], context: Array(tokens[..<at].suffix(3)))
            }
            #expect(split == rows)
        }
    }

    @Test func aTokenizerThatFoldsDifferentlyIsRefused() throws {
        let config = try #require(ArchConfig.registeredArchitectures[.deepseekV41Flash]).deepseek
        #expect(throws: ModelError.self) {
            try DeepSeekEngramIndex(config: config, tokenMap: (0..<129_280).map { Int32($0 % 99_091) })
        }
    }

    /// Tokens that normalize alike share an id. Expected keys are what the
    /// publisher's normalizer gives.
    @Test func spellingsThatNormalizeAlikeShareAnID() throws {
        // GPT-2's byte alphabet: "Ġ" is a space, "Ċ" a newline, "Ã©" is "é",
        // and "é" or "Ã" alone is part of a character.
        let map = try DeepSeekEngramTokenMap.build(tokens: [
            "the", "ĠThe", "THE", "Ġ", "ĠĠ", "Ċ", "é", "Ã©", "e", "Ã", "<think>", "ï¬ģ", "fi",
        ])
        #expect(map == [0, 0, 0, 1, 1, 1, 2, 3, 3, 4, 5, 6, 6])
    }

    /// The whole folded vocabulary of the released tokenizer, against
    /// `build_compressed_token_map`, when the tokenizer is at hand.
    @Test(.enabled(if: laneProvides("TUFF_DEEPSEEK_TOKENIZER_DIR")))
    func theReleasedVocabularyFoldsLikeThePublisher() throws {
        guard let path = ProcessInfo.processInfo.environment["TUFF_DEEPSEEK_TOKENIZER_DIR"] else { return }
        let map = try DeepSeekEngramTokenMap.load(
            tokenizerJSON: URL(fileURLWithPath: path).appendingPathComponent("tokenizer.json"), vocabSize: 129_280)
        #expect(Self.sha256(map.withUnsafeBytes { Data($0) })
            == "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481")
    }
}
