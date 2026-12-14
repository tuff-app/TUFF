//
//  BPETokenizer.swift
//  CoreMLBert
//
//  Created by Julien Chaumond on 18/07/2019.
//  Copyright © 2019 Hugging Face. All rights reserved.
//

import Foundation
import Hub

@inline(__always)
private func utf8BytesEqual(_ lhs: String, _ rhs: String) -> Bool {
    if let outer: Bool? = lhs.utf8.withContiguousStorageIfAvailable({ a in
        rhs.utf8.withContiguousStorageIfAvailable { b in
            guard a.count == b.count else { return false }
            guard a.count > 0 else { return true }
            return memcmp(a.baseAddress!, b.baseAddress!, a.count) == 0
        }
    }), let result = outer {
        return result
    }
    return lhs.utf8.elementsEqual(rhs.utf8)
}

@inline(__always)
private func hashUTF8Bytes(_ s: String, into hasher: inout Hasher) {
    let usedFastPath = s.utf8.withContiguousStorageIfAvailable { buf -> Bool in
        hasher.combine(bytes: UnsafeRawBufferPointer(buf))
        return true
    } ?? false
    if !usedFastPath {
        for byte in s.utf8 { hasher.combine(byte) }
    }
}

/// Exact UTF-8 dictionary key for tokenizer vocabularies without Unicode
/// normalization or Objective-C `NSString` bridging.
private struct UTF8TokenKey: Hashable, Sendable {
    let raw: String

    @inline(__always)
    init(_ raw: String) {
        self.raw = raw
    }

    @inline(__always)
    static func == (lhs: Self, rhs: Self) -> Bool {
        utf8BytesEqual(lhs.raw, rhs.raw)
    }

    @inline(__always)
    func hash(into hasher: inout Hasher) {
        hashUTF8Bytes(raw, into: &hasher)
    }
}

/// A pair of byte/token strings used in Byte-Pair Encoding (BPE) merge operations.
struct BytePair: Hashable, Sendable {
    let a: String
    let b: String
    init(_ a: String, _ b: String) {
        self.a = a
        self.b = b
    }

    init(tuple: [String]) {
        a = tuple[0]
        b = tuple[1]
    }

    // Exact UTF-8 equality, as the reference tokenizers compare merges.
    // String's own == and hash normalize every non-ASCII token first, which
    // made building the merge table most of a tokenizer's load time.
    static func == (lhs: BytePair, rhs: BytePair) -> Bool {
        utf8BytesEqual(lhs.a, rhs.a) && utf8BytesEqual(lhs.b, rhs.b)
    }

    func hash(into hasher: inout Hasher) {
        hashUTF8Bytes(a, into: &hasher)
        hasher.combine(UInt8(0xFF))
        hashUTF8Bytes(b, into: &hasher)
    }
}

/// Minimal binary min-heap. `push` and `pop` are O(log n).
/// Used by `BPETokenizer.bpe(token:)` for the priority-queue BPE merge loop,
/// as the reference implementation does, see https://github.com/huggingface/tokenizers/blob/b58227c7f1ccf8b73ee2268354336da56d91e492/tokenizers/src/models/bpe/word.rs
private struct MinHeap<Element: Comparable> {
    private var storage: [Element] = []

    var isEmpty: Bool { storage.isEmpty }

    mutating func reserveCapacity(_ n: Int) {
        storage.reserveCapacity(n)
    }

    mutating func push(_ element: Element) {
        storage.append(element)
        var i = storage.count - 1
        while i > 0 {
            let parent = (i - 1) / 2
            if storage[parent] <= storage[i] { break }
            storage.swapAt(parent, i)
            i = parent
        }
    }

    mutating func pop() -> Element? {
        guard !storage.isEmpty else { return nil }
        let top = storage[0]
        let last = storage.removeLast()
        if storage.isEmpty { return top }
        storage[0] = last
        var i = 0
        let n = storage.count
        while true {
            let l = 2 * i + 1
            let r = 2 * i + 2
            var smallest = i
            if l < n, storage[l] < storage[smallest] { smallest = l }
            if r < n, storage[r] < storage[smallest] { smallest = r }
            if smallest == i { break }
            storage.swapAt(i, smallest)
            i = smallest
        }
        return top
    }
}

/// Heap entry for the BPE merge priority queue. Lower `rank` wins; ties break
/// on leftmost `left` index, matching `huggingface/tokenizers` semantics.
private struct BPEMergeCandidate: Comparable {
    let rank: Int
    let left: Int

    static func < (lhs: Self, rhs: Self) -> Bool {
        if lhs.rank != rhs.rank { return lhs.rank < rhs.rank }
        return lhs.left < rhs.left
    }
}

/// A Byte-Pair Encoding (BPE) tokenizer implementation.
///
/// BPE tokenizers learn to merge the most frequently occurring pairs of characters
/// or character sequences. This implementation supports various BPE-based models
/// including GPT-2, RoBERTa, and other transformer models.
class BPETokenizer: PreTrainedTokenizerModel, @unchecked Sendable {
    private static var fastLoadEnabled: Bool {
        switch ProcessInfo.processInfo.environment["TUFF_FAST_TOKENIZER_LOAD"]?.lowercased() {
        case "off", "0", "false", "no": return false
        default: return true
        }
    }

    let bpeRanks: [BytePair: Int]
    private let tokensToIds: [UTF8TokenKey: Int]
    private let denseIdsToTokens: [String?]
    private let sparseIdsToTokens: [Int: String]

    /// The total number of tokens in the vocabulary.
    var vocabCount: Int { tokensToIds.count }

    /// The beginning-of-sequence token string, if defined.
    let bosToken: String?

    /// The numeric ID of the beginning-of-sequence token, if defined.
    let bosTokenId: Int?

    /// The end-of-sequence token string, if defined.
    let eosToken: String?

    /// The numeric ID of the end-of-sequence token, if defined.
    let eosTokenId: Int?

    /// The unknown token string used for out-of-vocabulary words.
    let unknownToken: String?

    /// The numeric ID of the unknown token.
    let unknownTokenId: Int?

    /// Whether consecutive unknown tokens should be fused together.
    let fuseUnknownTokens: Bool

    /// `model.ignore_merges` in `tokenizer.json`: a pre-token that is itself in
    /// the vocabulary is that one token, and the merge table is not consulted.
    let ignoreMerges: Bool

    static func mergesFromConfig(_ config: Config?) -> [[String]]? {
        guard let config else { return nil }

        if let merges = config.array() {
            return merges.reduce(into: [[String]]()) { result, element in
                if let val: [String] = element.get() { // New format (pushed with tokenizers >= 0.20.0): each merge is a list of 2 items
                    result.append(val)
                }
                if let val: String = element.get() { // legacy
                    result.append(val.unicodeScalars.split(separator: " ", omittingEmptySubsequences: false).map { String($0) })
                }
            }
        }

        return nil
    }

    private static func buildBPERanksFast(from mergesConfig: Config?) -> [BytePair: Int]? {
        guard let merges = mergesConfig?.array() else { return nil }
        var ranks: [BytePair: Int] = [:]
        ranks.reserveCapacity(merges.count)
        var index = 0
        for element in merges {
            if let pair = element.array() {
                if pair.count == 2, let a = pair[0].string(), let b = pair[1].string() {
                    ranks[BytePair(a, b)] = index
                    index += 1
                } else if pair.count > 2,
                          let a = pair[0].string(), let b = pair[1].string(),
                          pair.dropFirst(2).allSatisfy({ $0.string() != nil }) {
                    ranks[BytePair(a, b)] = index
                    index += 1
                }
            } else if let line = element.string() {
                let parts = line.unicodeScalars.split(separator: " ", omittingEmptySubsequences: false)
                if parts.count >= 2 {
                    ranks[BytePair(String(parts[0]), String(parts[1]))] = index
                    index += 1
                }
            }
        }
        return ranks
    }

    private static func buildVocabTables(
        vocab: [BinaryDistinctString: Config],
        addedTokens: [String: Int]
    ) -> (tokensToIds: [UTF8TokenKey: Int], denseIdsToTokens: [String?], sparseIdsToTokens: [Int: String]) {
        var tokensToIds: [UTF8TokenKey: Int] = [:]
        tokensToIds.reserveCapacity(vocab.count + addedTokens.count)
        var maxDenseId = -1
        let denseLimit = max(vocab.count + addedTokens.count, 1) * 2
        for (key, value) in vocab {
            if let id = value.integer() {
                let token = key.string
                tokensToIds[UTF8TokenKey(token)] = id
                if id >= 0 && id < denseLimit && id > maxDenseId {
                    maxDenseId = id
                }
            }
        }
        for (token, id) in addedTokens {
            tokensToIds[UTF8TokenKey(token)] = id
            if id >= 0 && id < denseLimit && id > maxDenseId {
                maxDenseId = id
            }
        }

        var denseIdsToTokens = [String?](repeating: nil, count: maxDenseId + 1)
        var sparseIdsToTokens: [Int: String] = [:]
        for (key, id) in tokensToIds {
            if id >= 0 && id < denseIdsToTokens.count {
                denseIdsToTokens[id] = key.raw
            } else {
                sparseIdsToTokens[id] = key.raw
            }
        }
        return (tokensToIds, denseIdsToTokens, sparseIdsToTokens)
    }

    /// Initializes a BPE tokenizer from configuration data.
    ///
    /// - Parameters:
    ///   - tokenizerConfig: The tokenizer configuration
    ///   - tokenizerData: The tokenizer data containing vocabulary and merges
    ///   - addedTokens: Additional tokens to include in the vocabulary
    /// - Throws: `TokenizerError` if required configuration is missing
    required init(tokenizerConfig: Config, tokenizerData: Config, addedTokens: [String: Int]) throws {
        guard let vocab = tokenizerData.model.vocab.dictionary() else {
            throw TokenizerError.missingVocab
        }

        if Self.fastLoadEnabled {
            let mergesConfig: Config? = tokenizerData.model.merges
            var builtRanks: [BytePair: Int]?
            var builtVocab: ([UTF8TokenKey: Int], [String?], [Int: String]) = ([:], [], [:])
            DispatchQueue.concurrentPerform(iterations: 2) { worker in
                if worker == 0 {
                    builtRanks = Self.buildBPERanksFast(from: mergesConfig)
                } else {
                    builtVocab = Self.buildVocabTables(vocab: vocab, addedTokens: addedTokens)
                }
            }
            guard let bpeRanks = builtRanks else { fatalError("BPETokenizer requires merges") }
            self.bpeRanks = bpeRanks
            self.tokensToIds = builtVocab.0
            self.denseIdsToTokens = builtVocab.1
            self.sparseIdsToTokens = builtVocab.2
        } else {
            guard let merges = Self.mergesFromConfig(tokenizerData.model.merges) else {
                fatalError("BPETokenizer requires merges")
            }
            var bpeRanks: [BytePair: Int] = [:]
            bpeRanks.reserveCapacity(merges.count)
            for (i, merge) in merges.enumerated() {
                let bp = BytePair(tuple: merge)
                bpeRanks[bp] = i
            }
            self.bpeRanks = bpeRanks
            let builtVocab = Self.buildVocabTables(vocab: vocab, addedTokens: addedTokens)
            self.tokensToIds = builtVocab.0
            self.denseIdsToTokens = builtVocab.1
            self.sparseIdsToTokens = builtVocab.2
        }

        // Populate tokens
        if let unknownToken = TokenizerModel.unknownToken(from: tokenizerConfig) {
            self.unknownToken = unknownToken
            unknownTokenId = tokensToIds[UTF8TokenKey(unknownToken)]
        } else {
            unknownToken = nil
            unknownTokenId = nil
        }

        eosToken = addedTokenAsString(tokenizerConfig.eosToken)
        eosTokenId = eosToken == nil ? nil : tokensToIds[UTF8TokenKey(eosToken!)]

        bosToken = addedTokenAsString(tokenizerConfig.bosToken)
        bosTokenId = bosToken == nil ? nil : tokensToIds[UTF8TokenKey(bosToken!)]

        fuseUnknownTokens = tokenizerConfig.fuseUnk.boolean(or: false)
        ignoreMerges = tokenizerData.model.ignoreMerges.boolean(or: false)
    }

    /// Converts a token string to its corresponding numeric ID.
    ///
    /// - Parameter token: The token string to convert
    /// - Returns: The numeric ID, or the unknown token ID if not found
    func convertTokenToId(_ token: String) -> Int? {
        tokensToIds[UTF8TokenKey(token)] ?? unknownTokenId
    }

    /// Converts a numeric token ID back to its string representation.
    ///
    /// - Parameter id: The numeric token ID to convert
    /// - Returns: The token string, or nil if the ID is invalid
    func convertIdToToken(_ id: Int) -> String? {
        if id >= 0 && id < denseIdsToTokens.count {
            return denseIdsToTokens[id]
        }
        return sparseIdsToTokens[id]
    }

    /// Cached `<0x%02X>` byte fallback strings, indexed by byte value.
    private static let hexaEncoderTable: [String] = (0..<256).map { String(format: "<0x%02X>", $0) }

    func byteEncode(text: String) -> [String] {
        var result: [String] = []
        enumerateRegexTokens(in: text, with: byteLevelPreTokenizeRegex) { token in
            var encoded = ""
            encoded.reserveCapacity(token.utf8.count)
            for byte in token.utf8 {
                encoded.append(byteEncoderTable[Int(byte)])
            }
            result.append(encoded)
        }
        return result
    }

    func hexaEncode(text: String) -> [String] {
        var result: [String] = []
        enumerateRegexTokens(in: text, with: byteLevelPreTokenizeRegex) { token in
            for byte in token.utf8 {
                result.append(Self.hexaEncoderTable[Int(byte)])
            }
        }
        return result
    }

    /// Applies the BPE merge sequence to `token` and returns the resulting pieces.
    ///
    /// Equivalent to the canonical greedy "lowest-rank merge first" BPE algorithm
    /// (e.g. `tiktoken`, `huggingface/tokenizers`). Maintains the symbols as an
    /// in-place linked list and tracks candidate merges in a min-heap keyed by
    /// rank, so the work per merge step is O(log N) heap ops + O(1) list surgery.
    ///
    /// Returns an array of pieces rather than a space-joined string: a downstream
    /// `split(separator: " ")` would be unsafe when a piece begins with a Unicode
    /// non-spacing mark, because the mark forms a single grapheme cluster with the
    /// preceding space and the split silently swallows the boundary.
    func bpe(token: String) -> [String] {
        var symbols = token.unicodeScalars.map { String($0) }
        if symbols.count <= 1 {
            return symbols.isEmpty ? [] : [token]
        }

        let initialCount = symbols.count
        var prevIndex = Array(repeating: -1, count: initialCount)
        var nextIndex = Array(repeating: -1, count: initialCount)
        var alive = Array(repeating: true, count: initialCount)
        for i in 0..<initialCount {
            prevIndex[i] = i - 1
            nextIndex[i] = (i == initialCount - 1) ? -1 : i + 1
        }

        // Min-heap of merge candidates. We never remove entries on merge;
        // instead, when an entry is popped we re-check that the pair at
        // `(left, next[left])` is still the same and still has the recorded
        // rank — stale entries are simply skipped (lazy deletion).
        var heap = MinHeap<BPEMergeCandidate>()
        heap.reserveCapacity(initialCount)

        // Enqueue the candidate merge at position `left -> next[left]`, if any.
        func enqueue(left: Int) {
            let right = nextIndex[left]
            guard right != -1, alive[left], alive[right] else { return }
            if let rank = bpeRanks[BytePair(symbols[left], symbols[right])] {
                heap.push(BPEMergeCandidate(rank: rank, left: left))
            }
        }

        for i in 0..<(initialCount - 1) {
            enqueue(left: i)
        }

        while let top = heap.pop() {
            let i = top.left
            guard alive[i] else { continue }
            let j = nextIndex[i]
            guard j != -1, alive[j] else { continue }
            // Validate the entry is not stale: the pair at (i, j) must still
            // have exactly the rank we recorded when we enqueued it.
            guard let actualRank = bpeRanks[BytePair(symbols[i], symbols[j])], actualRank == top.rank else {
                continue
            }

            // Absorb symbol j into symbol i.
            symbols[i] = symbols[i] + symbols[j]
            let k = nextIndex[j]
            nextIndex[i] = k
            if k != -1 { prevIndex[k] = i }
            alive[j] = false

            // The merge invalidates the pairs (prev, i) and (j, k); the new
            // candidates to consider are (prev, i) (now spanning the merged
            // text on the right) and (i, k) (now spanning the merged text on
            // the left). Stale entries left over for the old pairs in the
            // heap will be discarded when popped.
            if prevIndex[i] != -1 {
                enqueue(left: prevIndex[i])
            }
            enqueue(left: i)
        }

        // Walk the surviving symbols from the head (index 0 is never absorbed:
        // merges always move text from `next` into `current`, so position 0
        // remains alive throughout).
        var pieces: [String] = []
        pieces.reserveCapacity(initialCount)
        var cursor = 0
        while cursor != -1 {
            pieces.append(symbols[cursor])
            cursor = nextIndex[cursor]
        }
        return pieces
    }

    /// Tokenizes input text using the BPE algorithm.
    ///
    /// - Parameter text: The input text to tokenize
    /// - Returns: An array of BPE token strings
    func tokenize(text: String) -> [String] {
        if ignoreMerges, tokensToIds[UTF8TokenKey(text)] != nil { return [text] }
        var tokens: [String] = []
        let bpeTokens = bpe(token: text)
        for token in bpeTokens {
            if convertTokenToId(token) != unknownTokenId {
                tokens.append(token)
            } else {
                // TODO: if config.byte_fallback is False, append the unknown token instead
                tokens.append(contentsOf: hexaEncode(text: token))
            }
        }
        return tokens
    }
}
