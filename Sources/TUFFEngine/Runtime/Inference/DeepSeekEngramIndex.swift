import Foundation

/// Which Engram table rows each token of a DeepSeek V4.1 sequence reads.
///
/// A position is hashed as every n-gram that ends there, from two tokens up to
/// `maxNgram`. Token ids are first folded so that spellings which normalize
/// alike (" The", "the", "THE") hash alike. Each n-gram length and head has its
/// own prime-sized range of the layer's table.
struct DeepSeekEngramIndex: Sendable {
    struct Layer: Sendable, Equatable {
        let multipliers: [Int64]
        /// One modulus per n-gram length and head, lengths outermost.
        let primes: [Int64]
        /// Each range's first row, counted from the start of the whole table file.
        let offsets: [Int64]
    }

    let tokenMap: [Int32]
    let layers: [Layer]
    let maxNgram: Int
    let heads: Int
    let padID: Int32

    var rowsPerToken: Int { (maxNgram - 1) * heads }

    init(config: DeepSeekConfig, tokenMap: [Int32]) throws {
        guard config.engramMaxNgram > 1, config.engramHeads > 0,
              config.engramMultipliers.count == config.engramLayers.count,
              config.engramMultipliers.allSatisfy({ $0.count == config.engramMaxNgram }),
              config.engramRows.count == config.engramLayers.count,
              tokenMap.indices.contains(config.engramPadToken) else {
            throw ModelError.indexCorrupt(detail: "invalid Engram configuration")
        }
        // A different folding would hash every n-gram to another row, and
        // nothing downstream would notice.
        guard Set(tokenMap).count == config.engramCompressedVocab else {
            throw ModelError.indexCorrupt(detail:
                "the tokenizer folds to \(Set(tokenMap).count) Engram ids, expected \(config.engramCompressedVocab)")
        }
        self.tokenMap = tokenMap
        maxNgram = config.engramMaxNgram
        heads = config.engramHeads
        padID = tokenMap[config.engramPadToken]
        // The primes above the base, in order, each used once.
        var candidate = Int64(config.engramVocabBase) - 1
        var base: Int64 = 0
        var layers: [Layer] = []
        for (index, multipliers) in config.engramMultipliers.enumerated() {
            var primes: [Int64] = [], offsets: [Int64] = [], next = base
            for _ in 0..<((maxNgram - 1) * heads) {
                repeat { candidate += 1 } while !Self.isPrime(candidate)
                primes.append(candidate)
                offsets.append(next)
                next += candidate
            }
            guard next - base == Int64(config.engramRows[index]) else {
                throw ModelError.indexCorrupt(detail:
                    "Engram layer \(config.engramLayers[index]) hashes to \(next - base) rows, expected \(config.engramRows[index])")
            }
            layers.append(Layer(multipliers: multipliers, primes: primes, offsets: offsets))
            base = next
        }
        self.layers = layers
    }

    private static func isPrime(_ value: Int64) -> Bool {
        guard value > 3 else { return value > 1 }
        guard value % 2 != 0 else { return false }
        var divisor: Int64 = 3
        while divisor * divisor <= value {
            if value % divisor == 0 { return false }
            divisor += 2
        }
        return true
    }

    /// Rows for every token in `tokens` in one Engram layer, `rowsPerToken`
    /// each. `context` is the tokens before them, the last `maxNgram - 1` or
    /// all there are: look-back stops at the start of the sequence.
    func rows(layer: Int, tokens: [Int32], context: [Int32]) -> [Int64] {
        let views = layers[layer]
        let history = (context + tokens).map { tokenMap[Int($0)] }
        var out: [Int64] = []
        out.reserveCapacity(tokens.count * rowsPerToken)
        for position in context.count..<history.count {
            func id(_ back: Int) -> Int64 { Int64(position >= back ? history[position - back] : padID) }
            var rolling = id(0) &* views.multipliers[0]
            for length in 1..<maxNgram {
                rolling ^= id(length) &* views.multipliers[length]
                for head in 0..<heads {
                    let at = (length - 1) * heads + head
                    out.append(rolling % views.primes[at] + views.offsets[at])
                }
            }
        }
        return out
    }
}

/// The folded id of every token: NFKC, NFD, accents removed, lowercased, runs
/// of whitespace collapsed and trimmed. Ids are given out in token order.
enum DeepSeekEngramTokenMap {
    static func load(tokenizerJSON: URL, vocabSize: Int) throws -> [Int32] {
        guard let root = try JSONSerialization.jsonObject(with: Data(contentsOf: tokenizerJSON)) as? NSDictionary,
              let vocab = (root["model"] as? NSDictionary)?["vocab"] as? NSDictionary,
              let added = root["added_tokens"] as? [NSDictionary] else {
            throw ModelError.indexCorrupt(detail: "the tokenizer has no vocabulary")
        }
        var tokens = [String?](repeating: nil, count: vocabSize)
        vocab.enumerateKeysAndObjects { token, id, _ in
            guard let id = id as? Int, tokens.indices.contains(id) else { return }
            tokens[id] = token as? String
        }
        for entry in added {
            guard let id = entry["id"] as? Int, tokens.indices.contains(id) else { continue }
            tokens[id] = entry["content"] as? String
        }
        return try build(tokens: tokens)
    }

    static func build(tokens: [String?]) throws -> [Int32] {
        let bytes = byteOfCharacter()
        // Swift compares strings by canonical equivalence, which would merge
        // keys the publisher keeps apart, so keys are UTF-8 bytes.
        var ids: [Data: Int32] = [:]
        ids.reserveCapacity(tokens.count)
        return try tokens.enumerated().map { id, token in
            guard let token else {
                throw ModelError.indexCorrupt(detail: "the tokenizer has no token \(id)")
            }
            let key = self.key(token, bytes: bytes)
            if let known = ids[key] { return known }
            let next = Int32(ids.count)
            ids[key] = next
            return next
        }
    }

    static func key(_ token: String, bytes: [UInt8?]) -> Data {
        var raw: [UInt8] = []
        for scalar in token.unicodeScalars {
            guard Int(scalar.value) < bytes.count, let byte = bytes[Int(scalar.value)] else {
                raw = Array(token.utf8)
                break
            }
            raw.append(byte)
        }
        if raw.allSatisfy({ $0 < 0x80 }) {
            let normalized = normalizeASCII(raw)
            return Data(normalized.isEmpty ? raw : normalized)
        }
        // Part of a character: nothing to normalize, so the raw spelling is the key.
        guard let text = String(validating: raw, as: UTF8.self), !text.unicodeScalars.contains("\u{FFFD}") else {
            return Data(token.utf8)
        }
        let normalized = normalize(text)
        return Data((normalized.isEmpty ? text : normalized).utf8)
    }

    /// `normalize` for ASCII, which is most of the vocabulary.
    private static func normalizeASCII(_ raw: [UInt8]) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(raw.count)
        for byte in raw {
            switch byte {
            case 0x09, 0x0A, 0x0D, 0x20: if out.last != 0x20 { out.append(0x20) }
            case 0x41...0x5A: out.append(byte + 32)
            default: out.append(byte)
            }
        }
        if out == [0x20] { return out }
        let isSpace: (UInt8) -> Bool = { $0 == 0x20 || (0x09...0x0D).contains($0) }
        return Array(out.drop(while: isSpace).reversed().drop(while: isSpace).reversed())
    }

    static func normalize(_ text: String) -> String {
        let decomposed = text.precomposedStringWithCompatibilityMapping.decomposedStringWithCanonicalMapping
        var scalars = String.UnicodeScalarView()
        for scalar in decomposed.unicodeScalars {
            switch scalar.properties.generalCategory {
            case .nonspacingMark, .spacingMark, .enclosingMark: continue
            default: scalars.append(contentsOf: scalar.properties.lowercaseMapping.unicodeScalars)
            }
        }
        var collapsed = String.UnicodeScalarView(), inSpace = false
        for scalar in scalars {
            let space = scalar == " " || scalar == "\t" || scalar == "\r" || scalar == "\n"
            if space { if !inSpace { collapsed.append(" ") } } else { collapsed.append(scalar) }
            inSpace = space
        }
        // One space alone is a token of its own, not an empty one.
        if collapsed.count == 1, collapsed.first == " " { return " " }
        var view = Substring.UnicodeScalarView(collapsed)
        while let first = view.first, first.properties.isWhitespace { view.removeFirst() }
        while let last = view.last, last.properties.isWhitespace { view.removeLast() }
        return String(String.UnicodeScalarView(view))
    }

    /// GPT-2's byte alphabet: printable bytes stand for themselves and the
    /// others for the characters from U+0100 up.
    static func byteOfCharacter() -> [UInt8?] {
        var map = [UInt8?](repeating: nil, count: 512)
        var next: UInt32 = 256
        for byte in 0...255 as ClosedRange<UInt32> {
            let printable = (33...126).contains(byte) || (161...172).contains(byte) || (174...255).contains(byte)
            map[Int(printable ? byte : next)] = UInt8(byte)
            if !printable { next += 1 }
        }
        return map
    }
}
