/// A tiny tokenizer-independent drafter for the first end-to-end experiment.
/// It finds a repeated suffix in the existing token history and proposes the
/// tokens that followed the earlier occurrence. It has no model state or
/// weights, so a low acceptance rate measures the verifier honestly rather
/// than hiding a second neural model's cost in the experiment.
public final class PromptLookupDraftTokenProducer: DraftTokenProducer,
    @unchecked Sendable {
    public let minimumNGram: Int
    public let maximumNGram: Int
    public let maximumSearchTokens: Int

    public init(minimumNGram: Int = 2,
                maximumNGram: Int = 8,
                maximumSearchTokens: Int = 4096) {
        precondition(minimumNGram > 0)
        precondition(maximumNGram >= minimumNGram)
        precondition(maximumSearchTokens > 0)
        self.minimumNGram = minimumNGram
        self.maximumNGram = maximumNGram
        self.maximumSearchTokens = maximumSearchTokens
    }

    public func reset() {}

    public func propose(history: [Int32],
                        maxTokens: Int,
                        startPosition _: Int) async throws -> DraftProposal {
        lookup(history: history, pending: nil, maxTokens: maxTokens)
    }

    /// Match all suffix lengths in one backwards pass. A candidate ending
    /// d tokens before the current end offers exactly d continuation tokens.
    /// Treat the pending prediction as a virtual last token to avoid copying
    /// the conversation on every MTP round.
    func lookup(history: [Int32], pending: Int32?, maxTokens: Int) -> DraftProposal {
        let count = history.count + (pending == nil ? 0 : 1)
        guard maxTokens > 0, count > minimumNGram else { return DraftProposal(tokenIDs: []) }
        let last = pending ?? history[count - 1]
        let limit = min(maximumNGram, count - 1)
        var bestLength = minimumNGram - 1
        var bestDistance = 0
        for distance in 1...min(maximumSearchTokens, count - minimumNGram) {
            let end = count - distance
            guard end >= bestLength else { break }
            guard history[end - 1] == last else { continue }
            var length = 1
            while length < min(end, limit),
                  history[end - length - 1] == history[count - length - 1] {
                length += 1
            }
            // Nearest wins a tie once both matches fill the requested block.
            if length > bestLength || (length == bestLength && bestDistance > 0 && bestDistance < maxTokens) {
                bestLength = length
                bestDistance = distance
                if length == limit && distance >= maxTokens { break }
            }
        }
        guard bestDistance > 0 else { return DraftProposal(tokenIDs: []) }
        let start = count - bestDistance
        let end = start + min(maxTokens, bestDistance)
        var tokens = Array(history[start..<min(end, history.count)])
        if end > history.count, let pending { tokens.append(pending) }
        return DraftProposal(tokenIDs: tokens)
    }
}
