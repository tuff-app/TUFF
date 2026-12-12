import Testing
@testable import TUFFEngine

@Suite struct PromptLookupDraftTokenProducerTests {
    @Test func proposesContinuationAfterTheLongestRepeatedSuffix() async throws {
        let drafter = PromptLookupDraftTokenProducer()
        let proposal = try await drafter.propose(
            history: [1, 2, 3, 4, 2, 3, 4], maxTokens: 4, startPosition: 7)
        #expect(proposal.tokenIDs == [2, 3, 4])
    }

    @Test func emptyWhenHistoryHasNoRepeatOrOnlyOneToken() async throws {
        let drafter = PromptLookupDraftTokenProducer()
        let one = try await drafter.propose(
            history: [1], maxTokens: 4, startPosition: 1)
        let noRepeat = try await drafter.propose(
            history: [1, 2, 3, 4], maxTokens: 4, startPosition: 4)
        #expect(one.isEmpty)
        #expect(noRepeat.isEmpty)
    }

    @Test func proposalIsBoundedByRequestedBlockSize() async throws {
        let drafter = PromptLookupDraftTokenProducer()
        let proposal = try await drafter.propose(
            history: [1, 2, 3, 4, 1, 2, 3, 4], maxTokens: 2, startPosition: 8)
        #expect(proposal.count == 2)
        #expect(proposal.tokenIDs == [1, 2])
    }

    @Test func prefersAnOlderMatchWithAFullerContinuation() async throws {
        let drafter = PromptLookupDraftTokenProducer()
        let proposal = try await drafter.propose(
            history: [1, 2, 3, 1, 2, 3, 4, 5, 6, 1, 2, 3],
            maxTokens: 7,
            startPosition: 12)

        #expect(proposal.tokenIDs == [1, 2, 3, 4, 5, 6, 1])
    }

    /// The search is one backwards pass; this is the plain definition it
    /// must agree with: the longest repeated suffix, then the occurrence
    /// with the longest continuation, then the newest.
    private func reference(_ history: [Int32], maxTokens: Int, window: Int) -> [Int32] {
        guard maxTokens > 0, history.count >= 3 else { return [] }
        for nGram in stride(from: min(8, history.count - 1), through: 2, by: -1) {
            let suffixStart = history.count - nGram
            var best: (start: Int, count: Int)?
            for start in stride(from: suffixStart - 1, through: max(0, suffixStart - window), by: -1)
            where Array(history[start..<(start + nGram)]) == Array(history[suffixStart...]) {
                let count = min(maxTokens, history.count - start - nGram)
                if count > (best?.count ?? 0) { best = (start, count) }
            }
            if let best {
                return Array(history[(best.start + nGram)..<(best.start + nGram + best.count)])
            }
        }
        return []
    }

    @Test func agreesWithThePlainDefinitionOnRandomHistories() async throws {
        var generator = SystemRandomNumberGenerator()
        for round in 0..<4_000 {
            // Few distinct tokens, so repeats of every length turn up; some
            // histories are longer than the search window.
            let alphabet = Int32([2, 3, 5, 40][round % 4])
            let length = round % 50 == 0 ? Int.random(in: 200...300, using: &generator)
                                         : Int.random(in: 0...60, using: &generator)
            let history = (0..<length).map { _ in Int32.random(in: 0..<alphabet, using: &generator) }
            let maxTokens = Int.random(in: 0...9, using: &generator)
            let window = [4096, 64, 5][round % 3]
            let drafter = PromptLookupDraftTokenProducer(maximumSearchTokens: window)
            let expected = reference(history, maxTokens: maxTokens, window: window)
            let whole = try await drafter.propose(history: history, maxTokens: maxTokens, startPosition: 0)
            #expect(whole.tokenIDs == expected, "history \(history) maxTokens \(maxTokens)")
            if let pending = history.last {
                let split = drafter.lookup(history: Array(history.dropLast()), pending: pending,
                                           maxTokens: maxTokens)
                #expect(split.tokenIDs == expected, "pending form, history \(history) maxTokens \(maxTokens)")
            }
        }
    }
}
