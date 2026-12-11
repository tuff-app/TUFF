import Foundation
import Metal
import Testing
@testable import TUFFEngine

/// The full completion loop with prompt-lookup drafts against real runners:
/// greedy output with speculation must equal greedy output without it.
@Suite(.serialized) struct SpeculativeEndToEndTests {

    private enum Toy: CaseIterable { case gemma, qwenHybrid }

    private func makeRunner(_ toy: Toy) throws -> (URL, MetalContext, RealForwardRunner, Int) {
        let context = try MetalContext()
        switch toy {
        case .gemma:
            let directory = try DenseGemmaToySynthetic.write()
            let config = ArchConfig.gemma4E4BToy()
            let model = try Model.load(directoryURL: directory, device: context.device,
                                       expecting: config)
            return (directory, context,
                    try RealForwardRunner(model: model, context: context, maxContext: 128),
                    config.vocabSize)
        case .qwenHybrid:
            let directory = try QwenToySynthetic.write(dense: true)
            let config = ArchConfig.qwen36Toy(dense: true)
            let model = try Model.load(directoryURL: directory, device: context.device,
                                       expecting: config).withSlotCache()
            return (directory, context,
                    try RealForwardRunner(model: model, context: context, maxContext: 128),
                    config.vocabSize)
        }
    }

    private enum Drafter: CaseIterable { case promptLookup, oracle }

    /// Plain greedy output is the reference. Prompt lookup is the shipped
    /// drafter, but on a toy it rarely guesses right, so the oracle drafter
    /// replays the reference after one wrong block: that run has to both
    /// reject and accept draft tokens and still give the same output.
    @Test(arguments: [Toy.gemma, Toy.qwenHybrid], [2, 4])
    private func speculativeGreedyEqualsPlainGreedy(toy: Toy, draftTokens: Int) async throws {
        let tokenizer = try await GFTokenizer.load()
        // Repeats give the prompt-lookup drafter something to propose.
        let prompt: [Int32] = [2] + Array(repeating: [11, 12, 13, 14, 15, 16], count: 4).flatMap { $0 }

        func complete(mode: SpeculativeDecodeMode,
                      drafter: (any DraftTokenProducer)?) async throws -> RawDecodeResult {
            let (directory, context, runner, vocab) = try makeRunner(toy)
            defer { try? FileManager.default.removeItem(at: directory) }
            let config = GenerationConfig(
                maxNewTokens: 40, temperature: 0,
                speculative: SpeculativeDecodeConfig(mode: mode, draftTokens: draftTokens))
            return try await runRawCompletion(
                producer: runner, tokenizer: tokenizer, promptIds: prompt, config: config,
                context: context,
                scratch: try RawCompletionScratch(context: context, vocab: vocab),
                prefillConfig: .off,
                draftProducer: drafter) { _ in }
        }

        let plain = try await complete(mode: .off, drafter: nil).kvBackedTokenIDs
        let generated = Array(plain.dropFirst(prompt.count))
        // A toy with flat weights would repeat one token; this guards the toy.
        #expect(Set(generated).count > 4, "toy output is degenerate: \(generated)")

        for kind in Drafter.allCases {
            let drafter: any DraftTokenProducer
            switch kind {
            case .promptLookup:
                drafter = PromptLookupDraftTokenProducer()
            case .oracle:
                let wrong = generated.prefix(draftTokens).map { $0 == 3 ? Int32(4) : Int32(3) }
                drafter = RawCompletionLoopTests.ScriptedDraftProducer(
                    targetTokenIDs: generated, promptCount: prompt.count,
                    overrides: [Array(wrong)])
            }
            let result = try await complete(mode: .greedy, drafter: drafter)
            #expect(result.kvBackedTokenIDs == plain, "\(kind) changed the output")
            #expect(result.speculative.rounds > 0)
            if kind == .oracle {
                #expect(result.speculative.acceptedTokens > 0)
                #expect(result.speculative.rejectedTokens > 0)
            }
        }
    }
}
