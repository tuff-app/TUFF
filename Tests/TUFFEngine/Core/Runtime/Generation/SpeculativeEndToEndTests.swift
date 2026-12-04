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

    @Test(arguments: [Toy.gemma, Toy.qwenHybrid], [2, 4])
    private func speculativeGreedyEqualsPlainGreedy(toy: Toy, draftTokens: Int) async throws {
        let tokenizer = try await GFTokenizer.load()
        // Repeats give the prompt-lookup drafter something to propose.
        let prompt: [Int32] = [2] + Array(repeating: [11, 12, 13, 14, 15, 16], count: 4).flatMap { $0 }
        var outputs: [[Int32]] = []
        var accepted = 0
        for mode in [SpeculativeDecodeMode.off, .greedy] {
            let (directory, context, runner, vocab) = try makeRunner(toy)
            defer { try? FileManager.default.removeItem(at: directory) }
            let config = GenerationConfig(
                maxNewTokens: 40, temperature: 0,
                speculative: SpeculativeDecodeConfig(mode: mode, draftTokens: draftTokens))
            let result = try await runRawCompletion(
                producer: runner, tokenizer: tokenizer, promptIds: prompt, config: config,
                context: context,
                scratch: try RawCompletionScratch(context: context, vocab: vocab),
                prefillConfig: .off,
                draftProducer: mode == .off ? nil : PromptLookupDraftTokenProducer()) { _ in }
            outputs.append(result.kvBackedTokenIDs)
            if mode != .off { accepted = result.speculative.acceptedTokens
                #expect(result.speculative.rounds > 0) }
        }
        #expect(outputs[0] == outputs[1])
        _ = accepted
    }
}
