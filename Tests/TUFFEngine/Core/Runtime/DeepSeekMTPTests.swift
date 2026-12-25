import Foundation
import Metal
import Testing
@testable import TUFFEngine
import TUFFTestSupport
import TUFFValidationSupport

/// DeepSeek's drafter with random weights, over the toy model. Its drafts are
/// nearly always wrong, which is what a reply must not notice.
@Suite(.serialized) struct DeepSeekMTPTests {
    private final class Toy: @unchecked Sendable {
        let directory: URL
        let head: URL
        let context: MetalContext
        let model: Model
        let logits: MTLBuffer

        init() async throws {
            directory = try DeepSeekToySynthetic.write()
            head = try await DeepSeekToySynthetic.writeHead()
            context = try MetalContext()
            model = try Model.load(directoryURL: directory, device: context.device,
                                   expecting: DeepSeekToySynthetic.config)
            logits = context.device.makeBuffer(length: 128, options: .storageModeShared)!
        }
        deinit {
            try? FileManager.default.removeItem(at: directory)
            try? FileManager.default.removeItem(at: head.deletingLastPathComponent())
        }

        /// `confidence` nil leaves the head out.
        func runner(confidence: Float? = 0, residentLayers: Bool = true, block: Int = 32) throws -> DeepSeekForwardRunner {
            let runner = try DeepSeekForwardRunner(
                model: model, context: context, maxContext: 128,
                runtimeConfiguration: RuntimeConfiguration(prefillChunkTokens: block, forceLogitsHead: true),
                tokenMap: DeepSeekToySynthetic.tokenMap, batchedProducts: false, expertPool: true)
            if let confidence {
                try runner.loadMTPHead(url: head, residentLayers: residentLayers)
                runner.mtpHead!.leastConfidence = confidence
            }
            return runner
        }

        func read(_ runner: DeepSeekForwardRunner, _ range: Range<Int>) async throws {
            _ = try await runner.prefillChunked(
                tokens: DeepSeekToySynthetic.tokens[range], startPosition: range.lowerBound, outputMode: .logits,
                config: RuntimeConfiguration().prefillConfig, into: logits, onProgress: { _ in })
        }

        func step(_ runner: DeepSeekForwardRunner, _ position: Int) async throws -> [Float] {
            try await runner.produce(token: DeepSeekToySynthetic.tokens[position], position: position, into: logits)
            return Fp16Buffer.read(logits, count: 64)
        }

        /// The drafts after the token at `position`, and the confidence in each.
        func draft(_ runner: DeepSeekForwardRunner, _ position: Int, maxTokens: Int = 6) async throws
            -> (tokens: [Int32], confidence: [Float]) {
            let tokens = DeepSeekToySynthetic.tokens
            runner.setSpeculativeBoundaryToken(tokens[position])
            let proposal = try await runner.proposeMTP(history: Array(tokens[..<position]), maxTokens: maxTokens,
                                                       startPosition: position)
            #expect(proposal.isEmpty || proposal.tokenIDs[0] == tokens[position])
            return (Array(proposal.tokenIDs.dropFirst()), runner.mtpHead!.lastConfidence)
        }
    }

    /// The mean of four streams, into a ring that wraps, next to other layers' runs.
    @Test func tapKeepsTheMeanOfTheStreams() throws {
        let context = try MetalContext(), kernels = try DeepSeekKernels(context: context)
        var random = SplitMix64(seed: 3)
        let width = 96, rows = 5, capacity = 7, slotWidth = 3 * width, first = 4, layer = 1
        let stream = (0..<rows * 4 * width).map { _ in Float(Int(random.next() % 20_001) - 10_000) / 1_000 }
        let input = context.device.makeBuffer(bytes: stream, length: stream.count * 4, options: .storageModeShared)!
        let ring = context.device.makeBuffer(length: capacity * slotWidth * 4, options: .storageModeShared)!
        let got = ring.contents().assumingMemoryBound(to: Float.self)
        for index in 0..<capacity * slotWidth { got[index] = 777 }
        let pass = try InklingPass(context.queue)
        kernels.threads(pass, "ds_mtp_tap",
                        [.buffer(input), .buffer(ring, layer * width * 4), .u32(width), .u32(4), .u32(slotWidth),
                         .u32(first), .u32(capacity)], grid: (width, rows, 1))
        pass.endEncoding()
        pass.commandBuffer.commit()
        pass.commandBuffer.waitUntilCompleted()
        try checkCommandBufferError(pass.commandBuffer)

        var expected = [Double](repeating: 777, count: capacity * slotWidth)
        for row in 0..<rows {
            for column in 0..<width {
                expected[(first + row) % capacity * slotWidth + layer * width + column] =
                    (0..<4).reduce(0) { $0 + Double(stream[(row * 4 + $1) * width + column]) } / 4
            }
        }
        #expect(expected.indices.allSatisfy { abs(Double(got[$0]) - expected[$0]) < 1e-5 })
    }

    /// The same drafts whether the tokens before came as a block or one by
    /// one, whether the drafter saw them at once or as they came, and whether
    /// its layers are resident or read each time.
    @Test func draftsDependOnTheSequenceOnly() async throws {
        let toy = try await Toy()
        let steps = try toy.runner(), streamed = try toy.runner(residentLayers: false)
        #expect(streamed.mtpHead!.allocatedBytes < steps.mtpHead!.allocatedBytes)
        var different: Set<[Int32]> = []
        for position in 0..<58 {
            if [1, 5, 8, 9, 23, 24, 40, 57].contains(position) {
                let whole = try toy.runner()
                try await toy.read(whole, 0..<position)
                let expected = try await toy.draft(whole, position)
                #expect(expected.tokens.count == 5 && expected.confidence.count == 5)
                for runner in [steps, streamed] {
                    // Asking twice changes nothing.
                    for _ in 0..<2 {
                        let got = try await toy.draft(runner, position)
                        #expect(got.tokens == expected.tokens && got.confidence == expected.confidence, "\(position)")
                    }
                }
                different.insert(expected.tokens)
            }
            _ = try await toy.step(steps, position)
            _ = try await toy.step(streamed, position)
        }
        #expect(different.count > 4)
        // Nothing is known of what comes before the first token.
        steps.reset()
        #expect(try await toy.draft(steps, 0).tokens.isEmpty)
    }

    /// Checked rows that are dropped, a return to a checkpoint, and another
    /// sequence in between leave no trace in later drafts.
    @Test func draftsForgetWhatWasDropped() async throws {
        let toy = try await Toy(), tokens = DeepSeekToySynthetic.tokens
        let clean = try toy.runner(), runner = try toy.runner()
        try await toy.read(clean, 0..<30)
        let expected = try await toy.draft(clean, 30)

        try await toy.read(runner, 0..<22)
        let rows = toy.context.device.makeBuffer(length: 8 * 128, options: .storageModeShared)!
        for kept in [0, 3] {
            let position = runner.state.position
            let block = Array(tokens[position..<position + kept]) + [Int32](repeating: 9, count: 8 - kept)
            _ = try await runner.verifySpeculativeBlockLogits(tokens: block, startPosition: position, rowLogits: rows)
            #expect(try await runner.proposeMTP(history: [], maxTokens: 6, startPosition: position + 8).isEmpty)
            try await runner.commitSpeculativePrefix(kept)
            _ = try await toy.draft(runner, runner.state.position)
        }
        #expect(runner.state.position == 25)
        let checkpoint = try runner.capturePrefixCheckpoint()
        for wrong in 0..<4 { try await runner.produce(token: 9, position: 25 + wrong, into: toy.logits) }
        runner.setSpeculativeBoundaryToken(9)
        _ = try await runner.proposeMTP(history: [], maxTokens: 6, startPosition: 29)
        try runner.rewind(to: checkpoint)
        for position in 25..<30 { _ = try await toy.step(runner, position) }
        let got = try await toy.draft(runner, 30)
        #expect(got.tokens == expected.tokens && got.confidence == expected.confidence)

        // A restored sequence starts without the drafter's window.
        let whole = try runner.captureState()
        try runner.restoreState(whole)
        #expect(try await toy.draft(runner, 30).tokens.isEmpty)
        for position in 30..<38 {
            _ = try await toy.step(runner, position)
            _ = try await toy.step(clean, position)
        }
        #expect(try await toy.draft(runner, 38).tokens == (try await toy.draft(clean, 38)).tokens)
    }

    @Test func stopsAtTheFirstDraftItDoubts() async throws {
        let toy = try await Toy(), runner = try toy.runner()
        try await toy.read(runner, 0..<20)
        let all = try await toy.draft(runner, 20)
        #expect(all.confidence.allSatisfy { $0 > 0 && $0 < 1 })
        for threshold in all.confidence + [1] {
            runner.mtpHead!.leastConfidence = threshold.nextUp
            let sure = all.confidence.prefix { $0 > threshold }.count
            let got = try await toy.draft(runner, 20)
            #expect(got.tokens == Array(all.tokens.prefix(sure)))
            #expect(got.confidence == Array(all.confidence.prefix(sure + 1)))
        }
        runner.mtpHead!.leastConfidence = 0
        for maxTokens in 1...6 {
            #expect(try await toy.draft(runner, 20, maxTokens: maxTokens).tokens == Array(all.tokens.prefix(maxTokens - 1)))
        }
        // The release's threshold.
        #expect(try toy.runner(confidence: nil).mtpHead == nil)
        let fresh = try toy.runner(confidence: nil)
        try fresh.loadMTPHead(url: toy.head)
        #expect(fresh.mtpHead?.leastConfidence == 0.7)
    }

    /// Whole replies, greedy and sampled: the same tokens with the drafter as
    /// without, when it drafts on every token and when it may be paused.
    @Test(arguments: [Float(0), 0.8], [Float(1), 1.2])
    func repliesAreTheSameWithTheDrafter(temperature: Float, penalty: Float) async throws {
        let toy = try await Toy(), tokenizer = try await GFTokenizer.load()
        func reply(_ prompt: [Int32], _ runner: DeepSeekForwardRunner, _ mode: SpeculativeDecodeMode) async throws -> RawDecodeResult {
            try await runRawCompletion(
                producer: runner, tokenizer: tokenizer, promptIds: prompt,
                config: GenerationConfig(maxNewTokens: 60, temperature: temperature, repetitionPenalty: penalty, seed: 7,
                                         speculative: .init(mode: mode, draftTokens: 4), ignoreEOS: true),
                context: toy.context, scratch: try RawCompletionScratch(context: toy.context, vocab: 64),
                prefillConfig: .off, draftProducer: mode == .off ? nil : PromptLookupDraftTokenProducer()) { _ in }
        }
        // Nothing to look up, and a run that repeats.
        let prompts: [[Int32]] = [Array(DeepSeekToySynthetic.tokens[..<20]),
                                  Array(repeating: [11, 12, 13, 14, 15, 16, 17], count: 4).flatMap { $0 }]
        for prompt in prompts {
            let plain = try await reply(prompt, toy.runner(confidence: nil), .off)
            for mode in [SpeculativeDecodeMode.greedy, .auto] {
                let runner = try toy.runner(residentLayers: mode == .auto)
                for _ in 0..<2 {
                    let drafted = try await reply(prompt, runner, mode)
                    #expect(drafted.kvBackedTokenIDs == plain.kvBackedTokenIDs)
                    #expect(drafted.uncommittedBoundaryTokenIDs == plain.uncommittedBoundaryTokenIDs)
                    if mode == .greedy {
                        #expect(drafted.speculative.rounds > 0 && drafted.speculative.rejectedTokens > 0)
                    }
                }
                #expect(runner.mtpPolicyMemory != nil)
            }
        }
    }

    @Test func aCancelledDraftLeavesEverythingAsItWas() async throws {
        let toy = try await Toy(), clean = try toy.runner(), runner = try toy.runner()
        try await toy.read(clean, 0..<20)
        try await toy.read(runner, 0..<20)
        let task = Task {
            while !Task.isCancelled { await Task.yield() }
            return try await toy.draft(runner, 20).tokens
        }
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(runner.continuationPosition == 20)
        #expect(try await toy.draft(runner, 20).tokens == (try await toy.draft(clean, 20)).tokens)
        #expect(try await toy.step(runner, 20) == (try await toy.step(clean, 20)))
    }

    /// A head that is missing or damaged is not used, and the model goes on
    /// without one.
    @Test func aBadHeadIsRefused() async throws {
        let toy = try await Toy()
        let bare = try toy.runner(confidence: nil)
        #expect(bare.prepareMTPDrafting() && bare.mtpHead == nil && !bare.draftsByConfidence)
        bare.setSpeculativeBoundaryToken(3)
        #expect(try await bare.proposeMTP(history: [], maxTokens: 6, startPosition: 0).isEmpty)
        bare.mtpPolicyMemory = MTPBlockPolicy(mode: .auto, maximumBlock: 6).memory
        #expect(bare.mtpPolicyMemory == nil)

        let whole = try Data(contentsOf: toy.head)
        func with(_ old: String, _ new: String) -> Data {
            #expect(old.utf8.count == new.utf8.count)
            var data = whole
            data.replaceSubrange(data.range(of: Data(old.utf8))!, with: Data(new.utf8))
            return data
        }
        let beside = toy.directory.deletingPathExtension().appendingPathExtension("mtp")
        try FileManager.default.createDirectory(at: beside, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: beside) }
        let file = beside.appendingPathComponent("head.safetensors")
        for data in [Data(), Data(whole.prefix(1_000)), Data(whole.dropLast(20_000)),
                     with("tuff-deepseek-dspark", "tuff-deepseek-dsparx"), with(#""block_size": "5""#, #""block_size": "4""#),
                     with(#""target_layer_ids": "5,6,7""#, #""target_layer_ids": "4,5,6""#),
                     with("mtp.1.attn.wkv.weight", "mtp.1.attn.wkw.weight")] {
            try data.write(to: file)
            #expect(throws: DeepSeekMTPHead.LoadError.self) { try bare.loadMTPHead(url: file) }
            let runner = try toy.runner(confidence: nil)
            #expect(runner.prepareMTPDrafting() && runner.mtpHead == nil && !runner.draftsByConfidence)
        }
        try whole.write(to: file)
        let runner = try toy.runner(confidence: nil)
        #expect(runner.prepareMTPDrafting() && runner.mtpHead != nil && runner.draftsByConfidence)
    }
}
