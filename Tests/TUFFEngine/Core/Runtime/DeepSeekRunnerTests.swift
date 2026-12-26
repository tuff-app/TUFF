import Foundation
import Metal
import Testing
@testable import TUFFEngine
import TUFFTestSupport
import TUFFValidationSupport

@Suite(.serialized) struct DeepSeekRunnerTests {
    /// Writes the toy pack where `Scripts/deepseek_reference.py` can read it.
    @Test(.enabled(if: laneProvides("TUFF_DEEPSEEK_TOY_OUTPUT")))
    func writeToyForReference() throws {
        let output = URL(fileURLWithPath: ProcessInfo.processInfo.environment["TUFF_DEEPSEEK_TOY_OUTPUT"]!)
        try? FileManager.default.removeItem(at: output)
        try FileManager.default.moveItem(at: DeepSeekToySynthetic.write(), to: output)
    }

    private struct Reference: Decodable {
        let tokens: [Int32]
        let positions: [Int]
        let logits: [[Float]]
    }

    /// What the publisher's code answers for the toy pack, from
    /// `Scripts/deepseek_reference.py --toy`.
    private static func reference() throws -> Reference {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/deepseek_toy_reference.json")
        let reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: url))
        #expect(reference.tokens == DeepSeekToySynthetic.tokens)
        return reference
    }

    private final class Toy: @unchecked Sendable {
        let directory: URL
        let context: MetalContext
        let model: Model
        let logits: MTLBuffer

        init(denseResidency: DenseResidencyPolicy = .resident, expertSlots: Int = 16) throws {
            directory = try DeepSeekToySynthetic.write()
            context = try MetalContext()
            model = try Model.load(directoryURL: directory, device: context.device,
                                   expecting: DeepSeekToySynthetic.config, streamingMode: .pread(slotCount: expertSlots),
                                   denseResidency: denseResidency)
            logits = context.device.makeBuffer(length: 128, options: .storageModeShared)!
        }
        deinit { try? FileManager.default.removeItem(at: directory) }

        /// Blocks of more than 8 rows are long ones, with rings of their own.
        func runner(batched: Bool = true, pool: Bool = true, block: Int = 32,
                    maxTileRows: Int = DeepSeekScratch.maxTileRows, shortBlockRows: Int = 8) throws -> DeepSeekForwardRunner {
            try DeepSeekForwardRunner(
                model: model, context: context, maxContext: 128,
                runtimeConfiguration: RuntimeConfiguration(prefillChunkTokens: block, forceLogitsHead: true),
                tokenMap: DeepSeekToySynthetic.tokenMap, batchedProducts: batched, expertPool: pool,
                maxTileRows: maxTileRows, shortBlockRows: shortBlockRows)
        }

        func read(_ runner: DeepSeekForwardRunner, _ range: Range<Int>) async throws -> [Float] {
            _ = try await runner.prefillChunked(
                tokens: DeepSeekToySynthetic.tokens[range], startPosition: range.lowerBound, outputMode: .logits,
                config: RuntimeConfiguration().prefillConfig, into: logits, onProgress: { _ in })
            return Fp16Buffer.read(logits, count: 64)
        }

        func step(_ runner: DeepSeekForwardRunner, _ position: Int) async throws -> [Float] {
            try await runner.produce(token: DeepSeekToySynthetic.tokens[position], position: position, into: logits)
            return Fp16Buffer.read(logits, count: 64)
        }
    }

    private static func difference(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).map { abs($0 - $1) }.max()!
    }

    @Test(arguments: [true, false]) func decodesLikeThePublisher(pool: Bool) async throws {
        let reference = try Self.reference(), toy = try Toy()
        let runner = try toy.runner(pool: pool)
        #expect(runner.usesExpertPool == pool)
        for position in reference.tokens.indices {
            let logits = try await toy.step(runner, position)
            if let index = reference.positions.firstIndex(of: position) {
                let difference = Self.difference(logits, reference.logits[index])
                #expect(difference < 0.1, "position \(position)")
            }
        }
    }

    /// A block read by the per-row kernels is the arithmetic of decode, so the
    /// logits are the same bits however the sequence is cut up or tiled.
    @Test func perRowBlocksAreExactlyDecode() async throws {
        let toy = try Toy()
        let decode = try toy.runner(), blocks = try toy.runner(batched: false)
        let tiled = try toy.runner(batched: false, block: 64, maxTileRows: 8)
        let oneRing = try toy.runner(batched: false, shortBlockRows: 128)
        #expect(blocks.state.ringCapacity == 16 && oneRing.state.ringCapacity == 128)
        var expected: [[Float]] = []
        for position in 0..<60 { expected.append(try await toy.step(decode, position)) }
        for cuts in [[0, 1, 4, 11, 32, 59, 60], [0, 32, 60], [0, 15, 16, 47, 60]] {
            for runner in [blocks, oneRing] {
                runner.reset()
                for (start, end) in zip(cuts, cuts.dropFirst()) {
                    #expect(try await toy.read(runner, start..<end) == expected[end - 1], "\(start)..<\(end)")
                }
            }
        }
        #expect(try await toy.read(tiled, 0..<60) == expected[59])
    }

    /// Tiling attention, Engram and experts on the batched path matches
    /// untiled execution closely (different tile widths pick different MPP
    /// matmul tiles, so tolerance matches the publisher check) and keeps
    /// subsequent decode steps aligned.
    @Test func tiledBatchedBlockMatchesUntiled() async throws {
        let toy = try Toy()
        let untiled = try toy.runner(batched: true, block: 64, maxTileRows: 256)
        let tiled = try toy.runner(batched: true, block: 64, maxTileRows: 8)
        let untiledLogits = try await toy.read(untiled, 0..<59)
        let tiledLogits = try await toy.read(tiled, 0..<59)
        #expect(Self.difference(tiledLogits, untiledLogits) < 0.05)
        let untiledNext = try await toy.step(untiled, 59)
        let tiledNext = try await toy.step(tiled, 59)
        #expect(Self.difference(tiledNext, untiledNext) < 0.05)
    }

    /// Frequency-aware eviction keeps repeatedly demanded experts resident
    /// instead of thrashing them out behind one-off visits.
    /// All layers share the pool, so one layer's 12 experts do not limit it.
    @Test func expertPoolHoldsMoreThanOneLayersExperts() throws {
        let toy = try Toy(expertSlots: 32)
        #expect(try toy.runner().sharedExpertBuffers == 32)
    }

    @Test func expertPoolRetainsFrequentlyDemandedExperts() throws {
        let toy = try Toy()
        // Capacity 3: enough for one hot pair plus one cold churn slot.
        let pool = try DeepSeekExpertPool(model: toy.model, device: toy.context.device, capacity: 3)
        // Heat up experts (0, 0) and (0, 1).
        for _ in 0..<4 { _ = try Self.read(pool, layer: 0, experts: [0, 1], anyOrder: true) }
        let readsAfterWarmup = pool.readMetrics.demandReads
        // Stream cold experts across other layers; hot pair must survive.
        for layer in 1..<DeepSeekToySynthetic.config.numLayers {
            _ = try Self.read(pool, layer: layer, experts: [2], anyOrder: true)
        }
        let readsBeforeRecheck = pool.readMetrics.demandReads
        _ = try Self.read(pool, layer: 0, experts: [0, 1], anyOrder: true)
        #expect(readsAfterWarmup == 2)
        #expect(pool.readMetrics.demandReads == readsBeforeRecheck)
    }

    /// Reads a layer's experts to the end and returns the first byte of each,
    /// in the order they were handed out.
    private static func read(_ pool: DeepSeekExpertPool, layer: Int, experts: [Int], anyOrder: Bool) throws -> [Int: [UInt8]] {
        let stream = try pool.start(layer: layer, experts: experts, anyOrder: anyOrder)
        var bytes: [Int: [UInt8]] = [:], order: [Int] = []
        while order.count < experts.count {
            let ready = try pool.next(stream, limit: 2, anyOrder: anyOrder)
            for (index, buffer) in ready {
                order.append(index)
                bytes[experts[index]] = Array(UnsafeRawBufferPointer(start: buffer.contents(), count: 64))
            }
            pool.release(stream, ready.map(\.index))
        }
        pool.finish(stream)
        #expect(order.sorted() == Array(experts.indices))
        if !anyOrder { #expect(order == Array(experts.indices)) }
        return bytes
    }

    /// Whatever was guessed for a layer, and however few buffers there are,
    /// it gets the experts it asks for, in order where that matters.
    @Test(arguments: [2, 3, 5, 12], [true, false])
    func guessedStreamsHandOutWhatIsWanted(capacity: Int, anyOrder: Bool) throws {
        let toy = try Toy()
        let pool = try DeepSeekExpertPool(model: toy.model, device: toy.context.device, capacity: capacity)
        let stride = toy.model.packedExpertsLayout.layers[1].experts
        let file = try Data(contentsOf: toy.directory.appendingPathComponent("packed_experts/layer_01.bin"))
        for guess in [[], [0, 1, 2], [11, 10, 9, 8, 7], Array(0..<12), [5, 3]] {
            for wanted in [Array(0..<12), [1, 4, 9, 11], [7]] {
                let before = try pool.start(layer: 0, experts: [0], anyOrder: anyOrder)
                try pool.expect(layer: 1, experts: guess)
                _ = try pool.next(before, limit: 1, anyOrder: anyOrder)
                pool.finish(before)
                let read = try Self.read(pool, layer: 1, experts: wanted, anyOrder: anyOrder)
                for expert in wanted {
                    let start = Int(stride[expert].offset)
                    #expect(read[expert] == Array(file[start..<start + 64]), "\(expert) of \(wanted) after \(guess)")
                }
            }
        }
        // A guess nobody takes up, and another number of buffers.
        try pool.expect(layer: 2, experts: Array(0..<12))
        pool.finishAll()
        try pool.resize(to: capacity + 3)
        #expect(pool.capacity == capacity + 3)
        _ = try Self.read(pool, layer: 2, experts: Array(0..<12), anyOrder: anyOrder)
        try pool.resize(to: 1)
        _ = try Self.read(pool, layer: 1, experts: Array(0..<12), anyOrder: anyOrder)
    }

    /// Layers read ahead into shared buffers give the bits resident ones do,
    /// from one token or block to the next and after a cancelled block.
    @Test(arguments: [[], [0, 2], Array(1..<DeepSeekToySynthetic.config.numLayers)], [true, false])
    func streamedLayersGiveTheSameBits(resident: [Int], pool: Bool) async throws {
        func logits(_ policy: DenseResidencyPolicy) async throws -> [[Float]] {
            let toy = try Toy(denseResidency: policy)
            #expect(toy.model.stagesDenseLayers == (policy != .resident))
            let runner = try toy.runner(pool: pool)
            var all = [try await toy.read(runner, 0..<20)]
            for position in 20..<24 { all.append(try await toy.step(runner, position)) }
            let task = Task { _ = try await toy.read(runner, 24..<50) }
            runner.afterLayer = { layer, _ in if layer == 3 { task.cancel() } }
            _ = try? await task.value
            runner.afterLayer = nil
            all.append(try await toy.read(runner, 24..<50))
            for position in 50..<54 { all.append(try await toy.step(runner, position)) }
            return all
        }
        let streamed = try await logits(.bounded(residentLayers: Set(resident)))
        #expect(streamed == (try await logits(.resident)))
    }

    @Test(arguments: [32, 128]) func batchedBlocksMatchThePublisher(block: Int) async throws {
        let reference = try Self.reference(), toy = try Toy()
        let runner = try toy.runner(block: block)
        for (index, position) in reference.positions.enumerated() {
            runner.reset()
            let logits = try await toy.read(runner, 0..<position + 1)
            #expect(Self.difference(logits, reference.logits[index]) < 0.1, "position \(position)")
        }
    }

    @Test func restoresAndRewindsExactly() async throws {
        let toy = try Toy()
        let runner = try toy.runner()
        _ = try await toy.read(runner, 0..<25)
        let checkpoint = try runner.capturePrefixCheckpoint()
        _ = try await toy.read(runner, 25..<45)
        let whole = try runner.captureState()
        let next = try await toy.step(runner, 45)

        // Another sequence takes the runner, then the first one comes back.
        runner.reset()
        _ = try await toy.read(runner, 0..<3)
        try runner.restoreState(whole)
        #expect(runner.continuationPosition == 45)
        #expect(try await toy.step(runner, 45) == next)

        try runner.rewind(to: checkpoint)
        #expect(runner.continuationPosition == 25)
        _ = try await toy.read(runner, 25..<45)
        #expect(try await toy.step(runner, 45) == next)
    }

    /// A block stopped part way leaves the sequence where the block began.
    @Test(arguments: [true, false]) func aCancelledBlockCanBeReadAgain(pool: Bool) async throws {
        let toy = try Toy()
        let runner = try toy.runner(pool: pool)
        _ = try await toy.read(runner, 0..<20)
        let expected = try await toy.read(runner, 20..<50)

        runner.reset()
        _ = try await toy.read(runner, 0..<20)
        let task = Task { _ = try await toy.read(runner, 20..<50) }
        runner.afterLayer = { layer, _ in if layer == 5 { task.cancel() } }
        await #expect(throws: CancellationError.self) { try await task.value }
        runner.afterLayer = nil
        #expect(runner.continuationPosition == 20)
        #expect(try await toy.read(runner, 20..<50) == expected)
    }

    @Test func indexSelectionKeepsTheBestInOrder() {
        var generator = SplitMix64(seed: 5)
        for _ in 0..<50 {
            // Few distinct values, so ties are common.
            let scores = (0..<97).map { _ in Float(generator.next() % 12) }
            let reachable = Int(generator.next() % 98), limit = 1 + Int(generator.next() % 20)
            var chosen = [Int32](repeating: 7, count: limit)
            DeepSeekIndexSelection.top(scores: scores, reachable: reachable, limit: limit, into: &chosen)
            let best = (0..<reachable).sorted { scores[$0] != scores[$1] ? scores[$0] > scores[$1] : $0 < $1 }
                .prefix(limit).sorted().map(Int32.init)
            #expect(chosen == best + Array(repeating: -1, count: limit - best.count))
        }
        // The newest block stays although it scores lowest.
        let kept = DeepSeekIndexSelection.blocks(scores: [9, 0, 1, 1, 5, 0, 0], reachable: 7, limit: 2, blockSize: 2)
        #expect(kept == [true, false, false, true])
        #expect(DeepSeekIndexSelection.blocks(scores: [9, 0], reachable: 2, limit: 1, blockSize: 2) == nil)
    }

    @Test func growingKeepsThePooledRows() throws {
        let context = try MetalContext()
        let state = try DeepSeekSequenceState(device: context.device, config: DeepSeekToySynthetic.config,
                                              maxContext: 5_000, shortBlockRows: 32)
        #expect(state.capacity == 2_048)
        state.advance([Int32](repeating: 1, count: 2_047))
        for (index, source) in state.sources.enumerated() {
            for buffer in [source.rows, source.keys] {
                let values = buffer.contents().assumingMemoryBound(to: Float16.self)
                for at in 0..<buffer.length / 2 { values[at] = Float16((at + index) % 1_000) }
            }
        }
        try state.ensureCapacity(through: 4_100, queue: context.queue)
        #expect(state.capacity == 5_000)
        for (index, source) in state.sources.enumerated() {
            for (buffer, width) in [(source.rows, state.headDim), (source.keys, state.keyDim)] {
                #expect(buffer.length == 5_000 / source.ratio * width * 2)
                let values = buffer.contents().assumingMemoryBound(to: Float16.self)
                #expect((0..<2_047 / source.ratio * width).allSatisfy { values[$0] == Float16(($0 + index) % 1_000) })
            }
        }
    }

    // MARK: Drafts

    /// Checks `tokens` in one pass and returns every row's logits.
    private static func check(_ runner: DeepSeekForwardRunner, _ toy: Toy, _ tokens: [Int32], at position: Int) async throws -> [[Float]] {
        let rows = toy.context.device.makeBuffer(length: tokens.count * 128, options: .storageModeShared)!
        _ = try await runner.verifySpeculativeBlockLogits(tokens: tokens, startPosition: position, rowLogits: rows)
        let all = Fp16Buffer.read(rows, count: tokens.count * 64)
        return (0..<tokens.count).map { Array(all[($0 * 64)..<(($0 + 1) * 64)]) }
    }

    /// Everything a later token can read, in the order of the sequence.
    private static func visible(_ state: DeepSeekSequenceState) -> [[UInt16]] {
        let position = state.position, ring = state.ringCapacity
        func rows(_ buffer: MTLBuffer, _ positions: Range<Int>, halves: Int, wrap: Int) -> [UInt16] {
            let values = buffer.contents().assumingMemoryBound(to: UInt16.self)
            return positions.flatMap { at in (0..<halves).map { values[(at % wrap) * halves + $0] } }
        }
        let window = max(0, position - DeepSeekToySynthetic.config.slidingWindow + 1)..<position
        var all = state.window.map { rows($0, window, halves: state.headDim, wrap: ring) }
        for source in state.sources {
            let pooled = position / source.ratio
            all.append(rows(source.rows, 0..<pooled, halves: state.headDim, wrap: .max))
            all.append(rows(source.keys, 0..<pooled, halves: state.keyDim, wrap: .max))
            if let pooling = source.pooling {
                let open = (pooled * source.ratio)..<position
                all.append(rows(pooling.values, open, halves: state.headDim * 2, wrap: ring))
                all.append(rows(pooling.scores, open, halves: state.headDim * 2, wrap: ring))
            }
        }
        return all
    }

    /// Every row of a checked block has the bits decode writes, wherever the
    /// block starts: before and across the end of the window, a pooled pair,
    /// the first use of the index and of its blocks, and repeated n-grams.
    @Test(arguments: [true, false], [DenseResidencyPolicy.resident, .bounded(residentLayers: [0, 2])])
    func checkedRowsAreExactlyDecode(pool: Bool, dense: DenseResidencyPolicy) async throws {
        let toy = try Toy(denseResidency: dense)
        let decode = try toy.runner(pool: pool), runner = try toy.runner(pool: pool)
        let tokens = DeepSeekToySynthetic.tokens
        var expected: [[Float]] = []
        for position in tokens.indices { expected.append(try await toy.step(decode, position)) }
        for position in tokens.indices {
            for count in [8, 3] where position + count <= tokens.count {
                let rows = try await Self.check(runner, toy, Array(tokens[position..<position + count]), at: position)
                for row in rows.indices { #expect(rows[row] == expected[position + row], "\(position) + \(row) of \(count)") }
                try await runner.commitSpeculativePrefix(0)
            }
            // Go on from what a block left behind.
            _ = try await Self.check(runner, toy, [tokens[position]], at: position)
            try await runner.commitSpeculativePrefix(1)
        }
    }

    /// Rejected drafts leave nothing behind, however many of a block stand.
    @Test func rejectedDraftsLeaveNoTrace() async throws {
        let toy = try Toy(), tokens = DeepSeekToySynthetic.tokens
        let clean = try toy.runner(), drafted = try toy.runner()
        var position = 0, kept = 0
        while position < 58 {
            let accepted = min(kept % 6, 58 - position)
            kept += 1
            let right = Array(tokens[position..<position + accepted])
            let wrong = (0..<(6 - accepted)).map { Int32((Int(tokens[position]) + 7 * $0 + 1) % 64) }
            let rows = try await Self.check(drafted, toy, right + wrong, at: position)
            #expect(throws: (any Error).self) { try drafted.captureState() }
            try await drafted.commitSpeculativePrefix(accepted)
            for row in 0..<accepted { #expect(rows[row] == (try await toy.step(clean, position + row))) }
            position += accepted
            #expect(drafted.state.position == position && drafted.state.tokens == clean.state.tokens)
            #expect(Self.visible(drafted.state) == Self.visible(clean.state), "after \(accepted) at \(position)")
        }
        let checkpoint = try drafted.captureState()
        #expect(try await toy.step(drafted, 58) == (try await toy.step(clean, 58)))
        try drafted.restoreState(checkpoint)
        #expect(Self.visible(drafted.state).count == Self.visible(clean.state).count)
        #expect(try await toy.step(drafted, 58) == Fp16Buffer.read(toy.logits, count: 64))
    }

    @Test func aCancelledCheckLeavesTheSequenceWhereItWas() async throws {
        let toy = try Toy(), tokens = DeepSeekToySynthetic.tokens
        let runner = try toy.runner()
        _ = try await toy.read(runner, 0..<20)
        let expected = try await Self.check(runner, toy, Array(tokens[20..<26]), at: 20)
        try await runner.commitSpeculativePrefix(0)
        let task = Task { _ = try await Self.check(runner, toy, Array(tokens[20..<26]), at: 20) }
        runner.afterLayer = { layer, _ in if layer == 5 { task.cancel() } }
        await #expect(throws: CancellationError.self) { try await task.value }
        runner.afterLayer = nil
        #expect(runner.continuationPosition == 20)
        #expect(try await Self.check(runner, toy, Array(tokens[20..<26]), at: 20) == expected)
    }

    /// The runner without its drafter, so a test can bring its own drafts.
    private final class Checker: SpeculativeVerificationRunner, ContinuableLogitProducer, @unchecked Sendable {
        let runner: DeepSeekForwardRunner
        init(_ runner: DeepSeekForwardRunner) { self.runner = runner }
        var continuationPosition: Int { runner.continuationPosition }
        var supportsSpeculativeVerification: Bool { runner.supportsSpeculativeVerification }
        var supportsSampledSpeculativeVerification: Bool { runner.supportsSampledSpeculativeVerification }
        var verifiesGreedyRequestsByLogits: Bool { runner.verifiesGreedyRequestsByLogits }
        func reset() { runner.reset() }
        func prepareForContinuation(expectedPosition: Int) throws {
            try runner.prepareForContinuation(expectedPosition: expectedPosition)
        }
        func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
            try await runner.produce(token: token, position: position, into: logits)
        }
        func verifySpeculativeBlock(tokens: [Int32], startPosition: Int, into logits: MTLBuffer) async throws
            -> SpeculativeVerificationResult {
            try await runner.verifySpeculativeBlock(tokens: tokens, startPosition: startPosition, into: logits)
        }
        func verifySpeculativeBlockLogits(tokens: [Int32], startPosition: Int, rowLogits: MTLBuffer) async throws
            -> SpeculativeVerificationMetrics {
            try await runner.verifySpeculativeBlockLogits(tokens: tokens, startPosition: startPosition, rowLogits: rowLogits)
        }
        func commitSpeculativePrefix(_ count: Int) async throws { try await runner.commitSpeculativePrefix(count) }
    }

    /// Drafts the right reply with every third block wrong from its first
    /// token and every other third from its third.
    private final class OftenWrong: DraftTokenProducer, @unchecked Sendable {
        let reference: [Int32], promptCount: Int
        private var calls = 0
        init(reference: [Int32], promptCount: Int) {
            self.reference = reference
            self.promptCount = promptCount
        }
        func reset() { calls = 0 }
        func propose(history: [Int32], maxTokens: Int, startPosition: Int) async throws -> DraftProposal {
            var drafts = Array(reference.dropFirst(history.count - promptCount).prefix(maxTokens))
            calls += 1
            let wrong = [1: 2, 0: 0][calls % 3] ?? drafts.count
            if wrong < drafts.count { drafts[wrong] = (drafts[wrong] + 1) % 64 }
            return DraftProposal(tokenIDs: drafts)
        }
    }

    /// Whole replies, greedy and sampled: the same tokens with drafts as
    /// without, whether prompt lookup makes them or something else that is
    /// often wrong.
    @Test(arguments: [Float(0), 0.8], [Float(1), 1.2])
    func repliesAreTheSameWithDrafts(temperature: Float, penalty: Float) async throws {
        let toy = try Toy(), tokenizer = try await GFTokenizer.load()
        let prompt = Array(repeating: [11, 12, 13, 14, 15, 16, 17] as [Int32], count: 4).flatMap { $0 }
        func reply(_ producer: any LogitProducer, _ mode: SpeculativeDecodeMode,
                   _ drafter: (any DraftTokenProducer)?) async throws -> RawDecodeResult {
            try await runRawCompletion(
                producer: producer, tokenizer: tokenizer, promptIds: prompt,
                config: GenerationConfig(maxNewTokens: 60, temperature: temperature, repetitionPenalty: penalty, seed: 7,
                                         speculative: .init(mode: mode, draftTokens: 4), ignoreEOS: true),
                context: toy.context, scratch: try RawCompletionScratch(context: toy.context, vocab: 64),
                prefillConfig: .off, draftProducer: drafter) { _ in }
        }
        let plain = try await reply(toy.runner(), .off, nil)
        let expected = plain.kvBackedTokenIDs
        let reference = Array(expected.dropFirst(prompt.count))
        #expect(Set(reference).count > 4)
        for mode in [SpeculativeDecodeMode.greedy, .auto] {
            let looked = try await reply(toy.runner(), mode, PromptLookupDraftTokenProducer())
            #expect(looked.kvBackedTokenIDs == expected)
            #expect(looked.uncommittedBoundaryTokenIDs == plain.uncommittedBoundaryTokenIDs)
        }
        let guessed = try await reply(
            Checker(toy.runner()), .greedy,
            OftenWrong(reference: reference, promptCount: prompt.count))
        #expect(guessed.kvBackedTokenIDs == expected)
        #expect(guessed.speculative.acceptedTokens > 0 && guessed.speculative.rejectedTokens > 0)
    }

    /// Releasing the previous layer's expert batches before guessing keeps
    /// multi-row verification read-ahead active even when the pool is full.
    @Test func checkedBlockReleasesPreviousLayerBeforeGuessing() async throws {
        let toy = try Toy(), tokens = DeepSeekToySynthetic.tokens
        let runner = try toy.runner(pool: true)
        _ = try await Self.check(runner, toy, Array(tokens[0..<8]), at: 0)
        try await runner.commitSpeculativePrefix(8)
        let stats = runner.lookaheadStats
        #expect(stats.readsIssued > 4, "expected read-ahead across multiple layers, got \(stats.readsIssued)")
    }
}
