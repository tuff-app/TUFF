import Foundation
import Metal
import Testing

@testable import TUFFEngine

/// Speculation for sampled requests replays the sampler over each verified
/// row, so for a fixed seed it must emit exactly the tokens plain sampled
/// decode emits, whatever the drafts were.
extension RawCompletionLoopTests {
    /// A target whose logits after a token depend on that token and its
    /// position, with a few plausible next tokens, so sampling at
    /// temperature 1 takes different paths and a wrong draft changes every
    /// later row. Verification writes each row exactly as `produce` would.
    class ScriptedSampledTarget: SpeculativeVerificationRunner, ContinuableLogitProducer,
        @unchecked Sendable
    {
        let vocabSize: Int
        private(set) var cursor = 0
        var continuationPosition: Int { cursor }
        private(set) var verifyCalls = 0
        private(set) var commitCounts: [Int] = []
        private var activeStart: Int?
        private var activeCount = 0
        /// Tokens fed at each position, so a test can check the KV.
        private(set) var fed: [Int: Int32] = [:]

        init(vocabSize: Int) { self.vocabSize = vocabSize }

        func reset() {
            cursor = 0
            activeStart = nil
            activeCount = 0
            commitCounts.removeAll()
            fed.removeAll()
        }

        func prepareForContinuation(expectedPosition: Int) throws {
            guard cursor == expectedPosition else {
                throw PrefillError.prefillCursorMismatch("scripted sampled cursor mismatch")
            }
        }

        /// Ordinary text tokens, away from control and stop tokens.
        static func candidates(token: Int32, position: Int) -> [Int32] {
            var state = UInt64(bitPattern: Int64(token)) &* 0x9E37_79B9_7F4A_7C15
                &+ UInt64(position) &* 0xBF58_476D_1CE4_E5B9
            return (0..<5).map { _ in
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                // A small pool, so tokens repeat and a penalty has work.
                return Int32(1_000 + Int((state >> 33) % 40) * 17)
            }
        }

        func write(token: Int32, position: Int, into logits: MTLBuffer, offset: Int = 0) {
            let pointer = (logits.contents() + offset).bindMemory(to: Float16.self,
                                                                  capacity: vocabSize)
            for index in 0..<vocabSize { pointer[index] = -20 }
            for (rank, candidate) in Self.candidates(token: token, position: position).enumerated() {
                pointer[Int(candidate)] = Float16(2.5 - 0.5 * Float(rank))
            }
        }

        func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
            guard cursor == position else {
                throw PrefillError.prefillCursorMismatch("scripted sampled produce cursor mismatch")
            }
            write(token: token, position: position, into: logits)
            fed[position] = token
            cursor += 1
        }

        func verifySpeculativeBlock(tokens: [Int32], startPosition: Int,
                                    into logits: MTLBuffer) async throws
            -> SpeculativeVerificationResult {
            throw PrefillError.chunkedUnsupported("scripted sampled target has no greedy head")
        }

        var supportsSampledSpeculativeVerification: Bool { true }

        func verifySpeculativeBlockLogits(tokens: [Int32], startPosition: Int,
                                          rowLogits: MTLBuffer) async throws
            -> SpeculativeVerificationMetrics {
            guard cursor == startPosition, activeStart == nil else {
                throw PrefillError.prefillCursorMismatch("scripted sampled verify cursor mismatch")
            }
            verifyCalls += 1
            for (row, token) in tokens.enumerated() {
                write(token: token, position: startPosition + row, into: rowLogits,
                      offset: row * vocabSize * MemoryLayout<Float16>.stride)
                fed[startPosition + row] = token
            }
            activeStart = startPosition
            activeCount = tokens.count
            cursor = startPosition + tokens.count
            return SpeculativeVerificationMetrics(wallNanos: 1, targetCommandBuffers: 1)
        }

        func commitSpeculativePrefix(_ count: Int) throws {
            guard let activeStart, (0...activeCount).contains(count) else {
                throw SpeculativeDecodingError.noActiveTransaction
            }
            cursor = activeStart + count
            for position in cursor..<(activeStart + activeCount) { fed[position] = nil }
            commitCounts.append(count)
            self.activeStart = nil
            activeCount = 0
        }
    }

    /// The same target with an MTP head that drafts a reference reply with
    /// every third draft wrong, so rounds accept some drafts and correct.
    final class ScriptedSampledMTPTarget: ScriptedSampledTarget, MTPDraftingRunner,
        @unchecked Sendable {
        var reference: [Int32] = []
        var promptCount = 0
        private var pending: Int32 = 0
        private var proposals = 0
        var mtpPolicyMemory: MTPBlockPolicy.Memory?

        func prepareMTPDrafting() -> Bool { true }
        func resetMTPDrafting() { proposals = 0 }
        func setSpeculativeBoundaryToken(_ token: Int32) { pending = token }
        var pendingSpeculativeToken: Int32? { pending }

        func proposeMTP(history: [Int32], maxTokens: Int, startPosition: Int) async throws
            -> DraftProposal {
            proposals += 1
            let next = history.count - promptCount + 1
            let drafts = (0..<max(0, maxTokens - 1)).map { offset -> Int32 in
                let index = next + offset
                let right = reference.indices.contains(index) ? reference[index] : 1_000
                return (proposals + offset) % 3 == 0 ? 1_001 : right
            }
            return DraftProposal(tokenIDs: [pending] + drafts)
        }
    }

    /// Lookup-style drafts (not deferring the boundary): the reference reply
    /// from the current point, with every third proposal wrong at its start
    /// and others wrong partway.
    final class ReferenceDraftProducer: DraftTokenProducer, @unchecked Sendable {
        let reference: [Int32]
        let promptCount: Int
        private var calls = 0

        init(reference: [Int32], promptCount: Int) {
            self.reference = reference
            self.promptCount = promptCount
        }

        func reset() { calls = 0 }

        func propose(history: [Int32], maxTokens: Int, startPosition: Int) async throws
            -> DraftProposal {
            calls += 1
            let start = history.count - promptCount
            var drafts = Array(reference.dropFirst(start).prefix(maxTokens))
            if calls % 3 == 0, !drafts.isEmpty { drafts[0] = 1_001 }
            if calls % 3 == 1, drafts.count > 2 { drafts[2] = 1_001 }
            return DraftProposal(tokenIDs: drafts)
        }
    }

    private func sampledRun(producer: ScriptedSampledTarget, tokenizer: GFTokenizer,
                            prompt: [Int32], config: GenerationConfig,
                            draftProducer: (any DraftTokenProducer)?) async throws -> RawDecodeResult {
        let context = try MetalContext()
        return try await runRawCompletion(
            producer: producer, tokenizer: tokenizer, promptIds: prompt,
            config: config, context: context,
            scratch: try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize),
            prefillConfig: .off, draftProducer: draftProducer) { _ in }
    }

    private func sampledConfig(penalty: Float, mode: SpeculativeDecodeMode) -> GenerationConfig {
        GenerationConfig(maxNewTokens: 48, temperature: 1.0, topK: 64, topP: 0.95,
                         repetitionPenalty: penalty, seed: 20_261_206,
                         speculative: SpeculativeDecodeConfig(mode: mode, draftTokens: 4))
    }

    @Test(arguments: [Float(1.0), Float(1.3)])
    func sampledLookupSpeculationEmitsPlainDecodeTokens(penalty: Float) async throws {
        let tokenizer = try await GFTokenizer.load()
        let prompt = tokenizer.encode("go", addBOS: true)
        let plain = try await sampledRun(
            producer: ScriptedSampledTarget(vocabSize: tokenizer.vocabSize),
            tokenizer: tokenizer, prompt: prompt,
            config: sampledConfig(penalty: penalty, mode: .off), draftProducer: nil)
        let reply = Array(plain.kvBackedTokenIDs.dropFirst(prompt.count)) + plain.uncommittedBoundaryTokenIDs
        #expect(plain.newTokens == 48)
        // The scripted logits leave several plausible tokens per step.
        #expect(Set(reply).count > 8)

        let target = ScriptedSampledTarget(vocabSize: tokenizer.vocabSize)
        let speculative = try await sampledRun(
            producer: target, tokenizer: tokenizer, prompt: prompt,
            config: sampledConfig(penalty: penalty, mode: .greedy),
            draftProducer: ReferenceDraftProducer(reference: reply, promptCount: prompt.count))

        #expect(speculative.kvBackedTokenIDs == plain.kvBackedTokenIDs)
        #expect(speculative.uncommittedBoundaryTokenIDs == plain.uncommittedBoundaryTokenIDs)
        #expect(speculative.newTokens == plain.newTokens)
        #expect(speculative.kvPosition == plain.kvPosition)
        #expect(speculative.speculative.verificationBlocks > 0)
        #expect(speculative.speculative.acceptedTokens > 0)
        #expect(speculative.speculative.correctionTokens > 0)
        #expect(speculative.speculative.fastBoundaryRejects > 0)
        // What the target holds is exactly the committed reply.
        for (position, token) in speculative.kvBackedTokenIDs.enumerated() {
            #expect(target.fed[position] == token)
        }
    }

    @Test(arguments: [Float(1.0), Float(1.3)])
    func sampledMTPSpeculationEmitsPlainDecodeTokens(penalty: Float) async throws {
        let tokenizer = try await GFTokenizer.load()
        let prompt = tokenizer.encode("go", addBOS: true)
        let plain = try await sampledRun(
            producer: ScriptedSampledTarget(vocabSize: tokenizer.vocabSize),
            tokenizer: tokenizer, prompt: prompt,
            config: sampledConfig(penalty: penalty, mode: .off), draftProducer: nil)
        let reply = Array(plain.kvBackedTokenIDs.dropFirst(prompt.count)) + plain.uncommittedBoundaryTokenIDs

        let target = ScriptedSampledMTPTarget(vocabSize: tokenizer.vocabSize)
        target.reference = reply
        target.promptCount = prompt.count
        let speculative = try await sampledRun(
            producer: target, tokenizer: tokenizer, prompt: prompt,
            config: sampledConfig(penalty: penalty, mode: .greedy),
            draftProducer: PromptLookupDraftTokenProducer())

        #expect(speculative.kvBackedTokenIDs == plain.kvBackedTokenIDs)
        #expect(speculative.uncommittedBoundaryTokenIDs == plain.uncommittedBoundaryTokenIDs)
        #expect(speculative.newTokens == plain.newTokens)
        #expect(speculative.kvPosition == plain.kvPosition)
        #expect(target.verifyCalls > 0)
        #expect(speculative.speculative.correctionTokens > 0)
        // Accepted beyond the pending token in some round.
        #expect(target.commitCounts.contains { $0 >= 2 })
        for (position, token) in speculative.kvBackedTokenIDs.enumerated() {
            #expect(target.fed[position] == token)
        }
    }

    /// A target that cannot verify sampled rows keeps plain decode.
    @Test func sampledRequestWithoutRowLogitsKeepsPlainDecode() async throws {
        let tokenizer = try await GFTokenizer.load()
        let prompt = tokenizer.encode("go", addBOS: true)
        let target = [oneTokenID("a", tokenizer: tokenizer), tokenizer.eosID]
        let context = try MetalContext()
        let producer = ScriptedSpeculativeTarget(vocabSize: tokenizer.vocabSize,
                                                 promptCount: prompt.count,
                                                 targetTokenIDs: target)
        let result = try await runRawCompletion(
            producer: producer, tokenizer: tokenizer, promptIds: prompt,
            config: GenerationConfig(maxNewTokens: 5, temperature: 0.7, seed: 7,
                                     speculative: SpeculativeDecodeConfig(mode: .auto, draftTokens: 4)),
            context: context,
            scratch: try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize),
            prefillConfig: .off, draftProducer: PromptLookupDraftTokenProducer()) { _ in }
        #expect(result.speculative.rounds == 0)
        #expect(result.speculative.adaptiveDisabled)
    }

    private func oneTokenID(_ text: String, tokenizer: GFTokenizer) -> Int32 {
        tokenizer.encode(text, addBOS: false).first!
    }
}
