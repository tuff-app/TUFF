import Testing
import Foundation
import Metal
@testable import TUFFEngine

/// Qwen hybrids carry Gated-DeltaNet state that a KV rewind does not undo.
/// Verification checkpoints it; a partial accept restores the checkpoint and
/// replays the accepted tokens. Afterwards the runner must continue exactly as
/// if it had decoded the accepted tokens one at a time.
@Suite(.serialized) struct QwenSpeculativeRollbackTests {

    private func makeRunner(dense: Bool, residency: DenseResidencyPolicy = .resident) throws -> (URL, MetalContext, RealForwardRunner) {
        let directory = try QwenToySynthetic.write(dense: dense)
        let context = try MetalContext()
        let model = try Model.load(directoryURL: directory, device: context.device,
            expecting: .qwen36Toy(dense: dense), denseResidency: residency).withSlotCache()
        let runner = try RealForwardRunner(model: model, context: context, maxContext: 64)
        return (directory, context, runner)
    }

    /// Greedy tokens after feeding `tokens` one at a time from position 0.
    private func scalarTargets(_ runner: RealForwardRunner, _ tokens: [Int32],
                               _ output: MTLBuffer) async throws -> [Int32] {
        runner.reset()
        var targets: [Int32] = []
        for (position, token) in tokens.enumerated() {
            try await runner.produce(token: token, position: position, into: output)
            targets.append(Int32(bitPattern: runner.lastGreedyToken))
        }
        return targets
    }

    @Test(arguments: [false, true]) func verifierIsAvailableForHybridModels(dense: Bool) throws {
        let (directory, _, runner) = try makeRunner(dense: dense)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(runner.supportsSpeculativeVerification)
    }

    /// `streamed` runs a dense model that reads all but one layer as it goes.
    @Test(arguments: [0, 1, 2, 4], [false, true])
    func partialAcceptContinuesLikeScalarDecode(accepted: Int, streamed: Bool) async throws {
        let (directory, context, runner) = try makeRunner(dense: streamed,
            residency: streamed ? .bounded(residentLayers: [1]) : .resident)
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try #require(context.device.makeBuffer(length: 1024 * 2,
                                                            options: .storageModeShared))
        let prompt: [Int32] = [7, 3, 12]
        let candidates: [Int32] = [9, 11, 13, 17]
        let continuation: [Int32] = [21, 5, 8, 30, 2]

        // Scalar: the prompt, the accepted candidates, then the continuation.
        let scalarBlock = try await scalarTargets(
            runner, prompt + candidates, output).suffix(candidates.count + 1)
        let expected = try await scalarTargets(
            runner, prompt + candidates.prefix(accepted) + continuation, output)
            .suffix(continuation.count)

        runner.reset()
        for (position, token) in prompt.enumerated() {
            try await runner.produce(token: token, position: position, into: output)
        }
        let result = try await runner.verifySpeculativeBlock(
            tokens: candidates, startPosition: prompt.count, into: output)
        #expect(result.targetTokenIDs == Array(scalarBlock))
        try await runner.commitSpeculativePrefix(accepted)
        #expect(runner.continuationPosition == prompt.count + accepted)

        var actual: [Int32] = []
        for (offset, token) in continuation.enumerated() {
            try await runner.produce(token: token, position: prompt.count + accepted + offset,
                                     into: output)
            actual.append(Int32(bitPattern: runner.lastGreedyToken))
        }
        #expect(actual == Array(expected))
    }

    /// A request cancelled after showing accepted tokens still commits them:
    /// the replay must not stop at a cancellation check and reset the chat.
    @Test func cancelledCommitKeepsTheAcceptedPrefix() async throws {
        let (directory, context, runner) = try makeRunner(dense: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try #require(context.device.makeBuffer(length: 1024 * 2,
                                                            options: .storageModeShared))
        let expected = try await scalarTargets(runner, [7, 3, 9, 11, 21], output)
        runner.reset()
        try await runner.produce(token: 7, position: 0, into: output)
        try await runner.produce(token: 3, position: 1, into: output)
        _ = try await runner.verifySpeculativeBlock(tokens: [9, 11, 13, 17], startPosition: 2,
                                                    into: output)
        let commit = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await runner.commitSpeculativePrefix(2)
        }
        try await commit.value
        #expect(runner.continuationPosition == 4)
        try await runner.produce(token: 21, position: 4, into: output)
        #expect(Int32(bitPattern: runner.lastGreedyToken) == expected[4])
    }

    /// Two blocks in a row reuse the checkpoint storage.
    @Test func consecutiveBlocksReuseTheCheckpoint() async throws {
        let (directory, context, runner) = try makeRunner(dense: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try #require(context.device.makeBuffer(length: 1024 * 2,
                                                            options: .storageModeShared))
        let expected = try await scalarTargets(runner, [7, 9, 11, 4, 6], output)
        runner.reset()
        try await runner.produce(token: 7, position: 0, into: output)
        _ = try await runner.verifySpeculativeBlock(tokens: [9, 11, 40], startPosition: 1,
                                                    into: output)
        try await runner.commitSpeculativePrefix(2)
        _ = try await runner.verifySpeculativeBlock(tokens: [4, 50], startPosition: 3,
                                                    into: output)
        try await runner.commitSpeculativePrefix(1)
        try await runner.produce(token: 6, position: 4, into: output)
        #expect(Int32(bitPattern: runner.lastGreedyToken) == expected[4])
    }
}
