import Foundation
import Metal
import Testing
@testable import TUFFEngine
import TUFFTestSupport

/// The runner on the released weights against the publisher's own code, run
/// on the CPU by `Scripts/deepseek_reference.py`. Needs the installed model:
/// set `TUFF_DEEPSEEK_OUTPUT` to its folder.
@Suite(.serialized) struct DeepSeekReferenceTests {
    private struct Reference: Decodable {
        let tokens: [Int32]
        let positions: [Int]
        let top_ids: [[Int]]
        let top_logits: [[Float]]
    }

    /// A prompt longer than the attention window, so pooled positions and the
    /// index that picks them take part, read as a block and then token by
    /// token.
    @Test(.enabled(if: laneProvides("TUFF_DEEPSEEK_OUTPUT")))
    func releasedWeightsAnswerLikeThePublisher() async throws {
        guard let path = ProcessInfo.processInfo.environment["TUFF_DEEPSEEK_OUTPUT"] else { return }
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/deepseek_reference.json")
        let reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: url))
        let context = try MetalContext()
        let model = try Model.load(directoryURL: URL(fileURLWithPath: path), device: context.device,
                                   expecting: .deepseekV41Flash)
        let runner = try DeepSeekForwardRunner(
            model: model, context: context, maxContext: 256,
            runtimeConfiguration: RuntimeConfiguration(prefillChunkTokens: 256, forceLogitsHead: true))
        let logits = try #require(context.device.makeBuffer(length: model.config.vocabSize * 2,
                                                            options: .storageModeShared))
        for (index, position) in reference.positions.enumerated() {
            if index == 0 {
                _ = try await runner.prefillChunked(
                    tokens: reference.tokens[...position], startPosition: 0, outputMode: .logits,
                    config: RuntimeConfiguration().prefillConfig, into: logits, onProgress: { _ in })
            } else {
                for next in (reference.positions[index - 1] + 1)...position {
                    try await runner.produce(token: reference.tokens[next], position: next, into: logits)
                }
            }
            let actual = UnsafeBufferPointer(start: logits.contents().assumingMemoryBound(to: Float16.self),
                                             count: model.config.vocabSize).map(Float.init)
            #expect(actual.allSatisfy { $0.isFinite })
            let top = actual.indices.max { actual[$0] < actual[$1] }
            #expect(top == reference.top_ids[index][0], "position \(position)")
            for (id, value) in zip(reference.top_ids[index], reference.top_logits[index]) {
                #expect(abs(actual[id] - value) < 0.5, "position \(position) token \(id): \(actual[id]) vs \(value)")
            }
        }
    }
}
