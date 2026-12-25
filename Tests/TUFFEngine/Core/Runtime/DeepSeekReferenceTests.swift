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
                                   expecting: .deepseekV41Flash,
                                   // Fits a 16 GB Mac.
                                   denseResidency: .bounded(residentLayers: []))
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
            // Activations are rounded to 8 and 4 bits between steps, so a last
            // digit can tip a value over and the difference grows with every
            // layer: reading this model by blocks or by rows moves logits by
            // up to 2.4. `eachLayerMatches` is the strict check.
            let differences = zip(reference.top_ids[index], reference.top_logits[index]).map { abs(actual[$0] - $1) }
            #expect(differences.reduce(0, +) / Float(differences.count) < 1.5, "position \(position): \(differences)")
        }
    }

    /// One layer at a time, each from the publisher's own input, so that
    /// nothing builds up. Tokens then agree to the last digits of FP32 until
    /// one rounding goes the other way; later tokens attend to that one.
    /// `TUFF_DEEPSEEK_LAYERS` is the folder `deepseek_reference.py --layers`
    /// wrote, with its OUT.json copied in as tokens.json. It is too large to
    /// keep here.
    @Test(.enabled(if: laneProvides("TUFF_DEEPSEEK_OUTPUT") && laneProvides("TUFF_DEEPSEEK_LAYERS")), arguments: [true, false])
    func eachLayerMatchesThePublisher(batched: Bool) async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["TUFF_DEEPSEEK_OUTPUT"], let layers = environment["TUFF_DEEPSEEK_LAYERS"] else { return }
        let folder = URL(fileURLWithPath: layers)
        func values(_ name: String) throws -> [Float] {
            try Data(contentsOf: folder.appendingPathComponent(name)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        let tokens = try JSONDecoder().decode(
            Reference.self, from: Data(contentsOf: folder.appendingPathComponent("tokens.json"))).tokens
        let context = try MetalContext()
        let model = try Model.load(directoryURL: URL(fileURLWithPath: path), device: context.device,
                                   expecting: .deepseekV41Flash, denseResidency: .bounded(residentLayers: []))
        let runner = try DeepSeekForwardRunner(
            model: model, context: context, maxContext: 256,
            runtimeConfiguration: RuntimeConfiguration(prefillChunkTokens: 256, forceLogitsHead: true),
            batchedProducts: batched)
        let logits = try #require(context.device.makeBuffer(length: model.config.vocabSize * 2,
                                                            options: .storageModeShared))
        let expected = try (0..<model.config.numLayers).map { try values("\($0).f32") }
        let mixes = try (0..<model.config.numLayers).map { try values("\($0).mix.f32") }
        let streams = model.config.deepseek.streams, width = streams * model.config.hiddenSize
        try #require(expected.allSatisfy { $0.count == tokens.count * width })
        try #require(mixes.allSatisfy { $0.count == tokens.count * streams })
        var seen = 0
        runner.afterLayer = { layer, actual in
            let errors = (0..<tokens.count).map { row -> Float in
                var difference: Float = 0, added: Float = 0
                for at in row * width..<(row + 1) * width {
                    let before = layer == 0 ? 0 : expected[layer - 1][at]
                    difference += (actual[at] - expected[layer][at]) * (actual[at] - expected[layer][at])
                    added += (expected[layer][at] - before) * (expected[layer][at] - before)
                }
                return (difference / added).squareRoot()
            }
            let same = errors.filter { $0 < 1e-5 }.count
            #expect(same * 8 >= tokens.count, "layer \(layer): \(same) of \(tokens.count) tokens agree")
            #expect(errors.allSatisfy { $0 < 0.25 }, "layer \(layer): \(errors)")
            // The next layer reads the streams and how to fold them.
            UnsafeMutablePointer(mutating: actual.baseAddress!).update(from: expected[layer], count: expected[layer].count)
            let mix = runner.mlpMix.contents().assumingMemoryBound(to: Float.self)
            for row in 0..<tokens.count {
                for stream in 0..<streams { mix[row * streams * (streams + 2) + stream] = mixes[layer][row * streams + stream] }
            }
            seen += 1
        }
        _ = try await runner.prefillChunked(tokens: tokens[...], startPosition: 0, outputMode: .logits,
                                            config: RuntimeConfiguration().prefillConfig, into: logits, onProgress: { _ in })
        #expect(seen == model.config.numLayers)
    }

    struct Drafts: Decodable {
        let positions: [Int]
        let drafts: [[Int32]]
        let confidence: [[Float]]
    }

    /// Drafts of the released head against the publisher's `forward_spec`,
    /// from the publisher's own inputs. `TUFF_DEEPSEEK_HEAD` is the converted
    /// head. A rounding that goes the other way can change a draft whose
    /// runner-up is close, and with it the ones after it.
    @Test(.enabled(if: laneProvides("TUFF_DEEPSEEK_OUTPUT") && laneProvides("TUFF_DEEPSEEK_LAYERS")
                       && laneProvides("TUFF_DEEPSEEK_HEAD")))
    func draftsMatchThePublisher() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let layers = environment["TUFF_DEEPSEEK_LAYERS"] else { return }
        let folder = URL(fileURLWithPath: layers), config = ArchConfig.deepseekV41Flash
        let tokens = try JSONDecoder().decode(
            Reference.self, from: Data(contentsOf: folder.appendingPathComponent("tokens.json"))).tokens
        // A layer's input is the output of the one before it.
        let inputs = try config.deepseek.draftTargetLayers.map { layer in
            try Data(contentsOf: folder.appendingPathComponent("\(layer - 1).f32"))
                .withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/deepseek_draft_reference.json")
        let expected = try JSONDecoder().decode(Drafts.self, from: Data(contentsOf: url))
        let width = config.deepseek.streams * config.hiddenSize
        let result = try Self.compareDrafts(tokens: tokens, expected: expected) { layer, row in
            inputs[layer][(row * width)..<((row + 1) * width)]
        }
        #expect(result.first * 10 >= expected.positions.count * 9, "\(result)")
        #expect(result.confidence < 0.02, "\(result)")
    }

    /// Rows with the expected first draft and with all five, and the mean
    /// difference in the first confidence. `input` gives a target layer's
    /// streams at a position.
    private static func compareDrafts(tokens: [Int32], expected: Drafts,
                                      input: (_ layer: Int, _ row: Int) -> ArraySlice<Float>) throws
        -> (first: Int, all: Int, confidence: Float) {
        let environment = ProcessInfo.processInfo.environment
        let config = ArchConfig.deepseekV41Flash, targets = config.deepseek.draftTargetLayers
        let context = try MetalContext()
        try context.prepareKernelGroups(MetalKernelGroup.required(for: config))
        let model = try Model.load(directoryURL: URL(fileURLWithPath: environment["TUFF_DEEPSEEK_OUTPUT"]!),
                                   device: context.device, expecting: config, denseResidency: .bounded(residentLayers: []))
        let head = try DeepSeekMTPHead(url: URL(fileURLWithPath: environment["TUFF_DEEPSEEK_HEAD"]!), model: model,
                                       context: context, kernels: DeepSeekKernels(context: context))
        head.leastConfidence = 0
        let scratch = try DeepSeekScratch(device: context.device, config: config, rows: DeepSeekScratch.checkedRows,
                                          maxContext: 1_024, batched: false)
        var seen = 0, result = (first: 0, all: 0, confidence: Float(0))
        for (index, position) in expected.positions.enumerated() {
            while seen < position {
                let rows = min(DeepSeekScratch.checkedRows, position - seen)
                for (at, layer) in targets.enumerated() {
                    let stream = (0..<rows).flatMap { input(at, seen + $0) }
                    scratch.stream.contents().copyMemory(from: stream, byteCount: stream.count * 4)
                    let pass = try InklingPass(context.queue)
                    head.tap(pass, layer: layer, stream: scratch.stream, rows: rows, startPosition: seen)
                    pass.endEncoding()
                    pass.commandBuffer.commit()
                    pass.commandBuffer.waitUntilCompleted()
                    try checkCommandBufferError(pass.commandBuffer)
                }
                seen += rows
            }
            let drafts = try head.draft(pending: tokens[position], position: position, limit: 5, scratch: scratch)
            #expect(drafts.count == 5)
            if drafts.first == expected.drafts[index][0] { result.first += 1 }
            if drafts == expected.drafts[index] { result.all += 1 }
            result.confidence += abs(head.lastConfidence[0] - expected.confidence[index][0]) / Float(expected.positions.count)
        }
        return result
    }
}
