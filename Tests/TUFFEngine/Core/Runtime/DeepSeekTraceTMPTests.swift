import Foundation
import Metal
import Testing
@testable import TUFFEngine
import TUFFTestSupport

// TEMPORARY: dumps which experts each position chose. Delete before committing.
@Suite(.serialized) struct DeepSeekTraceTMPTests {
    @Test(.enabled(if: laneProvides("TUFF_DS_TRACE"))) func trace() async throws {
        let env = ProcessInfo.processInfo.environment
        struct Input: Decodable { let tokens: [Int32] }
        let input = try JSONDecoder().decode(Input.self, from: Data(contentsOf: URL(fileURLWithPath: env["TUFF_DS_TRACE"]!)))
        let context = try MetalContext()
        let model = try Model.load(directoryURL: URL(fileURLWithPath: env["TUFF_DEEPSEEK_OUTPUT"]!),
                                   device: context.device, expecting: .deepseekV41Flash)
        let runner = try DeepSeekForwardRunner(model: model, context: context, maxContext: 2048,
            runtimeConfiguration: RuntimeConfiguration(prefillChunkTokens: 2048, forceLogitsHead: true))
        var layers: [[[Int]]] = []
        runner.afterRouting = { _, experts in layers.append(experts) }
        let logits = context.device.makeBuffer(length: model.config.vocabSize * 2, options: .storageModeShared)!
        let start = Date()
        _ = try await runner.prefillChunked(tokens: input.tokens[...], startPosition: 0, outputMode: .logits,
            config: RuntimeConfiguration().prefillConfig, into: logits, onProgress: { _ in })
        print("prefill \(input.tokens.count) tokens \(Date().timeIntervalSince(start)) s, \(runner.expertReadMetrics)")
        let promptLayers = layers; layers = []
        var position = input.tokens.count, decoded: [[[Int]]] = [], out: [Int] = []
        for _ in 0..<(Int(env["TUFF_DS_TRACE_NEW"] ?? "0") ?? 0) {
            let values = UnsafeBufferPointer(start: logits.contents().assumingMemoryBound(to: Float16.self), count: model.config.vocabSize)
            let next = values.indices.max { values[$0] < values[$1] }!
            out.append(next)
            layers = []
            let t = Date()
            try await runner.produce(token: Int32(next), position: position, into: logits)
            print("token \(next) \(Date().timeIntervalSince(t)) s")
            position += 1
            decoded.append(layers.map { $0[0] })
        }
        struct Output: Encodable { let prompt: [[[Int]]]; let decoded: [[[Int]]]; let out: [Int] }
        try JSONEncoder().encode(Output(prompt: promptLayers, decoded: decoded, out: out))
            .write(to: URL(fileURLWithPath: env["TUFF_DS_TRACE_OUT"]!))
    }
}
