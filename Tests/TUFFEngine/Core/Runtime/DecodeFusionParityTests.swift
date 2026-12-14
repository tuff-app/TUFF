import Testing
import Foundation
import Metal
@testable import TUFFEngine
import TUFFValidationSupport

/// The decode switches (fused residual-add norms, one shared compute encoder
/// per dense decode command buffer, the ushort INT8 loads) change how the
/// work is submitted or loaded, never what it computes. A runner with all of them on
/// must give the same logits, bit for bit, as one with all of them off.
@Suite(.serialized) struct DecodeFusionParityTests {

    enum Fixture: String, CaseIterable {
        /// Dense Gemma 4 with per-layer inputs: all three fused tails.
        case denseGemma
        /// Qwen 4: hyper-connections, gated shared expert, streamed experts.
        case qwen4Exp
        /// Qwen 3.6: plain pre-norm mixture of experts with a shared expert.
        case qwen36
    }

    private static func load(_ fixture: Fixture, directory: URL,
                             context: MetalContext) throws -> Model {
        switch fixture {
        case .denseGemma:
            return try Model.load(directoryURL: directory, device: context.device,
                                  expecting: .gemma4E4BToy())
        case .qwen4Exp:
            return try Model.load(directoryURL: directory, device: context.device,
                                  expecting: .qwen4ExpToy(),
                                  streamingMode: .pread(slotCount: 16)).withSlotCache()
        case .qwen36:
            return try Model.load(directoryURL: directory, device: context.device,
                                  expecting: .qwen36Toy()).withSlotCache()
        }
    }

    private static func write(_ fixture: Fixture) throws -> URL {
        switch fixture {
        case .denseGemma: return try DenseGemmaToySynthetic.write()
        case .qwen4Exp: return try Qwen4ExpToySynthetic.write(config: .qwen4ExpToy())
        case .qwen36: return try QwenToySynthetic.write()
        }
    }

    private static func setAll(_ runner: RealForwardRunner, _ on: Bool) {
        runner.residualAddFusedEnabled = on
        runner.decodeSharedEncoderEnabled = on
        runner.int8U16Enabled = on
    }

    @Test(arguments: Fixture.allCases)
    func toyDecodeMatchesWithSwitchesOff(_ fixture: Fixture) async throws {
        let directory = try Self.write(fixture)
        defer { try? FileManager.default.removeItem(at: directory) }
        let context = try MetalContext()
        let config = RuntimeConfiguration(forceLogitsHead: true)
        let referenceModel = try Self.load(fixture, directory: directory, context: context)
        let reference = try RealForwardRunner(
            model: referenceModel,
            context: context, maxContext: 64, runtimeConfiguration: config)
        let candidate = try RealForwardRunner(
            model: try Self.load(fixture, directory: directory, context: context),
            context: context, maxContext: 64, runtimeConfiguration: config)
        Self.setAll(reference, false)
        Self.setAll(candidate, true)
        let vocab = referenceModel.config.vocabSize
        let referenceLogits = try #require(context.device.makeBuffer(
            length: vocab * 2, options: .storageModeShared))
        let candidateLogits = try #require(context.device.makeBuffer(
            length: vocab * 2, options: .storageModeShared))
        var token: Int32 = 3
        for position in 0..<12 {
            try await reference.produce(token: token, position: position, into: referenceLogits)
            try await candidate.produce(token: token, position: position, into: candidateLogits)
            let same = memcmp(referenceLogits.contents(), candidateLogits.contents(), vocab * 2) == 0
            #expect(same, "\(fixture) logits differ at position \(position)")
            let values = Fp16Buffer.read(candidateLogits, count: vocab)
            token = Int32(values.indices.max { values[$0] < values[$1] } ?? 0)
        }
        #expect(reference.residualAddFusedDispatches == 0)
        #expect(reference.int8U16Dispatches == 0)
        switch fixture {
        case .denseGemma:
            #expect(candidate.residualAddFusedDispatches > 0)
        case .qwen4Exp:
            #expect(candidate.int8U16Dispatches > 0)
        case .qwen36:
            break
        }
    }

    @Test func denseDecodeSharedEncoderClosesBeforeConcurrentEpilogue() async throws {
        let directory = try Self.write(.denseGemma)
        defer { try? FileManager.default.removeItem(at: directory) }
        let context = try MetalContext()
        let config = RuntimeConfiguration(forceLogitsHead: true)
        let model = try Self.load(.denseGemma, directory: directory, context: context)
        let runner = try RealForwardRunner(
            model: model,
            context: context, maxContext: 64, runtimeConfiguration: config)
        Self.setAll(runner, true)
        let logits = try #require(context.device.makeBuffer(
            length: model.config.vocabSize * 2, options: .storageModeShared))
        var concurrentEncoderOpened = false
        let encoded = try await runner.produce(token: 3, position: 0, into: logits) { cb in
            if let concurrent = cb.makeComputeCommandEncoder(dispatchType: .concurrent) {
                concurrentEncoderOpened = true
                concurrent.endEncoding()
            }
        }
        #expect(encoded)
        #expect(concurrentEncoderOpened)
    }

    /// A real model, with timings. `TUFF_DECODE_AB_MODEL` names the model
    /// directory. Both runners decode the same tokens in alternating order,
    /// so a second GPU job slows both alike, and the per-token minimum
    /// approximates an idle GPU. On a mixture-of-experts model the runners
    /// share one expert cache, so the second to run a token sees its experts
    /// already read; compare those timings with care.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TUFF_DECODE_AB_MODEL"] != nil))
    func namedModelDecodeMatchesWithSwitchesOff() async throws {
        let environment = ProcessInfo.processInfo.environment
        let path = try #require(environment["TUFF_DECODE_AB_MODEL"])
        let steps = Int(environment["TUFF_DECODE_AB_TOKENS"] ?? "") ?? 48
        let context = try MetalContext()
        let model = try Model.load(directoryURL: URL(fileURLWithPath: path), device: context.device)
        let config = RuntimeConfiguration(forceLogitsHead: true)
        let reference = try RealForwardRunner(model: model, context: context, maxContext: 256,
                                              runtimeConfiguration: config)
        let candidate = try RealForwardRunner(model: model, context: context, maxContext: 256,
                                              runtimeConfiguration: config)
        Self.setAll(reference, false)
        Self.setAll(candidate, true)
        // Each switch alone, when asked for.
        if let only = environment["TUFF_DECODE_AB_ONLY"], !only.isEmpty {
            Self.setAll(candidate, false)
            switch only {
            case "fused": candidate.residualAddFusedEnabled = true
            case "encoder": candidate.decodeSharedEncoderEnabled = true
            case "int8": candidate.int8U16Enabled = true
            case "none": break
            default: Issue.record("unknown TUFF_DECODE_AB_ONLY \(only)")
            }
        }
        let vocab = model.config.vocabSize
        let referenceLogits = try #require(context.device.makeBuffer(
            length: vocab * 2, options: .storageModeShared))
        let candidateLogits = try #require(context.device.makeBuffer(
            length: vocab * 2, options: .storageModeShared))
        let prompt: [Int32] = [9707, 11, 1246, 525, 498, 30, 358, 1079, 264, 1273]
        var token = prompt[0]
        var referenceTimes: [Double] = []
        var candidateTimes: [Double] = []
        var differing = 0
        for position in 0..<steps {
            func run(_ runner: RealForwardRunner, _ logits: MTLBuffer) async throws -> Double {
                let start = DispatchTime.now().uptimeNanoseconds
                try await runner.produce(token: token, position: position, into: logits)
                return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            }
            if position % 2 == 0 {
                referenceTimes.append(try await run(reference, referenceLogits))
                candidateTimes.append(try await run(candidate, candidateLogits))
            } else {
                candidateTimes.append(try await run(candidate, candidateLogits))
                referenceTimes.append(try await run(reference, referenceLogits))
            }
            if memcmp(referenceLogits.contents(), candidateLogits.contents(), vocab * 2) != 0 {
                differing += 1
            }
            if position + 1 < prompt.count {
                token = prompt[position + 1]
            } else {
                let values = Fp16Buffer.read(referenceLogits, count: vocab)
                token = Int32(values.indices.max { values[$0] < values[$1] } ?? 0)
            }
        }
        #expect(differing == 0, "\(differing) of \(steps) tokens gave different logits")
        // Skip the first tokens: pipelines compile and caches fill.
        func summary(_ times: [Double]) -> String {
            let sorted = times.dropFirst(4).sorted()
            let median = sorted[sorted.count / 2]
            return String(format: "min %.2f ms, median %.2f ms", sorted.first!, median)
        }
        print("[decode A/B] \(path): \(steps) tokens, \(differing) differing")
        print("[decode A/B] switches off: \(summary(referenceTimes))")
        print("[decode A/B] switches on:  \(summary(candidateTimes))")
        // Each token's pair ran back to back, so their difference cancels
        // most of what a second GPU job or the GPU clock does to both.
        let paired = zip(candidateTimes, referenceTimes).dropFirst(4).map { $0 - $1 }.sorted()
        print(String(format: "[decode A/B] paired on - off: median %+.2f ms (%+.1f%%)",
                     paired[paired.count / 2],
                     100 * paired[paired.count / 2] / referenceTimes.dropFirst(4).sorted()[paired.count / 2]))
        print("[decode A/B] fused dispatches \(candidate.residualAddFusedDispatches), int8 ushort dispatches \(candidate.int8U16Dispatches)")
        #expect(reference.residualAddFusedDispatches == 0)
        #expect(reference.int8U16Dispatches == 0)
        print("[decode A/B] off ms: \(referenceTimes.map { String(format: "%.1f", $0) }.joined(separator: " "))")
        print("[decode A/B] on ms:  \(candidateTimes.map { String(format: "%.1f", $0) }.joined(separator: " "))")
    }
}
