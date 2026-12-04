import Foundation
import Metal
import Testing
@testable import TUFFEngine
import TUFFValidationSupport

private enum GPTOSSToyCPUReference {
    static func logits(model: Model, token: Int32) async throws -> [Float] {
        let config = model.config
        var hidden = half(readBF16(model.embedding,
                                   count: config.vocabSize * config.hiddenSize)[
            (Int(token) * config.hiddenSize)..<((Int(token) + 1) * config.hiddenSize)
        ])
        for layer in 0..<config.numLayers {
            let inputNorm = readBF16(try model.inputNorm(layer: layer),
                                     count: config.hiddenSize)
            let normed = half(RmsNormRef.apply(
                x: hidden, weight: inputNorm, eps: 1e-5))
            var query = half(project(
                matrix: readBF16(try model.qProj(layer: layer),
                                 count: config.numHeads * config.headDim
                                    * config.hiddenSize),
                input: normed,
                bias: readBF16(try model.qProjBias(layer: layer),
                               count: config.numHeads * config.headDim),
                rows: config.numHeads * config.headDim,
                columns: config.hiddenSize))
            var key = half(project(
                matrix: readBF16(try model.kProj(layer: layer),
                                 count: config.numKVHeads * config.headDim
                                    * config.hiddenSize),
                input: normed,
                bias: readBF16(try model.kProjBias(layer: layer),
                               count: config.numKVHeads * config.headDim),
                rows: config.numKVHeads * config.headDim,
                columns: config.hiddenSize))
            let value = half(project(
                matrix: readBF16(try model.vProj(layer: layer),
                                 count: config.numKVHeads * config.headDim
                                    * config.hiddenSize),
                input: normed,
                bias: readBF16(try model.vProjBias(layer: layer),
                               count: config.numKVHeads * config.headDim),
                rows: config.numKVHeads * config.headDim,
                columns: config.hiddenSize))
            let yarn = config.yarnRope!
            query = half(RopeRef.applyYaRNNeox(
                input: query,
                numTokens: 1,
                numHeads: config.numHeads,
                headDim: config.headDim,
                position: 0,
                theta: Float(config.ropeTheta),
                originalContextLength: yarn.originalContextLength,
                scalingFactor: Float(yarn.scalingFactor),
                betaFast: Float(yarn.betaFast),
                betaSlow: Float(yarn.betaSlow)))
            key = half(RopeRef.applyYaRNNeox(
                input: key,
                numTokens: 1,
                numHeads: config.numKVHeads,
                headDim: config.headDim,
                position: 0,
                theta: Float(config.ropeTheta),
                originalContextLength: yarn.originalContextLength,
                scalingFactor: Float(yarn.scalingFactor),
                betaFast: Float(yarn.betaFast),
                betaSlow: Float(yarn.betaSlow)))
            let sinks = readBF16(try model.attentionSinks(layer: layer),
                                 count: config.numHeads)
            let attended = half(AttentionRef.apply(
                q: query,
                k: key,
                v: value,
                headDim: config.headDim,
                numQHeads: config.numHeads,
                numKVHeads: config.numKVHeads,
                seqLen: 1,
                window: config.layerIsFull(layer) ? nil : config.slidingWindow,
                scale: Float(config.attentionScale),
                sinks: sinks))
            let projected = half(project(
                matrix: readBF16(try model.oProj(layer: layer),
                                 count: config.hiddenSize * config.numHeads
                                    * config.headDim),
                input: attended,
                bias: readBF16(try model.oProjBias(layer: layer),
                               count: config.hiddenSize),
                rows: config.hiddenSize,
                columns: config.numHeads * config.headDim))
            hidden = zip(hidden, projected).map { Float(Float16($0 + $1)) }

            let postNorm = readBF16(try model.postAttnNorm(layer: layer),
                                    count: config.hiddenSize)
            let expertInput = half(RmsNormRef.apply(
                x: hidden, weight: postNorm, eps: 1e-5))
            let routerLogits = project(
                matrix: readBF16(try model.router(layer: layer),
                                 count: config.numExperts * config.hiddenSize),
                input: expertInput,
                bias: readBF16(try model.routerBias(layer: layer),
                               count: config.numExperts),
                rows: config.numExperts,
                columns: config.hiddenSize)
            let route = GPTOSSMoERef.routerTop4(logits: routerLogits)
            let routeWeights = route.weights.map { Float(Float16($0)) }
            let expertIDs = route.indices.map(Int.init)
            let blobs = try await model.fetchRoutedExperts(
                layer: layer, experts: expertIDs)
            let offsets = try model.gptOssRoutedExpertOffsets(layer: layer)
            var partials: [[Float]] = []
            for blob in blobs {
                partials.append(expert(
                    blob: blob,
                    offsets: offsets,
                    input: expertInput,
                    config: config))
            }
            hidden = (0..<config.hiddenSize).map { column in
                var result = hidden[column]
                for routeIndex in 0..<4 {
                    result += routeWeights[routeIndex] * partials[routeIndex][column]
                }
                return Float(Float16(result))
            }
        }
        let final = half(RmsNormRef.apply(
            x: hidden,
            weight: readBF16(model.finalNorm, count: config.hiddenSize),
            eps: 1e-5))
        return half(project(
            matrix: readBF16(model.lmHead,
                             count: config.vocabSize * config.hiddenSize),
            input: final,
            bias: [Float](repeating: 0, count: config.vocabSize),
            rows: config.vocabSize,
            columns: config.hiddenSize))
    }

    private static func expert(blob: TensorView,
                               offsets: GPTOSSExpertOffsets,
                               input: [Float],
                               config: ArchConfig) -> [Float] {
        let hidden = config.hiddenSize
        let intermediate = config.moeIntermediateSize
        let firstPacked = readBytes(
            blob, offset: offsets.mlp1Weights,
            count: 2 * intermediate * hidden / 2)
        let firstScales = readBytes(
            blob, offset: offsets.mlp1Scales,
            count: 2 * intermediate * hidden / 32)
        let firstWeights = Quantization.dequantizeMXFP4(
            packed: firstPacked,
            scales: firstScales,
            rows: 2 * intermediate,
            columns: hidden)
        let firstBias = readBF16(
            blob, relativeOffset: offsets.mlp1Bias,
            count: 2 * intermediate)
        let first = half(project(
            matrix: firstWeights,
            input: input,
            bias: firstBias,
            rows: 2 * intermediate,
            columns: hidden))
        let gate = stride(from: 0, to: first.count, by: 2).map { first[$0] }
        let linear = stride(from: 1, to: first.count, by: 2).map { first[$0] }
        let activated = half(GPTOSSMoERef.cappedSwiGLU(
            gate: gate, linear: linear, limit: Float(config.swigluLimit)))

        let secondPacked = readBytes(
            blob, offset: offsets.mlp2Weights,
            count: hidden * intermediate / 2)
        let secondScales = readBytes(
            blob, offset: offsets.mlp2Scales,
            count: hidden * intermediate / 32)
        let secondWeights = Quantization.dequantizeMXFP4(
            packed: secondPacked,
            scales: secondScales,
            rows: hidden,
            columns: intermediate)
        let secondBias = readBF16(
            blob, relativeOffset: offsets.mlp2Bias,
            count: hidden)
        return half(project(
            matrix: secondWeights,
            input: activated,
            bias: secondBias,
            rows: hidden,
            columns: intermediate))
    }

    private static func project(matrix: [Float], input: [Float],
                                bias: [Float], rows: Int,
                                columns: Int) -> [Float] {
        (0..<rows).map { row in
            var result = bias[row]
            for column in 0..<columns {
                result += matrix[row * columns + column] * input[column]
            }
            return result
        }
    }

    private static func half<S: Sequence>(_ values: S) -> [Float]
        where S.Element == Float {
        values.map { Float(Float16($0)) }
    }

    private static func readBF16(_ view: TensorView, count: Int) -> [Float] {
        readBF16(view, relativeOffset: 0, count: count)
    }

    private static func readBF16(_ view: TensorView,
                                 relativeOffset: Int,
                                 count: Int) -> [Float] {
        let pointer = view.buffer.contents()
            .advanced(by: Int(view.offset) + relativeOffset)
            .assumingMemoryBound(to: UInt16.self)
        return (0..<count).map { Quantization.bf16ToFloat(pointer[$0]) }
    }

    private static func readBytes(_ view: TensorView,
                                  offset: Int,
                                  count: Int) -> [UInt8] {
        let pointer = view.buffer.contents()
            .advanced(by: Int(view.offset) + offset)
            .assumingMemoryBound(to: UInt8.self)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}

@Suite(.serialized) struct GPTOSSRunnerTests {
    private func makeRunner(cacheSlots: Int = 8, maxContext: Int = 64, chunkTokens: Int = 32,
                            config: ArchConfig = .gptOssToy()) throws
        -> (URL, MetalContext, Model, ModelForwardRunner) {
        let directory = try GPTOSSToySynthetic.write(config: config)
        let context = try MetalContext()
        let model = try Model.load(
            directoryURL: directory,
            device: context.device,
            expecting: config,
            streamingMode: .pread(slotCount: cacheSlots))
        let runtime = RuntimeConfiguration(
            expertCacheSlots: cacheSlots,
            prefillEnabled: true,
            prefillChunkTokens: chunkTokens,
            forceLogitsHead: true)
        let runner = try ModelForwardRunner(
            model: model,
            context: context,
            maxContext: maxContext,
            runtimeConfiguration: runtime)
        return (directory, context, model, runner)
    }

    private func logits(_ context: MetalContext) throws -> MTLBuffer {
        try #require(context.device.makeBuffer(
            length: ArchConfig.gptOssToy().vocabSize
                * MemoryLayout<Float16>.stride,
            options: .storageModeShared))
    }

    private func values(_ logits: MTLBuffer) -> [Float16] {
        let pointer = logits.contents().assumingMemoryBound(to: Float16.self)
        return (0..<ArchConfig.gptOssToy().vocabSize).map { pointer[$0] }
    }

    @Test func toyInstallSelectsGPTOSSBackendAndStreamsEveryLayer() async throws {
        let (directory, context, model, runner) = try makeRunner()
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(model.config.family == .gptOss)
        #expect(!runner.usesFusedGreedyHead)
        #expect(model.openLayerFileCount() == 0)

        let output = try logits(context)
        try await runner.produce(token: 7, position: 0, into: output)
        #expect(runner.continuationPosition == 1)
        #expect(model.openLayerFileCount() == 2)
        #expect(values(output).allSatisfy { Float($0).isFinite })
        #expect(runner.totalCb1Nanos > 0)
        #expect(runner.totalIoNanos > 0)
        #expect(runner.totalCb2Nanos > 0)
        #expect(runner.totalHeadNanos > 0)
    }

    @Test func groupedPrefillMatchesDecodeAndContinuation() async throws {
        let (directory, context, _, runner) = try makeRunner()
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)

        try await runner.produce(token: 3, position: 0, into: output)
        try await runner.produce(token: 11, position: 1, into: output)
        let decodeReference = values(output)

        runner.reset()
        var progress: [Int] = []
        let prompt: [Int32] = [3, 11]
        let result = try await runner.prefillChunked(
            tokens: prompt[...],
            startPosition: 0,
            outputMode: .greedyIfAvailable,
            config: .production(chunkTokens: 32),
            into: output,
            onProgress: { progress.append($0) })
        #expect(result == PrefillResult(newPosition: 2, seed: .logitsWritten))
        #expect(progress == [1, 2])
        #expect(values(output) == decodeReference)
        #expect(runner.gptOssPrefillExpertGroupCount
            == ArchConfig.gptOssToy().numLayers)

        try runner.prepareForContinuation(expectedPosition: 2)
        try await runner.produce(token: 19, position: 2, into: output)
        #expect(runner.continuationPosition == 3)
    }

    @Test func fourSlotBatchedPrefillMatchesDecodeAndContinuation() async throws {
        let (directory, context, _, runner) = try makeRunner(cacheSlots: 4)
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)
        let prompt = (0..<32).map { Int32($0 + 1) }
        for (position, token) in prompt.enumerated() {
            try await runner.produce(token: token, position: position, into: output)
        }
        let expected = values(output).map(Float.init)
        try await runner.produce(token: 17, position: 32, into: output)
        let expectedContinuation = values(output).map(Float.init)
        runner.reset()
        _ = try await runner.prefillChunked(tokens: prompt[...], startPosition: 0,
            outputMode: .greedyIfAvailable, config: .production(chunkTokens: 32),
            into: output, onProgress: { _ in })
        #expect(RelError.compute(actual: values(output).map(Float.init), reference: expected) < 0.02)
        #expect(values(output).allSatisfy { Float($0).isFinite })
        try runner.prepareForContinuation(expectedPosition: 32)
        try await runner.produce(token: 17, position: 32, into: output)
        #expect(RelError.compute(actual: values(output).map(Float.init),
            reference: expectedContinuation) < 0.02)
    }

    @Test func longFourSlotPrefillResetMatchesFreshDecode() async throws {
        let (directory, context, _, runner) = try makeRunner(
            cacheSlots: 4, maxContext: 2_700, chunkTokens: 2_048)
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)
        let prompt = (0..<2_632).map { Int32(($0 * 7) % 96 + 1) }
        for (position, token) in prompt.enumerated() {
            try await runner.produce(token: token, position: position, into: output)
        }
        let expected = values(output).map(Float.init)
        runner.reset()
        _ = try await runner.prefillChunked(tokens: prompt.prefix(2_576), startPosition: 0,
            outputMode: .greedyIfAvailable, config: .production(chunkTokens: 2_048),
            into: output, onProgress: { _ in })
        try await runner.produce(token: 17, position: 2_576, into: output)
        runner.reset()
        _ = try await runner.prefillChunked(tokens: prompt[...], startPosition: 0,
            outputMode: .greedyIfAvailable, config: .production(chunkTokens: 2_048),
            into: output, onProgress: { _ in })
        #expect(values(output).allSatisfy { Float($0).isFinite })
        #expect(RelError.compute(actual: values(output).map(Float.init), reference: expected) < 0.02)
    }

    /// Generating past the checkpoint overwrites the sliding-window ring
    /// (window 32, ring 64 here). Rewinding must bring back exactly the state
    /// at the checkpoint, so continuing from it equals a fresh run.
    @Test func rewindingToACheckpointMatchesAFreshRun() async throws {
        let (directory, context, _, runner) = try makeRunner(maxContext: 256)
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)
        let prompt = (0..<40).map { Int32(($0 * 5) % 90 + 1) }
        let next: [Int32] = [17, 4, 61]

        for (position, token) in prompt.enumerated() {
            try await runner.produce(token: token, position: position, into: output)
        }
        let checkpoint = try runner.capturePrefixCheckpoint()
        #expect(checkpoint.position == 40)
        for offset in 0..<100 {
            try await runner.produce(token: Int32(offset % 50 + 2), position: 40 + offset,
                                     into: output)
        }
        try runner.rewind(to: checkpoint)
        #expect(runner.continuationPosition == 40)
        try runner.prepareForContinuation(expectedPosition: 40)
        for (offset, token) in next.enumerated() {
            try await runner.produce(token: token, position: 40 + offset, into: output)
        }
        let resumed = values(output)

        runner.reset()
        for (position, token) in (prompt + next).enumerated() {
            try await runner.produce(token: token, position: position, into: output)
        }
        #expect(resumed == values(output))
    }

    /// A snapshot written by one runner and loaded into another, as after a
    /// restart, continues exactly like a fresh run of the whole prompt.
    @Test func aSnapshotFromDiskContinuesLikeAFreshRun() async throws {
        let (directoryA, context, _, first) = try makeRunner(maxContext: 256)
        defer { try? FileManager.default.removeItem(at: directoryA) }
        let (directoryB, _, _, second) = try makeRunner(maxContext: 256)
        defer { try? FileManager.default.removeItem(at: directoryB) }
        let cache = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-prefix-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: cache) }
        let store = PrefixSnapshotDiskStore(directory: cache, budgetBytes: 64 << 20,
                                            buildIdentity: "test")
        let domain = ConversationCacheDomain(
            modelID: "toy", sourceSnapshotHash: nil, runtimeProfileHash: "r",
            maximumContext: 256, kvStorage: "fp16", fp16RingEnabled: true, templateSHA256: "t")
        let output = try logits(context)
        let prompt = (0..<70).map { Int32(($0 * 3) % 90 + 1) }
        let next: [Int32] = [12, 40]

        _ = try await first.prefillChunked(tokens: prompt[...], startPosition: 0,
            outputMode: .logits, config: .production(chunkTokens: 32), into: output,
            onProgress: { _ in })
        store.save(try first.captureState(), tokens: prompt, domain: domain)
        store.flush()
        let snapshot = try #require(store.load(tokens: prompt, domain: domain,
                                               runner: second, device: context.device))
        try second.restoreState(snapshot)
        try second.prepareForContinuation(expectedPosition: 70)
        for (offset, token) in next.enumerated() {
            try await second.produce(token: token, position: 70 + offset, into: output)
        }
        let resumed = values(output)

        for (offset, token) in next.enumerated() {
            try await first.produce(token: token, position: 70 + offset, into: output)
        }
        #expect(resumed == values(output))
    }

    @Test func aCheckpointPastTheSequenceIsRefused() async throws {
        let (directory, context, _, runner) = try makeRunner()
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)
        for position in 0..<6 {
            try await runner.produce(token: 9, position: position, into: output)
        }
        let checkpoint = try runner.capturePrefixCheckpoint()
        runner.reset()
        try await runner.produce(token: 9, position: 0, into: output)
        #expect(throws: RunnerStateSnapshotError.self) { try runner.rewind(to: checkpoint) }
        #expect(runner.continuationPosition == 0)
    }

    /// Decode runs cached experts before the missing ones are read. The math
    /// is the same either way, so a cache too small to hold the working set
    /// (hits and misses every layer) gives exactly the logits of one that
    /// holds everything.
    @Test func splittingCachedAndMissingExpertsKeepsTheLogits() async throws {
        let config = ArchConfig.gptOssToy(numExperts: 16)
        let (directoryA, contextA, _, small) = try makeRunner(cacheSlots: 8, config: config)
        defer { try? FileManager.default.removeItem(at: directoryA) }
        let (directoryB, contextB, _, large) = try makeRunner(cacheSlots: 32, config: config)
        defer { try? FileManager.default.removeItem(at: directoryB) }
        let size = config.vocabSize * MemoryLayout<Float16>.stride
        let outputA = try #require(contextA.device.makeBuffer(length: size, options: .storageModeShared))
        let outputB = try #require(contextB.device.makeBuffer(length: size, options: .storageModeShared))
        func read(_ buffer: MTLBuffer) -> [Float16] {
            let pointer = buffer.contents().assumingMemoryBound(to: Float16.self)
            return (0..<config.vocabSize).map { pointer[$0] }
        }
        let tokens: [Int32] = (0..<40).map { Int32(($0 * 13) % 120 + 1) }
        for (position, token) in tokens.enumerated() {
            try await small.produce(token: token, position: position, into: outputA)
            try await large.produce(token: token, position: position, into: outputB)
            #expect(read(outputA) == read(outputB), "position \(position)")
        }
        // The split only runs for a layer with both: make sure it did.
        #expect(small.gptOssSplitExpertLayers > 0)
    }

    /// Reading two layers ahead only changes what is in the cache, never the
    /// math: depth 2, depth 1 and no lookahead decode identical logits.
    @Test func lookingTwoLayersAheadKeepsTheLogits() async throws {
        let config = ArchConfig.gptOssToy(numExperts: 16, numLayers: 4)
        var outputs: [[[Float16]]] = []
        var reads: [Int] = []
        for setting in [("2", "auto"), ("1", "auto"), ("2", "off")] {
            setenv("TUFF_EXPERT_LOOKAHEAD_DEPTH", setting.0, 1)
            setenv("TUFF_EXPERT_LOOKAHEAD", setting.1, 1)
            defer { unsetenv("TUFF_EXPERT_LOOKAHEAD_DEPTH"); unsetenv("TUFF_EXPERT_LOOKAHEAD") }
            let (directory, context, _, runner) = try makeRunner(cacheSlots: 8, config: config)
            defer { try? FileManager.default.removeItem(at: directory) }
            let output = try #require(context.device.makeBuffer(
                length: config.vocabSize * MemoryLayout<Float16>.stride, options: .storageModeShared))
            var steps: [[Float16]] = []
            for (position, token) in (0..<32).map({ Int32(($0 * 13) % 120 + 1) }).enumerated() {
                try await runner.produce(token: token, position: position, into: output)
                let pointer = output.contents().assumingMemoryBound(to: Float16.self)
                steps.append((0..<config.vocabSize).map { pointer[$0] })
            }
            outputs.append(steps)
            reads.append(runner.expertLookahead?.readsIssued ?? 0)
        }
        #expect(outputs[0] == outputs[1])
        #expect(outputs[0] == outputs[2])
        #expect(reads[0] > reads[1], "depth 2 should issue more reads: \(reads)")
    }

    /// Reading a prompt reports where its time went: attention and routed
    /// experts on the GPU, reading experts, and waiting on the GPU.
    @Test func prefillReportsItsPhases() async throws {
        let (directory, context, _, runner) = try makeRunner(cacheSlots: 4)
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)
        let before = runner.prefillPhaseTimes
        let prompt = (0..<32).map { Int32($0 + 1) }
        _ = try await runner.prefillChunked(tokens: prompt[...], startPosition: 0,
            outputMode: .logits, config: .production(chunkTokens: 32), into: output,
            onProgress: { _ in })
        let phases = runner.prefillPhaseTimes - before
        #expect(phases.attentionGPU > 0)
        #expect(phases.routedExpertGPU > 0)
        #expect(phases.gpuWait > 0)
        #expect(phases.expertReadWait >= 0)
        // Decoding a token is not prefill.
        let afterPrefill = runner.prefillPhaseTimes
        try await runner.produce(token: 5, position: 32, into: output)
        #expect(runner.prefillPhaseTimes == afterPrefill)
    }

    @Test func resetRestoresDeterministicKVState() async throws {
        let (directory, context, _, runner) = try makeRunner()
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)

        try await runner.produce(token: 29, position: 0, into: output)
        let first = values(output)
        runner.reset()
        #expect(runner.continuationPosition == 0)
        try await runner.produce(token: 29, position: 0, into: output)
        #expect(values(output) == first)
    }

    @Test func toyLogitsMatchIndependentOpenAIEquations() async throws {
        let (directory, context, model, runner) = try makeRunner()
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)
        let reference = try await GPTOSSToyCPUReference.logits(
            model: model, token: 7)
        try await runner.produce(token: 7, position: 0, into: output)
        let actual = values(output).map(Float.init)
        let relative = RelError.compute(actual: actual, reference: reference)
        #expect(relative < 0.01, "toy GPT-OSS logits rel=\(relative)")
        let actualToken = actual.indices.max { actual[$0] < actual[$1] }
        let referenceToken = reference.indices.max {
            reference[$0] < reference[$1]
        }
        #expect(actualToken == referenceToken)
    }

    @Test func speculativeBlockMatchesScalarLogitArgmaxAndCommitsAllRows() async throws {
        let (directory, context, _, runner) = try makeRunner()
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)
        try await runner.produce(token: 7, position: 0, into: output)
        let candidates: [Int32] = [3, 11, 19, 29]
        var outputValues = values(output)
        var scalarTargets = [Int32(outputValues.indices.max {
            outputValues[$0] < outputValues[$1]
        }!)]
        for (index, candidate) in candidates.enumerated() {
            try await runner.produce(token: candidate,
                                     position: index + 1,
                                     into: output)
            outputValues = values(output)
            scalarTargets.append(Int32(outputValues.indices.max {
                outputValues[$0] < outputValues[$1]
            }!))
        }

        runner.reset()
        try await runner.produce(token: 7, position: 0, into: output)
        let result = try await runner.verifySpeculativeBlock(
            tokens: candidates, startPosition: 1, into: output)
        #expect(result.targetTokenIDs == scalarTargets)
        #expect(runner.continuationPosition == 5)
        try await runner.commitSpeculativePrefix(candidates.count)
        #expect(runner.continuationPosition == 5)
    }

    @Test func speculativeRollbackLeavesGPTOSSKVAtAcceptedBoundary() async throws {
        let (directory, context, _, runner) = try makeRunner()
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)
        try await runner.produce(token: 7, position: 0, into: output)
        let candidates: [Int32] = [3, 11, 19, 29]
        let result = try await runner.verifySpeculativeBlock(
            tokens: candidates, startPosition: 1, into: output)
        try await runner.commitSpeculativePrefix(2)
        #expect(runner.continuationPosition == 3)
        try await runner.produce(token: result.targetTokenIDs[2],
                                 position: 3, into: output)
        #expect(runner.continuationPosition == 4)
    }

    @Test func speculativeVerifierMicrobenchmark() async throws {
        let (directory, context, _, runner) = try makeRunner()
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = try logits(context)
        let candidates: [Int32] = [3, 11, 19, 29, 31, 37, 41, 43]
        for blockSize in [2, 4, 6, 8] {
            var scalarNanos: [UInt64] = []
            var blockNanos: [UInt64] = []
            var lastMetrics = SpeculativeVerificationMetrics()
            for _ in 0..<4 {
                runner.reset()
                try await runner.produce(token: 7, position: 0, into: output)
                var scalarValues = values(output)
                let scalarStart = DispatchTime.now().uptimeNanoseconds
                for (index, candidate) in candidates.prefix(blockSize).enumerated() {
                    try await runner.produce(token: candidate,
                                             position: index + 1,
                                             into: output)
                    scalarValues = values(output)
                }
                scalarNanos.append(DispatchTime.now().uptimeNanoseconds - scalarStart)
                _ = scalarValues

                runner.reset()
                try await runner.produce(token: 7, position: 0, into: output)
                let blockStart = DispatchTime.now().uptimeNanoseconds
                let result = try await runner.verifySpeculativeBlock(
                    tokens: Array(candidates.prefix(blockSize)),
                    startPosition: 1,
                    into: output)
                try await runner.commitSpeculativePrefix(blockSize)
                blockNanos.append(DispatchTime.now().uptimeNanoseconds - blockStart)
                lastMetrics = result.metrics
                #expect(result.metrics.wallNanos > 0)
            }
            let scalarMedian = scalarNanos.sorted()[scalarNanos.count / 2]
            let blockMedian = blockNanos.sorted()[blockNanos.count / 2]
            let speedup = Double(scalarMedian) / Double(blockMedian)
            print("[spec-benchmark backend=gpt-oss-toy block=\(blockSize) "
                  + "repeats=4 scalarMedianMs=\(Double(scalarMedian) / 1e6) "
                  + "blockMedianMs=\(Double(blockMedian) / 1e6) "
                  + "speedup=\(speedup) expertReads=\(lastMetrics.expertReads) "
                  + "expertBytes=\(lastMetrics.expertBytes) "
                  + "cacheHits=\(lastMetrics.expertCacheHits)]")
        }
    }
}
