import Metal
import Testing
@testable import TUFFEngine

private let visionMPPTensorOpsAvailable = MTLCreateSystemDefaultDevice()
    .map(VisionLinearBF16.supportsTensorOps) == true

@Suite struct VisionAttentionTests {
    @Test(arguments: [ModelFamily.qwen36, .qwen4Exp])
    func qwenScoreScaleMatchesScaledDotProductReference(family: ModelFamily) throws {
        let context = try MetalContext()
        let length = 2
        let heads = 1
        let dimension = VisionAttention.headDimension
        var q = [Float](repeating: 0, count: length * heads * dimension)
        var k = q
        var v = q
        q[0] = 1
        q[dimension] = 1
        k[0] = 1
        k[dimension] = -1
        v[0] = 1
        v[dimension] = -1

        func buffer(_ values: [Float]) throws -> MTLBuffer {
            let bits = values.map(Quantization.bf16Bits)
            return try #require(context.device.makeBuffer(
                bytes: bits, length: bits.count * MemoryLayout<UInt16>.stride,
                options: .storageModeShared))
        }
        let output = try #require(context.device.makeBuffer(
            length: q.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared))
        let scoreScale = 1 / sqrt(Float(dimension))
        let attention = try VisionRuntime.makeAttention(
            context: context, config: VisionConfig(family: family),
            usesTensorOps: false)
        #expect(attention.variant == .native72Q16)
        let commandBuffer = try #require(context.queue.makeCommandBuffer())
        attention.encode(
            commandBuffer: commandBuffer,
            q: try buffer(q), k: try buffer(k), v: try buffer(v),
            output: output, sequenceLength: length, numHeads: heads)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        #expect(commandBuffer.error == nil)

        let actual = Quantization.bf16ToFloat(
            output.contents().bindMemory(to: UInt16.self, capacity: q.count)[0])
        // softmax([s, -s]) dot [1, -1] == tanh(s)
        #expect(abs(actual - tanh(scoreScale)) < 0.01)
        #expect(abs(actual - tanh(1)) > 0.5,
                "the Qwen path accidentally used the legacy Gemma scale")
    }

    /// 5 fits one 64-key tile; 200 spans four tiles and is the only case that
    /// exercises the online rescale between tiles.
    @Test(arguments: [5, 200])
    func onlineAttentionMatchesFP32Reference(length: Int) throws {
        let context = try MetalContext()
        let heads = 2
        let dimension = VisionAttention.headDimension
        var q = [Float](repeating: 0, count: length * heads * dimension)
        var k = q
        var v = q
        for index in q.indices {
            q[index] = Float((index * 13) % 17 - 8) / 32
            k[index] = Float((index * 7) % 19 - 9) / 32
            v[index] = Float((index * 5) % 23 - 11) / 16
        }
        func make(_ values: [Float]) throws -> MTLBuffer {
            let bits = values.map(Quantization.bf16Bits)
            return try #require(context.device.makeBuffer(
                bytes: bits, length: bits.count * MemoryLayout<UInt16>.stride,
                options: .storageModeShared))
        }
        let qBuffer = try make(q)
        let kBuffer = try make(k)
        let vBuffer = try make(v)
        // Head-major [head][row][80] copies for the fused layout, which reads the
        // padding the projections would otherwise have written.
        let padded = VisionAttention.paddedHeadDimension
        func makePadded(_ values: [Float]) throws -> MTLBuffer {
            var laid = [Float](repeating: 0, count: heads * length * padded)
            for row in 0..<length {
                for head in 0..<heads {
                    for d in 0..<dimension {
                        laid[(head * length + row) * padded + d] =
                            values[(row * heads + head) * dimension + d]
                    }
                }
            }
            return try make(laid)
        }
        let paddedQBuffer = try makePadded(q)
        let paddedKBuffer = try makePadded(k)
        let paddedVBuffer = try makePadded(v)
        let output = try #require(context.device.makeBuffer(
            length: q.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared))

        // The native kernel every Mac can run, and the MPP kernel tensor-ops
        // Macs run for the Gemma tower.
        var tensorOpsChoices = [false]
        if visionMPPTensorOpsAvailable { tensorOpsChoices.append(true) }
        for usesTensorOps in tensorOpsChoices {
            let attention = try VisionAttention(
                context: context, usesTensorOps: usesTensorOps)
            #expect(attention.usesFusedPaddedLayout == usesTensorOps)
            let fused = attention.usesFusedPaddedLayout
            let commandBuffer = try #require(context.queue.makeCommandBuffer())
            attention.encode(commandBuffer: commandBuffer,
                             q: fused ? paddedQBuffer : qBuffer,
                             k: fused ? paddedKBuffer : kBuffer,
                             v: fused ? paddedVBuffer : vBuffer,
                             output: output,
                             sequenceLength: length, numHeads: heads,
                             inputRowStride: fused ? length : 0)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            #expect(commandBuffer.error == nil)

            let actualBits = output.contents().bindMemory(
                to: UInt16.self, capacity: q.count)
            for query in 0..<length {
                for head in 0..<heads {
                    var scores = [Float](repeating: 0, count: length)
                    for key in 0..<length {
                        for d in 0..<dimension {
                            scores[key] += q[(query * heads + head) * dimension + d]
                                * k[(key * heads + head) * dimension + d]
                        }
                    }
                    let maximum = scores.max()!
                    let weights = scores.map { exp($0 - maximum) }
                    let denominator = weights.reduce(0, +)
                    for d in 0..<dimension {
                        var expected: Float = 0
                        for key in 0..<length {
                            expected += weights[key]
                                * v[(key * heads + head) * dimension + d]
                        }
                        expected /= denominator
                        let index = (query * heads + head) * dimension + d
                        let actual = Quantization.bf16ToFloat(actualBits[index])
                        #expect(abs(actual - expected) <= 0.02,
                                "variant=\(attention.variant) index=\(index) actual=\(actual) expected=\(expected)")
                    }
                }
            }
        }
    }
}
