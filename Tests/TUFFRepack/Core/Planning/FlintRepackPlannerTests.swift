import Foundation
import Testing
import TUFFFormat
@testable import TUFFRepackCore

@Suite struct FlintRepackPlannerTests {
    @Test func mixedWordPackedExpertsRetainTheirWidthsAndLayerStrides() throws {
        let arch = ArchInfo(hiddenSize: 128, intermediateSize: 128, moeIntermediateSize: 128,
            numHeads: 2, numKVHeads: 1, numFullKVHeads: 1, headDim: 32, fullHeadDim: 32,
            vocabSize: 64, slidingWindow: 4, finalLogitSoftcap: 0, ropeTheta: 10000,
            fullRopeTheta: 10000, partialRotaryFactor: 1, numLayers: 4, numExperts: 2,
            topKExperts: 1, tieWordEmbeddings: false, attentionKEqV: false,
            fullAttentionLayerMask: [1, 1, 0, 0], hiddenActivation: "silu")
        var tensors: [SourceTensor] = []
        var offset: UInt64 = 0
        func append(_ name: String, _ dtype: SourceTensor.Dtype, _ shape: [UInt64]) {
            let size = shape.reduce(UInt64(dtype.elementBytes), *)
            tensors.append(SourceTensor(name: name, shardPath: "fixture", dtype: dtype,
                                        shape: shape, absoluteOffset: offset, sizeBytes: size))
            offset += size
        }
        append("model.embed_tokens.weight", .u32, [64, 16])
        append("model.embed_tokens.scales", .bf16, [64, 1])
        append("model.embed_tokens.biases", .bf16, [64, 1])
        for layer in 2...3 {
            for role in ["gate", "up", "down"] {
                let stem = "model.layers.\(layer).mlp.switch_mlp.\(role)_proj"
                append(stem + ".weight", .u32, [2, 128, layer == 2 ? 32 : 16])
                append(stem + ".scales", .bf16, [2, 128, 2])
                append(stem + ".biases", .bf16, [2, 128, 2])
            }
        }
        let header = Safetensors.Header(path: "fixture", payloadBaseOffset: 0, tensors: tensors)
        let plan = try FlintRepackPlanner.plan(arch: arch, headers: [header], outputDir: "/tmp/flint")
        #expect(throws: (any Error).self) {
            try FlintRepackPlanner.plan(arch: arch, headers: [header], outputDir: "/tmp/flint",
                                        declaredQuantization: [:])
        }
        #expect(plan.resident.entries[0].quantSpec?.bits == 8)
        #expect(plan.layers[2].subTensors[0].bitsForWeights == 8)
        #expect(plan.layers[3].subTensors[0].bitsForWeights == 4)
        #expect(plan.layers[2].expertStride > plan.layers[3].expertStride)
        let layout = try GTurboPackedExpertsLayoutCodec.decode(
            GTurboJSON.encodeLayout(plan: plan, expertStride: plan.layers[2].expertStride))
        try GTurboV1StructuralValidator.crossValidate(manifestNumLayers: 4, manifestExpertsPerLayer: 2,
            manifestExpertStride: plan.layers[2].expertStride,
            manifestFileSizes: ["packed_experts/layer_02.bin": plan.layers[2].fileSize,
                                "packed_experts/layer_03.bin": plan.layers[3].fileSize],
            layout: layout, densePrefixLayers: 2)
        #expect(throws: (any Error).self) {
            try GTurboV1StructuralValidator.crossValidate(manifestNumLayers: 4, manifestExpertsPerLayer: 2,
                manifestExpertStride: plan.layers[2].expertStride,
                manifestFileSizes: ["packed_experts/layer_02.bin": plan.layers[2].fileSize,
                                    "packed_experts/layer_03.bin": plan.layers[3].fileSize],
                layout: layout)
        }
    }
}
