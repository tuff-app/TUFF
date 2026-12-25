import Foundation
import Testing
import TUFFFormat
@testable import TUFFRepackCore

@Suite struct DeepSeekRepackPlannerTests {
    /// The value of an E4M3 code under an E8M0 exponent.
    private func decode(_ code: UInt8, _ scale: UInt8) -> Double {
        let exponent = Int(code >> 3) & 15, mantissa = Double(code & 7)
        let magnitude = exponent == 0 ? mantissa * pow(2, -9) : (8 + mantissa) * pow(2, Double(exponent - 10))
        return (code & 0x80 == 0 ? 1 : -1) * magnitude * pow(2, Double(scale) - 127)
    }

    private func convert(_ values: [Double], _ transform: RangeCopyTransform) throws -> [UInt8] {
        var bytes = values.flatMap { value -> [UInt8] in
            let bits = UInt16(Float(value).bitPattern >> 16)
            return [UInt8(bits & 0xFF), UInt8(bits >> 8)]
        }
        let count = try bytes.withUnsafeMutableBytes {
            try WriterCore.convertInPlace($0.baseAddress!, byteCount: $0.count, transform: transform)
        }
        return Array(bytes.prefix(count))
    }

    @Test func everyMXFP8CodeSurvivesTheTripThroughBF16() throws {
        // Every finite code, 32 to a group, each group holding a value of the
        // top binade so its exponent is the one the publisher would pick.
        let codes = (0..<256).map(UInt8.init).filter { $0 & 0x7F != 0x7F }
        for scale: UInt8 in [100, 113, 127, 140] {
            var values: [Double] = []
            for start in stride(from: 0, to: codes.count, by: 31) {
                var group = codes[start..<min(start + 31, codes.count)].map { decode($0, scale) }
                group += Array(repeating: 0, count: 31 - group.count) + [448 * pow(2, Double(scale) - 127)]
                values += group
            }
            let weights = try convert(values, .bf16MXFP8Weights)
            let scales = try convert(values, .bf16MXFP8Scales)
            #expect(weights.count == values.count)
            #expect(scales == Array(repeating: scale, count: values.count / 32))
            for (index, value) in values.enumerated() {
                #expect(decode(weights[index], scales[index / 32]) == value)
            }
        }
    }

    @Test func aGroupOfZerosAndASmallerGroupKeepTheirValues() throws {
        let small = (0..<32).map { $0 == 5 ? -0.0048828125 : 0.00439453125 }
        let values = Array(repeating: 0.0, count: 32) + small
        let weights = try convert(values, .bf16MXFP8Weights), scales = try convert(values, .bf16MXFP8Scales)
        #expect(scales.count == 2 && weights.count == 64)
        for (index, value) in values.enumerated() {
            #expect(decode(weights[index], scales[index / 32]) == value)
        }
    }

    @Test func aValueMXFP8CannotHoldStopsTheInstall() {
        var values = Array(repeating: 1.0, count: 32)
        values[7] = 1.0078125 // 1 + 2^-7: a BF16 value between two E4M3 codes.
        #expect(throws: RepackError.self) { try convert(values, .bf16MXFP8Weights) }
        values[7] = .infinity
        #expect(throws: RepackError.self) { try convert(values, .bf16MXFP8Scales) }
    }

    @Test func planPlacesEverySectionOnAPageAndSkipsTheDrafterAndTower() throws {
        let hidden: UInt64 = 64, intermediate: UInt64 = 32, experts: UInt64 = 3
        var tensors: [SourceTensor] = [], offset: UInt64 = 0
        func add(_ name: String, _ dtype: SourceTensor.Dtype, _ shape: [UInt64]) {
            let size = shape.reduce(UInt64(dtype.elementBytes), *)
            tensors.append(SourceTensor(name: name, shardPath: "s", dtype: dtype, shape: shape,
                                        absoluteOffset: offset, sizeBytes: size))
            offset += size
        }
        add("language_model.embed.weight", .bf16, [100, hidden])
        add("language_model.head.weight", .bf16, [100, hidden])
        add("language_model.norm.weight", .bf16, [hidden])
        add("language_model.mtp.0.attn.q_norm.weight", .bf16, [hidden])
        add("vision.blocks.0.weight", .bf16, [4])
        for layer in 0..<2 {
            let prefix = "language_model.layers.\(layer)."
            add(prefix + "attn.attn_sink", .fp32, [2])
            add(prefix + "attn.wo_a.weight", .bf16, [64, 32])
            add(prefix + "attn.wo_b.weight", .u32, [hidden, 16])
            add(prefix + "attn.wo_b.scales", .u8, [hidden, 2])
            for (leaf, rows, columns) in [("w1", intermediate, hidden), ("w2", hidden, intermediate),
                                          ("w3", intermediate, hidden)] {
                add(prefix + "ffn.experts.\(leaf).weight", .u32, [experts, rows, columns / 8])
                add(prefix + "ffn.experts.\(leaf).scales", .u8, [experts, rows, columns / 32])
            }
            add(prefix + "engram.embed.weight", .u32, [UInt64(10 + layer), 8])
            add(prefix + "engram.embed.scales", .bf16, [UInt64(10 + layer), 2])
            add(prefix + "engram.embed.biases", .bf16, [UInt64(10 + layer), 2])
        }
        var arch = ArchInfo(hiddenSize: 64, intermediateSize: 32, moeIntermediateSize: 32, numHeads: 2,
            numKVHeads: 1, numFullKVHeads: 1, headDim: 32, fullHeadDim: 32, vocabSize: 100, slidingWindow: 8,
            finalLogitSoftcap: 0, ropeTheta: 1, fullRopeTheta: 1, partialRotaryFactor: 0, numLayers: 2,
            numExperts: 3, topKExperts: 1, tieWordEmbeddings: false, attentionKEqV: true,
            fullAttentionLayerMask: [0, 1], hiddenActivation: "silu")
        arch.family = .deepseekV41
        let plan = try DeepSeekRepackPlanner.plan(arch: arch, headers: [
            Safetensors.Header(path: "s", payloadBaseOffset: 0, tensors: tensors.shuffled())], outputDir: "/out")

        // A layer the model does not have, whatever its number, is an error.
        for layer in ["2", "-1", "\(Int.max)"] {
            let stray = SourceTensor(name: "language_model.layers.\(layer).attn.attn_sink", shardPath: "s", dtype: .fp32,
                                     shape: [2], absoluteOffset: offset, sizeBytes: 8)
            #expect(throws: RepackError.self) {
                try DeepSeekRepackPlanner.plan(arch: arch, headers: [
                    Safetensors.Header(path: "s", payloadBaseOffset: 0, tensors: tensors + [stray])], outputDir: "/out")
            }
        }

        #expect(plan.excludedMultimodalTensorNames
            == ["language_model.mtp.0.attn.q_norm.weight", "vision.blocks.0.weight"])
        let entries = Dictionary(uniqueKeysWithValues: plan.resident.entries.map { ($0.name, $0) })
        #expect(entries.count == 3 + 2 * 3)
        for name in ["language_model.model.embed_tokens.weight", "language_model.lm_head.weight",
                     "language_model.model.layers.0.attn.attn_sink", "language_model.model.layers.1.attn.attn_sink"] {
            let entry = try #require(entries[name])
            #expect(entry.fileOffset % 16_384 == 0)
        }
        #expect(plan.resident.totalSize % 16_384 == 0)
        let output = try #require(entries["language_model.model.layers.1.attn.wo_a.weight"])
        #expect(output.sizeBytes == 64 * 32 && output.scaleSize == 64)
        #expect(output.weightTransform == .bf16MXFP8Weights && output.scaleTransform == .bf16MXFP8Scales)

        let layer = plan.layers[1]
        #expect(layer.subTensors.map(\.role) == ["gate", "gate", "up", "up", "down", "down"])
        #expect(layer.subTensors.map(\.sourceTensor.name).filter { $0.hasSuffix("weight") }.map { String($0.dropLast(7).suffix(2)) }
            == ["w1", "w3", "w2"])
        #expect(layer.subTensors.map(\.offsetInExpertBlob) == [0, 1024, 1088, 2112, 2176, 3200])
        #expect(layer.expertStride == 16_384)

        let table = try #require(plan.ngramTable)
        #expect(table.shards.map(\.rowStart) == [0, 10] && table.shards.map(\.rowCount) == [10, 11])
        #expect(table.rowWidth == 64 && table.rowCount == 21 && table.fileSize == 21 * (32 + 8))

        // Nothing overlaps, and every planned byte has one source.
        let copies = try RangeCopyPlanner.plan(repackPlan: plan, rangeChunkBytes: 4096)
        #expect(copies.scalarCopies.reduce(UInt64(0)) { $0 + $1.destinationSize }
            == entries.values.reduce(UInt64(0)) { $0 + $1.sizeBytes + $1.scaleSize }
                + table.fileSize + 2 * experts * 3264)
    }
}
