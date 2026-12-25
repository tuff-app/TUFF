import Foundation
@testable import TUFFEngine
import TUFFFormat
@testable import TUFFRepackCore
import TUFFValidationSupport

/// A small DeepSeek V4.1: random weights in the published checkpoint's
/// layout, put through the real install plan. Eight layers cover every kind
/// the model has: window only, pooled in pairs, pooled one to one, index
/// layers with keys of their own and without, and both Engram tables. The
/// index keeps 8 positions out of at most 4 blocks of 4, so a sequence of a
/// few dozen tokens already picks blocks and then positions within them.
enum DeepSeekToySynthetic {
    static let config = ArchConfig(
        hiddenSize: 128, intermediateSize: 128, moeIntermediateSize: 128,
        numHeads: 8, numKVHeads: 1, numFullKVHeads: 1, headDim: 64, fullHeadDim: 64,
        vocabSize: 64, slidingWindow: 8, finalLogitSoftcap: 0,
        ropeTheta: 10_000, fullRopeTheta: 160_000, partialRotaryFactor: 0.25,
        numLayers: 8, numExperts: 12, topKExperts: 3, tieWordEmbeddings: false,
        attentionKEqV: true, fullAttentionLayerMask: [0, 0, 1, 1, 1, 1, 1, 1],
        hiddenActivation: "silu", family: .deepseekV41, variant: .deepseekV41Flash,
        feedForwardKind: .mixtureOfExperts, attentionScale: 0.125,
        embeddingScaledBySqrtHidden: false, routerScaled: false, ffnSandwichNorms: false,
        sharedExpertGated: false, attentionSinks: true,
        yarnRope: YaRNRopeConfig(originalContextLength: 64, scalingFactor: 16, betaFast: 32, betaSlow: 1),
        swigluLimit: 1.5,
        deepseek: DeepSeekConfig(
            compressRatios: [0, 0, 2, 2, 2, 1, 1, 1], kvSourceLayers: [2, 5], indexSourceLayers: [2, 4, 5, 7],
            ropeHeadDim: 16, queryRank: 128, outputRank: 32, outputGroups: 4,
            compressRopeTheta: 160_000, indexHeads: 4, indexHeadDim: 32, indexTopK: 8,
            candidateSourceLayer: 5, candidateTopBlocks: 4, candidateBlockSize: 4,
            streams: 4, sinkhornIterations: 20, hyperEpsilon: 1e-6, normEpsilon: 1e-20,
            routedScale: 1.5, engramLayers: [1, 3],
            engramRows: [53 + 59 + 61 + 67 + 71 + 73, 79 + 83 + 89 + 97 + 101 + 103],
            engramMaxNgram: 4, engramVocabBase: 50, engramHeads: 2, engramHeadDim: 64,
            engramPadToken: 2, engramCompressedVocab: 60,
            engramMultipliers: [[126_560_461_023_577_221, 7_993_216_697_310_387, 59_388_597_491_149_395, 122_192_554_057_117_089],
                                [45_461_718_510_489_333, 134_862_958_874_181_961, 17_965_265_960_519_337, 116_097_745_939_834_903]],
            draftLayers: 0, draftBlock: 0, draftNoiseToken: 0, draftTargetLayers: [], draftMarkovRank: 0,
            draftExperts: 0, draftTopK: 0))

    /// The last four tokens fold onto the first four.
    static let tokenMap: [Int32] = (0..<64).map { Int32($0 % 60) }

    /// A sequence of 60 tokens with repeats, so n-grams recur.
    static let tokens: [Int32] = {
        var generator = SplitMix64(seed: 11)
        return (0..<60).map { Int32($0 % 7 == 6 ? 5 : generator.next() % 64) }
    }()

    private struct Source {
        var bytes: [UInt8] = []
        var tensors: [SourceTensor] = []
        var generator = SplitMix64(seed: 41)

        mutating func gaussian() -> Float {
            let u = max(generator.uniform(0, 1), 1e-7), v = generator.uniform(0, 1)
            return (-2 * log(u)).squareRoot() * cos(2 * .pi * v)
        }

        private mutating func add(_ name: String, _ dtype: SourceTensor.Dtype, _ shape: [Int], _ payload: [UInt8]) {
            precondition(payload.count == shape.reduce(dtype.elementBytes, *))
            tensors.append(SourceTensor(name: "language_model." + name, shardPath: "toy", dtype: dtype,
                                        shape: shape.map(UInt64.init), absoluteOffset: UInt64(bytes.count),
                                        sizeBytes: UInt64(payload.count)))
            bytes += payload
        }

        mutating func bf16(_ name: String, _ shape: [Int], mean: Float = 0, spread: Float) {
            let payload = (0..<shape.reduce(1, *)).flatMap { _ -> [UInt8] in
                let bits = UInt16((mean + spread * gaussian()).bitPattern >> 16)
                return [UInt8(bits & 255), UInt8(bits >> 8)]
            }
            add(name, .bf16, shape, payload)
        }

        mutating func fp32(_ name: String, _ shape: [Int], mean: Float = 0, spread: Float) {
            let payload = (0..<shape.reduce(1, *)).flatMap { _ in
                withUnsafeBytes(of: mean + spread * gaussian()) { Array($0) }
            }
            add(name, .fp32, shape, payload)
        }

        /// Codes between 0.25 and 3.75 under an exponent of 2^-5 or 2^-6.
        private mutating func mxfp8Code() -> UInt8 {
            let word = generator.next()
            return UInt8(word & 0x87) | UInt8(5 + (word >> 8) % 4) << 3
        }
        private mutating func scale() -> UInt8 { UInt8(121 + generator.next() % 2) }

        mutating func mxfp8(_ name: String, rows: Int, columns: Int) {
            add(name + ".weight", .u32, [rows, columns / 4], (0..<rows * columns).map { _ in mxfp8Code() })
            add(name + ".scales", .u8, [rows, columns / 32], (0..<rows * columns / 32).map { _ in scale() })
        }

        /// The publisher stores this one matrix's MXFP8 values as BF16.
        mutating func mxfp8AsBF16(_ name: String, rows: Int, columns: Int) {
            var payload: [UInt8] = []
            for _ in 0..<rows * columns / 32 {
                let scale = Int(self.scale()) - 127
                for _ in 0..<32 {
                    let code = mxfp8Code()
                    let value = Float(8 + Int(code & 7)) * powf(2, Float(Int(code >> 3 & 15) - 10 + scale))
                    let bits = UInt16((code & 128 != 0 ? -value : value).bitPattern >> 16)
                    payload += [UInt8(bits & 255), UInt8(bits >> 8)]
                }
            }
            add(name, .bf16, [rows, columns], payload)
        }

        mutating func experts(_ name: String, count: Int, rows: Int, columns: Int) {
            add(name + ".weight", .u32, [count, rows, columns / 8],
                (0..<count * rows * columns / 2).map { _ in UInt8(truncatingIfNeeded: generator.next()) })
            add(name + ".scales", .u8, [count, rows, columns / 32],
                (0..<count * rows * columns / 32).map { _ in scale() })
        }

        mutating func table(_ name: String, rows: Int, columns: Int) {
            add(name + ".weight", .u32, [rows, columns / 8],
                (0..<rows * columns / 2).map { _ in UInt8(truncatingIfNeeded: generator.next()) })
            bf16(name + ".scales", [rows, columns / 32], mean: 0.1, spread: 0.01)
            bf16(name + ".biases", [rows, columns / 32], mean: -0.75, spread: 0.05)
        }
    }

    private static func source() -> Source {
        let ds = config.deepseek
        let hidden = config.hiddenSize, headDim = config.headDim, wide = config.numHeads * headDim
        let intermediate = config.moeIntermediateSize, low = ds.outputGroups * ds.outputRank
        var source = Source()
        source.bf16("embed.weight", [config.vocabSize, hidden], spread: 1)
        source.bf16("head.weight", [config.vocabSize, hidden], spread: 0.3)
        source.bf16("norm.weight", [hidden], mean: 1, spread: 0.2)
        for layer in 0..<config.numLayers {
            let prefix = "layers.\(layer).", attention = prefix + "attn."
            source.fp32(attention + "attn_sink", [config.numHeads], spread: 1)
            source.bf16(attention + "kv_norm.weight", [headDim], mean: 1, spread: 0.2)
            source.bf16(attention + "q_norm.weight", [ds.queryRank], mean: 1, spread: 0.2)
            source.mxfp8(attention + "wkv", rows: headDim, columns: hidden)
            source.mxfp8(attention + "wq_a", rows: ds.queryRank, columns: hidden)
            source.mxfp8(attention + "wq_b", rows: wide, columns: ds.queryRank)
            source.mxfp8AsBF16(attention + "wo_a.weight", rows: low, columns: wide / ds.outputGroups)
            source.mxfp8(attention + "wo_b", rows: hidden, columns: low)
            if ds.kvSourceLayers.contains(layer) {
                source.bf16(attention + "compressor.wkv.weight", [headDim, hidden], spread: 0.1)
                source.bf16(attention + "compressor.norm.weight", [headDim], mean: 1, spread: 0.2)
                if ds.compressRatios[layer] > 1 {
                    source.bf16(attention + "compressor.wgate.weight", [headDim, hidden], spread: 0.1)
                }
                source.bf16(attention + "indexer.wk.weight", [ds.indexHeadDim, headDim], spread: 0.1)
                source.bf16(attention + "indexer.k_norm.weight", [ds.indexHeadDim], mean: 1, spread: 0.2)
            }
            if ds.indexSourceLayers.contains(layer) {
                source.bf16(attention + "indexer.weights_proj.weight", [ds.indexHeads, hidden], spread: 0.1)
                source.mxfp8(attention + "indexer.wq_b", rows: ds.indexHeads * ds.indexHeadDim, columns: ds.queryRank)
            }
            if let index = ds.engramLayers.firstIndex(of: layer) {
                source.bf16(prefix + "engram.k_weight", [ds.streams, hidden], mean: 1, spread: 0.3)
                source.bf16(prefix + "engram.q_weight", [ds.streams, hidden], mean: 1, spread: 0.3)
                source.mxfp8(prefix + "engram.wkv", rows: (ds.streams + 1) * hidden,
                             columns: ds.engramRowsPerToken * ds.engramHeadDim)
                source.table(prefix + "engram.embed", rows: ds.engramRows[index], columns: ds.engramHeadDim)
            }
            source.bf16(prefix + "attn_norm.weight", [hidden], mean: 1, spread: 0.2)
            source.bf16(prefix + "ffn_norm.weight", [hidden], mean: 1, spread: 0.2)
            for block in ["attn", "ffn"] {
                source.fp32(prefix + "hc_\(block)_fn", [ds.streams * (ds.streams + 2), ds.streams * hidden], spread: 0.05)
                source.fp32(prefix + "hc_\(block)_base", [ds.streams * (ds.streams + 2)], spread: 0.5)
                source.fp32(prefix + "hc_\(block)_scale", [3], mean: 1, spread: 0.2)
            }
            source.bf16(prefix + "ffn.gate.weight", [config.numExperts, hidden], spread: 0.1)
            source.fp32(prefix + "ffn.gate.bias", [config.numExperts], spread: 0.05)
            for (leaf, rows, columns) in [("w1", intermediate, hidden), ("w2", hidden, intermediate),
                                          ("w3", intermediate, hidden)] {
                source.mxfp8(prefix + "ffn.shared_experts.\(leaf)", rows: rows, columns: columns)
                source.experts(prefix + "ffn.experts.\(leaf)", count: config.numExperts, rows: rows, columns: columns)
            }
        }
        return source
    }

    /// Writes the pack to a new temporary folder.
    static func write() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-deepseek-toy-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("packed_experts"),
                                                withIntermediateDirectories: true)
        let source = source()
        let plan = try DeepSeekRepackPlanner.plan(
            arch: .deepSeek(config),
            headers: [Safetensors.Header(path: "toy", payloadBaseOffset: 0, tensors: source.tensors)],
            outputDir: directory.path)
        let copies = try RangeCopyPlanner.plan(repackPlan: plan, rangeChunkBytes: 1 << 20)
        var files: [String: Data] = Dictionary(uniqueKeysWithValues: copies.expectedOutputs.map {
            ($0.relativePath, Data(count: Int($0.size)))
        })
        for copy in copies.scalarCopies {
            var chunk = Array(source.bytes[Int(copy.sourceOffset)..<Int(copy.sourceOffset + copy.size)])
            let count = try chunk.withUnsafeMutableBytes {
                try WriterCore.convertInPlace($0.baseAddress!, byteCount: $0.count, transform: copy.transform)
            }
            let relative = String(copy.destinationPath.dropFirst(directory.path.count + 1))
            let start = Int(copy.destinationOffset)
            files[relative]!.replaceSubrange(start..<start + count, with: chunk[0..<count])
        }
        let index = try ResidentWriter.encodeIndex(plan: plan.resident)
        files["model_weights.bin"]!.replaceSubrange(0..<index.count, with: index)
        files["packed_experts/layout.json"] = try GTurboJSON.encodeLayout(plan: plan, expertStride: plan.layers[0].expertStride)
        for (name, data) in files { try data.write(to: directory.appendingPathComponent(name)) }
        let manifest = try GTurboJSON.encodeManifest(
            plan: plan, modelID: "deepseek-toy", sourceSnapshotHash: "",
            files: files.keys.sorted().map { name in
                (name, .init(size: UInt64(files[name]!.count),
                             sha256: try Sha256Verifier.hashFile(at: directory.appendingPathComponent(name))))
            },
            expertsPerLayer: config.numExperts, numLayers: config.numLayers, expertStride: plan.layers[0].expertStride,
            bitWidths: .init(embedding: 16, attention: 8, router: 16, sharedExpert: 8, routedExpert: 4))
        try manifest.write(to: directory.appendingPathComponent("manifest.json"))
        return directory
    }
}
