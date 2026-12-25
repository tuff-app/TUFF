import Foundation
import TUFFFormat

/// DeepSeek V4.1 Flash, from the MLX conversion that keeps the publisher's
/// formats: MXFP8 projections (E4M3 codes, one exponent per 32), MXFP4 routed
/// experts (E2M1 codes, one exponent per 32), BF16 norms, router, embedding
/// and head, and the two Engram tables in 4-bit affine rows.
///
/// The output projection's first half is published as BF16 but holds MXFP8
/// values, so it is stored as MXFP8, which halves 2.5 GB of memory without
/// changing a value. The embedding, the head and each layer start on a page,
/// so each can be mapped, wired and released by itself.
///
/// The vision tower and the DSpark drafter are not part of this install.
enum DeepSeekRepackPlanner {
    static let sourcePrefix = "language_model."

    static func isExcluded(_ name: String) -> Bool {
        ["vision.", "aligner.", "image_", "language_model.mtp."].contains { name.hasPrefix($0) }
    }

    static func canonical(_ name: String) -> String {
        switch name {
        case "language_model.embed.weight": "language_model.model.embed_tokens.weight"
        case "language_model.head.weight": "language_model.lm_head.weight"
        default: "language_model.model." + name.dropFirst(sourcePrefix.count)
        }
    }

    /// Sorts the resident file: embedding, head and final norm, then layers in
    /// order. A new page starts whenever this changes.
    private static func section(_ name: String, layers: Int) throws -> Int {
        switch name {
        case "language_model.embed.weight": return 0
        case "language_model.head.weight", "language_model.norm.weight": return 1
        default:
            let parts = name.split(separator: ".")
            guard parts.count > 3, parts[0] == "language_model", parts[1] == "layers", let layer = Int(parts[2]),
                  (0..<layers).contains(layer) else {
                throw RepackError.configurationInvalid(detail: "unexpected DeepSeek tensor \(name)")
            }
            return 2 + layer
        }
    }

    static func plan(arch: ArchInfo, headers: [Safetensors.Header], outputDir: String,
                     sourceIdentity: String? = nil) throws -> RepackPlan {
        guard arch.family == .deepseekV41, arch.numExperts > 0, arch.hiddenSize % 32 == 0,
              arch.moeIntermediateSize % 32 == 0 else {
            throw RepackError.configurationInvalid(detail: "invalid DeepSeek architecture")
        }
        var registry: [String: SourceTensor] = [:]
        for header in headers {
            for tensor in header.tensors {
                guard registry.updateValue(tensor, forKey: tensor.name) == nil else {
                    throw RepackError.configurationInvalid(detail: "duplicate DeepSeek tensor \(tensor.name)")
                }
            }
        }
        func tensor(_ name: String) throws -> SourceTensor {
            guard let value = registry[name] else { throw RepackError.missingTensor(name: name) }
            return value
        }
        func page(_ value: UInt64) -> UInt64 {
            (value + Layout.pageBytes - 1) / Layout.pageBytes * Layout.pageBytes
        }
        func aligned(_ value: UInt64) -> UInt64 { (value + 3) / 4 * 4 }
        func shape4(_ shape: [UInt64]) throws -> [UInt32] {
            guard (1...4).contains(shape.count), shape.allSatisfy({ $0 <= UInt64(UInt32.max) }) else {
                throw RepackError.configurationInvalid(detail: "DeepSeek tensor shape cannot be represented")
            }
            return shape.map(UInt32.init) + Array(repeating: 0, count: 4 - shape.count)
        }

        let excluded = registry.keys.filter(isExcluded).sorted()
        let isTable: (String) -> Bool = { $0.contains(".engram.embed.") }
        let isExpert: (String) -> Bool = { $0.contains(".ffn.experts.") }
        let bases = try registry.keys.filter {
            !isExcluded($0) && !isTable($0) && !isExpert($0) && !$0.hasSuffix(".scales")
        }.map { (section: try section($0, layers: arch.numLayers), name: $0) }.sorted { ($0.section, $0.name) < ($1.section, $1.name) }

        var names: [UInt8] = [], nameOffsets: [UInt32] = []
        for base in bases {
            nameOffsets.append(UInt32(names.count))
            names.append(contentsOf: canonical(base.name).utf8)
        }
        let indexSize = page(UInt64(GTurboBinary.indexHeaderBytes
            + bases.count * GTurboBinary.indexEntryBytes + names.count))
        var offset = indexSize, entries: [ResidentEntry] = [], previous = -1
        for (section, name) in bases {
            if section != previous { offset = page(offset); previous = section }
            let weight = try tensor(name)
            offset = aligned(offset)
            let start = offset
            if name.hasSuffix(".attn.wo_a.weight") {
                guard weight.dtype == .bf16, weight.shape.count == 2, weight.shape[1] % 32 == 0 else {
                    throw RepackError.shapeMismatch(name: name, detail: "expected a BF16 output projection")
                }
                let codes = weight.sizeBytes / 2, scales = weight.sizeBytes / 64
                offset = start + codes + scales
                entries.append(ResidentEntry(name: canonical(name), dtype: GTurboFormatV1.DType.u32.rawValue,
                    logicalShape4: try shape4(weight.shape), fileOffset: start, sizeBytes: codes,
                    scaleOffset: start + codes, scaleSize: scales, biasOffset: 0, biasSize: 0,
                    quantSpec: QuantSpec(bits: 8, groupSize: 32), sourceWeight: weight, sourceScales: weight,
                    sourceBiases: nil, weightTransform: .bf16MXFP8Weights, scaleTransform: .bf16MXFP8Scales))
            } else if weight.dtype == .u32 {
                let scale = try tensor(String(name.dropLast(".weight".count)) + ".scales")
                guard name.hasSuffix(".weight"), weight.shape.count == 2, scale.dtype == .u8,
                      scale.shape == [weight.shape[0], weight.shape[1] / 8], weight.shape[1] % 8 == 0 else {
                    throw RepackError.shapeMismatch(name: name, detail: "invalid DeepSeek MXFP8 companion")
                }
                offset = start + weight.sizeBytes + scale.sizeBytes
                entries.append(ResidentEntry(name: canonical(name), dtype: GTurboFormatV1.DType.u32.rawValue,
                    logicalShape4: try shape4([weight.shape[0], weight.shape[1] * 4]), fileOffset: start,
                    sizeBytes: weight.sizeBytes, scaleOffset: start + weight.sizeBytes, scaleSize: scale.sizeBytes,
                    biasOffset: 0, biasSize: 0, quantSpec: QuantSpec(bits: 8, groupSize: 32),
                    sourceWeight: weight, sourceScales: scale, sourceBiases: nil))
            } else {
                let dtype: GTurboFormatV1.DType
                switch weight.dtype {
                case .bf16: dtype = .bf16
                case .fp32: dtype = .fp32
                default: throw RepackError.dtypeMismatch(name: name, detail: "expected BF16, FP32 or packed U32")
                }
                offset = start + weight.sizeBytes
                entries.append(ResidentEntry(name: canonical(name), dtype: dtype.rawValue,
                    logicalShape4: try shape4(weight.shape), fileOffset: start, sizeBytes: weight.sizeBytes,
                    scaleOffset: 0, scaleSize: 0, biasOffset: 0, biasSize: 0, quantSpec: nil,
                    sourceWeight: weight, sourceScales: nil, sourceBiases: nil))
            }
        }
        // Every section can then be mapped as whole pages.
        let residentEnd = page(offset)
        let resident = ResidentFilePlan(path: (outputDir as NSString).appendingPathComponent("model_weights.bin"),
            entries: entries, stringTable: names, stringTableOffsets: nameOffsets,
            indexSize: indexSize, residentSize: residentEnd - indexSize)

        let experts = UInt64(arch.numExperts)
        let hidden = UInt64(arch.hiddenSize), intermediate = UInt64(arch.moeIntermediateSize)
        var layers: [LayerFilePlan] = []
        for layer in 0..<arch.numLayers {
            let base = "\(sourcePrefix)layers.\(layer).ffn.experts."
            var slices: [PerExpertTensorSlice] = [], cursor: UInt64 = 0
            for (role, leaf, rows, columns) in [("gate", "w1", intermediate, hidden),
                                                ("up", "w3", intermediate, hidden),
                                                ("down", "w2", hidden, intermediate)] {
                let w = try tensor(base + leaf + ".weight"), s = try tensor(base + leaf + ".scales")
                guard w.dtype == .u32, s.dtype == .u8, w.shape == [experts, rows, columns / 8],
                      s.shape == [experts, rows, columns / 32] else {
                    throw RepackError.shapeMismatch(name: base + leaf, detail: "invalid DeepSeek expert dimensions")
                }
                for (component, source, logical, dtype, bits) in [
                    ("weights", w, [rows, columns], GTurboFormatV1.DType.u32.rawValue, Optional(4)),
                    ("scales", s, [rows, columns / 32], SourceTensor.Dtype.u8.rawValue, nil),
                ] {
                    let size = source.sizeBytes / experts
                    cursor = aligned(cursor)
                    slices.append(PerExpertTensorSlice(role: role, component: component, dtype: dtype,
                        logicalShape: logical, offsetInExpertBlob: cursor, sizeInExpertBlob: size,
                        sourceOffsetPerExpert: size, sourceTensor: source, bitsForWeights: bits))
                    cursor += size
                }
            }
            layers.append(LayerFilePlan(layerIndex: layer,
                path: (outputDir as NSString).appendingPathComponent(
                    "packed_experts/layer_\(String(format: "%02d", layer)).bin"),
                expertsPerLayer: arch.numExperts, expertStride: page(cursor), subTensors: slices))
        }
        return RepackPlan(arch: arch, baseMode: "mxfp4", baseGroupSize: 32, bitsOverrideCount: 0,
                          resident: resident, layers: layers,
                          ngramTable: try engramTable(registry: registry, outputDir: outputDir),
                          matchedModelID: sourceIdentity, excludedMultimodalTensorNames: excluded)
    }

    /// Both layers' tables in one file, the lower layer's rows first. Each
    /// layer is one shard, so a row of the second table is addressed as its own
    /// number plus the first table's row count.
    private static func engramTable(registry: [String: SourceTensor], outputDir: String) throws -> NgramTablePlan {
        let suffix = ".engram.embed.weight"
        let layers = registry.keys.filter { $0.hasSuffix(suffix) }
            .compactMap { Int($0.dropFirst("\(sourcePrefix)layers.".count).dropLast(suffix.count)) }.sorted()
        guard let first = layers.first else {
            throw RepackError.missingTensor(name: "\(sourcePrefix)layers.*\(suffix)")
        }
        var shards: [NgramShardPlan] = [], cursor: UInt64 = 0, rowStart: UInt64 = 0, rowWidth: UInt64 = 0
        for (index, layer) in layers.enumerated() {
            let stem = "\(sourcePrefix)layers.\(layer).engram.embed."
            guard let weight = registry[stem + "weight"], let scales = registry[stem + "scales"],
                  let biases = registry[stem + "biases"] else {
                throw RepackError.missingTensor(name: stem + "*")
            }
            guard weight.dtype == .u32, scales.dtype == .bf16, biases.dtype == .bf16, weight.shape.count == 2,
                  weight.shape[1] % 4 == 0, scales.shape == [weight.shape[0], weight.shape[1] / 4],
                  biases.shape == scales.shape, index == 0 || weight.shape[1] * 8 == rowWidth else {
                throw RepackError.shapeMismatch(name: stem + "weight", detail: "invalid 4-bit Engram table")
            }
            rowWidth = weight.shape[1] * 8
            let weightOffset = cursor, scaleOffset = weightOffset + weight.sizeBytes
            let biasOffset = scaleOffset + scales.sizeBytes
            cursor = biasOffset + biases.sizeBytes
            shards.append(NgramShardPlan(shardIndex: index, rowStart: rowStart, rowCount: weight.shape[0],
                weightOffset: weightOffset, scaleOffset: scaleOffset, biasOffset: biasOffset,
                sourceWeight: weight, sourceScales: scales, sourceBiases: biases))
            rowStart += weight.shape[0]
        }
        return NgramTablePlan(
            path: (outputDir as NSString).appendingPathComponent(RepackPlanner.ngramTableFileName),
            layerIndex: first, rowWidth: Int(rowWidth), groupSize: 32, rowCount: rowStart,
            shards: shards, fileSize: cursor)
    }
}
