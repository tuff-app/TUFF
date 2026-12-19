import Foundation
import TUFFRuntimeDescriptions

/// Reads an mlx-lm conversion of a Qwen4 checkpoint as the mlx-vlm layout the
/// Qwen3.8 Flash Next installer and runtime already use.
///
/// The two conversions hold the same weights under different conventions:
///
/// - Names drop the `language_model.` prefix (`model.layers...`, `lm_head`)
///   and the vision tower sits under `model.vision_tower.`.
/// - The n-gram table is one tensor per head (`ngram_embedding.<h>`), each
///   with its own prime row count, instead of equal `shards.<i>`. Laid end to
///   end in head order they are the same table, so each head becomes a shard.
/// - Each layer's `block_inject_weight` rows are appended to
///   `input_mix_weight_down`. Quantized rows are independent, so the two are
///   byte ranges of one tensor and split back apart here without conversion.
/// - Norms the reference applies as `1 + w` are stored as `1 + w`.
/// - The router stays BF16 and the shared-expert gate is 4-bit, where the
///   runtime takes both as 8-bit affine.
///
/// The hash constants the n-gram table is indexed by are dropped too; the
/// runtime derives them instead (`NgramEmbeddingConfig.storesHashConstants`).
enum Qwen4MLXSourceAdapter {
    enum ResidentTreatment: Equatable {
        case normMinusOne
        case quantizeBF16ToQ8
        case widenQ4ToQ8
    }

    struct Adapted {
        let registry: [String: SourceTensor]
        let treatments: [String: ResidentTreatment]
    }

    /// Norms stored as `1 + w` by mlx-lm (its `_FOLD_ONE` list). The gated
    /// DeltaNet output norm, `linear_attn.norm`, is not one of them.
    static let foldedNormSuffixes = [
        ".q_layernorm.weight", ".k_layernorm.weight",
        ".q_norm.weight", ".k_norm.weight",
        ".hc_norm.weight",
        ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight",
    ]

    /// Whether a registry is in the mlx-lm layout this adapter reads.
    static func applies(to registry: [String: SourceTensor], arch: ArchInfo) -> Bool {
        arch.family == .qwen4Exp
            && registry["model.embed_tokens.weight"] != nil
            && !registry.keys.contains { $0.hasPrefix("language_model.") }
    }

    static func adapt(registry source: [String: SourceTensor],
                      arch: ArchInfo) throws -> Adapted {
        let lowRank = UInt64(arch.hyperConnectionLowRank)
        let streams = UInt64(arch.hyperConnectionStreamCount)
        guard lowRank > 0, streams > 0 else {
            throw RepackError.configurationInvalid(
                detail: "Qwen4 MLX source needs hyper-connection dimensions")
        }
        var registry: [String: SourceTensor] = [:]
        var treatments: [String: ResidentTreatment] = [:]
        func insert(_ tensor: SourceTensor) throws {
            guard registry.updateValue(tensor, forKey: tensor.name) == nil else {
                throw RepackError.configurationInvalid(
                    detail: "two source tensors map to \(tensor.name)")
            }
        }

        for tensor in source.values {
            var name = try canonicalName(tensor.name)
            name = ngramShardName(name)
            let renamed = SourceTensor(name: name, shardPath: tensor.shardPath,
                                       dtype: tensor.dtype, shape: tensor.shape,
                                       absoluteOffset: tensor.absoluteOffset,
                                       sizeBytes: tensor.sizeBytes)

            if name.contains(".layers."),
               name.contains("_hyper_connection.input_mix_weight_down.") {
                guard renamed.shape.count == 2, renamed.shape[0] == lowRank + streams,
                      renamed.sizeBytes % renamed.shape[0] == 0 else {
                    throw RepackError.shapeMismatch(name: tensor.name, detail:
                        "expected \(lowRank + streams) rows: the mix down with the block inject appended")
                }
                let rowBytes = renamed.sizeBytes / renamed.shape[0]
                let leaf = String(name[name.range(of: "input_mix_weight_down.")!.upperBound...])
                let module = String(name[..<name.range(of: "input_mix_weight_down.")!.lowerBound])
                try insert(SourceTensor(
                    name: name, shardPath: renamed.shardPath, dtype: renamed.dtype,
                    shape: [lowRank, renamed.shape[1]],
                    absoluteOffset: renamed.absoluteOffset,
                    sizeBytes: lowRank * rowBytes))
                try insert(SourceTensor(
                    name: module + "block_inject_weight." + leaf,
                    shardPath: renamed.shardPath, dtype: renamed.dtype,
                    shape: [streams, renamed.shape[1]],
                    absoluteOffset: renamed.absoluteOffset + lowRank * rowBytes,
                    sizeBytes: streams * rowBytes))
                continue
            }

            if foldedNormSuffixes.contains(where: name.hasSuffix) {
                guard renamed.dtype == .bf16 else {
                    throw RepackError.dtypeMismatch(name: tensor.name, detail: "expected a BF16 norm")
                }
                treatments[name] = .normMinusOne
            } else if name.hasSuffix(".mlp.gate.weight") {
                guard renamed.dtype == .bf16, renamed.shape.count == 2,
                      renamed.shape[1] % 64 == 0 else {
                    throw RepackError.dtypeMismatch(name: tensor.name,
                        detail: "expected a BF16 router with 64-aligned rows")
                }
                treatments[name] = .quantizeBF16ToQ8
            } else if name.hasSuffix(".mlp.shared_expert_gate.weight") {
                guard renamed.dtype == .u32 else {
                    throw RepackError.dtypeMismatch(name: tensor.name,
                        detail: "expected a packed shared-expert gate")
                }
                treatments[name] = .widenQ4ToQ8
            }
            try insert(renamed)
        }
        return Adapted(registry: registry, treatments: treatments)
    }

    /// The modules a source module's tensors belong to after `adapt`, which is
    /// what a per-module bit width has to be looked up by. A mix down is also
    /// the block inject split from it.
    static func adaptedModules(_ module: String) -> [String] {
        guard let canonical = try? canonicalName(module + ".weight") else { return [module] }
        let name = String(ngramShardName(canonical).dropLast(".weight".count))
        let mixDown = "_hyper_connection.input_mix_weight_down"
        guard name.contains(".layers."), name.hasSuffix(mixDown) else { return [name] }
        return [name, String(name.dropLast("input_mix_weight_down".count)) + "block_inject_weight"]
    }

    private static func canonicalName(_ name: String) throws -> String {
        if name.hasPrefix("model.vision_tower.") {
            return String(name.dropFirst("model.".count))
        }
        if name.hasPrefix("model.") || name.hasPrefix("lm_head.") {
            return "language_model." + name
        }
        throw RepackError.unknownTensorPrefix(name: name)
    }

    /// `...ngram_embedding.<h>.<leaf>` to `...ngram_embedding.shards.<h>.<leaf>`.
    private static func ngramShardName(_ name: String) -> String {
        guard let range = name.range(of: ".ngram_embedding.") else { return name }
        let tail = name[range.upperBound...]
        guard let dot = tail.firstIndex(of: "."), Int(tail[..<dot]) != nil else { return name }
        return String(name[..<range.upperBound]) + "shards." + tail
    }
}
