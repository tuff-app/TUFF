import Foundation
import Testing
import TUFFRuntimeDescriptions
@testable import TUFFRepackCore

@Suite struct Qwen4MLXSourceAdapterTests {
    /// The pinned mlx-community config, reduced to the keys the loader reads.
    private func pinnedConfig() -> [String: Any] {
        var layerTypes = [String](repeating: "linear_attention", count: 40)
        for i in stride(from: 3, to: 40, by: 4) { layerTypes[i] = "full_attention" }
        return [
            "model_type": "qwen4_moe",
            "text_config": [
                "model_type": "qwen4_moe_text",
                "eos_token_id": 248_044,
                "hidden_size": 2_048,
                "shared_expert_intermediate_size": 512,
                "moe_intermediate_size": 512,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248_320,
                "num_hidden_layers": 40,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "tie_word_embeddings": false,
                "hidden_act": "silu",
                "layer_types": layerTypes,
                "rope_parameters": ["rope_theta": 10_000_000, "partial_rotary_factor": 0.25],
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "hc_count": 4,
                "hc_lowrank": 256,
                "ple_layer_ids": [2],
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ngram_vocab_size_base": 10_000_000,
                "split_ngram_parts": 128,
                "ple_embed_dim": 2_048,
                "ple_conv_kernel_size": 4,
                "indexer_budget": 2_048,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": 128,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
            ] as [String: Any],
        ]
    }

    private func arch() throws -> ArchInfo {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-qwen4-config-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("config.json")
        try JSONSerialization.data(withJSONObject: pinnedConfig()).write(to: url)
        return try ArchInfo.load(configPath: url.path)
    }

    @Test func configParsesAsQwen4WithOneShardPerHead() throws {
        let arch = try arch()
        #expect(arch.family == .qwen4Exp)
        #expect(arch.variant == .qwen4_35B_A3B)
        #expect(arch.hyperConnectionLowRank == 256)
        #expect(arch.ngramHeads == 16)
        #expect(arch.ngramShardCount == 16)
        #expect(arch.ngramEmbedDim == 2_048)
    }

    private func tensor(_ name: String, _ dtype: SourceTensor.Dtype, _ shape: [UInt64],
                        offset: UInt64 = 1_000) -> SourceTensor {
        let elementBytes: UInt64 = dtype == .u32 ? 4 : 2
        return SourceTensor(name: name, shardPath: "/s", dtype: dtype, shape: shape,
                            absoluteOffset: offset, sizeBytes: shape.reduce(1, *) * elementBytes)
    }

    @Test func adapterRenamesSplitsAndMarksConversions() throws {
        let arch = try arch()
        let mix = tensor("model.layers.3.attn_hyper_connection.input_mix_weight_down.weight",
                         .u32, [260, 1_024])
        let source = [
            tensor("model.embed_tokens.weight", .u32, [248_320, 256]),
            tensor("lm_head.weight", .u32, [248_320, 256]),
            tensor("model.vision_tower.blocks.0.attn.qkv.weight", .bf16, [3_456, 1_152]),
            tensor("model.layers.1.ple.ple_embedding.ngram_embedding.7.weight", .u32, [10_000_189, 16]),
            mix,
            tensor("model.layers.3.self_attn.q_norm.weight", .bf16, [256]),
            tensor("model.layers.3.linear_attn.norm.weight", .bf16, [128]),
            tensor("model.layers.3.mlp.gate.weight", .bf16, [256, 2_048]),
            tensor("model.layers.3.mlp.shared_expert_gate.weight", .u32, [1, 256]),
        ]
        #expect(Qwen4MLXSourceAdapter.applies(
            to: Dictionary(uniqueKeysWithValues: source.map { ($0.name, $0) }), arch: arch))
        let adapted = try Qwen4MLXSourceAdapter.adapt(
            registry: Dictionary(uniqueKeysWithValues: source.map { ($0.name, $0) }), arch: arch)
        let names = Set(adapted.registry.keys)
        #expect(names.contains("language_model.model.embed_tokens.weight"))
        #expect(names.contains("language_model.lm_head.weight"))
        #expect(names.contains("vision_tower.blocks.0.attn.qkv.weight"))
        #expect(names.contains("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.7.weight"))

        let prefix = "language_model.model.layers.3.attn_hyper_connection."
        let down = try #require(adapted.registry[prefix + "input_mix_weight_down.weight"])
        let inject = try #require(adapted.registry[prefix + "block_inject_weight.weight"])
        #expect(down.shape == [256, 1_024])
        #expect(down.absoluteOffset == mix.absoluteOffset)
        #expect(inject.shape == [4, 1_024])
        #expect(inject.absoluteOffset == mix.absoluteOffset + 256 * 4_096)
        #expect(down.sizeBytes + inject.sizeBytes == mix.sizeBytes)

        let layer = "language_model.model.layers.3."
        #expect(adapted.treatments[layer + "self_attn.q_norm.weight"] == .normMinusOne)
        #expect(adapted.treatments[layer + "linear_attn.norm.weight"] == nil)
        #expect(adapted.treatments[layer + "mlp.gate.weight"] == .quantizeBF16ToQ8)
        #expect(adapted.treatments[layer + "mlp.shared_expert_gate.weight"] == .widenQ4ToQ8)
    }

    @Test func mlxLayoutBitOverridesFollowRenamedTensors() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-qwen4-mlx-overrides-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var layerTypes = [String](repeating: "linear_attention", count: 40)
        for i in stride(from: 3, to: 40, by: 4) { layerTypes[i] = "full_attention" }
        let gateKey = "model.layers.3.mlp.shared_expert_gate"
        var quantization: [String: Any] = [
            "bits": 3, "group_size": 64, "mode": "affine",
            gateKey: ["bits": 4, "group_size": 64],
        ]
        for shard in 0..<16 {
            quantization["model.layers.1.ple.ple_embedding.ngram_embedding.\(shard)"] =
                ["bits": 4, "group_size": 64]
        }
        let config: [String: Any] = [
            "model_type": "qwen4_moe",
            "quantization": quantization,
            "text_config": [
                "model_type": "qwen4_moe_text",
                "eos_token_id": 248_044,
                "hidden_size": 2_048,
                "shared_expert_intermediate_size": 512,
                "moe_intermediate_size": 512,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248_320,
                "num_hidden_layers": 40,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "tie_word_embeddings": false,
                "hidden_act": "silu",
                "layer_types": layerTypes,
                "rope_parameters": ["rope_theta": 10_000_000, "partial_rotary_factor": 0.25],
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "hc_count": 4,
                "hc_lowrank": 256,
                "ple_layer_ids": [2],
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ngram_vocab_size_base": 10_000_000,
                "split_ngram_parts": 128,
                "ple_embed_dim": 2_048,
                "ple_conv_kernel_size": 4,
                "indexer_budget": 2_048,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": 128,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
            ] as [String: Any],
        ]
        let configPath = root.appendingPathComponent("config.json")
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys]).write(to: configPath)
        let arch = try ArchInfo.load(configPath: configPath.path)

        var tensors: [SourceTensor] = []
        func add(_ base: String, _ suffix: String, _ dtype: SourceTensor.Dtype,
                 _ shape: [UInt64], _ offset: UInt64, _ size: UInt64) {
            tensors.append(SourceTensor(name: base + suffix, shardPath: "s.safetensors",
                                        dtype: dtype, shape: shape,
                                        absoluteOffset: offset, sizeBytes: size))
        }
        add("model.embed_tokens", ".weight", .bf16, [1, 1], 0, 2)
        add(gateKey, ".weight", .u32, [1, 192], 4, 768)
        add(gateKey, ".scales", .bf16, [1, 32], 772, 64)
        add(gateKey, ".biases", .bf16, [1, 32], 836, 64)
        var offset: UInt64 = 1_024
        let headRows = NgramEmbeddingConfig(
            layer: arch.ngramLayer, ngramSize: arch.ngramSize, heads: arch.ngramHeads,
            headsPerNgram: arch.ngramHeadsPerNgram, vocabSizeBase: arch.ngramVocabSizeBase,
            shardCount: arch.ngramShardCount, embedDim: arch.ngramEmbedDim,
            convKernelSize: arch.ngramConvKernelSize, eosTokenID: Int32(arch.ngramEosTokenID))
            .derivedHashConstants(unigramVocabSize: arch.vocabSize).headVocabSizes
        for shard in 0..<16 {
            let rows = UInt64(headRows[shard])
            let base = "model.layers.1.ple.ple_embedding.ngram_embedding.\(shard)"
            let weightSize = rows * 16 * 4
            add(base, ".weight", .u32, [rows, 16], offset, weightSize)
            offset += weightSize
            add(base, ".scales", .bf16, [rows, 2], offset, rows * 2 * 2)
            offset += rows * 2 * 2
            add(base, ".biases", .bf16, [rows, 2], offset, rows * 2 * 2)
            offset += rows * 2 * 2
        }
        let index: [String: Any] = [
            "metadata": ["format": "mlx"],
            "weight_map": Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0.shardPath) }),
        ]
        try JSONSerialization.data(withJSONObject: index, options: [.sortedKeys])
            .write(to: root.appendingPathComponent("model.safetensors.index.json"))
        let meta = try IndexLoader.load(snapshotDir: root.path)
        let header = Safetensors.Header(path: "s.safetensors", payloadBaseOffset: 0, tensors: tensors)
        let plan = try RepackPlanner.plan(
            meta: meta, arch: arch, shardHeaders: [header],
            outputDir: root.appendingPathComponent("out").path)
        #expect(plan.bitsOverrideCount == meta.bitsOverrides.count)
        let entry = try #require(plan.resident.entries.first {
            $0.name == "language_model.model.layers.3.mlp.shared_expert_gate.weight"
        })
        #expect(entry.widensQ4ToQ8)
        #expect(entry.quantSpec?.bits == 8)
        let table = try #require(plan.ngramTable)
        #expect(table.rowWidth == 128)
        #expect(table.groupSize == 64)
    }
}
