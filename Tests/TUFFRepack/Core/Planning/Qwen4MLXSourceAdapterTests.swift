import Foundation
import Testing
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
}
