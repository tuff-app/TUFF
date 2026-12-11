import Foundation
@testable import TUFFRepackCore

/// Small upstream repositories for the MTP head converters. The values come
/// from a 32-bit LCG so the same files can be built in Python and run through
/// Scripts/convert_*.py, whose output hashes the tests pin.
///
/// Every 2-D tensor starts with a constant row (a zero scale stored as 1) and,
/// from three rows up, a row of alternating -0 and +0 (numpy's signed-zero
/// min and max). Other values are random BF16 with some zeros of each sign.
enum MTPHeadFixtures {
    /// The commit FakeHFURLProtocol reports, also used as the reference label.
    static let commit = "cc499c86a958ea7f05cffaa91c7e7243240dabbe"

    struct LCG {
        var state: UInt32
        mutating func next() -> UInt32 {
            state = state &* 1_664_525 &+ 1_013_904_223
            return state
        }
        mutating func value() -> UInt16 {
            let r = next()
            if r % 23 == 0 { return 0x8000 }
            if r % 29 == 0 { return 0x0000 }
            return UInt16((r >> 31) << 15 | (118 + (r >> 24) % 12) << 7 | (r >> 8) & 0x7F)
        }
    }

    static func bits(_ generator: inout LCG, shape: [Int]) -> [UInt16] {
        let count = shape.reduce(1, *)
        guard shape.count > 1 else { return (0..<count).map { _ in generator.value() } }
        let cols = shape.last!, rows = count / cols
        var out: [UInt16] = []
        out.reserveCapacity(count)
        for r in 0..<rows {
            if r == 0 {
                out += Array(repeating: generator.value(), count: cols)
            } else if r == 1 && rows > 2 {
                out += (0..<cols).map { $0 % 2 == 0 ? 0x8000 : 0x0000 }
            } else {
                for _ in 0..<cols { out.append(generator.value()) }
            }
        }
        return out
    }

    /// A BF16 safetensors file with a `json.dumps` header, as gen.py writes it.
    static func safetensors(_ tensors: [(String, [Int])], _ generator: inout LCG) -> Data {
        var header = #"{"__metadata__": {"format": "pt"}"#
        var body = Data()
        for (name, shape) in tensors {
            let values = bits(&generator, shape: shape)
            let start = body.count
            for value in values { body.append(UInt8(value & 0xFF)); body.append(UInt8(value >> 8)) }
            header += ", \"\(name)\": {\"dtype\": \"BF16\", \"shape\": ["
                + shape.map(String.init).joined(separator: ", ")
                + "], \"data_offsets\": [\(start), \(body.count)]}"
        }
        header += "}"
        header += String(repeating: " ", count: (8 - header.utf8.count % 8) % 8)
        var out = Data()
        var length = UInt64(header.utf8.count).littleEndian
        withUnsafeBytes(of: &length) { out.append(contentsOf: $0) }
        out.append(Data(header.utf8))
        out.append(body)
        return out
    }

    // MARK: Gemma 4 assistant

    static let gemmaRepo = "google/gemma-test"
    static let gemmaConfig = #"{"model_type": "gemma4_assistant", "backbone_hidden_size": 96, "text_config": {"num_hidden_layers": 1, "hidden_size": 64, "intermediate_size": 64, "num_attention_heads": 2, "head_dim": 32, "global_head_dim": 64, "layer_types": ["sliding_attention"], "rms_norm_eps": 1e-06, "vocab_size": 8}}"#
    static let gemmaTensors: [(String, [Int])] = [
        ("pre_projection.weight", [4, 64]), ("post_projection.weight", [4, 64]),
        ("model.embed_tokens.weight", [8, 64]), ("model.norm.weight", [64]),
        ("masked_embedding.centroids", [4, 32]),
        ("model.layers.0.self_attn.q_proj.weight", [4, 64]),
        ("model.layers.0.self_attn.o_proj.weight", [4, 64]),
        ("model.layers.0.mlp.gate_proj.weight", [4, 64]),
        ("model.layers.0.mlp.up_proj.weight", [4, 64]),
        ("model.layers.0.mlp.down_proj.weight", [4, 64]),
        ("model.layers.0.input_layernorm.weight", [64]),
        ("model.layers.0.post_attention_layernorm.weight", [64]),
        ("model.layers.0.pre_feedforward_layernorm.weight", [64]),
        ("model.layers.0.post_feedforward_layernorm.weight", [64]),
        ("model.layers.0.self_attn.q_norm.weight", [32]),
        ("model.layers.0.layer_scalar", [1]),
    ]

    static func gemmaFiles() -> [String: Data] {
        var generator = LCG(state: 1)
        return ["config.json": Data(gemmaConfig.utf8),
                "model.safetensors": safetensors(gemmaTensors, &generator)]
    }

    // MARK: Qwen 3.5 family

    static let qwen35Repo = "Qwen/qwen-test"
    static let qwen35Config = #"{"model_type": "qwen3_5"}"#
    static var qwen35Tensors: [(String, [Int])] {
        var tensors: [(String, [Int])] = [("model.embed_tokens.weight", [4, 32]), ("mtp.fc.weight", [4, 64])]
        tensors += ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm",
                    "layers.0.input_layernorm", "layers.0.post_attention_layernorm"].map { ("mtp.\($0).weight", [32]) }
        tensors += ["q_proj", "k_proj", "v_proj", "o_proj"].map { ("mtp.layers.0.self_attn.\($0).weight", [4, 32]) }
        tensors += ["q_norm", "k_norm"].map { ("mtp.layers.0.self_attn.\($0).weight", [16]) }
        tensors += ["gate_proj", "up_proj", "down_proj"].map { ("mtp.layers.0.mlp.\($0).weight", [4, 32]) }
        return tensors
    }

    static func qwen35Files() -> [String: Data] {
        var generator = LCG(state: 2)
        return ["config.json": Data(qwen35Config.utf8),
                "model.safetensors": safetensors(qwen35Tensors, &generator)]
    }

    // MARK: Qwen 4

    static let qwen4Repo = "Qwen/qwen4-test"
    static let qwen4Config = #"{"text_config": {"hidden_size": 64, "moe_intermediate_size": 64, "num_experts": 2, "num_experts_per_tok": 1, "hc_count": 2, "hc_lowrank": 4, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "mtp": {"rope_theta": 10000000.0}, "rope_parameters": {"partial_rotary_factor": 0.25}, "rms_norm_eps": 1e-06, "vocab_size": 8, "mtp_num_hidden_layers": 1}}"#
    static let qwen4Shard1 = "model-00001-of-00002.safetensors"
    static let qwen4Shard2 = "model-00002-of-00002.safetensors"
    static let qwen4Tensors1: [(String, [Int])] = [
        ("model.norm.weight", [64]), ("mtp.fc.weight", [4, 128]), ("mtp.norm.weight", [64]),
        ("mtp.layers.0.input_layernorm.weight", [64]), ("mtp.layers.0.self_attn.q_proj.weight", [4, 64]),
    ]
    static let qwen4Tensors2: [(String, [Int])] = [
        ("mtp.layers.0.mlp.gate.weight", [2, 64]), ("mtp.layers.0.mlp.shared_expert_gate.weight", [1, 64]),
        ("mtp.layers.0.mlp.shared_expert.up_proj.weight", [4, 64]),
        ("mtp.layers.0.mlp.experts.gate_up_proj", [2, 128, 64]),
        ("mtp.layers.0.mlp.experts.down_proj", [2, 64, 64]),
    ]

    static func qwen4Files() throws -> [String: Data] {
        var generator = LCG(state: 3)
        let shard1 = safetensors(qwen4Tensors1, &generator)
        let shard2 = safetensors(qwen4Tensors2, &generator)
        var map: [String: String] = [:]
        for (name, _) in qwen4Tensors1 { map[name] = qwen4Shard1 }
        for (name, _) in qwen4Tensors2 { map[name] = qwen4Shard2 }
        let index = try JSONSerialization.data(withJSONObject: ["metadata": [:], "weight_map": map])
        return ["config.json": Data(qwen4Config.utf8), qwen4Shard1: shard1, qwen4Shard2: shard2,
                "model.safetensors.index.json": index]
    }

    static func write(_ files: [String: Data], to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        for (name, data) in files { try data.write(to: directory.appendingPathComponent(name)) }
    }

    static func temporaryDirectory(_ tag: String) -> URL {
        URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("tuff-mtp-\(tag)-\(UUID().uuidString)", isDirectory: true)
    }
}
