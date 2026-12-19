import Foundation
import Testing
@testable import TUFFRepackCore

@Suite struct RepackPlannerTests {

    @Test(arguments: [2, 3, 5, 6])
    func lowBitExpertsKeepLogicalShapeSliceSizesAndOffsets(bits: Int) throws {
        let root = temporaryRoot("low-\(bits)")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let plan = try makePlan(at: root, gate: bits, up: bits, down: bits)

        #expect(plan.layers.count == 2)
        for lp in plan.layers {
            #expect(lp.expertsPerLayer == 2)
            #expect(lp.subTensors.count == 9)

            let weightBytes = 1024 * bits
            let expected = [
                ("gate", "weights", [UInt64(64), 128], weightBytes, 0, bits),
                ("gate", "scales", [UInt64(64), 2], 256, weightBytes, nil),
                ("gate", "biases", [UInt64(64), 2], 256, weightBytes + 256, nil),
                ("up", "weights", [UInt64(64), 128], weightBytes, weightBytes + 512, bits),
                ("up", "scales", [UInt64(64), 2], 256, 2 * weightBytes + 512, nil),
                ("up", "biases", [UInt64(64), 2], 256, 2 * weightBytes + 768, nil),
                ("down", "weights", [UInt64(128), 64], weightBytes, 2 * weightBytes + 1024, bits),
                ("down", "scales", [UInt64(128), 1], 256, 3 * weightBytes + 1024, nil),
                ("down", "biases", [UInt64(128), 1], 256, 3 * weightBytes + 1280, nil),
            ]
            for (i, want) in expected.enumerated() {
                let slice = lp.subTensors[i]
                #expect(slice.role == want.0)
                #expect(slice.component == want.1)
                #expect(slice.logicalShape == want.2)
                #expect(slice.sizeInExpertBlob == UInt64(want.3))
                #expect(slice.offsetInExpertBlob == UInt64(want.4))
                #expect(slice.sourceOffsetPerExpert == slice.sizeInExpertBlob)
                #expect(slice.bitsForWeights == want.5)
            }
            #expect(lp.expertStride == roundUp(3 * UInt64(weightBytes) + 1536))
        }
    }

    // 8-bit routed experts used to plan here too. Nothing but Flint reads
    // them, so they are refused now (BitWidthWideningTests).
    @Test(arguments: [4])
    func fourBitKeepsLegacyLayout(bits: Int) throws {
        let root = temporaryRoot("legacy-\(bits)")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let plan = try makePlan(at: root, gate: bits, up: bits, down: bits)
        let lp = try #require(plan.layers.first)
        let weightBytes = 1024 * bits

        #expect(lp.subTensors[0].logicalShape == [64, 128])
        #expect(lp.subTensors[0].sizeInExpertBlob == UInt64(weightBytes))
        #expect(lp.subTensors[0].offsetInExpertBlob == 0)
        #expect(lp.subTensors[1].offsetInExpertBlob == UInt64(weightBytes))
        #expect(lp.subTensors[2].offsetInExpertBlob == UInt64(weightBytes + 256))
        #expect(lp.subTensors[3].logicalShape == [64, 128])
        #expect(lp.subTensors[3].sizeInExpertBlob == UInt64(weightBytes))
        #expect(lp.subTensors[3].offsetInExpertBlob == UInt64(weightBytes + 512))
        #expect(lp.subTensors[6].logicalShape == [128, 64])
        #expect(lp.subTensors[6].sizeInExpertBlob == UInt64(weightBytes))
        #expect(lp.subTensors[6].offsetInExpertBlob == UInt64(2 * weightBytes + 1024))
        #expect(lp.subTensors[6].bitsForWeights == bits)
        #expect(lp.expertStride == roundUp(3 * UInt64(weightBytes) + 1536))
    }

    @Test func packedWidthThatDoesNotDivideIsRejected() throws {
        let root = temporaryRoot("indivisible")
        defer { try? FileManager.default.removeItem(atPath: root) }
        var caught: RepackError?
        do {
            _ = try makePlan(at: root, gate: 3, up: 3, down: 3, downPackedOverride: 193)
        } catch let error as RepackError {
            caught = error
        }
        let error = try #require(caught)
        guard case .shapeMismatch(let name, let detail) = error else {
            Issue.record("expected shapeMismatch, got \(error)")
            return
        }
        #expect(name.contains(".switch_mlp.down_proj"))
        #expect(detail.contains("3 bits"))
        #expect(detail.contains("193"))
    }

    /// A header can name a width whose logical size no longer fits the
    /// manifest's 32-bit dimensions, with no payload behind it.
    @Test func aDimensionTooLargeForTheManifestIsRejected() throws {
        #expect(try RepackPlanner.padTo4([8, 16], name: "w") == [8, 16, 0, 0])
        #expect(try RepackPlanner.padTo4([0, UInt64(UInt32.max)], name: "w") == [0, UInt32.max, 0, 0])
        #expect(throws: RepackError.self) {
            _ = try RepackPlanner.padTo4([0, UInt64(UInt32.max) + 1], name: "w")
        }
    }

    /// A leading dimension past Int.max, with an empty dimension beside it so
    /// the header's size check has nothing to object to.
    @Test func anExpertCountTooLargeToCountIsRejected() throws {
        let root = temporaryRoot("huge-experts")
        defer { try? FileManager.default.removeItem(atPath: root) }
        try buildSnapshot(at: root, gate: 4, up: 4, down: 4, downPackedOverride: nil)
        let shardPath = (root as NSString).appendingPathComponent(shardName)
        try rewriteHeader(path: shardPath) { header in
            let name = "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"
            header[name] = ["dtype": "U32",
                            "shape": [NSNumber(value: UInt64(1) << 63), 0, 1],
                            "data_offsets": [0, 0]]
        }
        let meta = try IndexLoader.load(snapshotDir: root)
        let arch = try ArchInfo.load(
            configPath: (root as NSString).appendingPathComponent("config.json"))
        #expect(throws: RepackError.self) {
            _ = try RepackPlanner.plan(
                meta: meta, arch: arch, shardHeaders: [try parseHeader(path: shardPath)],
                outputDir: (root as NSString).appendingPathComponent("out"))
        }
    }

    @Test func mixedExpertBitWidthsAreStoredAtTheWidest() throws {
        let root = temporaryRoot("mixed")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let plan = try makePlan(at: root, gate: 3, up: 4, down: 3)
        for lp in plan.layers {
            for slice in lp.subTensors where slice.component == "weights" {
                #expect(slice.bitsForWeights == 4)
                #expect(slice.transform
                        == (slice.role == "up" ? .identity : .widenCodes(from: 3, to: 4)))
                // 8,192 codes a projection: 4,096 bytes at 4 bits, 3,072 at 3.
                #expect(slice.sizeInExpertBlob == 4_096)
                #expect(slice.sourceSizePerExpert == (slice.role == "up" ? 4_096 : 3_072))
            }
        }
    }

    private func makePlan(at dir: String, gate: Int, up: Int, down: Int,
                          downPackedOverride: Int? = nil) throws -> RepackPlan {
        try buildSnapshot(at: dir, gate: gate, up: up, down: down,
                          downPackedOverride: downPackedOverride)
        let meta = try IndexLoader.load(snapshotDir: dir)
        let arch = try ArchInfo.load(
            configPath: (dir as NSString).appendingPathComponent("config.json"))
        let shardPath = (dir as NSString).appendingPathComponent(shardName)
        let plan = try RepackPlanner.plan(
            meta: meta, arch: arch, shardHeaders: [try parseHeader(path: shardPath)],
            outputDir: (dir as NSString).appendingPathComponent("out"))
        return plan
    }

    private let shardName = "model-00001-of-00001.safetensors"

    private func buildSnapshot(at dir: String, gate: Int, up: Int, down: Int,
                               downPackedOverride: Int?) throws {
        try? FileManager.default.removeItem(atPath: dir)
        try FileManager.default.createDirectory(atPath: dir,
                                                withIntermediateDirectories: true)

        let hidden = 128, moe = 64, experts = 2, layers = 2
        let heads = 2, kvHeads = 2, headDim = 64, vocab = 256, group = 64
        var tensors: [(String, String, [Int], [UInt8])] = []

        func quantized(_ base: String, _ outer: [Int], _ inner: Int, _ bits: Int,
                       packedOverride: Int? = nil) {
            let packed = packedOverride ?? (inner * bits / 32)
            if packedOverride == nil {
                precondition(inner * bits % 32 == 0)
            }
            precondition(inner % group == 0)
            let shape = outer + [packed]
            tensors.append((base + ".weight", "U32", shape,
                            payloadBytes(shape.reduce(1, *) * 4, seed: 0x11)))
            let groups = inner / group
            let companion = outer + [groups]
            tensors.append((base + ".scales", "BF16", companion,
                            payloadBytes(companion.reduce(1, *) * 2, seed: 0x22)))
            tensors.append((base + ".biases", "BF16", companion,
                            payloadBytes(companion.reduce(1, *) * 2, seed: 0x33)))
        }
        func bf16(_ name: String, _ shape: [Int]) {
            tensors.append((name, "BF16", shape,
                            payloadBytes(shape.reduce(1, *) * 2, seed: 0x44)))
        }

        quantized("language_model.model.embed_tokens", [vocab], hidden, 4)
        quantized("language_model.lm_head", [vocab], hidden, 4)

        for li in 0..<layers {
            let p = "language_model.model.layers.\(li)"
            quantized(p + ".self_attn.q_proj", [heads * headDim], hidden, 4)
            quantized(p + ".self_attn.k_proj", [kvHeads * headDim], hidden, 4)
            quantized(p + ".self_attn.v_proj", [kvHeads * headDim], hidden, 4)
            quantized(p + ".self_attn.o_proj", [hidden], heads * headDim, 4)
            bf16(p + ".self_attn.q_norm.weight", [headDim])
            bf16(p + ".self_attn.k_norm.weight", [headDim])
            quantized(p + ".mlp.gate", [experts], hidden, 8)
            quantized(p + ".mlp.shared_expert_gate", [1], hidden, 8)
            quantized(p + ".mlp.shared_expert.gate_proj", [moe], hidden, 4)
            quantized(p + ".mlp.shared_expert.up_proj", [moe], hidden, 4)
            quantized(p + ".mlp.shared_expert.down_proj", [hidden], moe, 4)
            quantized(p + ".mlp.switch_mlp.gate_proj", [experts, moe], hidden, gate)
            quantized(p + ".mlp.switch_mlp.up_proj", [experts, moe], hidden, up)
            quantized(p + ".mlp.switch_mlp.down_proj", [experts, hidden], moe, down,
                      packedOverride: downPackedOverride)
            bf16(p + ".input_layernorm.weight", [hidden])
            bf16(p + ".post_attention_layernorm.weight", [hidden])
        }
        bf16("language_model.model.norm.weight", [hidden])

        var quant: [String: Any] = ["bits": 4, "group_size": group, "mode": "affine"]
        for li in 0..<layers {
            let p = "language_model.model.layers.\(li)"
            quant[p + ".mlp.gate"] = ["bits": 8, "group_size": group]
            quant[p + ".mlp.shared_expert_gate"] = ["bits": 8, "group_size": group]
            quant[p + ".mlp.switch_mlp.gate_proj"] = ["bits": gate, "group_size": group]
            quant[p + ".mlp.switch_mlp.up_proj"] = ["bits": up, "group_size": group]
            quant[p + ".mlp.switch_mlp.down_proj"] = ["bits": down, "group_size": group]
        }
        let textConfig: [String: Any] = [
            "hidden_size": hidden,
            "shared_expert_intermediate_size": moe,
            "moe_intermediate_size": moe,
            "num_attention_heads": heads,
            "num_key_value_heads": kvHeads,
            "head_dim": headDim,
            "vocab_size": vocab,
            "num_hidden_layers": layers,
            "num_experts": experts,
            "num_experts_per_tok": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": ["rope_theta": 10_000_000.0,
                                "partial_rotary_factor": 0.25],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "attn_output_gate": true,
            "tie_word_embeddings": false,
            "hidden_act": "silu",
        ]
        let config: [String: Any] = [
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "quantization": quant,
            "text_config": textConfig,
        ]
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: (dir as NSString)
                .appendingPathComponent("config.json")))

        let weightMap = Dictionary(uniqueKeysWithValues: tensors.map { ($0.0, shardName) })
        let index: [String: Any] = [
            "metadata": ["format": "mlx"], "weight_map": weightMap,
        ]
        try JSONSerialization.data(withJSONObject: index, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: (dir as NSString)
                .appendingPathComponent("model.safetensors.index.json")))

        try writeShard(path: (dir as NSString).appendingPathComponent(shardName),
                       tensors: tensors)
    }

    private func payloadBytes(_ count: Int, seed: UInt8) -> [UInt8] {
        (0..<count).map { UInt8(truncatingIfNeeded: Int(seed) + $0) }
    }

    private func writeShard(path: String,
                            tensors: [(String, String, [Int], [UInt8])]) throws {
        var header: [String: Any] = [:]
        var payload = Data()
        for (name, dtype, shape, bytes) in tensors {
            let begin = UInt64(payload.count)
            payload.append(contentsOf: bytes)
            header[name] = ["dtype": dtype, "shape": shape,
                            "data_offsets": [begin, UInt64(payload.count)]]
        }
        var headerData = try JSONSerialization.data(withJSONObject: header,
                                                    options: [.sortedKeys])
        while headerData.count % 8 != 0 { headerData.append(0x20) }

        var shard = Data()
        var length = UInt64(headerData.count).littleEndian
        withUnsafeBytes(of: &length) { shard.append(contentsOf: $0) }
        shard.append(headerData)
        shard.append(payload)
        try shard.write(to: URL(fileURLWithPath: path))
    }

    private func rewriteHeader(path: String,
                               _ change: (inout [String: Any]) -> Void) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        var headerSize: UInt64 = 0
        withUnsafeMutableBytes(of: &headerSize) { raw in
            for i in 0..<8 { raw[i] = data[data.startIndex + i] }
        }
        headerSize = UInt64(littleEndian: headerSize)
        let payload = data.subdata(in: (8 + Int(headerSize))..<data.count)
        var header = try #require(try JSONSerialization.jsonObject(
            with: data.subdata(in: 8..<(8 + Int(headerSize)))) as? [String: Any])
        change(&header)
        var headerData = try JSONSerialization.data(withJSONObject: header,
                                                    options: [.sortedKeys])
        while headerData.count % 8 != 0 { headerData.append(0x20) }
        var shard = Data()
        var length = UInt64(headerData.count).littleEndian
        withUnsafeBytes(of: &length) { shard.append(contentsOf: $0) }
        shard.append(headerData)
        shard.append(payload)
        try shard.write(to: URL(fileURLWithPath: path))
    }

    private func parseHeader(path: String) throws -> Safetensors.Header {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        var headerSize: UInt64 = 0
        withUnsafeMutableBytes(of: &headerSize) { raw in
            for i in 0..<8 { raw[i] = data[data.startIndex + i] }
        }
        headerSize = UInt64(littleEndian: headerSize)
        let headerBytes = data.subdata(in: 8..<(8 + Int(headerSize)))
        return try Safetensors.parseHeaderBytes(path: path,
                                                fileSize: UInt64(data.count),
                                                headerBytes: headerBytes)
    }

    private func roundUp(_ value: UInt64) -> UInt64 {
        let page: UInt64 = 16_384
        return ((value + page - 1) / page) * page
    }

    private func temporaryRoot(_ tag: String) -> String {
        let path = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("tuff-lowbit-\(tag)-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(atPath: path,
                                                 withIntermediateDirectories: true)
        return path
    }
}
