import Foundation
import Testing
@testable import TUFFRepackCore

/// A source weight stored at a width the kernels do not read is written at the
/// next width up that they do. These check the codes come out as the same
/// numbers, and that the planner picks the width for each kind of weight.
@Suite struct BitWidthWideningTests {

    // MARK: - The conversion

    @Test func everyWidthWidensToEveryWiderOneWithTheSameCodes() throws {
        var rng = SplitMix64(seed: 0x51DE_C0DE_0000_0001)
        for from in 1...7 {
            for to in (from + 1)...8 {
                // 37 groups of eight codes: an odd count, so nothing lines up
                // with a 32-bit word by accident.
                let source = (0..<(from * 37)).map { _ in UInt8(rng.next() & 0xFF) }
                let widened = try widen(source, from: from, to: to)
                #expect(widened.count == to * 37)
                #expect(codes(in: widened, bits: to) == codes(in: source, bits: from),
                        "\(from)-bit to \(to)-bit")
            }
        }
    }

    @Test func wideningInPiecesGivesTheSameBytesAsWideningAtOnce() throws {
        var rng = SplitMix64(seed: 0x51DE_C0DE_0000_0002)
        let source = (0..<(3 * 64)).map { _ in UInt8(rng.next() & 0xFF) }
        let whole = try widen(source, from: 3, to: 4)
        var pieces: [UInt8] = []
        for start in stride(from: 0, to: source.count, by: 3 * 5) {
            let end = min(start + 3 * 5, source.count)
            pieces += try widen(Array(source[start..<end]), from: 3, to: 4)
        }
        #expect(pieces == whole)
    }

    @Test func aWidenedTileNeverOutgrowsItsBuffer() {
        for from in 1...7 {
            for to in (from + 1)...8 {
                let transform = RangeCopyTransform.widenCodes(from: from, to: to)
                for capacity in [8, 100, 16_384, 1 << 20] {
                    let source = transform.maximumSourceBytes(fitting: capacity)
                    #expect(source % from == 0)
                    #expect(transform.outputBytes(UInt64(source)) <= UInt64(capacity))
                    // And it is the most that fits.
                    #expect(transform.outputBytes(UInt64(source + from)) > UInt64(capacity))
                }
            }
        }
        #expect(RangeCopyTransform.identity.maximumSourceBytes(fitting: 4_096) == 4_096)
        #expect(RangeCopyTransform.fp32ToBF16.maximumSourceBytes(fitting: 4_096) == 4_096)
    }

    @Test func everyTransformKeepsItsOwnFingerprintNumber() {
        var seen: Set<UInt8> = Set((0...13).map { UInt8($0) })
        for from in 1...7 {
            for to in (from + 1)...8 {
                let raw = RangeCopyTransform.widenCodes(from: from, to: to).rawValue
                #expect(seen.insert(raw).inserted, "\(from) to \(to) reuses \(raw)")
            }
        }
        #expect(RangeCopyTransform.identity.rawValue == 0)
        #expect(RangeCopyTransform.q4HighNibblesToQ8.rawValue == 13)
    }

    // MARK: - What the planner stores

    @Test(arguments: [2, 3])
    func aLowBitModelIsStoredAtTheWidthsTheKernelsRead(bits: Int) throws {
        let root = temporaryRoot("uniform-\(bits)")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let plan = try makePlan(at: root, bits: bits, routerBits: bits)

        for entry in plan.resident.entries {
            guard let spec = entry.quantSpec else { continue }
            let router = entry.name.hasSuffix(".mlp.gate.weight")
                || entry.name.hasSuffix(".mlp.shared_expert_gate.weight")
            let stored = router ? 8 : 4
            #expect(spec.bits == stored, "\(entry.name)")
            #expect(entry.weightTransform == .widenCodes(from: bits, to: stored), "\(entry.name)")
            #expect(entry.sizeBytes * UInt64(bits) == entry.sourceWeight.sizeBytes * UInt64(stored),
                    "\(entry.name)")
            // Scales and biases are copied as they are.
            #expect(entry.scaleSize == entry.sourceScales?.sizeBytes)
            #expect(entry.biasSize == entry.sourceBiases?.sizeBytes)
        }
        // The routed-expert kernels read 2 and 3 bits, so those stay.
        for layer in plan.layers {
            for slice in layer.subTensors where slice.component == "weights" {
                #expect(slice.bitsForWeights == bits)
                #expect(slice.transform == .identity)
            }
        }
    }

    @Test func mixedRoutedExpertWidthsAreAllStoredAtTheWidest() throws {
        let root = temporaryRoot("mixed-routed")
        defer { try? FileManager.default.removeItem(atPath: root) }
        // gate 2-bit, up 5-bit, down 3-bit.
        let plan = try makePlan(at: root, bits: 4, expertBits: [2, 5, 3])
        let arch = SyntheticSnapshot.QwenArch()

        #expect(plan.layers.count == arch.numLayers)
        for layer in plan.layers {
            var cursor: UInt64 = 0
            for slice in layer.subTensors {
                #expect(slice.offsetInExpertBlob == cursor, "\(slice.role) \(slice.component)")
                cursor += slice.sizeInExpertBlob
                guard slice.component == "weights" else {
                    #expect(slice.transform == .identity)
                    continue
                }
                let source = ["gate": 2, "up": 5, "down": 3][slice.role]!
                #expect(slice.bitsForWeights == 5)
                #expect(slice.transform
                        == (source == 5 ? .identity : .widenCodes(from: source, to: 5)))
                let codes = slice.logicalShape.reduce(1, *)
                #expect(slice.sizeInExpertBlob == codes * 5 / 8)
                #expect(slice.sourceSizePerExpert == codes * UInt64(source) / 8)
                #expect(slice.sourceOffsetPerExpert == codes * UInt64(source) / 8)
            }
            #expect(layer.expertStride >= cursor)
        }

        // Each expert is one copy of what the source holds, written wider.
        let copies = try RangeCopyPlanner.plan(repackPlan: plan, rangeChunkBytes: 64 * 1024)
        let layer = plan.layers[0]
        let gate = try #require(layer.subTensors.first { $0.role == "gate" && $0.component == "weights" })
        let gateCopies = copies.scalarCopies.filter {
            $0.destinationPath == layer.path && $0.transform == .widenCodes(from: 2, to: 5)
        }
        #expect(gateCopies.count == arch.numExperts)
        for copy in gateCopies {
            #expect(copy.size == gate.sourceSizePerExpert)
            #expect(copy.destinationSize == gate.sizeInExpertBlob)
        }
    }

    @Test func aFourBitModelPlansNoWidening() throws {
        let root = temporaryRoot("four")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let plan = try makePlan(at: root, bits: 4)
        for entry in plan.resident.entries {
            #expect(entry.weightTransform == .identity, "\(entry.name)")
            if let spec = entry.quantSpec {
                let router = entry.name.hasSuffix(".mlp.gate.weight")
                    || entry.name.hasSuffix(".mlp.shared_expert_gate.weight")
                #expect(spec.bits == (router ? 8 : 4), "\(entry.name)")
                #expect(entry.sizeBytes == entry.sourceWeight.sizeBytes)
            }
        }
        for layer in plan.layers {
            for slice in layer.subTensors {
                #expect(slice.transform == .identity)
                #expect(slice.sourceSizePerExpert == slice.sizeInExpertBlob)
            }
        }
    }

    // MARK: - What the planner refuses

    @Test(arguments: [5, 6, 8])
    func aModelWiderThanFourBitsIsRefusedBeforeAnyDownload(bits: Int) throws {
        let root = temporaryRoot("wide-\(bits)")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let detail = try refusal { _ = try makePlan(at: root, bits: bits, expertBits: [4, 4, 4]) }
        #expect(detail.contains("is stored at \(bits) bits"))
        #expect(detail.contains("4 bits or fewer"))
    }

    @Test func routedExpertsWiderThanSixBitsAreRefused() throws {
        let root = temporaryRoot("routed-8")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let detail = try refusal { _ = try makePlan(at: root, bits: 4, expertBits: [4, 8, 4]) }
        #expect(detail.contains("routed experts"))
        #expect(detail.contains("2 to 6 bits"))
    }

    @Test func aLowBitRouterInOtherGroupsThanSixtyFourIsRefused() throws {
        let root = temporaryRoot("router-32")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let detail = try refusal {
            _ = try makePlan(at: root, bits: 3, routerBits: 3, groupSize: 32)
        }
        #expect(detail.contains("mlp.gate") || detail.contains("shared_expert_gate"))
        #expect(detail.contains("groups of 64"))
    }

    /// Seen on a real upload: config.json called a 4-bit tensor 8-bit.
    @Test func aWidthTheTensorDoesNotHaveIsRefused() throws {
        let root = temporaryRoot("wrong-config")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let snapshot = try SyntheticSnapshot.buildQwen(at: root)
        let configURL = URL(fileURLWithPath: (root as NSString).appendingPathComponent("config.json"))
        var config = try JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as! [String: Any]
        var quant = config["quantization"] as! [String: Any]
        quant["language_model.model.layers.0.mlp.shared_expert.gate_proj"] = ["bits": 8, "group_size": 64]
        config["quantization"] = quant
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys]).write(to: configURL)

        let detail = try refusal {
            let meta = try IndexLoader.load(snapshotDir: root)
            let arch = try ArchInfo.load(configPath: configURL.path)
            _ = try RepackPlanner.plan(
                meta: meta, arch: arch, shardHeaders: [try parseHeader(path: snapshot.shardPath)],
                outputDir: (root as NSString).appendingPathComponent("out"))
        }
        #expect(detail.contains("mlp.shared_expert.gate_proj"))
        #expect(detail.contains("not that shape"))
    }

    // MARK: - Qwen 4

    @Test func theNgramTableIsWidenedToFourBits() throws {
        let root = temporaryRoot("ngram-3")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let plan = try makeNgramPlan(at: root, bits: 3)
        let table = try #require(plan.ngramTable)
        #expect(table.rowWidth == 160)
        #expect(table.shards.count == 128)
        // Two rows of 160 codes at 4 bits, then five scales and biases a row.
        #expect(table.fileSize == 128 * (160 + 20 + 20))
        let first = try #require(table.shards.first)
        #expect(first.weightTransform == .widenCodes(from: 3, to: 4))
        #expect(first.weightOffset == 0)
        #expect(first.scaleOffset == 160)
        #expect(first.biasOffset == 180)

        let copies = try RangeCopyPlanner.plan(repackPlan: plan, rangeChunkBytes: 64 * 1024)
        let weight = copies.scalarCopies.filter {
            $0.destinationPath == table.path && $0.destinationOffset == 0
        }
        #expect(weight.count == 1)
        #expect(weight.first?.size == 120)
        #expect(weight.first?.destinationSize == 160)
        #expect(weight.first?.transform == .widenCodes(from: 3, to: 4))
    }

    @Test func aFourBitNgramTableIsCopiedAsItIs() throws {
        let root = temporaryRoot("ngram-4")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let table = try #require(try makeNgramPlan(at: root, bits: 4).ngramTable)
        #expect(table.fileSize == 128 * (160 + 20 + 20))
        #expect(table.shards.allSatisfy { $0.weightTransform == .identity })
    }

    @Test func anNgramTableWiderThanFourBitsIsRefused() throws {
        let root = temporaryRoot("ngram-6")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let detail = try refusal { _ = try makeNgramPlan(at: root, bits: 6) }
        #expect(detail.contains("n-gram table"))
    }

    /// A Qwen 4 MLX checkpoint names its tensors `model.…` and the adapter
    /// renames them, so a per-tensor width has to follow the rename.
    @Test func perTensorWidthsFollowTheQwen4Rename() throws {
        let root = temporaryRoot("ngram-rename")
        defer { try? FileManager.default.removeItem(atPath: root) }
        // Base 4-bit, with every n-gram shard overridden to 3-bit under the
        // name the checkpoint uses.
        let plan = try makeNgramPlan(at: root, bits: 4, shardBits: 3, sourceNames: true)
        let table = try #require(plan.ngramTable)
        #expect(table.shards.allSatisfy { $0.weightTransform == .widenCodes(from: 3, to: 4) })
        #expect(table.fileSize == 128 * (160 + 20 + 20))
    }

    @Test func aQwen4ModuleWidthReachesEveryTensorMadeFromIt() {
        let layer = "model.layers.3.attn_hyper_connection."
        #expect(Qwen4MLXSourceAdapter.adaptedModules("lm_head") == ["language_model.lm_head"])
        #expect(Qwen4MLXSourceAdapter.adaptedModules(layer + "input_mix_weight_down") == [
            "language_model." + layer + "input_mix_weight_down",
            "language_model." + layer + "block_inject_weight",
        ])
        #expect(Qwen4MLXSourceAdapter.adaptedModules(layer + "input_mix_weight_up")
                == ["language_model." + layer + "input_mix_weight_up"])
        #expect(Qwen4MLXSourceAdapter.adaptedModules(
            "model.layers.1.ple.ple_embedding.ngram_embedding.7")
                == ["language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.7"])
    }

    // MARK: - Helpers

    private func widen(_ bytes: [UInt8], from: Int, to: Int) throws -> [UInt8] {
        var buffer = bytes + [UInt8](repeating: 0xAA, count: bytes.count / from * to - bytes.count)
        return try buffer.withUnsafeMutableBytes { raw -> [UInt8] in
            let written = try WriterCore.convertInPlace(
                raw.baseAddress!, byteCount: bytes.count,
                transform: .widenCodes(from: from, to: to))
            return Array(raw.prefix(written))
        }
    }

    /// Reads packed codes one bit at a time, which shares nothing with the
    /// conversion under test.
    private func codes(in bytes: [UInt8], bits: Int) -> [UInt8] {
        (0..<(bytes.count * 8 / bits)).map { index in
            var value: UInt8 = 0
            for bit in 0..<bits {
                let position = index * bits + bit
                value |= ((bytes[position / 8] >> UInt8(position % 8)) & 1) << UInt8(bit)
            }
            return value
        }
    }

    private func refusal(_ body: () throws -> Void) throws -> String {
        do {
            try body()
        } catch RepackError.configurationInvalid(let detail) {
            return detail
        }
        Issue.record("expected the plan to be refused")
        return ""
    }

    private func makePlan(at dir: String, bits: Int, routerBits: Int = 8,
                          expertBits: [Int]? = nil, groupSize: Int = 64) throws -> RepackPlan {
        let snapshot = try SyntheticSnapshot.buildQwen(
            at: dir, bits: bits, routerBits: routerBits,
            expertBits: expertBits, groupSize: groupSize)
        let meta = try IndexLoader.load(snapshotDir: dir)
        let arch = try ArchInfo.load(
            configPath: (dir as NSString).appendingPathComponent("config.json"))
        return try RepackPlanner.plan(
            meta: meta, arch: arch, shardHeaders: [try parseHeader(path: snapshot.shardPath)],
            outputDir: (dir as NSString).appendingPathComponent("out"))
    }

    /// A Qwen 4 n-gram table of 128 shards, two rows each, 160 codes a row in
    /// groups of 32. `sourceNames` uses the names an MLX checkpoint has before
    /// the adapter renames them, with `shardBits` as per-tensor overrides.
    private func makeNgramPlan(at root: String, bits: Int, shardBits: Int? = nil,
                               sourceNames: Bool = false) throws -> RepackPlan {
        let text: [String: Any] = [
            "eos_token_id": 248_044,
            "hidden_size": 2_560,
            "shared_expert_intermediate_size": 640,
            "moe_intermediate_size": 640,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248_320,
            "num_hidden_layers": 48,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "layer_types": (0..<48).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" },
            "rope_parameters": ["rope_theta": 10_000_000, "partial_rotary_factor": 0.25],
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 320,
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 20_000_000,
            "split_ngram_parts": 128,
            "ple_embed_dim": 2_560,
            "ple_conv_kernel_size": 4,
            "indexer_budget": 2_048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
        ]
        let stored = shardBits ?? bits
        var quant: [String: Any] = ["bits": bits, "group_size": 32, "mode": "affine"]
        let columns = UInt64(160 * stored / 32)
        var tensors: [SourceTensor] = []
        var offset: UInt64 = 0
        for shard in 0..<128 {
            let base = sourceNames
                ? "model.layers.1.ple.ple_embedding.ngram_embedding.\(shard)"
                : "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.\(shard)"
            if stored != bits { quant[base] = ["bits": stored, "group_size": 32] }
            let rows: UInt64 = 2
            for (suffix, dtype, shape, size) in [
                (".weight", SourceTensor.Dtype.u32, [rows, columns], rows * columns * 4),
                (".scales", SourceTensor.Dtype.bf16, [rows, 5], rows * 5 * 2),
                (".biases", SourceTensor.Dtype.bf16, [rows, 5], rows * 5 * 2),
            ] {
                tensors.append(SourceTensor(
                    name: base + suffix, shardPath: "ngram.safetensors",
                    dtype: dtype, shape: shape, absoluteOffset: offset, sizeBytes: size))
                offset += size
            }
        }
        if sourceNames {
            // The adapter applies to a checkpoint that has the `model.` names.
            tensors.append(SourceTensor(
                name: "model.embed_tokens.weight", shardPath: "ngram.safetensors",
                dtype: .bf16, shape: [1, 1], absoluteOffset: offset, sizeBytes: 2))
        }
        let config: [String: Any] = [
            "model_type": sourceNames ? "qwen4_moe" : "qwen4_exp",
            "quantization": quant,
            "text_config": text,
        ]
        let configPath = (root as NSString).appendingPathComponent("config.json")
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: configPath))
        let index: [String: Any] = [
            "metadata": ["format": "mlx"],
            "weight_map": Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0.shardPath) }),
        ]
        try JSONSerialization.data(withJSONObject: index, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath:
                (root as NSString).appendingPathComponent("model.safetensors.index.json")))
        let meta = try IndexLoader.load(snapshotDir: root)
        let arch = try ArchInfo.load(configPath: configPath)
        let header = Safetensors.Header(
            path: "ngram.safetensors", payloadBaseOffset: 0, tensors: tensors)
        return try RepackPlanner.plan(
            meta: meta, arch: arch, shardHeaders: [header],
            outputDir: (root as NSString).appendingPathComponent("out"))
    }

    private func parseHeader(path: String) throws -> Safetensors.Header {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        var headerSize: UInt64 = 0
        withUnsafeMutableBytes(of: &headerSize) { raw in
            for i in 0..<8 { raw[i] = data[data.startIndex + i] }
        }
        headerSize = UInt64(littleEndian: headerSize)
        return try Safetensors.parseHeaderBytes(
            path: path, fileSize: UInt64(data.count),
            headerBytes: data.subdata(in: 8..<(8 + Int(headerSize))))
    }

    private func temporaryRoot(_ tag: String) -> String {
        let path = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("tuff-widen-\(tag)-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(atPath: path,
                                                 withIntermediateDirectories: true)
        return path
    }
}
