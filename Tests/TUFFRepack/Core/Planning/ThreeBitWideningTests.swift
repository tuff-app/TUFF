import Foundation
import Testing
import TUFFModelMetadata
import TUFFRuntimeDescriptions
@testable import TUFFRepackCore

@Suite struct ThreeBitWideningTests {

    @Test func threeBitCodesWidenToFourAndEightBitAndReadBackEqual() throws {
        var rng = SplitMix64(seed: 0x3B17_0001)
        let codes = (0..<8 * 37).map { _ in UInt8(rng.next() & 7) }
        let packed = packThreeBit(codes)
        let q4Whole = try convert(packed, transform: .q3ToQ4)
        let q8Whole = try convert(packed, transform: .q3ToQ8)
        #expect(q4Whole.count == codes.count * 4 / 8)
        #expect(q8Whole.count == codes.count)
        #expect(unpackFourBit(q4Whole) == codes)
        #expect(Array(q8Whole) == codes)

        let q4Pieces = try convertInChunks(packed, transform: .q3ToQ4, chunkBytes: 3)
        let q8Pieces = try convertInChunks(packed, transform: .q3ToQ8, chunkBytes: 3)
        #expect(q4Pieces == q4Whole)
        #expect(q8Pieces == q8Whole)
        let q4Twelve = try convertInChunks(packed, transform: .q3ToQ4, chunkBytes: 12)
        let q8Twelve = try convertInChunks(packed, transform: .q3ToQ8, chunkBytes: 12)
        #expect(q4Twelve == q4Whole)
        #expect(q8Twelve == q8Whole)
    }

    @Test func threeBitRangesSplitOnChunksNotDivisibleByThree() throws {
        let packed = packThreeBit((0..<240).map { UInt8($0 & 7) })
        let copy = RangeCopy(
            shardID: "source.bin", sourceOffset: 0, size: UInt64(packed.count),
            destinationPath: "/out/w.bin", destinationOffset: 0, transform: .q3ToQ4)
        #expect(copy.destinationSize == UInt64(packed.count / 3 * 4))
        let ranges = try RangeCopyPlanner.coalesce(copies: [copy], rangeChunkBytes: 7)
        #expect(ranges.count > 1)
        #expect(ranges.allSatisfy { $0.size.isMultiple(of: 3) && $0.size <= 6 })
        let rebuilt = ranges.flatMap { range in
            range.destinations.flatMap { destination in
                let offset = Int(destination.sourceOffset)
                let bytes = Array(packed[offset..<(offset + Int(destination.size))])
                return (try? convert(bytes, transform: destination.transform)) ?? []
            }
        }
        #expect(rebuilt == (try convert(packed, transform: .q3ToQ4)))
    }

    @Test func threeBitWideningKeepsScalesAndBiasesByteForByte() throws {
        let root = temporaryRoot("scales")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let output = (root as NSString).appendingPathComponent("out")
        let snapshot = try SyntheticSnapshot.buildQwen(at: root, bits: 3)
        let metadata = try IndexLoader.load(snapshotDir: root)
        let arch = try ArchInfo.load(
            configPath: (root as NSString).appendingPathComponent("config.json"))
        let header = try parseHeader(path: snapshot.shardPath)
        let plan = try RepackPlanner.plan(
            meta: metadata, arch: arch, shardHeaders: [header], outputDir: output)
        let scaleUnion = plan.resident.entries.compactMap(\.sourceScales)
        #expect(!scaleUnion.isEmpty)
        for entry in plan.resident.entries {
            if let source = entry.sourceScales {
                #expect(entry.scaleTransform == .identity)
                #expect(entry.scaleSize == source.sizeBytes)
            }
            if let source = entry.sourceBiases {
                #expect(entry.biasTransform == .identity)
                #expect(entry.biasSize == source.sizeBytes)
            }
        }
    }

    @Test func largeThreeBitEmbeddingPlansFewCopies() throws {
        let root = temporaryRoot("copies")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let elements = 248_320 * 2_048
        let sourceBytes = UInt64(elements) * 3 / 8
        let weight = SourceTensor(
            name: "language_model.model.embed_tokens.weight",
            shardPath: "m.safetensors", dtype: .u32, shape: [248_320, 2_048 * 3 / 32],
            absoluteOffset: 0, sizeBytes: sourceBytes)
        let scales = SourceTensor(
            name: "language_model.model.embed_tokens.scales",
            shardPath: "m.safetensors", dtype: .bf16, shape: [248_320, 32],
            absoluteOffset: 0, sizeBytes: 248_320 * 32 * 2)
        let biases = SourceTensor(
            name: "language_model.model.embed_tokens.biases",
            shardPath: "m.safetensors", dtype: .bf16, shape: [248_320, 32],
            absoluteOffset: 0, sizeBytes: 248_320 * 32 * 2)
        let residentPath = (root as NSString).appendingPathComponent("model_weights.bin")
        let entry = ResidentEntry(
            name: weight.name, dtype: 0, logicalShape4: [248_320, 2_048, 0, 0],
            fileOffset: 16_384, sizeBytes: UInt64(elements) * 4 / 8,
            scaleOffset: 16_384 + UInt64(elements) * 4 / 8, scaleSize: scales.sizeBytes,
            biasOffset: 16_384 + UInt64(elements) * 4 / 8 + scales.sizeBytes,
            biasSize: biases.sizeBytes,
            quantSpec: QuantSpec(bits: 4, groupSize: 64),
            sourceWeight: weight, sourceScales: scales, sourceBiases: biases,
            widensThreeBit: .q3ToQ4)
        let resident = ResidentFilePlan(
            path: residentPath, entries: [entry], stringTable: [],
            stringTableOffsets: [0], indexSize: 16_384,
            residentSize: entry.sizeBytes + scales.sizeBytes + biases.sizeBytes)
        let arch = try ArchInfo.load(configPath: writeToyConfig(at: root))
        let plan = RepackPlan(
            arch: arch, baseMode: "affine", baseGroupSize: 64, bitsOverrideCount: 0,
            resident: resident, layers: [], ngramTable: nil,
            matchedModelID: nil, excludedMultimodalTensorNames: [])
        let rangePlan = try RangeCopyPlanner.plan(repackPlan: plan, rangeChunkBytes: 64 * 1024 * 1024)
        let weightCopies = rangePlan.scalarCopies.filter { $0.transform == .q3ToQ4 }
        #expect(weightCopies.count == 1)
        #expect(weightCopies.first?.size == sourceBytes)
        #expect(rangePlan.scalarCopies.count == 3)
    }

    @Test func threeBitRouterWithNonSixtyFourGroupIsRejected() throws {
        let root = temporaryRoot("group32")
        defer { try? FileManager.default.removeItem(atPath: root) }
        _ = try SyntheticSnapshot.buildQwen(at: root, bits: 3, groupSize: 32)
        let metadata = try IndexLoader.load(snapshotDir: root)
        let arch = try ArchInfo.load(
            configPath: (root as NSString).appendingPathComponent("config.json"))
        let shardPath = (root as NSString)
            .appendingPathComponent("model-00001-of-00001.safetensors")
        var caught: RepackError?
        do {
            _ = try RepackPlanner.plan(
                meta: metadata, arch: arch, shardHeaders: [try parseHeader(path: shardPath)],
                outputDir: (root as NSString).appendingPathComponent("out"))
        } catch let error as RepackError {
            caught = error
        }
        let error = try #require(caught)
        guard case .configurationInvalid(let detail) = error else {
            Issue.record("expected configurationInvalid, got \(error)")
            return
        }
        #expect(detail.contains("group size 32"))
        #expect(detail.contains("router") || detail.contains("mlp.gate"))
    }

    @Test func fullyThreeBitQwenMoEImportsWithManifestAndSchemaValidation() async throws {
        let snapshotDir = tmpDirForRemote("threebit-snap")
        let remoteOutput = tmpPathForRemote("threebit-remote")
        defer { cleanUpRemote([snapshotDir, remoteOutput]) }
        let snapshot = try SyntheticSnapshot.buildQwen(
            at: snapshotDir, seed: 0x0303_0303_0303_0303, bits: 3)

        resetFakeHF()
        FakeHFURLProtocol.files = try remoteFiles(
            snapshotDir: snapshotDir, snap: snapshot,
            includeRequiredTokenizer: true, includeOptionalTokenizer: true)
        let result = try await RemoteStreamingRepacker(options: remoteOptions(
            outputDir: remoteOutput, session: fakeHFSession())).run()

        for layer in result.plan.layers {
            for slice in layer.subTensors where slice.component == "weights" {
                #expect(slice.bitsForWeights == 3)
            }
        }
        let resident = Dictionary(uniqueKeysWithValues:
            result.plan.resident.entries.map { ($0.name, $0.quantSpec?.bits) })
        #expect(resident["language_model.model.embed_tokens.weight"] == 4)
        #expect(resident["language_model.lm_head.weight"] == 4)
        #expect(resident["language_model.model.layers.0.mlp.gate.weight"] == 8)
        #expect(resident["language_model.model.layers.0.mlp.shared_expert_gate.weight"] == 8)
        #expect(resident["language_model.model.layers.0.mlp.shared_expert.gate_proj.weight"] == 4)
        #expect(resident["language_model.model.layers.0.linear_attn.in_proj_qkv.weight"] == 4)

        let manifestData = try Data(contentsOf: URL(fileURLWithPath:
            (remoteOutput as NSString).appendingPathComponent("manifest.json")))
        let manifest = try JSONSerialization.jsonObject(with: manifestData) as! [String: Any]
        let quant = manifest["quant"] as! [String: [String: Any]]
        #expect(quant["embedding"]?["weightBits"] as? Int == 4)
        #expect(quant["attention"]?["weightBits"] as? Int == 4)
        #expect(quant["router"]?["weightBits"] as? Int == 8)
        #expect(quant["sharedExpert"]?["weightBits"] as? Int == 4)
        #expect(quant["routedExpert"]?["weightBits"] as? Int == 3)

        let config = threeBitToyArchConfig()
        let directory = URL(fileURLWithPath: remoteOutput)
        let loaded = try ManifestReader.load(directoryURL: directory, expecting: config)
        #expect(loaded.quant?.routedExpert.weightBits == 3)
        try ModelRuntimeSchemaValidator.validate(directory: directory, expecting: config)

        let outputBytes = try Data(contentsOf: URL(fileURLWithPath:
            (remoteOutput as NSString).appendingPathComponent("model_weights.bin")))
        var shards: [String: Data] = [:]
        var compared = 0
        for entry in result.plan.resident.entries where entry.widensThreeBit != nil {
            for (companion, offset, size) in [
                (entry.sourceScales, entry.scaleOffset, entry.scaleSize),
                (entry.sourceBiases, entry.biasOffset, entry.biasSize),
            ] {
                let source = try #require(companion)
                let shardData: Data
                if let cached = shards[source.shardPath] { shardData = cached } else {
                    let path = (snapshotDir as NSString).appendingPathComponent(source.shardPath)
                    shardData = try Data(contentsOf: URL(fileURLWithPath: path))
                    shards[source.shardPath] = shardData
                }
                let start = Int(source.absoluteOffset)
                let sourceSlice = shardData.subdata(in: start..<(start + Int(size)))
                let destSlice = outputBytes.subdata(in: Int(offset)..<(Int(offset) + Int(size)))
                #expect(sourceSlice == destSlice, "companion of \(entry.name)")
            }
            compared += 1
        }
        #expect(compared > 0)
    }

    @Test func fourBitQwenPlanAndWideningTransformsAreUnchanged() throws {
        let root = temporaryRoot("fourbit")
        defer { try? FileManager.default.removeItem(atPath: root) }
        _ = try SyntheticSnapshot.buildQwen(at: root, bits: 4)
        let metadata = try IndexLoader.load(snapshotDir: root)
        let arch = try ArchInfo.load(
            configPath: (root as NSString).appendingPathComponent("config.json"))
        let shardPath = (root as NSString)
            .appendingPathComponent("model-00001-of-00001.safetensors")
        let plan = try RepackPlanner.plan(
            meta: metadata, arch: arch, shardHeaders: [try parseHeader(path: shardPath)],
            outputDir: (root as NSString).appendingPathComponent("out"))
        let embedding = try #require(plan.resident.entries.first {
            $0.name == "language_model.model.embed_tokens.weight"
        })
        #expect(embedding.widensThreeBit == nil)
        #expect(embedding.widensQ4ToQ8 == false)
        #expect(embedding.quantSpec?.bits == 4)
        let router = try #require(plan.resident.entries.first {
            $0.name == "language_model.model.layers.0.mlp.gate.weight"
        })
        #expect(router.quantSpec?.bits == 8)
        #expect(router.widensThreeBit == nil)
    }


    @Test func qwen4ThreeBitSharedExpertGateWidensToEightBit() throws {
        let root = temporaryRoot("qwen4-gate")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let config: [String: Any] = [
            "model_type": "qwen4_moe",
            "quantization": ["bits": 3, "group_size": 64, "mode": "affine"],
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
                "layer_types": (0..<40).map { ($0 + 1) % 4 == 0 ? "full_attention" : "linear_attention" },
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
            ],
        ]
        let configPath = (root as NSString).appendingPathComponent("config.json")
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: configPath))
        let base = "model.layers.3.mlp.shared_expert_gate"
        let weight = SourceTensor(
            name: base + ".weight", shardPath: "s.safetensors", dtype: .u32,
            shape: [1, 192], absoluteOffset: 0, sizeBytes: 768)
        let scales = SourceTensor(
            name: base + ".scales", shardPath: "s.safetensors", dtype: .bf16,
            shape: [1, 32], absoluteOffset: 768, sizeBytes: 64)
        let biases = SourceTensor(
            name: base + ".biases", shardPath: "s.safetensors", dtype: .bf16,
            shape: [1, 32], absoluteOffset: 832, sizeBytes: 64)
        let embed = SourceTensor(
            name: "model.embed_tokens.weight", shardPath: "s.safetensors", dtype: .bf16,
            shape: [1, 1], absoluteOffset: 896, sizeBytes: 2)
        let arch = try ArchInfo.load(configPath: configPath)
        let headRows = NgramEmbeddingConfig(
            layer: arch.ngramLayer, ngramSize: arch.ngramSize, heads: arch.ngramHeads,
            headsPerNgram: arch.ngramHeadsPerNgram, vocabSizeBase: arch.ngramVocabSizeBase,
            shardCount: arch.ngramShardCount, embedDim: arch.ngramEmbedDim,
            convKernelSize: arch.ngramConvKernelSize, eosTokenID: Int32(arch.ngramEosTokenID))
            .derivedHashConstants(unigramVocabSize: arch.vocabSize).headVocabSizes
        var ngramTensors: [SourceTensor] = []
        var ngramOffset: UInt64 = 4096
        for shard in 0..<arch.ngramShardCount {
            let rows = UInt64(headRows[shard])
            let baseName = "model.layers.1.ple.ple_embedding.ngram_embedding.\(shard)"
            let columns = UInt64(arch.ngramEmbedDim / arch.ngramHeads * 3 / 32)
            let groups = UInt64(arch.ngramEmbedDim / arch.ngramHeads / 64)
            for (suffix, dtype, shape, size) in [
                (".weight", SourceTensor.Dtype.u32, [rows, columns], rows * columns * 4),
                (".scales", SourceTensor.Dtype.bf16, [rows, groups], rows * groups * 2),
                (".biases", SourceTensor.Dtype.bf16, [rows, groups], rows * groups * 2),
            ] {
                ngramTensors.append(SourceTensor(
                    name: baseName + suffix, shardPath: "s.safetensors",
                    dtype: dtype, shape: shape, absoluteOffset: ngramOffset, sizeBytes: size))
                ngramOffset += size
            }
        }
        let tensors = [embed, weight, scales, biases] + ngramTensors
        let index: [String: Any] = [
            "metadata": ["format": "mlx"],
            "weight_map": Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0.shardPath) }),
        ]
        try JSONSerialization.data(withJSONObject: index, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: (root as NSString).appendingPathComponent("model.safetensors.index.json")))
        let meta = try IndexLoader.load(snapshotDir: root)
        let header = Safetensors.Header(
            path: "s.safetensors", payloadBaseOffset: 0, tensors: tensors)
        let plan = try RepackPlanner.plan(
            meta: meta, arch: arch, shardHeaders: [header],
            outputDir: (root as NSString).appendingPathComponent("out"))
        let entry = try #require(plan.resident.entries.first {
            $0.name == "language_model.model.layers.3.mlp.shared_expert_gate.weight"
        })
        #expect(entry.widensThreeBit == .q3ToQ8)
        #expect(entry.quantSpec?.bits == 8)
        #expect(entry.sizeBytes == 2_048)
    }

    @Test func qwen4ThreeBitNgramTableWidensToFourBitWithExpectedOffsets() throws {
        let root = temporaryRoot("ngram3")
        defer { try? FileManager.default.removeItem(atPath: root) }
        let plan = try makeNgramPlan(at: root, bits: 3)
        let table = try #require(plan.ngramTable)
        #expect(table.rowWidth == 160)
        #expect(table.groupSize == 32)
        #expect(table.shards.count == 128)
        #expect(table.fileSize == 128 * 200)
        let first = try #require(table.shards.first)
        #expect(first.shardIndex == 0)
        #expect(first.rowStart == 0)
        #expect(first.rowCount == 2)
        #expect(first.weightOffset == 0)
        #expect(first.scaleOffset == 160)
        #expect(first.biasOffset == 180)
        #expect(first.weightTransform == .q3ToQ4)
        let copyPlan = try RangeCopyPlanner.plan(
            repackPlan: plan, rangeChunkBytes: 64 * 1024)
        let weightCopies = copyPlan.scalarCopies.filter {
            $0.destinationPath == table.path && $0.destinationOffset < 160
        }
        #expect(weightCopies.count == 1)
        #expect(weightCopies.first?.transform == .q3ToQ4)
        #expect(weightCopies.first?.size == 120)
        #expect(weightCopies.first?.destinationSize == 160)
    }

    @Test(arguments: [2, 5, 6])
    func ngramTablesWithOtherBitWidthsAreRejected(bits: Int) throws {
        let root = temporaryRoot("ngram-\(bits)")
        defer { try? FileManager.default.removeItem(atPath: root) }
        var caught: RepackError?
        do {
            _ = try makeNgramPlan(at: root, bits: bits)
        } catch let error as RepackError {
            caught = error
        }
        let error = try #require(caught)
        guard case .configurationInvalid(let detail) = error else {
            Issue.record("expected configurationInvalid, got \(error)")
            return
        }
        #expect(detail.contains("unsupported n-gram weight bit width \(bits)"))
    }

    private func makeNgramPlan(at root: String, bits: Int) throws -> RepackPlan {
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
        let config: [String: Any] = [
            "model_type": "qwen4_exp",
            "quantization": ["bits": bits, "group_size": 32, "mode": "affine"],
            "text_config": text,
        ]
        let configPath = (root as NSString).appendingPathComponent("config.json")
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: configPath))
        let columns = 160 * bits / 32
        var tensors: [SourceTensor] = []
        var offset: UInt64 = 0
        for shard in 0..<128 {
            let base = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.\(shard)"
            let rows: UInt64 = 2
            let weightBytes = rows * UInt64(columns) * 4
            let companionBytes = rows * 5 * 2
            for (suffix, dtype, shape, size) in [
                (".weight", SourceTensor.Dtype.u32, [rows, UInt64(columns)], weightBytes),
                (".scales", SourceTensor.Dtype.bf16, [rows, 5], companionBytes),
                (".biases", SourceTensor.Dtype.bf16, [rows, 5], companionBytes),
            ] {
                tensors.append(SourceTensor(
                    name: base + suffix, shardPath: "ngram.safetensors",
                    dtype: dtype, shape: shape, absoluteOffset: offset, sizeBytes: size))
                offset += size
            }
        }
        let index: [String: Any] = [
            "metadata": ["format": "mlx"],
            "weight_map": Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0.shardPath) }),
        ]
        try JSONSerialization.data(withJSONObject: index, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: (root as NSString).appendingPathComponent("model.safetensors.index.json")))
        let meta = try IndexLoader.load(snapshotDir: root)
        let arch = try ArchInfo.load(configPath: configPath)
        let header = Safetensors.Header(
            path: "ngram.safetensors", payloadBaseOffset: 0, tensors: tensors)
        return try RepackPlanner.plan(
            meta: meta, arch: arch, shardHeaders: [header],
            outputDir: (root as NSString).appendingPathComponent("out"))
    }

    private func threeBitToyArchConfig() -> ArchConfig {
        ArchConfig(
            hiddenSize: 128, intermediateSize: 64, moeIntermediateSize: 64,
            numHeads: 2, numKVHeads: 2, numFullKVHeads: 2,
            headDim: 64, fullHeadDim: 64, vocabSize: 256,
            slidingWindow: 0, finalLogitSoftcap: 0,
            ropeTheta: 10_000_000, fullRopeTheta: 10_000_000,
            partialRotaryFactor: 0.25, numLayers: 4, numExperts: 2, topKExperts: 2,
            tieWordEmbeddings: false, attentionKEqV: false,
            fullAttentionLayerMask: [2, 2, 2, 1], hiddenActivation: "silu",
            family: .qwen36, variant: .qwen36_35B_A3B,
            feedForwardKind: .mixtureOfExperts,
            attnOutputGate: true, attentionScale: 1.0 / 8.0,
            embeddingScaledBySqrtHidden: false, routerScaled: false,
            ffnSandwichNorms: false, sharedExpertGated: true, ropeNeoxSubdim: true,
            linearAttention: LinearAttentionConfig(
                numKHeads: 2, numVHeads: 4, keyHeadDim: 32, valueHeadDim: 32,
                convKernelSize: 4))
    }

    private func writeToyConfig(at dir: String) throws -> String {
        let textConfig: [String: Any] = [
            "hidden_size": 128,
            "shared_expert_intermediate_size": 64,
            "moe_intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 256,
            "num_hidden_layers": 4,
            "num_experts": 2,
            "num_experts_per_tok": 2,
            "layer_types": ["linear_attention", "linear_attention",
                            "linear_attention", "full_attention"],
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
            "quantization": ["bits": 4, "group_size": 64, "mode": "affine"],
            "text_config": textConfig,
        ]
        let path = (dir as NSString).appendingPathComponent("config.json")
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: path))
        return path
    }

    private func packThreeBit(_ codes: [UInt8]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: codes.count / 8 * 3)
        for group in 0..<(codes.count / 8) {
            var bits: UInt32 = 0
            for i in 0..<8 {
                bits |= UInt32(codes[group * 8 + i]) << UInt32(3 * i)
            }
            out[group * 3] = UInt8(bits & 0xff)
            out[group * 3 + 1] = UInt8((bits >> 8) & 0xff)
            out[group * 3 + 2] = UInt8((bits >> 16) & 0xff)
        }
        return out
    }

    private func unpackFourBit(_ bytes: [UInt8]) -> [UInt8] {
        var codes: [UInt8] = []
        codes.reserveCapacity(bytes.count * 2)
        for byte in bytes {
            codes.append(byte & 0x0f)
            codes.append(byte >> 4)
        }
        return codes
    }

    private func convert(_ bytes: [UInt8], transform: RangeCopyTransform) throws -> [UInt8] {
        let capacity = max(bytes.count, bytes.count / 3 * 8 + 8)
        var source = bytes + [UInt8](repeating: 0, count: capacity - bytes.count)
        return try source.withUnsafeMutableBytes { raw -> [UInt8] in
            let count = try WriterCore.convertInPlace(
                raw.baseAddress!, byteCount: bytes.count, transform: transform)
            let out = UnsafeBufferPointer(
                start: raw.baseAddress?.assumingMemoryBound(to: UInt8.self), count: count)
            return Array(out)
        }
    }

    private func convertInChunks(_ bytes: [UInt8], transform: RangeCopyTransform,
                                 chunkBytes: Int) throws -> [UInt8] {
        var out: [UInt8] = []
        var offset = 0
        while offset < bytes.count {
            let count = min(chunkBytes, bytes.count - offset)
            out += try convert(Array(bytes[offset..<(offset + count)]), transform: transform)
            offset += count
        }
        return out
    }

    private func parseHeader(path: String) throws -> Safetensors.Header {
        let fd = try Posix.openRead(path)
        defer { close(fd) }
        var headerSize: UInt64 = 0
        try withUnsafeMutableBytes(of: &headerSize) {
            try Posix.preadAll(fd: fd, path: path, buf: $0.baseAddress!,
                               count: 8, offset: 0)
        }
        headerSize = UInt64(littleEndian: headerSize)
        var headerData = Data(count: Int(headerSize))
        try headerData.withUnsafeMutableBytes {
            try Posix.preadAll(fd: fd, path: path, buf: $0.baseAddress!,
                               count: $0.count, offset: 8)
        }
        return try Safetensors.parseHeaderBytes(
            path: path, fileSize: try Posix.fileSize(fd: fd, path: path),
            headerBytes: headerData)
    }

    private func temporaryRoot(_ tag: String) -> String {
        let path = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("tuff-threebit-\(tag)-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(atPath: path,
                                                 withIntermediateDirectories: true)
        return path
    }
}
