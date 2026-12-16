import Metal
import Testing

@testable import TUFFEngine

@Suite struct ModelRuntimeSchemaValidationTests {
    @Test func rejectsMissingRequiredResidentTensor() throws {
        let model = try loadToy()
        var entries = model.residentIndex.entries
        entries["language_model.model.embed_tokens.weight"] = nil
        let index = ResidentIndex(header: model.residentIndex.header, entries: entries)

        #expect(throws: ModelError.self) {
            try Model.validateRuntimeSchema(
                residentIndex: index,
                layout: model.packedExpertsLayout,
                manifest: model.manifest,
                config: .gemma4Toy())
        }
    }

    @Test func rejectsMissingRoutedTensorRole() throws {
        let model = try loadToy()
        let layout = replacingExpert(model.packedExpertsLayout, layer: 0, expert: 0) { expert in
            var tensors = expert.subTensors
            tensors["gate"] = nil
            return ExpertEntry(
                expert: expert.expert,
                physicalRank: expert.physicalRank,
                offset: expert.offset,
                size: expert.size,
                subTensors: tensors)
        }

        #expect(throws: ModelError.self) {
            try Model.validateRuntimeSchema(
                residentIndex: model.residentIndex,
                layout: layout,
                manifest: model.manifest,
                config: .gemma4Toy())
        }
    }

    @Test func rejectsNonuniformRoutedTensorMetadata() throws {
        let model = try loadToy()
        let layout = replacingExpert(model.packedExpertsLayout, layer: 0, expert: 1) { expert in
            var tensors = expert.subTensors
            let gate = tensors["gate"]!
            tensors["gate"] = SubTensorEntry(
                offset: gate.offset + 1,
                size: gate.size,
                dtype: gate.dtype,
                shape: gate.shape,
                bits: gate.bits)
            return ExpertEntry(
                expert: expert.expert,
                physicalRank: expert.physicalRank,
                offset: expert.offset,
                size: expert.size,
                subTensors: tensors)
        }

        #expect(throws: ModelError.self) {
            try Model.validateRuntimeSchema(
                residentIndex: model.residentIndex,
                layout: layout,
                manifest: model.manifest,
                config: .gemma4Toy())
        }
    }

    @Test func rejectsRoutedTensorRangeOutsideUInt32() throws {
        let model = try loadToy()
        let layout = replacingExpert(model.packedExpertsLayout, layer: 0, expert: 0) { expert in
            var tensors = expert.subTensors
            let gate = tensors["gate"]!
            tensors["gate"] = SubTensorEntry(
                offset: UInt64(UInt32.max),
                size: 2,
                dtype: gate.dtype,
                shape: gate.shape,
                bits: gate.bits)
            return ExpertEntry(
                expert: expert.expert,
                physicalRank: expert.physicalRank,
                offset: expert.offset,
                size: expert.size,
                subTensors: tensors)
        }

        #expect(throws: ModelError.self) {
            try Model.validateRuntimeSchema(
                residentIndex: model.residentIndex,
                layout: layout,
                manifest: model.manifest,
                config: .gemma4Toy())
        }
    }

    @Test func rejectsMalformedResidentAffineMetadata() throws {
        let model = try loadToy()
        let name = "language_model.model.embed_tokens.weight"
        let entry = try #require(model.residentIndex.entries[name])
        let invalidEntries = [
            copy(entry, dtype: 1),
            copy(entry, shape: (entry.shape.0, entry.shape.1 + 1, 0, 0)),
            copy(entry, sizeBytes: entry.sizeBytes + 1),
            copy(entry, scaleSize: entry.scaleSize + 2),
            copy(entry, fileOffset: entry.fileOffset + 1),
            copy(entry, scaleOffset: entry.scaleOffset + 1),
            copy(entry, biasSize: entry.biasSize + 2),
            copy(entry, biasOffset: entry.biasOffset + 1),
        ]

        for invalid in invalidEntries {
            var entries = model.residentIndex.entries
            entries[name] = invalid
            let index = ResidentIndex(header: model.residentIndex.header, entries: entries)
            #expect(throws: ModelError.self) {
                try Model.validateRuntimeSchema(
                    residentIndex: index,
                    layout: model.packedExpertsLayout,
                    manifest: model.manifest,
                    config: .gemma4Toy())
            }
        }
    }

    @Test func rejectsMalformedRoutedAffineMetadata() throws {
        let model = try loadToy()
        let gate = try #require(model.packedExpertsLayout.layers[0].experts[0].subTensors["gate"])
        let invalidEntries = [
            SubTensorEntry(offset: gate.offset, size: gate.size, dtype: "BF16",
                           shape: gate.shape, bits: gate.bits),
            SubTensorEntry(offset: gate.offset, size: gate.size, dtype: gate.dtype,
                           shape: [gate.shape[0], gate.shape[1] + 1], bits: gate.bits),
            SubTensorEntry(offset: gate.offset, size: gate.size, dtype: gate.dtype,
                           shape: gate.shape, bits: 8),
            SubTensorEntry(offset: gate.offset, size: gate.size + 1, dtype: gate.dtype,
                           shape: gate.shape, bits: gate.bits),
            SubTensorEntry(offset: gate.offset + 1, size: gate.size, dtype: gate.dtype,
                           shape: gate.shape, bits: gate.bits),
        ]

        for invalid in invalidEntries {
            let layout = replacingRoleForAllExperts(
                model.packedExpertsLayout, layer: 0, role: "gate", with: invalid)
            #expect(throws: ModelError.self) {
                try Model.validateRuntimeSchema(
                    residentIndex: model.residentIndex,
                    layout: layout,
                    manifest: model.manifest,
                    config: .gemma4Toy())
            }
        }
    }

    @Test func rejectsExecutableLoadWithoutQuantMetadata() throws {
        let directory = try ModelLoaderTests.writeToySynthetic(includeQuant: false)
        let device = try #require(MTLCreateSystemDefaultDevice())
        #expect(throws: ModelError.self) {
            try Model.load(directoryURL: directory, device: device, expecting: .gemma4Toy())
        }
    }

    @Test func rejectsOverflowingDerivedDimensions() throws {
        let model = try loadToy()
        let toy = ArchConfig.gemma4Toy()
        let config = ArchConfig(
            hiddenSize: toy.hiddenSize,
            intermediateSize: toy.intermediateSize,
            moeIntermediateSize: toy.moeIntermediateSize,
            numHeads: Int.max,
            numKVHeads: toy.numKVHeads,
            numFullKVHeads: toy.numFullKVHeads,
            headDim: 2,
            fullHeadDim: toy.fullHeadDim,
            vocabSize: toy.vocabSize,
            slidingWindow: toy.slidingWindow,
            finalLogitSoftcap: toy.finalLogitSoftcap,
            ropeTheta: toy.ropeTheta,
            fullRopeTheta: toy.fullRopeTheta,
            partialRotaryFactor: toy.partialRotaryFactor,
            numLayers: toy.numLayers,
            numExperts: toy.numExperts,
            topKExperts: toy.topKExperts,
            tieWordEmbeddings: toy.tieWordEmbeddings,
            attentionKEqV: toy.attentionKEqV,
            fullAttentionLayerMask: toy.fullAttentionLayerMask,
            hiddenActivation: toy.hiddenActivation)
        #expect(throws: ModelError.self) {
            try Model.validateRuntimeSchema(
                residentIndex: model.residentIndex,
                layout: model.packedExpertsLayout,
                manifest: model.manifest,
                config: config)
        }
    }

    @Test func rejectsFlintLowBitGateOverride() throws {
        let manifest = try loadToy().manifest
        let index = flintResidentIndex()
        for bits in [4, 8] {
            try Model.validateRuntimeSchema(
                residentIndex: index, layout: flintLayout(gateBits: bits),
                manifest: manifest, config: .flint40B)
        }
        for bits in [2, 3, 5, 6] {
            #expect {
                try Model.validateRuntimeSchema(
                    residentIndex: index, layout: flintLayout(gateBits: bits),
                    manifest: manifest, config: .flint40B)
            } throws: { "\($0)".contains("gate has unsupported affine quantization") }
        }
    }

    private func flintResidentIndex() -> ResidentIndex {
        let config = ArchConfig.flint40B
        let hidden = config.hiddenSize
        var entries: [String: ResidentIndexEntry] = [:]
        func bf16(_ name: String, _ count: Int) {
            entries[name] = ResidentIndexEntry(
                name: name, dtype: 1, fileOffset: 0, sizeBytes: UInt64(count * 2),
                shape: (UInt32(count), 0, 0, 0),
                scaleOffset: 0, scaleSize: 0, biasOffset: 0, biasSize: 0)
        }
        func int4(_ name: String, _ rows: Int, _ columns: Int) {
            let aux = UInt64(rows * columns / 64 * 2)
            entries[name] = ResidentIndexEntry(
                name: name, dtype: 0, fileOffset: 0, sizeBytes: UInt64(rows * columns / 2),
                shape: (UInt32(rows), UInt32(columns), 0, 0),
                scaleOffset: 0, scaleSize: aux, biasOffset: 0, biasSize: aux)
        }
        int4("language_model.model.embed_tokens.weight", config.vocabSize, hidden)
        int4("language_model.lm_head.weight", config.vocabSize, hidden)
        bf16("language_model.model.norm.weight", hidden)
        for layer in 0..<config.numLayers {
            let prefix = "language_model.model.layers.\(layer)"
            bf16("\(prefix).input_layernorm.weight", hidden)
            bf16("\(prefix).post_attention_layernorm.weight", hidden)
            bf16("\(prefix).self_attn.q_norm.weight", config.headDim)
            bf16("\(prefix).self_attn.k_norm.weight", config.headDim)
            bf16("\(prefix).self_attn.sinks", config.numHeads)
            int4("\(prefix).self_attn.q_proj.weight", config.numHeads * config.headDim, hidden)
            int4("\(prefix).self_attn.k_proj.weight", config.numKVHeads * config.headDim, hidden)
            int4("\(prefix).self_attn.v_proj.weight", config.numKVHeads * config.headDim, hidden)
            int4("\(prefix).self_attn.o_proj.weight", hidden, config.numHeads * config.headDim)
            let mlp = layer < 2 ? "\(prefix).mlp" : "\(prefix).mlp.shared_expert"
            let width = config.ffnIntermediateSize(layer: layer)
            int4("\(mlp).gate_proj.weight", width, hidden)
            int4("\(mlp).up_proj.weight", width, hidden)
            int4("\(mlp).down_proj.weight", hidden, width)
            if layer >= 2 { int4("\(prefix).mlp.gate.weight", config.numExperts, hidden) }
        }
        return ResidentIndex(
            header: ResidentIndexHeader(
                indexSize: 0, residentSize: 0, entryCount: UInt64(entries.count)),
            entries: entries)
    }

    private func flintLayout(gateBits: Int) -> PackedExpertsLayout {
        let config = ArchConfig.flint40B
        var tensors: [String: SubTensorEntry] = [:]
        var offset: UInt64 = 0
        func add(_ name: String, _ size: Int, _ dtype: String, _ shape: [Int], _ bits: Int?) {
            tensors[name] = SubTensorEntry(
                offset: offset, size: UInt64(size), dtype: dtype,
                shape: shape.map(UInt32.init), bits: bits)
            offset += UInt64(size)
        }
        for (role, rows, columns, bits) in [
            ("gate", config.moeIntermediateSize, config.hiddenSize, gateBits),
            ("up", config.moeIntermediateSize, config.hiddenSize, 4),
            ("down", config.hiddenSize, config.moeIntermediateSize, 4),
        ] {
            add(role, rows * columns * bits / 8, "U32", [rows, columns], bits)
            for component in ["scales", "biases"] {
                add("\(role)_\(component)", rows * columns / 64 * 2, "BF16",
                    [rows, columns / 64], nil)
            }
        }
        let expert = ExpertEntry(expert: 0, offset: 0, size: offset, subTensors: tensors)
        return PackedExpertsLayout(
            expertStride: offset, numLayers: config.numLayers, expertsPerLayer: 1,
            layers: (0..<config.numLayers).map {
                LayerLayout(layer: $0, file: "layer_\($0).bin", experts: $0 < 2 ? [] : [expert])
            })
    }

    private func loadToy() throws -> Model {
        let directory = try ModelLoaderTests.writeToySynthetic()
        let device = try #require(MTLCreateSystemDefaultDevice())
        return try Model.load(
            directoryURL: directory,
            device: device,
            expecting: .gemma4Toy())
    }

    private func replacingExpert(
        _ layout: PackedExpertsLayout,
        layer layerIndex: Int,
        expert expertIndex: Int,
        transform: (ExpertEntry) -> ExpertEntry
    ) -> PackedExpertsLayout {
        var layers = layout.layers
        let layer = layers[layerIndex]
        var experts = layer.experts
        experts[expertIndex] = transform(experts[expertIndex])
        layers[layerIndex] = LayerLayout(
            layer: layer.layer,
            file: layer.file,
            experts: experts)
        return PackedExpertsLayout(
            expertStride: layout.expertStride,
            numLayers: layout.numLayers,
            expertsPerLayer: layout.expertsPerLayer,
            layers: layers)
    }

    private func replacingRoleForAllExperts(
        _ layout: PackedExpertsLayout,
        layer layerIndex: Int,
        role: String,
        with replacement: SubTensorEntry
    ) -> PackedExpertsLayout {
        var layers = layout.layers
        let layer = layers[layerIndex]
        let experts = layer.experts.map { expert in
            var tensors = expert.subTensors
            tensors[role] = replacement
            return ExpertEntry(
                expert: expert.expert,
                physicalRank: expert.physicalRank,
                offset: expert.offset,
                size: expert.size,
                subTensors: tensors)
        }
        layers[layerIndex] = LayerLayout(layer: layer.layer, file: layer.file, experts: experts)
        return PackedExpertsLayout(
            expertStride: layout.expertStride,
            numLayers: layout.numLayers,
            expertsPerLayer: layout.expertsPerLayer,
            layers: layers)
    }

    private func copy(
        _ entry: ResidentIndexEntry,
        dtype: UInt8? = nil,
        fileOffset: UInt64? = nil,
        sizeBytes: UInt64? = nil,
        shape: (UInt32, UInt32, UInt32, UInt32)? = nil,
        scaleOffset: UInt64? = nil,
        scaleSize: UInt64? = nil,
        biasOffset: UInt64? = nil,
        biasSize: UInt64? = nil
    ) -> ResidentIndexEntry {
        ResidentIndexEntry(
            name: entry.name,
            dtype: dtype ?? entry.dtype,
            fileOffset: fileOffset ?? entry.fileOffset,
            sizeBytes: sizeBytes ?? entry.sizeBytes,
            shape: shape ?? entry.shape,
            scaleOffset: scaleOffset ?? entry.scaleOffset,
            scaleSize: scaleSize ?? entry.scaleSize,
            biasOffset: biasOffset ?? entry.biasOffset,
            biasSize: biasSize ?? entry.biasSize)
    }
}
