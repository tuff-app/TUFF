import Foundation
import TUFFFormat
import TUFFRuntimeDescriptions

/// The on-disk contract of a DeepSeek V4.1 install: every tensor the runner
/// binds, with the type, shape and byte count its kernels assume. Checked
/// before any weight is mapped, so a damaged or altered install is refused
/// instead of being read out of bounds.
extension ModelRuntimeSchemaValidator {
    static func validateDeepSeekSchema(residentIndex: ResidentIndex, layout: PackedExpertsLayout,
                                       manifest: Manifest, config: ArchConfig) throws {
        let ds = config.deepseek
        guard ds.isEnabled, ds.compressRatios.count == config.numLayers, config.hiddenSize % 32 == 0,
              config.moeIntermediateSize % 32 == 0, config.headDim % 32 == 0, ds.queryRank % 32 == 0,
              ds.outputRank % 32 == 0, ds.outputGroups > 0, ds.indexHeadDim % 32 == 0,
              config.numHeads * config.headDim % ds.outputGroups == 0,
              ds.engramLayers.count == ds.engramRows.count, ds.engramHeadDim % 32 == 0 else {
            throw ModelError.indexCorrupt(detail: "DeepSeek architecture is not one this runtime supports")
        }
        let hidden = config.hiddenSize, head = config.headDim, intermediate = config.moeIntermediateSize

        func entry(_ name: String) throws -> ResidentIndexEntry {
            guard let entry = residentIndex.entries[name] else {
                throw ModelError.indexCorrupt(detail: "missing required resident tensor \(name)")
            }
            return entry
        }
        func shapeMatches(_ entry: ResidentIndexEntry, _ shape: [Int]) -> Bool {
            let padded = shape.map(UInt32.init) + Array(repeating: UInt32(0), count: 4 - shape.count)
            return entry.shape.0 == padded[0] && entry.shape.1 == padded[1]
                && entry.shape.2 == padded[2] && entry.shape.3 == padded[3]
        }
        func plain(_ name: String, _ dtype: GTurboFormatV1.DType, _ shape: [Int]) throws {
            let found = try entry(name)
            let width: UInt64 = dtype == .fp32 ? 4 : 2
            guard found.dtype == dtype.rawValue, shapeMatches(found, shape),
                  found.sizeBytes == shape.reduce(width, { $0 * UInt64($1) }),
                  found.scaleSize == 0, found.biasSize == 0, found.fileOffset % 4 == 0 else {
                throw ModelError.indexCorrupt(detail: "\(name) does not match the required DeepSeek schema")
            }
        }
        /// E4M3 codes with one E8M0 exponent per 32 values.
        func mxfp8(_ name: String, rows: Int, columns: Int) throws {
            let found = try entry(name)
            let size = UInt64(rows) * UInt64(columns)
            guard columns % 32 == 0, found.dtype == GTurboFormatV1.DType.u32.rawValue,
                  shapeMatches(found, [rows, columns]), found.sizeBytes == size,
                  found.scaleSize == size / 32, found.biasSize == 0,
                  found.fileOffset % 4 == 0, found.scaleOffset % 4 == 0 else {
                throw ModelError.indexCorrupt(detail: "\(name) does not match the required DeepSeek MXFP8 schema")
            }
        }

        try plain("language_model.model.embed_tokens.weight", .bf16, [config.vocabSize, hidden])
        try plain("language_model.lm_head.weight", .bf16, [config.vocabSize, hidden])
        try plain("language_model.model.norm.weight", .bf16, [hidden])
        guard layout.layers.count == config.numLayers, layout.expertsPerLayer == config.numExperts else {
            throw ModelError.indexCorrupt(detail: "DeepSeek expert layout does not cover every layer")
        }
        for layer in 0..<config.numLayers {
            let prefix = "language_model.model.layers.\(layer)."
            let attention = prefix + "attn."
            try plain(attention + "attn_sink", .fp32, [config.numHeads])
            try plain(attention + "kv_norm.weight", .bf16, [head])
            try plain(attention + "q_norm.weight", .bf16, [ds.queryRank])
            try mxfp8(attention + "wkv.weight", rows: head, columns: hidden)
            try mxfp8(attention + "wq_a.weight", rows: ds.queryRank, columns: hidden)
            try mxfp8(attention + "wq_b.weight", rows: config.numHeads * head, columns: ds.queryRank)
            try mxfp8(attention + "wo_a.weight", rows: ds.outputGroups * ds.outputRank,
                      columns: config.numHeads * head / ds.outputGroups)
            try mxfp8(attention + "wo_b.weight", rows: hidden, columns: ds.outputGroups * ds.outputRank)
            if ds.kvSourceLayers.contains(layer) {
                try plain(attention + "compressor.wkv.weight", .bf16, [head, hidden])
                try plain(attention + "compressor.norm.weight", .bf16, [head])
                if ds.compressRatios[layer] > 1 {
                    try plain(attention + "compressor.wgate.weight", .bf16, [head, hidden])
                }
                try plain(attention + "indexer.k_norm.weight", .bf16, [ds.indexHeadDim])
                try plain(attention + "indexer.wk.weight", .bf16, [ds.indexHeadDim, head])
            }
            if ds.indexSourceLayers.contains(layer) {
                try plain(attention + "indexer.weights_proj.weight", .bf16, [ds.indexHeads, hidden])
                try mxfp8(attention + "indexer.wq_b.weight", rows: ds.indexHeads * ds.indexHeadDim,
                          columns: ds.queryRank)
            }
            if ds.engramLayers.contains(layer) {
                try plain(prefix + "engram.k_weight", .bf16, [ds.streams, hidden])
                try plain(prefix + "engram.q_weight", .bf16, [ds.streams, hidden])
                try mxfp8(prefix + "engram.wkv.weight", rows: (ds.streams + 1) * hidden,
                          columns: ds.engramRowsPerToken * ds.engramHeadDim)
            }
            try plain(prefix + "attn_norm.weight", .bf16, [hidden])
            try plain(prefix + "ffn_norm.weight", .bf16, [hidden])
            for block in ["attn", "ffn"] {
                try plain(prefix + "hc_\(block)_fn", .fp32, [ds.streams * (ds.streams + 2), ds.streams * hidden])
                try plain(prefix + "hc_\(block)_base", .fp32, [ds.streams * (ds.streams + 2)])
                try plain(prefix + "hc_\(block)_scale", .fp32, [3])
            }
            try plain(prefix + "ffn.gate.weight", .bf16, [config.numExperts, hidden])
            try plain(prefix + "ffn.gate.bias", .fp32, [config.numExperts])
            try mxfp8(prefix + "ffn.shared_experts.w1.weight", rows: intermediate, columns: hidden)
            try mxfp8(prefix + "ffn.shared_experts.w3.weight", rows: intermediate, columns: hidden)
            try mxfp8(prefix + "ffn.shared_experts.w2.weight", rows: hidden, columns: intermediate)

            // One layout for every expert of every layer, so one set of
            // offsets serves all of them.
            guard let found = layout.layers.first(where: { $0.layer == layer }),
                  found.experts.count == config.numExperts else {
                throw ModelError.indexCorrupt(detail: "DeepSeek layer \(layer) has no routed experts")
            }
            var offset: UInt64 = 0
            var expected: [(String, String, [Int], Int?, UInt64, UInt64)] = []
            for (role, rows, columns) in [("gate", intermediate, hidden), ("up", intermediate, hidden),
                                          ("down", hidden, intermediate)] {
                let codes = UInt64(rows * columns / 2), scales = UInt64(rows * columns / 32)
                expected.append((role, "U32", [rows, columns], 4, offset, codes))
                expected.append((role + "_scales", "U8", [rows, columns / 32], nil, offset + codes, scales))
                offset += codes + scales
            }
            for expert in found.experts {
                guard expert.subTensors.count == expected.count, expert.size == layout.expertStride,
                      offset <= expert.size, expected.allSatisfy({ name, dtype, shape, bits, start, size in
                          guard let tensor = expert.subTensors[name] else { return false }
                          return tensor.dtype == dtype && tensor.shape == shape.map(UInt32.init)
                              && tensor.bits == bits && tensor.offset == start && tensor.size == size
                      }) else {
                    throw ModelError.indexCorrupt(
                        detail: "DeepSeek layer \(layer) experts do not match the required schema")
                }
            }
        }

        guard let table = manifest.ngramTable, table.rowWidth == ds.engramHeadDim, table.groupSize == 32,
              table.layerIndex == ds.engramLayers.first,
              table.shards.map(\.rowCount) == ds.engramRows.map(UInt64.init),
              table.rowCount == ds.engramRows.reduce(UInt64(0), { $0 + UInt64($1) }),
              let file = manifest.files[table.file] else {
            throw ModelError.indexCorrupt(detail: "DeepSeek Engram table does not match the required schema")
        }
        var start: UInt64 = 0, end: UInt64 = 0
        for shard in table.shards {
            let codes = shard.rowCount * UInt64(table.rowWidth / 2), aux = shard.rowCount * UInt64(table.rowWidth / 16)
            guard shard.rowStart == start, shard.weightOffset == end, shard.scaleOffset == end + codes,
                  shard.biasOffset == end + codes + aux else {
                throw ModelError.indexCorrupt(detail: "DeepSeek Engram table regions are not contiguous")
            }
            start += shard.rowCount
            end += codes + 2 * aux
        }
        guard file.size == end else {
            throw ModelError.indexCorrupt(detail: "DeepSeek Engram table has the wrong size")
        }
    }
}
