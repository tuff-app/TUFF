import Darwin
import Foundation
import TUFFModelCatalog

// Converts an upstream multi-token prediction head into the
// `head.safetensors` file the engine reads from `<model>.mtp/`.
//
// These are ports of `Scripts/convert_gemma_drafter.py`,
// `Scripts/convert_mtp_head.py` and `Scripts/convert_qwen4_mtp.py`. The output
// must be byte-for-byte what the scripts write, so the float math follows
// numpy's float32 order exactly: group minimum and maximum, `(hi - lo) /
// levels` in float32, the scale and bias rounded to their stored 16-bit type
// before the codes are taken, and codes rounded half to even (`np.rint`).
// The header is the JSON `json.dumps` writes: metadata first, then tensors in
// code point order, padded with spaces to a multiple of 8 bytes.
//
// DeepSeek's drafter has no script. It is published in the formats its model
// uses, so nothing is quantized: see `PlanBuilder.deepseek`.

/// One tensor in an upstream safetensors shard. `start` is absolute in the file.
public struct MTPSourceTensor: Sendable, Equatable {
    public let file: String
    public let name: String
    public let dtype: String
    public let shape: [Int]
    public let start: UInt64
    public let byteCount: UInt64

    public init(file: String, name: String, dtype: String, shape: [Int],
                start: UInt64, byteCount: UInt64) {
        self.file = file
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.start = start
        self.byteCount = byteCount
    }

    var elementCount: Int { shape.reduce(1, *) }
}

/// A byte range of one upstream file.
public struct MTPSourceRange: Codable, Sendable, Equatable, Hashable {
    public let file: String
    public let offset: UInt64
    public let length: UInt64

    public init(file: String, offset: UInt64, length: UInt64) {
        self.file = file
        self.offset = offset
        self.length = length
    }
}

/// Reads byte ranges of the upstream files, from a folder, a download cache or
/// a test fixture.
public protocol MTPHeadSourceReader {
    func read(file: String, offset: UInt64, count: Int, into buffer: UnsafeMutableRawPointer) throws
}

/// Small files and header ranges the planner needs before it can name a
/// tensor. A remote implementation fetches them over HTTP.
public protocol MTPHeadMetadataFetcher {
    /// The whole file, or nil when the repository has no such file.
    func file(_ name: String) async throws -> Data?
    func range(_ name: String, offset: UInt64, count: Int) async throws -> Data
}

/// The upstream files the converter planned against.
public struct MTPHeadSourceMetadata: Sendable {
    public let config: Data
    /// Tensors of every shard the converter reads, by name.
    public let tensors: [String: MTPSourceTensor]
    /// For Qwen 4 and DeepSeek: every name of the head the index lists.
    public let indexedNames: [String]

    public init(config: Data, tensors: [String: MTPSourceTensor], indexedNames: [String] = []) {
        self.config = config
        self.tensors = tensors
        self.indexedNames = indexedNames
    }
}

public enum MTPHeadConverter {
    public static let headFileName = "head.safetensors"
    static let maxHeaderBytes: UInt64 = 100 * 1024 * 1024
    static let maxConfigBytes = 16 * 1024 * 1024

    // MARK: - Metadata

    /// Reads config.json, the shard index when the format uses one, and the
    /// header of every shard holding a tensor the head needs.
    public static func loadMetadata(format: TUFFMTPHeadFormat,
                                    fetcher: some MTPHeadMetadataFetcher) async throws -> MTPHeadSourceMetadata {
        guard let config = try await fetcher.file("config.json") else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "missing")
        }
        switch format {
        case .gemma4Drafter:
            return MTPHeadSourceMetadata(
                config: config,
                tensors: try await shardTensors("model.safetensors", fetcher: fetcher))
        case .qwen35MTP:
            // As the script: the shards the index lists for `mtp.*`, or the
            // single file when the repository has no index.
            var shards = ["model.safetensors"]
            if let data = try await fetcher.file("model.safetensors.index.json") {
                shards = Array(Set(try weightMap(data).filter { $0.key.hasPrefix("mtp.") }.values)).sorted()
            }
            var tensors: [String: MTPSourceTensor] = [:]
            for shard in shards {
                for (name, tensor) in try await shardTensors(shard, fetcher: fetcher)
                where name.hasPrefix("mtp.") {
                    tensors[name] = tensor
                }
            }
            return MTPHeadSourceMetadata(config: config, tensors: tensors)
        case .qwen4MTP, .deepseekDSpark:
            guard let data = try await fetcher.file("model.safetensors.index.json") else {
                throw RepackError.indexJsonInvalid(path: "model.safetensors.index.json", detail: "missing")
            }
            let map = try weightMap(data)
            let prefix = format == .qwen4MTP ? "mtp." : "language_model.mtp."
            let names = map.keys.filter { $0.hasPrefix(prefix) }.sorted(by: codePointLess)
            var tensors: [String: MTPSourceTensor] = [:]
            for shard in Set(names.compactMap { map[$0] }).sorted() {
                let shardTensors = try await shardTensors(shard, fetcher: fetcher)
                for name in names where map[name] == shard {
                    guard let tensor = shardTensors[name] else {
                        throw RepackError.missingTensor(name: name)
                    }
                    tensors[name] = tensor
                }
            }
            return MTPHeadSourceMetadata(config: config, tensors: tensors, indexedNames: names)
        }
    }

    static func weightMap(_ data: Data) throws -> [String: String] {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let map = root["weight_map"] as? [String: String] else {
            throw RepackError.indexJsonInvalid(path: "model.safetensors.index.json",
                                               detail: "no weight_map")
        }
        return map
    }

    static func shardTensors(_ shard: String,
                             fetcher: some MTPHeadMetadataFetcher) async throws -> [String: MTPSourceTensor] {
        let prefix = try await fetcher.range(shard, offset: 0, count: 8)
        guard prefix.count == 8 else {
            throw RepackError.safetensorsHeaderInvalid(path: shard, detail: "short length prefix")
        }
        let n = prefix.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard n > 0, n <= maxHeaderBytes else {
            throw RepackError.safetensorsHeaderTooLarge(path: shard, size: n)
        }
        let header = try await fetcher.range(shard, offset: 8, count: Int(n))
        return try parseHeader(header, file: shard, dataStart: 8 + n)
    }

    /// The largest value accepted for an offset or a dimension: 2^44, far
    /// above any real head and far below overflow.
    static let headerValueLimit = 1 << 44
    /// The most elements one tensor may have: 2^31. The largest real one, a
    /// Qwen 4 expert block, has 2^29.
    static let tensorElementLimit = 1 << 31

    static func boundedIntegers(_ values: [NSNumber]) -> [Int]? {
        var result: [Int] = []
        for value in values {
            let double = value.doubleValue
            guard double >= 0, double <= Double(headerValueLimit), double.rounded() == double else { return nil }
            result.append(Int(double))
        }
        return result
    }

    static func boundedProduct(_ shape: [Int]) -> Int? {
        var product = 1
        for dimension in shape {
            let (next, overflow) = product.multipliedReportingOverflow(by: dimension)
            guard !overflow, next <= tensorElementLimit else { return nil }
            product = next
        }
        return product
    }

    static func parseHeader(_ data: Data, file: String, dataStart: UInt64) throws -> [String: MTPSourceTensor] {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw RepackError.safetensorsHeaderInvalid(path: file, detail: "not an object")
        }
        var tensors: [String: MTPSourceTensor] = [:]
        for (name, value) in root where name != "__metadata__" {
            // Every number must be a whole number in a range no real tensor
            // exceeds, so later sums and products of them cannot overflow.
            guard let entry = value as? [String: Any],
                  let dtype = entry["dtype"] as? String,
                  let shapeValues = entry["shape"] as? [NSNumber],
                  let offsetValues = entry["data_offsets"] as? [NSNumber],
                  let shape = Self.boundedIntegers(shapeValues),
                  let offsets = Self.boundedIntegers(offsetValues),
                  shape.count <= 8, shape.allSatisfy({ $0 > 0 }),
                  offsets.count == 2, offsets[0] <= offsets[1],
                  Self.boundedProduct(shape) != nil else {
                throw RepackError.safetensorsHeaderInvalid(path: file, detail: "bad entry \(name)")
            }
            tensors[name] = MTPSourceTensor(
                file: file, name: name, dtype: dtype, shape: shape,
                start: dataStart + UInt64(offsets[0]), byteCount: UInt64(offsets[1] - offsets[0]))
        }
        return tensors
    }

    // MARK: - Plan

    /// Plans the output file: every tensor's place in it and the upstream
    /// bytes each one is made from. `sourceLabel` is what the scripts record
    /// as `source` (`<repo>@<revision>`).
    public static func plan(format: TUFFMTPHeadFormat,
                            metadata: MTPHeadSourceMetadata,
                            sourceLabel: String) throws -> MTPHeadConversionPlan {
        var builder = PlanBuilder(metadata: metadata)
        let fields: [(String, String)]
        switch format {
        case .gemma4Drafter: fields = try builder.gemma(sourceLabel: sourceLabel)
        case .qwen35MTP: fields = try builder.qwen35(sourceLabel: sourceLabel)
        case .qwen4MTP: fields = try builder.qwen4(sourceLabel: sourceLabel)
        case .deepseekDSpark: fields = try builder.deepseek(sourceLabel: sourceLabel)
        }
        return try builder.finish(format: format, metadata: fields,
                                  dataAlignment: format == .deepseekDSpark ? Int(Layout.pageBytes) : 8)
    }

    // MARK: - Convert

    /// Writes the planned file to `outputPath`, which must not exist yet.
    /// `progress` gets the source bytes consumed so far.
    public static func convert(plan: MTPHeadConversionPlan,
                               reader: some MTPHeadSourceReader,
                               outputPath: String,
                               progress: (UInt64) -> Void = { _ in }) throws {
        let fd = open(outputPath, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o644)
        guard fd >= 0 else { throw RepackError.fileOpenFailed(path: outputPath, errno: errno) }
        defer { close(fd) }
        do {
            try Posix.ftruncate(fd, path: outputPath, size: plan.fileSize)
            try plan.header.withUnsafeBytes { raw in
                try Posix.pwriteAll(fd: fd, path: outputPath, buf: raw.baseAddress!,
                                    count: raw.count, offset: 0)
            }
            var writer = JobWriter(fd: fd, path: outputPath, plan: plan, reader: reader)
            var consumed: UInt64 = 0
            for job in plan.jobs {
                try Task.checkCancellation()
                try writer.run(job)
                consumed += job.sourceBytes
                progress(consumed)
            }
            try Posix.fsync(fd, path: outputPath)
        } catch {
            _ = unlink(outputPath)
            throw error
        }
    }

    // MARK: - Helpers shared with the planner

    static func codePointLess(_ a: String, _ b: String) -> Bool {
        a.unicodeScalars.lexicographicallyPrecedes(b.unicodeScalars) { $0.value < $1.value }
    }
}

/// The output file, laid out, and how to fill it.
public struct MTPHeadConversionPlan: Sendable {
    public struct Output: Sendable, Equatable {
        public let name: String
        public let dtype: String
        public let shape: [Int]
        public let offset: UInt64
        public let byteCount: UInt64
    }

    public let format: TUFFMTPHeadFormat
    /// Length prefix, JSON header and padding.
    public let header: Data
    public let outputs: [Output]
    let jobs: [MTPConversionJob]
    /// Upstream bytes the conversion reads, merged where they touch.
    public let sourceRanges: [MTPSourceRange]

    public var fileSize: UInt64 {
        UInt64(header.count) + (outputs.last.map { $0.offset + $0.byteCount - UInt64(header.count) } ?? 0)
    }

    public var sourceBytes: UInt64 { sourceRanges.reduce(0) { $0 + $1.length } }
}

enum MTPScaleType: Sendable { case f16, bf16 }

struct MTPQuantMode: Sendable, Equatable {
    let bits: Int
    let group: Int
    let scaleType: MTPScaleType
    var levels: Int { (1 << bits) - 1 }
    var perWord: Int { 32 / bits }
}

enum MTPConversionJob: Sendable {
    case quantize(MTPSourceTensor, MTPQuantMode, weight: Int, scales: Int, biases: Int)
    /// BF16 upstream, F32 out: the value, or the value plus one.
    case float32(MTPSourceTensor, plusOne: Bool, output: Int)
    case copyBF16(MTPSourceTensor, output: Int)
    case qwen4Experts(gateUp: MTPSourceTensor, down: MTPSourceTensor,
                      experts: Int, intermediate: Int, hidden: Int, mode: MTPQuantMode, output: Int)
    /// The bytes as they are.
    case copy(MTPSourceTensor, output: Int)
    /// BF16 upstream that holds MXFP8 values: E4M3 codes and one exponent per 32.
    case mxfp8(MTPSourceTensor, weight: Int, scales: Int)
    /// One expert after another, each the slices of `parts` in order, then
    /// zeros up to the output's row width.
    case packedExperts([MTPSourceTensor], output: Int)

    var sourceBytes: UInt64 {
        switch self {
        case .quantize(let s, _, _, _, _), .float32(let s, _, _), .copyBF16(let s, _), .copy(let s, _),
             .mxfp8(let s, _, _): s.byteCount
        case .packedExperts(let parts, _): parts.reduce(0) { $0 + $1.byteCount }
        case .qwen4Experts(let a, let b, _, _, _, _, _): a.byteCount + b.byteCount
        }
    }
}

// MARK: - Planner

private struct PlanBuilder {
    struct PendingOutput { let name: String; let dtype: String; let shape: [Int]; let byteCount: UInt64 }

    let metadata: MTPHeadSourceMetadata
    var outputs: [PendingOutput] = []
    var jobs: [MTPConversionJob] = []
    var sources: [MTPSourceTensor] = []

    init(metadata: MTPHeadSourceMetadata) { self.metadata = metadata }

    func config() throws -> [String: Any] {
        guard let root = try JSONSerialization.jsonObject(with: metadata.config) as? [String: Any] else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "not an object")
        }
        return root
    }

    func tensor(_ name: String) throws -> MTPSourceTensor {
        guard let tensor = metadata.tensors[name] else { throw RepackError.missingTensor(name: name) }
        guard tensor.dtype == "BF16" else {
            throw RepackError.dtypeMismatch(name: name, detail: "\(tensor.dtype), expected BF16")
        }
        guard tensor.byteCount == UInt64(tensor.elementCount) * 2 else {
            throw RepackError.shapeMismatch(name: name, detail: "byte count does not match shape")
        }
        return tensor
    }

    mutating func add(_ name: String, _ dtype: String, _ shape: [Int], elementBytes: Int) -> Int {
        outputs.append(PendingOutput(name: name, dtype: dtype, shape: shape,
                                     byteCount: UInt64(shape.reduce(1, *) * elementBytes)))
        return outputs.count - 1
    }

    /// `stem.weight` (packed U32), `stem.scales` and `stem.biases`.
    mutating func linear(_ source: MTPSourceTensor, stem: String, mode: MTPQuantMode) throws {
        guard source.shape.count == 2, source.shape[1] <= Self.maximumRowWidth,
              source.shape[1] % mode.group == 0,
              source.shape[1] % mode.perWord == 0 else {
            throw RepackError.shapeMismatch(name: source.name,
                detail: "\(source.shape) cannot be quantized in groups of \(mode.group)")
        }
        let rows = source.shape[0], cols = source.shape[1]
        let scaleType = mode.scaleType == .f16 ? "F16" : "BF16"
        let weight = add(stem + ".weight", "U32", [rows, cols / mode.perWord], elementBytes: 4)
        let scales = add(stem + ".scales", scaleType, [rows, cols / mode.group], elementBytes: 2)
        let biases = add(stem + ".biases", scaleType, [rows, cols / mode.group], elementBytes: 2)
        jobs.append(.quantize(source, mode, weight: weight, scales: scales, biases: biases))
        sources.append(source)
    }

    /// Widest row a quantized projection may have, and most elements a
    /// vector (a norm or a bias) may have. Real heads stay far below both,
    /// and the converter reads such tensors whole.
    static let maximumRowWidth = 1 << 16
    static let maximumVectorElements = 1 << 22

    static func requireVector(_ source: MTPSourceTensor) throws {
        guard source.shape.count == 1, source.elementCount <= maximumVectorElements else {
            throw RepackError.shapeMismatch(name: source.name, detail: "\(source.shape) is not a small vector")
        }
    }

    mutating func float32(_ source: MTPSourceTensor, name: String, plusOne: Bool) throws {
        try Self.requireVector(source)
        let output = add(name, "F32", source.shape, elementBytes: 4)
        jobs.append(.float32(source, plusOne: plusOne, output: output))
        sources.append(source)
    }

    // convert_gemma_drafter.py
    mutating func gemma(sourceLabel: String) throws -> [(String, String)] {
        let config = try config()
        guard let text = config["text_config"] as? [String: Any] else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "no text_config")
        }
        let modelType = config["model_type"] as? String
        guard modelType == "gemma4_assistant" || modelType == "gemma4_unified_assistant" else {
            throw RepackError.configJsonInvalid(path: "config.json",
                detail: "model_type \(modelType ?? "missing") is not a Gemma 4 assistant")
        }
        guard let layers = (text["num_hidden_layers"] as? NSNumber)?.intValue, layers > 0 else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "no num_hidden_layers")
        }
        let mode = MTPQuantMode(bits: 4, group: 32, scaleType: .f16)
        try linear(tensor("pre_projection.weight"), stem: "pre_projection", mode: mode)
        try linear(tensor("post_projection.weight"), stem: "post_projection", mode: mode)
        try linear(tensor("model.embed_tokens.weight"), stem: "embed_tokens", mode: mode)
        try float32(try tensor("model.norm.weight"), name: "norm.weight", plusOne: false)
        for i in 0..<layers {
            let s = "model.layers.\(i).", d = "layers.\(i)."
            for name in ["self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
                try linear(tensor(s + name + ".weight"), stem: d + name.split(separator: ".")[1], mode: mode)
            }
            for name in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                         "post_feedforward_layernorm", "self_attn.q_norm", "layer_scalar"] {
                let source = try tensor(s + name + (name == "layer_scalar" ? "" : ".weight"))
                try float32(source, name: d + String(name.split(separator: ".").last!) + ".weight", plusOne: false)
            }
        }
        func value(_ key: String, in object: [String: Any]) throws -> String {
            guard let raw = object[key] else {
                throw RepackError.configJsonInvalid(path: "config.json", detail: "no \(key)")
            }
            return try PythonRepr.str(raw)
        }
        guard let layerTypes = text["layer_types"] as? [String] else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "no layer_types")
        }
        return [
            ("format", "mlx"), ("group_size", "32"), ("bits", "4"), ("source", sourceLabel),
            ("architecture", "gemma4_assistant"),
            ("backbone_hidden_size", try value("backbone_hidden_size", in: config)),
            ("hidden_size", try value("hidden_size", in: text)),
            ("intermediate_size", try value("intermediate_size", in: text)),
            ("num_attention_heads", try value("num_attention_heads", in: text)),
            ("head_dim", try value("head_dim", in: text)),
            ("global_head_dim", try value("global_head_dim", in: text)),
            ("layer_types", layerTypes.joined(separator: ",")),
            ("rms_norm_eps", try value("rms_norm_eps", in: text)),
            ("vocab_size", try value("vocab_size", in: text)),
        ]
    }

    // convert_mtp_head.py, at its default group of 32.
    mutating func qwen35(sourceLabel: String) throws -> [(String, String)] {
        let names: [(String, String)] = [
            ("mtp.fc", "nextn.eh_proj"),
            ("mtp.pre_fc_norm_embedding", "nextn.enorm"),
            ("mtp.pre_fc_norm_hidden", "nextn.hnorm"),
            ("mtp.norm", "nextn.shared_head_norm"),
            ("mtp.layers.0.input_layernorm", "attn_norm"),
            ("mtp.layers.0.post_attention_layernorm", "post_attention_norm"),
            ("mtp.layers.0.self_attn.q_proj", "attn_q"),
            ("mtp.layers.0.self_attn.k_proj", "attn_k"),
            ("mtp.layers.0.self_attn.v_proj", "attn_v"),
            ("mtp.layers.0.self_attn.o_proj", "attn_output"),
            ("mtp.layers.0.self_attn.q_norm", "attn_q_norm"),
            ("mtp.layers.0.self_attn.k_norm", "attn_k_norm"),
            ("mtp.layers.0.mlp.gate_proj", "ffn_gate"),
            ("mtp.layers.0.mlp.up_proj", "ffn_up"),
            ("mtp.layers.0.mlp.down_proj", "ffn_down"),
        ]
        let mode = MTPQuantMode(bits: 4, group: 32, scaleType: .f16)
        for (src, dst) in names {
            let source = try tensor(src + ".weight")
            if source.shape.count == 2 {
                try linear(source, stem: dst, mode: mode)
            } else {
                // Hugging Face stores Qwen 3.5 norms centred at zero; TUFF reads the multiplier.
                try float32(source, name: dst + ".weight", plusOne: true)
            }
        }
        guard metadata.tensors.count == 15 else {
            throw RepackError.configurationInvalid(
                detail: "expected 15 mtp.* tensors, found \(metadata.tensors.count)")
        }
        return [("format", "mlx"), ("group_size", "32"), ("bits", "4"), ("source", sourceLabel)]
    }

    // convert_qwen4_mtp.py
    mutating func qwen4(sourceLabel: String) throws -> [(String, String)] {
        guard let config = try config()["text_config"] as? [String: Any] else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "no text_config")
        }
        func int(_ key: String) throws -> Int {
            guard let value = (config[key] as? NSNumber)?.intValue, (1...(1 << 16)).contains(value) else {
                throw RepackError.configJsonInvalid(path: "config.json", detail: "no valid \(key)")
            }
            return value
        }
        func str(_ key: String) throws -> String {
            guard let value = config[key] else {
                throw RepackError.configJsonInvalid(path: "config.json", detail: "no \(key)")
            }
            return try PythonRepr.str(value)
        }
        let hidden = try int("hidden_size"), inter = try int("moe_intermediate_size")
        let experts = try int("num_experts")
        guard (config["mtp_num_hidden_layers"] as? NSNumber)?.intValue ?? 1 == 1 else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "mtp_num_hidden_layers is not 1")
        }
        let four = MTPQuantMode(bits: 4, group: 64, scaleType: .bf16)
        let eight = MTPQuantMode(bits: 8, group: 64, scaleType: .bf16)
        let upName = "mtp.layers.0.mlp.experts.gate_up_proj"
        let downName = "mtp.layers.0.mlp.experts.down_proj"
        var handled = Set<String>()
        for name in metadata.indexedNames {
            guard let meta = metadata.tensors[name] else { throw RepackError.missingTensor(name: name) }
            if !name.contains(".experts."), meta.shape.count == 1 {
                let source = try tensor(name)
                try Self.requireVector(source)
                let output = add(name, "BF16", source.shape, elementBytes: 2)
                jobs.append(.copyBF16(source, output: output))
                sources.append(source)
            } else if name.hasSuffix(".mlp.gate.weight") || name.hasSuffix(".shared_expert_gate.weight") {
                try linear(tensor(name), stem: Self.stem(name), mode: eight)
            } else if name.contains(".experts.") {
                continue
            } else {
                try linear(tensor(name), stem: Self.stem(name), mode: four)
            }
            handled.insert(name)
        }
        handled.formUnion([upName, downName])
        guard handled == Set(metadata.indexedNames) else {
            throw RepackError.configurationInvalid(
                detail: "unhandled mtp tensors: \(Set(metadata.indexedNames).subtracting(handled).sorted())")
        }
        let up = try tensor(upName), down = try tensor(downName)
        guard up.shape == [experts, 2 * inter, hidden], down.shape == [experts, hidden, inter],
              hidden % 64 == 0, inter % 64 == 0,
              4 * inter * hidden <= 256 * 1024 * 1024 else {
            throw RepackError.shapeMismatch(name: upName, detail: "\(up.shape) and \(down.shape)")
        }
        // Gate, up and down, each packed, then its scales and biases.
        let stride = 2 * (inter * hidden / 2 + 2 * inter * (hidden / 64) * 2)
            + (hidden * inter / 2 + 2 * hidden * (inter / 64) * 2)
        let output = add("mtp.layers.0.mlp.experts.packed", "U8", [experts, stride], elementBytes: 1)
        jobs.append(.qwen4Experts(gateUp: up, down: down, experts: experts, intermediate: inter,
                                   hidden: hidden, mode: four, output: output))
        sources.append(contentsOf: [up, down])

        guard let mtp = config["mtp"] as? [String: Any], let theta = mtp["rope_theta"] else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "no mtp.rope_theta")
        }
        let partial: Any = config["partial_rotary_factor"]
            ?? (config["rope_parameters"] as? [String: Any])?["partial_rotary_factor"]
            ?? 0.25
        return [
            ("format", "tuff-qwen4-mtp"), ("source", sourceLabel),
            ("architecture", "qwen4_mtp"), ("group_size", "64"),
            ("hidden_size", String(hidden)), ("moe_intermediate_size", String(inter)),
            ("num_experts", String(experts)),
            ("num_experts_per_tok", try str("num_experts_per_tok")),
            ("hc_count", try str("hc_count")), ("hc_lowrank", try str("hc_lowrank")),
            ("num_attention_heads", try str("num_attention_heads")),
            ("num_key_value_heads", try str("num_key_value_heads")),
            ("head_dim", try str("head_dim")),
            ("rope_theta", try PythonRepr.str(theta)),
            ("partial_rotary_factor", try PythonRepr.str(partial)),
            ("rms_norm_eps", try str("rms_norm_eps")),
            ("vocab_size", try str("vocab_size")),
            ("expert_stride", String(stride)),
        ]
    }

    /// DSpark, DeepSeek V4.1's drafter: three layers of the model's own kind
    /// with 128 experts each, in the model's own formats.
    ///
    /// Experts come first, one page-aligned blob each and laid out like the
    /// model's, so they can be read past the file cache. Then every layer's
    /// other tensors, together, so a layer can be read in one go. The BF16
    /// output projection holds MXFP8 values and is stored as that, as in the
    /// model. The routing bias for images is left out: drafts are text.
    mutating func deepseek(sourceLabel: String) throws -> [(String, String)] {
        let root = try config()
        guard root["model_type"] as? String == "deepseek_v41", let config = root["text_config"] as? [String: Any] else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "not a DeepSeek V4.1 configuration")
        }
        func int(_ key: String) throws -> Int {
            guard let value = (config[key] as? NSNumber)?.intValue, (1...(1 << 20)).contains(value) else {
                throw RepackError.configJsonInvalid(path: "config.json", detail: "no valid \(key)")
            }
            return value
        }
        let layers = try int("num_nextn_predict_layers"), hidden = try int("hidden_size")
        let intermediate = try int("moe_intermediate_size"), experts = try int("dspark_n_routed_experts")
        let vocab = try int("vocab_size"), rank = try int("dspark_markov_rank")
        guard let targets = config["dspark_target_layer_ids"] as? [Int], !targets.isEmpty else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "no dspark_target_layer_ids")
        }
        let prefix = "language_model."
        var handled: Set<String> = []
        func source(_ name: String, _ dtype: String, _ shape: [Int]?, elementBytes: Int) throws -> MTPSourceTensor {
            guard let tensor = metadata.tensors[name] else { throw RepackError.missingTensor(name: name) }
            guard tensor.dtype == dtype else {
                throw RepackError.dtypeMismatch(name: name, detail: "\(tensor.dtype), expected \(dtype)")
            }
            guard shape == nil || tensor.shape == shape,
                  tensor.byteCount == UInt64(tensor.elementCount * elementBytes) else {
                throw RepackError.shapeMismatch(name: name, detail: "\(tensor.shape)")
            }
            handled.insert(name)
            return tensor
        }

        var stride = 0
        for layer in 0..<layers {
            let stem = "\(prefix)mtp.\(layer).ffn.experts."
            var parts: [MTPSourceTensor] = []
            // Gate, up and down.
            for (leaf, rows, columns) in [("w1", intermediate, hidden), ("w3", intermediate, hidden),
                                          ("w2", hidden, intermediate)] {
                guard columns % 32 == 0 else {
                    throw RepackError.shapeMismatch(name: stem + leaf, detail: "\(columns) columns")
                }
                parts.append(try source(stem + leaf + ".weight", "U32", [experts, rows, columns / 8], elementBytes: 4))
                parts.append(try source(stem + leaf + ".scales", "U8", [experts, rows, columns / 32], elementBytes: 1))
            }
            let page = Int(Layout.pageBytes)
            stride = (parts.reduce(0) { $0 + Int($1.byteCount) / experts } + page - 1) / page * page
            let output = add("experts.\(layer)", "U8", [experts, stride], elementBytes: 1)
            jobs.append(.packedExperts(parts, output: output))
            sources += parts
        }
        for name in metadata.indexedNames where !handled.contains(name) {
            guard let tensor = metadata.tensors[name] else { throw RepackError.missingTensor(name: name) }
            if name.hasSuffix(".ffn.gate.bias_vl") {
                handled.insert(name)
                continue
            }
            var target = String(name.dropFirst(prefix.count))
            // Read a row at a time, so it stays out of its layer.
            if target == "mtp.\(layers - 1).markov_head.embed.weight" { target = "markov.embed.weight" }
            if name.hasSuffix(".attn.wo_a.weight") {
                let weight = try source(name, "BF16", nil, elementBytes: 2)
                guard weight.shape.count == 2, weight.shape[1] % 32 == 0,
                      weight.shape[1] <= Self.maximumRowWidth else {
                    throw RepackError.shapeMismatch(name: name, detail: "\(weight.shape)")
                }
                let codes = add(target, "U32", [weight.shape[0], weight.shape[1] / 4], elementBytes: 4)
                let scales = add(Self.stem(target) + ".scales", "U8", [weight.shape[0], weight.shape[1] / 32],
                                 elementBytes: 1)
                jobs.append(.mxfp8(weight, weight: codes, scales: scales))
                sources.append(weight)
                continue
            }
            guard let bytes = ["U32": 4, "F32": 4, "BF16": 2, "U8": 1][tensor.dtype] else {
                throw RepackError.dtypeMismatch(name: name, detail: tensor.dtype)
            }
            let copied = try source(name, tensor.dtype, nil, elementBytes: bytes)
            jobs.append(.copy(copied, output: add(target, copied.dtype, copied.shape, elementBytes: bytes)))
            sources.append(copied)
        }
        guard outputs.contains(where: { $0.name == "markov.embed.weight" && $0.shape == [vocab, rank] }) else {
            throw RepackError.missingTensor(name: "\(prefix)mtp.\(layers - 1).markov_head.embed.weight")
        }
        return [
            ("format", "tuff-deepseek-dspark"), ("source", sourceLabel),
            ("architecture", "deepseek_dspark"),
            ("num_layers", String(layers)), ("hidden_size", String(hidden)),
            ("moe_intermediate_size", String(intermediate)), ("num_experts", String(experts)),
            ("num_experts_per_tok", String(try int("dspark_num_experts_per_tok"))),
            ("block_size", String(try int("dspark_block_size"))),
            ("noise_token_id", String(try int("dspark_noise_token_id"))),
            ("target_layer_ids", targets.map(String.init).joined(separator: ",")),
            ("markov_rank", String(rank)), ("vocab_size", String(vocab)), ("expert_stride", String(stride)),
        ]
    }

    static func stem(_ name: String) -> String {
        name.hasSuffix(".weight") ? String(name.dropLast(".weight".count)) : name
    }

    /// Tensor data starts at a multiple of `dataAlignment`.
    func finish(format: TUFFMTPHeadFormat, metadata fields: [(String, String)],
                dataAlignment: Int) throws -> MTPHeadConversionPlan {
        guard Set(outputs.map(\.name)).count == outputs.count else {
            throw RepackError.configurationInvalid(detail: "duplicate output tensor names")
        }
        let order = outputs.indices.sorted { MTPHeadConverter.codePointLess(outputs[$0].name, outputs[$1].name) }
        var json = "{\"__metadata__\": {"
        json += fields.map { PythonRepr.json($0.0) + ": " + PythonRepr.json($0.1) }.joined(separator: ", ")
        json += "}"
        var relative: [UInt64] = Array(repeating: 0, count: outputs.count)
        var offset: UInt64 = 0
        for index in order {
            let output = outputs[index]
            relative[index] = offset
            json += ", " + PythonRepr.json(output.name) + ": {\"dtype\": \"" + output.dtype
                + "\", \"shape\": [" + output.shape.map(String.init).joined(separator: ", ")
                + "], \"data_offsets\": [\(offset), \(offset + output.byteCount)]}"
            offset += output.byteCount
        }
        json += "}"
        var headerJSON = Data(json.utf8)
        headerJSON.append(contentsOf: Array(repeating: UInt8(ascii: " "), count: (dataAlignment - (8 + headerJSON.count) % dataAlignment) % dataAlignment))
        var header = Data()
        withUnsafeBytes(of: UInt64(headerJSON.count).littleEndian) { header.append(contentsOf: $0) }
        header.append(headerJSON)
        let base = UInt64(header.count)
        let laidOut = order.map { index in
            MTPHeadConversionPlan.Output(name: outputs[index].name, dtype: outputs[index].dtype,
                                         shape: outputs[index].shape, offset: base + relative[index],
                                         byteCount: outputs[index].byteCount)
        }
        // Jobs name outputs by their planning index; map them to file order.
        var position: [Int] = Array(repeating: 0, count: outputs.count)
        for (sorted, index) in order.enumerated() { position[index] = sorted }
        let mapped: [MTPConversionJob] = jobs.map { job in
            switch job {
            case .quantize(let s, let m, let w, let sc, let b):
                .quantize(s, m, weight: position[w], scales: position[sc], biases: position[b])
            case .float32(let s, let plusOne, let o): .float32(s, plusOne: plusOne, output: position[o])
            case .copyBF16(let s, let o): .copyBF16(s, output: position[o])
            case .qwen4Experts(let up, let down, let e, let i, let h, let m, let o):
                .qwen4Experts(gateUp: up, down: down, experts: e, intermediate: i, hidden: h,
                              mode: m, output: position[o])
            case .copy(let s, let o): .copy(s, output: position[o])
            case .mxfp8(let s, let w, let sc): .mxfp8(s, weight: position[w], scales: position[sc])
            case .packedExperts(let parts, let o): .packedExperts(parts, output: position[o])
            }
        }
        return MTPHeadConversionPlan(format: format, header: header, outputs: laidOut, jobs: mapped,
                                     sourceRanges: Self.merge(sources))
    }

    /// Byte ranges per file, merged where tensors touch or overlap.
    static func merge(_ tensors: [MTPSourceTensor]) -> [MTPSourceRange] {
        var result: [MTPSourceRange] = []
        let byFile = Dictionary(grouping: tensors.filter { $0.byteCount > 0 }, by: \.file)
        for file in byFile.keys.sorted() {
            var current: (UInt64, UInt64)?
            for tensor in byFile[file]!.sorted(by: { $0.start < $1.start }) {
                let end = tensor.start + tensor.byteCount
                if let (start, currentEnd) = current, tensor.start <= currentEnd {
                    current = (start, max(currentEnd, end))
                } else {
                    if let (start, currentEnd) = current {
                        result.append(MTPSourceRange(file: file, offset: start, length: currentEnd - start))
                    }
                    current = (tensor.start, end)
                }
            }
            if let (start, end) = current {
                result.append(MTPSourceRange(file: file, offset: start, length: end - start))
            }
        }
        return result
    }
}

// MARK: - Writing

private struct JobWriter<Reader: MTPHeadSourceReader> {
    let fd: Int32
    let path: String
    let plan: MTPHeadConversionPlan
    let reader: Reader
    /// Upper bound on one read of source rows.
    static var blockBytes: Int { 16 * 1024 * 1024 }

    mutating func run(_ job: MTPConversionJob) throws {
        switch job {
        case .quantize(let source, let mode, let weight, let scales, let biases):
            let rows = source.shape[0], cols = source.shape[1]
            let rowsPerBlock = max(1, Self.blockBytes / (cols * 2))
            let packedPerRow = cols / mode.perWord, groupsPerRow = cols / mode.group
            var row = 0
            while row < rows {
                try Task.checkCancellation()
                let count = min(rowsPerBlock, rows - row)
                let input = try readBytes(source, offset: UInt64(row * cols * 2), count: count * cols * 2)
                defer { input.deallocate() }
                var packed = [UInt32](repeating: 0, count: count * packedPerRow)
                var scaleBits = [UInt16](repeating: 0, count: count * groupsPerRow)
                var biasBits = [UInt16](repeating: 0, count: count * groupsPerRow)
                MTPQuantizer.quantize(input.baseAddress!, rows: count, cols: cols, mode: mode,
                                      packed: &packed, scales: &scaleBits, biases: &biasBits)
                try write(packed, output: weight, at: UInt64(row * packedPerRow * 4))
                try write(scaleBits, output: scales, at: UInt64(row * groupsPerRow * 2))
                try write(biasBits, output: biases, at: UInt64(row * groupsPerRow * 2))
                row += count
            }
        case .float32(let source, let plusOne, let output):
            let input = try readBytes(source, offset: 0, count: Int(source.byteCount))
            defer { input.deallocate() }
            var values = [Float](repeating: 0, count: source.elementCount)
            for i in 0..<values.count {
                let value = MTPQuantizer.bf16(input.baseAddress!, i)
                values[i] = plusOne ? value + 1.0 : value
            }
            try write(values, output: output, at: 0)
        case .copyBF16(let source, let output):
            let input = try readBytes(source, offset: 0, count: Int(source.byteCount))
            defer { input.deallocate() }
            try Posix.pwriteAll(fd: fd, path: path, buf: input.baseAddress!, count: input.count,
                                offset: plan.outputs[output].offset)
        case .qwen4Experts(let up, let down, let experts, let inter, let hidden, let mode, let output):
            let stride = Int(plan.outputs[output].byteCount) / experts
            var buffer = [UInt8](repeating: 0, count: stride)
            for e in 0..<experts {
                try Task.checkCancellation()
                let upBytes = 2 * inter * hidden * 2, downBytes = hidden * inter * 2
                let gateUp = try readBytes(up, offset: UInt64(e * upBytes), count: upBytes)
                defer { gateUp.deallocate() }
                let downSlice = try readBytes(down, offset: UInt64(e * downBytes), count: downBytes)
                defer { downSlice.deallocate() }
                var cursor = 0
                let parts: [(UnsafeRawPointer, Int, Int)] = [
                    (UnsafeRawPointer(gateUp.baseAddress!), inter, hidden),
                    (UnsafeRawPointer(gateUp.baseAddress! + inter * hidden * 2), inter, hidden),
                    (UnsafeRawPointer(downSlice.baseAddress!), hidden, inter),
                ]
                for (pointer, rows, cols) in parts {
                    var packed = [UInt32](repeating: 0, count: rows * cols / mode.perWord)
                    var scaleBits = [UInt16](repeating: 0, count: rows * cols / mode.group)
                    var biasBits = [UInt16](repeating: 0, count: rows * cols / mode.group)
                    MTPQuantizer.quantize(pointer, rows: rows, cols: cols, mode: mode,
                                          packed: &packed, scales: &scaleBits, biases: &biasBits)
                    buffer.withUnsafeMutableBytes { out in
                        for array in [packed.withUnsafeBytes { Array($0) },
                                      scaleBits.withUnsafeBytes { Array($0) },
                                      biasBits.withUnsafeBytes { Array($0) }] {
                            out.baseAddress!.advanced(by: cursor).copyMemory(from: array, byteCount: array.count)
                            cursor += array.count
                        }
                    }
                }
                guard cursor == stride else {
                    throw RepackError.shapeMismatch(name: up.name, detail: "expert stride \(cursor) != \(stride)")
                }
                try write(buffer, output: output, at: UInt64(e * stride))
            }
        case .copy(let source, let output):
            for offset in stride(from: 0, to: Int(source.byteCount), by: Self.blockBytes) {
                try Task.checkCancellation()
                let count = min(Self.blockBytes, Int(source.byteCount) - offset)
                let input = try readBytes(source, offset: UInt64(offset), count: count)
                defer { input.deallocate() }
                try Posix.pwriteAll(fd: fd, path: path, buf: input.baseAddress!, count: count,
                                    offset: plan.outputs[output].offset + UInt64(offset))
            }
        case .mxfp8(let source, let weight, let scales):
            for (transform, output) in [(RangeCopyTransform.bf16MXFP8Weights, weight),
                                        (.bf16MXFP8Scales, scales)] {
                var written: UInt64 = 0
                for offset in stride(from: 0, to: Int(source.byteCount), by: Self.blockBytes) {
                    try Task.checkCancellation()
                    let input = try readBytes(source, offset: UInt64(offset),
                                             count: min(Self.blockBytes, Int(source.byteCount) - offset))
                    defer { input.deallocate() }
                    let count = try WriterCore.convertInPlace(input.baseAddress!, byteCount: input.count,
                                                              transform: transform)
                    try Posix.pwriteAll(fd: fd, path: path, buf: input.baseAddress!, count: count,
                                        offset: plan.outputs[output].offset + written)
                    written += UInt64(count)
                }
            }
        case .packedExperts(let parts, let output):
            // The file was made at its full size, so the padding is zeros already.
            let experts = plan.outputs[output].shape[0], width = plan.outputs[output].shape[1]
            let blob = UnsafeMutableRawPointer.allocate(byteCount: width, alignment: 16)
            defer { blob.deallocate() }
            for expert in 0..<experts {
                try Task.checkCancellation()
                var cursor = 0
                for part in parts {
                    let bytes = Int(part.byteCount) / experts
                    try reader.read(file: part.file, offset: part.start + UInt64(expert * bytes), count: bytes,
                                    into: blob + cursor)
                    cursor += bytes
                }
                try Posix.pwriteAll(fd: fd, path: path, buf: blob, count: cursor,
                                    offset: plan.outputs[output].offset + UInt64(expert * width))
            }
        }
    }

    func readBytes(_ tensor: MTPSourceTensor, offset: UInt64, count: Int) throws -> UnsafeMutableRawBufferPointer {
        let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: max(count, 1), alignment: 16)
        do {
            if count > 0 {
                try reader.read(file: tensor.file, offset: tensor.start + offset, count: count,
                                into: buffer.baseAddress!)
            }
        } catch {
            buffer.deallocate()
            throw error
        }
        return UnsafeMutableRawBufferPointer(start: buffer.baseAddress, count: count)
    }

    func write<T>(_ values: [T], output: Int, at offset: UInt64) throws {
        try values.withUnsafeBytes { raw in
            guard raw.count > 0 else { return }
            try Posix.pwriteAll(fd: fd, path: path, buf: raw.baseAddress!, count: raw.count,
                                offset: plan.outputs[output].offset + offset)
        }
    }
}

/// MLX affine quantization as the scripts compute it.
enum MTPQuantizer {
    @inline(__always)
    static func bf16(_ base: UnsafeRawPointer, _ index: Int) -> Float {
        let bytes = base.advanced(by: index * 2)
        let bits = UInt32(bytes.load(as: UInt8.self)) | UInt32(bytes.load(fromByteOffset: 1, as: UInt8.self)) << 8
        return Float(bitPattern: bits << 16)
    }

    /// numpy's float32 to BF16, round to nearest even, on the bits.
    @inline(__always)
    static func bf16Bits(_ value: Float) -> UInt16 {
        let u = value.bitPattern
        return UInt16(truncatingIfNeeded: (u &+ 0x7FFF &+ ((u >> 16) & 1)) >> 16)
    }

    /// Quantizes `rows` rows of BF16 values. numpy's arm64 min and max order
    /// -0 below +0, so they are compared the same way here.
    static func quantize(_ source: UnsafeRawPointer, rows: Int, cols: Int, mode: MTPQuantMode,
                         packed: inout [UInt32], scales: inout [UInt16], biases: inout [UInt16]) {
        let group = mode.group, groups = cols / group, per = mode.perWord, bits = mode.bits
        let levels = Float(mode.levels)
        var codes = [UInt32](repeating: 0, count: cols)
        var values = [Float](repeating: 0, count: group)
        packed.withUnsafeMutableBufferPointer { packedOut in
        scales.withUnsafeMutableBufferPointer { scalesOut in
        biases.withUnsafeMutableBufferPointer { biasesOut in
        codes.withUnsafeMutableBufferPointer { code in
        values.withUnsafeMutableBufferPointer { v in
            for r in 0..<rows {
                for g in 0..<groups {
                    let base = r * cols + g * group
                    var lo = bf16(source, base), hi = lo
                    v[0] = lo
                    for k in 1..<group {
                        let x = bf16(source, base + k)
                        v[k] = x
                        if x < lo || (x == lo && x.sign == .minus) { lo = x }
                        if x > hi || (x == hi && x.sign == .plus) { hi = x }
                    }
                    let scale = (hi - lo) / levels
                    var scaleValue: Float, biasValue: Float
                    var scaleStored: UInt16, biasStored: UInt16
                    switch mode.scaleType {
                    case .f16:
                        let s16 = Float16(scale)
                        scaleValue = Float(s16)
                        scaleStored = s16.bitPattern
                        if scaleValue == 0 { scaleValue = 1; scaleStored = Float16(1).bitPattern }
                        let b16 = Float16(lo)
                        biasValue = Float(b16)
                        biasStored = b16.bitPattern
                    case .bf16:
                        scaleStored = bf16Bits(scale)
                        scaleValue = Float(bitPattern: UInt32(scaleStored) << 16)
                        if scaleValue == 0 { scaleValue = 1; scaleStored = bf16Bits(1) }
                        biasStored = bf16Bits(lo)
                        biasValue = Float(bitPattern: UInt32(biasStored) << 16)
                    }
                    scalesOut[r * groups + g] = scaleStored
                    biasesOut[r * groups + g] = biasStored
                    for k in 0..<group {
                        let q = ((v[k] - biasValue) / scaleValue).rounded(.toNearestOrEven)
                        code[g * group + k] = q > 0 ? UInt32(min(q, levels)) : 0
                    }
                }
                let words = cols / per
                for j in 0..<words {
                    var word: UInt32 = 0
                    for i in 0..<per { word |= code[j * per + i] << UInt32(bits * i) }
                    packedOut[r * words + j] = word
                }
            }
        }}}}}
    }
}

/// Python's `str()` for JSON values, and `json.dumps` for strings.
enum PythonRepr {
    static func str(_ value: Any) throws -> String {
        if let string = value as? String { return string }
        guard let number = value as? NSNumber else {
            throw RepackError.configJsonInvalid(path: "config.json", detail: "unexpected value \(value)")
        }
        if CFGetTypeID(number) == CFBooleanGetTypeID() { return number.boolValue ? "True" : "False" }
        guard CFNumberIsFloatType(number) else { return number.stringValue }
        return float(number.doubleValue)
    }

    /// `repr(float)`: the shortest round-trip digits, in exponent form below
    /// 1e-4 and from 1e16 up, with at least two exponent digits.
    static func float(_ value: Double) -> String {
        if value.isNaN { return "nan" }
        if value.isInfinite { return value < 0 ? "-inf" : "inf" }
        if value == 0 { return value.sign == .minus ? "-0.0" : "0.0" }
        // Swift's description holds the same shortest digits; take them apart.
        var text = Swift.abs(value).description
        var exponent = 0
        if let e = text.firstIndex(where: { $0 == "e" || $0 == "E" }) {
            exponent = Int(text[text.index(after: e)...])!
            text = String(text[..<e])
        }
        var digits = text.replacingOccurrences(of: ".", with: "")
        let point = (text.firstIndex(of: ".").map { text.distance(from: text.startIndex, to: $0) } ?? text.count)
        // Leading zeros move the point.
        var decimalExponent = point - 1 + exponent
        while digits.hasPrefix("0"), digits.count > 1 {
            digits.removeFirst()
            decimalExponent -= 1
        }
        while digits.hasSuffix("0"), digits.count > 1 { digits.removeLast() }
        let sign = value < 0 ? "-" : ""
        if decimalExponent < -4 || decimalExponent >= 16 {
            let mantissa = digits.count > 1
                ? String(digits.first!) + "." + digits.dropFirst()
                : digits
            let magnitude = Swift.abs(decimalExponent)
            return sign + mantissa + "e" + (decimalExponent < 0 ? "-" : "+")
                + (magnitude < 10 ? "0" : "") + String(magnitude)
        }
        if decimalExponent < 0 {
            return sign + "0." + String(repeating: "0", count: -decimalExponent - 1) + digits
        }
        let integerDigits = decimalExponent + 1
        if digits.count <= integerDigits {
            return sign + digits + String(repeating: "0", count: integerDigits - digits.count) + ".0"
        }
        let index = digits.index(digits.startIndex, offsetBy: integerDigits)
        return sign + digits[..<index] + "." + digits[index...]
    }

    /// `json.dumps(str)` with its default `ensure_ascii`.
    static func json(_ string: String) -> String {
        var out = "\""
        for scalar in string.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            default:
                if scalar.value < 0x20 || scalar.value > 0x7E {
                    for unit in String(scalar).utf16 { out += String(format: "\\u%04x", unit) }
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        return out + "\""
    }
}

/// Reads upstream files from a folder, as the scripts do with a local SOURCE.
public struct MTPFolderSourceReader: MTPHeadSourceReader, MTPHeadMetadataFetcher {
    public let directory: URL

    public init(directory: URL) { self.directory = directory }

    public func read(file: String, offset: UInt64, count: Int, into buffer: UnsafeMutableRawPointer) throws {
        let path = directory.appendingPathComponent(file).path
        let fd = try Posix.openRead(path)
        defer { close(fd) }
        try Posix.preadAll(fd: fd, path: path, buf: buffer, count: count, offset: offset)
    }

    public func file(_ name: String) async throws -> Data? {
        let path = directory.appendingPathComponent(name).path
        guard FileManager.default.fileExists(atPath: path) else { return nil }
        return try Posix.readBoundedData(path, maximumBytes: UInt64(MTPHeadConverter.maxConfigBytes))
    }

    public func range(_ name: String, offset: UInt64, count: Int) async throws -> Data {
        var data = Data(count: count)
        try data.withUnsafeMutableBytes { raw in
            try read(file: name, offset: offset, count: count, into: raw.baseAddress!)
        }
        return data
    }
}
