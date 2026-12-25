import Foundation
import Testing
import TUFFModelCatalog
@testable import TUFFRepackCore

/// The Swift converters against the Python scripts. Reference hashes come from
/// running Scripts/convert_gemma_drafter.py, convert_mtp_head.py and
/// convert_qwen4_mtp.py on the same synthetic repositories (MTPHeadFixtures),
/// with label `<repo>@<commit>`. The Qwen 4 script asserts the real model's
/// expert stride, so its reference was made with that one line removed.
@Suite struct MTPHeadConverterTests {
    static let gemmaSourceSHA = "5d188bb229b8618049eb53be81db73f2a2904f4beaf049ad3a311c289b4b3639"
    static let qwen35SourceSHA = "1575bfe247bf71f4fb820a83b74c829e077d19f9c2d4b5c9392532266fc7faeb"
    static let qwen4Shard1SHA = "7ac1373e74c71cc33dd8c8cf963b860bd6ff1277e03b6f7fb9dad10c1ff206b4"
    static let qwen4Shard2SHA = "4eb327b98d3862be062ea2d706a2272d0517702b44ebd71653e51e0de3f2156f"

    static let gemmaHeadSHA = "d38dc6f5f03dd833a892c12d7a3d2a6e33f6dfa2309908d7999519151653e0fc"
    static let qwen35HeadSHA = "01a97a189d93a996f884e5fed9eeb8d29eed39f38d73897b4b696c4da727d279"
    static let qwen4HeadSHA = "f754a3eb025d3849ed9c97cf524a90f3952f254d1d32b3fcbb0339a17194c0c3"

    static func sha(_ data: Data) throws -> String {
        let path = MTPHeadFixtures.temporaryDirectory("sha").path
        defer { try? FileManager.default.removeItem(atPath: path) }
        try data.write(to: URL(fileURLWithPath: path))
        return try Sha256Stream.hashFile(path: path, tileBytes: 1 << 16, noFollow: true)
    }

    /// Converts a fixture folder and returns the output's sha256.
    static func convert(_ files: [String: Data], format: TUFFMTPHeadFormat, repo: String) async throws
        -> (sha: String, plan: MTPHeadConversionPlan) {
        let directory = MTPHeadFixtures.temporaryDirectory("convert")
        defer { try? FileManager.default.removeItem(at: directory) }
        try MTPHeadFixtures.write(files, to: directory)
        let reader = MTPFolderSourceReader(directory: directory)
        let metadata = try await MTPHeadConverter.loadMetadata(format: format, fetcher: reader)
        let plan = try MTPHeadConverter.plan(format: format, metadata: metadata,
                                             sourceLabel: "\(repo)@\(MTPHeadFixtures.commit)")
        let output = directory.appendingPathComponent("head.safetensors").path
        var lastProgress: UInt64 = 0
        try MTPHeadConverter.convert(plan: plan, reader: reader, outputPath: output) { lastProgress = $0 }
        #expect(lastProgress == plan.jobs.reduce(0) { $0 + $1.sourceBytes })
        let size = try FileManager.default.attributesOfItem(atPath: output)[.size] as? UInt64
        #expect(size == plan.fileSize)
        return (try Sha256Stream.hashFile(path: output, tileBytes: 1 << 16, noFollow: true), plan)
    }

    @Test func fixturesMatchThePythonGenerator() throws {
        #expect(try Self.sha(MTPHeadFixtures.gemmaFiles()["model.safetensors"]!) == Self.gemmaSourceSHA)
        #expect(try Self.sha(MTPHeadFixtures.qwen35Files()["model.safetensors"]!) == Self.qwen35SourceSHA)
        let qwen4 = try MTPHeadFixtures.qwen4Files()
        #expect(try Self.sha(qwen4[MTPHeadFixtures.qwen4Shard1]!) == Self.qwen4Shard1SHA)
        #expect(try Self.sha(qwen4[MTPHeadFixtures.qwen4Shard2]!) == Self.qwen4Shard2SHA)
    }

    @Test func gemmaDrafterMatchesScript() async throws {
        let result = try await Self.convert(MTPHeadFixtures.gemmaFiles(), format: .gemma4Drafter,
                                            repo: MTPHeadFixtures.gemmaRepo)
        #expect(result.sha == Self.gemmaHeadSHA)
        // The centroid table is not read.
        #expect(!result.plan.outputs.contains { $0.name.contains("centroids") })
        #expect(result.plan.sourceRanges.count == 2)
    }

    @Test func qwen35HeadMatchesScript() async throws {
        let files = MTPHeadFixtures.qwen35Files()
        let result = try await Self.convert(files, format: .qwen35MTP, repo: MTPHeadFixtures.qwen35Repo)
        #expect(result.sha == Self.qwen35HeadSHA)
        // Only mtp.* bytes are read: everything after the header but the
        // 4 x 32 BF16 embedding that comes first.
        let source = files["model.safetensors"]!
        let headerLength = source.prefix(8).enumerated().reduce(0) { $0 | Int($1.element) << (8 * $1.offset) }
        #expect(result.plan.sourceBytes == UInt64(source.count - 8 - headerLength - 4 * 32 * 2))
    }

    @Test func qwen4HeadMatchesScript() async throws {
        let result = try await Self.convert(try MTPHeadFixtures.qwen4Files(), format: .qwen4MTP,
                                            repo: MTPHeadFixtures.qwen4Repo)
        #expect(result.sha == Self.qwen4HeadSHA)
        #expect(Set(result.plan.sourceRanges.map(\.file))
            == [MTPHeadFixtures.qwen4Shard1, MTPHeadFixtures.qwen4Shard2])
        let packed = try #require(result.plan.outputs.first { $0.name == "mtp.layers.0.mlp.experts.packed" })
        #expect(packed.shape == [2, 2 * (64 * 64 / 2 + 2 * 64 * 1 * 2) + (64 * 64 / 2 + 2 * 64 * 1 * 2)])
        #expect(result.plan.outputs.first { $0.name == "mtp.layers.0.mlp.gate.weight" }?.shape == [2, 16])
    }

    private static func headTensors(_ file: Data) throws -> (start: Int, metadata: [String: String], tensors: [String: (shape: [Int], start: Int, bytes: Data)]) {
        let start = 8 + file.prefix(8).enumerated().reduce(0) { $0 | Int($1.element) << (8 * $1.offset) }
        let header = try #require(try JSONSerialization.jsonObject(with: file[8..<start]) as? [String: Any])
        var tensors: [String: (shape: [Int], start: Int, bytes: Data)] = [:]
        for (name, value) in header where name != "__metadata__" {
            let entry = try #require(value as? [String: Any]), range = try #require(entry["data_offsets"] as? [Int])
            tensors[name] = (try #require(entry["shape"] as? [Int]), start + range[0],
                             Data(file[(start + range[0])..<(start + range[1])]))
        }
        return (start, try #require(header["__metadata__"] as? [String: String]), tensors)
    }

    /// Nothing is quantized: every byte is the release's, but for the matrix it
    /// stores widened to BF16, which must read back as the same values.
    @Test func deepseekHeadKeepsEveryBit() async throws {
        let directory = MTPHeadFixtures.temporaryDirectory("deepseek")
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = try MTPHeadFixtures.deepseekFiles()
        try MTPHeadFixtures.write(source.files, to: directory)
        let reader = MTPFolderSourceReader(directory: directory)
        let metadata = try await MTPHeadConverter.loadMetadata(format: .deepseekDSpark, fetcher: reader)
        let plan = try MTPHeadConverter.plan(format: .deepseekDSpark, metadata: metadata, sourceLabel: "x")
        let output = directory.appendingPathComponent("head.safetensors")
        try MTPHeadConverter.convert(plan: plan, reader: reader, outputPath: output.path)
        let file = try Data(contentsOf: output)
        #expect(UInt64(file.count) == plan.fileSize)
        let head = try Self.headTensors(file)
        #expect(head.start % 16_384 == 0)
        #expect(head.metadata["format"] == "tuff-deepseek-dspark" && head.metadata["target_layer_ids"] == "1,2")
        #expect(head.metadata["expert_stride"] == "16384")

        // The image router bias is neither downloaded nor written.
        #expect(plan.sourceBytes == UInt64(source.tensors.values.reduce(0) { $0 + $1.count } - 8))
        #expect(!head.tensors.keys.contains { $0.contains("bias_vl") })
        for (name, bytes) in source.tensors where !name.hasPrefix("ffn.experts.") && !name.hasSuffix("bias_vl") {
            let written = name == "markov_head.embed.weight" ? "markov.embed.weight" : "mtp.0." + name
            if name != "attn.wo_a.weight" { #expect(head.tensors[written]?.bytes == bytes, "\(name)") }
        }
        // One page-aligned blob per expert: gate, up, down, codes before scales.
        let experts = try #require(head.tensors["experts.0"])
        #expect(experts.shape == [2, 16_384] && experts.start % 16_384 == 0)
        for expert in 0..<2 {
            var expected = Data()
            for part in ["w1.weight", "w1.scales", "w3.weight", "w3.scales", "w2.weight", "w2.scales"] {
                let bytes = source.tensors["ffn.experts." + part]!, size = bytes.count / 2
                expected += bytes[(expert * size)..<((expert + 1) * size)]
            }
            expected += Data(count: 16_384 - expected.count)
            #expect(experts.bytes[(expert * 16_384)..<((expert + 1) * 16_384)] == expected)
        }
        // The layer's tensors lie together, so it can be read in one go.
        let layer = head.tensors.filter { $0.key.hasPrefix("mtp.0.") }.values
        #expect(layer.map(\.start).max()! - layer.map(\.start).min()! < layer.reduce(0) { $0 + $1.bytes.count })

        let codes = try #require(head.tensors["mtp.0.attn.wo_a.weight"]), scales = try #require(head.tensors["mtp.0.attn.wo_a.scales"])
        #expect(codes.shape == [4, 16] && scales.shape == [4, 2])
        let wide = [UInt8](source.tensors["attn.wo_a.weight"]!)
        for index in 0..<256 {
            let code = Int(codes.bytes[index]), exponent = code >> 3 & 15, fraction = Float(code & 7)
            let magnitude = exponent == 0 ? fraction / 512 : (1 + fraction / 8) * powf(2, Float(exponent - 7))
            let value = magnitude * powf(2, Float(scales.bytes[index / 32]) - 127)
            let bits = UInt32(wide[2 * index]) << 16 | UInt32(wide[2 * index + 1]) << 24
            #expect((code & 128 != 0 ? -value : value) == Float(bitPattern: bits))
        }
    }

    @Test(arguments: ["ffn.experts.w2.scales", "markov_head.embed.weight"])
    func deepseekHeadWithoutATensorIsRejected(missing: String) async throws {
        let directory = MTPHeadFixtures.temporaryDirectory("deepseek-missing")
        defer { try? FileManager.default.removeItem(at: directory) }
        try MTPHeadFixtures.write(try MTPHeadFixtures.deepseekFiles().files, to: directory)
        let whole = try await MTPHeadConverter.loadMetadata(
            format: .deepseekDSpark, fetcher: MTPFolderSourceReader(directory: directory))
        let name = "language_model.mtp.0." + missing
        let metadata = MTPHeadSourceMetadata(config: whole.config, tensors: whole.tensors.filter { $0.key != name },
                                             indexedNames: whole.indexedNames.filter { $0 != name })
        #expect(throws: RepackError.self) {
            _ = try MTPHeadConverter.plan(format: .deepseekDSpark, metadata: metadata, sourceLabel: "x")
        }
    }

    @Test(arguments: [
        #"{"w": {"dtype": "BF16", "shape": [2], "data_offsets": [-1, -1]}}"#,
        #"{"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 1e30]}}"#,
        #"{"w": {"dtype": "BF16", "shape": [4294967296, 4294967296], "data_offsets": [0, 8]}}"#,
        #"{"w": {"dtype": "BF16", "shape": [2.5], "data_offsets": [0, 4]}}"#,
        #"{"w": {"dtype": "BF16", "shape": [1, 0], "data_offsets": [0, 0]}}"#,
        #"{"w": {"dtype": "BF16", "shape": [65536, 65536], "data_offsets": [0, 8589934592]}}"#,
    ])
    func malformedHeaderNumbersAreRejected(header: String) throws {
        #expect(throws: RepackError.self) {
            try MTPHeadConverter.parseHeader(Data(header.utf8), file: "x.safetensors", dataStart: 8)
        }
    }

    @Test func missingTensorIsRejected() async throws {
        var files = MTPHeadFixtures.qwen35Files()
        var generator = MTPHeadFixtures.LCG(state: 2)
        files["model.safetensors"] = MTPHeadFixtures.safetensors(
            MTPHeadFixtures.qwen35Tensors.filter { $0.0 != "mtp.norm.weight" }, &generator)
        let directory = MTPHeadFixtures.temporaryDirectory("missing")
        defer { try? FileManager.default.removeItem(at: directory) }
        try MTPHeadFixtures.write(files, to: directory)
        let metadata = try await MTPHeadConverter.loadMetadata(
            format: .qwen35MTP, fetcher: MTPFolderSourceReader(directory: directory))
        #expect(throws: RepackError.self) {
            _ = try MTPHeadConverter.plan(format: .qwen35MTP, metadata: metadata, sourceLabel: "x")
        }
    }

    @Test func wrongModelTypeIsRejected() async throws {
        var files = MTPHeadFixtures.gemmaFiles()
        files["config.json"] = Data(MTPHeadFixtures.gemmaConfig
            .replacingOccurrences(of: "gemma4_assistant", with: "gemma4").utf8)
        let directory = MTPHeadFixtures.temporaryDirectory("type")
        defer { try? FileManager.default.removeItem(at: directory) }
        try MTPHeadFixtures.write(files, to: directory)
        let metadata = try await MTPHeadConverter.loadMetadata(
            format: .gemma4Drafter, fetcher: MTPFolderSourceReader(directory: directory))
        #expect(throws: RepackError.self) {
            _ = try MTPHeadConverter.plan(format: .gemma4Drafter, metadata: metadata, sourceLabel: "x")
        }
    }

    @Test func convertDoesNotOverwriteAndCleansUpOnFailure() async throws {
        let directory = MTPHeadFixtures.temporaryDirectory("overwrite")
        defer { try? FileManager.default.removeItem(at: directory) }
        try MTPHeadFixtures.write(MTPHeadFixtures.gemmaFiles(), to: directory)
        let reader = MTPFolderSourceReader(directory: directory)
        let metadata = try await MTPHeadConverter.loadMetadata(format: .gemma4Drafter, fetcher: reader)
        let plan = try MTPHeadConverter.plan(format: .gemma4Drafter, metadata: metadata, sourceLabel: "x")
        let existing = directory.appendingPathComponent("config.json").path
        #expect(throws: RepackError.self) {
            try MTPHeadConverter.convert(plan: plan, reader: reader, outputPath: existing)
        }
        // A source that cannot be read leaves no half-written head.
        let output = directory.appendingPathComponent("head.safetensors").path
        try FileManager.default.removeItem(at: directory.appendingPathComponent("model.safetensors"))
        #expect(throws: (any Error).self) {
            try MTPHeadConverter.convert(plan: plan, reader: reader, outputPath: output)
        }
        #expect(!FileManager.default.fileExists(atPath: output))
    }

    // MARK: Quantizer

    static func bf16Data(_ values: [Float]) -> [UInt8] {
        values.flatMap { value -> [UInt8] in
            let bits = UInt16(value.bitPattern >> 16)
            return [UInt8(bits & 0xFF), UInt8(bits >> 8)]
        }
    }

    static func quantize(_ values: [Float], mode: MTPQuantMode) -> (packed: [UInt32], scales: [UInt16], biases: [UInt16]) {
        let bytes = bf16Data(values)
        let groups = values.count / mode.group
        var packed = [UInt32](repeating: 0, count: values.count / mode.perWord)
        var scales = [UInt16](repeating: 0, count: groups)
        var biases = [UInt16](repeating: 0, count: groups)
        bytes.withUnsafeBytes { raw in
            MTPQuantizer.quantize(raw.baseAddress!, rows: 1, cols: values.count, mode: mode,
                                  packed: &packed, scales: &scales, biases: &biases)
        }
        return (packed, scales, biases)
    }

    @Test func constantGroupStoresScaleOneAndZeroCodes() {
        let f16 = Self.quantize(Array(repeating: 0.75, count: 32), mode: MTPQuantMode(bits: 4, group: 32, scaleType: .f16))
        #expect(f16.scales == [Float16(1).bitPattern])
        #expect(f16.biases == [Float16(0.75).bitPattern])
        #expect(f16.packed.allSatisfy { $0 == 0 })
        let bf16 = Self.quantize(Array(repeating: -2, count: 64), mode: MTPQuantMode(bits: 8, group: 64, scaleType: .bf16))
        #expect(bf16.scales == [0x3F80])
        #expect(bf16.biases == [0xC000])
        #expect(bf16.packed.allSatisfy { $0 == 0 })
    }

    @Test func signedZerosOrderLikeNumpy() {
        let values = (0..<32).map { $0 % 2 == 0 ? Float(-0.0) : Float(0.0) }
        let result = Self.quantize(values, mode: MTPQuantMode(bits: 4, group: 32, scaleType: .f16))
        #expect(result.biases == [0x8000])
        #expect(result.scales == [Float16(1).bitPattern])
    }

    @Test func codesPackLowNibbleFirstAndRoundHalfToEven() {
        // 0...15 spread over a group: scale 1, bias 0, codes equal the values.
        var values = (0..<32).map { Float($0 % 16) }
        // 2.5 rounds to 2 and 3.5 to 4.
        values[1] = 2.5
        values[2] = 3.5
        let result = Self.quantize(values, mode: MTPQuantMode(bits: 4, group: 32, scaleType: .f16))
        #expect(result.scales == [Float16(1).bitPattern])
        #expect(result.biases == [0])
        #expect(result.packed[0] == 0x7654_3420)
        #expect(result.packed[1] == 0xFEDC_BA98)
    }

    @Test func bf16RoundingIsNearestEven() {
        #expect(MTPQuantizer.bf16Bits(1) == 0x3F80)
        // Exactly halfway between 0x3F80 and 0x3F81 rounds to the even one.
        #expect(MTPQuantizer.bf16Bits(Float(bitPattern: 0x3F80_8000)) == 0x3F80)
        #expect(MTPQuantizer.bf16Bits(Float(bitPattern: 0x3F81_8000)) == 0x3F82)
        #expect(MTPQuantizer.bf16Bits(Float(bitPattern: 0x3F80_8001)) == 0x3F81)
    }

    // MARK: Python formatting

    @Test func floatsPrintLikePythonRepr() {
        let cases: [(Double, String)] = [
            (1e-06, "1e-06"), (10_000_000.0, "10000000.0"), (0.25, "0.25"), (1e16, "1e+16"),
            (123.456, "123.456"), (0.0001, "0.0001"), (1e-05, "1e-05"), (-0.0, "-0.0"),
            (1.5e-07, "1.5e-07"), (2.0, "2.0"), (1e22, "1e+22"), (0.1, "0.1"),
            (12_345_678_901_234_567.0, "1.2345678901234568e+16"),
        ]
        for (value, expected) in cases {
            #expect(PythonRepr.float(value) == expected, "\(value)")
        }
    }

    @Test func configValuesPrintLikePythonStr() throws {
        let object = try JSONSerialization.jsonObject(
            with: Data(#"{"i": 64, "f": 1.0, "e": 1e-06, "s": "x", "b": true}"#.utf8)) as! [String: Any]
        #expect(try PythonRepr.str(object["i"]!) == "64")
        #expect(try PythonRepr.str(object["f"]!) == "1.0")
        #expect(try PythonRepr.str(object["e"]!) == "1e-06")
        #expect(try PythonRepr.str(object["s"]!) == "x")
        #expect(try PythonRepr.str(object["b"]!) == "True")
        #expect(PythonRepr.json("a\"b\u{e9}") == #""a\"b\u00e9""#)
    }
}
