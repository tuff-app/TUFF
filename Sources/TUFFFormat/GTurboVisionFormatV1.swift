import Foundation

package enum GTurboVisionFormatV1 {
    package static let magic = "GTURBO-VISION"
    /// Kept as the default so v1.0 Gemma companion manifests and receipts
    /// continue to encode byte-for-byte identically.
    package static let artifactKind = "gemma4_vision_companion"
    package static let qwen36ArtifactKind = "qwen36_vision_companion"
    package static let qwen4ExpArtifactKind = "qwen4_exp_vision_companion"
    package static let versionMajor = 1
    package static let versionMinor = 0
    package static let alignmentBytes: UInt64 = 16_384
    package static let metadataMaxBytes: UInt64 = 4 * 1024 * 1024
    package static let weightsFile = "vision_weights.bin"
    package static let processorFile = "processor_config.json"
    package static let manifestFile = "manifest.json"
    package static let receiptFile = "verified-install.json"
    /// Whether an entry is something the OS wrote beside the pack rather than
    /// part of it.
    ///
    /// Naming `.DS_Store` alone fixed one case and left every other sidecar:
    /// a pack round-tripped through ExFAT, SMB or an archive carries
    /// AppleDouble companions (`._manifest.json`), and Spotlight and iCloud
    /// leave their own. Each of those made a pack whose manifest, receipt,
    /// sizes and SHA-256 all verified fail to open, reporting that image
    /// support was unavailable. The cryptographic checks are what establish the
    /// pack is intact; an unexpected neighbour does not disprove it.
    package static func isSidecarEntry(_ name: String) -> Bool {
        name == ".DS_Store"
            || name.hasPrefix("._")
            || name.hasPrefix(".Spotlight-")
            || name.hasPrefix(".fseventsd")
            || name.hasPrefix(".TemporaryItems")
            || name.hasSuffix(".icloud")
    }

    /// A directory mismatch stated in both directions. Reporting only what is
    /// present labels the *surviving* files "unexpected" when the real problem
    /// is a deleted one, which is the opposite of what the reader needs.
    package static func entryDifference(
        expected: Set<String>, actual: Set<String>
    ) -> String {
        let missing = expected.subtracting(actual).sorted()
        let unexpected = actual.subtracting(expected).sorted()
        var parts: [String] = []
        if !missing.isEmpty { parts.append("missing \(missing)") }
        if !unexpected.isEmpty { parts.append("unexpected \(unexpected)") }
        return parts.isEmpty ? "entries differ" : parts.joined(separator: ", ")
    }
}

package enum GTurboVisionFamilyV1: String, Codable, Equatable, Sendable {
    case gemma4
    case qwen36
    /// Qwen3.8 Flash Next's tower is Qwen 3.6's, tensor for tensor, but its
    /// merger projects into a 2,560-wide residual rather than a 2,048-wide
    /// one. That makes the two packs the same shape everywhere except the one
    /// place a mismatch would be silent, so they get separate kinds and a
    /// pack for the wrong model is refused rather than half-loaded.
    /// The raw value is the text manifest's own family string: the writer
    /// binds a pack to a text model by comparing the two directly.
    case qwen4Exp = "qwen4-exp"

    package var artifactKind: String {
        switch self {
        case .gemma4: GTurboVisionFormatV1.artifactKind
        case .qwen36: GTurboVisionFormatV1.qwen36ArtifactKind
        case .qwen4Exp: GTurboVisionFormatV1.qwen4ExpArtifactKind
        }
    }
}

package enum GTurboVisionDTypeV1: String, Codable, Equatable, Sendable {
    case u32
    case bf16

    fileprivate var elementBytes: UInt64 {
        switch self {
        case .u32: 4
        case .bf16: 2
        }
    }
}

package struct GTurboVisionQuantizationV1: Codable, Equatable, Sendable {
    package let weightBits: Int
    package let scheme: String
    package let scaleType: String
    package let biasType: String
    package let groupSize: Int

    package init(weightBits: Int, scheme: String, scaleType: String,
                 biasType: String, groupSize: Int) {
        self.weightBits = weightBits
        self.scheme = scheme
        self.scaleType = scaleType
        self.biasType = biasType
        self.groupSize = groupSize
    }
}

package struct GTurboVisionTensorRegionV1: Codable, Equatable, Sendable {
    package let name: String
    package let executionPosition: Int
    package let file: String
    package let offset: UInt64
    package let size: UInt64
    package let shape: [UInt64]
    package let dtype: GTurboVisionDTypeV1
    package let quantization: GTurboVisionQuantizationV1?

    package init(name: String, executionPosition: Int,
                 file: String = GTurboVisionFormatV1.weightsFile,
                 offset: UInt64, size: UInt64, shape: [UInt64],
                 dtype: GTurboVisionDTypeV1,
                 quantization: GTurboVisionQuantizationV1? = nil) {
        self.name = name
        self.executionPosition = executionPosition
        self.file = file
        self.offset = offset
        self.size = size
        self.shape = shape
        self.dtype = dtype
        self.quantization = quantization
    }
}

package struct GTurboVisionManifestV1: Codable, Equatable, Sendable {
    package let magic: String
    package let artifactKind: String
    /// Nil is the original v1.0 Gemma representation. New families are
    /// explicit, which lets old fixtures remain stable while wrong-family
    /// packs fail closed.
    package let family: GTurboVisionFamilyV1?
    package let versionMajor: Int
    package let versionMinor: Int
    package let modelID: String
    package let sourceRevision: String
    package let sourceIndexSha256: String
    package let processorConfigSha256: String
    package let compatibleTextSourceSnapshotHash: String
    package let compatibleTextManifestSha256: String
    /// Width of the text residual the Qwen merger projects into. Nil means
    /// 2,048, Qwen 3.6's, so every pack written before this field existed is
    /// unchanged. Engines that predate the field ignore it and still expect
    /// 2,048, so a wider pack fails their shape check instead of loading.
    package let textHiddenSize: Int?
    package let files: [String: GTurboManifestFileV1]
    package let tensors: [GTurboVisionTensorRegionV1]

    package init(magic: String = GTurboVisionFormatV1.magic,
                 artifactKind: String = GTurboVisionFormatV1.artifactKind,
                 family: GTurboVisionFamilyV1? = nil,
                 versionMajor: Int = GTurboVisionFormatV1.versionMajor,
                 versionMinor: Int = GTurboVisionFormatV1.versionMinor,
                 modelID: String, sourceRevision: String,
                 sourceIndexSha256: String, processorConfigSha256: String,
                 compatibleTextSourceSnapshotHash: String,
                 compatibleTextManifestSha256: String,
                 textHiddenSize: Int? = nil,
                 files: [String: GTurboManifestFileV1],
                 tensors: [GTurboVisionTensorRegionV1]) {
        self.magic = magic
        self.artifactKind = artifactKind
        self.family = family
        self.versionMajor = versionMajor
        self.versionMinor = versionMinor
        self.modelID = modelID
        self.sourceRevision = sourceRevision
        self.sourceIndexSha256 = sourceIndexSha256
        self.processorConfigSha256 = processorConfigSha256
        self.compatibleTextSourceSnapshotHash = compatibleTextSourceSnapshotHash
        self.compatibleTextManifestSha256 = compatibleTextManifestSha256
        self.textHiddenSize = textHiddenSize
        self.files = files
        self.tensors = tensors
    }

    package var resolvedFamily: GTurboVisionFamilyV1 { family ?? .gemma4 }

    /// Residual widths of the Qwen-family text models with a qualified image
    /// pack: Qwen 3.6 and Ornith 35B (2,048), Ornith 122B (3,072), Ornith 9B
    /// and 397B (4,096) and Qwen 3.8 27B (5,120).
    package static let qwen36TextHiddenSizes: Set<Int> = [2_048, 3_072, 4_096, 5_120]
    package static let qwen4ExpTextHiddenSizes: Set<Int> = [2_048, 2_560]

    /// The width a new pack records: nil when it is the family's original
    /// width, so packs written before the field existed still match.
    package static func declaredTextHiddenSize(family: GTurboVisionFamilyV1,
                                               textHiddenSize: Int) -> Int? {
        switch family {
        case .qwen36: textHiddenSize == 2_048 ? nil : textHiddenSize
        case .qwen4Exp: textHiddenSize == 2_560 ? nil : textHiddenSize
        case .gemma4: nil
        }
    }
}

package enum GTurboVisionManifestCodec {
    package static func decode(_ data: Data) throws -> GTurboVisionManifestV1 {
        guard UInt64(data.count) <= GTurboVisionFormatV1.metadataMaxBytes else {
            throw GTurboFormatError.invalid(
                field: GTurboVisionFormatV1.manifestFile, reason: "metadata exceeds 4 MiB")
        }
        let manifest: GTurboVisionManifestV1
        do { manifest = try JSONDecoder().decode(GTurboVisionManifestV1.self, from: data) }
        catch {
            throw GTurboFormatError.invalid(
                field: GTurboVisionFormatV1.manifestFile, reason: "\(error)")
        }
        try GTurboVisionStructuralValidator.validate(manifest)
        return manifest
    }

    package static func encode(_ manifest: GTurboVisionManifestV1) throws -> Data {
        try GTurboVisionStructuralValidator.validate(manifest)
        let encoder = JSONEncoder()
        do {
            let object = try JSONSerialization.jsonObject(with: encoder.encode(manifest))
            let data = try JSONSerialization.data(
                withJSONObject: object,
                options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            guard UInt64(data.count) <= GTurboVisionFormatV1.metadataMaxBytes else {
                throw GTurboFormatError.invalid(
                    field: GTurboVisionFormatV1.manifestFile, reason: "metadata exceeds 4 MiB")
            }
            return data
        } catch let error as GTurboFormatError {
            throw error
        } catch {
            throw GTurboFormatError.invalid(
                field: GTurboVisionFormatV1.manifestFile, reason: "\(error)")
        }
    }
}

package enum GTurboVisionStructuralValidator {
    package static func validate(_ manifest: GTurboVisionManifestV1) throws {
        guard manifest.magic == GTurboVisionFormatV1.magic,
              manifest.artifactKind == manifest.resolvedFamily.artifactKind else {
            throw GTurboFormatError.invalid(field: "vision.manifest.identity",
                                             reason: "unsupported artifact")
        }
        guard manifest.versionMajor == GTurboVisionFormatV1.versionMajor,
              manifest.versionMinor == GTurboVisionFormatV1.versionMinor else {
            throw GTurboFormatError.invalid(field: "vision.manifest.version",
                                             reason: "unsupported version")
        }
        guard !manifest.modelID.isEmpty, !manifest.sourceRevision.isEmpty,
              !manifest.compatibleTextSourceSnapshotHash.isEmpty else {
            throw GTurboFormatError.invalid(field: "vision.manifest",
                                             reason: "missing source identity")
        }
        try validateSHA(manifest.sourceIndexSha256, field: "vision.sourceIndexSha256")
        try validateSHA(manifest.processorConfigSha256, field: "vision.processorConfigSha256")
        try validateSHA(manifest.compatibleTextManifestSha256,
                        field: "vision.compatibleTextManifestSha256")

        let expectedFiles = Set([
            GTurboVisionFormatV1.weightsFile,
            GTurboVisionFormatV1.processorFile,
        ])
        guard Set(manifest.files.keys) == expectedFiles else {
            throw GTurboFormatError.invalid(field: "vision.manifest.files",
                                             reason: "expected exactly two payload files")
        }
        var filesystemKeys = Set<String>()
        for path in manifest.files.keys {
            try GTurboPathValidator.validateBasename(path, field: "vision.manifest.files.\(path)")
            guard filesystemKeys.insert(GTurboPathValidator.appleFilesystemKey(path)).inserted else {
                throw GTurboFormatError.invalid(field: "vision.manifest.files.\(path)",
                                                 reason: "filesystem-equivalent duplicate path")
            }
            try validateSHA(manifest.files[path]!.sha256,
                            field: "vision.manifest.files.\(path).sha256")
        }

        guard !manifest.tensors.isEmpty else {
            throw GTurboFormatError.invalid(field: "vision.manifest.tensors",
                                             reason: "expected at least one tensor")
        }
        var names = Set<String>()
        var previousEnd: UInt64 = 0
        let weightsSize = manifest.files[GTurboVisionFormatV1.weightsFile]!.size
        for (index, tensor) in manifest.tensors.enumerated() {
            guard !tensor.name.isEmpty, !tensor.name.contains("\0"),
                  names.insert(tensor.name).inserted else {
                throw GTurboFormatError.invalid(field: "vision.tensor.name",
                                                 reason: "empty or duplicate tensor name")
            }
            guard tensor.executionPosition == index else {
                throw GTurboFormatError.invalid(field: "vision.tensor.executionPosition",
                                                 reason: "regions are reordered or duplicated")
            }
            guard tensor.file == GTurboVisionFormatV1.weightsFile else {
                throw GTurboFormatError.invalid(field: "vision.tensor.file",
                                                 reason: "tensor must use vision_weights.bin")
            }
            guard tensor.offset % GTurboVisionFormatV1.alignmentBytes == 0,
                  tensor.offset >= previousEnd else {
                throw GTurboFormatError.invalid(field: "vision.tensor.offset",
                                                 reason: "misaligned or overlapping region")
            }
            guard !tensor.shape.isEmpty, tensor.shape.allSatisfy({ $0 > 0 }) else {
                throw GTurboFormatError.invalid(field: "vision.tensor.shape",
                                                 reason: "invalid shape")
            }
            var elements: UInt64 = 1
            for dimension in tensor.shape {
                elements = try gturboCheckedMultiply(
                    elements, dimension, field: "vision.tensor.shape")
            }
            let expectedSize = try gturboCheckedMultiply(
                elements, tensor.dtype.elementBytes, field: "vision.tensor.size")
            guard tensor.size == expectedSize else {
                throw GTurboFormatError.invalid(field: "vision.tensor.size",
                                                 reason: "size does not match storage shape")
            }
            switch (tensor.dtype, tensor.quantization) {
            case (.bf16, nil):
                break
            case let (.u32, quantization?):
                guard quantization.weightBits == 4,
                      quantization.scheme == "affine",
                      quantization.scaleType == "bf16",
                      quantization.biasType == "bf16",
                      quantization.groupSize == 64 else {
                    throw GTurboFormatError.invalid(field: "vision.tensor.quantization",
                                                     reason: "unsupported quantization")
                }
            default:
                throw GTurboFormatError.invalid(field: "vision.tensor.quantization",
                                                 reason: "dtype and quantization disagree")
            }
            let end = try gturboCheckedAdd(tensor.offset, tensor.size,
                                           field: "vision.tensor.range")
            guard end <= weightsSize else {
                throw GTurboFormatError.invalid(field: "vision.tensor.range",
                                                 reason: "region exceeds vision_weights.bin")
            }
            previousEnd = end
        }
        // Only Qwen-family packs vary in width; anywhere else the field
        // would be a claim nothing checks.
        guard manifest.textHiddenSize == nil || manifest.resolvedFamily == .qwen36
                || manifest.resolvedFamily == .qwen4Exp else {
            throw GTurboFormatError.invalid(field: "vision.textHiddenSize",
                                             reason: "only Qwen-family packs set a text width")
        }
        switch manifest.resolvedFamily {
        case .qwen36:
            let width = manifest.textHiddenSize ?? 2_048
            guard GTurboVisionManifestV1.qwen36TextHiddenSizes.contains(width) else {
                throw GTurboFormatError.invalid(field: "vision.textHiddenSize",
                                                 reason: "unsupported text width \(width)")
            }
            try validateQwenTowerArchitecture(manifest.tensors,
                                              mergerOutputWidth: UInt64(width))
        case .qwen4Exp:
            // Flash Next's 2,560 stays implicit; Qwen 4 35B-A3B declares 2,048.
            let width = manifest.textHiddenSize ?? 2_560
            guard GTurboVisionManifestV1.qwen4ExpTextHiddenSizes.contains(width) else {
                throw GTurboFormatError.invalid(field: "vision.textHiddenSize",
                                                 reason: "unsupported text width \(width)")
            }
            try validateQwenTowerArchitecture(manifest.tensors,
                                              mergerOutputWidth: UInt64(width))
        case .gemma4:
            break
        }
    }

    /// Qwen 3.6 and Qwen3.8 Flash Next ship the identical tower; the merger's
    /// output is the only shape that moves, because it has to land in the text
    /// model's residual.
    private static func validateQwenTowerArchitecture(
        _ tensors: [GTurboVisionTensorRegionV1],
        mergerOutputWidth: UInt64
    ) throws {
        var expected: [String: [UInt64]] = [
            // MLX stores Conv3D kernels channels-last. This is the physical
            // checkpoint layout corresponding to Transformers' logical
            // [out, channels, temporal, height, width] kernel.
            "vision_tower.patch_embed.proj.weight": [1_152, 2, 16, 16, 3],
            "vision_tower.patch_embed.proj.bias": [1_152],
            "vision_tower.pos_embed.weight": [2_304, 1_152],
            "vision_tower.merger.norm.weight": [1_152],
            "vision_tower.merger.norm.bias": [1_152],
            "vision_tower.merger.linear_fc1.weight": [4_608, 4_608],
            "vision_tower.merger.linear_fc1.bias": [4_608],
            "vision_tower.merger.linear_fc2.weight": [mergerOutputWidth, 4_608],
            "vision_tower.merger.linear_fc2.bias": [mergerOutputWidth],
        ]
        for layer in 0..<27 {
            let p = "vision_tower.blocks.\(layer)."
            expected[p + "attn.qkv.weight"] = [3_456, 1_152]
            expected[p + "attn.qkv.bias"] = [3_456]
            expected[p + "attn.proj.weight"] = [1_152, 1_152]
            expected[p + "attn.proj.bias"] = [1_152]
            expected[p + "mlp.linear_fc1.weight"] = [4_304, 1_152]
            expected[p + "mlp.linear_fc1.bias"] = [4_304]
            expected[p + "mlp.linear_fc2.weight"] = [1_152, 4_304]
            expected[p + "mlp.linear_fc2.bias"] = [1_152]
            expected[p + "norm1.weight"] = [1_152]
            expected[p + "norm1.bias"] = [1_152]
            expected[p + "norm2.weight"] = [1_152]
            expected[p + "norm2.bias"] = [1_152]
        }
        guard tensors.count == expected.count else {
            throw GTurboFormatError.invalid(
                field: "vision.qwenTower.tensors",
                reason: "expected \(expected.count) tensors, found \(tensors.count)")
        }
        for tensor in tensors {
            guard tensor.dtype == .bf16, tensor.quantization == nil,
                  expected.removeValue(forKey: tensor.name) == tensor.shape else {
                throw GTurboFormatError.invalid(
                    field: "vision.qwenTower.tensor.\(tensor.name)",
                    reason: "unexpected name, shape, or storage type")
            }
        }
        guard expected.isEmpty else {
            throw GTurboFormatError.invalid(
                field: "vision.qwenTower.tensors", reason: "missing tensors")
        }
    }

    private static func validateSHA(_ value: String, field: String) throws {
        guard value.count == 64,
              value.unicodeScalars.allSatisfy({
                  (48...57).contains($0.value) || (65...70).contains($0.value)
                      || (97...102).contains($0.value)
              }) else {
            throw GTurboFormatError.invalid(field: field,
                                             reason: "expected 64 hexadecimal characters")
        }
    }
}

package struct GTurboVisionReceiptV1: Codable, Equatable, Sendable {
    package let schemaVersion: Int
    package let artifactKind: String
    package let family: GTurboVisionFamilyV1?
    package let manifestSha256: String
    package let companionDirectoryPath: String
    package let compatibleTextManifestSha256: String
    package let sourceRepoID: String
    package let sourceRevision: String
    package let verificationTimestamp: String
    package let toolVersion: String
    package let files: [String: GTurboManifestFileV1]

    package init(schemaVersion: Int = 1,
                 artifactKind: String = GTurboVisionFormatV1.artifactKind,
                 family: GTurboVisionFamilyV1? = nil,
                 manifestSha256: String, companionDirectoryPath: String,
                 compatibleTextManifestSha256: String,
                 sourceRepoID: String, sourceRevision: String,
                 verificationTimestamp: String, toolVersion: String,
                 files: [String: GTurboManifestFileV1]) {
        self.schemaVersion = schemaVersion
        self.artifactKind = artifactKind
        self.family = family
        self.manifestSha256 = manifestSha256
        self.companionDirectoryPath = companionDirectoryPath
        self.compatibleTextManifestSha256 = compatibleTextManifestSha256
        self.sourceRepoID = sourceRepoID
        self.sourceRevision = sourceRevision
        self.verificationTimestamp = verificationTimestamp
        self.toolVersion = toolVersion
        self.files = files
    }

    package var resolvedFamily: GTurboVisionFamilyV1 { family ?? .gemma4 }
}

package enum GTurboVisionReceiptCodec {
    package static func decode(_ data: Data) throws -> GTurboVisionReceiptV1 {
        guard UInt64(data.count) <= GTurboVisionFormatV1.metadataMaxBytes else {
            throw GTurboFormatError.invalid(field: GTurboVisionFormatV1.receiptFile,
                                             reason: "metadata exceeds 4 MiB")
        }
        let receipt: GTurboVisionReceiptV1
        do { receipt = try JSONDecoder().decode(GTurboVisionReceiptV1.self, from: data) }
        catch {
            throw GTurboFormatError.invalid(field: GTurboVisionFormatV1.receiptFile,
                                             reason: "\(error)")
        }
        try validate(receipt)
        return receipt
    }

    package static func encode(_ receipt: GTurboVisionReceiptV1) throws -> Data {
        try validate(receipt)
        let encoder = JSONEncoder()
        do {
            let object = try JSONSerialization.jsonObject(with: encoder.encode(receipt))
            let data = try JSONSerialization.data(
                withJSONObject: object,
                options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            guard UInt64(data.count) <= GTurboVisionFormatV1.metadataMaxBytes else {
                throw GTurboFormatError.invalid(field: GTurboVisionFormatV1.receiptFile,
                                                 reason: "metadata exceeds 4 MiB")
            }
            return data
        } catch let error as GTurboFormatError {
            throw error
        } catch {
            throw GTurboFormatError.invalid(field: GTurboVisionFormatV1.receiptFile,
                                             reason: "\(error)")
        }
    }

    private static func validate(_ receipt: GTurboVisionReceiptV1) throws {
        guard receipt.schemaVersion == 1,
              receipt.artifactKind == receipt.resolvedFamily.artifactKind,
              !receipt.companionDirectoryPath.isEmpty,
              !receipt.sourceRepoID.isEmpty, !receipt.sourceRevision.isEmpty,
              !receipt.verificationTimestamp.isEmpty, !receipt.toolVersion.isEmpty else {
            throw GTurboFormatError.invalid(field: "vision.receipt",
                                             reason: "invalid identity")
        }
        try GTurboVisionStructuralValidator.validateReceiptSHA(
            receipt.manifestSha256, field: "vision.receipt.manifestSha256")
        try GTurboVisionStructuralValidator.validateReceiptSHA(
            receipt.compatibleTextManifestSha256,
            field: "vision.receipt.compatibleTextManifestSha256")
        let expected = Set([
            GTurboVisionFormatV1.manifestFile,
            GTurboVisionFormatV1.weightsFile,
            GTurboVisionFormatV1.processorFile,
        ])
        guard Set(receipt.files.keys) == expected else {
            throw GTurboFormatError.invalid(field: "vision.receipt.files",
                                             reason: "file set mismatch")
        }
        for (path, file) in receipt.files {
            try GTurboPathValidator.validateBasename(path, field: "vision.receipt.files.\(path)")
            try GTurboVisionStructuralValidator.validateReceiptSHA(
                file.sha256, field: "vision.receipt.files.\(path).sha256")
        }
    }
}

private extension GTurboVisionStructuralValidator {
    static func validateReceiptSHA(_ value: String, field: String) throws {
        try validateSHA(value, field: field)
    }
}
