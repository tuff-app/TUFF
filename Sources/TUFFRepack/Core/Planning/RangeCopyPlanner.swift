import Foundation
import TUFFFormat

public enum RangeCopyTransform: Sendable, Equatable {
    case identity
    case fp32ToBF16
    case fp16ToBF16
    case fp16SymmetricBias
    case bf16NormPlusOne
    case bf16Q4Weights
    case bf16Q4Scales
    case bf16Q4Biases
    case bf16Q8Weights
    case bf16Q8Scales
    case bf16Q8Biases
    /// A norm weight an MLX conversion stored as `1 + w`, back to the `w`
    /// the runtime scales by `1 + w`. Exact: both values are BF16 and the
    /// difference is representable.
    case bf16NormMinusOne
    /// The low and high four codes of one packed 4-bit word, written as four
    /// 8-bit codes each. Two copies of the same word, to destinations eight
    /// bytes apart, widen a 4-bit tensor to 8-bit without changing a value:
    /// the scales and biases stay as they were.
    case q4LowNibblesToQ8
    case q4HighNibblesToQ8
    /// Packed codes of one width rewritten at a wider one. The kernels read
    /// only a few widths, so a weight stored at any other width is written at
    /// the next one up. A code keeps its value and the scales and biases are
    /// copied as they are, so the weight is the same number.
    case widenCodes(from: Int, to: Int)

    /// A BF16 matrix whose values are all MXFP8 already, back to 8-bit codes
    /// and one exponent per 32 values. Exact or refused: a value the format
    /// cannot hold stops the install instead of being rounded.
    case bf16MXFP8Weights
    case bf16MXFP8Scales

    /// The number an install plan's fingerprint is hashed with.
    public var rawValue: UInt8 {
        switch self {
        case .identity: 0
        case .fp32ToBF16: 1
        case .fp16ToBF16: 2
        case .fp16SymmetricBias: 3
        case .bf16NormPlusOne: 4
        case .bf16Q4Weights: 5
        case .bf16Q4Scales: 6
        case .bf16Q4Biases: 7
        case .bf16Q8Weights: 8
        case .bf16Q8Scales: 9
        case .bf16Q8Biases: 10
        case .bf16NormMinusOne: 11
        case .q4LowNibblesToQ8: 12
        case .q4HighNibblesToQ8: 13
        case .bf16MXFP8Weights: 14
        case .bf16MXFP8Scales: 15
        case .widenCodes(let from, let to): UInt8(16 + from * 16 + to)
        }
    }

    public var sourceAlignment: UInt64 {
        switch self {
        case .identity: 1
        case .fp32ToBF16: 4
        case .fp16ToBF16, .fp16SymmetricBias, .bf16NormPlusOne, .bf16NormMinusOne: 2
        case .q4LowNibblesToQ8, .q4HighNibblesToQ8: 4
        case .bf16Q4Weights, .bf16Q4Scales, .bf16Q4Biases: 64
        case .bf16MXFP8Weights, .bf16MXFP8Scales: 64
        case .bf16Q8Weights, .bf16Q8Scales, .bf16Q8Biases: 128
        // Eight codes at a time: `from` bytes in, `to` bytes out.
        case .widenCodes(let from, _): UInt64(from)
        }
    }
    private var outputUnit: UInt64 {
        switch self {
        case .identity: 1
        case .fp32ToBF16, .fp16ToBF16, .fp16SymmetricBias, .bf16NormPlusOne, .bf16NormMinusOne: 2
        case .q4LowNibblesToQ8, .q4HighNibblesToQ8: 4
        case .bf16Q4Weights: 16
        case .bf16MXFP8Weights: 32
        case .bf16MXFP8Scales: 1
        case .bf16Q8Weights: 64
        case .bf16Q4Scales, .bf16Q4Biases, .bf16Q8Scales, .bf16Q8Biases: 2
        case .widenCodes(_, let to): UInt64(to)
        }
    }
    func outputBytes(_ sourceBytes: UInt64) -> UInt64 { sourceBytes / sourceAlignment * outputUnit }
    public func destinationSize(sourceBytes: UInt64, name: String) throws -> UInt64 {
        guard sourceBytes.isMultiple(of: sourceAlignment) else {
            throw RepackError.configurationInvalid(detail: "conversion \(name) is not aligned to \(sourceAlignment) source bytes")
        }
        return outputBytes(sourceBytes)
    }
    /// The most source bytes whose output still fits a tile of `capacity`
    /// bytes. Only widening writes more than it reads.
    func maximumSourceBytes(fitting capacity: Int) -> Int {
        guard outputUnit > sourceAlignment else { return capacity }
        return Int(UInt64(capacity) / outputUnit * sourceAlignment)
    }
}

public struct RangeCopy: Sendable, Equatable {
    public let shardID: String
    public let sourceOffset: UInt64
    public let size: UInt64
    public let destinationPath: String
    public let destinationOffset: UInt64
    public let transform: RangeCopyTransform

    public var destinationSize: UInt64 { transform.outputBytes(size) }

    public init(shardID: String,
                sourceOffset: UInt64,
                size: UInt64,
                destinationPath: String,
                destinationOffset: UInt64,
                transform: RangeCopyTransform = .identity) {
        self.shardID = shardID
        self.sourceOffset = sourceOffset
        self.size = size
        self.destinationPath = destinationPath
        self.destinationOffset = destinationOffset
        self.transform = transform
    }
}

public struct CoalescedRangeCopy: Sendable, Equatable {
    public let id: String
    public let shardID: String
    public let sourceOffset: UInt64
    public let size: UInt64
    public let destinations: [RangeCopy]
}

public struct RemoteExpectedOutput: Codable, Sendable, Equatable {
    public let relativePath: String
    public let size: UInt64
}

public struct RangeCopyPlan: Sendable {
    public let scalarCopies: [RangeCopy]
    public let coalescedCopies: [CoalescedRangeCopy]
    public let remoteBytesToDownload: UInt64
    public let remoteGapBytesDownloaded: UInt64
    public let canonicalFingerprint: String
    public let residentIndexSha256: String
    public let expectedOutputs: [RemoteExpectedOutput]
}

public enum RangeCopyPlanner {
    static func plan(
        visionPackPlan: VisionPackPlan,
        outputDirectory: String,
        rangeChunkBytes: Int,
        textManifestSha256: String
    ) throws -> RangeCopyPlan {
        let weightsPath = (outputDirectory as NSString)
            .appendingPathComponent(GTurboVisionFormatV1.weightsFile)
        let copies = visionPackPlan.entries.map { entry in
            RangeCopy(
                shardID: entry.source.shardPath,
                sourceOffset: entry.source.absoluteOffset,
                size: entry.source.sizeBytes,
                destinationPath: weightsPath,
                destinationOffset: entry.fileOffset)
        }
        try validateDestinationIntervals(copies, outputRoot: outputDirectory)
        let coalesced = try coalesce(copies: copies, rangeChunkBytes: rangeChunkBytes)
        let expectedOutputs = [RemoteExpectedOutput(
            relativePath: GTurboVisionFormatV1.weightsFile,
            size: visionPackPlan.weightsFileSize)]
        // A separate domain so a vision plan can never share a fingerprint with
        // a text plan that happens to coalesce to the same ranges.
        //
        // The domain keeps its pre-v3 spelling deliberately. It is hashed into
        // the fingerprint a saved checkpoint carries, and a resumed download
        // whose fingerprint no longer matches is thrown away — renaming it for
        // tidiness would restart every partial install in the field.
        let fingerprint = try canonicalFingerprint(
            domain: "TurboFieldfare.RemoteVisionInstallPlan.v1",
            copies: coalesced,
            outputRoot: outputDirectory,
            rangeChunkBytes: rangeChunkBytes,
            layoutMode: "vision-execution-order",
            layoutOrderSha256: textManifestSha256,
            residentIndexSha256: "",
            expectedOutputs: expectedOutputs)
        let downloaded = coalesced.reduce(UInt64(0)) { $0 + $1.size }
        return RangeCopyPlan(
            scalarCopies: copies,
            coalescedCopies: coalesced,
            remoteBytesToDownload: downloaded,
            remoteGapBytesDownloaded: downloaded - visionPackPlan.sourcePayloadBytes,
            canonicalFingerprint: fingerprint,
            residentIndexSha256: "",
            expectedOutputs: expectedOutputs)
    }

    static func plan(repackPlan: RepackPlan,
                     rangeChunkBytes: Int,
                     layoutMode: String = "identity",
                     layoutOrderSha256: String? = nil) throws -> RangeCopyPlan {
        var copies: [RangeCopy] = []
        copies.reserveCapacity(repackPlan.resident.entries.count * 3)

        if let sourceCopies = repackPlan.sourceCopies { copies = sourceCopies } else {
        for entry in repackPlan.resident.entries {
            if entry.widensQ4ToQ8 {
                // One pair of copies per packed word: eight 4-bit codes become
                // eight bytes, the low four first.
                let words = entry.sourceWeight.sizeBytes / 4
                for word in 0..<words {
                    for (half, transform) in [(UInt64(0), RangeCopyTransform.q4LowNibblesToQ8),
                                              (UInt64(4), .q4HighNibblesToQ8)] {
                        copies.append(RangeCopy(shardID: entry.sourceWeight.shardPath,
                                                sourceOffset: entry.sourceWeight.absoluteOffset + word * 4,
                                                size: 4,
                                                destinationPath: repackPlan.resident.path,
                                                destinationOffset: entry.fileOffset + word * 8 + half,
                                                transform: transform))
                    }
                }
            } else {
            copies.append(RangeCopy(shardID: entry.sourceWeight.shardPath,
                                    sourceOffset: entry.sourceWeight.absoluteOffset,
                                    size: entry.sourceWeight.sizeBytes,
                                    destinationPath: entry.fileOffsetPath(in: repackPlan.resident),
                                    destinationOffset: entry.fileOffset, transform: entry.weightTransform))
            }
            if let scales = entry.sourceScales {
                copies.append(RangeCopy(shardID: scales.shardPath,
                                        sourceOffset: scales.absoluteOffset,
                                        size: scales.sizeBytes,
                                        destinationPath: repackPlan.resident.path,
                                        destinationOffset: entry.scaleOffset,
                                        transform: entry.scaleTransform))
            }
            if let biases = entry.sourceBiases {
                copies.append(RangeCopy(shardID: biases.shardPath,
                                        sourceOffset: biases.absoluteOffset,
                                        size: biases.sizeBytes,
                                        destinationPath: repackPlan.resident.path,
                                        destinationOffset: entry.biasOffset,
                                        transform: entry.biasTransform))
            }
        }

        for layer in repackPlan.layers where layer.expertsPerLayer > 0 {
            for expert in 0..<layer.expertsPerLayer {
                let blobBase = UInt64(layer.physicalRank(for: expert)) * layer.expertStride
                for slice in layer.subTensors {
                    copies.append(RangeCopy(
                        shardID: slice.sourceTensor.shardPath,
                        sourceOffset: slice.sourceTensor.absoluteOffset
                            + UInt64(expert) * slice.sourceOffsetPerExpert,
                        size: slice.sourceSizePerExpert,
                        destinationPath: layer.path,
                        destinationOffset: blobBase + slice.offsetInExpertBlob,
                        transform: slice.transform))
                }
            }
        }

        // The n-gram table: three verbatim regions per shard, in shard order.
        // 384 ranges for the pinned checkpoint, against the 960 million a
        // row-interleaved layout would need.
        if let table = repackPlan.ngramTable {
            for shard in table.shards {
                for (source, destination, transform) in [
                    (shard.sourceWeight, shard.weightOffset, shard.weightTransform),
                    (shard.sourceScales, shard.scaleOffset, RangeCopyTransform.identity),
                    (shard.sourceBiases, shard.biasOffset, RangeCopyTransform.identity),
                ] {
                    copies.append(RangeCopy(
                        shardID: source.shardPath,
                        sourceOffset: source.absoluteOffset,
                        size: source.sizeBytes,
                        destinationPath: table.path,
                        destinationOffset: destination,
                        transform: transform))
                }
            }
        }

        }

        try validateDestinationIntervals(copies, outputRoot: outputRoot(for: repackPlan))
        let coalesced = try coalesce(copies: copies, rangeChunkBytes: rangeChunkBytes)
        let indexData = try ResidentWriter.encodeIndex(plan: repackPlan.resident)
        let indexSha = hashData(indexData)
        let expectedOutputs = expectedOutputList(for: repackPlan)
        let fingerprint = try canonicalFingerprint(
            copies: coalesced,
            outputRoot: outputRoot(for: repackPlan),
            rangeChunkBytes: rangeChunkBytes,
            layoutMode: layoutMode,
            layoutOrderSha256: layoutOrderSha256,
            residentIndexSha256: indexSha,
            expectedOutputs: expectedOutputs,
            formatVersionMinor: GTurboJSON.versionMinor(for: repackPlan))
        let downloaded = coalesced.reduce(UInt64(0)) { $0 + $1.size }
        let copied = uniqueSourceBytes(copies)
        return RangeCopyPlan(scalarCopies: copies,
                             coalescedCopies: coalesced,
                             remoteBytesToDownload: downloaded,
                             remoteGapBytesDownloaded: downloaded - copied,
                             canonicalFingerprint: fingerprint,
                             residentIndexSha256: indexSha,
                             expectedOutputs: expectedOutputs)
    }

    private static func uniqueSourceBytes(_ copies: [RangeCopy]) -> UInt64 {
        var total: UInt64 = 0, end: UInt64 = 0
        var shard: String?
        for copy in copies.sorted(by: { $0.shardID == $1.shardID ? $0.sourceOffset < $1.sourceOffset : $0.shardID < $1.shardID }) {
            if shard != copy.shardID { shard = copy.shardID; end = 0 }
            let next = copy.sourceOffset + copy.size
            if next > end { total += next - max(end, copy.sourceOffset); end = next }
        }
        return total
    }

    public static func coalesce(copies: [RangeCopy],
                                rangeChunkBytes: Int) throws -> [CoalescedRangeCopy] {
        guard rangeChunkBytes > 0 else {
            throw RepackError.configurationInvalid(detail: "rangeChunkBytes must be positive")
        }
        for copy in copies {
            guard UInt64(rangeChunkBytes) >= copy.transform.sourceAlignment,
                  copy.size.isMultiple(of: copy.transform.sourceAlignment) else {
                throw RepackError.configurationInvalid(detail: "conversion range is not aligned")
            }
        }
        let sorted = splitLargeCopies(copies, rangeChunkBytes: rangeChunkBytes).sorted {
            if $0.shardID != $1.shardID { return $0.shardID < $1.shardID }
            return $0.sourceOffset < $1.sourceOffset
        }
        var out: [CoalescedRangeCopy] = []
        var currentShard: String?
        var currentStart: UInt64 = 0
        var currentEnd: UInt64 = 0
        var currentDestinations: [RangeCopy] = []

        func flush() {
            guard let shard = currentShard else { return }
            out.append(CoalescedRangeCopy(id: "",
                                          shardID: shard,
                                          sourceOffset: currentStart,
                                          size: currentEnd - currentStart,
                                          destinations: currentDestinations))
        }

        for copy in sorted where copy.size > 0 {
            let copyEnd = copy.sourceOffset + copy.size
            if currentShard == nil {
                currentShard = copy.shardID
                currentStart = copy.sourceOffset
                currentEnd = copyEnd
                currentDestinations = [copy]
                continue
            }
            let proposedStart = currentStart
            let proposedEnd = max(currentEnd, copyEnd)
            let canMerge = currentShard == copy.shardID
                && proposedEnd >= proposedStart
                && proposedEnd - proposedStart <= UInt64(rangeChunkBytes)
            if canMerge {
                currentEnd = proposedEnd
                currentDestinations.append(copy)
            } else {
                flush()
                currentShard = copy.shardID
                currentStart = copy.sourceOffset
                currentEnd = copyEnd
                currentDestinations = [copy]
            }
        }
        flush()
        return out.enumerated().map { index, copy in
            CoalescedRangeCopy(
                id: String(format: "range-%08d", index),
                shardID: copy.shardID,
                sourceOffset: copy.sourceOffset,
                size: copy.size,
                destinations: copy.destinations.sorted(by: destinationOrder))
        }
    }

    private static func splitLargeCopies(_ copies: [RangeCopy],
                                         rangeChunkBytes: Int) -> [RangeCopy] {
        let limit = UInt64(rangeChunkBytes)
        var out: [RangeCopy] = []
        for copy in copies {
            var remaining = copy.size
            var src = copy.sourceOffset
            var dst = copy.destinationOffset
            while remaining > 0 {
                var n = min(remaining, limit)
                if n < remaining { n -= n % copy.transform.sourceAlignment }
                out.append(RangeCopy(shardID: copy.shardID,
                                     sourceOffset: src,
                                     size: n,
                                     destinationPath: copy.destinationPath,
                                     destinationOffset: dst,
                                     transform: copy.transform))
                remaining -= n
                src += n
                dst += copy.transform.outputBytes(n)
            }
        }
        return out
    }

    private static func outputRoot(for plan: RepackPlan) -> String {
        (plan.resident.path as NSString).deletingLastPathComponent
    }

    private static func expectedOutputList(for plan: RepackPlan) -> [RemoteExpectedOutput] {
        var outputs = [
            RemoteExpectedOutput(relativePath: "model_weights.bin",
                                 size: plan.resident.totalSize)
        ]
        outputs.append(contentsOf: plan.layers
            .filter { $0.expertsPerLayer > 0 }
            .map {
                RemoteExpectedOutput(
                    relativePath: "packed_experts/" + ($0.path as NSString).lastPathComponent,
                    size: $0.fileSize)
            })
        if let table = plan.ngramTable {
            outputs.append(RemoteExpectedOutput(
                relativePath: (table.path as NSString).lastPathComponent,
                size: table.fileSize))
        }
        return outputs.sorted { $0.relativePath < $1.relativePath }
    }

    static func validateDestinationIntervals(_ copies: [RangeCopy],
                                             outputRoot: String) throws {
        let sorted = try copies.map { copy in
            (try normalizedRelativePath(copy.destinationPath, root: outputRoot), copy)
        }.sorted {
            if $0.0 != $1.0 { return $0.0 < $1.0 }
            return $0.1.destinationOffset < $1.1.destinationOffset
        }
        var previousPath: String?
        var previousEnd: UInt64 = 0
        for (path, copy) in sorted {
            guard copy.destinationOffset <= UInt64.max - copy.destinationSize else {
                throw RepackError.configurationInvalid(
                    detail: "destination range overflows \(path)")
            }
            if previousPath == path, copy.destinationOffset < previousEnd {
                throw RepackError.configurationInvalid(
                    detail: "overlapping destination ranges in \(path)")
            }
            previousPath = path
            previousEnd = copy.destinationOffset + copy.destinationSize
        }
    }

    /// The default domain keeps its pre-v3 spelling: it is hashed into the
    /// fingerprint stored in a download checkpoint, and a mismatch discards the
    /// saved progress. See the vision planner above.
    static func canonicalFingerprint(
        domain: String = "TurboFieldfare.RemoteInstallPlan.v1",
        copies: [CoalescedRangeCopy],
        outputRoot: String,
        rangeChunkBytes: Int,
        layoutMode: String,
        layoutOrderSha256: String?,
        residentIndexSha256: String,
        expectedOutputs: [RemoteExpectedOutput],
        formatVersionMinor: Int = GTurboJSON.versionMinor
    ) throws -> String {
        var writer = FingerprintWriter(domain: domain)
        writer.append(UInt64(GTurboJSON.versionMajor))
        writer.append(UInt64(formatVersionMinor))
        writer.append(UInt64(rangeChunkBytes))
        writer.append(layoutMode)
        writer.append(layoutOrderSha256 ?? "")
        writer.append(residentIndexSha256)
        writer.append(UInt64(expectedOutputs.count))
        for output in expectedOutputs {
            writer.append(output.relativePath)
            writer.append(output.size)
        }
        writer.append(UInt64(copies.count))
        for copy in copies {
            writer.append(copy.id)
            writer.append(copy.shardID.precomposedStringWithCanonicalMapping)
            writer.append(copy.sourceOffset)
            writer.append(copy.size)
            writer.append(UInt64(copy.destinations.count))
            for destination in copy.destinations {
                writer.append(try normalizedRelativePath(
                    destination.destinationPath,
                    root: outputRoot))
                writer.append(destination.destinationOffset)
                writer.append(destination.sourceOffset - copy.sourceOffset)
                writer.append(destination.size)
                if destination.transform != .identity {
                    writer.append(UInt64(destination.transform.rawValue))
                }
            }
        }
        return writer.finalize()
    }

    static func normalizedRelativePath(_ path: String, root: String) throws -> String {
        let normalizedRoot = root.hasSuffix("/") ? String(root.dropLast()) : root
        let normalizedPath = path
        let prefix = normalizedRoot.hasSuffix("/") ? normalizedRoot : normalizedRoot + "/"
        guard normalizedPath.hasPrefix(prefix) else {
            throw RepackError.configurationInvalid(
                detail: "destination \(normalizedPath) is outside partial output \(normalizedRoot)")
        }
        let relative = String(normalizedPath.dropFirst(prefix.count))
            .precomposedStringWithCanonicalMapping
        let components = relative.split(separator: "/", omittingEmptySubsequences: false)
        guard !relative.isEmpty,
              !relative.hasPrefix("/"),
              components.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }) else {
            throw RepackError.configurationInvalid(
                detail: "invalid relative destination path \(relative)")
        }
        return relative
    }

    private static func destinationOrder(_ lhs: RangeCopy, _ rhs: RangeCopy) -> Bool {
        if lhs.destinationPath != rhs.destinationPath {
            return lhs.destinationPath < rhs.destinationPath
        }
        if lhs.destinationOffset != rhs.destinationOffset {
            return lhs.destinationOffset < rhs.destinationOffset
        }
        return lhs.sourceOffset < rhs.sourceOffset
    }
}

private extension ResidentEntry {
    func fileOffsetPath(in plan: ResidentFilePlan) -> String {
        plan.path
    }
}

private struct FingerprintWriter {
    private var stream = Sha256Stream()

    init(domain: String) {
        append(domain)
    }

    mutating func append(_ value: UInt64) {
        var littleEndian = value.littleEndian
        withUnsafeBytes(of: &littleEndian) { stream.update($0) }
    }

    mutating func append(_ value: String) {
        let data = Data(value.utf8)
        append(UInt64(data.count))
        data.withUnsafeBytes { stream.update($0) }
    }

    func finalize() -> String {
        stream.finalizeHexString()
    }
}

private func hashData(_ data: Data) -> String {
    var stream = Sha256Stream()
    data.withUnsafeBytes { stream.update($0) }
    return stream.finalizeHexString()
}
