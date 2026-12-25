import Foundation
import Darwin

/// Row reader for Qwen4-Exp's n-gram per-layer-embedding table.
///
/// The table is 29.80 GiB in the pinned checkpoint — an order of magnitude
/// more than every other resident tensor combined — while one token reads
/// sixteen of its 320 million rows. It is neither resident nor slot-cached.
///
/// Rows are read with `pread`, avoiding a mapping of the entire table. A small
/// bounded cache retains dequantized rows: image-pad runs and repeated text
/// otherwise issue the same scattered reads and dequantization again and again.
/// The reader belongs to one serial runner.
///
/// Weight, scale and bias sit in three separate regions per shard, so a row is
/// three reads. Interleaving them at repack time would make it one, but that
/// needs a strided scatter the range copier cannot express.
final class NgramTableReader {

    struct Shard {
        let rowStart: UInt64
        let rowCount: UInt64
        let weightOffset: UInt64
        let scaleOffset: UInt64
        let biasOffset: UInt64
    }

    /// Quantized values per row.
    let rowWidth: Int
    /// Values sharing one scale and bias.
    let groupSize: Int
    let rowCount: UInt64
    private let shards: [Shard]
    private let descriptor: Int32
    private let path: String
    private let cacheCapacity = 4_096
    private var rowCache: [Int64: [Float16]] = [:]
    private var cacheOrder: [Int64] = []
    private var nextEviction = 0
    private(set) var physicalRowReads = 0

    /// Bytes of packed weight in one row: two 4-bit values per byte.
    private var packedBytesPerRow: Int { rowWidth / 2 }
    /// Scale and bias values in one row.
    private var groupsPerRow: Int { rowWidth / groupSize }

    init(fileURL: URL,
         rowWidth: Int,
         groupSize: Int,
         rowCount: UInt64,
         shards: [Shard],
         bypassesFileCache: Bool = false) throws {
        precondition(rowWidth > 0 && groupSize > 0)
        guard rowWidth % groupSize == 0 else {
            throw ModelError.indexCorrupt(detail:
                "n-gram row width \(rowWidth) is not a multiple of \(groupSize)")
        }
        guard rowWidth.isMultiple(of: 2) else {
            throw ModelError.indexCorrupt(detail:
                "n-gram row width \(rowWidth) does not pack into whole bytes")
        }
        guard !shards.isEmpty else {
            throw ModelError.indexCorrupt(detail: "n-gram table has no shards")
        }
        // Contiguous and ordered, or a global row cannot be resolved to one.
        var expected: UInt64 = 0
        for shard in shards {
            guard shard.rowStart == expected, shard.rowCount > 0 else {
                throw ModelError.indexCorrupt(detail:
                    "n-gram shards must be positive, contiguous and ordered")
            }
            expected += shard.rowCount
        }
        guard expected == rowCount else {
            throw ModelError.indexCorrupt(detail:
                "n-gram shards cover \(expected) rows, manifest says \(rowCount)")
        }

        let fd = open(fileURL.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else {
            throw ModelError.posixFailed(call: "open(\(fileURL.path))",
                                         errno: errno)
        }
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else {
            close(fd)
            throw ModelError.indexCorrupt(detail:
                "the n-gram table is not a regular file")
        }
        self.descriptor = fd
        self.path = fileURL.path
        self.rowWidth = rowWidth
        self.groupSize = groupSize
        self.rowCount = rowCount
        self.shards = shards
        // Random access by construction: the rows a token wants are scattered
        // by a hash, so read-ahead would only evict what the next token needs.
        _ = posix_fadvise_random(fd)
        // Each row brings a page or more into the file cache, several GB for a
        // long prompt, and hardly ever is one of them wanted again.
        if bypassesFileCache { _ = fcntl(fd, F_NOCACHE, 1) }
    }

    /// Reads that go to the SSD together when there are many. One per core
    /// leaves more than half of it idle.
    private static let readers = 32

    private static func forEach(_ count: Int, _ body: (Int) -> Void) {
        guard count > 1_024 else { return DispatchQueue.concurrentPerform(iterations: count, execute: body) }
        withoutActuallyEscaping(body) { body in
            nonisolated(unsafe) let body = body
            let group = DispatchGroup()
            for reader in 0..<readers {
                DispatchQueue.global(qos: .userInitiated).async(group: group) {
                    for index in stride(from: reader, to: count, by: readers) { body(index) }
                }
            }
            group.wait()
        }
    }

    deinit { close(descriptor) }

    /// The shard holding `row`, found by binary search over the ordered spans.
    private func shardIndex(for row: UInt64) throws -> Int {
        var low = 0
        var high = shards.count - 1
        while low <= high {
            let mid = (low + high) / 2
            let shard = shards[mid]
            if row < shard.rowStart {
                high = mid - 1
            } else if row >= shard.rowStart + shard.rowCount {
                low = mid + 1
            } else {
                return mid
            }
        }
        throw ModelError.indexCorrupt(detail:
            "n-gram row \(row) is outside the table's \(rowCount) rows")
    }

    /// Static so concurrent reads share only the descriptor and path.
    private static func read(descriptor: Int32, path: String,
                             into buffer: UnsafeMutableRawPointer,
                             count: Int,
                             offset: UInt64) throws {
        var read = 0
        while read < count {
            let n = pread(descriptor,
                          buffer.advanced(by: read),
                          count - read,
                          off_t(offset) + off_t(read))
            if n < 0 {
                if errno == EINTR { continue }
                throw ModelError.posixFailed(call: "pread(\(path))", errno: errno)
            }
            guard n > 0 else {
                throw ModelError.indexCorrupt(detail:
                    "the n-gram table ended early at offset \(offset)")
            }
            read += n
        }
    }

    /// Dequantize the rows `rows` names, concatenated in order, into
    /// `rows.count * rowWidth` values.
    ///
    /// A token's rows are scattered by a hash, so each one is a cold read in
    /// a different part of the file, and each row is three reads (weight,
    /// scales, biases). Issued one after another they cost a token about
    /// 8 ms on a 16 GB M2; issued together the SSD serves them in about the
    /// time of one.
    func embedding(rows: [Int64]) throws -> [Float16] {
        var out = [Float16](repeating: 0, count: rows.count * rowWidth)
        let auxBytes = groupsPerRow * MemoryLayout<UInt16>.size
        let recordBytes = packedBytesPerRow + 2 * auxBytes

        // Rows not cached, each once, with where its three regions live.
        // Cached rows are copied out now: caching the new ones below can
        // evict them when a prompt chunk asks for more rows than it holds.
        var missing: [Int64] = []
        var offsets: [(weight: UInt64, scale: UInt64, bias: UInt64)] = []
        var missingSlots: [Int64: [Int]] = [:]
        for (slot, row) in rows.enumerated() {
            guard row >= 0, UInt64(row) < rowCount else {
                throw ModelError.indexCorrupt(detail:
                    "n-gram row \(row) is outside the table")
            }
            if let cached = rowCache[row] {
                out.replaceSubrange((slot * rowWidth)..<((slot + 1) * rowWidth), with: cached)
                continue
            }
            guard missingSlots[row] == nil else {
                missingSlots[row]!.append(slot)
                continue
            }
            missingSlots[row] = [slot]
            let shard = shards[try shardIndex(for: UInt64(row))]
            let local = UInt64(row) - shard.rowStart
            missing.append(row)
            offsets.append((shard.weightOffset + local * UInt64(packedBytesPerRow),
                            shard.scaleOffset + local * UInt64(auxBytes),
                            shard.biasOffset + local * UInt64(auxBytes)))
        }

        var records = [UInt8](repeating: 0, count: missing.count * recordBytes)
        if !missing.isEmpty {
            let failure = FirstError()
            let (descriptor, path, packedBytes) = (descriptor, path, packedBytesPerRow)
            let offsets = offsets
            records.withUnsafeMutableBytes { raw in
                nonisolated(unsafe) let base = raw.baseAddress!
                Self.forEach(missing.count * 3) { index in
                    let record = index / 3
                    let part = index % 3
                    let target = base.advanced(by: record * recordBytes
                        + (part == 0 ? 0 : packedBytes + (part - 1) * auxBytes))
                    let offset = part == 0 ? offsets[record].weight
                        : part == 1 ? offsets[record].scale : offsets[record].bias
                    do {
                        try Self.read(descriptor: descriptor, path: path, into: target,
                                      count: part == 0 ? packedBytes : auxBytes, offset: offset)
                    } catch {
                        failure.record(error)
                    }
                }
            }
            if let error = failure.error { throw error }
        }

        for (index, row) in missing.enumerated() {
            let record = index * recordBytes
            var values = [Float16](repeating: 0, count: rowWidth)
            for i in 0..<rowWidth {
                let byte = records[record + (i >> 1)]
                let nibble = (i & 1) == 0 ? (byte & 0x0F) : (byte >> 4)
                let group = i / groupSize
                let scaleAt = record + packedBytesPerRow + group * 2
                let biasAt = record + packedBytesPerRow + auxBytes + group * 2
                let scale = Quantization.bf16ToFloat(
                    UInt16(records[scaleAt]) | UInt16(records[scaleAt + 1]) << 8)
                let bias = Quantization.bf16ToFloat(
                    UInt16(records[biasAt]) | UInt16(records[biasAt + 1]) << 8)
                values[i] = Float16(Float(nibble) * scale + bias)
            }
            physicalRowReads += 1
            if cacheOrder.count == cacheCapacity {
                rowCache.removeValue(forKey: cacheOrder[nextEviction])
                cacheOrder[nextEviction] = row
                nextEviction = (nextEviction + 1) % cacheCapacity
            } else {
                cacheOrder.append(row)
            }
            rowCache[row] = values
            for slot in missingSlots[row]! {
                out.replaceSubrange((slot * rowWidth)..<((slot + 1) * rowWidth), with: values)
            }
        }
        return out
    }
}

/// `posix_fadvise` is not exposed on Darwin; the equivalent is an `fcntl` that
/// turns read-ahead off, which is what random access wants.
// F_RDAHEAD takes the integer value itself; a pointer would enable read-ahead.
private func posix_fadvise_random(_ fd: Int32) -> Int32 {
    return fcntl(fd, F_RDAHEAD, 0)
}

/// The first error from a set of concurrent reads.
private final class FirstError: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: (any Error)?
    func record(_ error: any Error) {
        lock.lock(); defer { lock.unlock() }
        if stored == nil { stored = error }
    }
    var error: (any Error)? {
        lock.lock(); defer { lock.unlock() }
        return stored
    }
}
