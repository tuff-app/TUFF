import Foundation
import Darwin
import Metal
import Synchronization

/// Reusable layer allocations. Views remain stable, but their contents are
/// valid only between prepare(layer:) and finish(layer:), or the next
/// preparation. The runner must finish a layer's GPU work before either.
final class DenseLayerStorage {
    struct Slice: Equatable {
        let name: String
        let sourceOffset: UInt64
        let size: UInt64
        let destinationOffset: UInt64
    }
    struct Plan: Equatable {
        let layers: [Int: [Slice]]
        let stagingBytes: UInt64
    }
    /// One layer's read into its buffer.
    private final class Read: Sendable {
        let layer: Int
        let group = DispatchGroup()
        let failure = Mutex<Int32>(0)
        init(layer: Int) { self.layer = layer }
    }
    /// Buffers whole layers take turns in: one is computed while the next
    /// layer is read into the other.
    private static let wholeLayerBuffers = 2
    /// Concurrent reads of whole layers. One at a time leaves most of the SSD idle.
    private static let readers = 4
    private static let readBytes = 4 << 20

    let plan: Plan
    let buffers: [MTLBuffer]
    /// The layers that share each buffer, in the order they run.
    private let turns: [[Int]]
    private var reads: [Read?]
    private let queue = OperationQueue()
    private let fd: Int32
    private let slicesByName: [String: (slice: Slice, buffer: Int)]
    private var preparedLayer: Int?
    private(set) var logicalBytesRead: UInt64 = 0
    /// Page-aligned file range of each layer, when layers are read whole.
    private let spans: [Int: Range<UInt64>]
    private let fileSize: UInt64

    static func layerNumber(_ name: String) -> Int? {
        let prefix = "language_model.model.layers."
        guard name.hasPrefix(prefix) else { return nil }
        let tail = name.dropFirst(prefix.count)
        guard let dot = tail.firstIndex(of: ".") else { return nil }
        return Int(tail[..<dot])
    }

    static func makePlan(index: ResidentIndex, residentLayers: Set<Int>,
                         numLayers: Int, maximumBytes: UInt64) throws -> Plan {
        guard residentLayers.allSatisfy({ $0 >= 0 && $0 < numLayers }) else {
            throw ModelError.indexCorrupt(detail: "invalid resident dense layer")
        }
        var layers: [Int: [Slice]] = [:]
        var maximum: UInt64 = 0
        let grouped = Dictionary(grouping: index.entries.values.filter {
            guard let layer = layerNumber($0.name) else { return false }
            return !residentLayers.contains(layer)
        }, by: { layerNumber($0.name)! })
        for (layer, entries) in grouped {
            guard layer >= 0 && layer < numLayers else {
                throw ModelError.indexCorrupt(detail: "dense layer index out of range")
            }
            // Validate complete tensor ranges with the existing index planner.
            let regions = try ResidentBufferSet.planRegions(
                entries: entries, payloadOffset: index.header.indexSize,
                payloadSize: index.header.residentSize,
                maximumLength: 1, hardMaximumLength: maximumBytes)
            var slices: [Slice] = []
            var cursor: UInt64 = 0
            for region in regions {
                let rounded = cursor.addingReportingOverflow(255)
                guard !rounded.overflow else { throw ModelError.residentBufferWrapFailed }
                cursor = rounded.partialValue / 256 * 256
                let end = cursor.addingReportingOverflow(region.size)
                guard !end.overflow, end.partialValue <= maximumBytes else {
                    throw ModelError.indexCorrupt(detail: "dense layer staging exceeds buffer limit")
                }
                for name in region.tensorNames {
                    slices.append(Slice(name: name, sourceOffset: region.fileOffset,
                                        size: region.size, destinationOffset: cursor))
                }
                cursor = end.partialValue
            }
            layers[layer] = slices
            maximum = max(maximum, cursor)
        }
        return Plan(layers: layers, stagingBytes: maximum)
    }

    /// The same plan for a file that stores each layer in one piece: a layer is
    /// one range, copied as it is, page by page. Only aligned reads skip the
    /// file cache, which would push out the layers that stay. A page shared by
    /// two neighbours is read with both. Nil if a layer has other tensors
    /// inside it or does not fit in a buffer.
    static func wholeLayers(_ plan: Plan, maximumBytes: UInt64) -> (plan: Plan, spans: [Int: Range<UInt64>])? {
        let page = UInt64(getpagesize())
        var spans: [Int: Range<UInt64>] = [:], layers: [Int: [Slice]] = [:], exact: [Range<UInt64>] = []
        for (layer, slices) in plan.layers {
            guard let first = slices.map(\.sourceOffset).min(),
                  let end = slices.map({ $0.sourceOffset + $0.size }).max() else { continue }
            let start = first / page * page
            exact.append(first..<end)
            let span = start..<((end + page - 1) / page * page)
            // No more than mapping the tensors would take, as Auto assumes.
            let mapped = Dictionary(slices.map { ($0.sourceOffset, $0.size) }, uniquingKeysWith: max).reduce(UInt64(0)) {
                $0 + ($1.key + $1.value + page - 1) / page * page - $1.key / page * page
            }
            guard span.upperBound - span.lowerBound <= mapped else { return nil }
            spans[layer] = span
            layers[layer] = slices.map {
                Slice(name: $0.name, sourceOffset: $0.sourceOffset, size: $0.size,
                      destinationOffset: $0.sourceOffset - start)
            }
        }
        exact.sort { $0.lowerBound < $1.lowerBound }
        guard zip(exact, exact.dropFirst()).allSatisfy({ $0.upperBound <= $1.lowerBound }) else { return nil }
        let staging = spans.values.map { $0.upperBound - $0.lowerBound }.max() ?? 0
        guard staging <= maximumBytes else { return nil }
        return (Plan(layers: layers, stagingBytes: staging), spans)
    }

    /// How many staging buffers a plan gets.
    static func bufferCount(_ plan: Plan, whole: Bool) -> Int {
        whole ? min(wholeLayerBuffers, plan.layers.count) : 1
    }

    init(index: ResidentIndex, residentLayers: Set<Int>, numLayers: Int,
         device: MTLDevice, fileDescriptor: Int32, readsWholeLayers: Bool = false) throws {
        let packed = try Self.makePlan(index: index, residentLayers: residentLayers,
                                       numLayers: numLayers,
                                       maximumBytes: UInt64(device.maxBufferLength))
        let whole = readsWholeLayers ? Self.wholeLayers(packed, maximumBytes: UInt64(device.maxBufferLength)) : nil
        (plan, spans) = whole ?? (packed, [:])
        guard plan.stagingBytes > 0 else { throw ModelError.residentBufferWrapFailed }
        let layers = plan.layers.keys.sorted(), stagingBytes = Int(plan.stagingBytes)
        let count = Self.bufferCount(plan, whole: whole != nil)
        fileSize = index.header.indexSize + index.header.residentSize
        turns = (0..<count).map { first in stride(from: first, to: layers.count, by: count).map { layers[$0] } }
        buffers = try turns.map { _ in
            guard let allocation = device.makeBuffer(length: stagingBytes, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            allocation.label = "dense.layer-staging"
            return allocation
        }
        reads = turns.map { _ in nil }
        queue.name = "tuff.dense-layer-reads"
        queue.maxConcurrentOperationCount = Self.readers
        queue.qualityOfService = .userInitiated
        var named: [String: (slice: Slice, buffer: Int)] = [:]
        for (index, layers) in turns.enumerated() {
            for layer in layers { for slice in plan.layers[layer]! { named[slice.name] = (slice, index) } }
        }
        slicesByName = named
        fd = fcntl(fileDescriptor, F_DUPFD_CLOEXEC, 0)
        guard fd >= 0 else { throw ModelError.posixFailed(call: "dup dense weights", errno: errno) }
        // Staging already owns a bounded copy. A second file-system cache
        // of a large streamed payload can displace other apps into swap.
        if index.header.residentSize > ProcessInfo.processInfo.physicalMemory / 4 {
            _ = fcntl(fd, F_NOCACHE, 1)
        }
    }

    deinit {
        for read in reads { read?.group.wait() }
        close(fd)
    }

    func resolve(_ name: String) -> ResidentBufferSet.ResolvedEntry? {
        guard let (slice, buffer) = slicesByName[name] else { return nil }
        return .init(buffer: buffers[buffer],
                     regionFileOffset: slice.sourceOffset, bufferOffset: slice.destinationOffset)
    }

    /// Whether `prepare` would return at once.
    func isReady(layer: Int) -> Bool {
        guard spans[layer] != nil, let index = bufferIndex(layer) else { return plan.layers[layer] == nil }
        guard let read = reads[index], read.layer == layer else { return false }
        return read.group.wait(timeout: .now()) == .success
    }

    func prepare(layer: Int) throws {
        if let span = spans[layer], let index = bufferIndex(layer) {
            try Task.checkCancellation()
            let read = start(layer, span: span, into: index)
            read.group.wait()
            let code = read.failure.withLock { $0 }
            guard code == 0 else {
                reads[index] = nil
                throw ModelError.posixFailed(call: "pread dense layer", errno: code)
            }
            return
        }
        guard preparedLayer != layer, let slices = plan.layers[layer] else { return }
        preparedLayer = nil
        for slice in slices {
            var done: UInt64 = 0
            while done < slice.size {
                try Task.checkCancellation()
                let count = Int(min(slice.size - done, 1 << 20))
                let result = pread(fd, buffers[0].contents().advanced(by: Int(slice.destinationOffset + done)),
                                   count, off_t(slice.sourceOffset + done))
                if result < 0 && errno == EINTR { continue }
                guard result > 0 else {
                    throw ModelError.posixFailed(call: "pread dense layer", errno: result == 0 ? EIO : errno)
                }
                done += UInt64(result)
                logicalBytesRead &+= UInt64(result)
            }
        }
        preparedLayer = layer
    }

    /// The GPU is done with a whole layer, so its buffer takes the next one.
    /// After the last layer that is the first of the next pass.
    func finish(layer: Int) {
        guard spans[layer] != nil, let index = bufferIndex(layer), reads[index]?.layer == layer,
              let turn = turns[index].firstIndex(of: layer) else { return }
        let next = turns[index][(turn + 1) % turns[index].count]
        if let span = spans[next] { _ = start(next, span: span, into: index) }
    }

    private func bufferIndex(_ layer: Int) -> Int? { turns.firstIndex { $0.contains(layer) } }

    /// Reads a layer into its buffer unless it is there or on its way.
    private func start(_ layer: Int, span: Range<UInt64>, into index: Int) -> Read {
        if let read = reads[index] {
            if read.layer == layer { return read }
            read.group.wait()
        }
        let read = Read(layer: layer), descriptor = fd, fileSize = fileSize, total = Int(span.upperBound - span.lowerBound)
        nonisolated(unsafe) let buffer = buffers[index]
        for start in stride(from: 0, to: total, by: Self.readBytes) {
            read.group.enter()
            queue.addOperation {
                defer { read.group.leave() }
                var at = start
                let end = min(total, start + Self.readBytes)
                while at < end {
                    let result = pread(descriptor, buffer.contents() + at, end - at, off_t(span.lowerBound) + off_t(at))
                    if result < 0 && errno == EINTR { continue }
                    // The last layer's final page can run past the end of the file.
                    if result == 0, UInt64(at) + span.lowerBound >= fileSize { return }
                    guard result > 0 else {
                        let code = result == 0 ? EIO : errno
                        read.failure.withLock { $0 = code }
                        return
                    }
                    at += result
                }
            }
        }
        reads[index] = read
        logicalBytesRead &+= UInt64(total)
        return read
    }
}
