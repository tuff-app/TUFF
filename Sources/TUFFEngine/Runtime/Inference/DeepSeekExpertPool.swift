import Darwin
import Foundation
import Metal
import TUFFInferenceTypes

/// Routed experts for a Mac whose memory they outgrow many times over.
///
/// The per-layer slot cache keeps at least one token's experts for every
/// layer. For DeepSeek V4.1 that is 4.5 GB of buffers on top of 6.6 GB of
/// resident weights, most of it holding experts that will not be asked for
/// again before they are replaced. This pool is a handful of buffers shared by
/// all layers: a layer's experts are read, used, and overwritten a layer or
/// two later. Reads skip the file cache, which would otherwise push out the
/// resident weights every token needs.
///
/// A batch's buffers are pinned from `begin` to `release`. A batch can be
/// started while the one before it is still in use, up to `capacity` experts
/// between them. A prompt block, which wants more experts than there are
/// buffers, reads them as a stream instead: each buffer the GPU is done with
/// starts the next read at once, so the SSD waits for neither the CPU nor the
/// other experts.
final class DeepSeekExpertPool: @unchecked Sendable {
    /// Experts being read or in use.
    final class Batch: @unchecked Sendable {
        let layer: Int
        let experts: [Int]
        fileprivate let slots: [Int]
        fileprivate let group = DispatchGroup()
        fileprivate let lock = NSLock()
        fileprivate var failure: Error?
        fileprivate init(layer: Int, experts: [Int], slots: [Int]) {
            self.layer = layer
            self.experts = experts
            self.slots = slots
        }
    }

    /// The experts of one layer, read in order as buffers come free.
    final class Stream: @unchecked Sendable {
        fileprivate let layer: Int
        fileprivate let experts: [Int]
        /// The buffer of each expert started, nil once it is let go.
        fileprivate var slots: [Int?] = []
        fileprivate var partsLeft: [Int] = []
        fileprivate var taken = 0
        fileprivate var stopped = false
        fileprivate var failure: Error?
        fileprivate init(layer: Int, experts: [Int]) {
            self.layer = layer
            self.experts = experts
        }
    }

    private struct Slot {
        let pointer: UnsafeMutableRawPointer
        let buffer: MTLBuffer
        var layer = -1
        var expert = -1
        var lastUse = 0
        var pins = 0
    }

    private struct LayerFile {
        let descriptor: Int32
        let offsets: [UInt64]
        let bytes: Int
    }

    /// Concurrent reads. One read at a time leaves most of the SSD idle.
    private static let readers = 12
    /// Bytes per read.
    private static let readBytes = 4 << 20

    let capacity: Int
    private let model: Model
    private let slotBytes: Int
    private var slots: [Slot] = []
    private var files: [LayerFile?]
    private var clock = 0
    /// Guards the slots and the stream, which the GPU's completion handlers
    /// and the reads also change.
    private let state = NSCondition()
    private var stream: Stream?
    private let queue = OperationQueue()
    private let metricsLock = NSLock()
    private var metrics = ExpertReadMetrics()
    var readMetrics: ExpertReadMetrics {
        metricsLock.lock(); defer { metricsLock.unlock() }
        return metrics
    }
    var allocatedBytes: Int { capacity * slotBytes }

    init(model: Model, device: MTLDevice, capacity: Int) throws {
        self.model = model
        self.capacity = capacity
        files = Array(repeating: nil, count: model.config.numLayers)
        queue.name = "tuff.deepseek.expert-reads"
        queue.maxConcurrentOperationCount = Self.readers
        queue.qualityOfService = .userInitiated
        let page = Int(getpagesize())
        slotBytes = (Int(model.packedExpertsLayout.expertStride) + page - 1) / page * page
        for index in 0..<capacity {
            var raw: UnsafeMutableRawPointer?
            guard posix_memalign(&raw, page, slotBytes) == 0, let pointer = raw else {
                throw ModelError.residentBufferWrapFailed
            }
            nonisolated(unsafe) let owned = pointer
            guard let buffer = device.makeBuffer(bytesNoCopy: pointer, length: slotBytes,
                                                 options: .storageModeShared,
                                                 deallocator: { _, _ in free(owned) }) else {
                free(pointer)
                throw ModelError.residentBufferWrapFailed
            }
            buffer.label = "deepseek.expert.\(index)"
            slots.append(Slot(pointer: pointer, buffer: buffer))
        }
    }

    deinit {
        // Reads hold the pool, so none is running.
        for file in files { if let file { close(file.descriptor) } }
    }

    private func file(_ layer: Int) throws -> LayerFile {
        if let file = files[layer] { return file }
        let descriptor = try model.openVerifiedExpertFile(layer: layer)
        _ = fcntl(descriptor, F_NOCACHE, 1)
        _ = fcntl(descriptor, F_RDAHEAD, 0)
        let experts = model.packedExpertsLayout.layers[layer].experts
        let file = LayerFile(descriptor: descriptor, offsets: experts.map(\.offset),
                             bytes: Int(experts[0].size))
        files[layer] = file
        return file
    }

    /// Starts reading the experts of one layer that are not already here.
    /// Called from the runner only; never more than `capacity` pinned at once.
    func begin(layer: Int, experts: [Int]) throws -> Batch {
        let file = try file(layer)
        state.lock(); defer { state.unlock() }
        clock += 1
        var chosen: [Int] = [], misses: [(slot: Int, expert: Int)] = []
        for expert in experts {
            if let hit = slots.firstIndex(where: { $0.layer == layer && $0.expert == expert }) {
                chosen.append(hit)
            } else {
                guard let slot = slots.indices.filter({ slots[$0].pins == 0 })
                    .min(by: { slots[$0].lastUse < slots[$1].lastUse }) else {
                    for slot in chosen { slots[slot].pins -= 1 }
                    // Nothing has been read into the slots claimed here.
                    for miss in misses { slots[miss.slot].layer = -1 }
                    throw ModelError.indexCorrupt(detail:
                        "DeepSeek expert pool of \(capacity) is too small for \(experts.count) more experts")
                }
                slots[slot].layer = layer
                slots[slot].expert = expert
                chosen.append(slot)
                misses.append((slot, expert))
            }
            slots[chosen[chosen.count - 1]].pins += 1
            slots[chosen[chosen.count - 1]].lastUse = clock
        }
        metricsLock.lock()
        metrics.demandRequests += UInt64(experts.count)
        metricsLock.unlock()
        let batch = Batch(layer: layer, experts: experts, slots: chosen)
        for miss in misses {
            nonisolated(unsafe) let target = slots[miss.slot].pointer
            let base = file.offsets[miss.expert]
            var start = 0
            while start < file.bytes {
                let at = start, count = min(Self.readBytes, file.bytes - start)
                batch.group.enter()
                queue.addOperation { [self] in
                    defer { batch.group.leave() }
                    do {
                        try Self.read(file.descriptor, into: target + at, offset: base + UInt64(at), count: count)
                        record(reads: at == 0 ? 1 : 0, bytes: count)
                    } catch {
                        batch.lock.lock()
                        if batch.failure == nil { batch.failure = error }
                        batch.lock.unlock()
                    }
                }
                start += count
            }
        }
        return batch
    }

    /// Waits for a batch's reads and returns its experts in the order asked for.
    func wait(_ batch: Batch) throws -> [MTLBuffer] {
        batch.group.wait()
        if let failure = batch.failure {
            // What the failed read left behind must not be taken for an expert.
            state.lock()
            for slot in batch.slots { slots[slot].layer = -1 }
            state.unlock()
            release(batch)
            throw failure
        }
        state.lock(); defer { state.unlock() }
        return batch.slots.map { slots[$0].buffer }
    }

    /// Lets a batch's buffers be overwritten. Only once the GPU is done with them.
    func release(_ batch: Batch) {
        batch.group.wait()
        state.lock(); defer { state.unlock() }
        for slot in batch.slots { slots[slot].pins -= 1 }
    }

    // MARK: Streams

    /// Starts reading a layer's experts, as many as there are buffers for.
    /// The stream before it must have been finished.
    func start(layer: Int, experts: [Int]) throws -> Stream {
        _ = try file(layer)
        let stream = Stream(layer: layer, experts: experts)
        state.lock(); defer { state.unlock() }
        self.stream = stream
        metricsLock.lock()
        metrics.demandRequests += UInt64(experts.count)
        metricsLock.unlock()
        fill(stream)
        return stream
    }

    /// Waits for the next expert, and returns it with those after it that have
    /// also arrived, up to `limit`.
    func next(_ stream: Stream, limit: Int) throws -> (range: Range<Int>, buffers: [MTLBuffer]) {
        state.lock(); defer { state.unlock() }
        let first = stream.taken
        func arrived(_ index: Int) -> Bool { index < stream.partsLeft.count && stream.partsLeft[index] == 0 }
        while stream.failure == nil, !arrived(first) { state.wait() }
        if let failure = stream.failure { throw failure }
        while stream.taken < first + limit, arrived(stream.taken) { stream.taken += 1 }
        let range = first..<stream.taken
        return (range, range.map { slots[stream.slots[$0]!].buffer })
    }

    /// Hands the buffers of `range` to the next experts. Only once the GPU is
    /// done with them.
    func release(_ stream: Stream, _ range: Range<Int>) {
        state.lock(); defer { state.unlock() }
        letGo(stream, range)
        fill(stream)
    }

    /// Ends a stream, whether or not it was read to its end. The GPU must be
    /// done with every buffer it gave out.
    func finish(_ stream: Stream) {
        state.lock(); defer { state.unlock() }
        stream.stopped = true
        while stream.partsLeft.contains(where: { $0 > 0 }) { state.wait() }
        letGo(stream, stream.slots.indices)
        if self.stream === stream { self.stream = nil }
    }

    /// `state` is held.
    private func letGo(_ stream: Stream, _ range: Range<Int>) {
        for index in range {
            guard let slot = stream.slots[index] else { continue }
            slots[slot].pins -= 1
            stream.slots[index] = nil
        }
    }

    /// Starts the reads there are buffers for. `state` is held.
    private func fill(_ stream: Stream) {
        guard !stream.stopped, stream.failure == nil, let file = files[stream.layer] else { return }
        while stream.slots.count < stream.experts.count {
            let index = stream.slots.count, expert = stream.experts[index]
            let hit = slots.firstIndex { $0.layer == stream.layer && $0.expert == expert }
            guard let slot = hit ?? slots.indices.filter({ slots[$0].pins == 0 })
                .min(by: { slots[$0].lastUse < slots[$1].lastUse }) else { return }
            clock += 1
            slots[slot].pins += 1
            slots[slot].lastUse = clock
            slots[slot].layer = stream.layer
            slots[slot].expert = expert
            stream.slots.append(slot)
            stream.partsLeft.append(hit == nil ? (file.bytes + Self.readBytes - 1) / Self.readBytes : 0)
            guard hit == nil else { continue }
            nonisolated(unsafe) let target = slots[slot].pointer
            for at in Swift.stride(from: 0, to: file.bytes, by: Self.readBytes) {
                let count = min(Self.readBytes, file.bytes - at)
                queue.addOperation { [self] in
                    var failure: Error?
                    do {
                        try Self.read(file.descriptor, into: target + at,
                                      offset: file.offsets[expert] + UInt64(at), count: count)
                        record(reads: at == 0 ? 1 : 0, bytes: count)
                    } catch { failure = error }
                    state.lock(); defer { state.unlock() }
                    stream.partsLeft[index] -= 1
                    if let failure {
                        // What a failed read left behind must not be taken for an expert.
                        slots[slot].layer = -1
                        if stream.failure == nil { stream.failure = failure }
                    }
                    if failure != nil || stream.partsLeft[index] == 0 { state.broadcast() }
                }
            }
        }
    }

    private func record(reads: Int, bytes: Int) {
        metricsLock.lock()
        metrics.demandReads += UInt64(reads)
        metrics.demandBytes += UInt64(bytes)
        metricsLock.unlock()
    }

    private static func read(_ descriptor: Int32, into target: UnsafeMutableRawPointer,
                             offset: UInt64, count: Int) throws {
        var done = 0
        while done < count {
            let bytes = pread(descriptor, target + done, count - done, off_t(offset) + off_t(done))
            if bytes < 0 {
                if errno == EINTR { continue }
                throw StreamerError.preadFailed(errno: errno)
            }
            guard bytes > 0 else {
                throw StreamerError.sizeMismatch(expected: UInt64(count), actual: UInt64(done))
            }
            done += bytes
        }
    }
}
