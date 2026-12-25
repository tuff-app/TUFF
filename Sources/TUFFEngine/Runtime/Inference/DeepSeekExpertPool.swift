import Darwin
import Foundation
import Metal
import Synchronization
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
        fileprivate let reads: [Read]
        fileprivate init(layer: Int, experts: [Int], slots: [Int], reads: [Read]) {
            self.layer = layer
            self.experts = experts
            self.slots = slots
            self.reads = reads
        }
    }

    /// One expert on its way into a slot.
    fileprivate final class Read: Sendable {
        /// Reads are done in about the order they are started.
        let order: Int
        let group = DispatchGroup()
        let state = Mutex<(failure: Error?, dropped: Bool)>((nil, false))
        var isRunning: Bool { group.wait(timeout: .now()) == .timedOut }
        init(order: Int) { self.order = order }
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
        /// The read that filled it, or is filling it.
        var read: Read?
    }

    struct LayerFile {
        let descriptor: Int32
        let offsets: [UInt64]
        let bytes: Int
    }

    /// Concurrent reads. One read at a time leaves most of the SSD idle; more
    /// than it needs delays the first expert and reads more of wrong guesses.
    private static let readers = 6
    /// Bytes per read.
    private static let readBytes = 2 << 20

    let capacity: Int
    /// Nil when every layer's file was given.
    private let model: Model?
    private let slotBytes: Int
    private var slots: [Slot] = []
    private var files: [LayerFile?]
    /// Slots pinned for `guess`.
    private var guessed: [Int] = []
    /// Demand frequency per `(layer, expert)` for LFU-LRU eviction, halved
    /// periodically so topic shifts displace stale hot experts.
    private var counts: [[UInt16]]
    private var totalDemandSelections = 0
    private static let decayInterval = 40 * 6 * 512
    private var lookaheadIssued = 0
    private var lookaheadHits = 0
    private var clock = 0
    private var started = 0
    /// Guards the slots and the stream, which the GPU's completion handlers
    /// and the reads also change.
    private let state = NSCondition()
    private let queue = OperationQueue()
    private let metricsLock = NSLock()
    private var metrics = ExpertReadMetrics()
    var readMetrics: ExpertReadMetrics {
        metricsLock.lock(); defer { metricsLock.unlock() }
        return metrics
    }
    var allocatedBytes: Int { capacity * slotBytes }
    var lookaheadStats: (precision: Double, readsIssued: Int) {
        state.lock(); defer { state.unlock() }
        let precision = lookaheadIssued > 0 ? Double(lookaheadHits) / Double(lookaheadIssued) : 0
        return (precision, lookaheadIssued)
    }

    convenience init(model: Model, device: MTLDevice, capacity: Int) throws {
        try self.init(model: model, files: Array(repeating: nil, count: model.config.numLayers),
                      experts: model.config.numExperts, expertBytes: Int(model.packedExpertsLayout.expertStride),
                      device: device, capacity: capacity)
    }

    /// A pool over other files, which it closes once this returns without an error.
    convenience init(files: [LayerFile], device: MTLDevice, capacity: Int) throws {
        try self.init(model: nil, files: files, experts: files.map(\.offsets.count).max() ?? 0,
                      expertBytes: files.map(\.bytes).max() ?? 0, device: device, capacity: capacity)
    }

    private init(model: Model?, files: [LayerFile?], experts: Int, expertBytes: Int, device: MTLDevice,
                 capacity: Int) throws {
        self.model = model
        self.capacity = capacity
        counts = Array(repeating: Array(repeating: 0, count: experts), count: files.count)
        queue.name = "tuff.deepseek.expert-reads"
        queue.maxConcurrentOperationCount = Self.readers
        queue.qualityOfService = .userInitiated
        let page = Int(getpagesize())
        slotBytes = (expertBytes + page - 1) / page * page
        self.files = Array(repeating: nil, count: files.count)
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
        // Last, so a failed `init` leaves the descriptors to the caller.
        self.files = files
    }

    deinit {
        // Reads hold the pool, so none is running.
        for file in files { if let file { close(file.descriptor) } }
    }

    private func file(_ layer: Int) throws -> LayerFile {
        if let file = files[layer] { return file }
        guard let model else { throw ModelError.indexCorrupt(detail: "no expert file for layer \(layer)") }
        let descriptor = try model.openVerifiedExpertFile(layer: layer)
        _ = fcntl(descriptor, F_NOCACHE, 1)
        _ = fcntl(descriptor, F_RDAHEAD, 0)
        let experts = model.packedExpertsLayout.layers[layer].experts
        let file = LayerFile(descriptor: descriptor, offsets: experts.map(\.offset),
                             bytes: Int(experts[0].size))
        files[layer] = file
        return file
    }

    /// Starts reading experts `layer` will probably ask for, likeliest first.
    /// Its `begin` takes over the right ones and drops the others, so a wrong
    /// guess costs SSD time and nothing else. Called from the runner only.
    func guess(layer: Int, experts: [Int]) throws {
        let file = try file(layer)
        state.lock(); defer { state.unlock() }
        dropGuesses(except: nil)
        clock += 1
        for expert in experts where slot(layer: layer, expert: expert) == nil {
            guard let slot = freeSlot(), slots[slot].read?.isRunning != true else { return }
            slots[slot].pins += 1
            guessed.append(slot)
            lookaheadIssued += 1
            start(file, layer: layer, expert: expert, slot: slot, guess: true)
        }
    }

    /// `state` is held.
    private func dropGuesses(except wanted: (layer: Int, experts: [Int])?) {
        for slot in guessed {
            slots[slot].pins -= 1
            if let wanted, slots[slot].layer == wanted.layer, wanted.experts.contains(slots[slot].expert) {
                lookaheadHits += 1
                continue
            }
            guard let read = slots[slot].read else { continue }
            // A read that failed must not be taken for an expert either.
            if read.isRunning || read.state.withLock({ $0.failure != nil }) { slots[slot].layer = -1 }
            read.state.withLock { $0.dropped = true }
        }
        guessed.removeAll()
    }

    private func slot(layer: Int, expert: Int) -> Int? {
        slots.firstIndex { $0.layer == layer && $0.expert == expert }
    }

    /// The least frequently used slot nobody holds (empty slots first, ties
    /// broken by least recently used); one still being read into for a dropped
    /// guess only if there is no other.
    private func freeSlot() -> Int? {
        func rank(_ index: Int) -> (Int, Int, Int) {
            let entry = slots[index]
            let running = entry.read?.isRunning == true ? 1 : 0
            if entry.layer < 0 { return (running, -1, entry.lastUse) }
            return (running, Int(counts[entry.layer][entry.expert]), entry.lastUse)
        }
        return slots.indices.filter { slots[$0].pins == 0 }.min { rank($0) < rank($1) }
    }

    /// `state` is held.
    private func noteDemand(layer: Int, experts: [Int]) {
        for expert in experts {
            let current = counts[layer][expert]
            if current < UInt16.max { counts[layer][expert] = current + 1 }
        }
        totalDemandSelections += experts.count
        if totalDemandSelections >= Self.decayInterval {
            totalDemandSelections = 0
            for l in counts.indices {
                for e in counts[l].indices { counts[l][e] >>= 1 }
            }
        }
    }

    private func start(_ file: LayerFile, layer: Int, expert: Int, slot: Int, guess: Bool) {
        // A dropped guess may still be writing here.
        slots[slot].read?.group.wait()
        let read = Read(order: started)
        started += 1
        slots[slot].layer = layer
        slots[slot].expert = expert
        slots[slot].lastUse = clock
        slots[slot].read = read
        nonisolated(unsafe) let target = slots[slot].pointer
        let base = file.offsets[expert]
        for at in stride(from: 0, to: file.bytes, by: Self.readBytes) {
            let count = min(Self.readBytes, file.bytes - at)
            read.group.enter()
            queue.addOperation { [self] in
                defer { read.group.leave() }
                guard !read.state.withLock({ $0.dropped }) else { return }
                do {
                    try Self.read(file.descriptor, into: target + at, offset: base + UInt64(at), count: count)
                    record(reads: at == 0 ? 1 : 0, bytes: count, guess: guess)
                } catch {
                    read.state.withLock { if $0.failure == nil { $0.failure = error } }
                }
            }
        }
    }

    /// The places of `experts` in the list, those already here or on their
    /// way before the others.
    func hereFirst(layer: Int, experts: [Int]) -> [Int] {
        state.lock(); defer { state.unlock() }
        let here = experts.map { slot(layer: layer, expert: $0) != nil }
        return experts.indices.filter { here[$0] } + experts.indices.filter { !here[$0] }
    }

    /// Starts reading the experts of one layer that are not already here.
    /// Guesses among `all`, the experts the layer will ask for in the end, are
    /// kept. Called from the runner only; never more than `capacity` pinned at
    /// once.
    func begin(layer: Int, experts: [Int], of all: [Int]? = nil) throws -> Batch {
        let file = try file(layer)
        state.lock(); defer { state.unlock() }
        dropGuesses(except: (layer, all ?? experts))
        noteDemand(layer: layer, experts: experts)
        clock += 1
        var chosen: [Int] = [], misses: [Int] = []
        for expert in experts {
            let hit = slot(layer: layer, expert: expert)
            guard let slot = hit ?? freeSlot() else {
                for slot in chosen { slots[slot].pins -= 1 }
                for slot in misses { slots[slot].layer = -1 }
                throw ModelError.indexCorrupt(detail:
                    "DeepSeek expert pool of \(capacity) is too small for \(experts.count) more experts")
            }
            if hit == nil {
                start(file, layer: layer, expert: expert, slot: slot, guess: false)
                misses.append(slot)
            }
            chosen.append(slot)
            slots[slot].pins += 1
            slots[slot].lastUse = clock
        }
        metricsLock.lock()
        metrics.demandRequests += UInt64(experts.count)
        metricsLock.unlock()
        return Batch(layer: layer, experts: experts, slots: chosen, reads: chosen.map { slots[$0].read! })
    }

    func buffer(_ batch: Batch, _ index: Int) -> MTLBuffer { slots[batch.slots[index]].buffer }

    /// Waits until one of the batch's experts at `indices` is here, or its
    /// read has failed, which `check` finds.
    func waitForAny(_ batch: Batch, of indices: [Int]) -> Int {
        if let ready = indices.first(where: { !batch.reads[$0].isRunning }) { return ready }
        let next = indices.min { batch.reads[$0].order < batch.reads[$1].order }!
        batch.reads[next].group.wait()
        return next
    }

    /// Returns every index in `indices` whose expert is already here, or waits
    /// for the earliest one to arrive so already-ready experts share a command
    /// buffer without stalling the GPU behind pending reads.
    func waitForReady(_ batch: Batch, of indices: [Int]) -> [Int] {
        let ready = indices.filter { !batch.reads[$0].isRunning }
        if !ready.isEmpty { return ready }
        let next = indices.min { batch.reads[$0].order < batch.reads[$1].order }!
        batch.reads[next].group.wait()
        return indices.filter { !batch.reads[$0].isRunning }
    }

    /// Throws if a read of the batch failed. Waits for all of them.
    func check(_ batch: Batch) throws {
        for read in batch.reads { read.group.wait() }
        guard let failure = batch.reads.lazy.compactMap({ $0.state.withLock { $0.failure } }).first else { return }
        // What the failed read left behind must not be taken for an expert.
        state.lock(); defer { state.unlock() }
        for slot in batch.slots { slots[slot].layer = -1 }
        throw failure
    }

    /// Lets a batch's buffers be overwritten. Only once the GPU is done with them.
    func release(_ batch: Batch) {
        for read in batch.reads { read.group.wait() }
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
        dropGuesses(except: (layer, experts))
        // Dropped guesses may still be writing; kept pre-warmed slots finish
        // here so `fill` can adopt them as instant cache hits.
        for slot in slots { slot.read?.group.wait() }
        for index in slots.indices where slots[index].read?.state.withLock({ $0.failure != nil }) == true {
            slots[index].layer = -1
        }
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
            let hit = slot(layer: stream.layer, expert: expert)
            guard let slot = hit ?? freeSlot() else { return }
            clock += 1
            slots[slot].pins += 1
            slots[slot].lastUse = clock
            slots[slot].layer = stream.layer
            slots[slot].expert = expert
            stream.slots.append(slot)
            stream.partsLeft.append(hit == nil ? (file.bytes + Self.readBytes - 1) / Self.readBytes : 0)
            guard hit == nil else { continue }
            // The stream keeps track of its own reads. `begin` may find the
            // expert here later, and must not take over an older read's failure.
            slots[slot].read = Read(order: started)
            started += 1
            nonisolated(unsafe) let target = slots[slot].pointer
            for at in Swift.stride(from: 0, to: file.bytes, by: Self.readBytes) {
                let count = min(Self.readBytes, file.bytes - at)
                queue.addOperation { [self] in
                    var failure: Error?
                    do {
                        try Self.read(file.descriptor, into: target + at,
                                      offset: file.offsets[expert] + UInt64(at), count: count)
                        record(reads: at == 0 ? 1 : 0, bytes: count, guess: false)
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

    private func record(reads: Int, bytes: Int, guess: Bool) {
        metricsLock.lock()
        if guess {
            metrics.prefetchReads += UInt64(reads)
            metrics.prefetchBytes += UInt64(bytes)
        } else {
            metrics.demandReads += UInt64(reads)
            metrics.demandBytes += UInt64(bytes)
        }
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
