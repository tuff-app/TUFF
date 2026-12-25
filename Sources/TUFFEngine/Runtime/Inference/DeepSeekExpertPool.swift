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
/// A layer's experts are a stream: each buffer the GPU is done with starts the
/// next read at once, so the SSD waits for neither the CPU nor the other
/// experts. The next layer's stream can be opened early, on a guess of what it
/// will want. It gets the buffers its predecessor has no more use for, and a
/// wrong guess costs SSD time and nothing else.
final class DeepSeekExpertPool: @unchecked Sendable {
    /// The experts of one layer, read in order as buffers come free.
    final class Stream: @unchecked Sendable {
        /// One expert that has been given a buffer.
        fileprivate final class Entry: @unchecked Sendable {
            /// Nil once it is let go.
            var slot: Int?
            var partsLeft = 0
            var failed = false
            /// No longer wanted: reads that have not begun are skipped.
            var dropped = false
            var isHere: Bool { slot != nil && partsLeft == 0 && !failed }
            init(slot: Int) { self.slot = slot }
        }
        fileprivate let layer: Int
        fileprivate var experts: [Int]
        fileprivate var entries: [Entry?]
        /// Everything before it has been given a buffer.
        fileprivate var nextRead = 0
        fileprivate var taken: Set<Int> = []
        /// False while the experts are only a guess.
        fileprivate var isWanted = false
        fileprivate var stopped = false
        fileprivate var failure: Error?
        fileprivate init(layer: Int, experts: [Int]) {
            self.layer = layer
            self.experts = experts
            entries = Array(repeating: nil, count: experts.count)
        }
    }

    private struct Slot {
        let pointer: UnsafeMutableRawPointer
        let buffer: MTLBuffer
        var layer = -1
        var expert = -1
        var lastUse = 0
        var isPinned = false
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

    private(set) var capacity: Int
    let slotBytes: Int
    /// Nil when every layer's file was given.
    private let model: Model?
    private let device: MTLDevice
    private var slots: [Slot] = []
    private var files: [LayerFile?]
    /// The stream in use and the one opened early for the layer after it.
    private var streams: [Stream] = []
    /// Entries with reads that have not ended, dropped ones included.
    private var entriesArriving = 0
    /// Demand frequency per `(layer, expert)` for LFU-LRU eviction, halved
    /// periodically so topic shifts displace stale hot experts.
    private var counts: [[UInt16]]
    private var totalDemandSelections = 0
    private static let decayInterval = 40 * 6 * 512
    private var lookaheadIssued = 0
    private var lookaheadHits = 0
    private var clock = 0
    /// Guards everything above, which the GPU's completion handlers and the
    /// reads also change. Signalled when an expert has arrived or failed.
    private let state = NSCondition()
    private let queue = OperationQueue()
    private var metrics = ExpertReadMetrics()
    var readMetrics: ExpertReadMetrics {
        state.lock(); defer { state.unlock() }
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
        self.device = device
        self.capacity = capacity
        counts = Array(repeating: Array(repeating: 0, count: experts), count: files.count)
        queue.name = "tuff.deepseek.expert-reads"
        queue.maxConcurrentOperationCount = Self.readers
        queue.qualityOfService = .userInitiated
        let page = Int(getpagesize())
        slotBytes = (expertBytes + page - 1) / page * page
        self.files = Array(repeating: nil, count: files.count)
        for index in 0..<capacity { slots.append(try makeSlot(index)) }
        // Last, so a failed `init` leaves the descriptors to the caller.
        self.files = files
    }

    deinit {
        // Reads hold the pool, so none is running.
        for file in files { if let file { Darwin.close(file.descriptor) } }
    }

    private func makeSlot(_ index: Int) throws -> Slot {
        // Mapped rather than allocated: `free` may keep a buffer of this size
        // for later, and a pool that shrinks gives its memory to something else.
        let bytes = slotBytes
        guard let pointer = mmap(nil, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0),
              pointer != MAP_FAILED else {
            throw ModelError.posixFailed(call: "mmap", errno: errno)
        }
        nonisolated(unsafe) let owned = pointer
        guard let buffer = device.makeBuffer(bytesNoCopy: pointer, length: slotBytes,
                                             options: .storageModeShared,
                                             deallocator: { _, _ in munmap(owned, bytes) }) else {
            munmap(pointer, bytes)
            throw ModelError.residentBufferWrapFailed
        }
        buffer.label = "deepseek.expert.\(index)"
        return Slot(pointer: pointer, buffer: buffer)
    }

    /// Changes the number of buffers. Only while no stream is open.
    func resize(to count: Int) throws {
        state.lock(); defer { state.unlock() }
        precondition(streams.isEmpty && count > 0)
        while entriesArriving > 0 { state.wait() }
        slots.removeLast(max(0, slots.count - count))
        defer { capacity = slots.count }
        while slots.count < count { slots.append(try makeSlot(slots.count)) }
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

    // MARK: Streams. Called from the runner only, but for `release`.

    /// Opens the stream of the layer after the one in use on a guess of what
    /// it will want, likeliest first.
    func expect(layer: Int, experts: [Int]) throws {
        state.lock(); defer { state.unlock() }
        _ = try file(layer)
        streams.append(Stream(layer: layer, experts: experts))
        fill()
    }

    /// Starts reading a layer's experts, as many as there are buffers for.
    /// What `expect` was right about is kept and the rest is dropped. The
    /// stream before it must have been finished.
    ///
    /// With `anyOrder`, the experts here or on their way are used first.
    func start(layer: Int, experts: [Int], anyOrder: Bool) throws -> Stream {
        state.lock(); defer { state.unlock() }
        _ = try file(layer)
        for stream in streams where stream.layer != layer { close(stream) }
        let expected = streams.first { $0.layer == layer }
        let stream = Stream(layer: layer, experts: experts)
        stream.isWanted = true
        streams = [stream]
        let places = Dictionary(uniqueKeysWithValues: experts.enumerated().map { ($1, $0) })
        var kept = 0
        for (expert, entry) in zip(expected?.experts ?? [], expected?.entries ?? []) {
            guard let entry else { continue }
            // In order, the first expert would wait for a buffer that only
            // using it can free.
            let blocks = !anyOrder && kept == capacity - 1 && stream.entries[0] == nil && expert != experts[0]
            if let place = places[expert], !entry.failed, !blocks {
                stream.entries[place] = entry
                kept += 1
            } else {
                drop(entry)
            }
        }
        lookaheadHits += kept
        if anyOrder {
            noteDemand(layer: layer, experts: experts)
            // Hold on to what is still here before the reads need buffers.
            for (place, expert) in experts.enumerated() where stream.entries[place] == nil {
                if let slot = slot(layer: layer, expert: expert) { stream.entries[place] = pin(slot) }
            }
        }
        metrics.demandRequests += UInt64(experts.count)
        fill()
        return stream
    }

    /// Waits for an expert that has not been taken yet, and takes it with the
    /// others that have arrived, up to `limit`: the next ones in order, or
    /// with `anyOrder` whichever are here. Returns their places in the list.
    func next(_ stream: Stream, limit: Int, anyOrder: Bool) throws -> [(index: Int, buffer: MTLBuffer)] {
        state.lock(); defer { state.unlock() }
        while true {
            if let failure = stream.failure { throw failure }
            var found: [(index: Int, buffer: MTLBuffer)] = []
            for (index, entry) in stream.entries.enumerated() where !stream.taken.contains(index) {
                if found.count < limit, let entry, entry.isHere {
                    found.append((index, slots[entry.slot!].buffer))
                } else if !anyOrder || found.count == limit {
                    break
                }
            }
            if !found.isEmpty {
                stream.taken.formUnion(found.map(\.index))
                return found
            }
            state.wait()
        }
    }

    /// Hands the buffers of the experts at `indices` to the next reads. Only
    /// once the GPU is done with them.
    func release(_ stream: Stream, _ indices: [Int]) {
        state.lock(); defer { state.unlock() }
        for index in indices { if let entry = stream.entries[index] { letGo(entry) } }
        fill()
    }

    /// Ends a stream, whether or not it was read to its end. The GPU must be
    /// done with every buffer it gave out.
    func finish(_ stream: Stream) {
        state.lock(); defer { state.unlock() }
        close(stream)
        streams.removeAll { $0 === stream }
        fill()
    }

    /// Ends every stream, those opened on a guess too.
    func finishAll() {
        state.lock(); defer { state.unlock() }
        for stream in streams { close(stream) }
        streams.removeAll()
    }

    // MARK: With `state` held

    private func close(_ stream: Stream) {
        stream.stopped = true
        for entry in stream.entries { if let entry { drop(entry) } }
        while stream.entries.contains(where: { ($0?.partsLeft ?? 0) > 0 }) { state.wait() }
    }

    /// Lets an entry go now, or once its reads are done.
    private func drop(_ entry: Stream.Entry) {
        entry.dropped = true
        guard let slot = entry.slot else { return }
        if entry.partsLeft == 0 { letGo(entry) } else { slots[slot].layer = -1 }
    }

    private func letGo(_ entry: Stream.Entry) {
        guard let slot = entry.slot else { return }
        slots[slot].isPinned = false
        entry.slot = nil
    }

    private func slot(layer: Int, expert: Int) -> Int? {
        slots.firstIndex { $0.layer == layer && $0.expert == expert }
    }

    private func pin(_ slot: Int) -> Stream.Entry {
        clock += 1
        slots[slot].isPinned = true
        slots[slot].lastUse = clock
        return Stream.Entry(slot: slot)
    }

    /// The least frequently used slot nobody holds (empty slots first, ties
    /// broken by least recently used).
    private func freeSlot() -> Int? {
        func rank(_ index: Int) -> (Int, Int) {
            let slot = slots[index]
            return (slot.layer < 0 ? -1 : Int(counts[slot.layer][slot.expert]), slot.lastUse)
        }
        return slots.indices.filter { !slots[$0].isPinned }.min { rank($0) < rank($1) }
    }

    private func noteDemand(layer: Int, experts: [Int]) {
        for expert in experts where counts[layer][expert] < UInt16.max { counts[layer][expert] += 1 }
        totalDemandSelections += experts.count
        if totalDemandSelections >= Self.decayInterval {
            totalDemandSelections = 0
            for l in counts.indices {
                for e in counts[l].indices { counts[l][e] >>= 1 }
            }
        }
    }

    /// Starts the reads there are buffers for, the stream in use first.
    private func fill() {
        for stream in streams where !stream.stopped && stream.failure == nil {
            guard let file = files[stream.layer] else { continue }
            while stream.nextRead < stream.experts.count {
                if stream.entries[stream.nextRead] == nil {
                    guard let entry = open(file, stream, expert: stream.experts[stream.nextRead]) else { return }
                    stream.entries[stream.nextRead] = entry
                }
                stream.nextRead += 1
            }
        }
    }

    /// Gives an expert a buffer and starts its read, unless it is still here
    /// from before. Nil when every buffer is in use.
    private func open(_ file: LayerFile, _ stream: Stream, expert: Int) -> Stream.Entry? {
        if let slot = slot(layer: stream.layer, expert: expert) { return pin(slot) }
        guard let slot = freeSlot() else { return nil }
        let entry = pin(slot)
        slots[slot].layer = stream.layer
        slots[slot].expert = expert
        entry.partsLeft = (file.bytes + Self.readBytes - 1) / Self.readBytes
        entriesArriving += 1
        let guess = !stream.isWanted
        if guess { lookaheadIssued += 1 }
        nonisolated(unsafe) let target = slots[slot].pointer
        for at in Swift.stride(from: 0, to: file.bytes, by: Self.readBytes) {
            let count = min(Self.readBytes, file.bytes - at)
            queue.addOperation { [self] in
                state.lock()
                let skipped = entry.dropped
                state.unlock()
                var failure: Error?
                if !skipped {
                    do {
                        try Self.read(file.descriptor, into: target + at,
                                      offset: file.offsets[expert] + UInt64(at), count: count)
                    } catch { failure = error }
                }
                state.lock(); defer { state.unlock() }
                if !skipped, failure == nil { record(reads: at == 0 ? 1 : 0, bytes: count, guess: guess) }
                arrived(entry, slot: slot, failure: failure)
            }
        }
        return entry
    }

    /// One read of an entry has ended.
    private func arrived(_ entry: Stream.Entry, slot: Int, failure: Error?) {
        entry.partsLeft -= 1
        if let failure {
            // What a failed read left behind must not be taken for an expert.
            slots[slot].layer = -1
            entry.failed = true
            // A guess that failed is read again if it turns out to be wanted.
            if let stream = streams.first(where: { $0.isWanted && $0.entries.contains { $0 === entry } }) {
                stream.failure = stream.failure ?? failure
            }
        }
        if entry.partsLeft == 0 {
            entriesArriving -= 1
            if entry.dropped {
                letGo(entry)
                fill()
            }
        }
        if entry.partsLeft == 0 || failure != nil { state.broadcast() }
    }

    private func record(reads: Int, bytes: Int, guess: Bool) {
        if guess {
            metrics.prefetchReads += UInt64(reads)
            metrics.prefetchBytes += UInt64(bytes)
        } else {
            metrics.demandReads += UInt64(reads)
            metrics.demandBytes += UInt64(bytes)
        }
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
