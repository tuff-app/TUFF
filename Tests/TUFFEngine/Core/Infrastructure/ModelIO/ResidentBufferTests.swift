import Testing
import Foundation
import Metal
import Darwin
@testable import TUFFEngine

@Suite struct ResidentBufferTests {

    @Test func warmupRespectsMemoryAndStreamingLimits() {
        #expect(ResidentWarmup.eligible(payloadSize: 8, physicalMemory: 16, stagesDenseLayers: false))
        #expect(!ResidentWarmup.eligible(payloadSize: 9, physicalMemory: 16, stagesDenseLayers: false))
        #expect(!ResidentWarmup.eligible(payloadSize: 1, physicalMemory: 16, stagesDenseLayers: true))
        #expect(!ResidentWarmup.eligible(payloadSize: 0, physicalMemory: 16, stagesDenseLayers: false))
        #expect(!ResidentWarmup.eligible(payloadSize: 1, physicalMemory: 0, stagesDenseLayers: false))
    }

    @Test func warmupCoversEveryBufferInChunks() {
        let warmup = ResidentWarmup()
        var chunks: [[Int]] = []
        warmup.run(lengths: [10, 4], chunkBytes: 4) { chunks.append([$0, $1, $2]); return true }
        #expect(chunks == [[0, 0, 4], [0, 4, 4], [0, 8, 2], [1, 0, 4]])
        #expect(warmup.isFinished)
    }

    @Test func warmupStopsBeforeTheNextChunkWhenCancelled() {
        let warmup = ResidentWarmup()
        var chunks = 0
        warmup.run(lengths: [100], chunkBytes: 10) { _, start, _ in
            chunks += 1
            if start == 20 { warmup.cancel() }
            return true
        }
        #expect(chunks == 3)
        #expect(warmup.isFinished)
    }

    @Test func aFailedChunkEndsThePass() {
        let warmup = ResidentWarmup()
        var chunks = 0
        warmup.run(lengths: [100], chunkBytes: 10) { _, _, _ in chunks += 1; return false }
        #expect(chunks == 1)
    }

    @Test func theGPUReadsEveryChunkItIsGiven() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let toucher = try #require(ResidentWarmup.PageToucher(device: device))
        let page = toucher.pageSize
        let buffer = try #require(device.makeBuffer(length: page * 5, options: .storageModeShared))
        memset(buffer.contents(), 0, buffer.length)
        // Only the first page of each touched range reports back, so mark the
        // start of two ranges and check both were read on the GPU.
        buffer.contents().storeBytes(of: 0xA5, as: UInt8.self)
        buffer.contents().advanced(by: page * 3).storeBytes(of: 0xA5, as: UInt8.self)
        #expect(toucher.touch(buffer, start: 0, length: page * 3))
        #expect(toucher.touch(buffer, start: page * 3, length: page * 2))
        #expect(toucher.sinkValue == 2)
    }

    private static func entry(
        _ name: String,
        weights: (UInt64, UInt64),
        scales: (UInt64, UInt64) = (0, 0),
        biases: (UInt64, UInt64) = (0, 0)
    ) -> ResidentIndexEntry {
        ResidentIndexEntry(
            name: name, dtype: 0,
            fileOffset: weights.0, sizeBytes: weights.1,
            shape: (1, 1, 1, 1),
            scaleOffset: scales.0, scaleSize: scales.1,
            biasOffset: biases.0, biasSize: biases.1)
    }

    @Test func regionPlannerSplitsOnlyBetweenCompleteTensors() throws {
        let plans = try ResidentBufferSet.planRegions(
            entries: [
                Self.entry("a", weights: (100, 40),
                           scales: (140, 8), biases: (148, 8)),
                Self.entry("b", weights: (160, 50)),
                Self.entry("c", weights: (214, 20),
                           scales: (234, 4), biases: (238, 4)),
            ],
            payloadOffset: 100,
            payloadSize: 300,
            maximumLength: 90)

        #expect(plans == [
            .init(fileOffset: 100, size: 56, tensorNames: ["a"]),
            .init(fileOffset: 160, size: 82, tensorNames: ["b", "c"]),
        ])
    }

    @Test func regionPlannerRejectsTensorWhoseRelatedFieldsExceedOneBuffer() {
        #expect(throws: ModelError.self) {
            try ResidentBufferSet.planRegions(
                entries: [
                    Self.entry("split-tensor", weights: (100, 20),
                               scales: (190, 10), biases: (200, 10)),
                ],
                payloadOffset: 100,
                payloadSize: 200,
                maximumLength: 64)
        }
    }

    @Test func wrapsResidentRegionAndReadsBytes() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-resident-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: url) }

        // 24-byte fake header (zeros) followed by 16-byte fake index region
        // followed by 1 KB of resident payload with a recognizable pattern.
        let preamble = Data(repeating: 0, count: 24 + 16)
        var payload = Data(count: 1024)
        for i in 0..<payload.count { payload[i] = UInt8(i & 0xFF) }
        try (preamble + payload).write(to: url)

        let resident = try ResidentBuffer(
            fileURL: url,
            fileOffset: UInt64(preamble.count),
            residentSize: UInt64(payload.count),
            device: device)
        #expect(resident.buffer.length == payload.count)
        for i in 0..<payload.count {
            let got = resident.buffer.contents().load(
                fromByteOffset: i, as: UInt8.self)
            #expect(got == UInt8(i & 0xFF), "byte \(i)")
        }
    }

    @Test func unalignedFileOffsetStillExposesPayloadAtOffsetZero() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-resident-unaligned-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: url) }

        // Offset that is not a multiple of getpagesize() — say 137.
        let preLen = 137
        let preamble = Data(repeating: 0x55, count: preLen)
        var payload = Data(count: 64)
        for i in 0..<payload.count { payload[i] = UInt8(0x80 | (i & 0x7F)) }
        try (preamble + payload).write(to: url)

        let resident = try ResidentBuffer(
            fileURL: url, fileOffset: UInt64(preLen),
            residentSize: UInt64(payload.count), device: device)
        for i in 0..<payload.count {
            let got = resident.buffer.contents().load(
                fromByteOffset: i, as: UInt8.self)
            #expect(got == UInt8(0x80 | (i & 0x7F)), "byte \(i)")
        }
    }

    /// A tensor with a region to itself can be let go and read again. One that
    /// shares its region is kept.
    @Test func lentTensorsComeBackUnchanged() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-resident-lent-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: url) }
        let start = 137, large = Int(ResidentBufferSet.preferredRegionBytes) + 5_000
        #expect(FileManager.default.createFile(atPath: url.path, contents: nil))
        let file = try FileHandle(forWritingTo: url)
        let marks = [start, start + large / 2, start + large - 1, start + large, start + large + 99]
        try file.truncate(atOffset: UInt64(start + large + 100))
        for (value, offset) in marks.enumerated() {
            try file.seek(toOffset: UInt64(offset))
            try file.write(contentsOf: Data([UInt8(value + 1)]))
        }
        try file.close()

        let entries = [Self.entry("large", weights: (UInt64(start), UInt64(large))),
                       Self.entry("a", weights: (UInt64(start + large), 50)),
                       Self.entry("b", weights: (UInt64(start + large + 50), 50))]
        let set = try ResidentBufferSet(
            fileURL: url,
            index: ResidentIndex(header: ResidentIndexHeader(indexSize: UInt64(start), residentSize: UInt64(large + 100),
                                                             entryCount: 3),
                                 entries: Dictionary(uniqueKeysWithValues: entries.map { ($0.name, $0) })),
            device: device, splitsRegions: true, keepsResident: true)
        #expect(set.lend(tensorName: "a") == 0)
        let lent = set.lend(tensorName: "large")
        #expect(lent >= large)
        set.takeBack(tensorName: "large")
        for (value, offset) in marks.enumerated() {
            let view = try set.resolve(tensorName: offset < start + large ? "large" : "a")
            let byte = view.buffer.contents().load(fromByteOffset: offset - Int(view.regionFileOffset), as: UInt8.self)
            #expect(byte == UInt8(value + 1), "offset \(offset)")
        }
    }

    /// Five layers that share pages with their neighbours, the last one ending
    /// partway through a page. Layer 2 stays in memory.
    private func streamedLayers(device: MTLDevice, residency: DenseResidencyPolicy = .bounded(residentLayers: [2])) throws -> (set: ResidentBufferSet, url: URL, size: Int) {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-streamed-\(UUID().uuidString).bin")
        let start = 137, layer = 3 * Int(getpagesize()) + 1_001, size = start + 5 * layer
        try Data((0..<size).map { UInt8(truncatingIfNeeded: $0 &* 31 ^ $0 >> 8) }).write(to: url)
        let entries = (0..<5).map {
            Self.entry("language_model.model.layers.\($0).w", weights: (UInt64(start + $0 * layer), UInt64(layer)))
        }
        let fd = open(url.path, O_RDONLY)
        defer { close(fd) }
        let set = try ResidentBufferSet(
            fileURL: url,
            index: ResidentIndex(header: ResidentIndexHeader(indexSize: UInt64(start), residentSize: UInt64(5 * layer),
                                                             entryCount: 5),
                                 entries: Dictionary(uniqueKeysWithValues: entries.map { ($0.name, $0) })),
            device: device, fileDescriptor: fd, denseResidency: residency,
            readsAhead: true, numLayers: 5)
        return (set, url, size)
    }

    private func expectLayer(_ layer: Int, in set: ResidentBufferSet, matches file: Data) throws {
        let view = try set.resolve(tensorName: "language_model.model.layers.\(layer).w")
        let count = (file.count - 137) / 5, from = 137 + layer * count
        let bytes = Data(bytes: view.buffer.contents() + Int(view.bufferOffset) + from - Int(view.regionFileOffset),
                         count: count)
        #expect(bytes == file[from..<from + bytes.count], "layer \(layer)")
    }

    @Test func layersReadAheadHoldTheirOwnBytesOnEveryPass() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let (set, url, _) = try streamedLayers(device: device)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try Data(contentsOf: url)
        #expect(set.streamedProjectionLayers == [0, 1, 3, 4])
        for _ in 0..<3 {
            for layer in 0..<5 {
                set.finishDenseLayer(layer == 0 ? 4 : layer - 1)
                try set.prepareDenseLayer(layer)
                try expectLayer(layer, in: set, matches: file)
            }
        }
        // A pass that stopped partway starts again from the first layer.
        for layer in [0, 1, 0, 1, 2, 3, 0] {
            try set.prepareDenseLayer(layer)
            try expectLayer(layer, in: set, matches: file)
        }
    }

    /// Another tensor inside a layer would make the whole-layer read, and both
    /// buffers, larger than the layer.
    @Test func aLayerWithOtherTensorsInsideIsNotReadWhole() {
        let page = UInt64(getpagesize())
        func plan(_ second: UInt64) -> DenseLayerStorage.Plan {
            .init(layers: [0: [.init(name: "a", sourceOffset: 100, size: 2 * page, destinationOffset: 0),
                               .init(name: "b", sourceOffset: second, size: 2 * page, destinationOffset: 2 * page)]],
                  stagingBytes: 4 * page)
        }
        #expect(DenseLayerStorage.wholeLayers(plan(100 + 2 * page), maximumBytes: 1 << 30) != nil)
        #expect(DenseLayerStorage.wholeLayers(plan(100 + 9 * page), maximumBytes: 1 << 30) == nil)
        #expect(DenseLayerStorage.wholeLayers(plan(100 + 2 * page), maximumBytes: 4 * page) == nil)
    }

    /// A budget set by hand gets two buffers only when both fit in it.
    @Test func aWeightBudgetNeverHoldsMoreBuffersThanFit() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let page = UInt64(getpagesize())
        // A layer is 3 pages and 1,001 bytes. Packed, it takes just that.
        // Read whole, it takes 4 pages.
        let packed = 3 * page + 1_001, whole = 4 * page
        for (budget, staging) in [(4 * page, packed), (2 * whole - 1, packed), (2 * whole, 2 * whole), (3 * whole, 2 * whole)] {
            let (set, url, _) = try streamedLayers(device: device, residency: .automatic(weightBudgetBytes: budget))
            defer { try? FileManager.default.removeItem(at: url) }
            let kept = UInt64(5 - set.streamedProjectionLayers.count)
            #expect(set.denseStagingBytes == staging, "budget \(budget)")
            #expect(staging + kept * whole <= budget && staging + (kept + 1) * whole > budget, "budget \(budget)")
            let file = try Data(contentsOf: url)
            for layer in 0..<5 {
                try set.prepareDenseLayer(layer)
                try expectLayer(layer, in: set, matches: file)
            }
        }
        #expect(throws: ModelError.self) {
            _ = try streamedLayers(device: device, residency: .automatic(weightBudgetBytes: 3 * page))
        }
    }

    @Test func aFailedLayerReadThrowsAndCanBeTriedAgain() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let (set, url, size) = try streamedLayers(device: device)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try Data(contentsOf: url)
        #expect(truncate(url.path, off_t(size - 2 * Int(getpagesize()))) == 0)
        #expect(throws: ModelError.self) { try set.prepareDenseLayer(4) }
        let handle = try FileHandle(forWritingTo: url)
        try handle.write(contentsOf: file)
        try handle.close()
        try set.prepareDenseLayer(4)
        try expectLayer(4, in: set, matches: file)
    }

    @Test func runnersOnOneQueueAttachTheWiredWeightsOnce() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let (set, url, _) = try streamedLayers(device: device)
        defer { try? FileManager.default.removeItem(at: url) }
        set.attachResidency(to: queue)
        set.attachResidency(to: queue)
        #expect(set.residencyQueueCount == 1)
    }

    @Test func followsCallerSelectedSymlinkToRegularFile() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("gturbo-resident-symlink-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let target = directory.appendingPathComponent("target.bin")
        let alias = directory.appendingPathComponent("alias.bin")
        try Data(repeating: 0x5A, count: 64).write(to: target)
        #expect(symlink(target.path, alias.path) == 0)
        let resident = try ResidentBuffer(
            fileURL: alias, fileOffset: 0, residentSize: 64, device: device)
        #expect(resident.buffer.contents().load(as: UInt8.self) == 0x5A)
    }
}
