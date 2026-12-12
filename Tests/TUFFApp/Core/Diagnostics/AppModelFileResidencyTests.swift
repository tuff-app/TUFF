import Foundation
import Testing
@testable import TUFFAppCore

@Suite struct AppModelFileResidencyTests {
    private static func scratchModels() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-residency-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    @Test func addOnsBesideTheModelAreIncluded() {
        let model = URL(fileURLWithPath: "/Models/qwen4-35b.gturbo", isDirectory: true)
        #expect(AppModelFileResidency.directories(forModelDirectory: model).map(\.path) == [
            "/Models/qwen4-35b.gturbo",
            "/Models/qwen4-35b.vision.gturbo",
            "/Models/qwen4-35b.mtp",
        ])
    }

    @Test func aFileJustWrittenAndReadIsCountedOnce() throws {
        let root = try Self.scratchModels()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("toy.gturbo", isDirectory: true)
        let head = root.appendingPathComponent("toy.mtp", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: head, withIntermediateDirectories: true)
        let bytes = 4 << 20
        let weights = model.appendingPathComponent("weights.bin")
        try Data(repeating: 7, count: bytes).write(to: weights)
        _ = try Data(contentsOf: weights)
        try Data(repeating: 1, count: 1 << 20).write(to: head.appendingPathComponent("head.safetensors"))
        let resident = AppModelFileResidency.residentBytes(
            in: AppModelFileResidency.directories(forModelDirectory: model) + [model])
        // Just-written pages are in the file cache; a repeated folder adds nothing.
        #expect(resident >= UInt64(bytes))
        #expect(resident <= UInt64(bytes + (1 << 20)))
    }

    @Test func aHardLinkedFileCountsOnce() throws {
        let root = try Self.scratchModels()
        defer { try? FileManager.default.removeItem(at: root) }
        let first = root.appendingPathComponent("a.gturbo", isDirectory: true)
        let second = root.appendingPathComponent("b.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: first, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: second, withIntermediateDirectories: true)
        let bytes = 2 << 20
        let weights = first.appendingPathComponent("weights.bin")
        try Data(repeating: 3, count: bytes).write(to: weights)
        _ = try Data(contentsOf: weights)
        try FileManager.default.linkItem(at: weights, to: second.appendingPathComponent("weights.bin"))
        let resident = AppModelFileResidency.residentBytes(in: [first, second])
        #expect(resident >= UInt64(bytes))
        #expect(resident < UInt64(2 * bytes))
    }

    @Test func missingFoldersAndEmptyFilesCountAsZero() throws {
        let root = try Self.scratchModels()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data().write(to: root.appendingPathComponent("empty.bin"))
        #expect(AppModelFileResidency.residentBytes(in: [
            root.appendingPathComponent("absent.gturbo", isDirectory: true), root]) == 0)
    }

    /// Collects completions in order and lets a test await a count without a
    /// time limit of its own.
    @MainActor
    final class Recorder {
        var results: [(String, UInt64)] = []
        private var waiters: [(Int, CheckedContinuation<Void, Never>)] = []

        func record(_ folders: [URL], _ bytes: UInt64) {
            results.append((folders[0].lastPathComponent, bytes))
            waiters.removeAll { count, waiter in
                guard results.count >= count else { return false }
                waiter.resume()
                return true
            }
        }

        func wait(for count: Int) async {
            if results.count >= count { return }
            await withCheckedContinuation { waiters.append((count, $0)) }
        }
    }

    private static func folders(_ name: String) -> [URL] {
        [URL(fileURLWithPath: "/Models/" + name)]
    }

    @MainActor
    private static func start(_ monitor: AppModelFileResidencyMonitor, _ name: String,
                              _ recorder: Recorder) -> Bool {
        monitor.refresh(directories: folders(name)) { recorder.record($0, $1) }
    }

    @MainActor
    @Test(.timeLimit(.minutes(1)))
    func theMonitorMeasuresOncePerIntervalUnlessTheFoldersChange() async {
        let monitor = AppModelFileResidencyMonitor(minimumInterval: .seconds(3_600)) { _ in 42 }
        let recorder = Recorder()
        #expect(Self.start(monitor, "a.gturbo", recorder))
        await recorder.wait(for: 1)
        // Finished, but inside the interval: skipped. Other folders: measured.
        #expect(!Self.start(monitor, "a.gturbo", recorder))
        #expect(Self.start(monitor, "b.gturbo", recorder))
        await recorder.wait(for: 2)
        #expect(recorder.results.map(\.0) == ["a.gturbo", "b.gturbo"])
        #expect(recorder.results.map(\.1) == [42, 42])
    }

    @MainActor
    @Test(.timeLimit(.minutes(1)))
    func foldersRequestedDuringAMeasurementAreMeasuredWhenItEnds() async {
        let gate = DispatchSemaphore(value: 0)
        let monitor = AppModelFileResidencyMonitor(minimumInterval: .seconds(3_600)) { _ in
            gate.wait()
            return 1
        }
        let recorder = Recorder()
        #expect(Self.start(monitor, "a.gturbo", recorder))
        // a is held at the gate: a again is dropped, b is queued, c replaces b.
        #expect(!Self.start(monitor, "a.gturbo", recorder))
        #expect(Self.start(monitor, "b.gturbo", recorder))
        #expect(Self.start(monitor, "c.gturbo", recorder))
        gate.signal()
        await recorder.wait(for: 1)
        gate.signal()
        await recorder.wait(for: 2)
        #expect(recorder.results.map(\.0) == ["a.gturbo", "c.gturbo"])
    }
}
