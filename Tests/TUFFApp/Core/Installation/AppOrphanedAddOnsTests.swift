import Foundation
import Testing
import TUFFRepackCore
@testable import TUFFAppCore

@Suite struct AppOrphanedAddOnsTests {
    @Test func onlyAddOnsWithoutTheirModelAreRemoved() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-orphans-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let directories = [
            "kept.gturbo", "kept.vision.gturbo", "kept.mtp",          // model present
            "gone.vision.gturbo", "gone.mtp",                         // model gone
            "downloading.gturbo.partial", "downloading.vision.gturbo", // model downloading
            "resuming.mtp", "fresh.vision.gturbo", "notes",
        ]
        for name in directories {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(name),
                                                    withIntermediateDirectories: true)
        }
        try Data("{}".utf8).write(to: root.appendingPathComponent("resuming.gturbo.resume.json"))
        try Data("x".utf8).write(to: root.appendingPathComponent("gone.vision.gturbo/vision_weights.bin"))
        for name in ["gone.mtp", "kept.mtp", "resuming.mtp"] {
            try Data("x".utf8).write(to: root.appendingPathComponent("\(name)/head.safetensors"))
        }
        // A newer install keeps its receipt beside the head.
        try Data("{}".utf8).write(to: root.appendingPathComponent("gone.mtp/install.json"))
        for name in ["kept.vision.gturbo", "downloading.vision.gturbo", "fresh.vision.gturbo"] {
            try Data("x".utf8).write(to: root.appendingPathComponent("\(name)/vision_weights.bin"))
        }
        let old = Date(timeIntervalSinceNow: -3 * 86_400)
        for name in directories where name != "fresh.vision.gturbo" {
            try FileManager.default.setAttributes([.modificationDate: old],
                                                  ofItemAtPath: root.appendingPathComponent(name).path)
        }
        // A link is never followed or removed.
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("linked.mtp"),
                                                   withDestinationURL: root.appendingPathComponent("notes"))

        let cutoff = Date(timeIntervalSinceNow: -86_400)
        let found = AppOrphanedAddOns.orphans(in: root, unchangedSince: cutoff)
        #expect(found.map(\.url.lastPathComponent) == ["gone.mtp", "gone.vision.gturbo"])
        #expect(found.map(\.kind) == [.predictionHead, .imagePack])

        #expect(AppOrphanedAddOns.remove(in: [root], protecting: [], unchangedSince: cutoff) == 2)
        let left = Set(try FileManager.default.contentsOfDirectory(atPath: root.path))
        // The empty install lock stays, as it does after any removal.
        #expect(!left.contains { $0.hasPrefix("gone.") && !$0.hasSuffix(".install.lock") })
        for name in directories where !name.hasPrefix("gone.") { #expect(left.contains(name)) }
        #expect(left.contains("linked.mtp") && left.contains("notes"))
    }

    private func folder(_ names: [String: [String]]) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-orphans-\(UUID().uuidString)", isDirectory: true)
        let old = Date(timeIntervalSinceNow: -3 * 86_400)
        for (name, files) in names {
            let directory = root.appendingPathComponent(name, isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            for file in files { try Data("x".utf8).write(to: directory.appendingPathComponent(file)) }
            try FileManager.default.setAttributes([.modificationDate: old], ofItemAtPath: directory.path)
        }
        return root
    }

    @Test func aModelNamedLikeAnAddOnIsKept() throws {
        let root = try folder([
            // A model folder whose name happens to end like an add-on.
            "custom.vision.gturbo": ["manifest.json", "model.safetensors.index.json"],
            "notes.mtp": ["readme.txt"],
            // A known model is never removed, whatever it holds.
            "known.vision.gturbo": ["vision_weights.bin"],
        ])
        defer { try? FileManager.default.removeItem(at: root) }
        let known = root.appendingPathComponent("known.vision.gturbo", isDirectory: true)
        let cutoff = Date(timeIntervalSinceNow: -86_400)
        #expect(AppOrphanedAddOns.remove(in: [root], protecting: [known], unchangedSince: cutoff) == 0)
        let left = Set(try FileManager.default.contentsOfDirectory(atPath: root.path))
        #expect(left.isSuperset(of: ["custom.vision.gturbo", "notes.mtp", "known.vision.gturbo"]))
    }

    @Test func aModelInADifferentCaseKeepsItsAddOn() throws {
        let root = try folder(["Model.gturbo": ["manifest.json"], "model.mtp": ["head.safetensors"]])
        defer { try? FileManager.default.removeItem(at: root) }
        let caseInsensitive = FileManager.default.fileExists(atPath: root.appendingPathComponent("model.gturbo").path)
        try #require(caseInsensitive, "needs a case-insensitive volume")
        #expect(AppOrphanedAddOns.orphans(in: root, unchangedSince: Date(timeIntervalSinceNow: -86_400)).isEmpty)
    }

    @Test func aModelInstallInProgressKeepsItsAddOn() throws {
        let root = try folder(["busy.mtp": ["head.safetensors"]])
        defer { try? FileManager.default.removeItem(at: root) }
        // The model's install holds its lock before any partial folder exists.
        let cutoff = Date(timeIntervalSinceNow: -86_400)
        do {
            let lock = try InstallLock.acquire(outputDirectory: root.appendingPathComponent("busy.gturbo").path)
            withExtendedLifetime(lock) {
                #expect(AppOrphanedAddOns.remove(in: [root], protecting: [], unchangedSince: cutoff) == 0)
            }
        }
        #expect(FileManager.default.fileExists(atPath: root.appendingPathComponent("busy.mtp").path))
        #expect(AppOrphanedAddOns.remove(in: [root], protecting: [], unchangedSince: cutoff) == 1)
    }
}
