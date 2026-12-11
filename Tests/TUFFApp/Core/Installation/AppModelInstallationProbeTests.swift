import Foundation
import Testing
import TUFFModelCatalog
import TUFFModelMetadata
@testable import TUFFAppCore

@Suite struct AppModelInstallationProbeTests {
    @Test func sharedArchitectureUsesManifestCheckpointIdentityWhenNoDescriptorIsGiven() throws {
        let derivative = AppModelInstallDescriptor(catalog: TUFFModelCatalog.gemma4_26B_Heretic)
        let url = try makeCompleteModelInstall("heretic-probe", stampedAs: derivative)
        defer { try? FileManager.default.removeItem(at: url) }
        let manifestURL = url.appendingPathComponent("manifest.json")
        var manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as! [String: Any]
        manifest["modelID"] = TUFFModelCatalog.gemma4_26B_Heretic.source.manifestModelID
        let data = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
        try data.write(to: manifestURL)
        let receiptURL = url.appendingPathComponent("verified-install.json")
        var receipt = try JSONSerialization.jsonObject(with: Data(contentsOf: receiptURL)) as! [String: Any]
        receipt["manifestSha256"] = Sha256Verifier.hashData(data)
        try JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys]).write(to: receiptURL)
        #expect(AppModelInstallationProbe.status(at: url) == .complete)
        #expect(AppModelInstallationProbe.status(at: url, descriptor: derivative) == .complete)
        let image = RepackVisionPackInstallerClient.resolvedDescriptor(.visionCompanion, for: url)
        #expect(image.repoID == derivative.repoID)
        #expect(image.revision == derivative.revision)
        guard case .partial = AppModelInstallationProbe.status(at: url, descriptor: .gemma4_26B_A4B) else {
            Issue.record("ordinary Gemma must reject the derivative checkpoint")
            return
        }
    }
    @Test func missingDirectoryIsMissing() {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-missing-\(UUID().uuidString).gturbo")
        #expect(AppModelInstallationProbe.status(at: url) == .missing)
    }

    @Test func manifestWithoutFinalMetadataIsPartial() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-partial-\(UUID().uuidString).gturbo")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("{}".utf8).write(to: url.appendingPathComponent("manifest.json"))
        guard case .partial = AppModelInstallationProbe.status(at: url) else {
            Issue.record("expected partial status")
            return
        }
    }

    @Test func receiptBoundToDifferentPathIsPartial() throws {
        let url = try makeCompleteModelInstall("wrong-path")
        defer { try? FileManager.default.removeItem(at: url) }
        let receiptURL = url.appendingPathComponent("verified-install.json")
        var receipt = try JSONSerialization.jsonObject(with: Data(contentsOf: receiptURL)) as! [String: Any]
        receipt["modelDirectoryPath"] = "/different/model.gturbo"
        try JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys]).write(to: receiptURL)
        guard case .partial = AppModelInstallationProbe.status(at: url) else {
            Issue.record("expected partial status")
            return
        }
    }

    @Test func differentCheckpointIsPartial() throws {
        let url = try makeCompleteModelInstall("wrong-checkpoint")
        defer { try? FileManager.default.removeItem(at: url) }
        let descriptor = AppModelInstallDescriptor(
            displayName: "different",
            repoID: "example/different",
            revision: "revision",
            sourceIndexSHA256: String(repeating: "f", count: 64),
            approximateDownloadBytes: 1,
            installedBytes: 1,
            rangeStagingBytes: 1,
            reserveBytes: 1)
        guard case .partial = AppModelInstallationProbe.status(at: url, descriptor: descriptor) else {
            Issue.record("expected checkpoint mismatch to be partial")
            return
        }
    }

    /// A dense install carries no `packed_experts/` directory: the format
    /// rejects a dense manifest that references one. Demanding that layout file
    /// made every completed Gemma 4 E4B download report
    /// "completed install did not pass metadata validation", so the app could
    /// never finish installing its own smallest model.
    @Test("a completed dense install probes as complete without packed experts")
    func denseInstallProbesComplete() throws {
        let model = try makeCompleteDenseModelInstall("probe")
        defer { try? FileManager.default.removeItem(at: model) }

        #expect(!FileManager.default.fileExists(
            atPath: model.appendingPathComponent("packed_experts").path))
        let status = AppModelInstallationProbe.status(at: model, descriptor: .gemma4E4B)
        #expect(status == .complete)
    }

    /// A mixture-of-experts install still has to carry its expert layout.
    @Test("a mixture-of-experts install still requires its expert layout")
    func expertInstallStillRequiresLayout() throws {
        let model = try makeCompleteModelInstall("probe-moe")
        defer { try? FileManager.default.removeItem(at: model) }
        #expect(AppModelInstallationProbe.status(at: model) == .complete)

        try FileManager.default.removeItem(
            at: model.appendingPathComponent("packed_experts/layout.json"))
        let status = AppModelInstallationProbe.status(at: model)
        #expect(status != .complete)
        if case .partial(let reason) = status {
            #expect(reason.contains("packed_experts/layout.json"))
        } else {
            Issue.record("expected a partial status, got \(status)")
        }
    }
}
