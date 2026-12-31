import Foundation
import Testing
import TUFFDecodeProtocol
import TUFFEngine
import TUFFInferenceTypes
import TUFFModelCatalog
import TUFFRepackCore
@testable import TUFFAppCore
@testable import TUFFEngineAdapter

/// The multi-token prediction head in the app: the "Faster replies" setting,
/// how it reaches the engine, the opt-in add-on download and removal, and
/// removal with the model.
@Suite struct AppMTPHeadTests {
    // MARK: Setting

    @Test func fasterRepliesDefaultsOnAndRoundTrips() throws {
        #expect(MacAppSettings().fasterReplies)
        // Settings written before the key existed read as on.
        let data = try JSONEncoder().encode(MacAppSettings())
        var old = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        old.removeValue(forKey: "fasterReplies")
        var settings = try JSONDecoder().decode(MacAppSettings.self,
                                                from: JSONSerialization.data(withJSONObject: old))
        #expect(settings.fasterReplies)
        settings.fasterReplies = false
        let restored = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(settings))
        #expect(!restored.fasterReplies)
    }

    /// The server reads the app's setting from the models folder per request.
    @Test func serverReadsTheSettingFromTheModelsFolder() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-faster-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(MacAppSettings.fileName)

        #expect(AppFasterRepliesSetting.isEnabled(modelsDirectory: root))
        var settings = MacAppSettings()
        settings.fasterReplies = false
        try JSONEncoder().encode(settings).write(to: file)
        #expect(!AppFasterRepliesSetting.isEnabled(modelsDirectory: root))
        settings.fasterReplies = true
        try JSONEncoder().encode(settings).write(to: file)
        #expect(AppFasterRepliesSetting.isEnabled(modelsDirectory: root))
        try Data("{}".utf8).write(to: file)
        #expect(AppFasterRepliesSetting.isEnabled(modelsDirectory: root))
        try Data("not json".utf8).write(to: file)
        #expect(AppFasterRepliesSetting.isEnabled(modelsDirectory: root))
    }

    @MainActor
    @Test func settingPersistsAndStampsEachRequest() throws {
        // Settings are written beside the model, so keep it in a folder of its own.
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-faster-request-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let complete = try makeCompleteModelInstall("faster-request")
        let directory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        try FileManager.default.moveItem(at: complete, to: directory)
        let model = makeAppModel(modelDirectory: directory, settingsPersistenceEnabled: true)
        model.promptText = "Hello"
        #expect(model.fasterReplies)
        #expect(try model.makeRequest().automaticSpeculation)

        model.fasterReplies = false
        model.flushPendingSettings()
        #expect(try !model.makeRequest().automaticSpeculation)
        let restored = makeAppModel(modelDirectory: directory, settingsPersistenceEnabled: true)
        #expect(!restored.fasterReplies)
        #expect(!AppFasterRepliesSetting.isEnabled(modelsDirectory: root))
    }

    // MARK: Reaching the engine

    static func request(automaticSpeculation: Bool) -> AppGenerationRequest {
        var request = AppGenerationRequest(modelDirectory: URL(fileURLWithPath: "/unused.gturbo"),
                                           prompt: "Hi", temperature: 0)
        request.automaticSpeculation = automaticSpeculation
        return request
    }

    @Test func offSwitchSurvivesTheDecodeServiceWire() throws {
        let on = DecodeGenerationTranslation.decodeRequest(Self.request(automaticSpeculation: true),
                                                           generationID: UUID())
        let off = DecodeGenerationTranslation.decodeRequest(Self.request(automaticSpeculation: false),
                                                            generationID: UUID())
        // On is left out, so older services read the request as before.
        #expect(on.automaticSpeculation == nil)
        #expect(off.automaticSpeculation == false)
        let decoded = try JSONDecoder().decode(DecodeGenerationRequest.self, from: JSONEncoder().encode(off))
        #expect(decoded.automaticSpeculation == false)
        let json = try #require(JSONSerialization.jsonObject(with: JSONEncoder().encode(on)) as? [String: Any])
        #expect(json["automaticSpeculation"] == nil)
        let old = try JSONDecoder().decode(DecodeGenerationRequest.self,
                                           from: JSONSerialization.data(withJSONObject: json))
        #expect(old.automaticSpeculation == nil)
    }

    @Test func offSwitchReachesTheEngineConfig() {
        let base = GenerationConfig(maxNewTokens: 8, temperature: 0)
        let on = RealInferenceSession.decodeConfig(base, for: Self.request(automaticSpeculation: true))
        let off = RealInferenceSession.decodeConfig(base, for: Self.request(automaticSpeculation: false))
        if ProcessInfo.processInfo.environment["TUFF_SPECULATIVE"] != "off" {
            #expect(on.speculative.mode == .auto)
        }
        #expect(off.speculative == .off)
        #expect(off.automaticDraftProducer == nil)

        // A request that names a mode keeps it either way.
        var explicit = base
        explicit.speculative = SpeculativeDecodeConfig(mode: .greedy, draftTokens: 3)
        #expect(RealInferenceSession.decodeConfig(explicit, for: Self.request(automaticSpeculation: false))
            .speculative == explicit.speculative)
        #expect(RealInferenceSession.decodeConfig(explicit, for: Self.request(automaticSpeculation: true))
            .speculative == explicit.speculative)
    }

    // MARK: Add-on

    @MainActor
    static func waitUntil(_ condition: @MainActor () -> Bool) async {
        for _ in 0..<2_000 where !condition() {
            try? await Task.sleep(nanoseconds: 1_000_000)
        }
    }

    /// The head is an add-on: nothing downloads until the card asks.
    @MainActor
    @Test func headInstallsOnlyWhenAskedAndCanBeRemoved() async throws {
        let directory = try makeCompleteModelInstall("mtp-opt-in")
        defer { try? FileManager.default.removeItem(at: directory) }
        let installer = MockMTPHeadInstallerClient(status: .missing)
        let model = makeAppModel(modelDirectory: directory, mtpInstaller: installer)
        let install = model.selectedInstall
        #expect(model.showsMTPHeadRow(for: install))
        #expect(!model.canRemoveMTPHead(for: install))

        // Selecting the model, or turning the setting off and on, installs nothing.
        model.fasterReplies = false
        model.fasterReplies = true
        model.selectModel(install)
        try await Task.sleep(nanoseconds: 20_000_000)
        #expect(installer.installedModelDirectories.isEmpty)
        #expect(model.mtpInstallTargetModelID == nil)

        model.installMTPHead(for: install)
        // The state turns idle just before the target is cleared.
        await Self.waitUntil {
            model.mtpHeadStatus(for: install) == .installed && model.mtpInstallTargetModelID == nil
        }
        #expect(installer.installedModelDirectories == [install.directoryURL])
        #expect(model.mtpInstallTargetModelID == nil)
        // The row stays, now offering Remove.
        #expect(model.showsMTPHeadRow(for: install))
        #expect(!model.canInstallMTPHead(for: install))
        #expect(model.canRemoveMTPHead(for: install))

        model.removeMTPHead(for: install)
        await Self.waitUntil { model.mtpHeadStatus(for: install) == .missing && model.mtpInstallState == .idle }
        #expect(model.mtpHeadStatus(for: install) == .missing)
        #expect(model.mtpInstallTargetModelID == nil)
        #expect(model.canInstallMTPHead(for: install))
    }

    @MainActor
    @Test func aFailedHeadCanBeRetried() async throws {
        let directory = try makeCompleteModelInstall("mtp-fail")
        defer { try? FileManager.default.removeItem(at: directory) }
        let installer = MockMTPHeadInstallerClient(
            status: .missing, failure: RepackError.configurationInvalid(detail: "offline"))
        let model = makeAppModel(modelDirectory: directory, mtpInstaller: installer)
        let install = model.selectedInstall

        model.installMTPHead(for: install)
        await Self.waitUntil { if case .failed = model.mtpInstallState { true } else { false } }
        guard case .failed = model.mtpInstallState else {
            Issue.record("expected a failed head install, got \(model.mtpInstallState)")
            return
        }
        // The model stays usable and the row offers the download again.
        #expect(model.selectedInstall.isInstalled)
        #expect(model.showsMTPHeadRow(for: install))
        #expect(model.canInstallMTPHead(for: install))

        installer.setFailure(nil)
        model.installMTPHead(for: install)
        await Self.waitUntil { model.mtpHeadStatus(for: install) == .installed && model.mtpInstallState == .idle }
        #expect(installer.installedModelDirectories.count == 2)
        #expect(model.mtpHeadStatus(for: install) == .installed)
    }

    @MainActor
    @Test func cancelLeavesAResumableDownload() async throws {
        let directory = try makeCompleteModelInstall("mtp-cancel")
        defer { try? FileManager.default.removeItem(at: directory) }
        let installer = MockMTPHeadInstallerClient(status: .missing, holdOpen: true)
        let model = makeAppModel(modelDirectory: directory, mtpInstaller: installer)
        let install = model.selectedInstall
        model.installMTPHead(for: install)
        await Self.waitUntil { model.mtpInstallState == .downloadingMetadata }
        #expect(model.isInstallingMTPHead)
        model.cancelMTPHeadInstall()
        await Self.waitUntil { !model.isInstallingMTPHead && model.mtpInstallState != .cancelling }
        #expect(installer.cancelCount == 1)
        #expect(model.mtpHeadStatus(for: install) == .partial)
        #expect(model.mtpInstallState == .cancelled)
        #expect(model.canInstallMTPHead(for: install))
    }

    @MainActor
    @Test func modelsWithoutAHeadShowNoRow() throws {
        let directory = try makeCompleteModelInstall("mtp-none")
        defer { try? FileManager.default.removeItem(at: directory) }
        let installer = MockMTPHeadInstallerClient(status: .unavailable)
        let model = makeAppModel(modelDirectory: directory, mtpInstaller: installer)
        #expect(!model.showsMTPHeadRow(for: model.selectedInstall))
        #expect(!model.canInstallMTPHead(for: model.selectedInstall))
    }

    // MARK: Catalog and client

    @Test func onlyCatalogModelsCarryAHead() {
        #expect(AppModelInstallDescriptor.gemma4_26B_A4B.mtpHeadSource?.repoID == "google/gemma-4-26B-A4B-it-assistant")
        let withHeads = TUFFModelCatalog.all.filter { $0.mtpHead != nil }
        #expect(withHeads.allSatisfy { $0.mtpDirectoryName.hasSuffix(".mtp") })
    }

    @Test func clientReportsProgressAndTheInstalledFolder() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-mtp-client-\(UUID().uuidString)", isDirectory: true)
        let model = root.appendingPathComponent("gemma.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let client = RepackMTPHeadInstallerClient(runner: { source, directory, progress in
            #expect(source.repoID == "google/gemma-4-26B-A4B-it-assistant")
            progress(.downloadingMetadata)
            progress(.copyingPayload(reusedBytes: 0, downloadedThisRunBytes: 5, totalBytes: 10))
            return try MTPHeadLocation.directory(forTextModel: directory)
        })
        #expect(client.status(descriptor: .gemma4_26B_A4B, modelDirectory: model) == .missing)
        var events: [AppModelInstallEvent] = []
        for try await event in client.install(descriptor: .gemma4_26B_A4B, modelDirectory: model) {
            events.append(event)
        }
        #expect(events.first == .checking)
        #expect(events.contains(.copyingPayload(reusedBytes: 0, downloadedThisRunBytes: 5, totalBytes: 10)))
        guard case .installed(let folder) = events.last else {
            Issue.record("no installed event: \(events)")
            return
        }
        #expect(folder.lastPathComponent == "gemma.mtp")
    }

    // MARK: Deletion

    @Test func deletingAModelRemovesItsHeadOnly() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-mtp-delete-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let names = ["model.gturbo", "model.mtp", "model.mtp.partial", "other.gturbo", "other.mtp"]
        for name in names {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(name),
                                                    withIntermediateDirectories: true)
        }
        try Data("x".utf8).write(to: root.appendingPathComponent("model.mtp/head.safetensors"))
        try Data("{}".utf8).write(to: root.appendingPathComponent("model.mtp.resume.json"))

        try await RepackModelInstallerClient().removeInstalledModel(
            outputDirectory: root.appendingPathComponent("model.gturbo"))

        let left = try FileManager.default.contentsOfDirectory(atPath: root.path)
        // Only the empty lock files stay.
        #expect(!left.contains { ($0.hasPrefix("model.mtp") || $0.hasPrefix("model.gturbo"))
            && !$0.hasSuffix(".install.lock") })
        #expect(left.contains("other.gturbo") && left.contains("other.mtp"))
    }
}
