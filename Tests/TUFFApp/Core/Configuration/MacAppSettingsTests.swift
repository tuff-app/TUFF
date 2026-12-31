import Foundation
import Synchronization
import Testing
import TUFFEngine
import TUFFModelCatalog
@testable import TUFFAppCore

@Suite struct MacAppSettingsTests {
    @Test(arguments: [false, true])
    func transparencyMigratesTheOldToggle(enabled: Bool) throws {
        let data = try JSONEncoder().encode(MacAppSettings())
        var legacy = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        legacy.removeValue(forKey: "windowTransparency")
        legacy["translucentWindow"] = enabled
        let restored = try JSONDecoder().decode(MacAppSettings.self,
            from: JSONSerialization.data(withJSONObject: legacy))
        #expect(restored.windowTransparency == (enabled ? 0.7 : 0))
    }

    @MainActor
    @Test func transparencyStepsAndOfflinePausePersistAcrossRelaunch() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let model = makeAppModel(modelDirectory: directory, settingsPersistenceEnabled: true)
        model.webSearchEnabled = true
        model.pauseWebSearchWhenOffline = true
        for percentage in [0.3, 0.8, 0.0, 1.0] {
            model.windowTransparency = percentage
            model.flushPendingSettings()
            let restored = makeAppModel(modelDirectory: directory, settingsPersistenceEnabled: true)
            #expect(restored.windowTransparency == percentage)
            #expect(restored.webSearchEnabled)
            #expect(restored.pauseWebSearchWhenOffline)
        }
    }

    @Test func workspacePermissionsDefaultOffAndPersist() throws {
        let data = try JSONEncoder().encode(MacAppSettings())
        var old = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        for key in ["codingWriteEnabled", "codingReviewEnabled", "codingCommandEnabled", "codingNetworkEnabled", "codingFolderID"] { old.removeValue(forKey: key) }
        var settings = try JSONDecoder().decode(MacAppSettings.self, from: JSONSerialization.data(withJSONObject: old))
        #expect(!settings.codingWriteEnabled && !settings.codingReviewEnabled && !settings.codingCommandEnabled && !settings.codingNetworkEnabled)
        settings.codingWriteEnabled = true
        settings.codingReviewEnabled = true
        settings.codingCommandEnabled = true
        settings.codingNetworkEnabled = true
        settings.codingFolderID = UUID().uuidString
        let restored = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(settings))
        #expect(restored == settings)
    }

    @Test func offlinePauseMigratesAndRoundTripsWithoutChangingWebIntent() throws {
        let original = MacAppSettings()
        let data = try JSONEncoder().encode(original)
        var legacy = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        legacy.removeValue(forKey: "pauseWebSearchWhenOffline")
        legacy["webSearchEnabled"] = true
        let migrated = try JSONDecoder().decode(MacAppSettings.self,
            from: JSONSerialization.data(withJSONObject: legacy))
        #expect(migrated.webSearchEnabled)
        #expect(!migrated.pauseWebSearchWhenOffline)
        var updated = migrated
        updated.pauseWebSearchWhenOffline = true
        let decoded = try JSONDecoder().decode(MacAppSettings.self,
            from: JSONEncoder().encode(updated))
        #expect(decoded == updated)
    }

    @Test func wikipediaFallbackDefaultsOnForFreshInstallsAndOffWhenMigrating() throws {
        let fresh = MacAppSettings()
        #expect(fresh.webSearchWikipediaFallback)
        let data = try JSONEncoder().encode(fresh)
        var legacy = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        legacy.removeValue(forKey: "webSearchWikipediaFallback")
        let migrated = try JSONDecoder().decode(MacAppSettings.self,
            from: JSONSerialization.data(withJSONObject: legacy))
        #expect(!migrated.webSearchWikipediaFallback)
    }

    /// `tuff serve` reads the app's memory settings without ever writing the
    /// file, so the Background API uses the Context chosen in Settings (#55).
    @Test func serverReadsSavedProfileWithoutTouchingTheFile() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let key = TUFFModelID.ornith15_35B_A3B.rawValue
        #expect(AppModelSettingsProfile.saved(forKey: key, modelsRoot: root) == nil)
        var manual = AppModelSettingsProfile.defaults(for: key)
        manual.automaticMemory = false
        manual.contextTokens = AppContextLengthOption.sixtyFourK.tokens
        let directory = root.appendingPathComponent("ornith-35b.gturbo", isDirectory: true)
        try MacAppSettingsFileStore.save(MacAppSettings(modelProfiles: [key: manual]),
                                         forModelDirectory: directory)
        let file = MacAppSettingsFileStore.fileURL(forModelDirectory: directory)
        let written = try Data(contentsOf: file)
        #expect(AppModelSettingsProfile.saved(forKey: key, modelsRoot: root) == manual)
        #expect(AppModelSettingsProfile.saved(forKey: "gemma4-26b-a4b", modelsRoot: root) == nil)
        #expect(try Data(contentsOf: file) == written)

        var newer = try #require(JSONSerialization.jsonObject(with: written) as? [String: Any])
        newer["version"] = MacAppSettings.currentVersion + 1
        let newerData = try JSONSerialization.data(withJSONObject: newer)
        try newerData.write(to: file)
        #expect(AppModelSettingsProfile.saved(forKey: key, modelsRoot: root) == nil)
        #expect(try Data(contentsOf: file) == newerData)
    }

    @Test func settingsFileLivesBesideModelDirectory() {
        let model = URL(fileURLWithPath: "/tmp/TUFF/gemma4.gturbo",
                        isDirectory: true)
        #expect(MacAppSettingsFileStore.fileURL(forModelDirectory: model).path
            == "/tmp/TUFF/mac-app-settings.json")
    }

    @Test func missingFileCreatesReadableDefaults() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)

        #expect(settings == MacAppSettings())
        #expect(FileManager.default.fileExists(atPath: fileURL.path))
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self,
            from: Data(contentsOf: fileURL))
        #expect(decoded == MacAppSettings())
    }

    @Test func malformedFileIsReplacedWithDefaults() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        try Data("not json".utf8).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        #expect(settings == MacAppSettings())
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self,
            from: Data(contentsOf: fileURL))
        #expect(decoded == MacAppSettings())
    }

    @Test func settingsTooOldToMigrateAreKeptBesideTheDefaults() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let old = Data(#"{"version": 6, "systemPrompt": "mine"}"#.utf8)
        try old.write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        #expect(settings == MacAppSettings())
        let backup = root.appendingPathComponent(MacAppSettings.preMigrationBackupName)
        #expect(try Data(contentsOf: backup) == old)
        #expect(try JSONDecoder().decode(MacAppSettings.self, from: Data(contentsOf: fileURL)) == MacAppSettings())
    }

    @Test func settingsThatCannotBeKeptAreLeftInPlace() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let old = Data(#"{"version": 6}"#.utf8)
        try old.write(to: fileURL)
        // A folder where the backup would go is never removed.
        let folder = root.appendingPathComponent(MacAppSettings.preMigrationBackupName)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        try Data("keep".utf8).write(to: folder.appendingPathComponent("inside"))

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        #expect(settings == MacAppSettings())
        #expect(try Data(contentsOf: fileURL) == old)
        #expect(try Data(contentsOf: folder.appendingPathComponent("inside")) == Data("keep".utf8))
    }

    @Test func invalidValuesAreReplacedWithDefaults() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let invalid = MacAppSettings(contextTokens: 123)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        try JSONEncoder().encode(invalid).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        #expect(settings == MacAppSettings())
    }

    /// One value this build does not know, such as a choice a later release
    /// added, must not cost the user their system prompts.
    @Test func settingsThatCannotBeReadAreKeptBesideTheDefaults() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        var settings = MacAppSettings()
        settings.setProfile(AppModelSettingsProfile(systemPrompt: "Mine"), for: "qwen")
        let text = String(decoding: try JSONEncoder().encode(settings), as: UTF8.self)
        let later = Data(text.replacingOccurrences(
            of: #""appearanceMode":"system""#, with: #""appearanceMode":"sepia""#).utf8)
        #expect(later != Data(text.utf8))
        try later.write(to: fileURL)

        #expect(MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model) == MacAppSettings())
        let backup = root.appendingPathComponent(MacAppSettings.unreadableBackupName)
        #expect(try Data(contentsOf: backup) == later)
    }

    /// When the unreadable file cannot be set aside, later changes must not
    /// be saved over it either.
    @Test(arguments: [
        #"{"version": 7, "modelProfiles": {"qwen": {"systemPrompt": "Mine"}}}"#,
        String(decoding: try! JSONEncoder().encode(MacAppSettings(contextTokens: 123)), as: UTF8.self),
    ])
    func settingsThatCouldNotBeSetAsideAreNotOverwritten(file: String) throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let mine = Data(file.utf8)
        try mine.write(to: fileURL)
        let backup = root.appendingPathComponent(MacAppSettings.unreadableBackupName)
        try FileManager.default.createDirectory(at: backup, withIntermediateDirectories: false)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)
        #expect(throws: (any Error).self) {
            try MacAppSettingsFileStore.save(settings, forModelDirectory: model)
        }
        #expect(try Data(contentsOf: fileURL) == mine)
        try FileManager.default.removeItem(at: backup)
        try MacAppSettingsFileStore.save(settings, forModelDirectory: model)
        #expect(try Data(contentsOf: backup) == mine)
    }

    @Test func reasoningDefaultsRoundTripPerModel() throws {
        let qwenKey = AppModelInstallDescriptor.qwen36.settingsProfileKey
        let gptKey = AppModelInstallDescriptor.descriptor(
            for: ModelVariant.gptOss_20B)!.settingsProfileKey
        var settings = MacAppSettings()
        settings.setProfile(AppModelSettingsProfile(
            defaultReasoning: .on,
            preserveThinking: true), for: qwenKey)
        settings.setProfile(AppModelSettingsProfile(
            contextTokens: 4_096,
            expertCacheSlots: 4,
            topKEnabled: false,
            defaultReasoningEffort: .high), for: gptKey)

        let decoded = try JSONDecoder().decode(
            MacAppSettings.self,
            from: JSONEncoder().encode(settings))

        #expect(decoded.profile(for: qwenKey).defaultReasoning == .on)
        #expect(decoded.profile(for: qwenKey).preserveThinking)
        #expect(decoded.profile(for: gptKey).defaultReasoningEffort == .high)
    }

    @Test func systemPromptRoundTripsAndDefaultsForOlderProfiles() throws {
        let profile = AppModelSettingsProfile(systemPrompt: "Answer briefly.")
        let encoded = try JSONEncoder().encode(profile)
        let decoded = try JSONDecoder().decode(
            AppModelSettingsProfile.self, from: encoded)

        #expect(decoded.systemPrompt == "Answer briefly.")

        var object = try #require(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        object.removeValue(forKey: "systemPrompt")
        let legacyData = try JSONSerialization.data(withJSONObject: object)
        let legacy = try JSONDecoder().decode(
            AppModelSettingsProfile.self, from: legacyData)
        #expect(legacy.systemPrompt.isEmpty)

        let minimax = AppModelSettingsProfile.defaults(for: "minimax-m2.7")
        #expect(minimax.systemPrompt
            == "You are MiniMax M2.7, a helpful AI assistant. "
                + "You are running locally on a Mac in an app called TUFF.")
    }

    /// Every model defaults to Balanced, saved archives included. The
    /// profiles differ in context alone and the extra context is free, so
    /// there is nothing to preserve by leaving an older archive on Speed.
    @Test func everyProfileDefaultsToBalanced() throws {
        #expect(AppModelSettingsProfile().automaticMemoryProfile == .balanced)
        #expect(AppModelSettingsProfile.defaults(for: MacAppSettings.defaultProfileKey)
            .automaticMemoryProfile == .balanced)

        var object = try #require(JSONSerialization.jsonObject(
            with: JSONEncoder().encode(AppModelSettingsProfile()))
            as? [String: Any])
        object.removeValue(forKey: "automaticMemoryProfile")
        let decoded = try JSONDecoder().decode(
            AppModelSettingsProfile.self,
            from: try JSONSerialization.data(withJSONObject: object))

        #expect(decoded.automaticMemoryProfile == .balanced)
    }

    @Test(arguments: AppAutomaticMemoryProfile.allCases)
    func theAutoProfileRoundTrips(_ profile: AppAutomaticMemoryProfile) throws {
        var written = AppModelSettingsProfile()
        written.automaticMemoryProfile = profile
        let decoded = try JSONDecoder().decode(
            AppModelSettingsProfile.self,
            from: try JSONEncoder().encode(written))

        #expect(decoded.automaticMemoryProfile == profile)
        #expect(decoded == written)
    }

    @MainActor
    @Test func systemPromptSurvivesAnAppModelRelaunch() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent(
            "gemma4.gturbo", isDirectory: true)

        let first = makeAppModel(
            modelDirectory: modelDirectory,
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            settingsPersistenceEnabled: true)
        first.modelSystemPrompt = "Persist this instruction."

        let relaunched = makeAppModel(
            modelDirectory: modelDirectory,
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            settingsPersistenceEnabled: true)
        #expect(relaunched.modelSystemPrompt == "Persist this instruction.")
    }

    @Test func gptDefaultsRepresentDisabledTopKWithAValidStoredValue() throws {
        let key = try #require(AppModelInstallDescriptor.descriptor(
            for: ModelVariant.gptOss_20B)?.settingsProfileKey)
        let profile = AppModelSettingsProfile.defaults(for: key)

        #expect(!profile.topKEnabled)
        #expect(profile.topK == 1)
        #expect(profile.isValid())
    }

    @MainActor
    @Test func selectingModelsSavesAndLoadsTheirOwnProfiles() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let gemmaDirectory = root.appendingPathComponent(
            "gemma4.gturbo", isDirectory: true)
        let qwenDirectory = root.appendingPathComponent(
            "qwen36.gturbo", isDirectory: true)
        let gemmaKey = AppModelInstallDescriptor.gemma4_26B_A4B.settingsProfileKey
        let qwenKey = AppModelInstallDescriptor.qwen36.settingsProfileKey
        var settings = MacAppSettings()
        settings.setProfile(MacModelSettings(temperature: 0.1), for: gemmaKey)
        settings.setProfile(MacModelSettings(temperature: 0.7), for: qwenKey)
        try MacAppSettingsFileStore.save(
            settings, forModelDirectory: gemmaDirectory)

        let qwen = ModelInstallCoordinator(
            descriptor: .qwen36,
            directoryURL: qwenDirectory,
            client: MockModelInstallerClient(descriptor: .qwen36))
        let model = makeAppModel(
            modelDirectory: gemmaDirectory,
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            otherInstalls: [qwen],
            settingsPersistenceEnabled: true)
        let gemma = try #require(
            model.installs.first { $0.descriptor == .gemma4_26B_A4B })

        #expect(model.temperature == 0.1)
        model.temperature = 0.55
        model.selectModel(qwen)
        #expect(model.temperature == 0.7)
        model.selectModel(gemma)
        #expect(model.temperature == 0.55)

        let saved = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: gemmaDirectory,
            profileKey: gemmaKey)
        #expect(saved.profile(for: gemmaKey).temperature == 0.55)
        #expect(saved.profile(for: qwenKey).temperature == 0.7)
    }

    @MainActor
    @Test func editingANonselectedProfileDoesNotChangeTheActiveModel() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let gemmaDirectory = root.appendingPathComponent(
            "gemma4.gturbo", isDirectory: true)
        let qwenDirectory = root.appendingPathComponent(
            "qwen36.gturbo", isDirectory: true)
        let qwen = ModelInstallCoordinator(
            descriptor: .qwen36,
            directoryURL: qwenDirectory,
            client: MockModelInstallerClient(descriptor: .qwen36))
        let model = makeAppModel(
            modelDirectory: gemmaDirectory,
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            otherInstalls: [qwen],
            settingsPersistenceEnabled: true)
        var qwenProfile = model.settingsProfile(for: qwen)
        qwenProfile.automaticMemory = false
        qwenProfile.contextTokens = 32_768
        qwenProfile.temperature = 0.65
        qwenProfile.defaultReasoning = .on
        qwenProfile.preserveThinking = true

        model.updateSettingsProfile(qwenProfile, for: qwen)

        #expect(model.selectedModelID != qwen.id)
        // Gemma's own resolved context, not the 32K just written to Qwen.
        #expect(model.maxContextTokens != 32_768)
        #expect(model.temperature == 0.2)
        let saved = model.settingsProfile(for: qwen)
        #expect(saved.contextTokens == 32_768)
        #expect(saved.temperature == 0.65)
        #expect(saved.defaultReasoning == .on)
        #expect(saved.preserveThinking)
    }

    @Test func sendMessageOptionsUseUserFacingOrderAndLabels() {
        #expect(AppNewlineShortcut.sendMessageOptions == [.shiftReturn, .return])
        #expect(AppNewlineShortcut.shiftReturn.sendMessageLabel == "Return")
        #expect(AppNewlineShortcut.return.sendMessageLabel == "Command-Return")
    }

    @MainActor
    @Test func appModelLoadsAndSavesPersistedSettings() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(
            at: modelDirectory,
            withIntermediateDirectories: true)
        let initial = MacAppSettings(
            automaticMemory: false,
            contextTokens: 8_192,
            expertCacheSlots: 24,
            temperature: 0.4,
            topKEnabled: false,
            topK: 32,
            topPEnabled: false,
            topP: 0.8,
            prefillEnabled: false,
            newlineShortcut: .shiftReturn,
            showPromptExamples: false,
            sentPromptBehavior: .clear)
        try MacAppSettingsFileStore.save(initial, forModelDirectory: modelDirectory)

        let model = makeAppModel(
            modelDirectory: modelDirectory,
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            settingsPersistenceEnabled: true)
        #expect(model.maxContextTokens == 8_192)
        #expect(model.runtimeOptions.expertCacheSlots == 24)
        #expect(model.temperature == 0.4)
        #expect(!model.topKEnabled)
        #expect(model.topK == 32)
        #expect(!model.topPEnabled)
        #expect(model.topP == 0.8)
        #expect(!model.runtimeOptions.prefillEnabled)
        #expect(model.newlineShortcut == .shiftReturn)
        #expect(!model.showPromptExamples)
        #expect(model.sentPromptBehavior == .clear)

        model.temperature = 0.6
        model.runtimeOptions.expertCacheSlots = 32
        model.runtimeOptions.prefillEnabled = true
        let beforeGenerate = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: modelDirectory)
        #expect(beforeGenerate == initial)

        model.loadState = .ready(modelDirectory: modelDirectory, loadSeconds: 0)
        model.promptText = "Save these settings"
        model.run()
        let saved = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: modelDirectory)
        #expect(saved.profile(for: MacAppSettings.defaultProfileKey).temperature == 0.6)
        #expect(saved.profile(for: MacAppSettings.defaultProfileKey).expertCacheSlots == 32)
        #expect(saved.profile(for: MacAppSettings.defaultProfileKey).prefillEnabled)
        #expect(saved.newlineShortcut == .shiftReturn)
        #expect(!saved.showPromptExamples)
        #expect(saved.sentPromptBehavior == .clear)
        model.cancel()
    }

    @MainActor
    @Test func autoPreservesAndRestoresTheManualMemoryProfile() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent(
            "gemma4.gturbo", isDirectory: true)
        let key = AppModelInstallDescriptor.gemma4_26B_A4B.settingsProfileKey
        var initial = MacAppSettings()
        initial.setProfile(AppModelSettingsProfile(
            automaticMemory: true,
            contextTokens: 32_768,
            expertCacheSlots: 24,
            temperature: 0.4,
            prefillEnabled: false, denseResidentLayerCount: 3), for: key)
        try MacAppSettingsFileStore.save(
            initial, forModelDirectory: modelDirectory)
        let model = makeAppModel(
            modelDirectory: modelDirectory,
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            settingsPersistenceEnabled: true)
        let selected = try #require(
            model.installs.first { $0.id == model.selectedModelID })

        #expect(model.automaticMemory)
        // Auto chooses a legal allocation from all-layer layout counts on
        // this fixture's small device, while retaining the manual profile.
        #expect(model.maxContextTokens != 32_768)
        #expect(AppRuntimeOptions.allowedSlotCounts.contains(model.runtimeOptions.expertCacheSlots))
        #expect(model.runtimeOptions.expertCacheSlots != 24)
        #expect(model.runtimeOptions.prefillEnabled == (model.runtimeOptions.expertCacheSlots >= 16))

        var effective = model.settingsProfile(for: selected)
        effective.temperature = 0.6
        model.updateSettingsProfile(effective, for: selected)
        // Profile edits are coalesced — the sliders and the prompt editor call
        // this per tick and per keystroke — so the write is asked for before
        // the file is read back.
        model.flushPendingSettings()
        let whileAutomatic = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: modelDirectory,
            profileKey: key).profile(for: key)
        #expect(whileAutomatic.automaticMemory)
        #expect(whileAutomatic.contextTokens == 32_768)
        #expect(whileAutomatic.expertCacheSlots == 24)
        #expect(!whileAutomatic.prefillEnabled)
        #expect(whileAutomatic.denseResidentLayerCount == 3)
        #expect(whileAutomatic.temperature == 0.6)

        model.setAutomaticMemory(false, for: selected)

        #expect(!model.automaticMemory)
        #expect(model.maxContextTokens == 32_768)
        #expect(model.runtimeOptions.expertCacheSlots == 24)
        #expect(!model.runtimeOptions.prefillEnabled)
        #expect(model.runtimeOptions.denseResidencyPolicy == .bounded(residentLayers: [0, 1, 2]))
    }

    /// A file written before zoom existed has no key for it, and must open at
    /// 100% rather than failing validation and being replaced by defaults.
    @Test func settingsWrittenBeforeZoomExistedOpenAtActualSize() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: modelDirectory)
        var previous = MacAppSettings()
        previous.newlineShortcut = .shiftReturn
        try MacAppSettingsFileStore.save(previous, forModelDirectory: modelDirectory)
        var json = try JSONSerialization.jsonObject(
            with: Data(contentsOf: fileURL)) as? [String: Any] ?? [:]
        json.removeValue(forKey: "zoomLevel")
        try JSONSerialization.data(withJSONObject: json).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: modelDirectory)

        #expect(settings.zoomLevel == .percent100)
        #expect(settings.newlineShortcut == .shiftReturn,
                "the rest of the file must survive the missing key")
    }

    @MainActor
    @Test func changingModelDirectoryLoadsItsNewlineShortcut() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let first = root.appendingPathComponent("first/model.gturbo", isDirectory: true)
        let second = root.appendingPathComponent("second/model.gturbo", isDirectory: true)
        try MacAppSettingsFileStore.save(
            MacAppSettings(newlineShortcut: .return, showPromptExamples: true),
            forModelDirectory: first)
        try MacAppSettingsFileStore.save(
            MacAppSettings(newlineShortcut: .shiftReturn, showPromptExamples: false),
            forModelDirectory: second)
        let model = makeAppModel(
            modelDirectory: first,
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            settingsPersistenceEnabled: true)
        #expect(model.newlineShortcut == .return)
        #expect(model.showPromptExamples)

        model.setModelURL(second)

        #expect(model.newlineShortcut == .shiftReturn)
        #expect(!model.showPromptExamples)
    }

    /// Phase D item 15. The newer-version branch says "Every key decodes with
    /// `decodeIfPresent`, so it reads cleanly", and that is false: required keys
    /// still use a hard `decode`. So a newer-version file whose schema moved one
    /// throws inside `JSONDecoder().decode` *before* the version guard is
    /// reached, and lands in the `catch` that deletes the file - destroying a
    /// newer build's settings, which is the exact outcome that branch exists to
    /// prevent. A version bump that cannot change the schema protects nothing.
    @Test func aNewerSettingsFileSurvivesAKeyThisBuildDoesNotKnow() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: modelDirectory)

        // A plausible future version with a schema this build does not
        // understand. Derived from the current version rather than written as
        // a literal, so bumping the schema cannot quietly turn this case into
        // "the build reads its own version" — which is what happened when the
        // zoom setting took version 7.
        let newer = """
        {
          "version": \(MacAppSettings.currentVersion + 1),
          "profilesByModel": {}
        }
        """
        try Data(newer.utf8).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: modelDirectory)

        #expect(settings == MacAppSettings(), "this build must run on defaults")
        #expect(FileManager.default.fileExists(atPath: fileURL.path),
                "a newer build's settings file was deleted by an older build")
        #expect(try String(contentsOf: fileURL, encoding: .utf8) == newer,
                "a newer build's settings file was rewritten by an older build")
    }

    /// Phase D item 16. RDADVISE is a Picker in `InspectorView` bound to
    /// `runtimeOptions.rdadvisePolicy`, and `RUNTIME_CONTROLS.md` lists it as an
    /// app control - but it had no `CodingKey`, so every relaunch silently
    /// reverted it while the UI kept offering it as a persistent setting.
    @Test func rdadviseSurvivesARelaunch() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)

        try MacAppSettingsFileStore.save(
            MacAppSettings(rdadvisePolicy: .bounded),
            forModelDirectory: modelDirectory)
        let reloaded = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: modelDirectory)

        #expect(reloaded.profile(for: MacAppSettings.defaultProfileKey).rdadvisePolicy == .bounded)
    }


    // MARK: - Live editing of a model that is not selected

    /// Two models installed side by side, so a profile can be edited while its
    /// model is not the one the app is focused on.
    @MainActor
    private func makeTwoModelHost(
        root: URL,
        persistence: Bool = true,
        conversationStore: AppConversationStore = AppConversationStore()
    ) -> (model: AppModel, gemma: ModelInstallCoordinator, qwen: ModelInstallCoordinator) {
        let gemmaDirectory = root.appendingPathComponent(
            "gemma4.gturbo", isDirectory: true)
        let qwenDirectory = root.appendingPathComponent(
            "qwen36.gturbo", isDirectory: true)
        let qwen = ModelInstallCoordinator(
            descriptor: .qwen36,
            directoryURL: qwenDirectory,
            client: MockModelInstallerClient(descriptor: .qwen36))
        let model = makeAppModel(
            modelDirectory: gemmaDirectory,
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            otherInstalls: [qwen],
            conversationStore: conversationStore,
            settingsPersistenceEnabled: persistence)
        let gemma = model.installs.first { $0.descriptor == .gemma4_26B_A4B } ?? qwen
        return (model, gemma, qwen)
    }

    /// Editing one model must not disturb the model that is loaded, and the
    /// selected model's own edits must not be lost to a sibling's write —
    /// they share one settings file.
    @MainActor
    @Test func editsToBothModelsSurviveOneAnother() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = makeTwoModelHost(root: root)
        let gemmaKey = AppModelInstallDescriptor.gemma4_26B_A4B.settingsProfileKey
        let qwenKey = AppModelInstallDescriptor.qwen36.settingsProfileKey

        var qwenProfile = host.model.settingsProfile(for: host.qwen)
        qwenProfile.temperature = 0.65
        host.model.updateSettingsProfile(qwenProfile, for: host.qwen)
        var gemmaProfile = host.model.settingsProfile(for: host.gemma)
        gemmaProfile.temperature = 0.15
        host.model.updateSettingsProfile(gemmaProfile, for: host.gemma)
        host.model.flushPendingSettings()

        #expect(host.model.temperature == 0.15, "the selected model still runs its own")
        let saved = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: host.gemma.directoryURL,
            profileKey: gemmaKey)
        #expect(saved.profile(for: gemmaKey).temperature == 0.15)
        #expect(saved.profile(for: qwenKey).temperature == 0.65)
    }

    /// Selecting a model whose edit has not been written yet must adopt the
    /// edit, not the file it is still on its way to. Reading the file here is
    /// what would put a stale snapshot on screen.
    @MainActor
    @Test func selectingAModelAdoptsItsUnwrittenEdit() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = makeTwoModelHost(root: root)
        var profile = host.model.settingsProfile(for: host.qwen)
        profile.temperature = 0.65
        profile.automaticMemory = false
        profile.contextTokens = AppContextLengthOption.thirtyTwoK.tokens

        // No flush: the write is still sitting behind the debounce.
        host.model.updateSettingsProfile(profile, for: host.qwen)
        host.model.selectModel(host.qwen)

        #expect(host.model.selectedModelID == host.qwen.id)
        #expect(host.model.temperature == 0.65)
        #expect(host.model.maxContextTokens == AppContextLengthOption.thirtyTwoK.tokens)
    }

    /// Auto on a model that is not selected has to behave exactly as it does
    /// on the selected one: its plan shows through, and the manual context and
    /// cache underneath survive to be handed back.
    @MainActor
    @Test func automaticMemoryOnANonselectedModelKeepsItsManualSettings() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let qwenKey = AppModelInstallDescriptor.qwen36.settingsProfileKey
        var settings = MacAppSettings()
        settings.setProfile(AppModelSettingsProfile(
            automaticMemory: false,
            contextTokens: AppContextLengthOption.thirtyTwoK.tokens,
            expertCacheSlots: 24,
            prefillEnabled: false), for: qwenKey)
        try MacAppSettingsFileStore.save(
            settings,
            forModelDirectory: root.appendingPathComponent(
                "gemma4.gturbo", isDirectory: true))
        let host = makeTwoModelHost(root: root)

        host.model.setAutomaticMemory(true, for: host.qwen)

        let automatic = host.model.settingsProfile(for: host.qwen)
        let plan = try #require(host.model.automaticMemoryPlan(for: host.qwen))
        #expect(automatic.automaticMemory)
        #expect(automatic.contextTokens == plan.contextTokens,
                "Auto's plan is what the screen shows")
        #expect(automatic.expertCacheSlots == plan.expertCacheSlots)

        // Whatever Auto resolved, the manual choices are still what is stored.
        host.model.flushPendingSettings()
        let saved = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: host.qwen.directoryURL,
            profileKey: qwenKey).profile(for: qwenKey)
        #expect(saved.automaticMemory)
        #expect(saved.contextTokens == AppContextLengthOption.thirtyTwoK.tokens)
        #expect(saved.expertCacheSlots == 24)
        #expect(!saved.prefillEnabled)

        host.model.setAutomaticMemory(false, for: host.qwen)

        let manual = host.model.settingsProfile(for: host.qwen)
        #expect(!manual.automaticMemory)
        #expect(manual.contextTokens == AppContextLengthOption.thirtyTwoK.tokens)
        #expect(manual.expertCacheSlots == 24)
        #expect(!manual.prefillEnabled)
    }

    @MainActor
    @Test func anInvalidProfileIsRefusedForANonselectedModelToo() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = makeTwoModelHost(root: root)
        var profile = host.model.settingsProfile(for: host.qwen)
        profile.automaticMemory = false
        profile.temperature = 0.42
        host.model.updateSettingsProfile(profile, for: host.qwen)

        profile.temperature = 9
        host.model.updateSettingsProfile(profile, for: host.qwen)

        #expect(host.model.settingsProfile(for: host.qwen).temperature == 0.42)
    }

    /// The app-wide settings own their persistence now, so the Settings pane
    /// and the Settings menu can both bind straight to the property. Both
    /// still have to reach disk on the write itself, not on a flush.
    @MainActor
    @Test func appWideSettingsPersistOnAssignment() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let model = makeAppModel(
            modelDirectory: modelDirectory,
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            settingsPersistenceEnabled: true)

        model.newlineShortcut = .return
        model.showPromptExamples = true
        model.sentPromptBehavior = .keep
        model.loadModelOnLaunch = true
        model.accentColorMode = .system
        model.zoomLevel = .percent150

        let saved = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: modelDirectory)
        #expect(saved.newlineShortcut == .return)
        #expect(saved.showPromptExamples)
        #expect(saved.sentPromptBehavior == .keep)
        #expect(saved.loadModelOnLaunch)
        #expect(saved.accentColorMode == .system)
        #expect(saved.zoomLevel == .percent150)
    }

    @MainActor
    @Test func aMalformedAccentHexIsIgnored() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = makeAppModel(
            modelDirectory: root.appendingPathComponent("gemma4.gturbo", isDirectory: true),
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            settingsPersistenceEnabled: true)
        model.setCustomAccentColorHex("#123456")

        // Four digits: what "#6F4DFF" looks like halfway through being typed,
        // and not one of the two lengths that parse.
        model.setCustomAccentColorHex("#6F4D")

        #expect(model.customAccentColorHex == "#123456")
    }

    @MainActor
    @Test func deletingSelectedChatSavesItsPendingProfile() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = AppConversationStore()
        let gemmaKey = AppModelInstallDescriptor.gemma4_26B_A4B.settingsProfileKey
        let qwenKey = AppModelInstallDescriptor.qwen36.settingsProfileKey
        store.recordCompletedTurn(AppChatTurn(prompt: "other", response: "answer"),
                                  attachments: [], modelID: qwenKey)
        store.startNewConversation(modelID: gemmaKey)
        store.recordCompletedTurn(AppChatTurn(prompt: "selected", response: "answer"),
                                  attachments: [], modelID: gemmaKey)
        let host = makeTwoModelHost(root: root, conversationStore: store)
        var profile = host.model.settingsProfile(for: host.gemma)
        profile.temperature = 0.15
        host.model.updateSettingsProfile(profile, for: host.gemma)

        host.model.deleteConversation(try #require(store.selectedConversation))
        host.model.flushPendingSettings()

        #expect(host.model.selectedModelID == host.qwen.id)
        let saved = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: host.gemma.directoryURL)
        #expect(saved.profile(for: gemmaKey).temperature == 0.15)
    }

    @MainActor
    @Test func changingDirectorySavesPendingEditsAtTheOldLocation() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = makeTwoModelHost(root: root)
        let oldDirectory = host.gemma.directoryURL
        var profile = host.model.settingsProfile(for: host.gemma)
        profile.temperature = 0.15
        host.model.updateSettingsProfile(profile, for: host.gemma)

        host.model.setModelURL(root.appendingPathComponent("new/model.gturbo"))
        host.model.flushPendingSettings()

        let saved = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: oldDirectory)
        #expect(saved.profile(for: host.gemma.descriptor.settingsProfileKey).temperature == 0.15)
        #expect(host.model.temperature != 0.15)
    }

    @MainActor
    @Test func failedNonselectedProfileWriteCanBeRetried() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = makeTwoModelHost(root: root)
        let blockedParent = root.appendingPathComponent("blocked")
        try Data("not a directory".utf8).write(to: blockedParent)
        host.qwen.setDirectory(blockedParent.appendingPathComponent("model.gturbo"))
        var profile = host.model.settingsProfile(for: host.qwen)
        profile.temperature = 0.65
        host.model.updateSettingsProfile(profile, for: host.qwen)
        host.model.flushPendingSettings()

        try FileManager.default.removeItem(at: blockedParent)
        host.model.flushPendingSettings()

        let saved = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: host.qwen.directoryURL,
            profileKey: host.qwen.descriptor.settingsProfileKey)
        #expect(saved.profile(for: host.qwen.descriptor.settingsProfileKey).temperature == 0.65)
    }

    private func makeTemporaryRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("MacAppSettingsTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: root,
            withIntermediateDirectories: true)
        return root
    }
    @MainActor
    @Test func changingModelDirectoryStillReleasesTheImageTower() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let first = root.appendingPathComponent("first/model.gturbo", isDirectory: true)
        let second = root.appendingPathComponent("second/model.gturbo", isDirectory: true)
        try MacAppSettingsFileStore.save(
            MacAppSettings(visionResidencyPolicy: .onDemand),
            forModelDirectory: first)
        try MacAppSettingsFileStore.save(
            MacAppSettings(visionResidencyPolicy: .keepReady),
            forModelDirectory: second)
        let model = makeAppModel(
            modelDirectory: first,
            installer: MockModelInstallerClient(descriptor: .gemma4_26B_A4B),
            settingsPersistenceEnabled: true)
        #expect(model.runtimeOptions.visionResidencyPolicy == .onDemand)

        model.setModelURL(second)

        #expect(model.runtimeOptions.visionResidencyPolicy == .onDemand,
                "a persisted keep-ready came back through the model path change")
    }

    @Test func editingDefaultsCannotOverwriteNewerSettings() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("model.gturbo")
        let url = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let data = Data(#"{"version":99,"future":"preserve"}"#.utf8)
        try data.write(to: url)
        var settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)
        settings.showPromptExamples = true
        #expect(throws: MacAppSettingsFileStore.NewerSettingsOnDisk.self) {
            try MacAppSettingsFileStore.save(settings, forModelDirectory: model)
        }
        #expect(try Data(contentsOf: url) == data)
    }

}
