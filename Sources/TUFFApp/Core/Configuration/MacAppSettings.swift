import Foundation
import TUFFModelCatalog
import TUFFInferenceTypes
import TUFFRuntimeDescriptions

public struct AppModelSettingsProfile: Codable, Equatable, Sendable {
    /// When enabled, TUFF resolves context/cache memory from this Mac's unified
    /// memory and the selected model's measured working-set profile.
    public var automaticMemory: Bool
    /// How Auto spends the spare budget: on generation speed, on context
    /// length, or between the two.
    public var automaticMemoryProfile: AppAutomaticMemoryProfile
    public var contextTokens: Int
    public var expertCacheSlots: Int
    public var temperature: Double
    public var topKEnabled: Bool
    public var topK: Int
    public var topPEnabled: Bool
    public var topP: Double
    public var prefillEnabled: Bool
    /// Nil retains all projection layers; zero streams all; positive retains
    /// that many whole layers. Auto preserves this manual override.
    public var denseResidentLayerCount: Int?
    public var visionResidencyPolicy: VisionResidencyPolicy
    public var rdadvisePolicy: AppRDAdvicePolicy
    public var defaultReasoning: ChatReasoning
    public var defaultReasoningEffort: GPTOSSReasoningEffort
    public var preserveThinking: Bool
    /// The system prompt sent ahead of every chat with this model. Catalog
    /// profiles start with TUFF's model-aware default; empty explicitly means
    /// none.
    ///
    /// Decoded with a default so an archive written by an older build loads.
    public var systemPrompt: String = ""

    public init(automaticMemory: Bool = true,
                automaticMemoryProfile: AppAutomaticMemoryProfile = .balanced,
                contextTokens: Int = AppContextLengthOption.eightK.tokens,
                expertCacheSlots: Int = 16,
                temperature: Double = 0.2,
                topKEnabled: Bool = true,
                topK: Int = 64,
                topPEnabled: Bool = true,
                topP: Double = 0.95,
                prefillEnabled: Bool = true,
                visionResidencyPolicy: VisionResidencyPolicy = .onDemand,
                rdadvisePolicy: AppRDAdvicePolicy = .off,
                defaultReasoning: ChatReasoning = .off,
                defaultReasoningEffort: GPTOSSReasoningEffort = .medium,
                preserveThinking: Bool = false,
                systemPrompt: String = "", denseResidentLayerCount: Int? = nil) {
        self.automaticMemory = automaticMemory
        self.automaticMemoryProfile = automaticMemoryProfile
        self.contextTokens = contextTokens
        self.expertCacheSlots = expertCacheSlots
        self.temperature = temperature
        self.topKEnabled = topKEnabled
        self.topK = topK
        self.topPEnabled = topPEnabled
        self.topP = topP
        self.prefillEnabled = prefillEnabled
        self.visionResidencyPolicy = visionResidencyPolicy
        self.rdadvisePolicy = rdadvisePolicy
        self.defaultReasoning = defaultReasoning
        self.defaultReasoningEffort = defaultReasoningEffort
        self.preserveThinking = preserveThinking
        self.systemPrompt = systemPrompt
        self.denseResidentLayerCount = denseResidentLayerCount
    }

    static func defaults(for profileKey: String) -> AppModelSettingsProfile {
        guard let id = TUFFModelID(rawValue: profileKey),
              let descriptor = TUFFModelCatalog.model(id: id) else {
            return AppModelSettingsProfile()
        }
        let defaults = descriptor.runtimeDefaults
        return AppModelSettingsProfile(
            contextTokens: defaults.contextTokens,
            expertCacheSlots: defaults.expertCacheSlots,
            temperature: defaults.temperature,
            topKEnabled: defaults.topK > 0,
            topK: max(1, defaults.topK),
            topP: defaults.topP,
            prefillEnabled: defaults.expertCacheSlots
                >= RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill,
            defaultReasoning: descriptor.reasoningControl == .alwaysOn ? .on : .off,
            systemPrompt: descriptor.defaultSystemPrompt)
    }

    func isValid() -> Bool {
        AppContextLengthOption.allCases.contains { $0.tokens == contextTokens }
            && (denseResidentLayerCount.map { (0...1024).contains($0) } ?? true)
            && AppRuntimeOptions.allowedSlotCounts.contains(expertCacheSlots)
            && temperature.isFinite && (0...2).contains(temperature)
            && (1...256).contains(topK)
            && topP.isFinite && (0.01...1).contains(topP)
            && (!prefillEnabled || expertCacheSlots
                >= RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill)
    }

    private enum CodingKeys: String, CodingKey {
        case automaticMemory
        case automaticMemoryProfile
        case contextTokens
        case expertCacheSlots
        case temperature
        case topKEnabled
        case topK
        case topPEnabled
        case topP
        case prefillEnabled
        case visionResidencyPolicy
        case rdadvisePolicy
        case defaultReasoning
        case defaultReasoningEffort
        case preserveThinking
        case systemPrompt
        case denseResidentLayerCount
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        automaticMemory = try container.decodeIfPresent(
            Bool.self, forKey: .automaticMemory) ?? true
        // Balanced, including for archives written before the profiles
        // existed. Those resolved Auto the way Speed does, but now that Auto
        // no longer buys expert-cache slots the profiles differ in context
        // alone, and the extra context is free: measured on Gemma 4 26B-A4B,
        // 7.69 tok/s at 8K against 7.67 at 16K, same peak memory. There is
        // nothing to preserve by leaving saved profiles on the shorter window.
        automaticMemoryProfile = try container.decodeIfPresent(
            AppAutomaticMemoryProfile.self, forKey: .automaticMemoryProfile) ?? .balanced
        contextTokens = try container.decode(Int.self, forKey: .contextTokens)
        expertCacheSlots = try container.decode(Int.self, forKey: .expertCacheSlots)
        temperature = try container.decode(Double.self, forKey: .temperature)
        topKEnabled = try container.decode(Bool.self, forKey: .topKEnabled)
        topK = try container.decode(Int.self, forKey: .topK)
        topPEnabled = try container.decode(Bool.self, forKey: .topPEnabled)
        topP = try container.decode(Double.self, forKey: .topP)
        prefillEnabled = try container.decode(Bool.self, forKey: .prefillEnabled)
        visionResidencyPolicy = try container.decodeIfPresent(
            VisionResidencyPolicy.self, forKey: .visionResidencyPolicy) ?? .onDemand
        rdadvisePolicy = try container.decodeIfPresent(
            AppRDAdvicePolicy.self, forKey: .rdadvisePolicy) ?? .off
        defaultReasoning = try container.decodeIfPresent(
            ChatReasoning.self, forKey: .defaultReasoning) ?? .off
        defaultReasoningEffort = try container.decodeIfPresent(
            GPTOSSReasoningEffort.self, forKey: .defaultReasoningEffort) ?? .medium
        preserveThinking = try container.decodeIfPresent(
            Bool.self, forKey: .preserveThinking) ?? false
        systemPrompt = try container.decodeIfPresent(
            String.self, forKey: .systemPrompt) ?? ""
        denseResidentLayerCount = try container.decodeIfPresent(Int.self, forKey: .denseResidentLayerCount)
    }

    public func manualDenseResidencyPolicy(for descriptor: AppModelInstallDescriptor) -> DenseResidencyPolicy {
        guard descriptor.projectionLayerCount > 0, let count = denseResidentLayerCount else { return .resident }
        let retained = min(descriptor.projectionLayerCount, max(0, count))
        return retained == descriptor.projectionLayerCount ? .resident : .bounded(residentLayers: Set(0..<retained))
    }
}

typealias MacModelSettings = AppModelSettingsProfile

public enum AppTitleGenerationTiming: String, CaseIterable, Codable, Identifiable, Sendable {
    case afterFirstReply
    case beforeFirstReply
    case keepFirstMessage

    public var id: String { rawValue }

    public var settingsLabel: String {
        switch self {
        case .afterFirstReply: "After first reply"
        case .beforeFirstReply: "Before first reply"
        case .keepFirstMessage: "Keep start of message"
        }
    }
}

struct MacAppSettings: Codable, Equatable, Sendable {
    static let fileName = "mac-app-settings.json"
    static let currentVersion = 7
    static let minimumMigratableVersion = 7
    /// Where a settings file too old to migrate is kept.
    static let preMigrationBackupName = "mac-app-settings.before-9.0.json"
    /// Where a settings file this build cannot read is kept.
    static let unreadableBackupName = "mac-app-settings.unreadable.json"
    /// Settings written before per-model profiles existed belonged to Gemma 4
    /// 26B-A4B, the default model at the time. The key stays on that model so
    /// those files keep loading into the profile they described.
    static let defaultProfileKey = TUFFModelID.gemma4_26B_A4B.rawValue

    var version: Int = currentVersion
    var modelProfiles: [String: AppModelSettingsProfile]
    var newlineShortcut: AppNewlineShortcut = .shiftReturn
    var showPromptExamples: Bool = false
    var sentPromptBehavior: AppSentPromptBehavior = .clear
    var loadModelOnLaunch: Bool = false
    /// Reveal a streaming answer at a steady pace instead of in the batches
    /// the engine sends. Display only; the answer and its timing are unchanged.
    var smoothStreaming: Bool = true
    /// Lets supported models speculate on greedy replies: multi-token
    /// prediction or prompt lookup. Same output either way; off runs
    /// plain decode. Also read by the local server at request time.
    var fasterReplies: Bool = true
    var appearanceMode: AppAppearanceMode = .system
    /// The desktop shows through behind the chat, blurred.
    var translucentWindow: Bool = true
    var windowTransparency: Double = 0.7
    var accentColorMode: AppAccentColorMode = .appDefault
    var customAccentColorHex: String = AppHexColor.defaultPurple.hexString
    var zoomLevel: AppZoomLevel = .default
    /// Lets this Mac download and load models its measured capabilities say it
    /// cannot host, and load a model at manual settings above Auto's budget.
    /// Applies to every model, because it is a statement about the person's
    /// willingness to risk swapping, not about one checkpoint.
    var bypassModelRestrictions: Bool = false
    /// Composer switches for web search and local file search. Off until the
    /// person turns them on; they stay as last set.
    var webSearchEnabled: Bool = false
    var pauseWebSearchWhenOffline: Bool = false
    /// Web searches and page reads go through the sandbox. Off until the
    /// person turns it on; files written before it existed load as off.
    var runWebInSandbox: Bool = false
    /// Reading the folders chosen for file search happens in a second
    /// sandbox with no network. Off until the person turns it on.
    var runFilesInSandbox: Bool = false
    var fileSearchEnabled: Bool = false
    var codingWriteEnabled: Bool = false
    var codingReviewEnabled: Bool = false
    var codingCommandEnabled: Bool = false
    var codingNetworkEnabled: Bool = false
    var codingFolderID: String? = nil
    var mcpEnabled: Bool = false
    var subagentEnabled: Bool = false
    var crossChatContextEnabled: Bool = false
    var searchProvider: AppSearchProviderKind = .duckDuckGo
    var webSearchWikipediaFallback: Bool = true
    var titleGenerationTiming: AppTitleGenerationTiming = .afterFirstReply
    /// Empty means use the same model as the chat.
    var titleGenerationModelID: String = ""

    static func normalizedWindowTransparency(_ value: Double) -> Double {
        guard value.isFinite else { return 0.7 }
        return (min(1, max(0, value)) * 10).rounded() / 10
    }

    private enum CodingKeys: String, CodingKey {
        case version
        case modelProfiles
        case newlineShortcut
        case showPromptExamples
        case sentPromptBehavior
        case loadModelOnLaunch
        case smoothStreaming
        case fasterReplies
        case appearanceMode
        case translucentWindow
        case windowTransparency
        case accentColorMode
        case customAccentColorHex
        case bypassModelRestrictions
        case zoomLevel
        case webSearchEnabled
        case pauseWebSearchWhenOffline
        case runWebInSandbox
        case runFilesInSandbox
        case fileSearchEnabled
        case codingWriteEnabled, codingReviewEnabled, codingCommandEnabled, codingNetworkEnabled, codingFolderID
        case mcpEnabled, subagentEnabled, crossChatContextEnabled
        case searchProvider
        case webSearchWikipediaFallback
        case titleGenerationTiming, titleGenerationModelID
    }

    init(version: Int = currentVersion,
         automaticMemory: Bool = true,
         contextTokens: Int = AppContextLengthOption.eightK.tokens,
         expertCacheSlots: Int = 16,
         temperature: Double = 0.2,
         topKEnabled: Bool = true,
         topK: Int = 64,
         topPEnabled: Bool = true,
         topP: Double = 0.95,
         prefillEnabled: Bool = true,
         newlineShortcut: AppNewlineShortcut = .shiftReturn,
         showPromptExamples: Bool = false,
         sentPromptBehavior: AppSentPromptBehavior = .clear,
         visionResidencyPolicy: VisionResidencyPolicy = .onDemand,
         rdadvisePolicy: AppRDAdvicePolicy = .off,
         loadModelOnLaunch: Bool = false,
         accentColorMode: AppAccentColorMode = .appDefault,
         customAccentColorHex: String = AppHexColor.defaultPurple.hexString,
         bypassModelRestrictions: Bool = false,
         zoomLevel: AppZoomLevel = .default,
         modelProfiles: [String: AppModelSettingsProfile]? = nil) {
        self.version = version
        self.modelProfiles = modelProfiles ?? [Self.defaultProfileKey: AppModelSettingsProfile(
            automaticMemory: automaticMemory,
            contextTokens: contextTokens,
            expertCacheSlots: expertCacheSlots,
            temperature: temperature,
            topKEnabled: topKEnabled,
            topK: topK,
            topPEnabled: topPEnabled,
            topP: topP,
            prefillEnabled: prefillEnabled,
            visionResidencyPolicy: visionResidencyPolicy,
            rdadvisePolicy: rdadvisePolicy,
            systemPrompt: AppModelSettingsProfile.defaults(
                for: Self.defaultProfileKey).systemPrompt)]
        self.newlineShortcut = newlineShortcut
        self.showPromptExamples = showPromptExamples
        self.sentPromptBehavior = sentPromptBehavior
        self.loadModelOnLaunch = loadModelOnLaunch
        self.accentColorMode = accentColorMode
        self.customAccentColorHex = customAccentColorHex
        self.bypassModelRestrictions = bypassModelRestrictions
        self.zoomLevel = zoomLevel
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        version = try container.decode(Int.self, forKey: .version)
        modelProfiles = try container.decode(
            [String: AppModelSettingsProfile].self, forKey: .modelProfiles)
        newlineShortcut = try container.decodeIfPresent(
            AppNewlineShortcut.self, forKey: .newlineShortcut) ?? .shiftReturn
        showPromptExamples = try container.decodeIfPresent(
            Bool.self, forKey: .showPromptExamples) ?? false
        sentPromptBehavior = try container.decodeIfPresent(
            AppSentPromptBehavior.self, forKey: .sentPromptBehavior) ?? .clear
        loadModelOnLaunch = try container.decodeIfPresent(
            Bool.self, forKey: .loadModelOnLaunch) ?? false
        smoothStreaming = try container.decodeIfPresent(
            Bool.self, forKey: .smoothStreaming) ?? true
        fasterReplies = try container.decodeIfPresent(
            Bool.self, forKey: .fasterReplies) ?? true
        appearanceMode = try container.decodeIfPresent(
            AppAppearanceMode.self, forKey: .appearanceMode) ?? .system
        translucentWindow = try container.decodeIfPresent(
            Bool.self, forKey: .translucentWindow) ?? true
        windowTransparency = Self.normalizedWindowTransparency(
            try container.decodeIfPresent(Double.self, forKey: .windowTransparency)
                ?? (translucentWindow ? 0.7 : 0))
        translucentWindow = windowTransparency > 0
        accentColorMode = try container.decodeIfPresent(
            AppAccentColorMode.self, forKey: .accentColorMode) ?? .appDefault
        customAccentColorHex = try container.decodeIfPresent(
            String.self, forKey: .customAccentColorHex)
            ?? AppHexColor.defaultPurple.hexString
        bypassModelRestrictions = try container.decodeIfPresent(
            Bool.self, forKey: .bypassModelRestrictions) ?? false
        zoomLevel = try container.decodeIfPresent(
            AppZoomLevel.self, forKey: .zoomLevel) ?? .default
        pauseWebSearchWhenOffline = try container.decodeIfPresent(
            Bool.self, forKey: .pauseWebSearchWhenOffline) ?? false
        runWebInSandbox = try container.decodeIfPresent(
            Bool.self, forKey: .runWebInSandbox) ?? false
        runFilesInSandbox = try container.decodeIfPresent(
            Bool.self, forKey: .runFilesInSandbox) ?? false
        webSearchEnabled = try container.decodeIfPresent(
            Bool.self, forKey: .webSearchEnabled) ?? false
        fileSearchEnabled = try container.decodeIfPresent(
            Bool.self, forKey: .fileSearchEnabled) ?? false
        codingWriteEnabled = try container.decodeIfPresent(Bool.self, forKey: .codingWriteEnabled) ?? false
        codingReviewEnabled = try container.decodeIfPresent(Bool.self, forKey: .codingReviewEnabled) ?? false
        codingCommandEnabled = try container.decodeIfPresent(Bool.self, forKey: .codingCommandEnabled) ?? false
        codingNetworkEnabled = try container.decodeIfPresent(Bool.self, forKey: .codingNetworkEnabled) ?? false
        codingFolderID = try container.decodeIfPresent(String.self, forKey: .codingFolderID)
        mcpEnabled = try container.decodeIfPresent(Bool.self, forKey: .mcpEnabled) ?? false
        subagentEnabled = try container.decodeIfPresent(Bool.self, forKey: .subagentEnabled) ?? false
        crossChatContextEnabled = try container.decodeIfPresent(Bool.self, forKey: .crossChatContextEnabled) ?? false
        searchProvider = (try? container.decodeIfPresent(
            AppSearchProviderKind.self, forKey: .searchProvider)) ?? .duckDuckGo
        webSearchWikipediaFallback = try container.decodeIfPresent(
            Bool.self, forKey: .webSearchWikipediaFallback) ?? false
        titleGenerationTiming = (try? container.decodeIfPresent(
            AppTitleGenerationTiming.self, forKey: .titleGenerationTiming)) ?? .afterFirstReply
        titleGenerationModelID = try container.decodeIfPresent(
            String.self, forKey: .titleGenerationModelID) ?? ""
    }

    func profile(for key: String) -> AppModelSettingsProfile {
        modelProfiles[key] ?? .defaults(for: key)
    }

    mutating func setProfile(_ profile: AppModelSettingsProfile, for key: String) {
        modelProfiles[key] = profile
    }

    func isValid() -> Bool {
        version == Self.currentVersion
            && !modelProfiles.isEmpty
            && modelProfiles.keys.allSatisfy { !$0.isEmpty }
            && modelProfiles.values.allSatisfy { $0.isValid() }
            && AppHexColor(hexString: customAccentColorHex) != nil
    }
}

/// Just enough of the file to route on, so a newer build's schema cannot throw
/// before its version has been read.
private struct VersionStamp: Decodable {
    let version: Int
}

extension AppModelSettingsProfile {
    /// The profile the app saved for a model, read without creating, migrating
    /// or repairing the file. `tuff serve` plans with it so the Background API
    /// uses the memory settings chosen in Settings > Models. Nil when the app
    /// has saved nothing for this model or the file is from another version.
    public static func saved(forKey key: String, modelsRoot: URL) -> AppModelSettingsProfile? {
        let url = modelsRoot.standardizedFileURL.appendingPathComponent(MacAppSettings.fileName)
        guard let data = try? Data(contentsOf: url),
              let stamp = try? JSONDecoder().decode(VersionStamp.self, from: data),
              stamp.version == MacAppSettings.currentVersion,
              let settings = try? JSONDecoder().decode(MacAppSettings.self, from: data),
              let profile = settings.modelProfiles[key], profile.isValid() else { return nil }
        return profile
    }
}

enum MacAppSettingsFileStore {
    static func fileURL(forModelDirectory modelDirectory: URL) -> URL {
        modelDirectory.standardizedFileURL
            .deletingLastPathComponent()
            .appendingPathComponent(MacAppSettings.fileName, isDirectory: false)
    }

    /// Moves a settings file this build cannot use to the backup name. An
    /// earlier backup is replaced only if it is a file or a link, never a
    /// folder. Returns whether the file was moved.
    private static func setAside(_ fileURL: URL, as name: String, fileManager: FileManager) -> Bool {
        let backup = fileURL.deletingLastPathComponent()
            .appendingPathComponent(name, isDirectory: false)
        var info = stat()
        if lstat(backup.path, &info) == 0 {
            let type = info.st_mode & S_IFMT
            guard type == S_IFREG || type == S_IFLNK,
                  (try? fileManager.removeItem(at: backup)) != nil else { return false }
        }
        return (try? fileManager.moveItem(at: fileURL, to: backup)) != nil
    }

    static func loadOrCreate(forModelDirectory modelDirectory: URL,
                             profileKey: String = MacAppSettings.defaultProfileKey,
                             fileManager: FileManager = .default) -> MacAppSettings {
        let fileURL = fileURL(forModelDirectory: modelDirectory)
        if fileManager.fileExists(atPath: fileURL.path) {
            do {
                let data = try Data(contentsOf: fileURL)
                // The version is read on its own, before the full decode, because
                // nine keys decode with a hard `decode` and a newer build is
                // entitled to have moved any of them. Decoding first threw on
                // exactly the files this branch exists to protect, and the throw
                // reached the `catch` below, so an older build
                // silently replaced a newer one's settings with its own
                // defaults. A version gate that cannot survive a schema change
                // gates nothing.
                let stamp = try JSONDecoder().decode(VersionStamp.self, from: data)
                // This build does not know what a later version means, so it runs
                // on defaults and leaves the file exactly as its owner wrote it.
                guard stamp.version <= MacAppSettings.currentVersion else {
                    return MacAppSettings(modelProfiles: [
                        profileKey: .defaults(for: profileKey)
                    ])
                }
                // Files older than version 7 predate 9.0.0 and are no longer
                // migrated. They are kept beside the new file, so nothing the
                // user wrote (such as a system prompt) is lost.
                // If the file cannot be kept, it is left in place and this
                // launch runs on defaults, as for a newer version.
                guard stamp.version >= MacAppSettings.minimumMigratableVersion else {
                    guard setAside(fileURL, as: MacAppSettings.preMigrationBackupName,
                                   fileManager: fileManager) else {
                        return MacAppSettings(modelProfiles: [
                            profileKey: .defaults(for: profileKey)
                        ])
                    }
                    throw InvalidSettings()
                }
                var settings = try JSONDecoder().decode(MacAppSettings.self, from: data)
                let needsMigration = settings.version < MacAppSettings.currentVersion
                if needsMigration {
                    settings.version = MacAppSettings.currentVersion
                }
                guard settings.isValid() else { throw InvalidSettings() }
                if needsMigration {
                    try? save(settings, forModelDirectory: modelDirectory,
                              fileManager: fileManager)
                }
                return settings
            } catch {
                // It still holds what the user wrote, such as system prompts.
                if fileManager.fileExists(atPath: fileURL.path),
                   !setAside(fileURL, as: MacAppSettings.unreadableBackupName, fileManager: fileManager) {
                    return MacAppSettings(modelProfiles: [
                        profileKey: .defaults(for: profileKey)
                    ])
                }
            }
        }

        let settings = MacAppSettings(modelProfiles: [
            profileKey: .defaults(for: profileKey)
        ])
        try? save(settings, forModelDirectory: modelDirectory, fileManager: fileManager)
        return settings
    }

    static func save(_ settings: MacAppSettings,
                     forModelDirectory modelDirectory: URL,
                     fileManager: FileManager = .default) throws {
        guard settings.isValid() else { throw InvalidSettings() }
        let fileURL = fileURL(forModelDirectory: modelDirectory)
        if fileManager.fileExists(atPath: fileURL.path) {
            let data = (try? Data(contentsOf: fileURL)) ?? Data()
            if let stamp = try? JSONDecoder().decode(VersionStamp.self, from: data),
               stamp.version > MacAppSettings.currentVersion {
                throw NewerSettingsOnDisk(version: stamp.version)
            }
            // One that loading could not use or set aside is not replaced either.
            // One from an older version is fine: loading migrates it.
            var existing = try? JSONDecoder().decode(MacAppSettings.self, from: data)
            if let version = existing?.version, version >= MacAppSettings.minimumMigratableVersion {
                existing?.version = MacAppSettings.currentVersion
            }
            if existing?.isValid() != true,
               !setAside(fileURL, as: MacAppSettings.unreadableBackupName, fileManager: fileManager) {
                throw InvalidSettings()
            }
        }
        try fileManager.createDirectory(
            at: fileURL.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var data = try encoder.encode(settings)
        data.append(0x0A)
        try data.write(to: fileURL, options: .atomic)
    }

    private struct InvalidSettings: Error {}
    struct NewerSettingsOnDisk: Error { let version: Int }
}

/// The app's "Faster replies" switch, for processes that do not own the
/// settings: the local server reads it at request time, since it serves on the
/// app's behalf. A missing or unreadable file means on, the default.
public enum AppFasterRepliesSetting {
    private struct Stamp: Decodable { var fasterReplies: Bool? }

    public static func isEnabled(modelsDirectory: URL) -> Bool {
        let url = modelsDirectory.standardizedFileURL
            .appendingPathComponent(MacAppSettings.fileName, isDirectory: false)
        guard let data = try? Data(contentsOf: url),
              let stamp = try? JSONDecoder().decode(Stamp.self, from: data) else { return true }
        return stamp.fasterReplies ?? true
    }
}
