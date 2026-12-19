import Foundation
import Testing
import TUFFInferenceTypes
import TUFFModelCatalog
import TUFFRuntimeDescriptions
@testable import TUFFEngineAdapter
@testable import TUFFAppCore

@Suite struct EffortLevelsAppTests {
    @Test func onlyLevelAwareModelsExposeTheFourChoices() {
        let descriptors = AppModelInstallDescriptor.catalog
        func descriptor(_ id: TUFFModelID) -> AppModelInstallDescriptor? {
            descriptors.first { $0.catalogID == id }
        }
        #expect(descriptor(.qwen4_35B_A3B)?.hasEffortLevels == true)
        #expect(descriptor(.inkling2Mini)?.hasEffortLevels == true)
        #expect(descriptor(.bonsai25_27B)?.hasEffortLevels == true)
        #expect(descriptor(.qwen38_27B)?.hasEffortLevels == true)
        #expect(descriptor(.bonsai2_27B)?.hasEffortLevels == false)
        #expect(descriptor(.qwen36_35B_A3B)?.hasEffortLevels == false)
        #expect(descriptor(.gemma4_E4B)?.hasEffortLevels == false)
    }

    /// A custom checkpoint isn't in the catalog, so its levels come from the
    /// template it was imported with.
    @Test func customCheckpointsTakeLevelsFromTheirTemplate() {
        func custom(_ template: TUFFModelID) -> AppModelInstallDescriptor {
            AppCustomCheckpoint(
                id: "custom-00000000-0000-0000-0000-000000000001", name: "My fine tune",
                sourcePath: "/tmp/custom.gturbo", templateID: template,
                sourceIndexSHA256: String(repeating: "a", count: 64),
                manifestSHA256: String(repeating: "b", count: 64),
                installedBytes: 123).descriptor
        }
        for template in [TUFFModelID.qwen4_35B_A3B, .inkling2Mini, .bonsai25_27B] {
            #expect(custom(template).catalogID == nil)
            #expect(custom(template).hasEffortLevels)
        }
        #expect(!custom(.bonsai2_27B).hasEffortLevels)
        #expect(!custom(.gemma4_E4B).hasEffortLevels)
    }

    /// A fine tune has its own manifest id. Its chat template decides, as it
    /// does in the engine.
    @Test func customManifestIDTakesLevelsFromItsChatTemplate() throws {
        let bonsai25 = try #require(AppModelInstallDescriptor.catalog
            .first { $0.catalogID == .bonsai25_27B })
        let directory = try makeCompleteModelInstall("effort-custom-id", stampedAs: bonsai25)
        defer { try? FileManager.default.removeItem(at: directory) }
        let manifestURL = directory.appendingPathComponent("manifest.json")
        var manifest = try #require(try JSONSerialization.jsonObject(
            with: Data(contentsOf: manifestURL)) as? [String: Any])
        manifest["modelID"] = "someone/my-bonsai-fine-tune"
        try JSONSerialization.data(withJSONObject: manifest).write(to: manifestURL)
        let tokenizer = directory.appendingPathComponent("tokenizer")
        try FileManager.default.createDirectory(at: tokenizer, withIntermediateDirectories: true)
        let template = tokenizer.appendingPathComponent("chat_template.jinja")
        let request = AppGenerationRequest(
            modelDirectory: directory, prompt: "hello", reasoning: .on, reasoningEffort: .low)

        try Data("{{ \(EffortLevelSupport.xhighEffortMarker) }}".utf8).write(to: template)
        try request.validate()
        try Data("{{ messages }}".utf8).write(to: template)
        #expect(throws: AppInferenceError.self) { try request.validate() }
    }

    @Test func validationAcceptsLevelsOnlyForSupportingTemplates() throws {
        try AppGenerationRequest.validateReasoning(
            family: .qwen4Exp, reasoning: .on, reasoningEffort: .low)
        try AppGenerationRequest.validateReasoning(
            family: .inkling2, reasoning: .on, reasoningEffort: .medium)
        try AppGenerationRequest.validateReasoning(
            family: .qwen36, reasoning: .on, reasoningEffort: .high,
            manifestModelID: AppGenerationRequest.bonsai25ModelID)
        try AppGenerationRequest.validateReasoning(
            family: .qwen36, reasoning: .on, reasoningEffort: .medium,
            manifestModelID: EffortLevelSupport.qwen38_27BManifestModelID)
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest.validateReasoning(
                family: .qwen36, reasoning: .on, reasoningEffort: .low,
                manifestModelID: "prism-ml/Ternary-Bonsai-2-27B-mlx-2bit")
        }
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest.validateReasoning(
                family: .qwen36, reasoning: .on, reasoningEffort: .low)
        }
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest.validateReasoning(
                family: .gemma4, reasoning: .on, reasoningEffort: .low)
        }
        // The manifest id alone is not enough; the family has to match too.
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest.validateReasoning(
                family: .gemma4, reasoning: .on, reasoningEffort: .low,
                manifestModelID: EffortLevelSupport.qwen38_27BManifestModelID)
        }
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest.validateReasoning(
                family: .gptOss, reasoning: .on, reasoningEffort: .medium)
        }
    }

    @Test func oldSettingsProfileKeepsItsDefaults() throws {
        let json = """
        {"contextTokens":8192,"expertCacheSlots":16,"temperature":0.2,
         "topKEnabled":true,"topK":64,"topPEnabled":true,"topP":0.95,
         "prefillEnabled":true,"defaultReasoning":"on","defaultReasoningEffort":"medium"}
        """
        let profile = try JSONDecoder().decode(
            AppModelSettingsProfile.self, from: Data(json.utf8))
        #expect(profile.defaultReasoning == .on)
        #expect(profile.defaultReasoningEffort == .medium)
        #expect(profile.defaultReasoningLevel == nil)
        #expect(profile.preserveThinking == false)
        #expect(profile.systemPrompt == "")
    }

    @MainActor
    @Test func levelModelsSendNoEffortUntilTheUserPicksOne() throws {
        try AppGenerationRequest.validateReasoning(
            family: .qwen4Exp, reasoning: .on, reasoningEffort: nil)
        try AppGenerationRequest.validateReasoning(
            family: .inkling2, reasoning: .on, reasoningEffort: nil)
        try AppGenerationRequest.validateReasoning(
            family: .qwen36, reasoning: .on, reasoningEffort: nil,
            manifestModelID: AppGenerationRequest.bonsai25ModelID)

        let bonsai25 = try #require(AppModelInstallDescriptor.catalog
            .first { $0.catalogID == .bonsai25_27B })
        let directory = try makeCompleteModelInstall("effort-bonsai", stampedAs: bonsai25)
        defer { try? FileManager.default.removeItem(at: directory) }
        let manifestURL = directory.appendingPathComponent("manifest.json")
        var manifest = try JSONSerialization.jsonObject(
            with: Data(contentsOf: manifestURL)) as! [String: Any]
        manifest["modelID"] = AppGenerationRequest.bonsai25ModelID
        try JSONSerialization.data(withJSONObject: manifest).write(to: manifestURL)

        let model = makeAppModel(
            modelDirectory: directory,
            installer: MockModelInstallerClient(descriptor: bonsai25))
        model.promptText = "hello"
        model.reasoning = .on
        #expect(model.selectedDescriptor.defaultEffortLevel == .high)
        #expect(try model.makeRequest().reasoningEffort == nil)
        #expect(model.effectiveReasoningLevel == .high)
        model.reasoningLevel = .low
        #expect(try model.makeRequest().reasoningEffort == .low)
        #expect(model.effectiveReasoningLevel == .low)
        #expect(AppModelInstallDescriptor.qwen4_35B_A3B.defaultEffortLevel == .medium)
        #expect(AppModelInstallDescriptor.qwen4_35B_A3B.hasEffortLevels)
    }

    /// Picking a level must not cost the text bridge on a later thinking-off
    /// chat. `allowsTextBridge` requires a nil effort, so a stored level sent
    /// with thinking off made every follow-up re-read part of the conversation.
    @MainActor
    @Test func levelModelsSendNoEffortWhenThinkingIsOff() throws {
        let bonsai25 = try #require(AppModelInstallDescriptor.catalog
            .first { $0.catalogID == .bonsai25_27B })
        let directory = try makeCompleteModelInstall("effort-off-bonsai", stampedAs: bonsai25)
        defer { try? FileManager.default.removeItem(at: directory) }
        let manifestURL = directory.appendingPathComponent("manifest.json")
        var manifest = try JSONSerialization.jsonObject(
            with: Data(contentsOf: manifestURL)) as! [String: Any]
        manifest["modelID"] = AppGenerationRequest.bonsai25ModelID
        try JSONSerialization.data(withJSONObject: manifest).write(to: manifestURL)

        let model = makeAppModel(
            modelDirectory: directory,
            installer: MockModelInstallerClient(descriptor: bonsai25))
        model.promptText = "hello"
        model.reasoning = .on
        model.reasoningLevel = .low

        let on = try model.makeRequest()
        #expect(on.reasoning == .on)
        #expect(on.reasoningEffort == .low)

        model.reasoning = .off
        let off = try model.makeRequest()
        #expect(off.reasoning == .off)
        #expect(off.reasoningEffort == nil)
        #expect(RealInferenceSession.allowsTextBridge(off))
    }
}
