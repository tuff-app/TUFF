import Foundation
import Testing
import TUFFDecodeProtocol
import TUFFEngine
import TUFFInferenceTypes
import TUFFModelCatalog
@testable import TUFFAppCore
@testable import TUFFEngineAdapter

@Suite struct PresencePenaltyTests {
    @Test func profileSelectsSetForThinkingStateAndOldFilesDecode() throws {
        let thinkingOn = AppSamplingSettings(temperature: 1.0, topKEnabled: true, topK: 20,
                                            topPEnabled: true, topP: 0.95,
                                            presencePenalty: 0)
        let thinkingOff = AppSamplingSettings(temperature: 0.7, topKEnabled: true, topK: 20,
                                             topPEnabled: true, topP: 0.8,
                                             presencePenalty: 1.5)
        var profile = AppModelSettingsProfile(temperature: 1.0, topK: 20, topP: 0.95,
                                              presencePenalty: 0, thinkingOff: thinkingOff)
        profile.thinkingOn = thinkingOn
        #expect(profile.sampling(thinking: true) == thinkingOn)
        #expect(profile.sampling(thinking: false) == thinkingOff)
        #expect(profile.isValid())

        let data = try JSONEncoder().encode(profile)
        var object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        object.removeValue(forKey: "presencePenalty")
        object.removeValue(forKey: "thinkingOff")
        let old = try JSONDecoder().decode(
            AppModelSettingsProfile.self,
            from: JSONSerialization.data(withJSONObject: object))
        #expect(old.presencePenalty == 0)
        #expect(old.thinkingOff == nil)
        #expect(old.sampling(thinking: false) == old.sampling(thinking: true))
        #expect(old.sampling(thinking: true).temperature == 1.0)
        #expect(old.sampling(thinking: true).presencePenalty == 0)

        var invalid = profile
        invalid.presencePenalty = 2.5
        #expect(!invalid.isValid())
        var badOff = profile
        badOff.thinkingOff = AppSamplingSettings(temperature: 0.7, topKEnabled: true, topK: 20,
                                                 topPEnabled: true, topP: 0.8,
                                                 presencePenalty: -3)
        #expect(!badOff.isValid())
        var negative = profile
        negative.presencePenalty = -1.5
        #expect(negative.isValid())
    }

    @Test func requestValidationAndGreedyFlagCoverPresencePenalty() throws {
        var request = AppGenerationRequest(
            modelDirectory: FileManager.default.temporaryDirectory,
            prompt: "hello", temperature: 0)
        #expect(request.isPureGreedy)
        request.presencePenalty = 1.5
        #expect(!request.isPureGreedy)
        try request.validate()
        request.presencePenalty = -2
        try request.validate()
        for bad in [Float(2.1), -2.1, .infinity, .nan] {
            request.presencePenalty = bad
            #expect(throws: AppInferenceError.self) {
                try request.validate()
            }
        }
    }

    @MainActor
    @Test func appModelRequestUsesThinkingStateSet() throws {
        let model = makeAppModel()
        model.modelPathText = FileManager.default.temporaryDirectory.path
        model.promptText = "hello"
        model.temperature = 1.0
        model.topKEnabled = true
        model.topK = 20
        model.topPEnabled = true
        model.topP = 0.95
        model.settingsStore.presencePenalty = 0
        model.settingsStore.thinkingOff = AppSamplingSettings(
            temperature: 0.7, topKEnabled: true, topK: 20,
            topPEnabled: true, topP: 0.8, presencePenalty: 1.5)

        model.reasoning = .on
        let on = try model.makeRequest()
        #expect(on.temperature == 1.0)
        #expect(on.topP == 0.95)
        #expect(on.presencePenalty == 0)

        model.reasoning = .off
        let off = try model.makeRequest()
        #expect(off.temperature == 0.7)
        #expect(off.topP == 0.8)
        #expect(off.presencePenalty == 1.5)
    }

    @MainActor
    @Test func requestSamplingFollowsThinkingStateAndReset() throws {
        let model = makeAppModel()
        model.temperature = 1.0
        model.settingsStore.thinkingOff = AppSamplingSettings(
            temperature: 0.7, topKEnabled: true, topK: 20,
            topPEnabled: true, topP: 0.8, presencePenalty: 1.5)

        model.reasoning = .on
        #expect(model.requestSampling.temperature == 1.0)
        #expect(model.requestSampling.presencePenalty == 0)

        model.reasoning = .off
        #expect(model.requestSampling.temperature == 0.7)
        #expect(model.requestSampling.presencePenalty == 1.5)

        // The settings reset puts the override back to nil ("same as on").
        model.settingsStore.thinkingOff = nil
        #expect(model.requestSampling.temperature == 1.0)
        #expect(model.requestSampling.presencePenalty == 0)
    }

    @Test func requestReachesWireAndEngineConfigAndOldEngineIsRefused() throws {
        var request = AppGenerationRequest(
            modelDirectory: FileManager.default.temporaryDirectory,
            prompt: "hello", temperature: 0.5, topK: 20, topP: 0.8)
        request.presencePenalty = 1.5
        let command = DecodeGenerationTranslation.decodeRequest(request, generationID: UUID())
        #expect(command.presencePenalty == 1.5)
        let encoded = try JSONEncoder().encode(command)
        let decoded = try JSONDecoder().decode(DecodeGenerationRequest.self, from: encoded)
        #expect(decoded.presencePenalty == 1.5)

        var object = try #require(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        object.removeValue(forKey: "presencePenalty")
        let old = try JSONDecoder().decode(DecodeGenerationRequest.self,
            from: JSONSerialization.data(withJSONObject: object))
        #expect(old.presencePenalty == nil)

        var zero = request
        zero.presencePenalty = 0
        let zeroCommand = DecodeGenerationTranslation.decodeRequest(zero, generationID: UUID())
        #expect(zeroCommand.presencePenalty == nil)

        let config = RealInferenceSession.generationConfig(for: request)
        #expect(config.presencePenalty == 1.5)
        #expect(!config.isPureGreedy)
        let that = RealInferenceSession.decodeConfig(config, for: request)
        #expect(that.presencePenalty == 1.5)

        let modern = DecodeEngineCapabilities(architectureIDs: ["gemma4-26b-a4b"])
        let legacy = DecodeEngineCapabilities(
            architectureIDs: ["gemma4-26b-a4b"],
            features: ["bounded-retention", "preserve-history"])
        #expect(DecodeServiceInferenceClient.supportsPresencePenalty(capabilities: modern))
        #expect(!DecodeServiceInferenceClient.supportsPresencePenalty(capabilities: legacy))
        #expect(!DecodeServiceInferenceClient.supportsPresencePenalty(capabilities: nil))
    }
}
