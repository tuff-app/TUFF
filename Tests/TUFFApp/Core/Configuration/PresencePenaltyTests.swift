import Foundation
import Testing
import TUFFDecodeProtocol
import TUFFEngine
import TUFFInferenceTypes
@testable import TUFFAppCore
@testable import TUFFEngineAdapter

@Suite struct PresencePenaltyTests {
    @Test func unsupportedPenaltyIsARequestFailureInsteadOfATransportFailure() async throws {
        var request = AppGenerationRequest(
            modelDirectory: FileManager.default.temporaryDirectory, prompt: "hello")
        request.presencePenalty = 1
        let command = DecodeGenerationTranslation.decodeRequest(request, generationID: UUID())
        let client = DecodeServiceInferenceClient()
        var events: [DecodeServiceEvent] = []
        for try await event in client.startRaw(command, sessionID: UUID()) {
            events.append(event)
        }
        #expect(events.count == 1)
        #expect(events.first?.kind == .failed)
        #expect(events.first?.generationID == command.generationID)
        #expect(events.first?.error?.contains("presence_penalty") == true)
        #expect(events.first?.errorKind == "unsupportedPresencePenalty")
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
