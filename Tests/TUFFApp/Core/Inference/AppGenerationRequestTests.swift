import Foundation
import Testing
import TUFFEngine
@testable import TUFFAppCore

@Suite struct AppGenerationRequestTests {
    private let existingDirectory = FileManager.default.temporaryDirectory

    @Test func defaultRequestUsesDocumentedSamplingPolicy() {
        let request = AppGenerationRequest(modelDirectory: existingDirectory, prompt: "hello")
        #expect(request.maxNewTokens == 4_096)
        #expect(request.temperature == 0.2)
        #expect(request.topK == 64)
        #expect(request.topP == 0.95)
        #expect(request.repetitionPenalty == 1)
        #expect(!request.isPureGreedy)
    }

    @Test func temperatureZeroRemainsPureGreedyWithTruncationDefaults() {
        let request = AppGenerationRequest(modelDirectory: existingDirectory,
                                           prompt: "hello",
                                           temperature: 0)
        #expect(request.topK == 64)
        #expect(request.topP == 0.95)
        #expect(request.isPureGreedy)
    }

    @Test func eachInvalidFieldIsRejected() {
        var badSlots = AppRuntimeOptions()
        badSlots.expertCacheSlots = 7
        let invalid: [(String, AppGenerationRequest)] = [
            ("empty prompt", AppGenerationRequest(modelDirectory: existingDirectory, prompt: "   ")),
            ("max tokens", AppGenerationRequest(modelDirectory: existingDirectory,
                                                prompt: "hello", maxNewTokens: 0)),
            ("slot count", AppGenerationRequest(modelDirectory: existingDirectory,
                                                prompt: "hello", runtimeOptions: badSlots)),
            ("repetition penalty", AppGenerationRequest(modelDirectory: existingDirectory,
                                                        prompt: "hello", repetitionPenalty: 0.9)),
            ("top-K 0", AppGenerationRequest(modelDirectory: existingDirectory,
                                             prompt: "hello", topK: 0)),
            ("top-K 257", AppGenerationRequest(modelDirectory: existingDirectory,
                                               prompt: "hello", topK: 257)),
            ("top-P", AppGenerationRequest(modelDirectory: existingDirectory,
                                           prompt: "hello", topP: 1.1)),
            ("top-P without top-K", AppGenerationRequest(modelDirectory: existingDirectory,
                                                         prompt: "hello", topK: nil, topP: 0.95)),
            ("missing model directory", AppGenerationRequest(
                modelDirectory: URL(fileURLWithPath: "/nonexistent/model.gturbo"),
                prompt: "hello")),
        ]
        for (label, request) in invalid {
            #expect(throws: AppInferenceError.self, Comment(rawValue: label)) {
                try request.validate()
            }
        }
    }

    @Test func duplicateAndMalformedImageDescriptorsAreRejected() {
        let id = UUID()
        let attachment = AppImageAttachment(
            id: id,
            fileURL: URL(fileURLWithPath: "/tmp/image.png"),
            displayName: "image.png",
            encodedBytes: 4,
            sha256: String(repeating: "a", count: 64))
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest(
                modelDirectory: existingDirectory,
                prompt: "",
                imageAttachments: [attachment, attachment]).validate()
        }
        let malformed = AppImageAttachment(
            fileURL: URL(fileURLWithPath: "/tmp/image.png"),
            displayName: "image.png",
            encodedBytes: 4,
            sha256: "not-a-digest")
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest(
                modelDirectory: existingDirectory,
                prompt: "",
                imageAttachments: [malformed]).validate()
        }
    }

    @Test func imageOnlyRequestIsValid() throws {
        let attachment = AppImageAttachment(
            fileURL: URL(fileURLWithPath: "/tmp/image.png"),
            displayName: "image.png",
            encodedBytes: 4,
            sha256: String(repeating: "a", count: 64))
        let request = AppGenerationRequest(
            modelDirectory: existingDirectory,
            prompt: "",
            imageAttachments: [attachment])
        try request.validate()
    }

    @Test func reasoningControlsMatchTheModelFamily() throws {
        try AppGenerationRequest.validateReasoning(
            family: .gemma4,
            reasoning: .on,
            reasoningEffort: nil)
        try AppGenerationRequest.validateReasoning(
            family: .gptOss,
            reasoning: .off,
            reasoningEffort: .high)

        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest.validateReasoning(
                family: .gptOss,
                reasoning: .on,
                reasoningEffort: .medium)
        }
        #expect(throws: AppInferenceError.self) {
            try AppGenerationRequest.validateReasoning(
                family: .qwen36,
                reasoning: .off,
                reasoningEffort: .low)
        }
    }

    @Test func gptOssTextSkipsVisionBudgetAndImagesFailClosed() throws {
        try AppGenerationRequest.validateImageCapacity(
            imageCount: 0,
            maxContextTokens: 4_096,
            family: .gptOss)

        #expect(throws: AppInferenceError.invalidRequest(
            "GPT-OSS does not support image input.")) {
            try AppGenerationRequest.validateImageCapacity(
                imageCount: 1,
                maxContextTokens: 4_096,
                family: .gptOss)
        }
    }

}
