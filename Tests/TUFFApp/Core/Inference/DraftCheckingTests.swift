import Foundation
import Testing
import TUFFDecodeProtocol
import TUFFRuntimeDescriptions
@testable import TUFFAppCore

/// With 8 expert slots, which Auto picks when memory is tight, every Gemma 4
/// 26B reply failed as soon as its draft model was installed.
@Suite struct DraftCheckingTests {
    @Test(arguments: [
        (ModelVariant.gemma4_26B_A4B, 8, false), (.gemma4_26B_A4B, 15, false),
        (.gemma4_26B_A4B, 16, true), (.gemma4_12B_QAT, 8, true),
        (.gemma4_E2B, 8, true), (.qwen4_35B_A3B, 8, true),
        (.deepseekV41Flash, 8, true),
    ])
    func onlyAGemmaExpertModelWithASmallCacheCannotCheckDrafts(
        variant: ModelVariant, slots: Int, expected: Bool) throws {
        let architecture = try #require(ArchConfig.registeredArchitectures[variant])
        #expect(DecodeServiceInferenceClient.checksDrafts(
            architecture, expertCacheSlots: slots) == expected)
    }

    @Test func draftingIsTurnedOffOnlyWhenDraftsCannotBeChecked() throws {
        let request = DecodeGenerationRequest(prompt: "Hi", maxNewTokens: 8, maxContextTokens: 4096, temperature: 0)
        for command in [DecodeServiceCommand.generate(request),
                        .generateSession(sessionID: UUID(), request: request)] {
            #expect(speculation(DecodeServiceInferenceClient.command(
                command, checksDrafts: false)) == false)
            #expect(speculation(DecodeServiceInferenceClient.command(
                command, checksDrafts: true)) == nil)
        }
    }

    private func speculation(_ command: DecodeServiceCommand) -> Bool? {
        switch command {
        case .generate(let request), .generateSession(_, let request):
            return request.automaticSpeculation
        default:
            Issue.record("unexpected command")
            return nil
        }
    }
}
