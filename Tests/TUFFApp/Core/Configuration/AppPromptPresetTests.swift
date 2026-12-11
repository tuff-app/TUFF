import Foundation
import TUFFAppCore
import Testing

@Suite("App prompt presets")
struct AppPromptPresetTests {
    @Test("Presets contain no embedded chat wrappers")
    func chatTemplateContract() {
        let forbiddenMarkers = [
            "<|turn>", "<turn|>", "<|channel>", "<channel|>",
            "<start_of_turn>", "<end_of_turn>",
        ]

        for preset in AppPromptPreset.all {
            #expect(!forbiddenMarkers.contains { preset.prompt.contains($0) })
        }
    }
}
