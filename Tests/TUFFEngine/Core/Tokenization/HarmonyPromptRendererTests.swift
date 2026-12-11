import Foundation
import Testing
@testable import TUFFEngine

@Suite("Harmony prompt renderer")
struct HarmonyPromptRendererTests {
    private typealias Message = GFTokenizer.Message

    @Test("Official special-token IDs are pinned")
    func tokenIDs() {
        let ids = HarmonySpecialTokenIDs.official
        #expect(ids.startOfText == 199_998)
        #expect(ids.endOfText == 199_999)
        #expect(ids.return == 200_002)
        #expect(ids.constrain == 200_003)
        #expect(ids.channel == 200_005)
        #expect(ids.start == 200_006)
        #expect(ids.end == 200_007)
        #expect(ids.message == 200_008)
        #expect(ids.call == 200_012)
        #expect(ids.structuralMarkerIDs == [
            200_002, 200_003, 200_005, 200_006, 200_007, 200_008, 200_012,
        ])
    }

    @Test("Instructions and function schemas render in the developer turn")
    func tools() throws {
        let rendered = try HarmonyPromptRenderer().render(
            messages: [
                Message(role: .developer, content: "Be concise."),
                Message(role: .user, content: "Weather?"),
            ],
            tools: [
                .init(
                    name: "get_weather",
                    description: "Look up weather",
                    parameters: .object([
                        "type": .string("object"),
                        "required": .array([.string("city")]),
                        "properties": .object([
                            "units": .object([
                                "type": .string("string"),
                                "enum": .array([.string("c"), .string("f")]),
                            ]),
                            "city": .object([
                                "type": .string("string"),
                                "description": .string("City name"),
                            ]),
                        ]),
                    ])),
            ],
            reasoningEffort: .high,
            currentDate: "2026-08-25")
        #expect(rendered.contains(
            "Calls to these tools must go to the commentary channel: 'functions'."))
        #expect(rendered.contains(
            "<|start|>developer<|message|># Instructions\n\nBe concise.\n\n# Tools\n\n"))
        #expect(rendered.contains("namespace functions {"))
        #expect(rendered.contains("// Look up weather\ntype get_weather = (_: {"))
        #expect(rendered.contains("// City name\ncity: string,"))
        #expect(rendered.contains("units?: \"c\" | \"f\","))
    }

    @Test("Malformed histories fail closed")
    func invalidHistory() {
        #expect(throws: GFTokenizerError.self) {
            _ = try HarmonyPromptRenderer().render(
                messages: [
                    Message(role: .user, content: "Hi"),
                    Message(role: .developer, content: "Too late"),
                ],
                currentDate: "2026-08-25")
        }
        #expect(throws: GFTokenizerError.self) {
            _ = try HarmonyPromptRenderer().render(
                messages: [Message(role: .tool, content: "orphan")],
                currentDate: "2026-08-25")
        }
        #expect(throws: GFTokenizerError.self) {
            _ = try HarmonyPromptRenderer().render(
                messages: [Message(role: .user, content: "Hi")],
                currentDate: "08/25/2026")
        }
    }
}
