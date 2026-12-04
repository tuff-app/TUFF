import Foundation
import Testing
import TUFFInferenceTypes
@testable import TUFFEngine

/// Expected strings are what the publisher's `chat_template.jinja` renders
/// for the same conversations with Hugging Face's renderer.
@Suite struct Qwen4PromptTests {
    @Test func thinkingOnOpensThinkAfterEffortSystemTurn() throws {
        let prompt = try Qwen4Prompt.render(
            messages: [.init(role: .user, content: "Hi")], tools: [],
            reasoning: .on, preserveThinking: true)
        #expect(prompt == "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            + "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>")
    }

    @Test func thinkingOffClosesThinkAndKeepsCallerSystemTurnSeparate() throws {
        let prompt = try Qwen4Prompt.render(
            messages: [.init(role: .system, content: "Be brief."), .init(role: .user, content: "Hi"),
                       .init(role: .assistant, content: "Hello.", thinking: "greet"),
                       .init(role: .user, content: "Bye")],
            tools: [], reasoning: .off, preserveThinking: false)
        #expect(prompt == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            + "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
            + "<|im_start|>assistant\n<think></think>Hello.<|im_end|>\n"
            + "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think></think>")
    }

    @Test func preservedThinkingAndToolTurnsFollowTemplate() throws {
        let tool = InferenceFunctionDefinition(
            name: "get_weather", description: "Weather for a city.",
            parameters: .object(["type": .string("object"),
                                 "properties": .object(["city": .object(["type": .string("string")])])]))
        let call = InferenceToolCall(id: "call_1", name: "get_weather",
                                     arguments: .object(["city": .string("Paris"), "days": .integer(2)]))
        let prompt = try Qwen4Prompt.render(
            messages: [.init(role: .user, content: "Weather?"),
                       .init(role: .assistant, content: "", thinking: "look it up", toolCalls: [call]),
                       .init(role: .tool, content: "sunny", toolCallID: "call_1")],
            tools: [tool], reasoning: .on, preserveThinking: true)
        #expect(prompt == "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\n"
            + "You may call one or more functions to assist with the user query.\n\n"
            + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            + "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Weather for a city.\", "
            + "\"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}}, \"type\": \"object\"}}}\n"
            + "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            + "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
            + "</parameter>\n</function>\n</tool_call><|im_end|>\n"
            + "<|im_start|>user\nWeather?<|im_end|>\n"
            + "<|im_start|>assistant\n<think>look it up</think><tool_call>\n<function=get_weather>\n"
            + "<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            + "<|im_start|>tool\nsunny\n<|im_end|>\n<|im_start|>assistant\n<think>")
    }

    @Test func pythonJSONMatchesJSONDumps() {
        #expect(Qwen4Prompt.pythonJSON(.array([.number(1.0), .number(0.5), .bool(true), .null,
                                               .string("a\"b\n\u{01}é")]))
            == "[1.0, 0.5, true, null, \"a\\\"b\\n\\u0001é\"]")
    }
}
