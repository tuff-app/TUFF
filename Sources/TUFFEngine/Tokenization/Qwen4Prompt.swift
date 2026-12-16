import Foundation
import TUFFInferenceTypes

/// Qwen 4's chat format, as the publisher's `chat_template.jinja` writes it.
///
/// It is ChatML with three differences from Qwen 3.6:
///
/// - Every conversation opens with a system turn that states the reasoning
///   effort (`Reasoning effort is set to high.`), followed by the tool list
///   when there is one. A caller's own system prompt is a second system turn.
/// - Thinking markers carry no padding: the generation prompt ends `<think>`
///   with reasoning on and `<think></think>` with it off, and an earlier
///   assistant turn renders as `<think>reasoning</think>content`.
/// - Tool results are their own `tool` turns.
///
/// The template relies on Jinja features (`namespace` sorting, generation
/// blocks) the bundled renderer does not have, so the prompt is built here.
/// It renders what the template renders for text conversations with tool
/// results in call order, which is the order TUFF and its clients send them.
enum Qwen4Prompt {
    /// The template line that identifies a Qwen 4 chat template.
    static let detectionMarker = "Supported efforts are xhigh, high, low and off"

    static let templateMarker = "Reasoning effort is set to "

    static func effort(_ reasoning: ChatReasoning, level: ModelReasoningEffort?) -> String {
        guard reasoning == .on else { return "off" }
        switch level {
        case .low: return "low"
        case .high: return "xhigh"
        case .medium, nil: return "high"
        }
    }

    static func generationPrompt(_ reasoning: ChatReasoning) -> String {
        reasoning == .on ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>"
    }

    static func render(messages: [InferenceChatMessage], tools: [InferenceFunctionDefinition],
                       reasoning: ChatReasoning, preserveThinking: Bool,
                       reasoningEffort: ModelReasoningEffort? = nil,
                       addGenerationPrompt: Bool = true) throws -> String {
        let effort = effort(reasoning, level: reasoningEffort)
        var text = "<|im_start|>system\n" + templateMarker + effort + "."
        if !tools.isEmpty {
            text += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            for tool in tools {
                text += "{\"type\": \"function\", \"function\": {\"name\": " + pythonJSON(.string(tool.name))
                    + ", \"description\": " + pythonJSON(.string(tool.description))
                    + ", \"parameters\": " + pythonJSON(tool.parameters) + "}}\n"
            }
            text += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                + "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
        }
        text += "<|im_end|>\n"

        // Without preserved thinking, reasoning survives only after the last
        // user turn, as in the template.
        let lastUser = preserveThinking ? -1 : (messages.lastIndex { $0.role == .user } ?? -1)
        for (index, message) in messages.enumerated() {
            let content = (message.content ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            switch message.role {
            case .system, .developer:
                text += "<|im_start|>system\n" + content + "<|im_end|>\n"
            case .user:
                text += "<|im_start|>user\n" + content + "<|im_end|>\n"
            case .assistant:
                let reasoningText = index < lastUser ? ""
                    : (message.thinking ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                text += "<|im_start|>assistant\n<think>" + reasoningText + "</think>" + content
                for call in message.toolCalls {
                    text += "<tool_call>\n<function=" + call.name + ">\n"
                    switch call.arguments {
                    case .object(let arguments):
                        for key in arguments.keys.sorted() {
                            let value = arguments[key]!
                            let body: String
                            if case .string(let literal) = value { body = literal } else { body = pythonJSON(value) }
                            text += "<parameter=" + key + ">\n" + body + "\n</parameter>\n"
                        }
                    case .null:
                        break
                    default:
                        throw GFTokenizerError.invalidChatTemplate("Qwen 4 tool arguments must be an object")
                    }
                    text += "</function>\n</tool_call>"
                }
                text += "<|im_end|>\n"
            case .tool:
                text += "<|im_start|>tool\n" + (message.content ?? "") + "\n<|im_end|>\n"
            }
        }
        if addGenerationPrompt { text += generationPrompt(reasoning) }
        return text
    }

    /// JSON the way Python's `json.dumps` writes it with the template's
    /// `tojson` (`ensure_ascii=False`, `", "` and `": "` separators). Object
    /// keys are sorted because `JSONValue` does not keep their order.
    static func pythonJSON(_ value: JSONValue) -> String {
        switch value {
        case .null: return "null"
        case .bool(let flag): return flag ? "true" : "false"
        case .integer(let number): return String(number)
        case .unsignedInteger(let number): return String(number)
        case .decimal(let number): return "\(number)"
        case .number(let number):
            if number.isFinite, number == number.rounded(), abs(number) < 1e16 {
                return String(format: "%.1f", number)
            }
            return "\(number)"
        case .string(let string): return quoted(string)
        case .array(let items): return "[" + items.map(pythonJSON).joined(separator: ", ") + "]"
        case .object(let fields):
            return "{" + fields.keys.sorted().map { quoted($0) + ": " + pythonJSON(fields[$0]!) }
                .joined(separator: ", ") + "}"
        }
    }

    private static func quoted(_ string: String) -> String {
        var out = "\""
        for scalar in string.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            default:
                if scalar.value < 0x20 {
                    out += String(format: "\\u%04x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        return out + "\""
    }
}
