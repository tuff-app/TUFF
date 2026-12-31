import Foundation
import TUFFInferenceTypes

/// Keeps text that spells a control token as text.
///
/// A prompt is rendered to one string and then tokenized, and the tokenizer
/// turns a control token's spelling into that token wherever it stands. A web
/// page that contains `<|im_end|>` could so end the tool's turn and open one
/// that reads as the user's. Text from a message gets `separator` written
/// into such a spelling. The tokenizer cuts there and drops the character, so
/// the model reads the same text in ordinary tokens.
enum ControlText {
    /// A Unicode noncharacter, which text has no use for.
    static let separator = Unicode.Scalar(0xFDD0 as UInt32)!

    /// Where a spelling is cut: after the first capture group. Cuts fall where
    /// the tokenizers split plain text anyway.
    private struct Marks {
        /// Markers that open and close turns. No message may write one.
        var turns: String
        /// Tags inside a turn. Clients that keep a model's raw replies send
        /// them back in chat text, and the templates read them there, so only
        /// tool data loses them.
        var tags: String
    }

    private static let bracketMark = "(<\\|)(?!(?:image|image_pad|vision_start|vision_end)\\|>)(?=[A-Za-z0-9_]+\\|>)"

    private static func marks(_ dialect: ChatDialect) -> Marks? {
        switch dialect {
        case .chatml, .harmony, .flint:
            return Marks(turns: bracketMark,
                         tags: "(</?(?:think|tool_call|tool_response|arg_key|arg_value|tts_[a-z_]+))(?=>)")
        case .gemma:
            return Marks(
                turns: bracketMark + "|(<\\|)(?=(?:turn|tool|tool_response|image|audio|\"\\|)>)"
                    + "|(<(?:turn|tool|tool_response|image|audio))(?=\\|>)|(<(?:bos|eos|pad|unk|mask))(?=>)",
                tags: "(<\\|)(?=(?:channel|tool_call)>)|(<(?:channel|tool_call))(?=\\|>)")
        case .minimax:
            return Marks(turns: "(\\]~!?)(?=b[\\[\\]])|(\\[e)(?=~\\[)",
                         tags: "(</?(?:think|minimax:tool_call))(?=>)")
        // These write their own prompts and escape text there.
        case .inkling, .deepseek:
            return nil
        }
    }

    private static func cut(_ text: String, _ pattern: String) -> String {
        text.replacingOccurrences(of: pattern, with: "$0\(separator)", options: .regularExpression)
    }

    private static func cut(_ text: String, dialect: ChatDialect, tags: Bool) -> String {
        guard let marks = marks(dialect) else { return text }
        var value = text
        if value.unicodeScalars.contains(separator) { value.unicodeScalars.removeAll { $0 == separator } }
        // By scalar: a character that joins the one after it hides it from `contains`.
        guard value.unicodeScalars.contains(where: { $0 == "<" || $0 == "~" }) else { return value }
        return cut(value, tags ? marks.turns + "|" + marks.tags : marks.turns)
    }

    private static func cut(_ value: JSONValue, dialect: ChatDialect) -> JSONValue {
        switch value {
        case .string(let text): return .string(cut(text, dialect: dialect, tags: true))
        case .array(let items): return .array(items.map { cut($0, dialect: dialect) })
        case .object(let fields):
            return .object(Dictionary(fields.map {
                (cutName($0.key, dialect: dialect), cut($0.value, dialect: dialect))
            }, uniquingKeysWith: { first, _ in first }))
        default: return value
        }
    }

    /// Qwen's templates write `<parameter=name>`, so a name can lack the ">"
    /// that would complete a marker.
    private static func cutName(_ name: String, dialect: ChatDialect) -> String {
        var value = cut(name + ">", dialect: dialect, tags: true)
        value.unicodeScalars.removeLast()
        return value
    }

    // MARK: Prompt parts

    /// What the user or the model wrote.
    static func chat(_ text: String, dialect: ChatDialect) -> String {
        switch dialect {
        case .inkling: InklingPrompt.safe(text)
        case .deepseek: DeepSeekPrompt.safe(text)
        default: cut(text, dialect: dialect, tags: false)
        }
    }

    /// A system prompt is the app's or the client's own and stays as written.
    static func messages(_ messages: [InferenceChatMessage], dialect: ChatDialect) -> [InferenceChatMessage] {
        guard marks(dialect) != nil else { return messages }
        return messages.map { message in
            guard message.role != .system, message.role != .developer else { return message }
            return InferenceChatMessage(
                role: message.role,
                content: message.content.map { cut($0, dialect: dialect, tags: message.role == .tool) },
                thinking: message.thinking.map { chat($0, dialect: dialect) },
                toolCalls: message.toolCalls.map {
                    InferenceToolCall(id: $0.id, name: $0.name, arguments: cut($0.arguments, dialect: dialect))
                },
                toolCallID: message.toolCallID, name: message.name)
        }
    }

    /// An MCP server writes its own tools' descriptions and schemas.
    static func tools(_ tools: [InferenceFunctionDefinition], dialect: ChatDialect) -> [InferenceFunctionDefinition] {
        guard marks(dialect) != nil else { return tools }
        return tools.map {
            InferenceFunctionDefinition(name: $0.name, description: cut($0.description, dialect: dialect, tags: true),
                                        parameters: cut($0.parameters, dialect: dialect))
        }
    }
}
