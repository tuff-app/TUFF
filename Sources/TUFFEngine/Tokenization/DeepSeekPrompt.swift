import Foundation
import TUFFInferenceTypes

/// DeepSeek V4.1's chat format, as the publisher's `encoding.py` writes it.
///
///     <｜begin▁of▁sentence｜><｜System｜>…<｜User｜>…<｜Assistant｜><think>…</think>…<｜end▁of▁sentence｜>
///
/// - The assistant header ends in `<think>` when the model should reason and
///   in `</think>` when it should not.
/// - With reasoning on, the conversation opens with a system turn that states
///   an effort from 1 to 100, whether or not the caller sent one.
/// - Tools are described in the system turn. Calls are written in DSML, an
///   XML-like format whose tags carry the `｜DSML｜` token.
/// - Tool results are part of the user's turn, in the order of the calls.
/// - Reasoning from before the last user message is left out, unless tools are
///   declared.
///
/// The publisher ships no chat template for the tokenizer, only that script.
enum DeepSeekPrompt {
    static let beginMark = "<｜begin▁of▁sentence｜>"
    static let endMark = "<｜end▁of▁sentence｜>"
    static let systemMark = "<｜System｜>"
    static let userMark = "<｜User｜>"
    static let assistantMark = "<｜Assistant｜>"
    static let thinkMark = "<think>"
    static let endThinkMark = "</think>"
    static let dsmlMark = "｜DSML｜"

    /// The budgets the publisher gives its named efforts. It has no medium,
    /// which sits between the two.
    static func effort(_ level: ModelReasoningEffort?) -> Int {
        switch level ?? .high {
        case .low: return 50
        case .medium: return 62
        case .high: return 75
        }
    }

    // MARK: Text that is not markup

    /// Written into a marker's spelling when it comes from a message, so it
    /// is encoded as the ordinary text it is. `encode` cuts the prompt there
    /// and the character itself is never tokenized. It is a Unicode
    /// noncharacter, which text has no use for.
    static let separator = Unicode.Scalar(0xFDD0 as UInt32)!

    /// Each cut falls where the tokenizer's own pattern already splits the
    /// text, so the tokens are the ones it would give with no such marker.
    static func safe(_ text: String) -> String {
        var value = text
        if value.unicodeScalars.contains(separator) { value.unicodeScalars.removeAll { $0 == separator } }
        guard value.contains("｜") || value.contains("<") else { return value }
        for (pattern, replacement) in [
            ("(<[｜|][/▁]?)(?=\\p{L})", "$1\(separator)"),
            ("｜(?=DSML｜)", "｜\(separator)"),
            ("(</?(?:think(?=>)|dsml(?=:)))", "$1\(separator)"),
        ] {
            value = value.replacingOccurrences(of: pattern, with: replacement, options: .regularExpression)
        }
        return value
    }

    // MARK: Rendering

    private struct Turn {
        enum Block {
            case text(String)
            case toolResult(id: String?, text: String)
        }
        var role: InferenceChatRole
        var blocks: [Block] = []
        var message: InferenceChatMessage?

        /// Results alone continue the turn they answer.
        var startsTurn: Bool {
            role == .system || blocks.contains { if case .text = $0 { true } else { false } }
        }
    }

    static func assistantHeader(_ reasoning: ChatReasoning) -> String {
        assistantMark + (reasoning == .on ? thinkMark : endThinkMark)
    }

    static func userMessage(_ content: String) -> String { userMark + safe(content) }

    static func render(messages: [InferenceChatMessage], tools: [InferenceFunctionDefinition],
                       reasoning: ChatReasoning, preserveThinking: Bool,
                       reasoningEffort: ModelReasoningEffort? = nil) throws -> String {
        var turns = turns(messages)
        // Effort and tools live in the system turn that opens the prompt.
        if turns.first?.role != .system, reasoning == .on || !tools.isEmpty {
            turns.insert(Turn(role: .system, blocks: [.text("")]), at: 0)
        }
        let keepsThinking = preserveThinking || !tools.isEmpty
        let lastUser = turns.indices.last { index in
            switch turns[index].role {
            case .user: turns[index].startsTurn
            case .system: index > 0
            default: false
            }
        } ?? -1

        var text = beginMark
        for (index, turn) in turns.enumerated() {
            switch turn.role {
            case .assistant:
                guard let message = turn.message else { continue }
                if reasoning == .on, keepsThinking || index > lastUser {
                    text += safe(message.thinking ?? "") + endThinkMark
                }
                text += safe(message.content ?? "")
                if !message.toolCalls.isEmpty { text += "\n\n" + (try calls(message.toolCalls)) }
                text += endMark
                continue
            case .system, .developer:
                text += systemMark
                if index == 0, reasoning == .on {
                    text += "Reasoning Effort: \(effort(reasoningEffort)) "
                        + "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                }
            case .user, .tool:
                text += userMark
            }
            text += turn.blocks.map { block in
                switch block {
                case .text(let value): safe(value)
                case .toolResult(_, let value): "<tool_result>" + safe(value) + "</tool_result>"
                }
            }.joined(separator: "\n\n")
            if index == 0, !tools.isEmpty { text += "\n\n" + toolInstructions(tools) }

            // The model answers next, unless this is the opening system turn.
            let opensReply = turn.role == .user || index > 0
            guard opensReply, index + 1 == turns.count || turns[index + 1].role == .assistant else { continue }
            text += assistantHeader(reasoning == .on && (keepsThinking || index >= lastUser) ? .on : .off)
        }
        return text
    }

    /// User messages and tool results that follow each other are one turn.
    /// Results come in the order their calls were made.
    private static func turns(_ messages: [InferenceChatMessage]) -> [Turn] {
        var turns: [Turn] = []
        for message in messages {
            let content = message.content ?? ""
            switch message.role {
            case .system, .developer:
                turns.append(Turn(role: .system, blocks: [.text(content)]))
            case .assistant:
                turns.append(Turn(role: .assistant, message: message))
            case .user, .tool:
                if turns.last?.role != .user { turns.append(Turn(role: .user)) }
                turns[turns.count - 1].blocks.append(
                    message.role == .user ? .text(content) : .toolResult(id: message.toolCallID, text: content))
            }
        }
        var order: [String: Int] = [:]
        for index in turns.indices {
            if let calls = turns[index].message?.toolCalls, !calls.isEmpty {
                order = Dictionary(calls.enumerated().map { ($1.id, $0) }, uniquingKeysWith: { _, last in last })
                continue
            }
            let slots = turns[index].blocks.indices.filter {
                if case .toolResult = turns[index].blocks[$0] { true } else { false }
            }
            guard slots.count > 1, !order.isEmpty else { continue }
            func rank(_ slot: Int) -> Int {
                guard case .toolResult(let id?, _) = turns[index].blocks[slot] else { return 0 }
                return order[id] ?? 0
            }
            let sorted = slots.map { (rank($0), $0) }.sorted { $0 < $1 }.map { turns[index].blocks[$0.1] }
            for (slot, block) in zip(slots, sorted) { turns[index].blocks[slot] = block }
        }
        return turns
    }

    private static func calls(_ calls: [InferenceToolCall]) throws -> String {
        let body = try calls.map { call in
            guard case .object(let arguments) = call.arguments else {
                throw GFTokenizerError.invalidChatTemplate("DeepSeek tool arguments must be an object")
            }
            let parameters = arguments.keys.sorted().map { key in
                let value = arguments[key]!
                let isString: Bool, body: String
                if case .string(let literal) = value { (isString, body) = (true, literal) }
                else { (isString, body) = (false, Qwen4Prompt.pythonJSON(value)) }
                return "<\(dsmlMark) parameter name=\"\(safe(key))\" string=\"\(isString)\">"
                    + safe(body) + "</\(dsmlMark) parameter>"
            }.joined(separator: "\n")
            return "<\(dsmlMark) invoke name=\"\(safe(call.name))\">\n\(parameters)\n</\(dsmlMark) invoke>"
        }.joined(separator: "\n")
        return "<\(dsmlMark) calls>\n\(body)\n</\(dsmlMark) calls>"
    }

    private static func toolInstructions(_ tools: [InferenceFunctionDefinition]) -> String {
        let schemas = tools.map { tool in
            safe("{\"name\": " + Qwen4Prompt.pythonJSON(.string(tool.name))
                + ", \"description\": " + Qwen4Prompt.pythonJSON(.string(tool.description))
                + ", \"parameters\": " + Qwen4Prompt.pythonJSON(tool.parameters) + "}")
        }.joined(separator: "\n")
        return """
        ## Tools

        You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<\(dsmlMark) calls>" block like the following:

        <\(dsmlMark) calls>
        <\(dsmlMark) invoke name="$TOOL_NAME">
        <\(dsmlMark) parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</\(dsmlMark) parameter>
        ...
        </\(dsmlMark) invoke>
        <\(dsmlMark) invoke name="$TOOL_NAME2">
        ...
        </\(dsmlMark) invoke>
        </\(dsmlMark) calls>

        String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

        If thinking_mode is enabled (triggered by \(thinkMark)), you MUST output your complete reasoning inside \(thinkMark)...\(endThinkMark) BEFORE any tool calls or final response.

        Otherwise, output directly after \(endThinkMark) with tool calls or final response.

        ### Available Tool Schemas

        \(schemas)

        You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.

        """
    }
}

/// Parses a whole DSML block, from `<｜DSML｜ calls>` to `</｜DSML｜ calls>`.
struct DeepSeekToolCallParser {
    private static let mark = DeepSeekPrompt.dsmlMark

    func parse(_ text: String, allowedTools: Set<String>,
               idGenerator: () -> String) throws -> [ParsedToolCall] {
        guard text.utf8.count <= QwenToolCallParser.maximumBytes else { throw ToolCallParserError.oversized }
        var rest = Substring(text)
        func skipSpace() { rest = rest.drop { $0.isWhitespace } }
        func take(_ literal: String) -> Bool {
            guard rest.hasPrefix(literal) else { return false }
            rest = rest.dropFirst(literal.count)
            return true
        }
        func require(_ literal: String) throws {
            guard take(literal) else { throw ToolCallParserError.malformed }
        }
        func read(until literal: String) throws -> String {
            guard let range = rest.range(of: literal) else { throw ToolCallParserError.malformed }
            defer { rest = rest[range.upperBound...] }
            return String(rest[..<range.lowerBound])
        }

        try require("<\(Self.mark) calls>")
        skipSpace()
        var calls: [ParsedToolCall] = []
        while !take("</\(Self.mark) calls>") {
            try require("<\(Self.mark) invoke name=\"")
            let name = try read(until: "\">")
            guard name.range(of: "^[A-Za-z0-9_.-]{1,64}$", options: .regularExpression) != nil else {
                throw ToolCallParserError.malformed
            }
            guard allowedTools.contains(name) else { throw ToolCallParserError.unknownTool(name) }
            skipSpace()
            var arguments: [String: JSONValue] = [:]
            while !take("</\(Self.mark) invoke>") {
                try require("<\(Self.mark) parameter name=\"")
                let key = try read(until: "\" string=\"")
                let isString = take("true\">")
                if !isString { try require("false\">") }
                let body = try read(until: "</\(Self.mark) parameter>")
                guard !key.isEmpty, arguments[key] == nil else { throw ToolCallParserError.malformed }
                if isString {
                    arguments[key] = .string(body)
                } else {
                    guard let value = try? JSONDecoder().decode(JSONValue.self, from: Data(body.utf8)) else {
                        throw ToolCallParserError.malformed
                    }
                    arguments[key] = value
                }
                skipSpace()
            }
            let value = JSONValue.object(arguments)
            calls.append(ParsedToolCall(id: idGenerator(), name: name, arguments: value,
                                        argumentsJSON: try value.encoded()))
            skipSpace()
        }
        guard !calls.isEmpty, rest.allSatisfy(\.isWhitespace) else { throw ToolCallParserError.malformed }
        return calls
    }
}

/// Reads a DeepSeek assistant turn as it streams.
///
/// A tool block opens with the ordinary text `<` before the `｜DSML｜` token,
/// so text that could be the start of one (`\n\n<`) is held until the next
/// token settles it.
final class DeepSeekAssistantDecoder {
    private enum Phase { case thinking, text, tool }
    private static let opening = "\n\n<"

    private let tokenizer: GFTokenizer
    private let allowedTools: Set<String>
    private let idGenerator: @Sendable () -> String
    private var phase: Phase
    private var held = ""
    private var toolTokens: [Int32] = []
    private var lastMark = 0
    private var failed = false
    private(set) var emittedCalls = 0

    init(tokenizer: GFTokenizer, allowedTools: Set<String>, startsThinking: Bool,
         idGenerator: @escaping @Sendable () -> String) {
        self.tokenizer = tokenizer
        self.allowedTools = allowedTools
        self.idGenerator = idGenerator
        phase = startsThinking ? .thinking : .text
    }

    var isInReasoning: Bool { phase == .thinking }
    var isInToolCall: Bool { phase == .tool }
    var hasToolCalls: Bool { emittedCalls > 0 }

    private func event(_ text: String) -> [StructuredAssistantEvent] {
        guard !text.isEmpty else { return [] }
        return [phase == .thinking ? .thinking(text) : .content(text)]
    }

    private func release() -> [StructuredAssistantEvent] {
        defer { held = "" }
        return event(held)
    }

    private func route(_ delta: String) -> [StructuredAssistantEvent] {
        guard phase == .text else { return event(delta) }
        held += delta
        // `Character` would fuse a held "\n" with what follows it, so compare scalars.
        let scalars = Array(held.unicodeScalars), opening = Array(Self.opening.unicodeScalars)
        let keep = (0...min(opening.count, scalars.count)).last { count in
            scalars.suffix(count).elementsEqual(opening.prefix(count))
                || (count == 1 && scalars.last == "<")
        } ?? 0
        let text = String(String.UnicodeScalarView(scalars.dropLast(keep)))
        held = String(String.UnicodeScalarView(scalars.suffix(keep)))
        return event(text)
    }

    func consume(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        guard !failed else { throw ToolCallParserError.malformed }
        if phase == .tool { return try consumeTool(tokenID) }
        // Text the detokenizer held back belongs before this token.
        var events = route(delta)
        if tokenID == tokenizer.thinkStartID {
            events += release()
            phase = .thinking
        } else if tokenID == tokenizer.thinkEndID {
            events += release()
            phase = .text
        } else if tokenID == tokenizer.toolCallStartID {
            guard phase == .text, held.hasSuffix("<") else {
                // The marker on its own, in prose or in reasoning, is text.
                events += release() + event(DeepSeekPrompt.dsmlMark)
                return events
            }
            held = ""
            phase = .tool
            toolTokens = [tokenID]
            lastMark = 0
        } else if tokenizer.stopTokenIDs.contains(tokenID) {
            events += release()
        }
        return events
    }

    private func consumeTool(_ tokenID: Int32) throws -> [StructuredAssistantEvent] {
        toolTokens.append(tokenID)
        do {
            guard toolTokens.count * MemoryLayout<Int32>.size <= QwenToolCallParser.maximumBytes else {
                throw ToolCallParserError.oversized
            }
            if tokenID == tokenizer.toolCallStartID { lastMark = toolTokens.count - 1 }
            // The closing tag is a handful of tokens after its marker.
            guard lastMark > 0, toolTokens.count - lastMark <= 8,
                  tokenizer.decode(Array(toolTokens[lastMark...]), skipSpecialTokens: false)
                    .hasPrefix("\(DeepSeekPrompt.dsmlMark) calls>") else { return [] }
            let text = "<" + tokenizer.decode(toolTokens, skipSpecialTokens: false)
            let calls = try DeepSeekToolCallParser().parse(text, allowedTools: allowedTools,
                                                           idGenerator: idGenerator)
            toolTokens = []
            phase = .text
            emittedCalls += calls.count
            return calls.map(StructuredAssistantEvent.toolCall)
        } catch {
            failed = true
            throw error
        }
    }

    func consumeTail(_ text: String) throws -> [StructuredAssistantEvent] {
        guard !failed else { throw ToolCallParserError.malformed }
        guard phase != .tool else { return [] }
        return route(text) + release()
    }

    func finish() throws {
        guard !failed, phase != .tool else { throw ToolCallParserError.malformed }
    }
}
