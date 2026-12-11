import Foundation
import Testing
@testable import TUFFEngine

@Suite("MiniMax native tool calls")
struct MiniMaxDecoderTests {
    let tok: GFTokenizer

    init() async throws {
        let folder = try #require(Bundle.module.url(
            forResource: "MiniMaxTokenizer", withExtension: nil, subdirectory: "Fixtures"))
        tok = try await GFTokenizer.load(from: folder)
    }

    private let schemas: [String: JSONValue] = ["read": .object([
        "type": .string("object"), "properties": .object([
            "path": .object(["type": .string("string")]),
            "i": .object(["type": .string("string")]),
            "limit": .object(["type": .string("integer")]),
            "options": .object(["type": .string("object")]),
        ]),
    ])]

    private func parse(_ body: String) throws -> [ParsedToolCall] {
        try MiniMaxToolCallParser().parse(body, allowedTools: ["read"],
            parameterSchemas: schemas, idGenerator: { "call_test" })
    }

    private func feed(_ text: String, decoder: StructuredAssistantDecoder) throws -> [StructuredAssistantEvent] {
        var events: [StructuredAssistantEvent] = []
        var detok = GFDetokenizer(tokenizer: tok, barrierTokenIDs: tok.structuralMarkerIDs)
        for id in tok.encode(text, addBOS: false) {
            events += try decoder.consume(tokenID: id, delta: detok.push(id))
        }
        events += try decoder.consumeTail(detok.flush())
        return events
    }

    @Test("Real MiniMax ordinary-token flags still delimit native tool calls")
    func capturedReadCall() throws {
        #expect(tok.dialect == .minimax)
        #expect(tok.toolCallStartID == 200052)
        #expect(tok.toolCallEndID == 200053)
        let d = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["read"],
            promptOpensThinking: true, parameterSchemas: schemas, idGenerator: { "call_test" })
        let events = try feed("""
        private reasoning</think>

        <minimax:tool_call>
        <invoke name="read">
        <parameter name="i">Reading probe.txt</parameter>
        <parameter name="path">probe.txt</parameter>
        </invoke>
        </minimax:tool_call>
        """, decoder: d)
        let visible = events.compactMap { if case .content(let s) = $0 { s } else { nil } }.joined()
        let thoughts = events.compactMap { if case .thinking(let s) = $0 { s } else { nil } }.joined()
        let calls = events.compactMap { if case .toolCall(let c) = $0 { c } else { nil } }
        #expect(visible.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        #expect(thoughts == "private reasoning")
        #expect(calls.count == 1)
        #expect(calls.first?.arguments == .object([
            "i": .string("Reading probe.txt"), "path": .string("probe.txt"),
        ]))
        #expect(d.hasToolCalls)
        try d.finish()
    }

    @Test("Malformed or incomplete invokes never emit partial calls", arguments: [
        "", "text", "<invoke name=\"read\">", "<invoke name=\"read\"></invoke>junk",
        "<invoke name=\"read\"><parameter name=\"path\">x</invoke>",
        "<invoke name=\"read\"><parameter name=\"path\">a</parameter><parameter name=\"path\">b</parameter></invoke>",
        "<invoke name=\"read\"><parameter name=\"limit\">oops</parameter></invoke>",
    ])
    func malformed(_ body: String) {
        #expect(throws: ToolCallParserError.malformed) { _ = try parse(body) }
    }

    @Test("Oversized native payloads are rejected")
    func oversized() {
        #expect(throws: ToolCallParserError.oversized) {
            _ = try parse(String(repeating: "x", count: MiniMaxToolCallParser.maximumBytes + 1))
        }
    }
}
