import Foundation
import Testing
import TUFFDecodeProtocol
@testable import TUFFAppCore

@Suite struct DecodeServiceStreamingTests {
    @Test(arguments: [DecodeServiceEventKind.finished, .cancelled, .failed])
    func incrementalTextSurvivesThrottlingAndTerminalEvents(
        terminal: DecodeServiceEventKind
    ) async throws {
        let commands = Pipe()
        let responses = Pipe()
        let client = DecodeServiceInferenceClient(
            input: commands.fileHandleForWriting,
            output: responses.fileHandleForReading)
        let request = AppGenerationRequest(
            modelDirectory: FileManager.default.temporaryDirectory,
            prompt: "List fruit", maxNewTokens: 32)
        let stream = client.generate(request)
        let service = Task.detached {
            defer { try? responses.fileHandleForWriting.close() }
            let command = try DecodeFrameCodec.read(
                DecodeServiceCommand.self, from: commands.fileHandleForReading)
            guard case .generate(let generation) = command else {
                Issue.record("Expected a generation command")
                return
            }
            // Several deltas arrive inside one publication interval, including
            // leading whitespace and multibyte text. The terminal event has no text.
            for (index, text) in [" ", "Mango", ", ", "pêche", ", pear"].enumerated() {
                try responses.fileHandleForWriting.write(contentsOf: DecodeFrameCodec.encode(
                    DecodeServiceEvent(kind: .snapshot,
                        generationID: generation.generationID,
                        sequence: UInt64(index + 1), textDelta: text,
                        tokenCount: index + 1, decodeSeconds: 0.01)))
            }
            try responses.fileHandleForWriting.write(contentsOf: DecodeFrameCodec.encode(
                DecodeServiceEvent(kind: terminal,
                    generationID: generation.generationID,
                    tokenCount: 5, decodeSeconds: 0.01)))
        }
        var text = ""
        var terminalSeen = false
        var failed = false
        do {
            for try await event in stream {
                switch event {
                case .token(let token):
                    #expect(!terminalSeen)
                    text += token.textDelta
                case .finished, .cancelled, .failed:
                    terminalSeen = true
                default: break
                }
            }
        } catch {
            failed = true
        }
        try await service.value
        #expect(text == " Mango, pêche, pear")
        #expect(terminalSeen)
        #expect(failed == (terminal == .failed))
        #expect(client.generationTranscriptMailbox.drain().completeText == text)
    }

    @Test func visibleTextFlushesBeforeToolCallThinkingAndSilentGaps() throws {
        let generationID = UUID()
        // Session clients have no mailbox: every snapshot must forward immediately
        // instead of holding the last token behind a 500 ms throttle.
        var sessionTranslator = DecodeGenerationEventTranslator(options: AppRuntimeOptions(), mailbox: nil)
        let first = try sessionTranslator.consume(DecodeServiceEvent(
            kind: .snapshot, generationID: generationID, sequence: 1,
            textDelta: "Let me check", tokenCount: 3, decodeSeconds: 0.1))
        let second = try sessionTranslator.consume(DecodeServiceEvent(
            kind: .snapshot, generationID: generationID, sequence: 2,
            textDelta: " now.", tokenCount: 4, decodeSeconds: 0.2))
        var prepEvent = DecodeServiceEvent(
            kind: .snapshot, generationID: generationID, sequence: 3,
            textDelta: "", tokenCount: 4, decodeSeconds: 0.25)
        prepEvent.preparingToolCall = true
        let third = try sessionTranslator.consume(prepEvent)
        #expect(first.events.count == 1)
        #expect(second.events.count == 1)
        #expect(third.events == [.preparingToolCall])

        // Even with a mailbox and 500 ms throttle active, switching to thinking
        // or entering a silent memory-only gap flushes pending visible text.
        let mailbox = GenerationTranscriptMailbox()
        var throttled = DecodeGenerationEventTranslator(options: AppRuntimeOptions(), mailbox: mailbox)
        _ = try throttled.consume(DecodeServiceEvent(
            kind: .snapshot, generationID: generationID, sequence: 1,
            textDelta: "Start", tokenCount: 1, decodeSeconds: 0.05))
        let held = try throttled.consume(DecodeServiceEvent(
            kind: .snapshot, generationID: generationID, sequence: 2,
            textDelta: " last", tokenCount: 2, decodeSeconds: 0.1))
        #expect(held.events.isEmpty)
        let flushedOnThink = try throttled.consume(DecodeServiceEvent(
            kind: .snapshot, generationID: generationID, sequence: 3,
            textDelta: "", thinkingDelta: "hmm", tokenCount: 3, decodeSeconds: 0.15))
        #expect(flushedOnThink.events.count == 2)
        if case .token(let t) = flushedOnThink.events[0] {
            #expect(t.textDelta == " last")
            #expect(t.index == 1)
            #expect(t.elapsedDecodeSeconds == 0.1)
        } else {
            Issue.record("Expected pending visible text flushed before thinking")
        }
        if case .thinking(let th) = flushedOnThink.events[1] {
            #expect(th.textDelta == "hmm")
            #expect(th.index == 2)
            #expect(th.elapsedDecodeSeconds == 0.15)
        } else {
            Issue.record("Expected thinking event after flushed token")
        }

        let heldAgain = try throttled.consume(DecodeServiceEvent(
            kind: .snapshot, generationID: generationID, sequence: 4,
            textDelta: " tail", tokenCount: 4, decodeSeconds: 0.2))
        #expect(heldAgain.events.isEmpty)
        let flushedOnMemory = try throttled.consume(DecodeServiceEvent(
            kind: .memory, generationID: generationID))
        #expect(flushedOnMemory.events.count == 2)
        if case .token(let t) = flushedOnMemory.events[0] {
            #expect(t.textDelta == " tail")
        } else {
            Issue.record("Expected pending visible text flushed on silent memory heartbeat")
        }
        #expect(flushedOnMemory.events[1] == .memorySample)
    }
}
