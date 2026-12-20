import Foundation
import TUFFAppCore

/// One step of the model's work that is not answer text.
enum TranscriptStep: Equatable, Identifiable {
    case thinking(id: String, text: String)
    case tool(ToolActivityEntry)

    var id: String {
        switch self {
        case .thinking(let id, _): id
        case .tool(let entry): entry.id
        }
    }
}

/// An answer in the order the model produced it. Reasoning and tool calls
/// that come back to back share one box; text between them splits the boxes.
enum TranscriptSegment: Equatable, Identifiable {
    /// Back-to-back reasoning and tool calls. The id is the first step's, so
    /// a box keeps its state while it grows.
    case activity(id: String, steps: [TranscriptStep])
    case text(id: String, text: String)
    /// Where the live answer streams.
    case liveText

    var id: String {
        switch self {
        case .activity(let id, _): id
        case .text(let id, _): id
        case .liveText: "live-text"
        }
    }

    /// The ids are positional (round index, call id), so a round that moves
    /// from live to finished keeps the same ids and its box stays open.
    static func thinkingID(round: Int) -> String { "think-\(round)" }
    static func textID(round: Int) -> String { "text-\(round)" }
    static func toolID(round: Int, callID: String) -> String { "tool-\(round)-\(callID)" }

    /// A finished answer: each tool round's reasoning, text and calls, then
    /// the final reasoning and answer.
    static func finished(rounds: [AppToolRound], thinking: String, response: String) -> [TranscriptSegment] {
        var items = roundItems(rounds)
        items.append(.step(.thinking(id: thinkingID(round: rounds.count), text: thinking)))
        items.append(.text(id: textID(round: rounds.count), text: response))
        return group(items)
    }

    /// The answer being generated. The live text stays last while it is
    /// empty, so reasoning and the calls after it share one box; once it has
    /// text, calls made after it get a box below it.
    static func live(rounds: [AppToolRound], thinking: String, liveTextIsEmpty: Bool,
                     currentActivities: [ToolActivityEntry]) -> [TranscriptSegment] {
        let round = rounds.count
        var items = roundItems(rounds)
        items.append(.step(.thinking(id: thinkingID(round: round), text: thinking)))
        let tools = currentActivities.map { entry in
            Item.step(.tool(entry.withID(toolID(round: round, callID: entry.id))))
        }
        if liveTextIsEmpty {
            items += tools
            return group(items) + [.liveText]
        }
        items.append(.live)
        items += tools
        return group(items)
    }

    private enum Item {
        case step(TranscriptStep)
        case text(id: String, text: String)
        case live
    }

    private static func roundItems(_ rounds: [AppToolRound]) -> [Item] {
        var items: [Item] = []
        for (index, round) in rounds.enumerated() {
            items.append(.step(.thinking(id: thinkingID(round: index), text: round.thinking ?? "")))
            items.append(.text(id: textID(round: index), text: round.content))
            items += ToolActivityEntry.entries(from: round).map {
                .step(.tool($0.withID(toolID(round: index, callID: $0.id))))
            }
        }
        return items
    }

    private static func group(_ items: [Item]) -> [TranscriptSegment] {
        var segments: [TranscriptSegment] = []
        var steps: [TranscriptStep] = []
        func flush() {
            guard let first = steps.first else { return }
            segments.append(.activity(id: first.id, steps: steps))
            steps = []
        }
        for item in items {
            switch item {
            case .step(.thinking(_, let text)) where text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty:
                continue
            case .step(let step):
                steps.append(step)
            case .text(_, let text) where text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty:
                continue
            case .text(let id, let text):
                flush()
                segments.append(.text(id: id, text: text))
            case .live:
                flush()
                segments.append(.liveText)
            }
        }
        flush()
        return segments
    }
}

extension ToolActivityEntry {
    func withID(_ id: String) -> ToolActivityEntry {
        ToolActivityEntry(id: id, name: name, detail: detail, summary: summary,
                          resultText: resultText, state: state,
                          subagentRounds: subagentRounds,
                          subagentConversationID: subagentConversationID,
                          referencedConversationIDs: referencedConversationIDs)
    }
}
