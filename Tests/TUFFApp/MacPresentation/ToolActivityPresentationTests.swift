import Testing
import TUFFAppCore
@testable import TUFFMac

@Suite struct ToolActivityPresentationTests {
    private func entry(_ id: String, _ name: String, _ state: AppToolActivity.State = .succeeded,
                       result: String = "") -> ToolActivityEntry {
        ToolActivityEntry(id: id, name: name, detail: "", summary: "", resultText: result, state: state)
    }

    @MainActor
    @Test func multipleWorkspaceCallsAreSummarizedWithoutMislabeling() {
        #expect(ToolActivityEntry.headline([entry("1", "list_files"), entry("2", "edit_file"), entry("3", "read_file")])
            == "Worked with files")
        #expect(ToolActivityEntry.headline([entry("1", "edit_file"), entry("2", "run_command", .failed)])
            == "Worked with files and ran commands, with errors")
        #expect(entry("2", "run_command", .failed).title == "Command failed")
    }

    @MainActor
    @Test func anotherChatDoesNotHideAnAvailableSendButton() {
        #expect(GenerateControl.mode(selectedRunning: false, loading: false, anyRunning: true, canSubmit: true) == .send)
        #expect(GenerateControl.mode(selectedRunning: true, loading: false, anyRunning: true, canSubmit: true) == .running)
        #expect(GenerateControl.mode(selectedRunning: false, loading: true, anyRunning: true, canSubmit: false) == .loading)
        #expect(GenerateControl.mode(selectedRunning: false, loading: false, anyRunning: true, canSubmit: false) == .otherChatRunning)
    }

    @Test func completedCommandKeepsItsActualOutput() {
        let call = AppToolCall(id: "one", name: "run_command", arguments: .object(["command": .string("exit 7")]))
        let result = AppToolResult(callID: call.id, name: call.name, status: .failed,
                                   modelText: "marker\\n[Exit status 7.]", summary: "Exit status 7")
        let round = AppToolRound(calls: [call], results: [result])
        let shown = ToolActivityEntry.entries(from: [round])
        #expect(shown.count == 1)
        #expect(shown.first?.state == .failed)
        #expect(shown.first?.resultText == result.modelText)
    }

    @Test func finishedSubagentCallListsWhatItRan() {
        let call = AppToolCall(id: "one", name: "delegate_task", arguments: .object(["task": .string("Look")]))
        let search = AppToolCall(id: "s1", name: "search_files", arguments: .object(["query": .string("ferry")]))
        var result = AppToolResult(callID: "one", name: call.name, status: .succeeded,
                                   modelText: "Report", summary: "Completed")
        result.subagentRounds = [AppToolRound(calls: [search], results: [
            AppToolResult(callID: "s1", name: search.name, status: .succeeded,
                          modelText: "Found", summary: "1 passage from 1 file")])]
        let shown = ToolActivityEntry.entries(from: [AppToolRound(calls: [call], results: [result])])
        #expect(shown.map(\.id) == ["one", "one-sub-s1"])
        #expect(shown.map(\.title) == ["Ran a sub-agent", "Searched your files"])
        #expect(shown.last?.detail == "ferry")
        #expect(ToolActivityEntry.headline(shown) == "Used a sub-agent")
        #expect(entry("x", "delegate_task", .failed).title == "Sub-agent failed")
    }

    // MARK: Reasoning and tools where they happened

    private func round(_ thinking: String?, _ content: String, calls: [String]) -> AppToolRound {
        let made = calls.map { AppToolCall(id: $0, name: "web_search", arguments: .object(["query": .string($0)])) }
        return AppToolRound(thinking: thinking, content: content, calls: made,
                            results: made.map { AppToolResult(callID: $0.id, name: $0.name, status: .succeeded,
                                                              modelText: "r", summary: "") })
    }

    private func kinds(_ segments: [TranscriptSegment]) -> [String] {
        segments.map { segment in
            switch segment {
            case .activity(_, let steps):
                "box(" + steps.map { if case .tool = $0 { "tool" } else { "think" } }.joined(separator: ",") + ")"
            case .text(_, let text): text
            case .liveText: "live"
            }
        }
    }

    /// Reasoning and tools back to back are one box; text splits boxes.
    @Test func backToBackStepsShareABoxAndTextSplitsThem() {
        let segments = TranscriptSegment.finished(
            rounds: [round("plan", "", calls: ["a"]), round("look again", "Part one.", calls: ["b"])],
            thinking: "wrap up", response: "Done.")
        #expect(kinds(segments) == ["box(think,tool,think)", "Part one.", "box(tool,think)", "Done."])
        // Plain reasoning then an answer: one box above the text.
        #expect(kinds(TranscriptSegment.finished(rounds: [], thinking: "hm", response: "Hi")) == ["box(think)", "Hi"])
        #expect(kinds(TranscriptSegment.finished(rounds: [], thinking: "  ", response: "Hi")) == ["Hi"])
    }

    @Test func liveAnswerKeepsItsBoxWhileItGrowsAndIdsSurviveTheRoundFinishing() {
        let running = ToolActivityEntry(id: "a", name: "web_search", detail: "q", summary: "",
                                        resultText: "", state: .running)
        // Reasoning, then a running call, no text yet: one box, live text last.
        let live = TranscriptSegment.live(rounds: [], thinking: "plan", liveTextIsEmpty: true,
                                          currentActivities: [running])
        #expect(kinds(live) == ["box(think,tool)", "live"])
        // The round finishes; the next generation is reasoning again.
        let next = TranscriptSegment.live(rounds: [round("plan", "", calls: ["a"])], thinking: "more",
                                          liveTextIsEmpty: true, currentActivities: [])
        #expect(kinds(next) == ["box(think,tool,think)", "live"])
        #expect(live.first?.id == next.first?.id)
        guard case .activity(_, let before) = live.first, case .activity(_, let after) = next.first else {
            Issue.record("expected boxes"); return
        }
        #expect(before[1].id == after[1].id)
        // Text arrives: the box stays above it.
        #expect(kinds(TranscriptSegment.live(rounds: [], thinking: "plan", liveTextIsEmpty: false,
                                             currentActivities: [])) == ["box(think)", "live"])
        // A call after streamed text gets its own box below the text.
        #expect(kinds(TranscriptSegment.live(rounds: [], thinking: "plan", liveTextIsEmpty: false,
                                             currentActivities: [running])) == ["box(think)", "live", "box(tool)"])
    }

    @MainActor
    @Test func boxHeadlineNamesWhatHappened() {
        let tool = TranscriptStep.tool(entry("a", "web_search"))
        let think = TranscriptStep.thinking(id: "t", text: "x")
        #expect(ActivityBlockView(steps: [think], isRunning: false).headline == "Thought")
        #expect(ActivityBlockView(steps: [tool], isRunning: false).headline == "Searched the web")
        #expect(ActivityBlockView(steps: [think, tool], isRunning: false).headline == "Thought and searched the web")
        #expect(ActivityBlockView(steps: [tool, think], isRunning: true).headline == "Thinking…")
        #expect(ActivityBlockView(steps: [think, tool], isRunning: true).headline == "Reading results…")
        let genericRunning = ToolActivityEntry(id: "p", name: "", detail: "", summary: "",
                                               resultText: "", state: .running)
        #expect(ActivityBlockView(steps: [.tool(genericRunning)], isRunning: true).headline == "Using a tool…")
    }
}
