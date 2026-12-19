import Foundation

public enum AppSubagent {
    static let instructions = "You are a sub-agent. Another assistant handed you the task below; it sees only your final reply. Do the task with your tools, then reply with a short report of what you did and found, including any failures."

    public static func attach(to runner: AppAnswerRunner, request: AppGenerationRequest,
                              capabilities: AppChatCapabilities) -> AppAnswerRunner {
        var withoutSubagent = capabilities
        withoutSubagent.subagent = false
        let childCapabilities = withoutSubagent
        let child = runner
        var toolbox = runner.toolbox
        toolbox.subagent = { task, context in
            try await run(task, runner: child, parent: request, capabilities: childCapabilities,
                          context: context)
        }
        return AppAnswerRunner(client: runner.client, toolbox: toolbox, limits: runner.limits)
    }

    private final class Collector: @unchecked Sendable {
        let lock = NSLock()
        var text = ""
        var terminal: AppAnswerEvent?
        var round = 0
        var sources: [AppSource] = []
        var rounds: [AppToolRound] = []

        func beginRound(_ round: Int) -> Int {
            lock.withLock { self.round = round; self.text = ""; return round }
        }

        func addSources(_ added: [AppSource]) {
            lock.withLock {
                for source in added where !sources.contains(where: { $0.id == source.id }) {
                    sources.append(source)
                }
            }
        }

        func finish(_ event: AppAnswerEvent) -> Int {
            lock.withLock { terminal = event; return round }
        }

        private var childToolSeconds = 0.0
        /// A generation's `toolSeconds` is cumulative for the child session,
        /// so only the growth since the last one is new tool time.
        func newToolSeconds(_ total: Double) -> Double {
            lock.withLock {
                let delta = max(0, total - childToolSeconds)
                childToolSeconds = max(childToolSeconds, total)
                return delta
            }
        }

        /// One child generation: the seconds it spent generating and any new
        /// tool time since the previous generation.
        func addGeneration(_ diagnostics: AppDiagnostics) -> (generation: Double, tool: Double) {
            let generation = (diagnostics.prefillSeconds ?? 0)
                + (diagnostics.timeToFirstTokenSeconds ?? 0)
                + diagnostics.decodeSeconds
            let tool = newToolSeconds(diagnostics.toolSeconds ?? 0)
            return (generation, tool)
        }
    }

    static func run(_ task: String, runner: AppAnswerRunner, parent: AppGenerationRequest,
                    capabilities: AppChatCapabilities, context: AppSubagentContext) async throws -> String {
        var request = parent
        request.prompt = task
        // Build the child's prompt from its own capabilities instead of
        // editing the parent's instruction text, so the two cannot drift.
        let base = parent.baseSystemPrompt.isEmpty ? parent.systemPrompt : parent.baseSystemPrompt
        let childInstructions = AppToolCatalog.systemInstructions(
            for: capabilities, currentDate: toolDate())
        request.systemPrompt = [base, childInstructions, instructions]
            .filter { !$0.isEmpty }.joined(separator: "\n\n")
        request.assistantPrefix = ""
        request.history = []
        request.imageAttachments = []
        request.currentRounds = []
        request.tools = AppToolCatalog.definitions(for: capabilities)
        request.conversationKey = nil
        request.preservesFullHistory = false
        let cancellation = AppAnswerCancellation()
        let collector = Collector()
        let prefix = context.activityPrefix

        let thinkingActivity: @Sendable (Int, AppToolActivity.State, String) -> AppToolActivity = {
            round, state, summary in
            AppToolActivity(id: "\(prefix)-thinking-\(round)",
                            name: "subagent", title: "Sub-agent thinking",
                            detail: "Working on the delegated task.",
                            state: state, summary: summary)
        }

        await withTaskCancellationHandler {
            await runner.run(request, capabilities: capabilities, firstSourceID: 1,
                             userText: context.userText,
                             hasLocalContext: context.hasLocalContext,
                             localTexts: context.localTexts,
                             readableURLs: context.readableURLs,
                             takeUserQueryCandidate: context.takeUserQueryCandidate,
                             cancellation: cancellation,
                             onGeneration: { diagnostics in
                                 let added = collector.addGeneration(diagnostics)
                                 if added.tool > 0 { context.recordToolSeconds(added.tool) }
                                 if added.generation > 0 {
                                     context.recordGenerationSeconds(added.generation)
                                 }
                             }) { event in
                switch event {
                case .generationStarted(let round):
                    let current = collector.beginRound(round)
                    await context.onActivity(thinkingActivity(current, .running, ""))
                case .toolActivity(let activity):
                    await context.onActivity(AppToolActivity(
                        id: "\(prefix)-\(activity.id)", name: activity.name,
                        title: "Sub-agent: \(activity.title)", detail: activity.detail,
                        state: activity.state, summary: activity.summary,
                        resultText: activity.resultText))
                case .toolRoundFinished(let round, let sources):
                    collector.addSources(sources)
                    collector.lock.withLock { collector.rounds.append(round) }
                case .inference(.token(let token)):
                    collector.lock.withLock { collector.text += token.textDelta }
                case .finished:
                    let current = collector.finish(event)
                    await context.onActivity(thinkingActivity(current, .succeeded, "Finished"))
                case .failed:
                    let current = collector.finish(event)
                    await context.onActivity(thinkingActivity(current, .failed, "Failed"))
                case .cancelled:
                    let current = collector.finish(event)
                    await context.onActivity(thinkingActivity(current, .cancelled, "Stopped"))
                default:
                    break
                }
            }
        } onCancel: {
            cancellation.cancel()
        }
        let (text, terminal, childSources, rounds) = collector.lock.withLock {
            (collector.text, collector.terminal, collector.sources, collector.rounds)
        }
        // Only the calls and results, as the sub-agent saw them. The source
        // ids are dropped: they number the child's list, not the answer's.
        context.recordRounds(rounds.map { round in
            AppToolRound(id: round.id, calls: round.calls, results: round.results.map {
                AppToolResult(callID: $0.callID, name: $0.name, status: $0.status,
                              modelText: $0.modelText, summary: $0.summary)
            })
        })
        switch terminal {
        case .finished?:
            var report = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if report.isEmpty { report = "The sub-agent finished without a report." }
            let mapping = context.absorbSources(childSources)
            return rewriteCitations(in: report, mapping: mapping)
        case .failed(let error, _)?:
            throw AppToolValidationError("The sub-agent failed: \(error)")
        default:
            throw CancellationError()
        }
    }

    /// The same day string the parent's tool instructions carry.
    static func toolDate(_ date: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "MMMM d, yyyy"
        return formatter.string(from: date)
    }

    /// Rewrites `[n]` markers in a child report to the parent's source ids.
    static func rewriteCitations(in text: String, mapping: [Int: Int]) -> String {
        guard !mapping.isEmpty else { return text }
        var result = ""
        result.reserveCapacity(text.count)
        var index = text.startIndex
        while index < text.endIndex {
            if text[index] == "[" {
                var cursor = text.index(after: index)
                var digits = ""
                while cursor < text.endIndex, text[cursor].isASCII, text[cursor].isNumber {
                    digits.append(text[cursor])
                    cursor = text.index(after: cursor)
                }
                if !digits.isEmpty, cursor < text.endIndex, text[cursor] == "]",
                   let id = Int(digits), let mapped = mapping[id], mapped != id {
                    result += "[\(mapped)]"
                    index = text.index(after: cursor)
                    continue
                }
            }
            result.append(text[index])
            index = text.index(after: index)
        }
        return result
    }
}
