import Foundation

/// Live lifecycle hooks allowing a sub-agent run to be persisted and shown
/// as a nested child chat under its parent in the sidebar, and opened/prompted
/// directly by the user.
public struct AppSubagentPersistenceHooks: Sendable {
    public var onStart: @Sendable (_ task: String, _ hasLocalContext: Bool, _ hasWebContent: Bool) async -> UUID?
    public var onUpdate: @Sendable (_ childID: UUID, _ status: AppSubagentStatus, _ text: String, _ thinking: String, _ rounds: [AppToolRound], _ sources: [AppSource]) async -> Void
    public var onFinish: @Sendable (_ childID: UUID, _ status: AppSubagentStatus, _ report: String, _ thinking: String, _ rounds: [AppToolRound], _ sources: [AppSource]) async -> Void

    public init(
        onStart: @escaping @Sendable (_ task: String, _ hasLocalContext: Bool, _ hasWebContent: Bool) async -> UUID?,
        onUpdate: @escaping @Sendable (_ childID: UUID, _ status: AppSubagentStatus, _ text: String, _ thinking: String, _ rounds: [AppToolRound], _ sources: [AppSource]) async -> Void,
        onFinish: @escaping @Sendable (_ childID: UUID, _ status: AppSubagentStatus, _ report: String, _ thinking: String, _ rounds: [AppToolRound], _ sources: [AppSource]) async -> Void
    ) {
        self.onStart = onStart
        self.onUpdate = onUpdate
        self.onFinish = onFinish
    }
}

public enum AppSubagent {
    public static let instructions = "You are a sub-agent. Another assistant handed you the task below; it sees only your final reply. Do the task with your tools, then reply with a short report of what you did and found, including any failures."

    public static func attach(to runner: AppAnswerRunner, request: AppGenerationRequest,
                              capabilities: AppChatCapabilities,
                              persistence: AppSubagentPersistenceHooks? = nil) -> AppAnswerRunner {
        var withoutSubagent = capabilities
        withoutSubagent.subagent = false
        let childCapabilities = withoutSubagent
        let child = runner
        var toolbox = runner.toolbox
        toolbox.subagent = { task, context in
            try await run(task, runner: child, parent: request, capabilities: childCapabilities,
                          context: context, persistence: persistence)
        }
        return AppAnswerRunner(client: runner.client, toolbox: toolbox, limits: runner.limits)
    }

    private final class Collector: @unchecked Sendable {
        let lock = NSLock()
        var text = ""
        var thinking = ""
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
        func newToolSeconds(_ total: Double) -> Double {
            lock.withLock {
                let delta = max(0, total - childToolSeconds)
                childToolSeconds = max(childToolSeconds, total)
                return delta
            }
        }

        func addGeneration(_ diagnostics: AppDiagnostics) -> (generation: Double, tool: Double) {
            let generation = (diagnostics.prefillSeconds ?? 0)
                + (diagnostics.timeToFirstTokenSeconds ?? 0)
                + diagnostics.decodeSeconds
            let tool = newToolSeconds(diagnostics.toolSeconds ?? 0)
            return (generation, tool)
        }
    }

    static func run(_ task: String, runner: AppAnswerRunner, parent: AppGenerationRequest,
                    capabilities: AppChatCapabilities, context: AppSubagentContext,
                    persistence: AppSubagentPersistenceHooks? = nil) async throws -> String {
        let childID = await persistence?.onStart(task, context.hasLocalContext, context.hasWebContent)
        if let childID { context.recordConversationID(childID) }

        var request = parent
        request.prompt = task
        let base = parent.baseSystemPrompt.isEmpty ? parent.systemPrompt : parent.baseSystemPrompt
        let childInstructions = AppToolCatalog.systemInstructions(
            for: capabilities, currentDate: toolDate())
        request.systemPrompt = [base, childInstructions, instructions]
            .filter { !$0.isEmpty }.joined(separator: "\n\n")
        request.baseSystemPrompt = base
        request.assistantPrefix = ""
        request.history = []
        request.imageAttachments = []
        request.currentRounds = []
        request.tools = AppToolCatalog.definitions(for: capabilities, mcpTools: runner.toolbox.mcpTools)
        request.conversationKey = childID?.uuidString
        request.preservesFullHistory = false
        let cancellation = AppAnswerCancellation()
        let collector = Collector()
        let prefix = context.activityPrefix

        let thinkingActivity: @Sendable (Int, AppToolActivity.State, String) -> AppToolActivity = {
            round, state, summary in
            AppToolActivity(id: "\(prefix)-thinking-\(round)",
                            name: "subagent", title: "Sub-agent thinking",
                            detail: "Working on the delegated task.",
                            state: state, summary: summary,
                            subagentConversationID: childID)
        }

        await withTaskCancellationHandler {
            await runner.run(request, capabilities: capabilities, firstSourceID: 1,
                             userText: context.userText,
                             hasLocalContext: context.hasLocalContext,
                             hasWebContent: context.hasWebContent,
                             localTexts: context.localTexts,
                             readableURLs: context.readableURLs,
                             takeUserQueryCandidate: context.takeUserQueryCandidate,
                             markParentLocalContext: context.markLocalContext,
                             markParentWebContent: context.markWebContent,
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
                    if let childID {
                        let snap = collector.lock.withLock { (collector.text, collector.thinking, collector.rounds, collector.sources) }
                        await persistence?.onUpdate(childID, .running, snap.0, snap.1, snap.2, snap.3)
                    }
                case .toolActivity(let activity):
                    await context.onActivity(AppToolActivity(
                        id: "\(prefix)-\(activity.id)", name: activity.name,
                        title: "Sub-agent: \(activity.title)", detail: activity.detail,
                        state: activity.state, summary: activity.summary,
                        resultText: activity.resultText,
                        subagentConversationID: childID,
                        referencedConversationIDs: activity.referencedConversationIDs))
                case .toolRoundFinished(let round, let sources):
                    collector.addSources(sources)
                    let snap = collector.lock.withLock { () -> (String, String, [AppToolRound], [AppSource]) in
                        collector.rounds.append(round)
                        return (collector.text, collector.thinking, collector.rounds, collector.sources)
                    }
                    if let childID {
                        await persistence?.onUpdate(childID, .running, snap.0, snap.1, snap.2, snap.3)
                    }
                case .inference(.token(let token)):
                    let snap = collector.lock.withLock { () -> (String, String, [AppToolRound], [AppSource]) in
                        collector.text += token.textDelta
                        return (collector.text, collector.thinking, collector.rounds, collector.sources)
                    }
                    if let childID, snap.0.count % 24 == 0 {
                        await persistence?.onUpdate(childID, .running, snap.0, snap.1, snap.2, snap.3)
                    }
                case .inference(.thinking(let token)):
                    collector.lock.withLock { collector.thinking += token.textDelta }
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
        let (text, thinking, terminal, childSources, rounds) = collector.lock.withLock {
            (collector.text, collector.thinking, collector.terminal, collector.sources, collector.rounds)
        }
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
            if let childID {
                await persistence?.onFinish(childID, .finished, report, thinking, rounds, childSources)
            }
            let mapping = context.absorbSources(childSources)
            return rewriteCitations(in: report, mapping: mapping)
        case .failed(let error, _)?:
            let detail = "The sub-agent failed: \(error)"
            if let childID {
                await persistence?.onFinish(childID, .failed, text.isEmpty ? detail : text, thinking, rounds, childSources)
            }
            throw AppToolValidationError(detail)
        default:
            if let childID {
                await persistence?.onFinish(childID, .cancelled, text, thinking, rounds, childSources)
            }
            throw CancellationError()
        }
    }

    static func toolDate(_ date: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "MMMM d, yyyy"
        return formatter.string(from: date)
    }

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
