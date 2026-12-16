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
    }

    static func run(_ task: String, runner: AppAnswerRunner, parent: AppGenerationRequest,
                    capabilities: AppChatCapabilities, context: AppSubagentContext) async throws -> String {
        var request = parent
        request.prompt = task
        let parentSystemPrompt = parent.systemPrompt
            .replacingOccurrences(
                of: " delegate_task runs a sub-agent with the same open tools and a fresh context; only its final report comes back.",
                with: "")
        request.systemPrompt = [parentSystemPrompt, instructions].filter { !$0.isEmpty }
            .joined(separator: "\n\n")
        request.assistantPrefix = ""
        request.history = []
        request.imageAttachments = []
        request.currentRounds = []
        request.tools = AppToolCatalog.definitions(for: capabilities)
        request.conversationKey = nil
        request.preservesFullHistory = false
        let cancellation = AppAnswerCancellation()
        let collector = Collector()
        await withTaskCancellationHandler {
            await runner.run(request, capabilities: capabilities, firstSourceID: 1,
                             userText: context.userText,
                             hasLocalContext: context.hasLocalContext,
                             localTexts: context.localTexts,
                             readableURLs: context.readableURLs,
                             takeUserQueryCandidate: context.takeUserQueryCandidate,
                             cancellation: cancellation) { event in
                collector.lock.withLock {
                    switch event {
                    case .generationStarted: collector.text = ""
                    case .inference(.token(let token)): collector.text += token.textDelta
                    case .finished(let diagnostics):
                        collector.terminal = event
                        context.recordToolSeconds(diagnostics.toolSeconds ?? 0)
                    case .failed, .cancelled: collector.terminal = event
                    default: break
                    }
                }
            }
        } onCancel: {
            cancellation.cancel()
        }
        let (text, terminal) = collector.lock.withLock { (collector.text, collector.terminal) }
        switch terminal {
        case .finished?:
            let report = text.trimmingCharacters(in: .whitespacesAndNewlines)
            return report.isEmpty ? "The sub-agent finished without a report." : report
        case .failed(let error, _)?:
            throw AppToolValidationError("The sub-agent failed: \(error)")
        default:
            throw CancellationError()
        }
    }
}
