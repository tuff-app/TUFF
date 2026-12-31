import TUFFAppCore
import TUFFMacPresentation
import SwiftUI

struct RunnerDiagnosticsSection: View {
    let diagnostics: AppDiagnostics?

    var body: some View {
        Section("Last run") {
            if let diagnostics {
                groupLabel("Result")
                DiagnosticRow("Settings", diagnostics.runtimeOptions.resultSummary, multiline: true)
                DiagnosticRow("Prompt tokens", diagnostics.promptTokenCount.map(String.init) ?? "unknown")
                if let cached = diagnostics.cachedPromptTokens {
                    DiagnosticRow(
                        "Reused tokens",
                        cached > 0
                            ? "\(cached) from the \(diagnostics.conversationCacheSource ?? "cached") state"
                            : "none",
                        help: "Prompt tokens continued from a conversation state kept in memory instead of being processed again.")
                }
                if let retained = diagnostics.retainedConversations, retained > 0 {
                    DiagnosticRow("Kept conversations",
                                  "\(retained), \(MetricFormat.memory(diagnostics.retainedConversationBytes.map(UInt64.init)))")
                }
                if diagnostics.toolRounds > 0 {
                    DiagnosticRow("Tool rounds",
                                  "\(diagnostics.toolRounds), \(MetricFormat.seconds(diagnostics.toolSeconds))")
                }
                if let subagent = diagnostics.subagentSeconds, subagent > 0 {
                    DiagnosticRow("Sub-agent generation", MetricFormat.seconds(subagent))
                }
                DiagnosticRow("Output tokens", "\(diagnostics.generatedTokens)")
                if let drafted = diagnostics.draftedTokens, let accepted = diagnostics.acceptedDraftTokens {
                    DiagnosticRow(
                        "Faster replies",
                        diagnostics.speculationPaused == true && drafted == 0
                            ? "paused, not faster here"
                            : "\(accepted) of \(drafted) predicted tokens kept"
                                + (diagnostics.speculationPaused == true ? ", then paused" : ""),
                        help: "Multi-token prediction guesses upcoming tokens and checks them all at once. Kept tokens arrive without a step of their own; the output is the same either way.")
                }
                DiagnosticRow("Stop", diagnostics.stopReason.rawValue)

                groupLabel("Performance")
                DiagnosticRow("Prompt prefill", MetricFormat.seconds(diagnostics.prefillSeconds))
                if let prefillRate = diagnostics.prefillTokensPerSecond {
                    DiagnosticRow(
                        "Prefill rate",
                        "\(MetricFormat.rate(prefillRate)) tok/s",
                        help: "Uncached prompt tokens divided by prefill time. Compare runs with similar prompt lengths and settings; short prompts include proportionally more fixed overhead.")
                }
                DiagnosticRow("First token wait", MetricFormat.seconds(diagnostics.timeToFirstTokenSeconds))
                DiagnosticRow("Request TTFT", MetricFormat.seconds(diagnostics.requestStartTimeToFirstTokenSeconds))
                DiagnosticRow("Decode duration", MetricFormat.seconds(diagnostics.decodeSeconds))
                DiagnosticRow("Decode rate", "\(MetricFormat.rate(diagnostics.tokensPerSecond)) tok/s")
                DiagnosticRow("Peak charged",
                              MetricFormat.memory(diagnostics.peakMemoryBytes),
                              help: MemoryFootprintExplanation.exclusionNote)
                if let mapped = diagnostics.visionTowerMappedBytes, mapped > 0 {
                    // Page cache, not process memory: holding all of it moves
                    // the figures above by about 5 MB.
                    DiagnosticRow("Image tower mapped", MetricFormat.memory(mapped))
                }
                DiagnosticRow("I/O / token",
                              MetricFormat.milliseconds(diagnostics.runner?.ioMillisecondsPerToken))

                if hasIssues(diagnostics) {
                    groupLabel("Issues")
                    issueRows(diagnostics)
                }

                if let prefill = diagnostics.prefill {
                    DisclosureGroup("Prefill details") {
                        VStack(spacing: 8) {
                            DiagnosticRow("Mode", "\(prefill.requestedMode.rawValue) -> \(prefill.executedMode.rawValue)")
                            DiagnosticRow("KV storage", prefill.kvStorageMode?.rawValue ?? "unknown")
                            DiagnosticRow("Completeness", prefill.chunkCompleteness.rawValue)
                            if let reason = prefill.unsupportedReason, !reason.isEmpty {
                                DiagnosticRow("Unsupported reason", reason, multiline: true)
                            }
                        }
                        .frame(maxWidth: .infinity)
                    }
                }
                if let runner = diagnostics.runner {
                    DisclosureGroup("Decode runner") {
                        AdvancedRunnerDiagnosticsView(runner: runner)
                    }
                }
            } else {
                Text("No runs yet")
                    .appFont(.caption)
                    .foregroundStyle(TUFFDesign.tertiaryTextColor)
            }
        }
    }

    @ViewBuilder
    private func issueRows(_ diagnostics: AppDiagnostics) -> some View {
        if let prefill = diagnostics.prefill {
            if prefill.requestedMode.rawValue != prefill.executedMode.rawValue {
                DiagnosticRow("Prefill mode",
                              "\(prefill.requestedMode.rawValue) -> \(prefill.executedMode.rawValue)")
            }
            if prefill.chunkCompleteness != .complete {
                DiagnosticRow("Prefill status", prefill.chunkCompleteness.rawValue)
            }
            if let reason = prefill.unsupportedReason, !reason.isEmpty {
                DiagnosticRow("Unsupported reason", reason, multiline: true)
            }
        }
        if let failures = diagnostics.runner?.rdadviseFailures, failures > 0 {
            DiagnosticRow("RDADVISE failures", "\(failures)")
        }
    }

    private func hasIssues(_ diagnostics: AppDiagnostics) -> Bool {
        let prefillHasIssue = diagnostics.prefill.map {
            $0.requestedMode.rawValue != $0.executedMode.rawValue
                || $0.chunkCompleteness != .complete
                || !($0.unsupportedReason?.isEmpty ?? true)
        } ?? false
        return prefillHasIssue || (diagnostics.runner?.rdadviseFailures ?? 0) > 0
    }

    private func groupLabel(_ title: String) -> some View {
        Text(title)
            .appFont(.caption)
            .textCase(.uppercase)
            .foregroundStyle(TUFFDesign.tertiaryTextColor)
            .accessibilityHeading(.h3)
    }
}

private struct AdvancedRunnerDiagnosticsView: View {
    let runner: AppRunnerDiagnostics

    var body: some View {
        VStack(spacing: 8) {
            DiagnosticRow("cb1 / token", MetricFormat.milliseconds(runner.cb1MillisecondsPerToken))
            DiagnosticRow("cb2 / token", MetricFormat.milliseconds(runner.cb2MillisecondsPerToken))
            DiagnosticRow("Head / token", MetricFormat.milliseconds(runner.headMillisecondsPerToken))
            if hasRDAdviceActivity {
                DiagnosticRow("RDADVISE / token",
                              MetricFormat.milliseconds(runner.rdadviseMillisecondsPerToken))
                DiagnosticRow("RDADVISE calls", MetricFormat.perToken(runner.rdadviseCallsPerToken))
                DiagnosticRow("RDADVISE data",
                              MetricFormat.megabytesPerToken(runner.rdadviseMegabytesPerToken))
                DiagnosticRow("RDADVISE skipped", MetricFormat.perToken(runner.rdadviseSkippedPerToken))
            }
        }
        .frame(maxWidth: .infinity)
    }

    private var hasRDAdviceActivity: Bool {
        runner.rdadviseMillisecondsPerToken > 0
            || runner.rdadviseCallsPerToken > 0
            || runner.rdadviseMegabytesPerToken > 0
            || runner.rdadviseSkippedPerToken > 0
    }
}

private struct DiagnosticRow: View {
    let label: String
    let value: String
    let multiline: Bool
    let help: String?

    init(_ label: String,
         _ value: String,
         multiline: Bool = false,
         help: String? = nil) {
        self.label = label
        self.value = value
        self.multiline = multiline
        self.help = help
    }

    var body: some View {
        LabeledContent {
            Text(value)
                .appFont(.caption)
                .monospacedDigit()
                .foregroundStyle(TUFFDesign.secondaryTextColor)
                .textSelection(.enabled)
                .multilineTextAlignment(.trailing)
                .lineLimit(multiline ? nil : 2)
                .fixedSize(horizontal: false, vertical: true)
        } label: {
            HStack(spacing: 4) {
                Text(label)
                if let help {
                    InfoPopoverButton(subject: label, text: help)
                }
            }
        }
    }
}
