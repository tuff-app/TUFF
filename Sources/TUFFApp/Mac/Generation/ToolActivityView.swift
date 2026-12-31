import AppKit
import TUFFAppCore
import TUFFMacPresentation
import SwiftUI

/// One tool call as the transcript shows it, live or after the fact.
struct ToolActivityEntry: Identifiable, Equatable {
    let id: String
    let name: String
    let detail: String
    let summary: String
    let resultText: String
    let state: AppToolActivity.State
    var subagentRounds: [AppToolRound]? = nil
    var subagentConversationID: UUID? = nil
    var referencedConversationIDs: [UUID] = []

    var title: String {
        let running = state == .running
        if name == AppToolCatalog.delegateTaskName || name == "subagent" {
            if state == .failed { return "Sub-agent failed" }
            if state == .refused { return "Sub-agent not run" }
            if state == .cancelled { return "Sub-agent stopped" }
            return running ? "Running sub-agent" : "Sub-agent finished"
        }
        if AppMCPConfigurationSnapshot.isMCPToolName(name) {
            if state == .failed { return "MCP tool failed" }
            if state == .refused { return "MCP tool not run" }
            if state == .cancelled { return "MCP tool stopped" }
            return running ? "Calling MCP tool" : "Called MCP tool"
        }
        if state == .failed || state == .refused || state == .cancelled {
            let action: String
            switch AppToolName(rawValue: name) {
            case .webSearch?: action = "Web search"
            case .readWebpage?: action = "Page read"
            case .searchFiles?: action = "File search"
            case .listFiles?: action = "File listing"
            case .readFile?: action = "File read"
            case .writeFile?: action = "File write"
            case .editFile?: action = "File edit"
            case .deleteFile?: action = "File delete"
            case .runCommand?: action = "Command"
            case .listChats?: action = "Chat listing"
            case .searchChats?: action = "Chat search"
            case .readChat?: action = "Chat read"
            case nil: action = "Tool call"
            }
            let suffix = state == .failed ? "failed" : (state == .refused ? "not run" : "stopped")
            return "\(action) \(suffix)"
        }
        switch AppToolName(rawValue: name) {
        case .webSearch?: return running ? "Searching the web" : "Searched the web"
        case .readWebpage?: return running ? "Reading a web page" : "Read a web page"
        case .searchFiles?: return running ? "Searching your files" : "Searched your files"
        case .listFiles?: return running ? "Listing files" : "Listed files"
        case .readFile?: return running ? "Reading a file" : "Read a file"
        case .writeFile?: return running ? "Writing a file" : "Wrote a file"
        case .editFile?: return running ? "Editing a file" : "Edited a file"
        case .deleteFile?: return running ? "Deleting a file" : "Deleted a file"
        case .runCommand?: return running ? "Running a command" : "Ran a command"
        case .listChats?: return running ? "Listing other chats" : "Listed other chats"
        case .searchChats?: return running ? "Searching other chats" : "Searched other chats"
        case .readChat?: return running ? "Reading another chat" : "Read another chat"
        case nil: return running ? "Using a tool" : (name.isEmpty ? "Retried a tool call" : "Tool call")
        }
    }

    var symbol: String {
        switch state {
        case .running: "ellipsis"
        case .succeeded: "checkmark.circle"
        case .failed: "exclamationmark.triangle.fill"
        case .refused: "nosign"
        case .cancelled: "stop.circle"
        }
    }

    static func entries(from activities: [AppToolActivity]) -> [ToolActivityEntry] {
        activities.map {
            ToolActivityEntry(id: $0.id, name: $0.name, detail: $0.detail,
                              summary: $0.summary, resultText: $0.resultText, state: $0.state,
                              subagentConversationID: $0.subagentConversationID,
                              referencedConversationIDs: $0.referencedConversationIDs)
        }
    }

    static func entries(from rounds: [AppToolRound]) -> [ToolActivityEntry] {
        rounds.flatMap(entries(from:))
    }

    /// A finished round's calls with their results. Ids are the call ids.
    static func entries(from round: AppToolRound) -> [ToolActivityEntry] {
        zip(round.calls, round.results).map { call, result in
            let state: AppToolActivity.State = switch result.status {
            case .succeeded: .succeeded
            case .failed: .failed
            case .refused: .refused
            case .cancelled: .cancelled
            }
            return ToolActivityEntry(
                id: call.id, name: call.name,
                detail: AppToolAnswerSession.detail(for: call), summary: result.summary,
                resultText: result.modelText, state: state,
                subagentRounds: result.subagentRounds,
                subagentConversationID: result.subagentConversationID,
                referencedConversationIDs: result.referencedConversationIDs ?? [])
        }
    }

    /// The newest running call, or a summary of what ran.
    static func headline(_ entries: [ToolActivityEntry]) -> String {
        if let running = entries.last(where: { $0.state == .running }) {
            return running.detail.isEmpty ? running.title + "…"
                : "\(running.title): \(running.detail)"
        }
        let kinds = Set(entries.compactMap { AppToolName(rawValue: $0.name) })
        let usedWeb = kinds.contains(.webSearch) || kinds.contains(.readWebpage)
        let usedFiles = kinds.contains(.searchFiles)
        let usedWorkspace = kinds.contains(.listFiles) || kinds.contains(.readFile)
            || kinds.contains(.writeFile) || kinds.contains(.editFile) || kinds.contains(.deleteFile)
        let usedCommand = kinds.contains(.runCommand)
        let usedSubagent = entries.contains { $0.name == AppToolCatalog.delegateTaskName || $0.name == "subagent" }
        let usedMCP = entries.contains { AppMCPConfigurationSnapshot.isMCPToolName($0.name) }
        let usedChats = kinds.contains(.listChats) || kinds.contains(.searchChats) || kinds.contains(.readChat)
        let done: String
        if usedSubagent && entries.count == 1 { done = "Ran a sub-agent" }
        else if usedSubagent { done = "Used sub-agents and tools" }
        else if usedMCP && entries.count == 1 { done = "Called an MCP tool" }
        else if usedMCP { done = "Used MCP and tools" }
        else if usedChats && !usedWorkspace && !usedCommand && !usedWeb && !usedFiles { done = "Referenced other chats" }
        else if entries.count > 1 && (usedWorkspace || usedCommand) {
            if usedWeb || usedFiles { done = "Used search and workspace tools" }
            else if usedWorkspace && usedCommand { done = "Worked with files and ran commands" }
            else if usedCommand { done = "Ran commands" }
            else { done = "Worked with files" }
        } else { switch (usedWeb, usedFiles) {
        case (true, true): done = "Searched the web and your files"
        case (true, false): done = kinds.contains(.webSearch) ? "Searched the web" : "Read a web page"
        case (false, true): done = "Searched your files"
        case (false, false): done = entries.last?.title ?? "Used tools"
        } }
        if entries.contains(where: { $0.state == .failed }) { return done + ", with errors" }
        return done
    }

    static func symbol(_ entries: [ToolActivityEntry]) -> String {
        entries.contains { $0.state == .failed } ? "exclamationmark.triangle.fill"
            : entries.contains { $0.name == AppToolCatalog.delegateTaskName || $0.name == "subagent" } ? "point.3.connected.trianglepath.dotted"
            : entries.contains { AppMCPConfigurationSnapshot.isMCPToolName($0.name) } ? "hammer.circle"
            : entries.contains { [AppToolName.listChats.rawValue, AppToolName.searchChats.rawValue, AppToolName.readChat.rawValue].contains($0.name) } ? "bubble.left.and.bubble.right"
            : entries.contains { $0.name == AppToolName.runCommand.rawValue } ? "terminal"
            : entries.contains { [AppToolName.listFiles.rawValue, AppToolName.readFile.rawValue,
                                   AppToolName.writeFile.rawValue, AppToolName.editFile.rawValue,
                                   AppToolName.deleteFile.rawValue].contains($0.name) } ? "folder"
            : entries.contains { $0.name == AppToolName.searchFiles.rawValue }
                && !entries.contains { $0.name == AppToolName.webSearch.rawValue }
                ? "doc.text.magnifyingglass" : "globe"
    }
}

/// Reasoning and tool calls that came back to back, as one small box folded
/// to a line until opened. Opened, it lists each step in order: the reasoning
/// as written, each call with its query and outcome, then any numbered
/// sources the answer can cite.
struct ActivityBlockView: View {
    let steps: [TranscriptStep]
    let sources: [AppSource]
    /// The model is still working in this box.
    let isRunning: Bool
    @State private var isExpanded: Bool
    @Environment(\.openConversationAction) private var openConversation
    @Environment(\.conversationStore) private var conversationStore

    init(steps: [TranscriptStep], sources: [AppSource] = [], isRunning: Bool,
         initiallyExpanded: Bool = false) {
        self.steps = steps
        self.sources = sources
        self.isRunning = isRunning
        _isExpanded = State(initialValue: initiallyExpanded)
    }

    private var tools: [ToolActivityEntry] {
        steps.compactMap { if case .tool(let entry) = $0 { entry } else { nil } }
    }

    private var hasThinking: Bool {
        steps.contains { if case .thinking = $0 { true } else { false } }
    }

    /// What the box says while folded.
    var headline: String {
        let tools = tools
        if isRunning {
            if tools.contains(where: { $0.state == .running }) { return ToolActivityEntry.headline(tools) }
            if case .thinking? = steps.last { return "Thinking…" }
            if !tools.isEmpty { return "Reading results…" }
        }
        if tools.isEmpty { return "Thought" }
        let used = ToolActivityEntry.headline(tools)
        guard hasThinking else { return used }
        return "Thought and " + used.prefix(1).lowercased() + used.dropFirst()
    }

    private var symbol: String {
        tools.isEmpty ? "brain" : ToolActivityEntry.symbol(tools)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            if isExpanded {
                content
                    .padding(.horizontal, 8)
                    .padding(.bottom, 8)
                    .transition(.opacity)
            }
        }
        .frame(maxWidth: isExpanded ? .infinity : nil, alignment: .leading)
        .tuffPanel(radius: 8)
        .animation(TUFFMotion.standard, value: isExpanded)
    }

    private var header: some View {
        Button {
            isExpanded.toggle()
        } label: {
            HStack(spacing: 5) {
                Group {
                    if isRunning {
                        ProgressView().controlSize(.mini)
                    } else {
                        Image(systemName: symbol)
                    }
                }
                .frame(width: 12)
                .transition(.opacity)
                Text(headline)
                    .lineLimit(1)
                    .contentTransition(.opacity)
                if !sources.isEmpty {
                    Text("· \(sources.count) source\(sources.count == 1 ? "" : "s")")
                        .foregroundStyle(TUFFDesign.tertiaryTextColor)
                        .contentTransition(.numericText())
                }
                Image(systemName: "chevron.right")
                    .imageScale(.small)
                    .rotationEffect(.degrees(isExpanded ? 90 : 0))
                    .foregroundStyle(TUFFDesign.tertiaryTextColor)
            }
            .appFont(.caption.weight(.medium))
            .foregroundStyle(TUFFDesign.secondaryTextColor)
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .contentShape(Rectangle())
            .tuffRevealsFocus()
            // One call gives way to the next, and to the summary, without
            // the line jumping.
            .animation(TUFFMotion.standard, value: headline)
            .animation(TUFFMotion.standard, value: isRunning)
        }
        .buttonStyle(.plain)
        // On the header, not the box: a label on the whole box also lands on
        // the selectable reasoning text, which replaced what VoiceOver read
        // and crashed TUFF when a client asked that text for its description.
        .accessibilityLabel(headline)
        .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")
        .accessibilityHint("Shows or hides the reasoning and tool calls for this part of the answer")
    }

    private var content: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(steps) { step in
                switch step {
                case .thinking(_, let text):
                    Text(text)
                        .appFont(.caption)
                        .foregroundStyle(TUFFDesign.secondaryTextColor)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                case .tool(let entry):
                    entryRow(entry)
                }
            }
            if !sources.isEmpty {
                Divider()
                ForEach(sources) { source in
                    SourceRow(source: source)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .animation(TUFFMotion.standard, value: steps.map(\.id))
    }

    private func title(of id: UUID) -> String? {
        conversationStore?.conversations.first { $0.id == id }?.title
    }

    private func entryRow(_ entry: ToolActivityEntry) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: entry.symbol)
                .foregroundStyle(entry.state == .failed ? AnyShapeStyle(TUFFMacTheme.accentTextColor)
                                 : AnyShapeStyle(TUFFDesign.secondaryTextColor))
                .frame(width: 14)
            VStack(alignment: .leading, spacing: 2) {
                Text(entry.detail.isEmpty ? entry.title : "\(entry.title): \(entry.detail)")
                    .foregroundStyle(.primary)
                    .lineLimit(2)
                if !entry.summary.isEmpty && entry.summary != "Completed" {
                    Text(entry.summary)
                        .foregroundStyle(TUFFDesign.secondaryTextColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let childID = entry.subagentConversationID, let openConversation,
                   entry.name == AppToolCatalog.delegateTaskName || entry.name == "subagent" {
                    Button {
                        openConversation(childID)
                    } label: {
                        Label("Open sub-agent chat", systemImage: "arrow.up.right.square")
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(TUFFMacTheme.accentTextColor)
                    .padding(.top, 2)
                }
                if !entry.referencedConversationIDs.isEmpty, let openConversation {
                    HStack(spacing: 6) {
                        ForEach(entry.referencedConversationIDs.prefix(4), id: \.self) { refID in
                            Button {
                                openConversation(refID)
                            } label: {
                                Label(title(of: refID) ?? "Open chat", systemImage: "bubble.left")
                                    .lineLimit(1)
                                    .truncationMode(.tail)
                            }
                            .accessibilityLabel("Open chat \(title(of: refID) ?? "")")
                            .buttonStyle(.plain)
                            .foregroundStyle(TUFFMacTheme.accentTextColor)
                        }
                    }
                    .padding(.top, 2)
                }
                if !entry.resultText.isEmpty {
                    ToolResultDisclosure(text: entry.resultText)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .appFont(.caption)
        .textSelection(.enabled)
    }
}

/// Each call owns its own disclosure so output is available without dumping
/// every result into the transcript by default.
private struct ToolResultDisclosure: View {
    let text: String
    @State private var expanded = false
    var body: some View {
        DisclosureGroup("Result", isExpanded: $expanded) {
            Text(text)
                .appFont(.caption.monospaced())
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// A numbered source: the title opens it; the excerpt is what the answer
/// was given.
struct SourceRow: View {
    let source: AppSource
    @State private var showsExcerpt = false

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text("[\(source.id)]")
                    .appFont(.caption.monospacedDigit())
                    .foregroundStyle(TUFFDesign.secondaryTextColor)
                Button {
                    if let url = source.openURL {
                        if url.isFileURL {
                            NSWorkspace.shared.activateFileViewerSelecting([url])
                        } else {
                            NSWorkspace.shared.open(url)
                        }
                    }
                } label: {
                    Text(source.title)
                        .lineLimit(1)
                        .foregroundStyle(TUFFMacTheme.accentTextColor)
                }
                .buttonStyle(.plain)
                .disabled(source.openURL == nil)
                .help(source.openURL.map { $0.isFileURL ? $0.path : $0.absoluteString } ?? "")
                Text(location)
                    .foregroundStyle(TUFFDesign.tertiaryTextColor)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 0)
                if !source.excerpt.isEmpty {
                    Button(showsExcerpt ? "Hide excerpt" : "Excerpt") { showsExcerpt.toggle() }
                        .buttonStyle(.plain)
                        .foregroundStyle(TUFFDesign.secondaryTextColor)
                }
            }
            if showsExcerpt {
                Text(source.excerpt)
                    .foregroundStyle(TUFFDesign.secondaryTextColor)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.leading, 26)
            }
        }
        .appFont(.caption)
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Source \(source.id), \(source.title), \(location)")
    }

    private var location: String {
        switch source.kind {
        case .web:
            return source.url.flatMap(URL.init(string:))?.host ?? source.origin
        case .file:
            return [source.location, source.filePath.map { AppFileNameText.safe(($0 as NSString).abbreviatingWithTildeInPath) }]
                .compactMap { $0 }.joined(separator: " · ")
        }
    }
}
