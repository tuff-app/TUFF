import AppKit
import TUFFAppCore
import TUFFMacPresentation
import SwiftUI

/// The composer's Web switch and file access controls.
struct ToolToggleControls: View {
    @Bindable var model: AppModel
    @State private var showingFolders = false
    @State private var confirmingWholeMac = false
    @State private var showingToolsPopover = false
    @State private var isWorkspaceHovered = false
    @State private var isToolsHovered = false

    private var isWebPaused: Bool { model.webSearchEnabled && model.isWebSearchPaused && model.toolSupport.allowsTools }

    private var activeSecondaryToolCount: Int {
        var count = 0
        if webOn { count += 1 }
        if mcpOn { count += 1 }
        if subagentOn { count += 1 }
        if crossChatOn { count += 1 }
        return count
    }

    var body: some View {
        HStack(spacing: 6) {
            Button {
                showingFolders.toggle()
            } label: {
                if filesOn, let workspaceName {
                    ViewThatFits(in: .horizontal) {
                        workspaceCapsule(workspaceName)
                        ComposerIcon(systemImage: wholeMac ? "desktopcomputer" : "folder", isOn: true)
                    }
                } else {
                    ComposerIcon(systemImage: "folder", isOn: filesOn)
                }
            }
            .buttonStyle(.plain)
            .help(filesHelp)
            .accessibilityLabel("Files")
            .accessibilityValue(filesHelp)
            .popover(isPresented: $showingFolders, arrowEdge: .bottom) {
                FolderAccessPanel(model: model, confirmingWholeMac: Binding(
                    get: { confirmingWholeMac },
                    set: { asking in
                        // Asked over the window, like every other question,
                        // so the popover steps aside until it is answered.
                        if asking { showingFolders = false }
                        confirmingWholeMac = asking
                    }))
                    .labeledContentStyle(PopoverRowStyle())
                    .toggleStyle(TUFFRowToggleStyle())
                    .frame(width: 360)
                    .padding(16)
            }
            .confirmsWholeMacAccess(model, isPresented: $confirmingWholeMac)
            .onChange(of: confirmingWholeMac) { _, asking in
                if !asking { showingFolders = true }
            }

            Button {
                showingToolsPopover.toggle()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "slider.horizontal.3")
                        .appFont(.callout.weight(.medium))
                        .foregroundStyle(activeSecondaryToolCount > 0 ? TUFFMacTheme.accentTextColor : TUFFDesign.secondaryTextColor)
                    if activeSecondaryToolCount > 0 {
                        Text("\(activeSecondaryToolCount)")
                            .appFont(.caption2.monospacedDigit().weight(.semibold))
                            .foregroundStyle(TUFFMacTheme.accentTextColor)
                    }
                    if isWebPaused {
                        Circle()
                            .fill(TUFFMacTheme.accentTextColor)
                            .frame(width: 5, height: 5)
                    }
                }
                .padding(.horizontal, (activeSecondaryToolCount > 0 || isWebPaused) ? 10 : 8)
                .frame(height: 32)
                .fixedSize(horizontal: true, vertical: false)
                .tuffGlass(Capsule(),
                           tint: activeSecondaryToolCount > 0 ? TUFFMacTheme.accentColor.opacity(0.16) : .clear,
                           highlighted: showingToolsPopover || isToolsHovered)
                .contentShape(Capsule())
                .onHover { isToolsHovered = $0 }
                .animation(TUFFMotion.hover, value: isToolsHovered)
            }
            .buttonStyle(.plain)
            .help(toolsSummaryHelp)
            .accessibilityLabel("Tools")
            .accessibilityValue(activeSecondaryToolCount > 0 ? "\(activeSecondaryToolCount) active" : "All off")
            .popover(isPresented: $showingToolsPopover, arrowEdge: .bottom) {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Tools")
                        .appFont(.headline)
                        .accessibilityAddTraits(.isHeader)
                    Toggle(isOn: $model.webSearchEnabled) {
                        VStack(alignment: .leading, spacing: 2) {
                            Label("Web search", systemImage: "globe")
                                .appFont(.callout.weight(.medium))
                            Text(model.isWebSearchPaused && model.webSearchEnabled
                                 ? "Paused while offline"
                                 : model.searchProvider.shortPrivacyNote)
                                .appFont(.caption2)
                                .foregroundStyle(TUFFDesign.secondaryTextColor)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .toggleStyle(TUFFRowToggleStyle())

                    if !model.mcpSnapshot.servers.isEmpty || model.mcpEnabled {
                        Toggle(isOn: $model.mcpEnabled) {
                            VStack(alignment: .leading, spacing: 2) {
                                Label("MCP tools", systemImage: "hammer")
                                    .appFont(.callout.weight(.medium))
                                Text("\(model.mcpSnapshot.enabledToolCount) enabled tool\(model.mcpSnapshot.enabledToolCount == 1 ? "" : "s") · asks before running")
                                    .appFont(.caption2)
                                    .foregroundStyle(TUFFDesign.secondaryTextColor)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .toggleStyle(TUFFRowToggleStyle())
                    }

                    Toggle(isOn: $model.subagentEnabled) {
                        VStack(alignment: .leading, spacing: 2) {
                            Label("Sub-agents", systemImage: "point.3.connected.trianglepath.dotted")
                                .appFont(.callout.weight(.medium))
                            Text("Spawn nested child chats for focused subtasks")
                                .appFont(.caption2)
                                .foregroundStyle(TUFFDesign.secondaryTextColor)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .toggleStyle(TUFFRowToggleStyle())

                    Toggle(isOn: $model.crossChatContextEnabled) {
                        VStack(alignment: .leading, spacing: 2) {
                            Label("Other chats", systemImage: "bubble.left.and.bubble.right")
                                .appFont(.callout.weight(.medium))
                            Text("List, search, and read your saved chats")
                                .appFont(.caption2)
                                .foregroundStyle(TUFFDesign.secondaryTextColor)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .toggleStyle(TUFFRowToggleStyle())
                }
                .frame(width: 280)
                .padding(16)
            }
        }
        .appFont(.callout)
        .disabled(!model.toolSupport.allowsTools || model.isRunning)
    }

    private var toolsSummaryHelp: String {
        if let note = unavailableNote { return note }
        var active: [String] = []
        if webOn { active.append("Web") }
        else if isWebPaused { active.append("Web (paused offline)") }
        if mcpOn { active.append("MCP") }
        if subagentOn { active.append("Sub-agents") }
        if crossChatOn { active.append("Other chats") }
        return active.isEmpty ? "Tools: all off" : "Active tools: " + active.joined(separator: ", ")
    }

    private func workspaceCapsule(_ name: String) -> some View {
        HStack(spacing: 7) {
            Image(systemName: wholeMac ? "desktopcomputer" : "folder")
                .appFont(.callout.weight(.medium))
                .foregroundStyle(TUFFMacTheme.accentTextColor)
                .accessibilityHidden(true)
            Text(name)
                .appFont(.caption.weight(.medium))
                .lineLimit(1)
                .truncationMode(.middle)
                .frame(maxWidth: 108)
            Image(systemName: "chevron.down")
                .appFont(.caption2.weight(.semibold))
                .foregroundStyle(TUFFDesign.secondaryTextColor)
                .accessibilityHidden(true)
        }
        .padding(.horizontal, 10)
        .frame(height: 32)
        .fixedSize(horizontal: true, vertical: false)
        .tuffGlass(Capsule(), tint: TUFFMacTheme.accentColor.opacity(0.16),
                   highlighted: showingFolders || isWorkspaceHovered)
        .contentShape(Capsule())
        .onHover { isWorkspaceHovered = $0 }
        .animation(TUFFMotion.hover, value: isWorkspaceHovered)
    }

    private var webOn: Bool { model.webSearchEnabled && !model.isWebSearchPaused && model.toolSupport.allowsTools }
    private var mcpOn: Bool { model.effectiveChatCapabilities.mcp }
    private var subagentOn: Bool { model.effectiveChatCapabilities.subagent }
    private var crossChatOn: Bool { model.effectiveChatCapabilities.crossChatContext }

    private var wholeMac: Bool { model.codingFolderID == AppModel.wholeMacWorkspaceID }
    private var filesOn: Bool { model.effectiveChatCapabilities.files }
    private var workspaceName: String? {
        wholeMac ? "Whole Mac" : model.selectedCodingFolder?.displayName
    }

    private var filesHelp: String {
        if let note = unavailableNote { return note }
        if !filesOn { return "File access off" }
        if wholeMac { return "Whole Mac file access" }
        if let folder = model.selectedCodingFolder { return "Workspace: \(folder.displayName)" }
        return "Searching \(model.toolStore.folders.count) selected folders"
    }

    private var unavailableNote: String? {
        if case .unavailable(let reason) = model.toolSupport { return reason }
        return nil
    }
}

/// The folders file search may read, their index state, and the controls to
/// add, remove or stop using them. Shared by the composer and Settings.
struct FolderAccessPanel: View {
    @Bindable var model: AppModel
    /// Set to ask; the view holding this panel shows the question.
    @Binding var confirmingWholeMac: Bool
    var showsToggle = true

    private var wholeMac: Bool { model.codingFolderID == AppModel.wholeMacWorkspaceID }
    private var workspaceSelection: Binding<String> {
        Binding(get: { model.codingFolderID }, set: { id in
            if id == AppModel.wholeMacWorkspaceID, !wholeMac {
                confirmingWholeMac = true
            } else {
                model.codingFolderID = id
                if !id.isEmpty { model.fileSearchEnabled = true }
            }
        })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if showsToggle {
                Toggle("File access", isOn: $model.fileSearchEnabled)
                    .toggleStyle(TUFFRowToggleStyle())
                    .disabled(model.toolStore.folders.isEmpty && !wholeMac)
            }
            GlassMenuPicker("Workspace", selection: workspaceSelection,
                            options: [""] + model.toolStore.folders.map(\.id.uuidString) + [AppModel.wholeMacWorkspaceID],
                            label: { id in
                if id == AppModel.wholeMacWorkspaceID { return "Whole Mac" }
                return model.toolStore.folders.first { $0.id.uuidString == id }?.displayName ?? "None"
            })
            if !model.codingFolderID.isEmpty {
                GlassMenuPicker("File edits", selection: $model.codingEditMode,
                                options: AppModel.CodingEditMode.allCases,
                                label: { mode in
                    switch mode {
                    case .readOnly: "Read Only"
                    case .review: "Review Changes"
                    case .immediate: "Apply Immediately"
                    }
                })
                .disabled(!model.fileSearchEnabled)
            }
            if wholeMac {
                Text("Search uses Spotlight. File access follows this Mac’s permissions.")
                    .appFont(.caption)
                    .foregroundStyle(TUFFDesign.secondaryTextColor)
                    .fixedSize(horizontal: false, vertical: true)
            } else if model.selectedCodingFolder != nil {
                Toggle("Run commands", isOn: $model.codingCommandEnabled)
                    .disabled(!model.fileSearchEnabled)
                if model.codingCommandEnabled && model.fileSearchEnabled {
                    Text("Sandboxed to this folder (30s limit). Writes follow your edit mode.")
                        .appFont(.caption)
                        .foregroundStyle(TUFFDesign.secondaryTextColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Toggle("Allow command network access", isOn: $model.codingNetworkEnabled)
                    .disabled(!model.fileSearchEnabled || !model.codingCommandEnabled)
            }
            if !model.toolStore.folders.isEmpty {
                Divider()
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(model.toolStore.folders) { folder in
                        folderRow(folder)
                    }
                }
            }
            HStack {
                Button("Add Folder…", action: addFolders)
                Spacer()
                if model.toolStore.isIndexing {
                    Button("Stop Indexing") { model.toolStore.cancelIndexing() }
                } else if !model.toolStore.folders.isEmpty {
                    Button("Update Index") { model.toolStore.reindex() }
                }
            }
            .buttonStyle(.tuffSecondary)
            .controlSize(.small)
            if let error = model.toolStore.lastError {
                Text(error)
                    .appFont(.caption)
                    .foregroundStyle(TUFFMacTheme.accentTextColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .disabled(model.isRunning)
        .help(model.isRunning ? "Folder and coding permissions can be changed after the current answer finishes." : "")
        // A folder added or removed: the rows and the options under them
        // ease in and out.
        .animation(TUFFMotion.standard, value: model.toolStore.folders.map(\.id))
        .animation(TUFFMotion.standard, value: model.toolStore.isIndexing)
        .animation(TUFFMotion.standard, value: model.toolStore.lastError)
    }

    private func folderRow(_ folder: AppSearchFolder) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: "folder")
                .foregroundStyle(TUFFDesign.secondaryTextColor)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(folder.displayName)
                    .lineLimit(1)
                Text(status(folder))
                    .appFont(.caption)
                    .foregroundStyle(TUFFDesign.secondaryTextColor)
                    .lineLimit(2)
            }
            .help((folder.path as NSString).abbreviatingWithTildeInPath)
            Spacer(minLength: 4)
            Button {
                model.toolStore.removeFolder(id: folder.id)
                if model.toolStore.folders.isEmpty && !wholeMac { model.fileSearchEnabled = false }
            } label: {
                Image(systemName: "xmark.circle.fill")
                    .symbolRenderingMode(.hierarchical)
            }
            .buttonStyle(.borderless)
            .help("Stop searching this folder and delete its index")
            .accessibilityLabel("Remove \(folder.displayName)")
        }
    }

    private func status(_ folder: AppSearchFolder) -> String {
        let indexing = model.toolStore.indexingFolderID == folder.id
        guard let status = model.toolStore.folderStatus[folder.id] else {
            return indexing ? "Indexing…" : "Not indexed yet"
        }
        if let error = status.lastError { return error }
        var parts: [String] = []
        if indexing, status.pendingFiles > 0 {
            parts.append("Indexing, \(status.pendingFiles) file\(status.pendingFiles == 1 ? "" : "s") left")
        }
        parts.append("\(status.indexedFiles) file\(status.indexedFiles == 1 ? "" : "s") indexed")
        if status.skippedFiles > 0 { parts.append("\(status.skippedFiles) skipped") }
        if status.reachedFileLimit { parts.append("file limit reached") }
        return parts.joined(separator: ", ")
    }

    private func addFolders() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = []
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = true
        panel.treatsFilePackagesAsDirectories = false
        panel.prompt = "Add"
        panel.message = "Choose folders for TUFF to search. Only these folders are read. "
            + "With the file sandbox on, macOS may ask whether \u{201C}container-runtime-linux\u{201D} "
            + "may read the folder; allow it."
        guard panel.runModal() == .OK else { return }
        model.toolStore.addFolders(panel.urls)
        if !model.toolStore.folders.isEmpty {
            model.fileSearchEnabled = true
        }
    }
}

extension View {
    /// The question asked before chats may read files anywhere on the Mac.
    func confirmsWholeMacAccess(_ model: AppModel, isPresented: Binding<Bool>) -> some View {
        tuffConfirm("Allow Whole Mac file access?", isPresented: isPresented,
                    message: "TUFF can search with Spotlight and read files the app has permission to open, including outside your selected folders. You can choose an editing mode separately.",
                    symbol: "desktopcomputer", confirm: "Allow Read Access") {
            model.codingFolderID = AppModel.wholeMacWorkspaceID
            model.fileSearchEnabled = true
        }
    }
}

/// Outside a Form, a label on the left and its control on the right, the
/// same row shape the Settings form draws.
private struct PopoverRowStyle: LabeledContentStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: TUFFDesign.Space.sm) {
            configuration.label
            Spacer(minLength: TUFFDesign.Space.sm)
            configuration.content
        }
    }
}
