import TUFFAppCore
import TUFFMacPresentation
import SwiftUI

/// Where web searches go, the keys for providers that need one, and the
/// folders file search may read.
struct SearchSettingsView: View {
    @Bindable var model: AppModel
    @State private var keyDrafts: [AppSearchProviderKind: String] = [:]
    @State private var confirmingRemoval = false
    @State private var confirmingWholeMac = false
    @State private var mcpBusy = false
    @State private var searchTestResult: String?
    @State private var testingSearch = false

    var body: some View {
        Form {
            Section("Web search") {
                if model.isSandboxSupported || model.runWebInSandbox {
                    sandboxRows
                }
                Toggle("Automatically pause web search while offline", isOn: $model.pauseWebSearchWhenOffline)
                Text("Resumes when you're back online, if Web was on.")
                    .settingsNote()
                    .help("When your connection returns, web search resumes only if you left Web on. A connection does not guarantee that the search provider is available.")
                    .fixedSize(horizontal: false, vertical: true)
                GlassMenuPicker("Provider", selection: $model.searchProvider,
                                options: AppSearchProviderKind.allCases,
                                label: { $0.displayName })
                .help(model.searchProvider.privacyNote)
                if model.searchProvider == .duckDuckGo {
                    Toggle("Fall back to Wikipedia when DuckDuckGo is blocked", isOn: $model.webSearchWikipediaFallback)
                    Text("Uses DuckDuckGo Instant Answer and Wikipedia's public search API when DuckDuckGo blocks automated requests.")
                        .settingsNote()
                        .fixedSize(horizontal: false, vertical: true)
                }
                if model.searchProvider.requiresKey {
                    keyRow(model.searchProvider)
                }
                HStack(spacing: 8) {
                    Button(testingSearch ? "Testing…" : "Test search") {
                        testingSearch = true
                        searchTestResult = nil
                        Task {
                            let toolbox = model.toolStore.makeToolbox(
                                provider: model.searchProvider,
                                webInSandbox: model.runWebInSandbox,
                                wikipediaFallback: model.webSearchWikipediaFallback)
                            do {
                                let res = try await toolbox.webSearch(
                                    model.searchProvider == .wikipedia ? "Swift programming language" : "TUFF macOS local LLM", 1)
                                searchTestResult = "OK (\(res.results.count) result\(res.results.count == 1 ? "" : "s") via \(res.provider.displayName))"
                            } catch {
                                searchTestResult = "\(error)"
                            }
                            testingSearch = false
                        }
                    }
                    .disabled(testingSearch)
                    .controlSize(.small)
                    if let searchTestResult {
                        Text(searchTestResult)
                            .appFont(.caption)
                            .foregroundStyle(searchTestResult.hasPrefix("OK") ? TUFFDesign.secondaryTextColor : TUFFMacTheme.accentTextColor)
                            .lineLimit(2)
                    }
                }
                Text("Only the search query is sent, never your files.")
                    .settingsNote()
                    .help("Web search sends only the model's search query. The contents of your files are never sent to a search provider, and a query that copies text from them is refused.")
                    .fixedSize(horizontal: false, vertical: true)
            }
            Section("Files") {
                if model.isSandboxSupported || model.runFilesInSandbox {
                    filesSandboxRows
                }
                FolderAccessPanel(model: model, confirmingWholeMac: $confirmingWholeMac)
                if !model.toolStore.folders.isEmpty {
                    Button("Remove All Folders and Delete Index…", role: .destructive) {
                        confirmingRemoval = true
                    }
                    .disabled(model.isRunning)
                }
            }
            Section("MCP servers") {
                if let error = model.mcpSnapshot.configError {
                    Text(error)
                        .appFont(.caption)
                        .foregroundStyle(TUFFMacTheme.accentTextColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if model.mcpSnapshot.servers.isEmpty {
                    Text("No MCP servers configured. Add servers to mcp.json in Application Support/TUFF to connect external tools.")
                        .settingsNote()
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    ForEach(model.mcpSnapshot.servers) { server in
                        mcpServerSection(server)
                    }
                }
                HStack(spacing: 8) {
                    Button("Refresh MCP") {
                        mcpBusy = true
                        Task {
                            await model.refreshMCPServers()
                            mcpBusy = false
                        }
                    }
                    .disabled(mcpBusy)
                    if !model.mcpSnapshot.servers.isEmpty {
                        Button("Revoke all MCP approvals", role: .destructive) {
                            model.revokeMCPPermissions()
                        }
                    }
                }
                .controlSize(.small)
            }
            Section("Limits") {
                let limits = AppToolLimits.standard
                let caps = model.effectiveChatCapabilities
                let rounds = (caps.fileWrite || caps.command || caps.mcp || caps.subagent) ? 12 : limits.maximumToolRounds
                LabeledContent("Per answer") {
                    Text("\(rounds) tool rounds, \(limits.maximumWebRequests) web requests")
                }
                .help("Each answer may use up to \(limits.maximumToolRounds) rounds of tools (12 with write, command, MCP, or sub-agent access), \(limits.maximumWebRequests) web requests and \(limits.maximumFileSearches) file searches, within \(Int(limits.maximumToolSeconds)) seconds. Pages are read up to \(AppWebPageReader.maximumBytes / 1_048_576) MB. Results are shortened to fit the model's context.")
                if let note = model.toolSupport.note {
                    Label(note, systemImage: "info.circle")
                        .settingsNote()
                }
            }
        }
        .formStyle(TUFFFormStyle())
        .scrollContentBackground(.hidden)
        // A switch that shows rows under it, a folder added or removed, a
        // key saved: the page eases to its new layout.
        .animation(TUFFMotion.standard, value: rowsKey)
        .onAppear {
            model.toolStore.refreshKeyPresence()
            Task { await model.refreshMCPServers() }
        }
        .confirmsWholeMacAccess(model, isPresented: $confirmingWholeMac)
        .tuffConfirm("Remove every folder and delete the search index?",
                     isPresented: $confirmingRemoval,
                     message: "Your files are not touched. TUFF stops reading the folders "
                        + "and deletes its index of them.",
                     symbol: "folder", confirm: "Remove All") {
            model.toolStore.removeAllFolders()
            if model.codingFolderID != AppModel.wholeMacWorkspaceID { model.fileSearchEnabled = false }
        }
    }

    /// The settings whose value decides which rows the page has.
    private var rowsKey: String {
        "\(model.runWebInSandbox)\(sandboxFailed)\(model.runFilesInSandbox)\(filesSandboxFailed)"
            + "\(model.searchProvider)\(model.webSearchWikipediaFallback)\(model.toolStore.folders.map(\.id))"
            + "\(model.toolStore.keyPresence[model.searchProvider] == true)\(model.toolStore.isIndexing)"
    }

    @ViewBuilder private var sandboxRows: some View {
        Toggle("Run web search and page reads in a sandbox", isOn: $model.runWebInSandbox)
        if model.runWebInSandbox || sandboxFailed {
            let status = sandboxStatus(model.sandbox.state)
            HStack(spacing: 6) {
                if status.busy { ProgressView().controlSize(.small) }
                Text(status.text)
                    .appFont(.caption)
                    .foregroundStyle(status.isProblem ? TUFFMacTheme.accentTextColor : TUFFDesign.secondaryTextColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if status.needsContainer, let releases = URL(string: "https://github.com/apple/container/releases") {
                Link("Apple container releases", destination: releases)
                    .appFont(.caption)
            }
        }
        Text("Fetches pages in an isolated VM. Needs macOS 26 and Apple container.")
            .settingsNote()
            .help("The sandbox is a small virtual machine run by Apple's container tool. Web searches are sent from inside it, and the pages the model reads are fetched and turned into text inside it, so a harmful page or file never reaches TUFF directly. TUFF starts it when you turn this on or open the app, and stops it when it has been idle or when TUFF quits. If it is not ready, web search fails; it never falls back to a direct request. File search has its own switch under Files. Off by default; needs macOS 26 and Apple container.")
            .fixedSize(horizontal: false, vertical: true)
    }

    @ViewBuilder private var filesSandboxRows: some View {
        Toggle("Read my search folders in a sandbox too", isOn: $model.runFilesInSandbox)
        if model.runFilesInSandbox || filesSandboxFailed {
            let status = filesSandboxStatus(model.filesSandbox.state)
            HStack(spacing: 6) {
                if status.busy { ProgressView().controlSize(.small) }
                Text(status.text)
                    .appFont(.caption)
                    .foregroundStyle(status.isProblem ? TUFFMacTheme.accentTextColor : TUFFDesign.secondaryTextColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        Text("Reads files in an offline VM. Needs macOS 26 and Apple container.")
            .settingsNote()
            .help("A second sandbox with no network at all reads the folders you add, read-only, and turns the files into text, so a harmful file or PDF is never opened by TUFF itself. It runs while TUFF indexes your folders and stops when it has been idle or when TUFF quits. If it cannot start, indexing stops with a message; it never falls back to reading the files in TUFF. macOS may ask whether \u{201C}container-runtime-linux\u{201D} may read a folder such as Documents; allow it, or file search cannot read that folder. Folder names with a comma cannot be used. Off by default; needs macOS 26 and Apple container.")
            .fixedSize(horizontal: false, vertical: true)
    }

    private var filesSandboxFailed: Bool {
        if case .failed = model.filesSandbox.state { return true }
        return false
    }

    private func filesSandboxStatus(_ state: SandboxController.State)
        -> (text: String, busy: Bool, isProblem: Bool) {
        switch state {
        case .off:
            ("Stopped. It starts when TUFF indexes your folders.", false, false)
        case .preparing(let step): ("\(step)…", true, false)
        case .starting: ("Starting the sandbox…", true, false)
        case .ready: ("Ready", false, false)
        case .stopping: ("Stopping…", true, false)
        case .failed(let message): (message, false, true)
        }
    }

    private var sandboxFailed: Bool {
        if case .failed = model.sandbox.state { return true }
        return false
    }

    private func sandboxStatus(_ state: SandboxController.State)
        -> (text: String, busy: Bool, isProblem: Bool, needsContainer: Bool) {
        switch state {
        case .off:
            ("Stopped. It starts again when you send a message that uses the web.", false, false, false)
        case .preparing(let step): ("\(step)…", true, false, false)
        case .starting: ("Starting the sandbox…", true, false, false)
        case .ready: ("Ready", false, false, false)
        case .stopping: ("Stopping…", true, false, false)
        case .failed(let message):
            (message, false, true, message.hasPrefix(SandboxError.containerNotInstalled.description)
                || message.hasPrefix(SandboxError.containerNotTrusted.description))
        }
    }

    private func mcpServerSection(_ server: AppMCPServerSnapshot) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Toggle(server.name, isOn: Binding(
                get: { server.isEnabled },
                set: { enabled in
                    mcpBusy = true
                    Task {
                        await model.setMCPServerEnabled(server.name, enabled: enabled)
                        mcpBusy = false
                    }
                }))
            .disabled(mcpBusy)
            let statusText: String = switch server.status {
            case .disabled: "Disabled"
            case .ready: "Ready (\(server.tools.count) tool\(server.tools.count == 1 ? "" : "s"))"
            case .failed(let message): message
            }
            Text(statusText)
                .appFont(.caption)
                .foregroundStyle({
                    if case .failed = server.status { return TUFFMacTheme.accentTextColor }
                    return TUFFDesign.secondaryTextColor
                }())
                .fixedSize(horizontal: false, vertical: true)
            if server.isEnabled, !server.tools.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(server.tools) { entry in
                        Toggle(entry.tool.originalName, isOn: Binding(
                            get: { entry.isEnabled },
                            set: { model.setMCPToolEnabled(entry.tool.exposedName, enabled: $0) }))
                        .controlSize(.small)
                    }
                }
                .padding(.leading, 14)
            }
        }
    }

    private func keyRow(_ provider: AppSearchProviderKind) -> some View {
        let saved = model.toolStore.keyPresence[provider] == true
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                SecureField(saved ? "Replace the saved key" : "\(provider.displayName) API key",
                            text: Binding(get: { keyDrafts[provider] ?? "" },
                                          set: { keyDrafts[provider] = $0 }))
                    .textContentType(.password)
                Button("Save") {
                    model.toolStore.setKey(keyDrafts[provider] ?? "", for: provider)
                    keyDrafts[provider] = nil
                }
                .disabled((keyDrafts[provider] ?? "").trimmingCharacters(in: .whitespaces).isEmpty)
                if saved {
                    Button("Remove", role: .destructive) {
                        model.toolStore.removeKey(for: provider)
                    }
                }
            }
            Text(saved
                 ? "A key is saved in your Keychain. It is used only for searches, and never shown to the model, saved in chats or written to logs."
                 : "No key is saved. Searches with \(provider.displayName) will fail until one is added.")
                .settingsNote()
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}
