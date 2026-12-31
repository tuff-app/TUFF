import AppKit
import TUFFAppCore
import TUFFAppServer
import TUFFAppUpdater
import TUFFMacPresentation
import SwiftUI

extension EnvironmentValues {
    /// Whether the windowed sidebar is collapsed, so the traffic lights sit
    /// over the detail pane and its top chrome must leave room for them.
    @Entry var windowSidebarIsHidden = false

    /// True in full screen, where there are no traffic lights to leave room
    /// for and no desktop to show through the window.
    @Entry var windowIsFullScreen = false

    /// True for a page shown as a tab of Settings: the Settings header is
    /// already above it, so it drops its own title and top margin.
    @Entry var workspaceEmbedded = false

    /// Jumps straight to another saved chat (e.g. a sub-agent or cross-chat reference).
    @Entry var openConversationAction: ((UUID) -> Void)? = nil

    /// The saved chats, for naming a link to one.
    @Entry var conversationStore: AppConversationStore? = nil
}

private struct SidebarToggleTransactionKey: TransactionKey {
    static let defaultValue = false
}

extension Transaction {
    var isSidebarToggle: Bool {
        get { self[SidebarToggleTransactionKey.self] }
        set { self[SidebarToggleTransactionKey.self] = newValue }
    }
}

/// Identity for `.task(id:)` below: re-runs the sync into
/// `TUFFAccentThemeStore` whenever either persisted accent setting changes.
private struct AccentSettingsKey: Equatable {
    let mode: AppAccentColorMode
    let hex: String
}

struct RootView: View {
    let model: AppModel
    let backgroundAPI: AppBackgroundAPIController
    let updateController: AppUpdateController
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var colorScheme
    /// `TUFF_OPEN_SCREEN=models` (or server, settings…) opens that screen
    /// first, for screenshots and testing a screen without clicking to it.
    @State private var navigation = AppNavigationState(
        destination: ProcessInfo.processInfo.environment["TUFF_OPEN_SCREEN"]
            .flatMap(AppDestination.init(rawValue:)) ?? .chat)
    @State private var benchmarks = BenchmarkController()
    @State private var renameTarget: AppConversationRecord?
    @State private var renameText = ""
    /// The chat a Delete is waiting on confirmation for. Deleting has no
    /// undo, so one stray click in a context menu used to lose a chat.
    @State private var deletionTarget: AppConversationRecord?
    @State private var sidebarIsHidden = false
    @State private var isFullScreen = false
    @State private var footerHovered = false
    @State private var chatSearchText = ""
    @State private var expandedGroups: Set<AppConversationSidebarState> = Self.loadExpandedGroups()
    private static let expandedGroupsKey = "TUFFSidebarExpandedGroups"

    private static func loadExpandedGroups() -> Set<AppConversationSidebarState> {
        guard let raw = UserDefaults.standard.array(forKey: expandedGroupsKey) as? [String] else {
            return [.done, .working]
        }
        return Set(raw.compactMap(AppConversationSidebarState.init(rawValue:)))
    }
    @State private var expandedSubagentParents: Set<UUID> = []
    /// The Settings tab last shown among the app's own settings, kept while
    /// the person goes back to Chat.
    /// `TUFF_OPEN_SECTION=search` (general, models, search, advanced) picks
    /// the Settings tab, alongside `TUFF_OPEN_SCREEN`, for screenshots.
    @State private var settingsSection: AppSettingsSection = ProcessInfo.processInfo
        .environment["TUFF_OPEN_SECTION"].flatMap(AppSettingsSection.init(rawValue:)) ?? .general

    var body: some View {
        splitView
        // Every `appFont` in the app resolves its point size against this.
        // macOS has no Dynamic Type, and scaling the rendered view instead
        // only magnifies a bitmap, so the zoom has to reach the fonts
        // themselves.
        .environment(\.appFontScale, model.zoomLevel.scale)
        // The default font as well, for the text that never asks for one —
        // the sidebar's own labels among it. At 100% this is the body font
        // the app was already inheriting.
        .font(AppFont.body.resolved(scale: model.zoomLevel.scale))
        .task(id: AccentSettingsKey(mode: model.accentColorMode, hex: model.customAccentColorHex)) {
            TUFFAccentThemeStore.shared.update(
                mode: model.accentColorMode, customHex: model.customAccentColorHex)
        }
        // In full screen the empty title bar would stay as a band across the
        // top. It comes down with the menu bar instead.
        .windowToolbarFullScreenVisibility(.onHover)
        .environment(\.windowIsFullScreen, isFullScreen)
        #if DEBUG
        // Debug builds only: `TUFF_DEBUG_SIDEBAR=hidden` opens with the
        // sidebar collapsed, for checking that layout without driving the UI.
        .task {
            if ProcessInfo.processInfo.environment["TUFF_DEBUG_SIDEBAR"] == "hidden" {
                sidebarIsHidden = true
            }
        }
        #endif
        .focusedSceneValue(
            \.appNavigationAction,
            AppNavigationAction(
                select: { navigation.select($0) },
                stepChat: canStepChat ? { stepChat(by: $0) } : nil,
                focusComposer: {
                    navigation.select(.chat)
                    NotificationCenter.default.post(name: .tuffFocusComposer, object: nil)
                }))
        // Translucent: the desktop shows through behind the chat, blurred and
        // tinted with the page color, which is also what the glass controls
        // refract. Reduce Transparency keeps it solid.
        .containerBackground(.clear, for: .window)
        .tint(TUFFMacTheme.accentTextColor)
        // The whole window draws as the active window even when another app
        // is in front: text fields, spinners and other system-drawn controls
        // otherwise dimmed when TUFF was clicked away from.
        .environment(\.controlActiveState, .active)
        // Set on the app rather than the view so AppKit colors, menus and
        // sheets follow it too.
        .task(id: model.appearanceMode) {
            switch model.appearanceMode {
            case .system: NSApp.appearance = nil
            case .light: NSApp.appearance = NSAppearance(named: .aqua)
            case .dark: NSApp.appearance = NSAppearance(named: .darkAqua)
            }
        }
        .animation(TUFFMotion.standard, value: model.requiresModelInstallation)
        .animation(TUFFMotion.standard, value: model.error)
        .transaction { transaction in
            if model.isRunning && !transaction.isSidebarToggle {
                transaction.animation = nil
            }
        }
        // App sheets rather than system alerts: an alert draws Delete in red
        // and its default button in the system accent, whatever accent TUFF
        // is set to.
        .tuffConfirm("Rename Chat", isPresented: renameAlertIsPresented,
                     symbol: "pencil", confirm: "Rename", text: $renameText,
                     canConfirm: !renameText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) {
            if let renameTarget { model.renameConversation(renameTarget, to: renameText) }
            renameTarget = nil
        }
        .sheet(isPresented: Binding(
            get: { model.mcpApprovalRequest != nil },
            set: { presented in if !presented, let request = model.mcpApprovalRequest {
                model.answerMCPApproval(.deny, for: request.id)
            } })) {
            if let request = model.mcpApprovalRequest {
                TUFFNoticeCard(
                    symbol: "hammer.circle",
                    title: "Allow MCP tool?",
                    message: request.question,
                    actions: [
                        // Deny is the default, as it was in the alert, and
                        // what Escape does.
                        .primary("Deny", isCancel: true) { model.answerMCPApproval(.deny, for: request.id) },
                        .secondary("Allow once") { model.answerMCPApproval(.allowOnce, for: request.id) },
                        .secondary("Always allow this tool") { model.answerMCPApproval(.alwaysAllow, for: request.id) },
                    ],
                    scrollableMessage: true)
                .presentationBackground(TUFFDesign.cardColor)
            }
        }
        .onChange(of: model.conversationStore.selectedConversationID) { _, newID in
            guard let newID else { return }
            if let parentID = model.conversationStore.parent(of: newID)?.id {
                expandedSubagentParents.insert(parentID)
                if let parent = model.conversationStore.conversations.first(where: { $0.id == parentID }) {
                    expandedGroups.insert(model.sidebarSection(for: parent))
                }
            } else if let record = model.conversationStore.conversations.first(where: { $0.id == newID }) {
                expandedGroups.insert(model.sidebarSection(for: record))
            }
        }
        .onChange(of: chatSearchText) { _, newValue in
            let query = newValue.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !query.isEmpty else { return }
            expandedGroups.formUnion(AppConversationSidebarState.allCases)
            for chat in model.conversationStore.conversations where chat.isSubagent {
                if chat.title.lowercased().contains(query), let parentID = chat.parentConversationID {
                    expandedSubagentParents.insert(parentID)
                }
            }
        }
        .onChange(of: expandedGroups) { _, newValue in
            UserDefaults.standard.set(newValue.map(\.rawValue), forKey: Self.expandedGroupsKey)
        }
        .onAppear {
            let topLevel = model.conversationStore.topLevelConversations
            if UserDefaults.standard.object(forKey: Self.expandedGroupsKey) == nil,
               !topLevel.contains(where: { model.sidebarSection(for: $0) == .done }) {
                expandedGroups.insert(.settled)
            }
            if let selectedID = model.conversationStore.selectedConversationID {
                if let parentID = model.conversationStore.parent(of: selectedID)?.id {
                    expandedSubagentParents.insert(parentID)
                    if let parent = model.conversationStore.conversations.first(where: { $0.id == parentID }) {
                        expandedGroups.insert(model.sidebarSection(for: parent))
                    }
                } else if let record = model.conversationStore.conversations.first(where: { $0.id == selectedID }) {
                    expandedGroups.insert(model.sidebarSection(for: record))
                }
            }
        }
        .tuffConfirm("Delete \u{201C}\(deletionTarget?.title ?? "")\u{201D}?",
                     isPresented: deletionDialogIsPresented,
                     message: "This chat is removed from this Mac and can't be restored.",
                     symbol: "trash", confirm: "Delete") {
            if let deletionTarget { model.deleteConversation(deletionTarget) }
            deletionTarget = nil
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in model.refreshAppleAvailability() }
        .onChange(of: model.error) { _, error in
            if let error, GenericErrorBannerPolicy.shouldShow(error: error, loadState: model.loadState) {
                TUFFNoticeCenter.shared.show(.init(
                    key: "error",
                    symbol: "exclamationmark.triangle.fill",
                    title: "Something went wrong",
                    message: error.userMessage,
                    help: error.technicalDetail,
                    actions: [.secondary("Copy Details") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(error.technicalDetail, forType: .string)
                        model.error = nil
                    }],
                    onClose: { model.error = nil }))
            } else {
                TUFFNoticeCenter.shared.dismiss(key: "error")
            }
        }
        .onChange(of: model.conversationStore.persistenceError, initial: true) { _, message in
            guard let message else {
                TUFFNoticeCenter.shared.dismiss(key: "chat-storage")
                return
            }
            TUFFNoticeCenter.shared.show(.init(
                key: "chat-storage",
                symbol: "externaldrive.badge.exclamationmark",
                title: "Problem with saved chats",
                message: message,
                onClose: { model.conversationStore.dismissPersistenceError() }))
        }
        // VoiceOver has no other way to know that an answer or a load it is
        // waiting for has ended. Failures speak through their notice.
        .onChange(of: model.lastFinishedAnswer?.id) { _, _ in
            guard let answer = model.lastFinishedAnswer else { return }
            let edits = answer.proposedEdits
            let isOpen = answer.conversationID == model.conversationStore.selectedConversationID
            TUFFAnnouncer.say((isOpen ? "Answer finished" : "Answer finished in \(answer.title)")
                + (edits == 0 ? "" : ". \(edits) file change\(edits == 1 ? "" : "s") to review."))
        }
        .onChange(of: model.loadState) { old, state in
            // Only the end of a load: an unload that fails goes back to ready.
            guard case .loading = old else { return }
            if state.isReady { TUFFAnnouncer.say("\(model.selectedModelName) loaded") }
            if state.isFailed { TUFFAnnouncer.say("The model could not be loaded") }
        }
        // Now and then, once the app has been opened a few times, ask for a
        // star; only while the chat sits idle.
        .task {
            guard StarPrompt.registerLaunch() else { return }
            try? await Task.sleep(for: .seconds(25))
            guard navigation.destination == .chat, !model.isRunning,
                  !model.loadState.isLoading, TUFFNoticeCenter.shared.current == nil else { return }
            TUFFNoticeCenter.shared.show(StarPrompt.notice())
        }
    }

    private var deletionDialogIsPresented: Binding<Bool> {
        Binding {
            deletionTarget != nil
        } set: { presented in
            if !presented { deletionTarget = nil }
        }
    }

    /// One full-window surface, including the title bar. Registering a
    /// material separately as the native window background let AppKit tint
    /// the toolbar and content regions differently.
    private var windowSurface: some View {
        Group {
            if navigation.destination != .chat || reduceTransparency || isFullScreen || model.windowTransparency == 0 {
                TUFFDesign.pageColor
            } else {
                ZStack {
                    WindowBlurView(material: colorScheme == .dark ? .underWindowBackground : .fullScreenUI)
                    TUFFDesign.pageColor.opacity(1 - model.windowTransparency)
                }
            }
        }
        .ignoresSafeArea()
    }

    /// The sidebar and detail columns are sized in points, so they are scaled
    /// with the text they hold — at 150% an unscaled 160pt sidebar clipped its
    /// own labels.
    private var zoom: CGFloat { model.zoomLevel.scale }

    private let sidebarOuterInset = SidebarHeaderButtons.panelInset
    private let sidebarCornerStyle: RoundedCornerStyle = .continuous

    private var sidebarColumnWidth: CGFloat {
        AppWindowLayout.sidebarIdealWidth * zoom + sidebarOuterInset * 2
    }

    /// A fixed column rather than a native split view: there is no divider,
    /// saved split position, or second animation controlling its width.
    private var splitView: some View {
        HStack(spacing: 0) {
            sidebar
                .frame(width: AppWindowLayout.sidebarIdealWidth * zoom)
                .padding(.horizontal, sidebarOuterInset)
                .opacity(sidebarIsHidden ? 0 : 1)
                .frame(width: sidebarIsHidden ? 0 : sidebarColumnWidth, alignment: .trailing)
                .clipped()
                .allowsHitTesting(!sidebarIsHidden)
                // Tab and VoiceOver finish the sidebar before the page beside
                // it, rather than zigzagging between them by height.
                .focusSection()
                .accessibilityElement(children: .contain)
                .accessibilityLabel("Sidebar")
                .accessibilitySortPriority(1)
                .accessibilityHidden(sidebarIsHidden)
            workspace
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .focusSection()
                .accessibilityElement(children: .contain)
                .environment(\.windowSidebarIsHidden, sidebarIsHidden)
        }
        .ignoresSafeArea(.container, edges: .top)
        .background { windowSurface }
        .overlay(alignment: .topLeading) {
            SidebarHeaderButtons(
                collapsed: sidebarIsHidden,
                isFullScreen: isFullScreen,
                besideStrip: navigation.destination == .chat,
                sidebarWidth: AppWindowLayout.sidebarIdealWidth * zoom,
                settingsActive: navigation.destination != .chat,
                settingsBusy: benchmarks.isRunning,
                toggleSidebar: toggleSidebar,
                toggleSettings: {
                    navigation.select(navigation.destination == .chat ? .settings : .chat)
                })
                .ignoresSafeArea()
        }
        .environment(\.controlActiveState, .active)
        .animation(reduceMotion ? nil : TUFFMotion.sidebar, value: sidebarIsHidden)
        .background(WindowChromeConfiguration(isFullScreen: $isFullScreen))
        .toolbar { InvisibleToolbarItem() }
        .toolbarBackground(.hidden, for: .windowToolbar)
    }

    private var workspace: some View {
        AppWorkspaceView(
            destination: navigation.destination,
            settingsSection: $settingsSection,
            select: { navigation.select($0) },
            model: model,
            backgroundAPI: backgroundAPI,
            updateController: updateController,
            benchmarks: benchmarks)
            // The app's look for every button that does not choose one. Set
            // here, not on the window: there it also restyled the system's
            // sidebar toggle in the title bar.
            .buttonStyle(.tuffSecondary)
            // Errors and the occasional prompt, as one card centred over the
            // content, just below the status strip.
            .overlay { TUFFNoticeOverlay(center: TUFFNoticeCenter.shared) }
            .disclosureGroupStyle(.tuff)
            .environment(\.openConversationAction) { id in
                navigation.select(.chat)
                model.openConversation(id: id)
            }
            .environment(\.conversationStore, model.conversationStore)
    }

    /// T3 Code-style sidebar: unified search + new-chat toolbar row, Done anchored
    /// at the top (expanded), Working (expanded) above Settled at the bottom, and
    /// clean indented sub-agent trees joined by a subtle hairline connector.
    private var sidebar: some View {
        let grouped = sidebarGroups
        let byParent = grouped.childrenByParent
        let doneSection = grouped.done
        let workingSection = grouped.working
        let settledSection = grouped.settled
        let hasAnyChats = grouped.hasAnyChats
        let hasAnyMatch = !doneSection.isEmpty || !workingSection.isEmpty || !settledSection.isEmpty
        return VStack(spacing: 0) {
            VStack(spacing: 8) {
                // In full screen the brand takes the traffic lights' place,
                // level with the buttons.
                brandHeader.padding(.top, isFullScreen ? SidebarHeaderButtons.fullScreenBrandTop
                                    : sidebarOuterInset + 44)
                sidebarTopBar
                    .padding(.horizontal, SidebarMetrics.edgeInset)
                    .padding(.bottom, 6)
            }
            GeometryReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 2) {
                        if !hasAnyChats {
                            chatsEmptyState
                                .transition(.opacity)
                            Spacer(minLength: 0)
                        } else if !hasAnyMatch {
                            Text("No matching chats")
                                .appFont(.caption)
                                .foregroundStyle(TUFFDesign.tertiaryTextColor)
                                .frame(maxWidth: .infinity, alignment: .center)
                                .padding(.vertical, 20)
                            Spacer(minLength: 0)
                        } else {
                            // Top: Done (open by default)
                            if !doneSection.isEmpty {
                                sidebarSection(.done, conversations: doneSection, childrenByParent: byParent)
                            }
                            Spacer(minLength: 16)
                            // Bottom stack: Working (open by default) above Settled (far bottom)
                            VStack(alignment: .leading, spacing: 2) {
                                sidebarSection(.working, conversations: workingSection, childrenByParent: byParent)
                                if !settledSection.isEmpty {
                                    sidebarSection(.settled, conversations: settledSection, childrenByParent: byParent)
                                }
                            }
                        }
                    }
                    .frame(minHeight: max(0, proxy.size.height - 24), alignment: .top)
                    .animation(TUFFMotion.standard, value: model.conversationStore.conversations.map(\.id))
                    .animation(TUFFMotion.standard, value: expandedGroups)
                    .animation(TUFFMotion.standard, value: expandedSubagentParents)
                    .padding(.horizontal, SidebarMetrics.edgeInset)
                    .padding(.bottom, 24)
                }
                .scrollIndicators(.automatic)
                .mask {
                    VStack(spacing: 0) {
                        Color.black
                        LinearGradient(colors: [.black, .clear], startPoint: .top, endPoint: .bottom)
                            .frame(height: 36)
                        Color.clear.frame(height: 4)
                    }
                }
                .clipped()
            }
            selectedModelFooter.padding(.bottom, sidebarOuterInset)
        }
        .environment(\.controlActiveState, .active)
        .background {
            RoundedRectangle(cornerRadius: AppWindowLayout.sidebarCornerRadius, style: sidebarCornerStyle)
                .fill(TUFFDesign.sidebarColor)
                .padding(.vertical, sidebarOuterInset)
                .ignoresSafeArea(.container, edges: [.top, .bottom])
        }
        .overlay {
            RoundedRectangle(cornerRadius: AppWindowLayout.sidebarCornerRadius, style: sidebarCornerStyle)
                .strokeBorder(Color.primary.opacity(0.10), lineWidth: 1)
                .padding(.vertical, sidebarOuterInset)
                .ignoresSafeArea(.container, edges: [.top, .bottom])
                .allowsHitTesting(false)
        }
        .navigationTitle("TUFF")
    }

    /// Search field and compact New Chat icon button side by side, matching height
    /// and horizontal margins cleanly.
    private var sidebarTopBar: some View {
        let barHeight = max(30, 30 * zoom)
        return HStack(spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .appFont(.caption)
                    .foregroundStyle(TUFFDesign.tertiaryTextColor)
                    .accessibilityHidden(true)
                TextField("Search chats", text: $chatSearchText,
                          prompt: Text("Search chats").foregroundStyle(TUFFDesign.tertiaryTextColor))
                    .textFieldStyle(.plain)
                    .appFont(.callout)
                    .accessibilityLabel("Search chats")
                if !chatSearchText.isEmpty {
                    Button {
                        chatSearchText = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .appFont(.caption)
                            .foregroundStyle(TUFFDesign.tertiaryTextColor)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Clear search")
                }
            }
            .padding(.horizontal, 9)
            .frame(minHeight: barHeight)
            .frame(maxWidth: .infinity)
            .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: SidebarMetrics.rowRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: SidebarMetrics.rowRadius, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
            )

            Button {
                navigation.select(.chat)
                model.clearOutput()
            } label: {
                Image(systemName: "square.and.pencil")
                    .appFont(.callout.weight(.semibold))
                    .foregroundStyle(TUFFMacTheme.onAccentColor)
                    .frame(minWidth: barHeight, minHeight: barHeight)
                    .background(TUFFMacTheme.accentColor,
                                in: RoundedRectangle(cornerRadius: SidebarMetrics.rowRadius, style: .continuous))
            }
            .buttonStyle(.plain)
            .disabled(!canStartNewChat)
            .help("New Chat (⌘N)")
            .accessibilityLabel("New Chat")
        }
    }

    private struct SidebarGroupsSnapshot {
        var done: [AppConversationRecord] = []
        var working: [AppConversationRecord] = []
        var settled: [AppConversationRecord] = []
        var childrenByParent: [UUID: [AppConversationRecord]] = [:]
        var hasAnyChats = false
    }

    private var sidebarGroups: SidebarGroupsSnapshot {
        let query = chatSearchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let all = model.conversationStore.conversations
        var childrenByParent: [UUID: [AppConversationRecord]] = [:]
        var topLevelAll: [AppConversationRecord] = []
        for chat in all {
            if let parentID = chat.parentConversationID {
                childrenByParent[parentID, default: []].append(chat)
            } else {
                topLevelAll.append(chat)
            }
        }
        for key in childrenByParent.keys {
            childrenByParent[key]?.sort { $0.createdAt < $1.createdAt }
        }
        topLevelAll.sort { $0.updatedAt > $1.updatedAt }
        var result = SidebarGroupsSnapshot(childrenByParent: childrenByParent, hasAnyChats: !topLevelAll.isEmpty)
        for chat in topLevelAll {
            let children = childrenByParent[chat.id] ?? []
            if !query.isEmpty {
                let matchesParent = chat.title.lowercased().contains(query)
                    || modelName(for: chat.modelID).lowercased().contains(query)
                let matchesChild = children.contains { $0.title.lowercased().contains(query) }
                guard matchesParent || matchesChild else { continue }
            }
            let hasActiveChild = children.contains {
                model.isConversationRunningDirectly($0.id) || $0.subagentStatus == .running || $0.subagentStatus == .queued
            }
            let isWorking = model.isConversationRunningDirectly(chat.id) || hasActiveChild
            if isWorking {
                result.working.append(chat)
            } else if chat.sidebarState == .done {
                result.done.append(chat)
            } else {
                result.settled.append(chat)
            }
        }
        return result
    }

    private func sectionTitle(_ state: AppConversationSidebarState) -> String {
        switch state {
        case .working: "Working"
        case .settled: "Settled"
        case .done: "Done"
        }
    }

    private func sidebarSection(
        _ state: AppConversationSidebarState,
        conversations: [AppConversationRecord],
        childrenByParent: [UUID: [AppConversationRecord]]
    ) -> some View {
        let isExpanded = expandedGroups.contains(state)
        return VStack(alignment: .leading, spacing: 2) {
            Button {
                if expandedGroups.contains(state) { expandedGroups.remove(state) }
                else { expandedGroups.insert(state) }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "chevron.right")
                        .appFont(.caption2.weight(.semibold))
                        .foregroundStyle(TUFFDesign.tertiaryTextColor)
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                        .frame(width: 10)
                    Text(sectionTitle(state))
                        .appFont(.caption.weight(.semibold))
                        .foregroundStyle(TUFFDesign.secondaryTextColor)
                    Spacer(minLength: 4)
                    Text("\(conversations.count)")
                        .appFont(.caption2.monospacedDigit().weight(.medium))
                        .foregroundStyle(TUFFDesign.tertiaryTextColor)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1)
                        .background(Color.primary.opacity(0.05), in: Capsule())
                }
                .padding(.horizontal, SidebarMetrics.rowInset - 2)
                .padding(.top, 10)
                .padding(.bottom, 3)
                .contentShape(Rectangle())
                .tuffRevealsFocus()
            }
            .buttonStyle(.plain)
            .accessibilityLabel("\(sectionTitle(state)), \(conversations.count) chat\(conversations.count == 1 ? "" : "s")")
            .accessibilityAddTraits(.isHeader)
            .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")

            if isExpanded {
                if conversations.isEmpty {
                    Text(state == .working ? "No active chats" : "None")
                        .appFont(.caption2)
                        .foregroundStyle(TUFFDesign.tertiaryTextColor)
                        .padding(.horizontal, SidebarMetrics.rowInset + 10)
                        .padding(.vertical, 4)
                } else {
                    ForEach(conversations) { conversation in
                        conversationTree(conversation, children: childrenByParent[conversation.id] ?? [])
                            .transition(.opacity)
                    }
                }
            }
        }
    }

    private func conversationTree(_ conversation: AppConversationRecord, children: [AppConversationRecord]) -> some View {
        let childSelected = children.contains { isOpen($0) }
        let parentSelected = isOpen(conversation)
        let isSubagentExpanded = !children.isEmpty && expandedSubagentParents.contains(conversation.id)
        let showsToggle = !children.isEmpty && (parentSelected || childSelected || isSubagentExpanded)
        let hasActiveChild = children.contains {
            $0.subagentStatus == .running || $0.subagentStatus == .queued || $0.subagentStatus == .waiting
        }
        let isWorking = model.isConversationRunningDirectly(conversation.id) || children.contains {
            model.isConversationRunningDirectly($0.id) || $0.subagentStatus == .running || $0.subagentStatus == .queued
        }
        let isWaiting = model.isConversationWaitingForApproval(conversation.id)
            || children.contains { $0.subagentStatus == .waiting }
        let wrapInGroupPill = isSubagentExpanded || (parentSelected && showsToggle)
        let baseSubtitle = isWaiting ? "Waiting for approval"
            : (isWorking ? "Working…" : modelName(for: conversation.modelID))
        let subtitle = (!children.isEmpty && !showsToggle)
            ? "\(baseSubtitle) · \(children.count) sub-agent\(children.count == 1 ? "" : "s")"
            : baseSubtitle

        return VStack(alignment: .leading, spacing: 0) {
            SidebarChatRow(
                title: conversation.title,
                subtitle: subtitle,
                timestamp: AppConversationDateGroup.shortTimestamp(for: conversation.updatedAt),
                isSelected: parentSelected,
                isWorking: isWorking,
                isWaiting: isWaiting,
                isRowEnabled: canOpen(conversation),
                highlightsRowDirectly: !wrapInGroupPill,
                subagentCount: showsToggle ? children.count : 0,
                subagentsExpanded: isSubagentExpanded,
                subagentsActive: hasActiveChild,
                toggleSubagents: showsToggle ? {
                    if expandedSubagentParents.contains(conversation.id) {
                        expandedSubagentParents.remove(conversation.id)
                    } else {
                        expandedSubagentParents.insert(conversation.id)
                    }
                } : nil,
                onRename: {
                    renameText = conversation.title
                    renameTarget = conversation
                },
                onDelete: model.canDeleteConversation(conversation) ? {
                    deletionTarget = conversation
                } : nil,
                settleTitle: conversation.sidebarState == .done ? "Settle" : "Unsettle",
                onSettle: {
                    model.setSidebarState(conversation.sidebarState == .done ? .settled : .done,
                                          for: conversation)
                },
                contextMenuContent: {
                    if conversation.sidebarState == .done {
                        Button("Settle") {
                            model.setSidebarState(.settled, for: conversation)
                        }
                    } else {
                        Button("Unsettle") {
                            model.setSidebarState(.done, for: conversation)
                        }
                    }
                    Button("Rename…") {
                        renameText = conversation.title
                        renameTarget = conversation
                    }
                    Divider()
                    Button("Delete…", role: .destructive) {
                        deletionTarget = conversation
                    }
                    .disabled(!model.canDeleteConversation(conversation))
                }
            ) {
                navigation.select(.chat)
                model.selectConversation(conversation)
            }

            if isSubagentExpanded {
                VStack(alignment: .leading, spacing: 1) {
                    ForEach(children) { child in
                        subagentChildRow(child)
                    }
                }
                .padding(.leading, 14)
                .padding(.trailing, 5)
                .overlay(alignment: .leading) {
                    Capsule()
                        .fill(Color.primary.opacity(0.12))
                        .frame(width: 1)
                        .padding(.leading, 10)
                        .padding(.vertical, 5)
                }
                .padding(.top, 1)
                .padding(.bottom, 5)
                .tuffTransition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .background {
            if wrapInGroupPill {
                RoundedRectangle(cornerRadius: SidebarMetrics.rowRadius + 2, style: .continuous)
                    .fill(Color.primary.opacity((parentSelected || childSelected) ? 0.08 : 0.05))
                    .overlay(
                        RoundedRectangle(cornerRadius: SidebarMetrics.rowRadius + 2, style: .continuous)
                            .strokeBorder(Color.primary.opacity((parentSelected || childSelected) ? 0.11 : 0.07), lineWidth: 1)
                    )
            }
        }
    }

    /// Shown when no saved chats exist yet.
    private var chatsEmptyState: some View {
        VStack(spacing: 6) {
            Image(systemName: "bubble.left.and.bubble.right")
                .appFont(.title3)
                .foregroundStyle(TUFFDesign.tertiaryTextColor)
                .accessibilityHidden(true)
            Text("No chats yet")
                .appFont(.callout.weight(.medium))
                .foregroundStyle(TUFFDesign.secondaryTextColor)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 18)
    }

    /// Next and previous chat need another chat to go to, and follow the
    /// same rule as clicking one in the sidebar.
    private var canStepChat: Bool {
        let chats = model.conversationStore.conversations
        guard let first = chats.first else { return false }
        return model.canSelectConversation(first)
            && (chats.count > 1 || model.conversationStore.selectedConversationID != first.id
                || navigation.destination != .chat)
    }

    /// Moves through the chats in sidebar order. From another screen, the
    /// step starts as if no chat were open.
    private func stepChat(by offset: Int) {
        let current = navigation.destination == .chat
            ? model.conversationStore.selectedConversationID : nil
        guard let target = AppConversationStepping.target(
            in: model.conversationStore.conversations, from: current, offset: offset)
        else { return }
        navigation.select(.chat)
        model.selectConversation(target)
    }

    /// Whether the New Chat button does anything. A chat that has not been
    /// written to yet is already a new chat.
    private var canStartNewChat: Bool {
        guard navigation.destination == .chat else { return true }
        return model.hasOutputTranscript
            || model.conversationStore.selectedConversation == nil
    }

    private func isOpen(_ conversation: AppConversationRecord) -> Bool {
        navigation.destination == .chat
            && model.conversationStore.selectedConversationID == conversation.id
    }

    /// The open chat stays enabled even though clicking it changes nothing:
    /// disabling it would grey out the one row that is meant to look selected.
    private func canOpen(_ conversation: AppConversationRecord) -> Bool {
        isOpen(conversation) || model.canSelectConversation(conversation)
    }

    private func toggleSidebar() {
        var transaction = Transaction(animation: reduceMotion ? nil : TUFFMotion.sidebar)
        transaction.isSidebarToggle = true
        withTransaction(transaction) {
            sidebarIsHidden.toggle()
        }
    }

    private func subagentChildRow(_ child: AppConversationRecord) -> some View {
        let status = child.subagentStatus ?? .finished
        let statusLabel = status.label
        return SidebarSubagentRow(
            title: child.title,
            status: status,
            statusLabel: statusLabel,
            timestamp: AppConversationDateGroup.shortTimestamp(for: child.updatedAt),
            isSelected: isOpen(child)
        ) {
            navigation.select(.chat)
            model.selectConversation(child)
        }
        .disabled(!canOpen(child))
        .contextMenu {
            Button("Rename…") {
                renameText = child.title
                renameTarget = child
            }
            Divider()
            Button("Delete…", role: .destructive) {
                deletionTarget = child
            }
            .disabled(!model.canDeleteConversation(child))
        }
        .accessibilityLabel("Sub-agent \(child.title), \(statusLabel)")
        .accessibilityAddTraits(isOpen(child) ? .isSelected : [])
        .accessibilityActions {
            Button("Rename chat") {
                renameText = child.title
                renameTarget = child
            }
            if model.canDeleteConversation(child) {
                Button("Delete chat") { deletionTarget = child }
            }
        }
    }

    private func modelName(for profileKey: String) -> String {
        model.modelShortName(forProfileKey: profileKey)
    }

    /// Presentation follows the optional target; dismissal clears it.
    private var renameAlertIsPresented: Binding<Bool> {
        Binding {
            renameTarget != nil
        } set: { presented in
            if !presented { renameTarget = nil }
        }
    }

    private var brandHeader: some View {
        HStack(spacing: 10) {
            TUFFMarkView()
                .accessibilityHidden(true)
                .padding(3)
                .frame(width: 32, height: 32)
                .background(
                    TUFFMacTheme.surfaceStyle(
                        reduceTransparency: reduceTransparency,
                        material: .thin),
                    in: RoundedRectangle(cornerRadius: 8))
            Text("TUFF")
                .appFont(.title2.weight(.bold))
                .lineLimit(1)
                .fixedSize()
                .accessibilityHidden(true)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, SidebarMetrics.edgeInset + SidebarMetrics.rowInset - 3)
        .padding(.top, 10)
        .padding(.bottom, 12)
    }

    private var selectedModelFooter: some View {
        Button {
            navigation.select(.models)
        } label: {
            HStack(alignment: .center, spacing: 8) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("CURRENT MODEL")
                        .appFont(.caption2.weight(.semibold))
                        .foregroundStyle(TUFFDesign.tertiaryTextColor)
                    Text(model.selectedModelName)
                        .appFont(.caption.weight(.medium))
                        .lineLimit(2)
                    HStack(spacing: 5) {
                        Circle()
                            .fill(model.isModelAvailable
                                  ? AnyShapeStyle(TUFFMacTheme.accentTextColor)
                                  : AnyShapeStyle(TUFFDesign.tertiaryTextColor))
                            .frame(width: 6, height: 6)
                        Text(selectedModelStatus)
                            .appFont(.caption2)
                            .foregroundStyle(TUFFDesign.secondaryTextColor)
                    }
                }
                Spacer(minLength: 0)
                Image(systemName: "chevron.right")
                    .appFont(.caption2.weight(.semibold))
                    .foregroundStyle(TUFFDesign.tertiaryTextColor)
                    .accessibilityHidden(true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .tuffGlass(RoundedRectangle(cornerRadius: 14, style: .continuous),
                       highlighted: footerHovered)
            .contentShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Current model")
        .accessibilityValue("\(model.selectedModelName), \(selectedModelStatus)")
        .accessibilityHint("Opens Models")
        .onHover { footerHovered = $0 }
        .animation(TUFFMotion.hover, value: footerHovered)
        .padding(.horizontal, SidebarMetrics.edgeInset)
        .padding(.bottom, SidebarMetrics.edgeInset)
    }

    private var selectedModelStatus: String {
        model.isAppleSelected ? model.selectedAppleAvailability.label
            : model.selectedRemoteLabel ?? model.presentation.label
    }

}

/// One saved chat row styled after T3 Code: compact single-line title, quiet
/// secondary line, right-aligned time (with status indicator only while active),
/// and an optional nested sub-agents toggle shown when selected or expanded.
private struct SidebarChatRow<MenuContent: View>: View {
    let title: String
    let subtitle: String
    let timestamp: String
    let isSelected: Bool
    var isWorking = false
    var isWaiting = false
    var isRowEnabled = true
    var highlightsRowDirectly = true
    var subagentCount = 0
    var subagentsExpanded = false
    var subagentsActive = false
    var toggleSubagents: (() -> Void)? = nil
    var onRename: (() -> Void)? = nil
    var onDelete: (() -> Void)? = nil
    var settleTitle = ""
    var onSettle: () -> Void = {}
    @ViewBuilder let contextMenuContent: () -> MenuContent
    let action: () -> Void
    @State private var isHovered = false

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            primaryRowButton
            if subagentCount > 0, let toggleSubagents {
                subagentToggleButton(toggleSubagents)
            }
        }
        .background { rowBackground }
        .onHover { isHovered = $0 }
        .animation(TUFFMotion.hover, value: isHovered)
        .help(title)
    }

    private var primaryRowButton: some View {
        Button(action: action) {
            HStack(alignment: .center, spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .appFont(isSelected ? .callout.weight(.semibold) : .callout.weight(.medium))
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Text(subtitle)
                        .appFont(.caption2)
                        .foregroundStyle(isWaiting ? AnyShapeStyle(TUFFMacTheme.accentTextColor)
                                                   : AnyShapeStyle(TUFFDesign.secondaryTextColor))
                        .lineLimit(1)
                }
                Spacer(minLength: 4)
                trailingMeta
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, SidebarMetrics.rowInset)
            .padding(.vertical, 6)
            .contentShape(Rectangle())
            .tuffRevealsFocus()
        }
        .buttonStyle(.plain)
        .foregroundStyle(.primary)
        .disabled(!isRowEnabled)
        .contextMenu(menuItems: contextMenuContent)
        .accessibilityLabel("\(title), \(subtitle), \(timestamp)")
        .accessibilityAddTraits(isSelected ? .isSelected : [])
        .accessibilityActions {
            Button(settleTitle, action: onSettle)
            if let onRename { Button("Rename chat", action: onRename) }
            if let onDelete { Button("Delete chat", action: onDelete) }
        }
    }

    private func subagentToggleButton(_ toggle: @escaping () -> Void) -> some View {
        Button(action: toggle) {
            HStack(spacing: 4) {
                Image(systemName: "chevron.right")
                    .appFont(.caption2.weight(.semibold))
                    .rotationEffect(.degrees(subagentsExpanded ? 90 : 0))
                    .frame(width: 8)
                Text("\(subagentsExpanded ? "Hide" : "View") \(subagentCount) sub-agent\(subagentCount == 1 ? "" : "s")")
                    .appFont(.caption2.weight(.medium))
                if subagentsActive {
                    Circle()
                        .fill(TUFFMacTheme.accentColor)
                        .frame(width: 5, height: 5)
                }
            }
            .foregroundStyle(subagentsActive ? AnyShapeStyle(TUFFMacTheme.accentTextColor) : AnyShapeStyle(TUFFDesign.tertiaryTextColor))
            .padding(.vertical, 2)
            .contentShape(Rectangle())
            .tuffRevealsFocus()
        }
        .buttonStyle(.plain)
        .padding(.leading, SidebarMetrics.rowInset)
        .padding(.bottom, 5)
        .accessibilityLabel("\(subagentCount) sub-agent\(subagentCount == 1 ? "" : "s")")
        .accessibilityValue(subagentsExpanded ? "Expanded" : "Collapsed")
    }

    @ViewBuilder
    private var rowBackground: some View {
        if highlightsRowDirectly {
            RoundedRectangle(cornerRadius: SidebarMetrics.rowRadius, style: .continuous)
                .fill(isSelected ? Color.primary.opacity(0.09)
                      : (isHovered ? Color.primary.opacity(0.045) : .clear))
        } else if isHovered && !isSelected {
            RoundedRectangle(cornerRadius: SidebarMetrics.rowRadius, style: .continuous)
                .fill(Color.primary.opacity(0.03))
        }
    }

    private var trailingMeta: some View {
        HStack(spacing: 4) {
            if isWaiting {
                Circle()
                    .fill(TUFFMacTheme.accentTextColor)
                    .frame(width: 6, height: 6)
            } else if isWorking {
                ProgressView()
                    .controlSize(.mini)
                    .scaleEffect(0.75)
            }
            Text(timestamp)
                .appFont(.caption2.monospacedDigit())
                .foregroundStyle(TUFFDesign.tertiaryTextColor)
                .lineLimit(1)
        }
    }
}

/// A smaller, indented child sub-agent row nested under its parent chat.
private struct SidebarSubagentRow: View {
    let title: String
    let status: AppSubagentStatus
    let statusLabel: String
    let timestamp: String
    let isSelected: Bool
    let action: () -> Void
    @State private var isHovered = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Group {
                    switch status {
                    case .running:
                        ProgressView().controlSize(.mini).scaleEffect(0.65)
                    case .queued:
                        Image(systemName: "clock").foregroundStyle(TUFFDesign.tertiaryTextColor)
                    case .waiting:
                        Circle().fill(TUFFMacTheme.accentTextColor).frame(width: 5, height: 5)
                    case .finished:
                        Image(systemName: "checkmark.circle").foregroundStyle(TUFFDesign.secondaryTextColor)
                    case .failed:
                        Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(TUFFMacTheme.accentTextColor)
                    case .cancelled:
                        Image(systemName: "stop.circle").foregroundStyle(TUFFDesign.tertiaryTextColor)
                    }
                }
                .appFont(.caption2)
                .frame(width: 12)
                Text(title)
                    .appFont(isSelected ? .caption.weight(.semibold) : .caption)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 4)
                if status != .finished {
                    Text(statusLabel)
                        .appFont(.caption2)
                        .foregroundStyle(status == .failed ? AnyShapeStyle(TUFFMacTheme.accentTextColor) : AnyShapeStyle(TUFFDesign.tertiaryTextColor))
                        .lineLimit(1)
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(isSelected ? Color.primary.opacity(0.09)
                          : (isHovered ? Color.primary.opacity(0.045) : .clear))
            )
            .contentShape(Rectangle())
            .tuffRevealsFocus()
        }
        .buttonStyle(.plain)
        .foregroundStyle(isSelected ? AnyShapeStyle(.primary) : AnyShapeStyle(TUFFDesign.secondaryTextColor))
        .onHover { isHovered = $0 }
        .animation(TUFFMotion.hover, value: isHovered)
        .help("\(title) (\(statusLabel))")
    }
}

/// The selected row sits on the same Liquid Glass as the selected Settings
/// tab; other rows get a faint wash under the pointer.
private struct SidebarSelection: View {
    let isSelected: Bool
    var isHovered = false

    var body: some View {
        if isSelected {
            TUFFGlassPill(cornerRadius: SidebarMetrics.rowRadius, isHovered: isHovered)
        } else {
            RoundedRectangle(cornerRadius: SidebarMetrics.rowRadius, style: .continuous)
                .fill(isHovered ? Color.primary.opacity(0.06) : .clear)
        }
    }
}

/// Spacing shared by every sidebar element, so the brand mark, the row icons,
/// the chat titles and the footer all start on one line.
private enum SidebarMetrics {
    /// From the sidebar's edge to a row's highlight.
    static let edgeInset: CGFloat = 10
    /// From a row's highlight to its content.
    static let rowInset: CGFloat = 10
    static let rowRadius: CGFloat = 10
}

private struct SidebarDestinationRow: View {
    let item: AppDestination
    let isSelected: Bool
    let isBusy: Bool
    let select: () -> Void
    @State private var isHovered = false

    var body: some View {
        Button(action: select) {
            HStack(spacing: 9) {
                Label(item.title, systemImage: item.systemImage).appFont(.body)
                Spacer(minLength: 0)
                if isBusy { ProgressView().controlSize(.mini) }
            }
            .padding(.horizontal, SidebarMetrics.rowInset)
            .frame(minHeight: 34)
            .background(SidebarSelection(isSelected: isSelected, isHovered: isHovered))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
        .animation(TUFFMotion.hover, value: isHovered)
        .foregroundStyle(isSelected ? TUFFMacTheme.accentTextColor : .primary)
        .accessibilityIdentifier("navigation.\(item.rawValue)")
        .accessibilityValue(isSelected ? "Selected" : "")
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

/// Keep the native window frame and its controls. Only the toolbar backing
/// is hidden; the page's background continues through the title bar.
struct WindowChromeConfiguration: NSViewRepresentable {
    @Binding var isFullScreen: Bool

    func makeNSView(context: Context) -> ChromeView {
        let view = ChromeView()
        view.fullScreenChanged = { isFullScreen = $0 }
        return view
    }
    func updateNSView(_ view: ChromeView, context: Context) {}

    final class ChromeView: NSView {
        var fullScreenChanged: (Bool) -> Void = { _ in }
        private var escapeMonitor: Any?
        private var settleTask: Task<Void, Never>?

        override func viewWillMove(toWindow newWindow: NSWindow?) {
            super.viewWillMove(toWindow: newWindow)
            NotificationCenter.default.removeObserver(self)
            settleTask?.cancel()
            offersEscapeToButtons(false)
        }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            guard let window else { return }
            window.titlebarAppearsTransparent = true
            window.titleVisibility = .hidden
            window.titlebarSeparatorStyle = .none
            window.styleMask.insert(.fullSizeContentView)
            window.toolbarStyle = .unified
            window.isOpaque = false
            window.backgroundColor = .clear
            // As a change starts, so the window grows and shrinks already laid
            // out for where it is going, and again once it has ended.
            for (name, action) in [
                (NSWindow.willEnterFullScreenNotification, #selector(entersFullScreen)),
                (NSWindow.willExitFullScreenNotification, #selector(leavesFullScreen)),
                (NSWindow.didEnterFullScreenNotification, #selector(settle)),
                (NSWindow.didExitFullScreenNotification, #selector(settle)),
            ] {
                NotificationCenter.default.addObserver(self, selector: action, name: name, object: window)
            }
            settleLater(after: .zero)
        }

        // The toolbar is empty and only gives the title bar its height. In
        // full screen that would come down over the status strip.
        @objc private func entersFullScreen() {
            window?.toolbar?.isVisible = false
            fullScreenChanged(true)
            settleLater(after: .seconds(3))
        }

        // The toolbar can only come back once the change is over, and the
        // window buttons move down with it. They stay out of sight until then
        // and fade in where they belong.
        @objc private func leavesFullScreen() {
            windowButtons.forEach { $0.alphaValue = 0 }
            fullScreenChanged(false)
            settleLater(after: .seconds(3))
        }

        /// Matches everything to where the window really is. Only the window's
        /// delegate, which SwiftUI owns, hears about a change that failed, so
        /// this also runs a while after each one starts.
        private func settleLater(after delay: Duration) {
            settleTask?.cancel()
            settleTask = Task { [weak self] in
                try? await Task.sleep(for: delay)
                if !Task.isCancelled { self?.settle() }
            }
        }

        @objc private func settle() {
            guard let window else { return }
            settleTask?.cancel()
            let isFullScreen = window.styleMask.contains(.fullScreen)
            window.toolbar?.isVisible = !isFullScreen
            offersEscapeToButtons(isFullScreen)
            fullScreenChanged(isFullScreen)
            NSAnimationContext.runAnimationGroup { context in
                context.duration = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion ? 0 : 0.2
                windowButtons.forEach { $0.animator().alphaValue = 1 }
            }
        }

        /// Escape leaves full screen before any button sees it, so it left a
        /// reply running. Offer it to Stop and Cancel buttons first.
        private func offersEscapeToButtons(_ offers: Bool) {
            guard offers else {
                escapeMonitor.map(NSEvent.removeMonitor)
                escapeMonitor = nil
                return
            }
            guard escapeMonitor == nil else { return }
            escapeMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
                guard event.keyCode == 53, let window = self?.window, event.window === window,
                      (window.firstResponder as? NSTextView)?.hasMarkedText() != true,
                      window.contentView?.performKeyEquivalent(with: event) == true else { return event }
                return nil
            }
        }

        private var windowButtons: [NSButton] {
            [.closeButton, .miniaturizeButton, .zoomButton].compactMap { window?.standardWindowButton($0) }
        }
    }
}

struct AppWorkspaceView: View {
    let destination: AppDestination
    @Binding var settingsSection: AppSettingsSection
    let select: (AppDestination) -> Void
    let model: AppModel
    let backgroundAPI: AppBackgroundAPIController
    let updateController: AppUpdateController
    let benchmarks: BenchmarkController
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        // A short cross-fade with a few points of rise when switching screens,
        // like a sidebar app's detail pane. Reduce Motion keeps only the fade.
        ZStack {
            workspace
                // Settings and its tabs are one page: moving between them
                // switches the tab, not the whole screen.
                .id(destination == .chat ? "chat" : "settings")
                .transition(reduceMotion
                    ? .opacity
                    : .opacity.combined(with: .offset(y: 6)))
        }
        // Only between Chat and Settings: Settings tabs that are their own
        // destinations (Models, Server, Benchmarks) ran this spring over the
        // whole page on every tab change, which felt slow.
        .animation(TUFFMotion.standard, value: destination == .chat)
        .accessibilityIdentifier("workspace.\(destination.rawValue)")
    }

    @ViewBuilder
    private var workspace: some View {
        Group {
            switch destination {
            case .chat:
                ChatWorkspaceView(model: model, openModels: { select(.models) })
            case .models, .benchmarks, .server, .settings:
                SettingsHubView(
                    tab: SettingsHubTab(destination: destination, section: settingsSection),
                    choose: { tab in
                        if let section = tab.settingsSection { settingsSection = section }
                        select(tab.destination)
                    },
                    model: model,
                    backgroundAPI: backgroundAPI,
                    updateController: updateController,
                    benchmarks: benchmarks)
            }
        }
    }
}

private struct ChatWorkspaceView: View {
    let model: AppModel
    let openModels: () -> Void
    @State private var conversationChromeHeight: CGFloat = 0
    @Environment(\.windowSidebarIsHidden) private var sidebarIsHidden
    @Environment(\.windowIsFullScreen) private var isFullScreen
    @State private var transcriptWidth: CGFloat = 0
    @State private var frozenTranscriptWidth: CGFloat?
    /// The message box's latest height while the sidebar slides, applied
    /// once it settles.
    @State private var heldChromeHeight: CGFloat?

    var body: some View {
        primaryContent
            .frame(
                minWidth: AppWindowLayout.detailMinimumWidth,
                maxWidth: .infinity,
                maxHeight: .infinity)
            .overlay(alignment: .top) {
                StatusHUDView(model: model)
            }
            .ignoresSafeArea(.container, edges: .top)
            .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { transcriptWidth = $0 }
            .onChange(of: sidebarIsHidden) { _, _ in
                if frozenTranscriptWidth == nil { frozenTranscriptWidth = transcriptWidth }
            }
            .task(id: sidebarIsHidden) {
                guard frozenTranscriptWidth != nil else { return }
                do { try await Task.sleep(for: .milliseconds(260)) }
                catch { return }
                var settle = Transaction()
                settle.disablesAnimations = true
                withTransaction(settle) {
                    frozenTranscriptWidth = nil
                    if let held = heldChromeHeight { conversationChromeHeight = held }
                    heldChromeHeight = nil
                }
            }
    }

    private var primaryContent: some View {
        Group {
            if model.requiresModelInstallation {
                ModelInstallView(model: model)
                    .padding(.top, StatusHUDView.topClearance(fullScreen: isFullScreen))
            } else {
                conversationView
            }
        }
    }

    private var conversationView: some View {
        GeometryReader { geometry in
            ZStack(alignment: .bottom) {
                if model.hasOutputTranscript {
                    // Runs under the glass composer, which floats over it.
                    // While the sidebar slides, held at the width it had so
                    // the text re-wraps once at the end, not on every frame.
                    OutputPaneView(model: model, bottomInset: conversationChromeHeight)
                        // The transcript fades smoothly before reaching the
                        // floating status strip, so no text peeks behind it.
                        .mask(alignment: .top) {
                            VStack(spacing: 0) {
                                Color.clear.frame(height: StatusHUDView.top(collapsed: sidebarIsHidden, fullScreen: isFullScreen) + StatusHUDView.stripHeight)
                                LinearGradient(colors: [.clear, .black], startPoint: .top, endPoint: .bottom)
                                    .frame(height: 56)
                                Color.black
                            }
                            .animation(TUFFMotion.sidebar, value: sidebarIsHidden)
                        }
                        .frame(width: frozenTranscriptWidth, alignment: .leading)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .clipped()
                        .transition(.opacity)
                } else if conversationChromeHeight > 0 {
                    OutputPaneView(model: model)
                        .padding(.top, StatusHUDView.topClearance(fullScreen: isFullScreen))
                        .frame(height: max(0, geometry.size.height - conversationChromeHeight))
                        .frame(maxHeight: .infinity, alignment: .top)
                        .transition(.opacity)
                }

                conversationChrome
                    .background {
                        GeometryReader { chromeGeometry in
                            Color.clear.preference(
                                key: ConversationChromeHeightKey.self,
                                value: chromeGeometry.size.height)
                        }
                    }
            }
            // The first message, a new chat, and moving between an empty
            // chat and one with messages fade across rather than cut.
            .animation(TUFFMotion.standard, value: model.hasOutputTranscript)
            .onPreferenceChange(ConversationChromeHeightKey.self) { height in
                // Held while the sidebar slides: the message box re-wrapping
                // at each width changed the space under the conversation on
                // every frame, and the view re-pinned to the bottom each time.
                guard height > 0 else { return }
                guard frozenTranscriptWidth == nil else { heldChromeHeight = height; return }
                var transaction = Transaction()
                transaction.disablesAnimations = true
                withTransaction(transaction) { conversationChromeHeight = height }
            }
        }
    }

    private var conversationChrome: some View {
        VStack(spacing: 10) {
            // Not just an empty prompt box: a message that is so far only an
            // attached file is still a message being written, and offering
            // "try one of these instead" over it reads as a dead end.
            if !model.hasComposedInput && model.showPromptExamples && !model.isRunning {
                PromptExamplesView { preset in model.promptText = preset.prompt }
            }
            ModelActionBanner(model: model)
            PromptComposerView(model: model, openModels: openModels)
        }
        .padding(.horizontal, StatusHUDView.contentInset)
        .padding(.bottom, StatusHUDView.contentInset)
        .animation(TUFFMotion.standard, value: model.hasComposedInput)
        .animation(TUFFMotion.standard, value: model.showPromptExamples)
        .animation(TUFFMotion.standard, value: model.presentation.conversationAction)
        .animation(TUFFMotion.standard, value: model.presentation.conversationNotice)
    }
}

private struct ModelsWorkspaceView: View {
    let model: AppModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                WorkspaceTitle(
                    title: "Models")
                ModelLibraryColumnsView(model: model)
            }
            .workspaceColumn()
        }
        .workspacePageChrome()
    }
}

/// The tabs of the Settings page. Models, Server and Benchmarks are their
/// own destinations (the Navigate menu and its shortcuts still open them),
/// shown here as tabs; the rest are the app's settings sections.
enum SettingsHubTab: Hashable, Identifiable, CaseIterable {
    case general, models, generation, tools, providers, server, benchmarks, advanced

    var id: Self { self }

    init(destination: AppDestination, section: AppSettingsSection) {
        switch destination {
        case .models: self = .models
        case .server: self = .server
        case .benchmarks: self = .benchmarks
        case .chat, .settings:
            switch section {
            case .general: self = .general
            case .models: self = .generation
            case .search: self = .tools
            case .providers: self = .providers
            case .advanced: self = .advanced
            }
        }
    }

    var destination: AppDestination {
        switch self {
        case .models: .models
        case .server: .server
        case .benchmarks: .benchmarks
        case .general, .generation, .tools, .providers, .advanced: .settings
        }
    }

    var settingsSection: AppSettingsSection? {
        switch self {
        case .general: .general
        case .generation: .models
        case .tools: .search
        case .providers: .providers
        case .advanced: .advanced
        case .models, .server, .benchmarks: nil
        }
    }

    var title: String {
        switch self {
        case .models: AppDestination.models.title
        case .server: AppDestination.server.title
        case .benchmarks: AppDestination.benchmarks.title
        default: settingsSection!.title
        }
    }

    var systemImage: String {
        switch self {
        case .models: AppDestination.models.systemImage
        case .server: AppDestination.server.systemImage
        case .benchmarks: AppDestination.benchmarks.systemImage
        default: settingsSection!.systemImage
        }
    }
}

private struct SettingsHubView: View {
    @Environment(\.windowSidebarIsHidden) private var sidebarIsHidden
    let tab: SettingsHubTab
    let choose: (SettingsHubTab) -> Void
    let model: AppModel
    let backgroundAPI: AppBackgroundAPIController
    let updateController: AppUpdateController
    let benchmarks: BenchmarkController

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            WorkspaceTitle(
                title: "Settings")
                .workspaceColumn()
                .padding(.bottom, -TUFFDesign.Space.xl)
            TUFFTabBar(
                tabs: SettingsHubTab.allCases,
                selection: Binding(get: { tab }, set: { choose($0) }),
                title: \.title,
                systemImage: \.systemImage)
                .padding(.horizontal, TUFFDesign.Space.page)
                .padding(.top, TUFFDesign.Space.md)
                .padding(.bottom, TUFFDesign.Space.xs)
            content
                .environment(\.workspaceEmbedded, true)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                // Content fades out under the tab bar instead of being cut off.
                .mask {
                    VStack(spacing: 0) {
                        LinearGradient(colors: [.clear, .black], startPoint: .top, endPoint: .bottom)
                            .frame(height: TUFFDesign.Space.sm)
                        Color.black
                    }
                }
                .id(tab)
                .transition(.opacity)
        }
        // A quick crossfade between tabs; the spring was too slow here.
        .animation(.easeOut(duration: 0.15), value: tab)
        // The title, the tabs and the page move as one when the sidebar
        // opens or closes; the tab bar used to jump while the title glided.
        .animation(TUFFMotion.sidebar, value: sidebarIsHidden)
        .workspacePageChrome()
    }

    @ViewBuilder private var content: some View {
        switch tab {
        case .models: ModelsWorkspaceView(model: model)
        case .server: ServerWorkspaceView(model: model, controller: backgroundAPI)
        case .benchmarks: BenchmarksWorkspaceView(model: model, controller: benchmarks)
        default:
            AppSettingsView(model: model, updateController: updateController,
                            section: tab.settingsSection ?? .general)
        }
    }
}

/// The column every workspace page lays its content in: left-aligned, the
/// page inset on every side, and the same distance from the window's top as
/// the chat's status strip. Used by each page so their titles and cards line
/// up when switching between them.
struct WorkspaceColumn: ViewModifier {
    var maxWidth: CGFloat
    @Environment(\.windowSidebarIsHidden) private var sidebarIsHidden
    @Environment(\.workspaceEmbedded) private var embedded

    func body(content: Content) -> some View {
        content
            .frame(maxWidth: maxWidth, alignment: .leading)
            .padding(.horizontal, TUFFDesign.Space.page)
            // With the sidebar collapsed, the title moves below the sidebar
            // toggle, which sits under the traffic lights.
            // Collapsed, the title clears the title bar row, where the
            // sidebar toggle sits beside the traffic lights.
            .padding(.top, embedded ? TUFFDesign.Space.sm
                     : sidebarIsHidden ? 60 : TUFFDesign.Space.page)
            .padding(.bottom, TUFFDesign.Space.xl)
            .frame(maxWidth: .infinity, alignment: .leading)
            // Moves on the sidebar's own curve, so the title travels with
            // the column instead of jumping when it starts.
            .animation(TUFFMotion.sidebar, value: sidebarIsHidden)
    }
}

extension View {
    /// Full width by default: a capped column left a dead band beside it,
    /// most of the window once the sidebar was collapsed.
    func workspaceColumn(maxWidth: CGFloat = .infinity) -> some View {
        modifier(WorkspaceColumn(maxWidth: maxWidth))
    }

    /// A page's scroll view runs to the top of the window, as the chat does;
    /// the column's own top padding keeps the title clear of it.
    func workspacePageChrome() -> some View {
        modifier(WorkspacePageChrome())
    }
}

private struct WorkspacePageChrome: ViewModifier {
    @Environment(\.workspaceEmbedded) private var embedded

    func body(content: Content) -> some View {
        if embedded {
            content.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        } else {
            content
                .ignoresSafeArea(.container, edges: .top)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                .tuffPageBackground()
        }
    }
}

struct WorkspaceTitle: View {
    let title: String
    let subtitle: String?

    init(title: String, subtitle: String? = nil) {
        self.title = title
        self.subtitle = subtitle
    }
    @Environment(\.workspaceEmbedded) private var embedded

    var body: some View {
        if !embedded { titleBlock }
    }

    private var titleBlock: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title)
                .appFont(.largeTitle.bold())
                .accessibilityAddTraits(.isHeader)
                .accessibilityHeading(.h1)
            if let subtitle, !subtitle.isEmpty {
                Text(subtitle)
                    .appFont(.callout)
                    .foregroundStyle(TUFFDesign.secondaryTextColor)
            }
        }
        .accessibilityElement(children: .contain)
    }
}

private struct ConversationChromeHeightKey: PreferenceKey {
    static let defaultValue: CGFloat = 0

    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

/// The desktop behind the window, blurred. Held active so it does not dim
/// when TUFF is not the frontmost app.
private struct WindowBlurView: NSViewRepresentable {
    var material: NSVisualEffectView.Material

    func makeNSView(context: Context) -> NSVisualEffectView {
        let view = NSVisualEffectView()
        view.material = material
        view.blendingMode = .behindWindow
        view.state = .active
        return view
    }

    func updateNSView(_ view: NSVisualEffectView, context: Context) {
        view.material = material
        view.state = .active
    }
}

private struct InvisibleToolbarItem: ToolbarContent {
    var body: some ToolbarContent {
        if #available(macOS 26, *) {
            ToolbarItem(placement: .primaryAction) { Color.clear.frame(width: 1, height: 1) }
                .sharedBackgroundVisibility(.hidden)
        } else {
            ToolbarItem(placement: .primaryAction) { Color.clear.frame(width: 1, height: 1) }
        }
    }
}

/// Top-left / sidebar top-right controls: Settings gear beside the sidebar
/// toggle in matching glass circle style.
struct SidebarHeaderButtons: View {
    let collapsed: Bool
    let isFullScreen: Bool
    let besideStrip: Bool
    let sidebarWidth: CGFloat
    let settingsActive: Bool
    let settingsBusy: Bool
    let toggleSidebar: () -> Void
    let toggleSettings: () -> Void
    @State private var sidebarHovered = false
    @State private var settingsHovered = false

    static let panelInset = AppWindowLayout.sidebarPanelInset
    private static let titlebarInset: CGFloat = 23.5
    static let openSize: CGFloat = 30
    /// Lines the 32 pt brand mark, which has 10 pt above it, up with the
    /// buttons' centre.
    static let fullScreenBrandTop = panelInset + titlebarInset - 32 / 2 - 10
    static let collapsedSize = StatusHUDView.stripHeight
    static let spacing: CGFloat = 6
    static let collapsedPairWidth = collapsedSize * 2 + spacing

    var body: some View {
        let size = collapsed && besideStrip ? Self.collapsedSize : Self.openSize
        let openRightEdge = Self.panelInset + sidebarWidth - Self.titlebarInset + Self.openSize / 2
        let openY = Self.panelInset + Self.titlebarInset - Self.openSize / 2
        let pairWidth = size * 2 + Self.spacing
        HStack(spacing: Self.spacing) {
            Button(action: toggleSettings) {
                ZStack {
                    if settingsBusy {
                        ProgressView().controlSize(.small)
                    } else {
                        Image(systemName: "gearshape")
                            .appFont(.body.weight(.medium))
                    }
                }
                .foregroundStyle((settingsActive || settingsHovered) ? AnyShapeStyle(.primary) : AnyShapeStyle(TUFFDesign.secondaryTextColor))
                .frame(width: size, height: size)
                .floatingChatHeader(Circle())
                .contentShape(Circle())
                .tuffLift(settingsHovered ? 1.05 : 1)
            }
            .buttonStyle(.plain)
            .onHover { settingsHovered = $0 }
            .animation(TUFFMotion.hover, value: settingsHovered)
            .help(settingsActive ? "Back to Chat" : "Settings (⌘,)")
            .accessibilityLabel("Settings")
            .accessibilityAddTraits(settingsActive ? .isSelected : [])

            Button(action: toggleSidebar) {
                Image(systemName: "sidebar.left")
                    .appFont(.body.weight(.medium))
                    .foregroundStyle(sidebarHovered ? AnyShapeStyle(.primary) : AnyShapeStyle(TUFFDesign.secondaryTextColor))
                    .frame(width: size, height: size)
                    .floatingChatHeader(Circle())
                    .contentShape(Circle())
                    .tuffLift(sidebarHovered ? 1.05 : 1)
            }
            .buttonStyle(.plain)
            .onHover { sidebarHovered = $0 }
            .keyboardShortcut("s", modifiers: [.control, .command])
            .animation(TUFFMotion.hover, value: sidebarHovered)
            .help("Show or Hide Sidebar (⌃⌘S)")
            .accessibilityLabel(collapsed ? "Show sidebar" : "Hide sidebar")
        }
        .padding(.top, collapsed && besideStrip
                  ? StatusHUDView.top(collapsed: true, fullScreen: isFullScreen) + (StatusHUDView.stripHeight - size) / 2
                  : openY)
        .padding(.leading, collapsed ? (besideStrip || isFullScreen ? StatusHUDView.contentInset : 110)
                  : openRightEdge - pairWidth)
    }
}
