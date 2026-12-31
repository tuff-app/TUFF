import TUFFAppCore
import TUFFMacPresentation
import SwiftUI

struct StatusHUDView: View {
    let model: AppModel
    @Environment(\.windowSidebarIsHidden) private var sidebarIsHidden
    @Environment(\.windowIsFullScreen) private var isFullScreen
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var ejectTaps = 0
    private let noticeCenter = TUFFNoticeCenter.shared

    /// The transcript's own side margin, so the strip and the messages under
    /// it share a left edge.
    static let contentInset: CGFloat = TUFFDesign.Space.page

    /// The strip's height: its 34 pt row plus 10 pt above and below.
    static let stripHeight: CGFloat = 54
    /// With the sidebar collapsed, the top of the row below the traffic
    /// lights that holds the sidebar toggle and the strip.
    static let collapsedTop: CGFloat = 40
    /// Fixed clearance keeps the first message still when the sidebar moves.
    static func topClearance(fullScreen: Bool) -> CGFloat {
        top(collapsed: true, fullScreen: fullScreen) + stripHeight
    }
    /// Where the strip's top edge sits. Full screen has no traffic lights to
    /// drop below.
    static func top(collapsed: Bool, fullScreen: Bool) -> CGFloat {
        collapsed && !fullScreen ? collapsedTop : contentInset
    }

    var body: some View {
        let collapsed = sidebarIsHidden
        strip
            // Same height whether or not the sidebar is shown. Collapsed, it
            // only moves right to make room for the small sidebar toggle,
            // centred beside it.
            .padding(.top, Self.top(collapsed: collapsed, fullScreen: isFullScreen))
            .padding(.leading, collapsed
                     ? Self.contentInset + SidebarHeaderButtons.collapsedPairWidth + 10
                     : Self.contentInset)
            .padding(.trailing, Self.contentInset)
            .animation(reduceMotion ? nil : TUFFMotion.sidebar, value: collapsed)
            // No surface behind the strip: the transcript scrolls under it,
            // and the glass blurs it.
    }

    private var strip: some View {
        HStack(spacing: 12) {
            ModelStatusBadge(model: model)
            if model.usesLocalRuntime {
                Divider().frame(height: 16)
                PhaseLabel(model: model)
            }
            Spacer(minLength: 12)
            if let notice = noticeCenter.current, notice.compact {
                TUFFStripNotice(notice: notice, center: noticeCenter)
                    .tuffTransition(.offset(x: 12).combined(with: .opacity))
            } else if showsMetrics {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 12) {
                        HUDMetricView(value: rateText, label: "tok/s", animated: !model.isRunning)
                        HUDMetricView(value: tokensText, label: "tokens", animated: !model.isRunning)
                        HStack(spacing: 2) {
                            HUDMetricView(value: memoryText, label: "memory", animated: !model.isRunning)
                                .help(memoryHelp)
                            InfoPopoverButton(subject: "Memory", text: memoryHelp, arrowEdge: .bottom)
                            ejectButton
                        }
                    }
                    .fixedSize(horizontal: true, vertical: false)
                    HStack(spacing: 6) {
                        HUDMetricView(value: rateText, label: "tok/s", animated: !model.isRunning)
                        ejectButton
                    }
                    .fixedSize(horizontal: true, vertical: false)
                    ejectButton
                }
            }
        }
        .frame(maxWidth: .infinity)
        .frame(height: 34)
        // Attached here so they run even while the window holds animations
        // back during a reply.
        .animation(TUFFMotion.standard, value: model.canUnloadModel)
        .animation(TUFFMotion.standard, value: showsMetrics)
        .animation(TUFFMotion.standard, value: noticeCenter.current?.id)
        // The file cache changes while the model sits idle, when no reply is
        // sampling, so the memory figure re-measures on its own.
        .task(id: showsMetrics) {
            while showsMetrics, !Task.isCancelled {
                model.refreshModelMemory()
                try? await Task.sleep(for: .seconds(5))
            }
        }
        .padding(.leading, 18)
        .padding(.trailing, 14)
        .padding(.vertical, 10)
        .floatingChatHeader(Capsule())
    }

    /// Unloading is what actually returns the model's memory, so the control
    /// sits with the memory readout rather than in a menu.
    ///
    /// Clicked, the symbol gives a quick upward bounce and lifts out as the
    /// model unloads; it scales back in when a model is loaded again.
    @ViewBuilder
    private var ejectButton: some View {
        if model.canUnloadModel {
            Button {
                ejectTaps += 1
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.18) { model.unloadModel() }
            } label: {
                Image(systemName: "eject.fill")
                    .imageScale(.small)
                    .symbolEffect(.bounce.up, value: ejectTaps)
                    .symbolEffectsRemoved(reduceMotion)
                    .frame(width: 26, height: 26)
                    .contentShape(Rectangle())
                    .tuffHoverGlass()
            }
            .buttonStyle(.plain)
            .foregroundStyle(TUFFDesign.secondaryTextColor)
            .help("Unload this model and free its memory")
            .accessibilityLabel("Unload model")
            .tuffTransition(.asymmetric(
                insertion: .opacity.combined(with: .scale(scale: 0.6)),
                removal: .opacity.combined(with: .offset(y: -12))))
        }
    }

    private var rateText: String {
        if model.phase == .decode { return MetricFormat.rate(model.liveTokensPerSecond) }
        if let d = model.diagnostics { return MetricFormat.rate(d.tokensPerSecond) }
        return "\u{2014}"
    }

    private var tokensText: String {
        if model.isRunning { return "\(model.liveTokenCount)" }
        if let d = model.diagnostics { return "\(d.generatedTokens)" }
        return "\u{2014}"
    }

    /// Everything the model has in RAM: the inference process's footprint
    /// plus the model's files in the file cache. The footprint alone left out
    /// the mapped weights and cached experts, so a 31 GB model running from
    /// RAM read under 1 GB.
    private var memoryText: String {
        MetricFormat.memory(model.currentModelMemoryBytes)
    }

    private var memoryHelp: String {
        MemoryFootprintExplanation.text(chargedBytes: model.currentProcessMemoryBytes,
                                        modelFileBytes: model.currentModelFileBytes)
    }

    /// Only while a model is loaded: the last reply's numbers would
    /// otherwise linger after an eject.
    private var showsMetrics: Bool {
        model.usesLocalRuntime && (model.loadState.isReady || model.isRunning)
    }
}

private struct PhaseLabel: View {
    let model: AppModel

    var body: some View {
        HStack(spacing: 6) {
            switch content {
            case .loading(let label):
                ProgressView().controlSize(.mini)
                Text(label)
            case .pulse(let label):
                if model.usesLocalRuntime { PulsingDot() }
                RollingText(label)
            case .steady(let label):
                Circle().fill(TUFFMacTheme.accentColor).frame(width: 7, height: 7)
                Text(label).contentTransition(.opacity)
            case .quiet(let label):
                Text(label)
                    .foregroundStyle(TUFFDesign.secondaryTextColor)
                    .contentTransition(.opacity)
            }
        }
        .appFont(.caption.weight(.medium))
        .lineLimit(1)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Model status")
        .accessibilityValue(statusText)
    }

    private enum Content {
        case loading(String)
        case pulse(String)
        case steady(String)
        case quiet(String)
    }

    private var content: Content {
        if model.isAppleSelected {
            return model.isSelectedConversationRunning
                ? .pulse("Generating")
                : .quiet(model.selectedAppleAvailability.label)
        }
        let presentation = model.presentation
        if presentation.showsActivity { return .loading(presentation.label) }
        if model.isRunning && model.phase == .prefill { return .pulse(presentation.label) }
        if model.isRunning && model.phase == .decode { return .steady(presentation.label) }
        return .quiet(presentation.label)
    }

    private var statusText: String {
        switch content {
        case .loading(let label), .pulse(let label), .steady(let label), .quiet(let label):
            label
        }
    }
}

private struct PulsingDot: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Circle()
            .fill(TUFFMacTheme.accentColor)
            .frame(width: 7, height: 7)
            .phaseAnimator(reduceMotion ? [1.0] : [0.4, 1.0]) { dot, opacity in
                dot.opacity(opacity)
            } animation: { _ in
                .easeInOut(duration: 0.7)
            }
    }
}

/// The surface of the controls that float over the top of the transcript.
/// The same card colour and edge as the message box and the sidebar's
/// controls, a little more see-through, over a blur: the messages scrolling
/// underneath show through softly. System glass was tried and came out a
/// milky grey that matched nothing else in either appearance. Reduce
/// Transparency gets the solid card.
extension View {
    func floatingChatHeader<S: Shape>(_ shape: S) -> some View {
        modifier(ChatHeaderSurface(shape: shape))
    }
}

private struct ChatHeaderSurface<S: Shape>: ViewModifier {
    let shape: S
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.colorScheme) private var scheme
    @Environment(\.colorSchemeContrast) private var contrast

    func body(content: Content) -> some View {
        content
            .background {
                if reduceTransparency {
                    shape.fill(TUFFDesign.cardColor)
                } else {
                    shape.fill(.ultraThinMaterial)
                    shape.fill(TUFFDesign.cardColor.opacity(0.75))
                }
            }
            .overlay {
                shape.stroke(TUFFDesign.controlEdge(dark: scheme == .dark, contrast: contrast),
                             lineWidth: 1)
                    .allowsHitTesting(false)
            }
    }
}
