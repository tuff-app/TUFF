import TUFFAppCore
import TUFFMacPresentation
import SwiftUI

struct ModelStatusBadge: View {
    let model: AppModel

    var body: some View {
        HStack(spacing: 6) {
            if model.usesLocalRuntime { statusDot }
            Text(model.selectedModelName)
                .appFont(.callout.weight(.semibold))
                .lineLimit(1)
                .help(model.usesLocalRuntime ? model.installDescriptor.repoID : model.selectedModelName)
                .accessibilityLabel("Model")
                .accessibilityValue(model.usesLocalRuntime ? model.installDescriptor.repoID
                    : [model.selectedModelName, model.selectedRemoteLabel].compactMap { $0 }.joined(separator: ", "))
            if let label = model.selectedRemoteLabel {
                RemoteModelTag(text: label)
            }
        }
    }

    /// One dot whose color eases between states instead of being swapped.
    private var statusDot: some View {
        Circle()
            .fill(dotColor)
            .frame(width: 8, height: 8)
            .animation(TUFFMotion.standard, value: model.presentation.severity)
            .accessibilityHidden(true)
    }

    private var dotColor: Color {
        switch model.presentation.severity {
        case .neutral: .gray
        // Working, not failing: the same purple the phase label and the send
        // button use, rather than a caution colour for an ordinary load.
        case .active: TUFFMacTheme.accentTextColor
        case .warning: TUFFMacTheme.accentTextColor
        case .success: TUFFDesign.successColor
        case .error: TUFFMacTheme.accentTextColor
        }
    }
}

/// The small label beside a remote model's name, so it is always clear that
/// messages to it leave this Mac (or go to another app on it).
struct RemoteModelTag: View {
    let text: String

    var body: some View {
        Label(text, systemImage: "network")
            .appFont(.caption2.weight(.medium))
            .foregroundStyle(TUFFDesign.secondaryTextColor)
            .lineLimit(1)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(.quaternary, in: Capsule())
            .help("Messages to this model are sent to the provider, not run by TUFF.")
            .accessibilityHidden(true)
    }
}
