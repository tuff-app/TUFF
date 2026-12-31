import SwiftUI
import TUFFAppCore
import TUFFMacPresentation

/// Proposed file edits waiting in Review Changes mode. Each file shows its
/// diff inline and is applied or discarded on its own, or all together.
struct WorkspaceChangesView: View {
    let model: AppModel
    @State private var applyError: String?

    private var edits: [AppWorkspaceEdit] { model.workspaceEdits }
    private var isBusy: Bool { model.isSelectedConversationRunning }
    private var canApplyAll: Bool { edits.allSatisfy(model.canApplyWorkspaceEdit) }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            ForEach(edits) { edit in
                WorkspaceEditSection(
                    edit: edit, isBusy: isBusy, isOnly: edits.count == 1,
                    canApply: model.canApplyWorkspaceEdit(edit),
                    resolve: { apply in resolve([edit], apply: apply) })
                    .tuffTransition(.opacity.combined(with: .move(edge: .top)))
            }
            if let applyError {
                Label(applyError, systemImage: "exclamationmark.triangle.fill")
                    .appFont(.caption)
                    .foregroundStyle(TUFFMacTheme.accentTextColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(TUFFDesign.Radius.cardPadding)
        .frame(maxWidth: .infinity, alignment: .leading)
        .tuffPanel(radius: TUFFDesign.Radius.card)
        .animation(TUFFMotion.standard, value: edits.map(\.id))
    }

    private var header: some View {
        HStack(spacing: 8) {
            Text("Review changes")
                .appFont(.headline)
                .accessibilityAddTraits(.isHeader)
            Text("\(edits.count) file\(edits.count == 1 ? "" : "s")")
                .appFont(.caption)
                .foregroundStyle(TUFFDesign.secondaryTextColor)
            Spacer(minLength: 8)
            if edits.count > 1 {
                Button("Discard All") { resolve(edits, apply: false) }
                    .buttonStyle(.tuffSecondary)
                    .disabled(isBusy)
                Button("Apply All") { resolve(edits, apply: true) }
                    .buttonStyle(.tuffProminent)
                    .disabled(isBusy || !canApplyAll)
                    .help(canApplyAll ? "" : WorkspaceEditSection.cannotApplyHelp)
            }
        }
        .controlSize(.small)
    }

    private func resolve(_ edits: [AppWorkspaceEdit], apply: Bool) {
        applyError = nil
        for edit in edits {
            do {
                try model.resolveWorkspaceEdit(edit, apply: apply)
            } catch {
                let message = "\(AppFileNameText.safe((edit.path as NSString).lastPathComponent)): \(error)"
                applyError = message
                TUFFAnnouncer.say(message)
                return
            }
        }
        // The card has gone by now, taking VoiceOver's cursor with it.
        let subject = edits.count == 1
            ? AppFileNameText.safe((edits[0].path as NSString).lastPathComponent) : "\(edits.count) files"
        TUFFAnnouncer.say(apply ? "Applied changes to \(subject)" : "Discarded changes to \(subject)")
    }
}

/// One file: a header that folds the diff away, its actions, and the diff.
private struct WorkspaceEditSection: View {
    static let cannotApplyHelp = "Select this workspace and an edit mode to apply."

    let edit: AppWorkspaceEdit
    let isBusy: Bool
    let isOnly: Bool
    let canApply: Bool
    let resolve: (Bool) -> Void
    @State private var isExpanded = true
    @State private var lines: [AppWorkspaceEdit.Line]?

    private var fileName: String { AppFileNameText.safe((edit.path as NSString).lastPathComponent) }
    private var safePath: String { AppFileNameText.safe(edit.path) }
    private var accessibilityTitle: String {
        var parts = [safePath]
        if edit.isDeletion { parts.append("deletes this file") }
        if let lines { parts.append(WorkspaceDiffCounts(lines: lines).spoken) }
        return parts.joined(separator: ", ")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Button {
                    isExpanded.toggle()
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "chevron.right")
                            .appFont(.caption.weight(.semibold))
                            .foregroundStyle(TUFFDesign.secondaryTextColor)
                            .rotationEffect(.degrees(isExpanded ? 90 : 0))
                            .frame(width: 12)
                        Text(fileName)
                            .appFont(.body.weight(.medium))
                            .lineLimit(1)
                            .truncationMode(.middle)
                        if edit.isDeletion {
                            Text("Delete")
                                .appFont(.caption2.weight(.semibold))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(TUFFMacTheme.accentColor.opacity(0.16), in: Capsule())
                                .foregroundStyle(TUFFMacTheme.accentTextColor)
                        }
                        if let lines {
                            WorkspaceDiffCounts(lines: lines)
                        }
                        Spacer(minLength: 8)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(safePath)
                .accessibilityLabel(accessibilityTitle)
                .accessibilityValue(isExpanded ? "Diff shown" : "Diff hidden")

                Button("Discard") { resolve(false) }
                    .buttonStyle(.tuffSecondary)
                    .disabled(isBusy)
                    .accessibilityLabel("Discard \(fileName)")
                // One accent button per card: Apply All leads when there are
                // several files, this Apply when there is one.
                Button(edit.isDeletion ? "Delete" : "Apply") { resolve(true) }
                    .buttonStyle(WorkspaceApplyButtonStyle(prominent: isOnly))
                    .disabled(isBusy || !canApply || (!edit.isDeletion && (lines ?? []).isEmpty))
                    .help(canApply ? "" : Self.cannotApplyHelp)
                    .accessibilityLabel("\(edit.isDeletion ? "Delete" : "Apply") \(fileName)")
            }
            .controlSize(.small)

            if isExpanded {
                WorkspaceDiffWell(lines: lines)
                    .transition(.opacity)
            }
        }
        .animation(TUFFMotion.standard, value: isExpanded)
        .task(id: edit.id) { lines = await Task.detached { [edit] in edit.diff() }.value }
    }
}

private struct WorkspaceDiffCounts: View {
    let lines: [AppWorkspaceEdit.Line]

    private var added: Int { lines.count { $0.kind == .added } }
    private var removed: Int { lines.count { $0.kind == .removed } }
    var spoken: String { "\(added) line\(added == 1 ? "" : "s") added, \(removed) removed" }

    var body: some View {
        HStack(spacing: 6) {
            if added > 0 { Text("+\(added)").foregroundStyle(TUFFMacTheme.accentTextColor) }
            if removed > 0 { Text("−\(removed)").foregroundStyle(TUFFDesign.secondaryTextColor) }
        }
        .appFont(.caption.weight(.medium).monospacedDigit())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(spoken)
    }
}

/// The diff: full-width line highlights, clipped by the well so only its own
/// corners are round.
private struct WorkspaceDiffWell: View {
    static let maximumHeight: CGFloat = 260
    let lines: [AppWorkspaceEdit.Line]?
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: TUFFDesign.Radius.control, style: .continuous)
        Group {
            if let lines = lines.map(Self.trimmed) {
                ScrollView(.vertical) {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        ForEach(lines.indices, id: \.self) { index in
                            lineView(lines[index])
                        }
                    }
                }
                .scrollBounceBehavior(.basedOnSize)
                .frame(maxHeight: Self.maximumHeight)
                .fixedSize(horizontal: false, vertical: lines.count <= 14)
            } else {
                ProgressView()
                    .controlSize(.small)
                    .frame(maxWidth: .infinity, minHeight: 56)
            }
        }
        .background(TUFFDesign.insetColor)
        .clipShape(shape)
        .overlay(shape.strokeBorder(TUFFDesign.hairlineColor, lineWidth: 1))
    }

    /// A file's closing newline reads as an empty last line; it adds a blank
    /// row under the diff without saying anything.
    private static func trimmed(_ lines: [AppWorkspaceEdit.Line]) -> [AppWorkspaceEdit.Line] {
        var lines = lines
        while let last = lines.last, last.kind == .unchanged,
              last.text.trimmingCharacters(in: .whitespaces).isEmpty {
            lines.removeLast()
        }
        return lines
    }

    /// The marker and the wash say which lines change; VoiceOver hears it.
    private static func spoken(_ line: AppWorkspaceEdit.Line) -> String {
        let text = line.text.trimmingCharacters(in: .whitespaces).isEmpty ? "blank line" : line.text
        return switch line.kind {
        case .unchanged: text
        case .added: "Added: \(text)"
        case .removed: "Removed: \(text)"
        case .omitted: "\(text) not shown"
        }
    }

    private func lineView(_ line: AppWorkspaceEdit.Line) -> some View {
        let dark = colorScheme == .dark
        let (marker, wash): (String, Color) = switch line.kind {
        case .unchanged: (" ", .clear)
        case .added: ("+", TUFFMacTheme.accentColor.opacity(dark ? 0.24 : 0.14))
        case .removed: ("−", dark ? .white.opacity(0.07) : .black.opacity(0.05))
        case .omitted: ("⋯", .clear)
        }
        return HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text(marker)
                .foregroundStyle(line.kind == .added ? AnyShapeStyle(TUFFMacTheme.accentTextColor)
                                                     : AnyShapeStyle(TUFFDesign.tertiaryTextColor))
                .frame(width: 10)
                .accessibilityHidden(true)
            Text(line.text.isEmpty ? " " : line.text)
                .foregroundStyle(line.kind == .removed || line.kind == .omitted
                                 ? AnyShapeStyle(TUFFDesign.secondaryTextColor) : AnyShapeStyle(.primary))
                .strikethrough(line.kind == .removed, color: TUFFDesign.tertiaryTextColor)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
        }
        .appFont(.callout.monospaced())
        .padding(.horizontal, 12)
        .padding(.vertical, 2)
        .frame(maxWidth: .infinity, alignment: .leading)
        // One element: selectable text is an element of its own, so a label
        // on it alone had every line read twice.
        .accessibilityElement(children: .ignore)
        .accessibilityAddTraits(.isStaticText)
        .accessibilityLabel(Self.spoken(line))
        // A plain rectangle: highlights meet edge to edge, and the well's
        // clip rounds only the ones at its corners.
        .background { Rectangle().fill(wash) }
    }
}

private struct WorkspaceApplyButtonStyle: ButtonStyle {
    let prominent: Bool

    @ViewBuilder func makeBody(configuration: Configuration) -> some View {
        if prominent {
            TUFFProminentButtonStyle().makeBody(configuration: configuration)
        } else {
            TUFFSecondaryButtonStyle().makeBody(configuration: configuration)
        }
    }
}
