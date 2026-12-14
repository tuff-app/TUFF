import AppKit

/// Decides whether closing a window should quit the app. Closing the TUFF
/// window quits, as the red button promises. AppKit's "last window closed"
/// check doesn't do this reliably: the About panel, Sparkle's windows and
/// SwiftUI's hidden backing windows can each count as a window that's still
/// open.
enum MainWindowClosePolicy {
    /// The id of the app's `Window` scene.
    static let mainWindowID = "main"

    struct WindowTraits: Equatable {
        var identifier: String?
        var isPanel = false
        var isSheet = false
        var canBecomeMain = true
        /// On screen or in the Dock. A minimized window is still open.
        var isOpen = true
    }

    static func quitsApp(closing: WindowTraits, remaining: [WindowTraits]) -> Bool {
        guard isPrimary(closing) else { return false }
        if isMainWindow(closing) { return true }
        // Any other window, such as one Sparkle opened, quits only when it
        // was the last one open, so closing an update window never takes the
        // TUFF window with it.
        return !remaining.contains { isPrimary($0) && $0.isOpen }
    }

    /// SwiftUI names a `Window` scene's window after its id, and a
    /// `WindowGroup`'s after its id plus a suffix.
    static func isMainWindow(_ window: WindowTraits) -> Bool {
        guard let identifier = window.identifier else { return false }
        return identifier == mainWindowID || identifier.hasPrefix(mainWindowID + "-")
    }

    private static func isPrimary(_ window: WindowTraits) -> Bool {
        !window.isPanel && !window.isSheet && window.canBecomeMain
    }
}

extension MainWindowClosePolicy.WindowTraits {
    @MainActor init(_ window: NSWindow) {
        self.init(
            identifier: window.identifier?.rawValue,
            isPanel: window is NSPanel,
            isSheet: window.isSheet || window.sheetParent != nil,
            canBecomeMain: window.canBecomeMain,
            isOpen: window.isVisible || window.isMiniaturized)
    }
}
