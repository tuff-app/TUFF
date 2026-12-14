import Testing
@testable import TUFFMac

@Suite struct MainWindowClosePolicyTests {
    typealias Traits = MainWindowClosePolicy.WindowTraits

    private let main = Traits(identifier: "main")
    private let sparkle = Traits(identifier: nil)
    private let about = Traits(identifier: nil, isPanel: true, canBecomeMain: false)
    private let hiddenBacking = Traits(identifier: "SwiftUI.backing", isOpen: false)

    @Test func closingTheTUFFWindowQuitsWhateverElseIsOpen() {
        #expect(MainWindowClosePolicy.quitsApp(closing: main, remaining: []))
        #expect(MainWindowClosePolicy.quitsApp(
            closing: main, remaining: [sparkle, about, hiddenBacking]))
        #expect(MainWindowClosePolicy.quitsApp(
            closing: Traits(identifier: "main-AppWindow-1"), remaining: [sparkle]))
    }

    @Test func panelsAndSheetsNeverQuit() {
        #expect(!MainWindowClosePolicy.quitsApp(closing: about, remaining: []))
        #expect(!MainWindowClosePolicy.quitsApp(
            closing: Traits(identifier: "main", isSheet: true), remaining: []))
        #expect(!MainWindowClosePolicy.quitsApp(
            closing: Traits(identifier: "main", isPanel: true), remaining: []))
    }

    @Test func anotherWindowQuitsOnlyWhenItWasTheLastOneOpen() {
        #expect(!MainWindowClosePolicy.quitsApp(closing: sparkle, remaining: [main]))
        #expect(MainWindowClosePolicy.quitsApp(closing: sparkle, remaining: [about, hiddenBacking]))
    }

    @Test func onlyTheMainIDCountsAsTheMainWindow() {
        #expect(!MainWindowClosePolicy.isMainWindow(Traits(identifier: "mainly")))
        #expect(!MainWindowClosePolicy.isMainWindow(Traits(identifier: nil)))
        #expect(MainWindowClosePolicy.isMainWindow(Traits(identifier: "main")))
    }
}
