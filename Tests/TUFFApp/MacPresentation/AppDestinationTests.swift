import Testing
@testable import TUFFMacPresentation

@Suite struct AppDestinationTests {
    @Test func everyDestinationHasAUniqueSymbolAndIdentifier() {
        let destinations = AppDestination.allCases

        #expect(Set(destinations.map(\.id)).count == destinations.count)
        #expect(Set(destinations.map(\.systemImage)).count == destinations.count)
        #expect(destinations.map(\.keyboardShortcut) == ["1", "2", "3", "4", "5"])
        #expect(Set(destinations.map(\.keyboardShortcut)).count == destinations.count)
    }

    @Test func minimumWindowFitsTheSidebarAndChatDetail() {
        #expect(AppWindowLayout.minimumHorizontalAllowance
            <= AppWindowLayout.minimumWidth)
        #expect(AppWindowLayout.defaultWidth >= AppWindowLayout.minimumWidth)
        #expect(AppWindowLayout.defaultHeight >= AppWindowLayout.minimumHeight)
        #expect(AppWindowLayout.minimumWidth == 640)
        #expect(AppWindowLayout.minimumHeight == 440)
        #expect(AppWindowLayout.sidebarMinimumWidth
            <= AppWindowLayout.sidebarIdealWidth)
        #expect(AppWindowLayout.sidebarIdealWidth
            <= AppWindowLayout.sidebarMaximumWidth)
    }
}
