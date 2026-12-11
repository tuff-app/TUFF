import AppKit
import Foundation
import Testing
import TUFFModelCatalog
@testable import TUFFMacPresentation

@Suite struct AboutPanelPresentationTests {
    @Test func packagedBundleVersionWins() {
        let content = AboutPanelPresentation.content(
            infoDictionary: ["CFBundleShortVersionString": "0.4.2"])
        #expect(content.shortVersion == "0.4.2")
        #expect(content.applicationName == "TUFF")
    }

    @Test func cloneBuildFallsBackToTheCompiledVersion() {
        #expect(AboutPanelPresentation.fallbackShortVersion == TUFFVersion.current)
        #expect(AboutPanelPresentation.shortVersion(infoDictionary: nil)
            == AboutPanelPresentation.fallbackShortVersion)
        #expect(AboutPanelPresentation.shortVersion(infoDictionary: [:])
            == AboutPanelPresentation.fallbackShortVersion)
    }

    @Test(arguments: ["", "   ", "\n"])
    func blankBundleVersionFallsBack(value: String) {
        #expect(AboutPanelPresentation.shortVersion(
            infoDictionary: ["CFBundleShortVersionString": value])
            == AboutPanelPresentation.fallbackShortVersion)
    }

    @MainActor
    @Test func creditsLinkToTheLicenseAndTheRepository() {
        let credits = AboutPanelPresentation.credits()
        let text = credits.string
        #expect(text.contains("Apache License 2.0"))
        #expect(text.contains(AboutPanelPresentation.repositoryLinkText))

        var links: [URL] = []
        credits.enumerateAttribute(.link,
                                   in: NSRange(location: 0, length: credits.length)) { value, _, _ in
            if let url = value as? URL { links.append(url) }
        }
        #expect(links.count == 2)
        #expect(links.contains(AboutPanelPresentation.repositoryURL))
    }
}
