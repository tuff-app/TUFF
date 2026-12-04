import Testing
@testable import TUFFMacPresentation

@Suite struct AppSettingsSectionTests {
    @Test func settingsSectionsStayCompactAndDistinct() {
        let sections = AppSettingsSection.allCases

        #expect(sections == [.general, .models, .search, .providers, .advanced])
        #expect(sections.map(\.title) == ["General", "Generation", "Tools", "Providers", "Advanced"])
        #expect(Set(sections.map(\.systemImage)).count == sections.count)
    }
}
