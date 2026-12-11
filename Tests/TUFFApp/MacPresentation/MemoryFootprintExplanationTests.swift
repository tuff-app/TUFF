import Foundation
import Testing
@testable import TUFFMacPresentation

@MainActor
@Suite struct MemoryFootprintExplanationTests {
    private static let chargedBytes: UInt64 = 168_296_448

    @Test func theExplanationIsTheChargedLineAndTheExclusion() {
        let text = MemoryFootprintExplanation.text(chargedBytes: Self.chargedBytes)
        #expect(text == """
            \(MetricFormat.memory(Self.chargedBytes)) charged to the app \u{2014} the KV cache, \
            working buffers, expert slots and staged weights.

            File-backed resident weights and the image tower may be excluded from \
            this footprint. It is not total RAM use. Auto's calculated allocation \
            includes mapped weights and staging. File cache usage is shown in \
            Activity Monitor > Memory > Cached Files.
            """)
    }

    @Test func anUnsampledFootprintStillExplainsTheExclusion() {
        let text = MemoryFootprintExplanation.text(chargedBytes: nil)
        #expect(text.hasPrefix("\u{2014} charged to the app"))
        #expect(text.contains(MemoryFootprintExplanation.exclusionNote))
    }
}
