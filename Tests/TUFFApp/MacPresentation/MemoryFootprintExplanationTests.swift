import Foundation
import Testing
@testable import TUFFMacPresentation

@MainActor
@Suite struct MemoryFootprintExplanationTests {
    private static let chargedBytes: UInt64 = 168_296_448
    private static let fileBytes: UInt64 = 9_400_000_000

    @Test func theExplanationGivesTheTotalThenBothParts() {
        let text = MemoryFootprintExplanation.text(chargedBytes: Self.chargedBytes,
                                                   modelFileBytes: Self.fileBytes)
        #expect(text == """
            \(MetricFormat.memory(Self.chargedBytes + Self.fileBytes)) in RAM for the model.

            \(MetricFormat.memory(Self.fileBytes)) is the model's weights and experts \
            in the file cache. Activity Monitor lists these under Cached Files, \
            and macOS can free them when another app needs the memory.

            \(MetricFormat.memory(Self.chargedBytes)) is charged to TUFF itself: \
            the KV cache, working buffers and expert slots.
            """)
    }

    @Test func anUnmeasuredModelSaysSoInsteadOfATotal() {
        let text = MemoryFootprintExplanation.text(chargedBytes: Self.chargedBytes,
                                                   modelFileBytes: nil)
        #expect(text.hasPrefix("\(MetricFormat.memory(Self.chargedBytes)) is charged to TUFF"))
        #expect(text.contains("still being measured"))
        #expect(!text.contains("in RAM for the model"))
    }

    @Test func beforeTheFirstReplyTheWeightsAreTheTotal() {
        let text = MemoryFootprintExplanation.text(chargedBytes: nil, modelFileBytes: Self.fileBytes)
        #expect(text.hasPrefix("\(MetricFormat.memory(Self.fileBytes)) in RAM for the model."))
        #expect(text.hasSuffix("is added once the model has answered."))
    }
}
