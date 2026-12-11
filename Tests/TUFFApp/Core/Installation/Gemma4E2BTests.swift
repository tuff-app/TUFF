import Testing
import TUFFModelCatalog
@testable import TUFFEngine

/// Gemma 4 E2B, transcribed from the pinned checkpoint's `config.json`.
///
/// The transcription method was validated by running it against E4B and
/// comparing the result to the `gemma4_E4B` entry the runtime already generates
/// correct output from — every field matched, the layer mask included. These
/// tests pin the parts of E2B that a careless edit could silently get wrong.
@Suite struct Gemma4E2BTests {
    private var config: ArchConfig { .gemma4_E2B }

    /// `use_double_wide_mlp` is not a whole-model property. E2B's first 15
    /// layers hold a 6,144-wide MLP and its last 20 hold a 12,288-wide one.
    /// Sizing every layer from `intermediateSize` rejected the real checkpoint
    /// at layer 15 with an affine metadata mismatch.
    @Test func theLastTwentyLayersAreTwiceAsWide() {
        #expect(config.doubleWideFFNFromLayer == 15)
        #expect(config.ffnIntermediateSize(layer: 0) == 6_144)
        #expect(config.ffnIntermediateSize(layer: 14) == 6_144)
        #expect(config.ffnIntermediateSize(layer: 15) == 12_288)
        #expect(config.ffnIntermediateSize(layer: 34) == 12_288)
        // Scratch is shared across layers, so it is sized for the widest.
        #expect(config.maxFFNIntermediateSize == 12_288)

        // Every other model keeps one width throughout, and must be untouched.
        for config in [ArchConfig.gemma4_E4B, .gemma4_26B_A4B, .qwen36_35B_A3B] {
            #expect(config.doubleWideFFNFromLayer == nil)
            #expect(config.maxFFNIntermediateSize == config.intermediateSize)
            #expect(config.ffnIntermediateSize(layer: 0) == config.intermediateSize)
            #expect(config.ffnIntermediateSize(layer: config.numLayers - 1)
                    == config.intermediateSize)
        }
    }

    /// Every catalogue source is pinned to a commit and an index digest, and
    /// no two models may share either.
    @Test func thePinIsCompleteAndUnique() {
        let source = TUFFModelCatalog.model(id: .gemma4_E2B)?.source
        #expect(source?.revision.count == 40)
        #expect(source?.sourceIndexSHA256.count == 64)
        let digests = TUFFModelCatalog.all.map(\.source.sourceIndexSHA256)
        #expect(Set(digests).count == digests.count)
    }
}
