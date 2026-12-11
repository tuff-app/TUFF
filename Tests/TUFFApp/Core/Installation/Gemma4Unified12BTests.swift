import Testing
import TUFFModelCatalog
@testable import TUFFEngine

/// Architecture facts transcribed from the pinned 12B QAT checkpoint. These
/// are execution semantics, not display metadata: a wrong KV shape, layer mask,
/// or vision graph can load successfully and still produce invalid output.
@Suite struct Gemma4Unified12BTests {
    @Test func unifiedVisionContractIsDistinctFromLegacyGemma() {
        let vision = VisionConfig(family: .gemma4, modelVariant: .gemma4_12B_QAT)
        #expect(vision.architecture == .gemma4Unified12B)
        #expect(vision.patchSize == 48)
        #expect(vision.patchDimension == 6_912)
        #expect(vision.maximumPatches == 280)
        #expect(vision.poolingKernel == 1)
        #expect(vision.textHiddenSize == 3_840)
        #expect(vision.numLayers == 0)

        // The E-series vision widths follow their text models.
        let e2b = VisionConfig(family: .gemma4, modelVariant: .gemma4_E2B)
        let e4b = VisionConfig(family: .gemma4, modelVariant: .gemma4_E4B)
        #expect(e2b.textHiddenSize == 1_536)
        #expect(e4b.textHiddenSize == 2_560)
        // Both pinned E-series checkpoints carry the same Gemma vision tower;
        // only their final language projection width differs.
        #expect(e2b.hiddenSize == 768)
        #expect(e4b.hiddenSize == 768)
        #expect(e2b.intermediateSize == 3_072)
        #expect(e4b.intermediateSize == 3_072)
        #expect(e2b.numLayers == 16)
        #expect(e4b.numLayers == 16)
        #expect(e2b.usesESeriesVisionTower)
        #expect(e4b.usesESeriesVisionTower)
        #expect(VisionConfig(
            family: .gemma4, modelVariant: .gemma4_26B_A4B).textHiddenSize == 2_816)
    }
}
