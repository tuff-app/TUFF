import Foundation
import Testing
@testable import TUFFEngine

@Suite struct Gemma4E4BArchitectureTests {
    @Test func perLayerEmbeddingPlanSlicesAndScalesToySignals() {
        let plan = PerLayerEmbeddingPlan(config: .gemma4_E4B)
        #expect(plan.packedWidth == 10_752)
        #expect(plan.packedRange(layer: 0) == 0..<256)
        #expect(plan.packedRange(layer: 41) == 10_496..<10_752)
        #expect(abs(plan.tokenIdentityScale - 16) < 0.000_001)
        #expect(abs(plan.contextProjectionScale - (1 / sqrt(Float(2_560)))) < 0.000_001)

        let token = [Float](repeating: 0.25, count: 256)
        let context = [Float](repeating: -0.5, count: 256)
        let combined = plan.combine(tokenIdentity: token, contextAware: context)
        let expected = (Float(4) - 0.5) / sqrt(Float(2))
        #expect(combined.allSatisfy { abs($0 - expected) < 0.000_001 })
    }

    @Test func sharedKVLayersResolveByAttentionKind() {
        let config = ArchConfig.gemma4_E4B
        #expect(config.firstKVSharedLayer == 24)
        #expect(config.kvSourceLayer(for: 23) == nil)
        #expect(config.kvSourceLayer(for: 24) == 22)
        #expect(config.kvSourceLayer(for: 29) == 23)
        #expect(config.kvSourceLayer(for: 41) == 23)
    }
}
