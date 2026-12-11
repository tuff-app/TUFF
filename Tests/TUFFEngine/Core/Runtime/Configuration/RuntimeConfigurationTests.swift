import Testing
@testable import TUFFEngine

@Suite struct RuntimeConfigurationTests {
    @Test func retainedControlsReachTypedRuntime() {
        let runtime = RuntimeConfiguration(
            expertCacheSlots: 32,
            expertCachePolicy: .lru,
            rdadvisePolicy: .adaptive,
            prefillEnabled: false,
            prefillChunkTokens: 64,
            prefillAttentionPath: .causalTiled,
            forceLogitsHead: true)
        #expect(runtime.expertCacheSlots == 32)
        #expect(runtime.modelExpertCachePolicy == .lru)
        #expect(runtime.rdadviseEnabled)
        #expect(runtime.prefillConfig == .off)
        #expect(runtime.prefillAttentionPath == .causalTiled)
        #expect(runtime.headPath == .logits)

        // With prefill left on, the chunk size reaches the prefill config.
        let chunked = RuntimeConfiguration(prefillChunkTokens: 64)
        #expect(chunked.prefillConfig.mode == .chunked)
        #expect(chunked.prefillConfig.chunkTokens == 64)
    }
}
