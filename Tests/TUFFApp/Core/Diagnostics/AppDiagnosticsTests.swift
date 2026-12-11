import Testing
@testable import TUFFAppCore

@Suite struct AppDiagnosticsTests {
    @Test func requestStartTTFTAddsPrefillAndPostPrefillWait() {
        let diagnostics = AppDiagnostics(
            generatedTokens: 1,
            stopReason: .eos,
            prefillSeconds: 1.25,
            timeToFirstTokenSeconds: 0.5,
            decodeSeconds: 0.75,
            tokensPerSecond: 1.0,
            peakMemoryBytes: nil,
            runtimeOptions: AppRuntimeOptions())

        #expect(diagnostics.requestStartTimeToFirstTokenSeconds == 1.75)

        // Nil when either side is missing.
        let missingPrefill = AppDiagnostics(
            generatedTokens: 1,
            stopReason: .eos,
            prefillSeconds: nil,
            timeToFirstTokenSeconds: 0.5,
            decodeSeconds: 0.75,
            tokensPerSecond: 1.0,
            peakMemoryBytes: nil,
            runtimeOptions: AppRuntimeOptions())
        let missingFirstToken = AppDiagnostics(
            generatedTokens: 0,
            stopReason: .cancelled,
            prefillSeconds: 1.25,
            timeToFirstTokenSeconds: nil,
            decodeSeconds: 0,
            tokensPerSecond: 0,
            peakMemoryBytes: nil,
            runtimeOptions: AppRuntimeOptions())

        #expect(missingPrefill.requestStartTimeToFirstTokenSeconds == nil)
        #expect(missingFirstToken.requestStartTimeToFirstTokenSeconds == nil)
    }

    @Test func prefillRateUsesPromptTokensAndPrefillDuration() {
        var diagnostics = AppDiagnostics(
            generatedTokens: 1,
            stopReason: .eos,
            promptTokenCount: 20,
            prefillSeconds: 6.17,
            timeToFirstTokenSeconds: 0.5,
            decodeSeconds: 0.75,
            tokensPerSecond: 1.0,
            peakMemoryBytes: nil,
            runtimeOptions: AppRuntimeOptions())

        #expect(abs((diagnostics.prefillTokensPerSecond ?? 0) - 3.241491) < 0.000001)

        diagnostics.cachedPromptTokens = 10
        #expect(abs((diagnostics.prefillTokensPerSecond ?? 0) - 1.620746) < 0.000001)
        diagnostics.cachedPromptTokens = 20
        #expect(diagnostics.prefillTokensPerSecond == nil)
        diagnostics.cachedPromptTokens = nil
        diagnostics.promptTokenCount = 0
        #expect(diagnostics.prefillTokensPerSecond == nil)
        diagnostics.promptTokenCount = 20
        diagnostics.prefillSeconds = 0
        #expect(diagnostics.prefillTokensPerSecond == nil)
        diagnostics.prefillSeconds = .nan
        #expect(diagnostics.prefillTokensPerSecond == nil)
    }
}
