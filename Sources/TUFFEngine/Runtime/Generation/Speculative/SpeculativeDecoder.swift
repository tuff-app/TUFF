import Foundation
import Metal

public typealias SpeculativeDecodeMode = TUFFInferenceTypes.SpeculativeDecodeMode
public typealias SpeculativeDecodeConfig = TUFFInferenceTypes.SpeculativeDecodeConfig

/// Runtime controller for adaptive greedy speculation.
///
/// The controller uses the scalar target advance following each completed
/// round as a local cost estimate. A block is useful when its verification
/// plus drafting work is below the estimated scalar cost of the tokens it
/// enabled. Both sides are smoothed, because one decode step can take twice
/// as long when something else is using the GPU.
///
/// When speculation stops paying, Auto pauses it for a stretch of plain
/// decode and then tries again with a small block, so a reply that turns
/// repetitive later (code edits, quoted text) can still use it. Each pause
/// is twice as long as the last.
public struct SpeculativeDecodeController: Sendable, Equatable {
    public let mode: SpeculativeDecodeMode
    public let maximumBlockTokens: Int
    public private(set) var nextBlockTokens: Int
    /// True while Auto has paused speculation, and always for `.off`.
    public private(set) var disabled: Bool
    /// How many times Auto paused speculation in this completion.
    public private(set) var pauses = 0

    static let firstPauseTokens = 32
    static let longestPauseTokens = 512

    private var scalarNanosPerToken: Double?
    private var scalarExpertBytesPerToken: Double?
    private var costRatio: Double?
    private var unprofitableRounds = 0
    private var pauseTokensRemaining = 0
    private var nextPauseTokens = SpeculativeDecodeController.firstPauseTokens

    public init(config: SpeculativeDecodeConfig) {
        self.mode = config.mode
        self.maximumBlockTokens = min(max(config.draftTokens, 1), 8)
        self.nextBlockTokens = config.mode == .auto
            ? min(2, min(max(config.draftTokens, 1), 8))
            : min(max(config.draftTokens, 1), 8)
        self.disabled = config.mode == .off
    }

    public var isEnabled: Bool { !disabled && mode != .off }

    /// Returns the current bounded proposal size. Zero means speculation is
    /// off or paused.
    public func blockSize(remainingTokens: Int) -> Int {
        guard isEnabled, remainingTokens > 0 else { return 0 }
        return min(nextBlockTokens, remainingTokens)
    }

    /// Counts one plain decode step toward the end of a pause.
    public mutating func recordScalarToken() {
        guard mode == .auto, disabled, pauseTokensRemaining > 0 else { return }
        pauseTokensRemaining -= 1
        if pauseTokensRemaining == 0 {
            disabled = false
            nextBlockTokens = min(2, maximumBlockTokens)
            unprofitableRounds = 0
            costRatio = nil
        }
    }

    private mutating func pause() {
        disabled = true
        pauses += 1
        pauseTokensRemaining = nextPauseTokens
        nextPauseTokens = min(nextPauseTokens * 2, Self.longestPauseTokens)
    }

    /// Incorporate one completed speculative round. The boundary advance is
    /// the scalar target call used to continue after the correction/bonus
    /// token; it is optional because a stop token may end the completion first.
    public mutating func record(proposedTokens: Int,
                                acceptedTokens: Int,
                                verificationWallNanos: UInt64,
                                draftWallNanos: UInt64,
                                boundaryAdvanceNanos: UInt64?,
                                verificationExpertBytes: UInt64 = 0,
                                boundaryExpertBytes: UInt64? = nil) {
        guard mode == .auto, !disabled, proposedTokens > 0 else { return }

        if let boundaryAdvanceNanos {
            let sample = max(Double(boundaryAdvanceNanos), 1)
            if let scalarNanosPerToken {
                // A slow SSD read or a transient scheduler delay should not
                // make the next block grow immediately.
                self.scalarNanosPerToken = scalarNanosPerToken * 0.75 + sample * 0.25
            } else {
                scalarNanosPerToken = sample
            }
        }
        if let boundaryExpertBytes, boundaryExpertBytes > 0 {
            let sample = Double(boundaryExpertBytes)
            if let scalarExpertBytesPerToken {
                self.scalarExpertBytesPerToken =
                    scalarExpertBytesPerToken * 0.75 + sample * 0.25
            } else {
                scalarExpertBytesPerToken = sample
            }
        }

        // A first-token miss caught by the boundary check cost only the
        // draft, so it says nothing about whether verification pays.
        if acceptedTokens == 0, verificationWallNanos == 0, verificationExpertBytes == 0 {
            return
        }
        // With no accepted draft token there is nothing to amortize. Pause
        // rather than paying for another block that is likely to miss.
        guard acceptedTokens > 0 else {
            pause()
            return
        }

        let acceptance = Double(acceptedTokens) / Double(proposedTokens)
        let speculativeNanos = Double(verificationWallNanos)
            + Double(draftWallNanos)
            + Double(boundaryAdvanceNanos ?? 0)
        let scalarBaseline = scalarNanosPerToken.map {
            $0 * Double(acceptedTokens + 1)
        }
        if let scalarBaseline {
            let ratio = speculativeNanos / max(scalarBaseline, 1)
            costRatio = costRatio.map { $0 * 0.6 + ratio * 0.4 } ?? ratio
        }
        let unprofitable = (costRatio ?? 0) > 1.05
        let unprofitableExpertIO: Bool
        if verificationExpertBytes > 0,
           let scalarExpertBytesPerToken {
            let scalarBytes = scalarExpertBytesPerToken
                * Double(acceptedTokens + 1)
            unprofitableExpertIO = Double(verificationExpertBytes)
                > scalarBytes * 1.05
        } else {
            unprofitableExpertIO = false
        }
        let lowAcceptance = acceptance < 0.5

        if lowAcceptance || unprofitable || unprofitableExpertIO {
            unprofitableRounds += 1
            if nextBlockTokens > 2 {
                nextBlockTokens = max(2, nextBlockTokens / 2)
            } else if unprofitableRounds >= 2 || lowAcceptance {
                pause()
            }
            return
        }

        unprofitableRounds = 0
        if acceptance >= 0.75, (costRatio ?? 1) < 0.9 {
            nextBlockTokens = min(maximumBlockTokens,
                                  max(2, nextBlockTokens * 2))
        }
    }
}

/// End-to-end counters returned with a raw completion. These are kept separate
/// from target-runner counters so scripted and future remote drafters can report
/// the policy economics without knowing Metal or model internals.
public struct SpeculativeDecodeMetrics: Sendable, Equatable {
    public let rounds: Int
    public let proposedTokens: Int
    public let acceptedTokens: Int
    public let rejectedTokens: Int
    public let correctionTokens: Int
    public let verificationBlocks: Int
    public let verificationTokens: Int
    public let minimumVerificationBlockTokens: Int
    public let maximumVerificationBlockTokens: Int
    public let verificationWallNanos: UInt64
    public let verificationCommandBuffers: UInt64
    public let verificationExpertReads: UInt64
    public let verificationExpertBytes: UInt64
    public let verificationExpertCacheHits: UInt64
    public let verificationExpertCacheMisses: UInt64
    public let fastBoundaryChecks: Int
    public let fastBoundaryRejects: Int
    public let fastBoundaryCheckWallNanos: UInt64
    public let draftWallNanos: UInt64
    public let normalFallbackDecodes: Int
    public let adaptiveDisabled: Bool

    public init(rounds: Int = 0,
                proposedTokens: Int = 0,
                acceptedTokens: Int = 0,
                rejectedTokens: Int = 0,
                correctionTokens: Int = 0,
                verificationBlocks: Int = 0,
                verificationTokens: Int = 0,
                minimumVerificationBlockTokens: Int = 0,
                maximumVerificationBlockTokens: Int = 0,
                verificationWallNanos: UInt64 = 0,
                verificationCommandBuffers: UInt64 = 0,
                verificationExpertReads: UInt64 = 0,
                verificationExpertBytes: UInt64 = 0,
                verificationExpertCacheHits: UInt64 = 0,
                verificationExpertCacheMisses: UInt64 = 0,
                fastBoundaryChecks: Int = 0,
                fastBoundaryRejects: Int = 0,
                fastBoundaryCheckWallNanos: UInt64 = 0,
                draftWallNanos: UInt64 = 0,
                normalFallbackDecodes: Int = 0,
                adaptiveDisabled: Bool = false) {
        self.rounds = rounds
        self.proposedTokens = proposedTokens
        self.acceptedTokens = acceptedTokens
        self.rejectedTokens = rejectedTokens
        self.correctionTokens = correctionTokens
        self.verificationBlocks = verificationBlocks
        self.verificationTokens = verificationTokens
        self.minimumVerificationBlockTokens = minimumVerificationBlockTokens
        self.maximumVerificationBlockTokens = maximumVerificationBlockTokens
        self.verificationWallNanos = verificationWallNanos
        self.verificationCommandBuffers = verificationCommandBuffers
        self.verificationExpertReads = verificationExpertReads
        self.verificationExpertBytes = verificationExpertBytes
        self.verificationExpertCacheHits = verificationExpertCacheHits
        self.verificationExpertCacheMisses = verificationExpertCacheMisses
        self.fastBoundaryChecks = fastBoundaryChecks
        self.fastBoundaryRejects = fastBoundaryRejects
        self.fastBoundaryCheckWallNanos = fastBoundaryCheckWallNanos
        self.draftWallNanos = draftWallNanos
        self.normalFallbackDecodes = normalFallbackDecodes
        self.adaptiveDisabled = adaptiveDisabled
    }

    public var acceptanceRate: Double {
        guard proposedTokens > 0 else { return 0 }
        return Double(acceptedTokens) / Double(proposedTokens)
    }
}

/// The generation-policy half of one speculative round. It deliberately does
/// not commit KV: RawCompletion must inspect each accepted token for stop,
/// cancellation, and max-token boundaries before deciding how much of the
/// verifier transaction is safe to keep.
public struct SpeculativeRoundPlan: Sendable, Equatable {
    public let verification: SpeculativeVerificationResult
    public let decision: SpeculativeGreedyDecision

    public init(verification: SpeculativeVerificationResult,
                decision: SpeculativeGreedyDecision) {
        self.verification = verification
        self.decision = decision
    }
}

public struct SpeculativeDecoder: Sendable {
    public let maximumBlockTokens: Int

    public init(maximumBlockTokens: Int = 8) {
        precondition(maximumBlockTokens > 0,
                     "maximum speculative block size must be positive")
        self.maximumBlockTokens = maximumBlockTokens
    }

    public func verifyGreedyRound(
        proposal: DraftProposal,
        startPosition: Int,
        verifier: any SpeculativeVerificationRunner,
        into logits: MTLBuffer
    ) async throws -> SpeculativeRoundPlan {
        guard proposal.count > 0 else {
            throw SpeculativeDecodingError.emptyProposal
        }
        guard proposal.count <= maximumBlockTokens else {
            throw SpeculativeDecodingError.invalidBlockSize(
                requested: proposal.count,
                maximum: maximumBlockTokens)
        }
        let result = try await verifier.verifySpeculativeBlock(
            tokens: proposal.tokenIDs,
            startPosition: startPosition,
            into: logits)
        guard result.startPosition == startPosition else {
            throw SpeculativeDecodingError.invalidStartPosition(
                expected: startPosition,
                actual: result.startPosition)
        }
        guard result.proposedTokenIDs == proposal.tokenIDs else {
            throw SpeculativeDecodingError.invalidPredictionCount(
                expected: proposal.count,
                actual: result.proposedTokenIDs.count)
        }
        let decision = try SpeculativeGreedyAcceptance.evaluate(
            proposedTokenIDs: proposal.tokenIDs,
            targetTokenIDs: result.targetTokenIDs)
        return SpeculativeRoundPlan(verification: result, decision: decision)
    }

    /// A round for a sampled request. `boundaryToken` is the token plain
    /// decode samples at `startPosition` (already drawn, and equal to the
    /// proposal's first token). The verifier writes every row's logits, and
    /// `sampleRows` draws from the rows it is given exactly as plain decode
    /// would: row `r` with the history extended by the proposal through `r`,
    /// at the next sampler position. A draft is accepted only when the drawn
    /// token is that draft, so every committed token is the one plain decode
    /// draws for the same seed; the first drawn token that differs is the
    /// correction.
    ///
    /// Rows are drawn in two batches, the first `firstDrawRows` and then the
    /// rest only if all of those matched: a row after a mismatch is never
    /// used, and each draw costs about what decode's own draw does.
    public func verifySampledRound(
        proposal: DraftProposal,
        boundaryToken: Int32,
        startPosition: Int,
        verifier: any SpeculativeVerificationRunner,
        rowLogits: MTLBuffer,
        firstDrawRows: Int = 2,
        sampleRows: (_ rows: Range<Int>) throws -> [Int32]
    ) async throws -> SpeculativeRoundPlan {
        guard proposal.count > 0 else {
            throw SpeculativeDecodingError.emptyProposal
        }
        guard proposal.count <= maximumBlockTokens else {
            throw SpeculativeDecodingError.invalidBlockSize(
                requested: proposal.count,
                maximum: maximumBlockTokens)
        }
        guard proposal.tokenIDs[0] == boundaryToken else {
            throw SpeculativeDecodingError.invalidPredictionCount(
                expected: proposal.count, actual: 0)
        }
        let metrics = try await verifier.verifySpeculativeBlockLogits(
            tokens: proposal.tokenIDs,
            startPosition: startPosition,
            rowLogits: rowLogits)
        let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let decision = try Self.drawUntilMismatch(proposal: proposal.tokenIDs,
                                                  firstBatch: firstDrawRows,
                                                  sampleRows: sampleRows)
        let sampleNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start
        // The matched drafts, then the correction or bonus. Rows after a
        // correction were never drawn; their entries repeat it and are not
        // read.
        let targets = [boundaryToken] + (1...proposal.count).map { index in
            index < decision.acceptedDraftCount
                ? proposal.tokenIDs[index] : decision.nextTargetToken
        }
        let result = SpeculativeVerificationResult(
            startPosition: startPosition,
            proposedTokenIDs: proposal.tokenIDs,
            targetTokenIDs: targets,
            processedTokens: proposal.count,
            newPosition: startPosition + proposal.count,
            metrics: SpeculativeVerificationMetrics(
                wallNanos: metrics.wallNanos &+ sampleNanos,
                targetCommandBuffers: metrics.targetCommandBuffers,
                expertReads: metrics.expertReads,
                expertBytes: metrics.expertBytes,
                expertCacheHits: metrics.expertCacheHits,
                expertCacheMisses: metrics.expertCacheMisses))
        return SpeculativeRoundPlan(verification: result, decision: decision)
    }

    /// The sampled acceptance rule. Row `r`'s draw is compared with
    /// `proposal[r + 1]`; the first one that differs is the correction, and
    /// when every draft matches the last row's draw is the bonus token.
    /// `proposal[0]` is the already-drawn boundary token and always stands.
    static func drawUntilMismatch(
        proposal: [Int32], firstBatch: Int,
        sampleRows: (_ rows: Range<Int>) throws -> [Int32]
    ) throws -> SpeculativeGreedyDecision {
        let rows = proposal.count
        var next = 0
        while next < rows {
            let end = next == 0 ? min(rows, max(1, firstBatch)) : rows
            let drawn = try sampleRows(next..<end)
            guard drawn.count == end - next else {
                throw SpeculativeDecodingError.invalidPredictionCount(
                    expected: end - next, actual: drawn.count)
            }
            for (offset, token) in drawn.enumerated() {
                let row = next + offset
                if row + 1 < rows, token == proposal[row + 1] { continue }
                if row + 1 == rows {
                    return SpeculativeGreedyDecision(acceptedDraftCount: rows,
                                                     firstMismatchIndex: nil,
                                                     nextTargetToken: token)
                }
                return SpeculativeGreedyDecision(acceptedDraftCount: row + 1,
                                                 firstMismatchIndex: row + 1,
                                                 nextTargetToken: token)
            }
            next = end
        }
        // Unreachable: the last row always returns.
        throw SpeculativeDecodingError.emptyProposal
    }
}
