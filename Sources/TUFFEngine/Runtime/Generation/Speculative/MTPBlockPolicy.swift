import Foundation

/// Block size and on/off policy for multi-token prediction rounds.
///
/// A round proposes `k` tokens: the target's own pending token, which is
/// always committed, and `k - 1` head drafts. It costs one draft pass and one
/// verification block. The policy learns the chance `a` that a draft is
/// accepted after the ones before it were, and the wall time of a round at
/// each size it has run. A round of size `k` then commits
/// `1 + a + a^2 + ... + a^(k-1)` tokens on average, and the policy runs the
/// size with the lowest expected time per token. Sizes it has not run are
/// costed from the nearest measured size, scaled by the measured growth per
/// row (or by half a row's share at first).
///
/// It also times plain decode steps. In Auto it pauses MTP for a stretch of
/// plain decode when the best size is not faster than decode. Each pause is
/// twice as long as the last, and a resumed stretch starts from fresh
/// measurements. The first decode steps after a prompt can be much slower
/// than later ones (Qwen 4 35B-A3B reads its experts back from the SSD), so
/// Auto also takes a few decode steps after its first rounds and then every
/// so often, and judges against those.
///
/// The first round at each size is not timed: it builds that size's
/// pipelines (Qwen 4 35B-A3B's first round of three took 315 ms against
/// about 120 ms later), and one such sample kept the policy off a size that
/// paid. Every `roundsBetweenExplores` rounds it runs one round a size
/// above the best, so a size measured in bad conditions is measured again.
///
/// A head that drafts by confidence picks the size of each round itself, and
/// some of its drafts are not worth checking at all. There is no size to
/// learn then, and its rounds are judged as they come: by the time the last
/// ones took per token, drafts that led to no round included.
public struct MTPBlockPolicy: Sendable, Equatable {
    /// What one completion learned, carried to the next on the same model so
    /// it does not start from scratch.
    public struct Memory: Sendable, Equatable {
        var scalarNanos: Double?
        var roundNanos: [Int: Double]
        var offered: Double
        var accepted: Double
        var nextPause: Int
        var pauseRemaining: Int
        var losing: Bool
    }

    public let mode: SpeculativeDecodeMode
    public let minimumBlock = 2
    public let maximumBlock: Int
    public private(set) var block: Int
    public private(set) var pauses = 0

    static let warmupScalarSteps = 2
    static let roundsBeforeJudging = 3
    /// The same for a head that drafts by confidence, declined drafts
    /// included. These cost little, and the first few say little: two of them
    /// after one good round would stop a head that pays.
    static let draftsBeforeJudging = 8
    static let firstPauseTokens = 32
    static let longestPauseTokens = 512
    /// Decode steps per baseline probe, and rounds between probes. While MTP
    /// wins clearly (best round under `clearWin` of decode), the gap doubles
    /// up to `longestProbeGap`, so a model that gains several times over
    /// does not keep paying for plain decode steps.
    static let probeSteps = 2
    static let roundsBetweenProbes = 16
    static let longestProbeGap = 256
    static let clearWin = 0.75
    static let roundsBetweenExplores = 16

    private let fixed: Bool
    private let byConfidence: Bool
    /// Wall time and tokens of the last rounds, older ones counting less.
    private var recentNanos = 0.0
    private var recentTokens = 0.0
    private var scalarNanos: Double?
    private var scalarSteps = 0
    private var roundNanos: [Int: Double] = [:]
    private var offered = 0.0
    private var accepted = 0.0
    private var rounds = 0
    private var pauseRemaining = 0
    private var nextPause = MTPBlockPolicy.firstPauseTokens
    private var probeRemaining = 0
    private var probeSamples: [Double] = []
    private var probesTaken = 0
    private var roundsSinceProbe = 0
    private var probeGap = MTPBlockPolicy.roundsBetweenProbes
    private var timedSizes: Set<Int> = []
    private var roundsSinceExplore = 0

    /// `fixedBlock` pins the size (development override); otherwise the
    /// policy starts at three tokens and chooses up to `maximumBlock`.
    /// `byConfidence` is for a head that chooses its rounds' sizes.
    public init(mode: SpeculativeDecodeMode, maximumBlock: Int, fixedBlock: Int? = nil,
                byConfidence: Bool = false, memory: Memory? = nil) {
        self.mode = mode
        self.byConfidence = byConfidence
        if let fixedBlock {
            let pinned = min(max(fixedBlock, 2), 8)
            self.maximumBlock = pinned
            self.block = pinned
            self.fixed = true
        } else {
            let upper = min(max(maximumBlock, 2), 8)
            self.maximumBlock = upper
            self.block = min(3, upper)
            self.fixed = false
        }
        if let memory, !fixed {
            scalarNanos = memory.scalarNanos
            scalarSteps = memory.scalarNanos == nil ? 0 : Self.warmupScalarSteps
            roundNanos = memory.roundNanos
            timedSizes = Set(memory.roundNanos.keys)
            // Old acceptance counts as a few rounds, so this reply's text
            // takes over quickly.
            offered = min(memory.offered, 6)
            accepted = memory.offered > 0 ? offered * memory.accepted / memory.offered : 0
            nextPause = memory.nextPause
            if mode == .auto, memory.pauseRemaining > 0 {
                // Finish the pause the last reply was in.
                pauseRemaining = memory.pauseRemaining
                pauses = 1
            } else if mode == .auto, memory.losing {
                // MTP did not pay last time; probe again only after a pause.
                pauseRemaining = memory.nextPause
                nextPause = min(memory.nextPause * 2, Self.longestPauseTokens)
                pauses = 1
            }
            chooseBlock()
        }
    }

    public var memory: Memory {
        Memory(scalarNanos: scalarNanos, roundNanos: roundNanos, offered: offered,
               accepted: accepted, nextPause: nextPause, pauseRemaining: pauseRemaining,
               losing: nanosPerToken().map { cost in
                   scalarNanos.map { cost > $0 } ?? false } ?? false)
    }

    /// False while warming up the decode baseline or paused.
    public var isEnabled: Bool {
        guard mode != .off else { return false }
        if mode == .greedy { return true }
        return scalarSteps >= Self.warmupScalarSteps && pauseRemaining == 0 && probeRemaining == 0
    }

    /// Whether only the head is paused, or resting while decode is timed.
    /// Prompt lookup, which such a head's rounds say nothing about, goes on.
    public var allowsLookupOnly: Bool {
        byConfidence && mode == .auto && scalarSteps >= Self.warmupScalarSteps && !isEnabled
    }

    /// The most tokens a head that drafts by confidence may propose, nil for others.
    public var headLimit: Int? {
        guard byConfidence else { return nil }
        return isEnabled ? maximumBlock : 0
    }

    /// One plain decode step and its wall time.
    public mutating func recordScalar(nanos sample: UInt64) {
        let value = max(Double(sample), 1)
        scalarSteps += 1
        if probeRemaining > 0 {
            // A probe's steps replace the baseline: they ran in the same
            // conditions as the rounds they are judged against.
            probeSamples.append(value)
            probeRemaining -= 1
            if probeRemaining == 0 {
                scalarNanos = probeSamples.reduce(0, +) / Double(probeSamples.count)
                probeSamples.removeAll()
                if let best = nanosPerToken(), let scalarNanos {
                    if best > scalarNanos {
                        pause()
                    }
                    probeGap = best < scalarNanos * Self.clearWin
                        ? min(probeGap * 2, Self.longestProbeGap) : Self.roundsBetweenProbes
                }
            }
            return
        }
        // The first step after loading is often slow; it only warms up.
        if scalarSteps > 1 {
            scalarNanos = scalarNanos.map { $0 * 0.7 + value * 0.3 } ?? value
        }
        guard pauseRemaining > 0 else { return }
        pauseRemaining -= 1
        if pauseRemaining == 0 {
            roundNanos.removeAll()
            roundsSinceExplore = 0
            offered = 0
            accepted = 0
            rounds = 0
            recentNanos = 0
            recentTokens = 0
            if !fixed { block = min(3, maximumBlock) }
        }
    }

    /// One MTP round of `size` proposed tokens that committed `committed`
    /// of them (the pending token included) in `nanos` of wall time.
    public mutating func recordRound(block size: Int, nanos sample: UInt64, committed: Int) {
        guard mode != .off, size >= 2, committed >= 1 else { return }
        let value = max(Double(sample), 1)
        if byConfidence {
            recordRecent(nanos: value, tokens: committed)
            return
        }
        if fixed || timedSizes.contains(size) {
            roundNanos[size] = roundNanos[size].map { $0 * 0.6 + value * 0.4 } ?? value
        }
        timedSizes.insert(size)
        // Drafts are checked in order: every accepted draft was offered, and
        // the first rejected one was offered too.
        let drafts = committed - 1
        offered = offered * 0.9 + Double(min(drafts + 1, size - 1))
        accepted = accepted * 0.9 + Double(drafts)
        rounds += 1
        guard !fixed else { return }
        let best = chooseBlock()
        if mode == .auto, rounds >= Self.roundsBeforeJudging,
           let best, let scalarNanos, best > scalarNanos {
            pause()
            return
        }
        roundsSinceExplore += 1
        if best != nil, roundsSinceExplore >= Self.roundsBetweenExplores, block < maximumBlock {
            block += 1
            roundsSinceExplore = 0
        }
        probeWhenDue()
    }

    private mutating func probeWhenDue() {
        roundsSinceProbe += 1
        let due = probesTaken == 0 ? Self.roundsBeforeJudging : probeGap
        if mode == .auto, roundsSinceProbe >= due {
            probeRemaining = Self.probeSteps
            probesTaken += 1
            roundsSinceProbe = 0
        }
    }

    /// A draft that took `nanos` and proposed nothing. The token it was for
    /// is decoded on its own.
    public mutating func recordDeclined(nanos sample: UInt64) {
        guard byConfidence, mode != .off, let scalarNanos else { return }
        recordRecent(nanos: Double(sample) + scalarNanos, tokens: 1)
    }

    private mutating func recordRecent(nanos: Double, tokens: Int) {
        recentNanos = recentNanos * 0.9 + nanos
        recentTokens = recentTokens * 0.9 + Double(tokens)
        rounds += 1
        guard mode == .auto else { return }
        if let cost = nanosPerToken(), let scalarNanos, cost > scalarNanos {
            pause()
            return
        }
        probeWhenDue()
    }

    private mutating func pause() {
        pauseRemaining = nextPause
        nextPause = min(nextPause * 2, Self.longestPauseTokens)
        pauses += 1
    }

    /// Expected wall time per committed token for each size with a cost
    /// estimate, lowest first.
    private func rankedSizes() -> [(size: Int, nanosPerToken: Double)] {
        let acceptance = offered > 0 ? min(accepted / offered, 0.98) : 0.5
        var ranked: [(size: Int, nanosPerToken: Double)] = []
        for k in minimumBlock...maximumBlock {
            guard let cost = estimatedRoundNanos(k) else { continue }
            var expected = 0.0, term = 1.0
            for _ in 0..<k { expected += term; term *= acceptance }
            ranked.append((k, cost / expected))
        }
        return ranked.sorted { $0.nanosPerToken < $1.nanosPerToken }
    }

    /// Nil until there is enough to judge by.
    private func nanosPerToken() -> Double? {
        if byConfidence { return rounds >= Self.draftsBeforeJudging ? recentNanos / recentTokens : nil }
        return rankedSizes().first?.nanosPerToken
    }

    @discardableResult
    private mutating func chooseBlock() -> Double? {
        guard let best = rankedSizes().first else { return nil }
        block = best.size
        return best.nanosPerToken
    }

    private func estimatedRoundNanos(_ k: Int) -> Double? {
        if let measured = roundNanos[k] { return measured }
        let sizes = roundNanos.keys.sorted()
        guard let nearest = sizes.min(by: { abs($0 - k) < abs($1 - k) }),
              let nearestNanos = roundNanos[nearest] else { return nil }
        let perRow: Double
        if sizes.count >= 2, let low = sizes.first, let high = sizes.last,
           let lowNanos = roundNanos[low], let highNanos = roundNanos[high] {
            perRow = max(0, (highNanos - lowNanos) / Double(high - low))
        } else {
            perRow = nearestNanos / Double(nearest) / 2
        }
        // Only one step beyond what was measured is extrapolated.
        guard abs(k - nearest) <= 1 else { return nil }
        return nearestNanos + Double(k - nearest) * perRow
    }
}
