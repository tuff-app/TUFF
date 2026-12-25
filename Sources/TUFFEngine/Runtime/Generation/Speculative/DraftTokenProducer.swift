import Foundation

/// A bounded candidate block proposed by a speculative drafter.
public struct DraftProposal: Sendable, Equatable {
    public let tokenIDs: [Int32]

    public init(tokenIDs: [Int32]) {
        self.tokenIDs = tokenIDs
    }

    public var count: Int { tokenIDs.count }
    public var isEmpty: Bool { tokenIDs.isEmpty }
}

/// Produces candidate tokens without owning target-model KV state. The
/// generation loop passes committed/emitted history, so a drafter can be a
/// tiny model, a block-parallel model, or a cheap prompt-lookup strategy.
public protocol DraftTokenProducer: AnyObject, Sendable {
    func reset()

    func propose(history: [Int32],
                 maxTokens: Int,
                 startPosition: Int) async throws -> DraftProposal

    var defersBoundaryToken: Bool { get }
}

public extension DraftTokenProducer {
    /// True when the first proposed token is always the target's own next
    /// token and the generation loop should keep the token after an accepted
    /// block pending for the next block, instead of decoding it on its own.
    var defersBoundaryToken: Bool { false }
}

/// A target runner that carries its own multi-token prediction head.
public protocol MTPDraftingRunner: AnyObject, Sendable {
    /// Loads the head if this model has one. False when it has none.
    func prepareMTPDrafting() -> Bool
    func resetMTPDrafting()
    /// Proposes `maxTokens` tokens. The first is the target's own next token;
    /// the rest come from the head. Empty when the head cannot draft here.
    func proposeMTP(history: [Int32], maxTokens: Int, startPosition: Int) async throws -> DraftProposal
    /// Makes `token`, the target's prediction after the committed prefix of a
    /// verified block, the pending next token.
    func setSpeculativeBoundaryToken(_ token: Int32)
    /// The pending next token a proposal starts with, when one is known.
    var pendingSpeculativeToken: Int32? { get }
    /// Fewest tokens a prompt-lookup match must cover to be worth drafting.
    var shortestLookupMatch: Int { get }
    /// True when the head says itself how many of its drafts are worth
    /// checking, down to none, instead of filling the block it is asked for.
    var draftsByConfidence: Bool { get }
    /// The block policy's state at the end of the last completion.
    var mtpPolicyMemory: MTPBlockPolicy.Memory? { get set }
}

public extension MTPDraftingRunner {
    var shortestLookupMatch: Int { 3 }
    var draftsByConfidence: Bool { false }
}

extension Model {
    /// `TUFF_MTP_HEAD`, or `head.safetensors` in the `.mtp` folder beside the
    /// model. `TUFF_MTP=off` turns the head off.
    var mtpHeadURL: URL? {
        let environment = ProcessInfo.processInfo.environment
        guard environment["TUFF_MTP"] != "off" else { return nil }
        if let path = environment["TUFF_MTP_HEAD"], path.hasPrefix("/") {
            return URL(fileURLWithPath: path)
        }
        let addOn = modelDirectory.rootURL.deletingPathExtension().appendingPathExtension("mtp")
            .appendingPathComponent("head.safetensors")
        return FileManager.default.fileExists(atPath: addOn.path) ? addOn : nil
    }
}

/// Drafts with the target's own multi-token prediction head, or with prompt
/// lookup when the text just written already appears earlier in the context
/// (code being edited, a quoted passage, a repeated list). A lookup match
/// copies a whole run at no draft cost and is usually right for all of it,
/// so it is used when it covers at least as many tokens as the head would
/// draft. Lookup backs off while its rounds keep missing and runs longer
/// blocks only while it keeps landing. `TUFF_MTP_LOOKUP=off`
/// drafts with the head alone.
public final class MTPDraftTokenProducer: DraftTokenProducer, @unchecked Sendable {
    private let runner: any MTPDraftingRunner
    private let lookup: PromptLookupDraftTokenProducer
    private let lookupEnabled = ProcessInfo.processInfo.environment["TUFF_MTP_LOOKUP"] != "off"
    /// Share of lookup drafts accepted lately; lookup is tried at 0.7 and up.
    private var lookupScore = 0.75

    /// The most tokens a lookup round may propose (the verifier's block
    /// limit), set by the generation loop.
    public var lookupLimit = 0
    /// The most tokens the head may propose, set by the generation loop when
    /// that is not the block lookup is asked for. Below 2 the head is not run.
    public var headLimit: Int?
    /// Whether the last proposal came from prompt lookup.
    public private(set) var lastProposalFromLookup = false

    public init(runner: any MTPDraftingRunner) {
        self.runner = runner
        lookup = PromptLookupDraftTokenProducer(minimumNGram: runner.shortestLookupMatch, maximumNGram: 8)
    }

    public var defersBoundaryToken: Bool { true }

    public func reset() {
        runner.resetMTPDrafting()
        lastProposalFromLookup = false
    }

    public func propose(history: [Int32], maxTokens: Int, startPosition: Int) async throws -> DraftProposal {
        lastProposalFromLookup = false
        if lookupEnabled, lookupLimit >= 2, maxTokens >= 1, let pending = runner.pendingSpeculativeToken {
            if lookupScore >= 0.7 {
                // Past the head's block only while lookup has been nearly
                // always right; a longer block costs more to verify.
                let limit = lookupScore >= 0.9 ? lookupLimit : min(lookupLimit, maxTokens + 1)
                let found = lookup.lookup(history: history, pending: pending, maxTokens: limit - 1)
                if found.count >= 2, found.count >= maxTokens - 1 {
                    lastProposalFromLookup = true
                    return DraftProposal(tokenIDs: [pending] + found.tokenIDs)
                }
            } else {
                // Recover slowly, so lookup is tried again later in a reply.
                lookupScore += 0.02
            }
        }
        let limit = headLimit ?? maxTokens
        if headLimit != nil, limit < 2 { return DraftProposal(tokenIDs: []) }
        return try await runner.proposeMTP(history: history, maxTokens: limit, startPosition: startPosition)
    }

    /// How a lookup round went: `accepted` of its `drafts` were right.
    public func noteLookupRound(drafts: Int, accepted: Int) {
        guard drafts > 0 else { return }
        lookupScore = lookupScore * 0.6 + 0.4 * Double(accepted) / Double(drafts)
    }
}
