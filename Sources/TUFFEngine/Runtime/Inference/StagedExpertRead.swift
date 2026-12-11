import Foundation
import Metal

/// `TUFF_EXPERT_LOOKAHEAD=staged`: single-token decode reads one predicted
/// expert of the next layer into a staging buffer outside every slot pool,
/// instead of reading every predicted miss into the next layer's own slots.
/// Adapted from turbo-fieldfare PR #187.
///
/// After layer L's own reads, the highest-ranked expert the lookahead
/// predicted for L+1 that L+1's cache does not hold is read into the staging
/// buffer. When L+1 plans its fetch and misses that expert, the staging buffer
/// is swapped into the slot the plan assigned it and that read is skipped;
/// otherwise the read is wasted. Nothing here plans or evicts, so the cache
/// hits, misses and evicts exactly as with lookahead off; only where one
/// miss's bytes come from changes.
///
/// The runner serializes every method. A read writes only the memory it
/// captured at `issue`, and keeps that buffer alive itself, so an adoption
/// that moves the buffer into a slot, or this object going away, never frees
/// memory under it. Whoever adopts joins the read before the plan admits the
/// expert; every other path joins it with `drain()` before the token returns.
final class StagedExpertRead: @unchecked Sendable {
    /// Written by the read before `done` is left, read only after waiting.
    private final class Outcome: @unchecked Sendable {
        var error: Error?
    }

    private struct Pending {
        let layer: Int
        let expert: Int
        let done: DispatchGroup
        let outcome: Outcome
        var adoptedIndex: Int?
    }

    let staging: ExpertStagingBuffer
    private let queue = DispatchQueue(label: "tuff.staged-expert-read", qos: .userInitiated)
    private var pending: Pending?
    private let read: @Sendable (PreadExpertStreamer, Int, UnsafeMutableRawPointer) throws -> Void

    /// Staged reads started.
    private(set) var readsIssued = 0
    /// Staged reads the next layer missed and took instead of reading.
    private(set) var adopted = 0

    /// `read` is injectable for tests; production reads from the streamer.
    init(staging: ExpertStagingBuffer,
         read: @escaping @Sendable (PreadExpertStreamer, Int, UnsafeMutableRawPointer) throws -> Void = {
             try $0.readStaged(expert: $1, into: $2)
         }) {
        self.staging = staging
        self.read = read
    }

    deinit {
        pending?.done.wait()
    }

    /// The first expert of `predicted` (the router's ranked top-K, best
    /// first) that is not in `resident`.
    static func choose(predicted: [Int], resident: Set<Int>) -> Int? {
        predicted.first { !resident.contains($0) }
    }

    /// Starts reading `expert` of `layer` into the staging buffer. Waits first
    /// for the previous staged read, which may still be filling it.
    func issue(layer: Int, expert: Int, streamer: PreadExpertStreamer) {
        drain()
        let done = DispatchGroup()
        let outcome = Outcome()
        // Captured now: an adoption swaps `staging.buffer`, but this read
        // must keep writing the memory it started into, and keep it alive.
        nonisolated(unsafe) let buffer = staging.buffer
        nonisolated(unsafe) let destination = staging.pointer
        let read = self.read
        done.enter()
        queue.async {
            do {
                try withExtendedLifetime(buffer) { try read(streamer, expert, destination) }
            } catch {
                outcome.error = error
            }
            done.leave()
        }
        pending = Pending(layer: layer, expert: expert, done: done, outcome: outcome)
        readsIssued += 1
    }

    /// If `plan` misses the staged expert, swaps the staging buffer into that
    /// miss's slot and returns its index, which the plan's execution must
    /// skip and join with `waitForAdopted`. Call before the plan's buffers
    /// are bound.
    func adopt(into plan: RoutedExpertFetchPlan, streamer: PreadExpertStreamer) -> Set<Int> {
        guard var pending, pending.adoptedIndex == nil, pending.layer == plan.layer,
              plan.cachePlan.usesSlots, streamer.canAdopt(staging),
              let index = plan.misses.first(where: { plan.experts[$0] == pending.expert })
        else { return [] }
        streamer.adoptStagedExpert(staging, plan: plan.cachePlan, index: index)
        pending.adoptedIndex = index
        self.pending = pending
        adopted += 1
        return [index]
    }

    /// Blocks until the adopted read has finished. Returns the adopted index
    /// when that read failed, so the plan reads the expert itself.
    func waitForAdopted() -> Set<Int> {
        guard let pending, let index = pending.adoptedIndex else { return [] }
        pending.done.wait()
        return pending.outcome.error == nil ? [] : [index]
    }

    /// Waits for any staged read and forgets it. A failed read that was not
    /// adopted only loses its head start.
    func drain() {
        guard let pending else { return }
        pending.done.wait()
        self.pending = nil
    }
}
