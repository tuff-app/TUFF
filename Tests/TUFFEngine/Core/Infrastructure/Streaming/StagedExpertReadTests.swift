import Darwin
import Foundation
import Metal
import Synchronization
import Testing

@testable import TUFFEngine

/// `TUFF_EXPERT_LOOKAHEAD=staged`: a staging buffer outside the slot pool,
/// adopted into a plan only when the plan misses its expert. Synthetic layer
/// files and controlled readers, no model or GPU commands. Adapted from
/// turbo-fieldfare PR #187's early-read tests.
@Suite struct StagedExpertReadTests {
  typealias Fixture = PreadExpertStreamerTests
  enum Failure: Error { case staged }

  private func streamer(_ url: URL, slots: Int = 4) throws -> PreadExpertStreamer {
    try PreadExpertStreamer(
      layout: Fixture.makeLayout(path: url.path), device: MetalContext().device, slotCount: slots)
  }

  private func expectTagged(_ buffer: MTLBuffer, _ expected: UInt8) {
    let got = Fixture.bytes(of: buffer, offset: 0, count: Fixture.expertStride)
    #expect(got.allSatisfy { $0 == expected })
  }

  /// An adopted staged read serves the planned miss from the staging buffer,
  /// skips that read, and hands the slot's previous buffer back as staging.
  @Test func adoptedStagedReadSkipsItsReadAndLeavesCacheConsistent() throws {
    let url = try Fixture.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try streamer(url)
    _ = try streamer.loadExpertsCached(experts: [0, 1])

    // A sentinel instead of expert 3's bytes: if the plan read expert 3
    // again, the sentinel would be overwritten.
    let sentinel: UInt8 = 0x55
    let staging = try #require(try streamer.makeStagingBuffer())
    let stagedBuffer = staging.buffer
    memset(staging.pointer, Int32(sentinel), Fixture.expertStride)

    let plan = streamer.planExpertsCached(experts: [0, 3, 2])
    let index = try #require(plan.experts.firstIndex(of: 3))
    #expect(plan.misses.contains(index))
    let evictedBuffer = streamer.expertCachePlanBuffers(plan)[index].buffer
    streamer.adoptStagedExpert(staging, plan: plan, index: index)
    var joined = false
    let results = try streamer.executeExpertCachePlan(
      plan, skippingMisses: [index], beforeAdmitting: { joined = true; return [] })

    #expect(joined)
    #expect(results[index].buffer === stagedBuffer)
    #expect(staging.buffer === evictedBuffer)
    for (offset, result) in results.enumerated() {
      expectTagged(result.buffer, offset == index ? sentinel : Fixture.tagByte(plan.experts[offset]))
    }
    #expect(streamer.residentExperts() == [0, 1, 2, 3])
    // Only expert 2 was read by the plan; 0 and 1 by the warm-up.
    #expect(streamer.readMetrics.demandReads == 3)

    // The next plan finds 3 resident in the adopted buffer.
    let again = streamer.planExpertsCached(experts: [3])
    #expect(again.misses.isEmpty)
    #expect(streamer.expertCachePlanBuffers(again)[0].buffer === stagedBuffer)
  }

  /// A staged read fills the staging buffer; left unused, nothing in the
  /// cache changes.
  @Test func unusedStagedReadLeavesCacheUnchanged() throws {
    let url = try Fixture.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try streamer(url)
    _ = try streamer.loadExpertsCached(experts: [0, 1])

    let staging = try #require(try streamer.makeStagingBuffer())
    try streamer.readStaged(expert: 3, into: staging.pointer)
    #expect(streamer.residentExperts() == [0, 1])
    expectTagged(staging.buffer, Fixture.tagByte(3))
    #expect(streamer.planExpertsCached(experts: [0, 1]).misses.isEmpty)
  }

  /// The guess is the best-ranked prediction the cache does not hold.
  @Test func stagedGuessIsBestNonResidentPrediction() {
    let ranked = [3, 1, 4, 2]
    #expect(StagedExpertRead.choose(predicted: ranked, resident: []) == 3)
    #expect(StagedExpertRead.choose(predicted: ranked, resident: [3]) == 1)
    #expect(StagedExpertRead.choose(predicted: ranked, resident: [3, 1, 4]) == 2)
    #expect(StagedExpertRead.choose(predicted: ranked, resident: [0, 1, 2, 3, 4]) == nil)
    #expect(StagedExpertRead.choose(predicted: [], resident: []) == nil)
  }

  @Test func lookaheadSwitchValues() {
    let unset = ExpertLookahead(environment: [:])
    #expect(unset.enabled && !unset.staged)
    let on = ExpertLookahead(environment: ["TUFF_EXPERT_LOOKAHEAD": "on"])
    #expect(on.enabled && !on.staged)
    let off = ExpertLookahead(environment: ["TUFF_EXPERT_LOOKAHEAD": "off"])
    #expect(!off.enabled && !off.staged)
    let staged = ExpertLookahead(environment: ["TUFF_EXPERT_LOOKAHEAD": "staged"])
    #expect(staged.enabled && staged.staged)
    // The accuracy rule still turns staged lookahead off.
    var poor = staged
    for _ in 0..<(ExpertLookahead.minimumSample / 4) {
      poor.record(predicted: [0, 1, 2, 3], actual: [4, 5, 6, 7])
    }
    #expect(!poor.enabled)
  }

  /// A read still in flight when the plan adopts it: the plan's own reads
  /// proceed, admission waits for the staged read, and its bytes land.
  @Test func pendingMatchSwapsBeforeBindingAndJoinsBeforeAdmission() throws {
    let url = try Fixture.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try streamer(url)
    let entered = DispatchSemaphore(value: 0)
    let release = DispatchSemaphore(value: 0)
    defer { release.signal() }
    let staged = StagedExpertRead(
      staging: try #require(try streamer.makeStagingBuffer()),
      read: { streamer, expert, destination in
        entered.signal()
        guard release.wait(timeout: .now() + 5) == .success else { throw Failure.staged }
        try streamer.readStaged(expert: expert, into: destination)
      })
    staged.issue(layer: 1, expert: 3, streamer: streamer)
    #expect(entered.wait(timeout: .now() + 5) == .success)

    let plan = streamer.planExpertsCached(experts: [3, 1])
    let old = streamer.expertCachePlanBuffers(plan)[0].buffer
    // A different layer's plan never adopts.
    #expect(staged.adopt(into: RoutedExpertFetchPlan(layer: 2, cachePlan: plan),
                         streamer: streamer).isEmpty)
    let skipped = staged.adopt(into: RoutedExpertFetchPlan(layer: 1, cachePlan: plan),
                               streamer: streamer)
    #expect(skipped == [0])
    #expect(streamer.expertCachePlanBuffers(plan)[0].buffer !== old)

    let beforeAdmission = DispatchSemaphore(value: 0)
    let finished = DispatchSemaphore(value: 0)
    let failure = Mutex<(any Error)?>(nil)
    DispatchQueue.global().async {
      do {
        _ = try streamer.executeExpertCachePlan(plan, skippingMisses: skipped, beforeAdmitting: {
          beforeAdmission.signal()
          return staged.waitForAdopted()
        })
      } catch { failure.withLock { $0 = error } }
      finished.signal()
    }
    #expect(beforeAdmission.wait(timeout: .now() + 5) == .success)
    #expect(finished.wait(timeout: .now() + 0.05) == .timedOut)
    #expect(!streamer.residentExperts().contains(3))
    release.signal()
    #expect(finished.wait(timeout: .now() + 5) == .success)
    #expect(failure.withLock { $0 == nil })
    expectTagged(streamer.expertCachePlanBuffers(plan)[0].buffer, Fixture.tagByte(3))
    #expect(streamer.residentExperts() == [1, 3])
    #expect(staged.readsIssued == 1)
    #expect(staged.adopted == 1)
    staged.drain()
  }

  /// A plan that hits the staged expert, or never asks for it, discards it.
  @Test func stagedReadOfAnExpertThePlanDoesNotMissIsDiscarded() throws {
    let url = try Fixture.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try streamer(url)
    let staged = StagedExpertRead(staging: try #require(try streamer.makeStagingBuffer()))
    let stagingBuffer = staged.staging.buffer
    staged.issue(layer: 1, expert: 3, streamer: streamer)
    let plan = streamer.planExpertsCached(experts: [0, 1])
    #expect(staged.adopt(into: RoutedExpertFetchPlan(layer: 1, cachePlan: plan),
                         streamer: streamer).isEmpty)
    #expect(staged.waitForAdopted().isEmpty)
    _ = try streamer.executeExpertCachePlan(plan)
    staged.drain()
    #expect(staged.staging.buffer === stagingBuffer)
    #expect(streamer.residentExperts() == [0, 1])
    #expect(staged.readsIssued == 1)
    #expect(staged.adopted == 0)
  }

  /// A staged read that fails after adoption is read again into its slot, so
  /// the plan never admits bad bytes.
  @Test func failedAdoptedReadIsReadAgainBeforeAdmission() throws {
    let url = try Fixture.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try streamer(url)
    let staged = StagedExpertRead(
      staging: try #require(try streamer.makeStagingBuffer()),
      read: { _, _, destination in
        memset(destination, 0xEE, 64)
        throw Failure.staged
      })
    staged.issue(layer: 1, expert: 2, streamer: streamer)
    let plan = streamer.planExpertsCached(experts: [2, 0])
    let skipped = staged.adopt(into: RoutedExpertFetchPlan(layer: 1, cachePlan: plan),
                               streamer: streamer)
    #expect(skipped == [0])
    let results = try streamer.executeExpertCachePlan(
      plan, skippingMisses: skipped, beforeAdmitting: { staged.waitForAdopted() })
    expectTagged(results[0].buffer, Fixture.tagByte(2))
    expectTagged(results[1].buffer, Fixture.tagByte(0))
    #expect(streamer.residentExperts() == [0, 2])
    staged.drain()
  }

  /// Staged reads never change cache decisions: the same demand sequence
  /// plans the same hits, misses and slots with and without them, and every
  /// slot holds the right expert's bytes.
  @Test func cachePlansMatchLookaheadOff() throws {
    let url = try Fixture.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let plain = try streamer(url, slots: 2)
    let withStaged = try streamer(url, slots: 2)
    let staged = StagedExpertRead(staging: try #require(try withStaged.makeStagingBuffer()))
    let demands: [[Int]] = [[0, 1], [2, 1], [3, 0], [3, 2], [1, 0], [2, 3], [0, 2]]
    let guesses = [2, 3, 0, 1, 1, 0, 3]
    var adopted = 0
    for (demand, guess) in zip(demands, guesses) {
      if !withStaged.residentExperts().contains(guess) {
        staged.issue(layer: 0, expert: guess, streamer: withStaged)
      }
      let expected = plain.planExpertsCached(experts: demand)
      let plan = withStaged.planExpertsCached(experts: demand)
      #expect(plan == expected)
      let skipped = staged.adopt(into: RoutedExpertFetchPlan(layer: 0, cachePlan: plan),
                                 streamer: withStaged)
      adopted += skipped.count
      _ = try plain.executeExpertCachePlan(expected)
      let results = try withStaged.executeExpertCachePlan(
        plan, skippingMisses: skipped, beforeAdmitting: { staged.waitForAdopted() })
      staged.drain()
      for (index, result) in results.enumerated() {
        expectTagged(result.buffer, Fixture.tagByte(demand[index]))
      }
      #expect(withStaged.residentExperts() == plain.residentExperts())
    }
    #expect(adopted > 0)
    #expect(withStaged.readMetrics.demandReads + UInt64(adopted) == plain.readMetrics.demandReads)
  }

  /// A mapped layer has no slots, so it makes no staging buffer.
  @Test func mappedLayerHasNoStagingBuffer() throws {
    let url = try Fixture.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let mapped = try PreadExpertStreamer(
      layout: Fixture.makeLayout(path: url.path), device: MetalContext().device, slotCount: 2,
      fileDescriptor: nil, mapExperts: true)
    try #require(mapped.mapsExperts)
    #expect(try mapped.makeStagingBuffer() == nil)
  }
}
