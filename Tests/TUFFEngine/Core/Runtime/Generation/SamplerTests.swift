import Testing
import Foundation
import Metal
@testable import TUFFEngine
import TUFFValidationSupport

/// `Sampler` exercises: greedy=argmax, seeded determinism + per-position
/// reproducibility, top-k / top-p truncation, repetition penalty, temperature
/// spread. Inputs are raw pre-softcap logits
/// (the sampler runs the softcap+softmax front-end itself).
@Suite struct SamplerTests {

    /// Reusable rig — one MetalContext + Sampler + buffers, shared across the
    /// many draws a single test makes (avoids recompiling the shader library
    /// per draw).
    private final class Rig {
        let ctx: MetalContext
        let sampler: Sampler
        let vocab: Int
        let logits: MTLBuffer
        let probs: MTLBuffer
        let outToken: MTLBuffer

        init(vocab: Int, logitSoftcap: Float = 30) throws {
            self.ctx = try MetalContext()
            self.sampler = try Sampler(context: ctx, vocab: vocab, logitSoftcap: logitSoftcap)
            self.vocab = vocab
            guard let l = ctx.device.makeBuffer(length: vocab * MemoryLayout<Float16>.size,
                                                options: .storageModeShared),
                  let p = ctx.device.makeBuffer(length: vocab * MemoryLayout<Float16>.size,
                                                options: .storageModeShared),
                  let o = ctx.device.makeBuffer(length: MemoryLayout<UInt32>.size,
                                                options: .storageModeShared) else {
                throw MetalError.noDevice
            }
            self.logits = l; self.probs = p; self.outToken = o
        }

        func writeLogits(_ values: [Float]) {
            let ptr = logits.contents().bindMemory(to: Float16.self, capacity: vocab)
            for i in 0..<vocab { ptr[i] = Float16(values[i]) }
        }

        @discardableResult
        func draw(_ values: [Float], config: GenerationConfig,
                  position: Int = 0, history: [Int32] = []) -> (id: UInt32, path: SamplePath) {
            writeLogits(values)
            let cmd = ctx.queue.makeCommandBuffer()!
            let path = sampler.sample(commandBuffer: cmd, logits: logits, probs: probs,
                                      history: history, config: config,
                                      position: position, outToken: outToken)
            cmd.commit(); cmd.waitUntilCompleted()
            return (outToken.contents().load(as: UInt32.self), path)
        }
    }

    @Test func greedy_picksArgmax() throws {
        let v = 2048
        let rig = try Rig(vocab: v)
        var logits = [Float](repeating: 0.1, count: v)
        logits[1337] = 9.0
        let (id, path) = rig.draw(logits, config: GenerationConfig(temperature: 0))
        #expect(id == 1337, "got \(id)")
        #expect(path == .greedyGPU)
    }

    @Test func seeded_isDeterministicAtPosition() throws {
        let v = 1024
        let rig = try Rig(vocab: v)
        var rng = SeedTree(0x51A7_1005).key("sampler-position-determinism")
        let logits = (0..<v).map { _ in rng.uniform(-2, 2) }
        let cfg = GenerationConfig(temperature: 1.0, seed: 42)
        let a = rig.draw(logits, config: cfg, position: 3).id
        let b = rig.draw(logits, config: cfg, position: 3).id
        #expect(a == b, "same seed+position gave \(a) vs \(b)")
        #expect(rig.draw(logits, config: cfg, position: 0).path == .gpuSampled)
    }

    @Test func seeded_reproducibleAcrossPositions() throws {
        let v = 1024
        let rig = try Rig(vocab: v)
        var rng = SeedTree(0x51A7_1006).key("sampler-position-replay")
        let logits = (0..<v).map { _ in rng.uniform(-2, 2) }
        let cfg = GenerationConfig(temperature: 1.0, seed: 42)
        let run1 = (0..<5).map { rig.draw(logits, config: cfg, position: $0).id }
        let run2 = (0..<5).map { rig.draw(logits, config: cfg, position: $0).id }
        #expect(run1 == run2, "seed=42 not reproducible: \(run1) vs \(run2)")
        #expect(rig.draw(logits, config: cfg, position: 0).path == .gpuSampled)

        // A different seed should diverge on at least one position.
        let cfg43 = GenerationConfig(temperature: 1.0, seed: 43)
        let run3 = (0..<5).map { rig.draw(logits, config: cfg43, position: $0).id }
        #expect(run3 != run1, "seed 42 and 43 produced identical sequences")
    }

    @Test func topK_restrictsToTop() throws {
        let v = 1024
        let rig = try Rig(vocab: v)
        var logits = [Float](repeating: -8.0, count: v)
        let top: [Int] = [10, 200, 500, 900]
        logits[top[0]] = 4.0; logits[top[1]] = 3.0; logits[top[2]] = 2.0; logits[top[3]] = 1.0
        let topSet = Set(top.map { UInt32($0) })
        for t in 0..<32 {
            let cfg = GenerationConfig(temperature: 1.0, topK: 4, seed: UInt64(t) &+ 1)
            let id = rig.draw(logits, config: cfg, position: t).id
            #expect(topSet.contains(id), "trial \(t): id=\(id) outside top-4")
        }
    }

    @Test func topP_restrictsToNucleus() throws {
        let v = 512
        let rig = try Rig(vocab: v)
        // Two tokens hold ~99% of the mass after softmax.
        var logits = [Float](repeating: -10.0, count: v)
        logits[7] = 6.0
        logits[42] = 5.6
        let nucleus: Set<UInt32> = [7, 42]
        for t in 0..<32 {
            let cfg = GenerationConfig(temperature: 1.0, topP: 0.9, seed: UInt64(t) &+ 1)
            let id = rig.draw(logits, config: cfg, position: t).id
            #expect(nucleus.contains(id), "trial \(t): id=\(id) outside nucleus")
        }
    }

    /// Saturated-logit suppression: real Gemma 4 raw logits reach the
    /// hundreds, deep in softcap-tanh saturation. The penalty must act on the
    /// post-softcap value — applied to the raw logit it moves the capped
    /// result by ~nothing and the penalty silently no-ops (the repetition-loop
    /// regression this pins).
    @Test func repetitionPenalty_bitesOnSaturatedLogits() throws {
        let v = 64
        let rig = try Rig(vocab: v)
        // All raw logits deep in tanh saturation; id 5 is the model's strong
        // favorite and also the repeated-history token.
        var logits = [Float](repeating: 300.0, count: v)
        logits[5] = 400.0
        let history: [Int32] = [5]
        var count5 = 0
        let trials = 64
        for t in 0..<trials {
            let cfg = GenerationConfig(temperature: 1.0, repetitionPenalty: 1.3, seed: UInt64(t) &+ 1)
            let (id, path) = rig.draw(logits, config: cfg, position: t, history: history)
            #expect(path == .hostPenalty)
            if id == 5 { count5 += 1 }
        }
        // Post-softcap both land near the 30 cap; penalty 1.3 drops id 5 to
        // ~23, ~e^-7 of the others — it should essentially never win. The raw
        // pre-fix math left id 5 the argmax favorite at >half the draws.
        #expect(count5 < trials / 8, "saturated id 5 drawn \(count5)/\(trials) despite penalty")
    }


    @Test func presencePenalty_matchesHandCalculatedCPUReference() throws {
        let vocab = 8
        func apply(_ logits: [Float16], generated: [Int32],
                   penalty: Float, cap: Float) -> [Float16] {
            var out = logits
            var seen = [UInt64](repeating: 0, count: (vocab + 63) / 64)
            out.withUnsafeMutableBufferPointer { buffer in
                Sampler.applyPresencePenaltyInPlace(
                    logits: buffer.baseAddress!, vocab: vocab,
                    generated: generated[...], penalty: penalty,
                    logitSoftcap: cap, seen: &seen)
            }
            return out
        }
        let base: [Float16] = [4.0, 1.5, 2.0, -1.0, 0, 0, 0, 0]
        let expected: [Float16] = [3.0, 0.5, 2.0, -2.0, 0, 0, 0, 0]
        #expect(apply(base, generated: [0, 1, 1, 3], penalty: 1.0, cap: 0) == expected)
        #expect(apply(base, generated: [99, -1, 0], penalty: 0.5, cap: 0)
            == [3.5, 1.5, 2.0, -1.0, 0, 0, 0, 0])
        #expect(apply(base, generated: [], penalty: 2.0, cap: 0) == base)

        let cappedBase: [Float16] = [60.0, 10.0, 0, 0, 0, 0, 0, 0]
        let penalized = apply(cappedBase, generated: [0, 1], penalty: 2.0, cap: 30)
        let cap: Float = 30, limit: Float = cap * 0.9999
        func expectedLogit(_ z: Float, _ p: Float) -> Float16 {
            let capped = cap * tanhf(z / cap) - p
            return Float16(cap * atanhf(max(min(capped, limit), -limit) / cap))
        }
        #expect(penalized[0] == expectedLogit(60.0, 2.0))
        #expect(penalized[1] == expectedLogit(10.0, 2.0))
        #expect(penalized[2] == 0)
    }

    @Test func presencePenalty_skipsPromptAndHitsGenerated() throws {
        let rig = try Rig(vocab: 64)
        var logits = [Float](repeating: 1.0, count: 64)
        logits[5] = 2.0
        var cfg = GenerationConfig(temperature: 0)
        cfg.presencePenalty = 1.5
        #expect(rig.draw(logits, config: cfg, position: 1, history: [5, 9]).id == 5)
        let hit = rig.draw(logits, config: cfg, position: 1, history: [9, 5])
        #expect(hit.id != 5)
        #expect(hit.path == .hostPenalty)
    }

    @Test func repetitionPenalty_matchesReferenceAcrossChangingHistories() throws {
        // Cross bitmap-word boundaries and reuse the sampler with unrelated,
        // empty, and shorter histories, as when a chat resets or continues.
        let vocab = 131
        let histories: [[Int32]] = [
            [0, 63, 64, 64, 127, 128, 130, -1, 131, .max],
            [64, 64, 1], [], [130], [0, 63, 64, 127, 128, 130],
        ]
        let values = (0..<vocab).map { Float(($0 % 17) - 8) * 50 }
        for cap: Float in [0, 30] {
            let rig = try Rig(vocab: vocab, logitSoftcap: cap)
            for penalty: Float in [1.3, 0.8, 1] {
                for history in histories {
                    rig.draw(values,
                             config: GenerationConfig(temperature: 0, repetitionPenalty: penalty),
                             history: history)
                    var expected = values.map(Float16.init)
                    if penalty != 1 {
                        for id in Set(history) where id >= 0 && Int(id) < vocab {
                            let index = Int(id)
                            let z = Float(expected[index])
                            if cap > 0 {
                                let capped = cap * tanhf(z / cap)
                                let penalized = capped > 0 ? capped / penalty : capped * penalty
                                let limit = cap * 0.9999
                                expected[index] = Float16(cap * atanhf(max(min(penalized, limit), -limit) / cap))
                            } else {
                                expected[index] = Float16(z > 0 ? z / penalty : z * penalty)
                            }
                        }
                    }
                    let actual = UnsafeBufferPointer(
                        start: rig.logits.contents().assumingMemoryBound(to: Float16.self),
                        count: vocab)
                    #expect(Array(actual) == expected)
                }
            }
        }
    }

    /// Temperature spread: a logit sharp enough that greedy would always pick
    /// index 0 should, under raised temperature, distribute mass across many
    /// tokens. Exercised through the enumerated top-k path (`topK == v`).
    /// The `topK == 0` branch is the Gumbel-max fast path (argmax over noised
    /// log-probs), which cannot return an out-of-range id by construction.
    @Test func raisedTemperature_spreadsMass() throws {
        let v = 32
        let rig = try Rig(vocab: v)
        var logits = [Float](repeating: 0.0, count: v)
        logits[0] = 8.0
        var counts = [Int](repeating: 0, count: v)
        let trials = 1600
        for t in 0..<trials {
            let cfg = GenerationConfig(temperature: 2.0, topK: v, seed: UInt64(t) &+ 1)
            let raw = rig.draw(logits, config: cfg, position: t).id
            let id = Int(raw)
            guard id >= 0 && id < v else { Issue.record("id \(raw) (0x\(String(raw, radix: 16))) out of range v=\(v)"); continue }
            counts[id] += 1
        }
        let maxShare = Double(counts.max() ?? trials) / Double(trials)
        let distinct = counts.filter { $0 > 0 }.count
        // Greedy would give a top-token share of 1.0; raised temperature must
        // pull it well below that. (Bound kept loose — this asserts spread, not
        // a precise distribution.)
        #expect(maxShare < 0.7, "top token share \(maxShare) — temperature did not spread mass")
        #expect(distinct > v / 4, "only \(distinct)/\(v) tokens drawn — too concentrated")
    }

    @Test(arguments: [20, 40, 64])
    func hierarchicalDefaultsMatchLegacyAfterSoftcapPenaltyAndSeedAdvance(topK: Int) throws {
        let rig = try Rig(vocab: 4099)
        let reference = try Sample(context: rig.ctx)
        let output = try #require(rig.ctx.device.makeBuffer(length: 4, options: .storageModeShared))
        let logits = (0..<rig.vocab).map { Float(($0 * 29) % 97 - 48) / 10 }
        for penalty: Float in [1, 1.1] {
            for position in [0, 1, 31, 1024] {
                for seed: UInt64 in [0, 42, UInt64.max] {
                    rig.writeLogits(logits)
                    let config = GenerationConfig(temperature: 0.85, topK: topK,
                      topP: 0.95, repetitionPenalty: penalty, seed: seed)
                    let cb = rig.ctx.queue.makeCommandBuffer()!
                    rig.sampler.sample(commandBuffer: cb, logits: rig.logits, probs: rig.probs,
                      history: [3, 3, 47, 4098], config: config, position: position, outToken: rig.outToken)
                    reference.encode(commandBuffer: cb, probs: rig.probs, outToken: output,
                      v: UInt32(rig.vocab), temperature: config.temperature, topK: UInt32(topK),
                      topP: config.topP!, seed: Sampler.seedFor(config: config, position: position))
                    cb.commit(); cb.waitUntilCompleted()
                    #expect(cb.status == .completed)
                    #expect(rig.outToken.contents().load(as: UInt32.self) == output.contents().load(as: UInt32.self))
                }
            }
        }
    }

}
