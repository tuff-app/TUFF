import Foundation
import Metal
import Testing
import TUFFValidationSupport
@testable import TUFFEngine

@Suite struct LowBitRoutedExpertTests {
    private struct Projection {
        let rows: Int, columns: Int, bits: Int, group: Int
        let codes: [UInt8], scales: [Float], biases: [Float]

        init(rows: Int, columns: Int, bits: Int, group: Int, rng: inout SplitMix64) {
            self.rows = rows; self.columns = columns; self.bits = bits; self.group = group
            codes = (0..<(rows * columns)).map { _ in UInt8(truncatingIfNeeded: rng.next() >> 20) & UInt8((1 << bits) - 1) }
            func bf(_ v: Float) -> Float { Quantization.bf16ToFloat(Quantization.bf16Bits(v)) }
            let top = Float((1 << bits) - 1)
            let s = (0..<(rows * columns / group)).map { _ in bf(rng.uniform(0.05, 0.1) / top) }
            scales = s
            biases = s.map { bf(-$0 * top / 2) }
        }

        func append(to bytes: inout [UInt8]) -> (UInt32, UInt32, UInt32) {
            let w = bytes.count
            bytes += [UInt8](repeating: 0, count: rows * columns * bits / 8)
            for (i, code) in codes.enumerated() {
                for b in 0..<bits where code >> UInt8(b) & 1 == 1 {
                    bytes[w + (i * bits + b) / 8] |= 1 << UInt8((i * bits + b) % 8)
                }
            }
            func bf16(_ values: [Float]) -> UInt32 {
                let at = UInt32(bytes.count)
                for v in values { let u = Quantization.bf16Bits(v); bytes += [UInt8(truncatingIfNeeded: u), UInt8(u >> 8)] }
                return at
            }
            let s = bf16(scales), b = bf16(biases)
            return (UInt32(w), s, b)
        }

        func times(_ x: [Float]) -> [Float] {
            (0..<rows).map { row in
                var sum = 0.0
                for c in 0..<columns {
                    let i = row * columns + c
                    sum += (Double(codes[i]) * Double(scales[i / group]) + Double(biases[i / group])) * Double(x[c])
                }
                return Float(sum)
            }
        }
    }

    private struct Expert {
        let gate: Projection, up: Projection, down: Projection
        let bytes: [UInt8], offsets: MoEExpertOffsets

        init(d: Int, f: Int, bits: (Int, Int, Int), group: Int, rng: inout SplitMix64) {
            gate = Projection(rows: f, columns: d, bits: bits.0, group: group, rng: &rng)
            up = Projection(rows: f, columns: d, bits: bits.1, group: group, rng: &rng)
            down = Projection(rows: d, columns: f, bits: bits.2, group: group, rng: &rng)
            var all = [UInt8]()
            let g = gate.append(to: &all), u = up.append(to: &all), w = down.append(to: &all)
            bytes = all
            offsets = MoEExpertOffsets(gateWOff: g.0, gateSOff: g.1, gateBOff: g.2,
                                       upWOff: u.0, upSOff: u.1, upBOff: u.2,
                                       downWOff: w.0, downSOff: w.1, downBOff: w.2)
        }

        func forward(_ x: [Float]) -> [Float] {
            let g = gate.times(x), u = up.times(x)
            return down.times(zip(g, u).map { Float(Float16($0 / (1 + exp(-$0)) * $1)) })
        }
    }

    @Test(arguments: [
        (2048, 512, 2, 2, 2, 64), (2048, 512, 3, 3, 3, 64), (2048, 512, 5, 5, 5, 64), (2048, 512, 6, 6, 6, 64),
        (2048, 512, 2, 2, 2, 32), (2048, 512, 3, 3, 3, 32), (2048, 512, 5, 5, 5, 32), (2048, 512, 6, 6, 6, 32),
        (2048, 512, 3, 3, 4, 64), (2048, 512, 4, 5, 5, 64), (2048, 512, 6, 6, 8, 64),
        (128, 64, 2, 2, 2, 64), (128, 64, 3, 3, 3, 64), (128, 64, 5, 5, 5, 32), (128, 64, 6, 6, 6, 64),
    ])
    func decodeMatchesTheCPUReference(_ c: (Int, Int, Int, Int, Int, Int)) throws {
        let (d, f, gb, ub, db, group) = c, top = 2
        var rng = SplitMix64(seed: UInt64(d + gb * 100 + ub * 10 + db + group * 1000))
        let experts = (0..<top).map { _ in Expert(d: d, f: f, bits: (gb, ub, db), group: group, rng: &rng) }
        let x = (0..<d).map { _ in Float(Float16(rng.uniform(-1, 1))) }
        let context = try MetalContext()
        let kernel = try MoE(context: context, siluActivation: true, specializedD: UInt32(d),
                             specializedF: UInt32(f), topKExperts: top, groupSize: group)
        let blobs = try experts.map { try #require(context.device.makeBuffer(bytes: $0.bytes, length: $0.bytes.count)) }
        let offsets = experts[0].offsets
        let widths = MoEExpertBitWidths(gate: UInt32(gb), up: UInt32(ub), down: UInt32(db))
        let arg = try #require(kernel.makeRoutedArgumentBuffer(routedBlobs: blobs, topK: UInt32(top)))
        let input = try #require(Fp16Buffer.make(context.device, values: x))
        let residual = try #require(Fp16Buffer.make(context.device, values: Array(repeating: 0, count: d)))
        let routing = try #require(Fp16Buffer.make(context.device, values: [0.25, 0.75]))
        let slots: [UInt32] = [1, 0]
        let slotBuffer = try #require(context.device.makeBuffer(bytes: slots, length: 8))
        let acts = try (0..<2).map { _ in try #require(Fp16Buffer.make(context.device, count: top * f)) }
        let out = try (0..<2).map { _ in try #require(Fp16Buffer.make(context.device, count: d)) }
        let cb = try #require(context.queue.makeCommandBuffer())
        kernel.encodeRoutedPersistentPhase1U16Load(commandBuffer: cb, routedArgBuffer: arg, routedBlobs: blobs,
            routedOffsets: offsets, x: input, acts: acts[0], d: UInt32(d), f: UInt32(f), topK: UInt32(top), bitWidths: widths)
        kernel.encodeRoutedPersistentPhase1SubsetU16Load(commandBuffer: cb, routedArgBuffer: arg, routedBlobs: blobs,
            routedOffsets: offsets, x: input, acts: acts[1], activeSlots: slotBuffer, activeSlotIndices: slots,
            activeCount: UInt32(top), d: UInt32(d), f: UInt32(f), topK: UInt32(top), bitWidths: widths)
        for i in 0..<2 {
            kernel.encodeRoutedPersistentPhase2Reduce(commandBuffer: cb, routedArgBuffer: arg, routedBlobs: blobs,
                routedOffsets: offsets, acts: acts[i], routingWeights: routing, residual: residual, y: out[i],
                d: UInt32(d), f: UInt32(f), topK: UInt32(top), bitWidths: widths)
        }
        cb.commit(); cb.waitUntilCompleted(); try checkCommandBufferError(cb)
        let a = experts[0].forward(x), b = experts[1].forward(x)
        let reference = (0..<d).map { 0.25 * a[$0] + 0.75 * b[$0] }
        let full = Fp16Buffer.read(out[0], count: d)
        #expect(full == Fp16Buffer.read(out[1], count: d))
        let rel = RelError.compute(actual: full, reference: reference)
        #expect(rel < 5e-3, "rel=\(rel)")
    }

    @Test(arguments: [(2, 64), (3, 64), (5, 64), (6, 64), (3, 32), (5, 32)])
    func prefillPathsMatchTheCPUReference(_ c: (Int, Int)) throws {
        let (bits, group) = c
        let d = 512, f = 128, rows = 40, topK = 2, count = 4
        var rng = SplitMix64(seed: UInt64(33 + bits * 10 + group))
        let experts = (0..<count).map { _ in Expert(d: d, f: f, bits: (bits, bits, bits), group: group, rng: &rng) }
        let hidden = (0..<(rows * d)).map { _ in Float16(rng.uniform(-1, 1)) }
        let pairs = (0..<rows).flatMap { t in (0..<topK).map { r in
            PrefillTokenExpertPair(token: UInt32(t), expert: UInt32((t * 3 + r) % count), rank: UInt32(r), weightBitsAndReserved: 0)
        } }
        let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
            pairs, queryCount: rows, topK: topK, numExperts: count, tileExpertCount: 16)
        let tile = try #require(routes.tiles.first)
        let groups = Array(routes.groups[Int(tile.groupStart)..<Int(tile.groupStart + tile.groupCount)])
        var reference = [Float](repeating: 0, count: rows * topK * d)
        for p in routes.sortedPairs {
            let y = experts[Int(p.expert)].forward(hidden[(Int(p.token) * d)..<((Int(p.token) + 1) * d)].map { Float($0) })
            let at = (Int(p.token) * topK + Int(p.rank)) * d
            reference.replaceSubrange(at..<(at + d), with: y)
        }
        let context = try MetalContext(), device = context.device
        let views = try groups.map { g in
            let bytes = experts[Int(g.expert)].bytes
            return TensorView(buffer: try #require(device.makeBuffer(bytes: bytes, length: bytes.count)),
                              offset: 0, length: UInt64(bytes.count), scaleOffset: 0, scaleLength: 0,
                              biasOffset: 0, biasLength: 0, shape: (0, g.expert, 0, 0), dtype: 0)
        }
        let binding = try PrefillStreamedTileBinding(expertIDs: groups.map { Int($0.expert) }, views: views)
        let x = try #require(Fp16Buffer.make(device, halves: hidden))
        let pairBuffer = try #require(device.makeBuffer(
            bytes: routes.sortedPairs, length: routes.sortedPairs.count * MemoryLayout<PrefillTokenExpertPair>.stride))
        let offsets = experts[0].offsets
        func run(_ encode: (MTLCommandBuffer, MTLBuffer) throws -> Void) throws {
            let y = try #require(Fp16Buffer.make(device, halves: [Float16](repeating: -77, count: rows * topK * d)))
            let cb = try #require(context.queue.makeCommandBuffer())
            try encode(cb, y)
            cb.commit(); cb.waitUntilCompleted(); try checkCommandBufferError(cb)
            let rel = RelError.compute(actual: Fp16Buffer.read(y, count: rows * topK * d), reference: reference)
            #expect(rel < 5e-3, "w\(bits)g\(group) rel=\(rel)")
        }
        let grouped = try PrefillGroupedRoutedMoE(context: context, siluActivation: true, bits: bits, groupSize: group)
        try run { cb, y in
            let params = PrefillGroupedRoutedMoEStreamedParams(
                pairStart: tile.pairStart, pairCount: tile.pairCount, d: UInt32(d), routedIntermediate: UInt32(f),
                topK: UInt32(topK), hiddenStrideElements: UInt32(d), binding: binding, offsets: offsets)
            try grouped.encodeStreamedBatched(
                commandBuffer: cb, hidden: x, sortedPairs: pairBuffer, routePartials: y,
                gateUpActScratch: try #require(device.makeBuffer(length: 3 * 32 * f * 2, options: .storageModePrivate)),
                downScratch: try #require(device.makeBuffer(length: 32 * d * 2, options: .storageModePrivate)),
                argumentBuffer: try grouped.makeStreamedArgumentBuffer(device: device, binding: binding),
                binding: binding, params: params, pairMicrobatchRows: 32)
        }
        guard #available(macOS 26.0, *) else { return }
        guard let batched = PrefillBatchedRoutedExperts(context: context, bits: bits, groupSize: group,
                                                        siluActivation: true) else {
            #expect(!device.supportsFamily(.apple8), "w\(bits)g\(group) must build on Apple8+")
            return
        }
        try run { cb, y in
            try batched.encodeTile(commandBuffer: cb, hidden: x, hiddenStrideElements: d, sortedPairs: pairBuffer,
                groups: groups, views: views, offsets: offsets, routePartials: y,
                scratch: try PrefillBatchedRoutedExperts.makeScratch(device: device, d: d, f: f), d: d, f: f, topK: topK)
        }
    }

    @Test(arguments: [
        (2, 64, 1), (2, 64, 2), (2, 64, 4), (2, 64, 8),
        (3, 64, 1), (3, 64, 2), (3, 64, 4), (3, 64, 8),
        (5, 64, 1), (5, 64, 2), (5, 64, 4), (5, 64, 8),
        (6, 64, 1), (6, 64, 2), (6, 64, 4), (6, 64, 8),
        (3, 32, 1), (3, 32, 2), (3, 32, 4), (3, 32, 8),
        (5, 32, 1), (5, 32, 2), (5, 32, 4), (5, 32, 8),
    ])
    func verifyRowsMatchDecodeBitForBit(_ c: (Int, Int, Int)) throws {
        let (bits, group, rows) = c
        let d = 64, f = 128, top = 4, experts = 4
        var rng = SplitMix64(seed: UInt64(bits * 10000 + group * 100 + rows))
        let pool = (0..<experts).map { _ in
            Expert(d: d, f: f, bits: (bits, bits, bits), group: group, rng: &rng)
        }
        let hidden = (0..<(rows * d)).map { _ in Float16(rng.uniform(-1, 1)) }
        let routing = (0..<(rows * top)).map { _ in Float16(rng.uniform(0.25, 0.75)) }
        let pairs = (0..<rows).flatMap { t in (0..<top).map { r in
            PrefillTokenExpertPair(token: UInt32(t), expert: UInt32(r), rank: UInt32(r),
                                    weight: routing[t * top + r])
        } }
        let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
            pairs, queryCount: rows, topK: top, numExperts: experts, tileExpertCount: experts)
        let groups = Array(routes.groups)
        let context = try MetalContext(), device = context.device
        let blobs = try pool.map { e in try #require(device.makeBuffer(bytes: e.bytes, length: e.bytes.count)) }
        let offsets = pool[0].offsets
        let widths = MoEExpertBitWidths(gate: UInt32(bits), up: UInt32(bits), down: UInt32(bits))
        let input = try #require(Fp16Buffer.make(device, halves: hidden))
        let routeBuffer = try #require(Fp16Buffer.make(device, halves: routing))
        let zero = try #require(Fp16Buffer.make(device, values: [Float](repeating: 0, count: d)))

        let decode = try MoE(context: context, siluActivation: true, specializedD: UInt32(d),
                             specializedF: UInt32(f), topKExperts: top, groupSize: group)
        let arg = try #require(decode.makeRoutedArgumentBuffer(routedBlobs: blobs, topK: UInt32(top)))
        let decodeOut = try #require(Fp16Buffer.make(device, count: rows * d))
        let decodeCB = try #require(context.queue.makeCommandBuffer())
        for row in 0..<rows {
            let acts = try #require(Fp16Buffer.make(device, count: top * f))
            decode.encodeRoutedPersistentPhase1U16Load(commandBuffer: decodeCB, routedArgBuffer: arg,
                routedBlobs: blobs, routedOffsets: offsets, x: input, xOffset: row * d * 2, acts: acts,
                d: UInt32(d), f: UInt32(f), topK: UInt32(top), bitWidths: widths)
            decode.encodeRoutedPersistentPhase2Reduce(commandBuffer: decodeCB, routedArgBuffer: arg,
                routedBlobs: blobs, routedOffsets: offsets, acts: acts, routingWeights: routeBuffer,
                routingWeightsOffset: row * top * 2, residual: zero, residualOffset: 0,
                y: decodeOut, yOffset: row * d * 2, d: UInt32(d), f: UInt32(f),
                topK: UInt32(top), bitWidths: widths)
        }
        decodeCB.commit(); decodeCB.waitUntilCompleted(); try checkCommandBufferError(decodeCB)

        let verify = try MoEVerifyRows(context: context, siluActivation: true, d: UInt32(d), f: UInt32(f),
                                       topKExperts: top, groupSize: group)
        let views = groups.map { g in
            TensorView(buffer: blobs[Int(g.expert)], offset: 0, length: UInt64(pool[Int(g.expert)].bytes.count),
                       scaleOffset: 0, scaleLength: 0, biasOffset: 0, biasLength: 0,
                       shape: (0, g.expert, 0, 0), dtype: 0)
        }
        let pairBuffer = try #require(device.makeBuffer(
            bytes: routes.sortedPairs,
            length: routes.sortedPairs.count * MemoryLayout<PrefillTokenExpertPair>.stride))
        let verifyActs = try #require(Fp16Buffer.make(device, count: routes.sortedPairs.count * f))
        let partials = try #require(device.makeBuffer(length: rows * top * d * MemoryLayout<Float>.stride,
                                                      options: .storageModeShared))
        let verifyOut = try #require(Fp16Buffer.make(device, count: rows * d))
        let verifyCB = try #require(context.queue.makeCommandBuffer())
        try verify.encodeTileExperts(commandBuffer: verifyCB, hidden: input, hiddenStride: d,
            sortedPairs: pairBuffer, groups: groups[...], views: views, offsets: offsets, bitWidths: widths,
            routeWeights: routeBuffer, acts: verifyActs, partials: partials, d: d, f: f, topK: top)
        verify.encodeReduce(commandBuffer: verifyCB, partials: partials, residual: zero, residualStride: 0,
            y: verifyOut, d: d, topK: top, rows: rows)
        verifyCB.commit(); verifyCB.waitUntilCompleted(); try checkCommandBufferError(verifyCB)

        let decoded = Fp16Buffer.readHalf(decodeOut, count: rows * d)
        let expected = decoded.map(\.bitPattern)
        let actual = Fp16Buffer.readHalf(verifyOut, count: rows * d).map(\.bitPattern)
        #expect(actual == expected, "bits=\(bits) group=\(group) rows=\(rows)")
        #expect(decoded.contains(where: { $0 != 0 }),
                "decode output is all zeros, bits=\(bits) group=\(group) rows=\(rows)")
        #expect(decoded.allSatisfy { $0.isFinite },
                "decode output has a non-finite value, bits=\(bits) group=\(group) rows=\(rows)")
    }
}
