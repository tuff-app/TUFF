import Testing
import Foundation
import Metal
@testable import TUFFEngine
import TUFFValidationSupport

@Suite struct PrefillAttentionTests {
    private struct Fixture {
        var q: [Float]
        var k: [Float]
        var v: [Float]
        var qStride: Int
        var kvStride: Int
        var oStride: Int
        var headDim: Int
        var qHeads: Int
        var kvHeads: Int
        var start: Int
        var chunk: Int
        var kvValid: Int
        var window: Int
        var scale: Float
        var bidirectionalBlock: Range<Int>?
    }

    @Test func prefillAttentionMatchesCPUReferenceFullAndSWA() throws {
        let cases: [(label: String, start: Int, chunk: Int, window: Int)] = [
            ("full-origin", 0, 3, 0),
            ("full-offset", 4, 3, 0),
            ("swa-inside-window", 2, 4, 16),
            ("swa-truncated", 7, 4, 5),
        ]

        for (index, c) in cases.enumerated() {
            let fixture = Self.makeFixture(start: c.start,
                                           chunk: c.chunk,
                                           window: c.window,
                                           seed: 0xA510 + UInt64(index))
            try Self.runAndCompare(fixture, label: c.label)
        }
    }

    @Test func prefillAttentionRingCapacityMatchesLinearReference() throws {
        let fixture = Self.makeFixture(start: 20,
                                       chunk: 4,
                                       window: 8,
                                       seed: 0xA611,
                                       headDim: 32,
                                       qHeads: 4,
                                       kvHeads: 2)
        let ringCapacity = 16
        var kRing = [Float](repeating: 0, count: ringCapacity * fixture.kvStride)
        var vRing = [Float](repeating: 0, count: ringCapacity * fixture.kvStride)
        for p in 0..<fixture.kvValid {
            let dst = (p % ringCapacity) * fixture.kvStride
            let src = p * fixture.kvStride
            kRing.replaceSubrange(dst..<(dst + fixture.kvStride),
                                  with: fixture.k[src..<(src + fixture.kvStride)])
            vRing.replaceSubrange(dst..<(dst + fixture.kvStride),
                                  with: fixture.v[src..<(src + fixture.kvStride)])
        }

        var ringFixture = fixture
        ringFixture.k = kRing
        ringFixture.v = vRing
        let actual = try Self.runKernel(ringFixture, kvRingCapacity: UInt32(ringCapacity))
        let reference = Self.reference(fixture)
        let maxAbs = RelError.maxAbsDiff(actual, reference)
        let rel = RelError.compute(actual: actual, reference: reference)
        #expect(maxAbs <= 2e-2, "ring prefill maxAbs=\(maxAbs) rel=\(rel)")
        #expect(rel <= 2e-2, "ring prefill rel=\(rel) maxAbs=\(maxAbs)")
    }

    @Test func prefillAttentionMasksFutureChunkTokens() throws {
        var fixture = Self.makeFixture(start: 5, chunk: 4, window: 0, seed: 0xA620)
        let qPerKV = fixture.qHeads / fixture.kvHeads
        for row in fixture.start..<fixture.kvValid {
            for kvh in 0..<fixture.kvHeads {
                for d in 0..<fixture.headDim {
                    let base = row * fixture.kvStride + kvh * fixture.headDim + d
                    fixture.k[base] = Float(row - fixture.start + 1) * 2.0 + Float(d) * 0.125
                    fixture.v[base] = Float(row - fixture.start + 1) * -2.0 - Float(d) * 0.125
                }
            }
        }

        let actual = try Self.runKernel(fixture)
        let reference = Self.reference(fixture)
        let maxAbs = RelError.maxAbsDiff(actual, reference)
        let rel = RelError.compute(actual: actual, reference: reference)
        #expect(maxAbs <= 2e-2, "future mask maxAbs=\(maxAbs) rel=\(rel) qPerKV=\(qPerKV)")
        #expect(rel <= 2e-2, "future mask rel=\(rel) maxAbs=\(maxAbs)")
    }

    @Test func prefillAttentionProductionDimsBoundedVisibility() throws {
        let cases: [(label: String, start: Int, chunk: Int, window: Int, headDim: Int, qHeads: Int, kvHeads: Int)] = [
            ("swa-current-key-at-1023", 1023, 1, 1, 256, 16, 8),
            ("swa-current-key-at-1024", 1024, 1, 1, 256, 16, 8),
            ("swa-current-key-at-4095", 4095, 1, 1, 256, 16, 8),
            ("full-origin", 0, 1, 0, 512, 16, 2),
            ("full-short-gqa", 3, 1, 0, 512, 16, 2),
            ("swa-production-window-1024", 1023, 4, 1024, 256, 16, 8),
            ("full-production-gqa", 31, 8, 0, 512, 16, 2),
        ]

        for (index, c) in cases.enumerated() {
            let fixture = Self.makeFixture(start: c.start,
                                           chunk: c.chunk,
                                           window: c.window,
                                           seed: 0xA730 + UInt64(index),
                                           headDim: c.headDim,
                                           qHeads: c.qHeads,
                                           kvHeads: c.kvHeads)
            try Self.runAndCompare(fixture, label: c.label)
        }
    }

    /// Full-attention shapes of the TUFF models the grouped TensorOps kernel
    /// serves, with each model's attention scale.
    private static let tensorOpsModelShapes:
        [(label: String, headDim: Int, qHeads: Int, kvHeads: Int, scale: Float,
          variant: PrefillTensorOpsVariant)] = [
        ("gemma4-26b-a4b", 512, 16, 2, 1.0,
         PrefillTensorOpsVariant(headsPerGroup: 8, headDim: 512)),
        ("gemma4-12b-qat", 512, 16, 1, 1.0,
         PrefillTensorOpsVariant(headsPerGroup: 8, headDim: 512)),
        ("gemma4-e2b", 512, 8, 1, 1.0,
         PrefillTensorOpsVariant(headsPerGroup: 8, headDim: 512)),
        ("gemma4-e4b", 512, 8, 2, 1.0,
         PrefillTensorOpsVariant(headsPerGroup: 4, headDim: 512)),
        ("qwen36-35b-a3b", 256, 16, 2, 0.0625,
         PrefillTensorOpsVariant(headsPerGroup: 8, headDim: 256)),
        ("qwen3.8-flash-next", 256, 24, 2, 0.0625,
         PrefillTensorOpsVariant(headsPerGroup: 4, headDim: 256)),
    ]

    // One key, each side of the first 64-key tile edge, one short of a later
    // edge, and a long exact multiple. The model-shape test below adds a
    // multi-tile count that is one past an edge.
    @Test(arguments: [1, 63, 64, 65, 255, 1_024])
    func tensorOps2DFullAttentionMatchesReferenceAtTileBoundaries(_ visibleKeys: Int) throws {
        let context = try MetalContext()
        let attention = try PrefillAttention(context: context)
        let variant = PrefillTensorOpsVariant(headsPerGroup: 8, headDim: 512)
        // GPU family is not the capability test: the pipeline compiles and
        // dispatches on the Apple8 M2. It is absent only below MSL 4.
        guard attention.tensorOpsAvailable(variant) else { return }
        let fixture = Self.makeFixture(start: visibleKeys - 1,
                                       chunk: 1,
                                       window: 0,
                                       seed: 0xA870 + UInt64(visibleKeys),
                                       headDim: 512,
                                       qHeads: 16,
                                       kvHeads: 2)
        let candidate = try Self.runKernel(
            fixture,
            path: .fullTensorOps2DValidityV2)
        let repeated = try Self.runKernel(
            fixture,
            path: .fullTensorOps2DValidityV2)
        let reference = Self.reference(fixture)
        let maxAbs = RelError.maxAbsDiff(candidate, reference)
        let rel = RelError.compute(actual: candidate, reference: reference)
        #expect(candidate == repeated,
                "TensorOps 2D full attention is not byte-stable at \(visibleKeys) keys")
        #expect(maxAbs <= 2e-2,
                "TensorOps 2D maxAbs=\(maxAbs) rel=\(rel) keys=\(visibleKeys)")
        #expect(rel <= 2e-2,
                "TensorOps 2D rel=\(rel) maxAbs=\(maxAbs) keys=\(visibleKeys)")
    }

    /// Every model shape against the CPU reference: a multi-token chunk at the
    /// origin, and one that crosses a 64-key tile edge several tiles in
    /// (causal inside the chunk).
    @Test(arguments: 0..<6)
    func tensorOpsMatchesReferenceForEveryTUFFModelShape(_ index: Int) throws {
        let shape = Self.tensorOpsModelShapes[index]
        let context = try MetalContext()
        let attention = try PrefillAttention(context: context)
        guard attention.tensorOpsAvailable(shape.variant) else { return }

        for (start, chunk) in [(0, 5), (190, 3)] {
            var fixture = Self.makeFixture(start: start,
                                           chunk: chunk,
                                           window: 0,
                                           seed: 0xA900 + UInt64(index * 16 + chunk),
                                           headDim: shape.headDim,
                                           qHeads: shape.qHeads,
                                           kvHeads: shape.kvHeads)
            fixture.scale = shape.scale
            let candidate = try Self.runKernel(fixture, path: .fullTensorOps2DValidityV2)
            let reference = Self.reference(fixture)
            let maxAbs = RelError.maxAbsDiff(candidate, reference)
            let rel = RelError.compute(actual: candidate, reference: reference)
            let label = "\(shape.label) start=\(start) chunk=\(chunk)"
            #expect(maxAbs <= 2e-2, "\(label) maxAbs=\(maxAbs) rel=\(rel)")
            #expect(rel <= 2e-2, "\(label) rel=\(rel) maxAbs=\(maxAbs)")
        }
    }

    /// A variant that fails to build falls back to the much slower tiled
    /// kernel, so on Apple8-or-newer hardware with MSL 4 every one must be
    /// present. This is also what keeps the guarded tests above from passing
    /// vacuously there. The hosted CI runner's virtual GPU is below Apple8 and
    /// its compiler rejects MPP cooperative tensors, so it checks the fallback.
    @Test func everyVariantBuildsWhereMSL4IsAvailable() throws {
        guard #available(macOS 26.0, *) else { return }
        let context = try MetalContext()
        guard context.device.supportsFamily(.apple8) else { return }
        let attention = try PrefillAttention(context: context)
        for variant in PrefillTensorOpsVariant.all {
            #expect(attention.tensorOpsAvailable(variant), "\(variant.functionName)")
        }
    }

    @Test func selectorPicksTheLargestGroupThatSharesOneKVHead() {
        for shape in Self.tensorOpsModelShapes {
            let params = Self.selectorParams(headDim: shape.headDim,
                                             qHeads: shape.qHeads,
                                             kvHeads: shape.kvHeads)
            #expect(PrefillTensorOpsVariant.select(params: params) == shape.variant,
                    "\(shape.label)")
        }
        let slidingAndMiniMax: [(Int, Int, Int, PrefillTensorOpsVariant)] = [
            (256, 16, 8, PrefillTensorOpsVariant(headsPerGroup: 2, headDim: 256)),
            (256, 8, 1, PrefillTensorOpsVariant(headsPerGroup: 8, headDim: 256)),
            (256, 8, 2, PrefillTensorOpsVariant(headsPerGroup: 4, headDim: 256)),
            (128, 48, 8, PrefillTensorOpsVariant(headsPerGroup: 2, headDim: 128)),
        ]
        for (headDim, qHeads, kvHeads, variant) in slidingAndMiniMax {
            #expect(PrefillTensorOpsVariant.select(
                params: Self.selectorParams(headDim: headDim, qHeads: qHeads,
                                            kvHeads: kvHeads)) == variant,
                    "\(headDim)/\(qHeads)/\(kvHeads)")
        }
    }

    @Test func selectorRejectsShapesWithNoCompiledVariant() {
        // GPT-OSS geometry: 64-wide heads have no variant.
        #expect(PrefillTensorOpsVariant.select(
            params: Self.selectorParams(headDim: 64, qHeads: 64, kvHeads: 8)) == nil)
        // An odd group cannot fill eight rows.
        #expect(PrefillTensorOpsVariant.select(
            params: Self.selectorParams(headDim: 256, qHeads: 9, kvHeads: 3)) == nil)
    }

    /// Sliding windows, FP16 ring wrap, and bidirectional image blocks all
    /// run on TensorOps now, so each has to match the CPU reference.
    @Test(arguments: [
        // label, headDim, qHeads, kvHeads, start, chunk, window, ring
        ("gemma26b-sliding-inside-window", 256, 16, 8, 40, 9, 1_024, 0),
        ("gemma26b-sliding-ring-wrap", 256, 16, 8, 1_300, 13, 1_024, 1_152),
        ("gemma-e2b-sliding-clipped", 256, 8, 1, 700, 7, 512, 0),
        ("gemma-e4b-sliding-ring-wrap", 256, 8, 2, 900, 6, 512, 640),
        ("minimax-full", 128, 48, 8, 150, 7, 0, 0),
    ])
    func tensorOpsMatchesReferenceForWindowsRingsAndMiniMax(
        _ c: (String, Int, Int, Int, Int, Int, Int, Int)
    ) throws {
        let (label, headDim, qHeads, kvHeads, start, chunk, window, ring) = c
        let fixture = Self.makeFixture(start: start, chunk: chunk, window: window,
                                       seed: 0xB100 + UInt64(start + chunk),
                                       headDim: headDim, qHeads: qHeads, kvHeads: kvHeads)
        let context = try MetalContext()
        let attention = try PrefillAttention(context: context)
        let variant = try #require(PrefillTensorOpsVariant.select(
            params: Self.selectorParams(headDim: headDim, qHeads: qHeads, kvHeads: kvHeads)))
        guard attention.tensorOpsAvailable(variant) else { return }

        let candidate = ring > 0
            ? try Self.runKernel(Self.ringFixture(fixture, capacity: ring),
                                 kvRingCapacity: UInt32(ring),
                                 path: .fullTensorOps2DValidityV2)
            : try Self.runKernel(fixture, path: .fullTensorOps2DValidityV2)
        let reference = Self.reference(fixture)
        let maxAbs = RelError.maxAbsDiff(candidate, reference)
        let rel = RelError.compute(actual: candidate, reference: reference)
        #expect(maxAbs <= 2e-2, "\(label) maxAbs=\(maxAbs) rel=\(rel)")
        #expect(rel <= 2e-2, "\(label) rel=\(rel) maxAbs=\(maxAbs)")
    }

    /// Image blocks: bidirectional inside the block on sliding layers, and on
    /// Gemma 4 12B's full layers, which allow it.
    @Test func tensorOpsHonoursBidirectionalImageBlocks() throws {
        let context = try MetalContext()
        let attention = try PrefillAttention(context: context)
        let cases: [(String, Int, Int, Int, Int, Bool)] = [
            ("sliding-26b", 256, 16, 8, 1_024, false),
            ("full-12b", 512, 16, 1, 0, true),
        ]
        for (label, headDim, qHeads, kvHeads, window, allowsFull) in cases {
            let variant = try #require(PrefillTensorOpsVariant.select(
                params: Self.selectorParams(headDim: headDim, qHeads: qHeads, kvHeads: kvHeads)))
            guard attention.tensorOpsAvailable(variant) else { continue }
            var fixture = Self.makeFixture(start: 60, chunk: 24, window: window,
                                           seed: 0xB200 + UInt64(headDim),
                                           headDim: headDim, qHeads: qHeads, kvHeads: kvHeads)
            fixture.bidirectionalBlock = 66..<79
            let candidate = try Self.runKernel(fixture,
                                               path: .fullTensorOps2DValidityV2,
                                               allowsBidirectionalFullAttention: allowsFull)
            let tiled = try Self.runKernel(fixture, path: .causalTiled,
                                           allowsBidirectionalFullAttention: allowsFull)
            let reference = Self.reference(fixture)
            #expect(RelError.maxAbsDiff(candidate, reference) <= 2e-2, "\(label)")
            #expect(RelError.maxAbsDiff(candidate, tiled) <= 2e-2, "\(label)")
        }
    }

    private static func ringFixture(_ fixture: Fixture, capacity: Int) -> Fixture {
        var kRing = [Float](repeating: 0, count: capacity * fixture.kvStride)
        var vRing = [Float](repeating: 0, count: capacity * fixture.kvStride)
        for position in 0..<fixture.kvValid {
            let destination = (position % capacity) * fixture.kvStride
            let source = position * fixture.kvStride
            kRing.replaceSubrange(destination..<(destination + fixture.kvStride),
                                  with: fixture.k[source..<(source + fixture.kvStride)])
            vRing.replaceSubrange(destination..<(destination + fixture.kvStride),
                                  with: fixture.v[source..<(source + fixture.kvStride)])
        }
        var ring = fixture
        ring.k = kRing
        ring.v = vRing
        return ring
    }

    @Test func preferredTensorOpsPathUsesSafeHardwareFallback() throws {
        let context = try MetalContext()
        let attention = try PrefillAttention(context: context)
        let fixture = Self.makeFixture(start: 128,
                                       chunk: 1,
                                       window: 0,
                                       seed: 0xA872,
                                       headDim: 512,
                                       qHeads: 16,
                                       kvHeads: 2)
        let preferred = try Self.runKernel(
            fixture,
            path: .fullTensorOps2DPreferred)
        let reference = Self.reference(fixture)
        let maxAbs = RelError.maxAbsDiff(preferred, reference)
        let rel = RelError.compute(actual: preferred, reference: reference)
        #expect(maxAbs <= 2e-2,
                "preferred TensorOps maxAbs=\(maxAbs) rel=\(rel)")
        #expect(rel <= 2e-2,
                "preferred TensorOps rel=\(rel) maxAbs=\(maxAbs)")
        if attention.tensorOpsAvailable(
            PrefillTensorOpsVariant(headsPerGroup: 8, headDim: 512)) {
            let explicit = try Self.runKernel(fixture, path: .fullTensorOps2DValidityV2)
            #expect(preferred == explicit)
        } else {
            let baseline = try Self.runKernel(fixture, path: .causalTiled)
            #expect(preferred == baseline)
        }
    }

    @Test func preferredPathUsesTiledWhenTensorOpsIsUnavailable() throws {
        let fixture = Self.makeFixture(start: 128,
                                       chunk: 8,
                                       window: 0,
                                       seed: 0xA873,
                                       headDim: 512,
                                       qHeads: 16,
                                       kvHeads: 2)
        let preferred = try Self.runKernel(fixture,
                                           path: .fullTensorOps2DPreferred,
                                           simulatingMissingTensorOps: true)
        let tiled = try Self.runKernel(fixture, path: .causalTiled)
        #expect(preferred == tiled)
    }

    private static func selectorParams(headDim: Int, qHeads: Int, kvHeads: Int)
        -> PrefillAttentionParams {
        PrefillAttentionParams(startPosition: 100,
                               queryCount: 8,
                               headDim: UInt32(headDim),
                               numQHeads: UInt32(qHeads),
                               numKVHeads: UInt32(kvHeads),
                               kvValidCount: 108,
                               slidingWindow: 108,
                               kvTokenStrideElements: UInt32(kvHeads * headDim),
                               qTokenStrideElements: UInt32(qHeads * headDim),
                               oTokenStrideElements: UInt32(qHeads * headDim),
                               scale: 1.0)
    }

    private static func makeFixture(start: Int,
                                    chunk: Int,
                                    window: Int,
                                    seed: UInt64,
                                    headDim: Int = 8,
                                    qHeads: Int = 4,
                                    kvHeads: Int = 2) -> Fixture {
        let qStride = qHeads * headDim + 3
        let kvStride = kvHeads * headDim + 5
        let oStride = qHeads * headDim + 7
        let kvValid = start + chunk
        var rng = SeedTree(seed).key("prefill-attn-start\(start)-chunk\(chunk)-window\(window)")
        var q = [Float](repeating: 0, count: chunk * qStride)
        var k = [Float](repeating: 0, count: kvValid * kvStride)
        var v = [Float](repeating: 0, count: kvValid * kvStride)

        for t in 0..<chunk {
            for h in 0..<qHeads {
                for d in 0..<headDim {
                    q[t * qStride + h * headDim + d] = rng.uniform(-0.35, 0.35)
                }
            }
        }
        for pos in 0..<kvValid {
            for h in 0..<kvHeads {
                for d in 0..<headDim {
                    k[pos * kvStride + h * headDim + d] = rng.uniform(-0.35, 0.35)
                    v[pos * kvStride + h * headDim + d] = rng.uniform(-0.35, 0.35)
                }
            }
        }

        return Fixture(q: q, k: k, v: v,
                       qStride: qStride, kvStride: kvStride, oStride: oStride,
                       headDim: headDim, qHeads: qHeads, kvHeads: kvHeads,
                       start: start, chunk: chunk, kvValid: kvValid,
                       window: window, scale: 1.0)
    }

    @Test func prefillAttentionParamsLayoutMatchesMSL() throws {
        #expect(MemoryLayout<PrefillAttentionParams>.size == 52)
        #expect(MemoryLayout<PrefillAttentionParams>.stride == 52)

        let params = PrefillAttentionParams(startPosition: 3,
                                            queryCount: 5,
                                            headDim: 7,
                                            numQHeads: 11,
                                            numKVHeads: 1,
                                            kvValidCount: 17,
                                            slidingWindow: 19,
                                            kvTokenStrideElements: 23,
                                            qTokenStrideElements: 29,
                                            oTokenStrideElements: 31,
                                            scale: 1.25,
                                            bidirectionalBlockStart: 37,
                                            bidirectionalBlockEnd: 41)
        let ctx = try MetalContext()
        let prefill = try PrefillAttention(context: ctx)
        guard let out = ctx.device.makeBuffer(length: 13 * MemoryLayout<UInt32>.size,
                                              options: .storageModeShared) else {
            Issue.record("alloc failed")
            return
        }

        let cb = ctx.queue.makeCommandBuffer()!
        prefill.encodeParamsSmoke(commandBuffer: cb, params: params, out: out)
        cb.commit()
        cb.waitUntilCompleted()

        let ptr = out.contents().bindMemory(to: UInt32.self, capacity: 11)
        let fields = (0..<13).map { ptr[$0] }
        #expect(fields[0] == params.startPosition)
        #expect(fields[1] == params.queryCount)
        #expect(fields[2] == params.headDim)
        #expect(fields[3] == params.numQHeads)
        #expect(fields[4] == params.numKVHeads)
        #expect(fields[5] == params.kvValidCount)
        #expect(fields[6] == params.slidingWindow)
        #expect(fields[7] == params.kvTokenStrideElements)
        #expect(fields[8] == params.qTokenStrideElements)
        #expect(fields[9] == params.oTokenStrideElements)
        #expect(fields[10] == params.scale.bitPattern)
        #expect(fields[11] == params.bidirectionalBlockStart)
        #expect(fields[12] == params.bidirectionalBlockEnd)
    }

    @Test func imageBlockIsBidirectionalOnSlidingLayersAndCausalOnFullLayers() throws {
        var fixture = Self.makeFixture(start: 4, chunk: 6, window: 5, seed: 0xA621)
        fixture.bidirectionalBlock = 5..<9

        let actual = try Self.runKernel(fixture)
        let reference = Self.reference(fixture)
        let maxAbs = RelError.maxAbsDiff(actual, reference)
        let rel = RelError.compute(actual: actual, reference: reference)
        #expect(maxAbs <= 2e-2, "image block maxAbs=\(maxAbs) rel=\(rel)")
        #expect(rel <= 2e-2, "image block rel=\(rel) maxAbs=\(maxAbs)")

        // A full-attention layer stays causal for the same image block.
        var full = Self.makeFixture(start: 4, chunk: 6, window: 0, seed: 0xA622)
        full.bidirectionalBlock = 5..<9
        let fullActual = try Self.runKernel(full)
        full.bidirectionalBlock = nil
        let fullReference = Self.reference(full)
        let fullMaxAbs = RelError.maxAbsDiff(fullActual, fullReference)
        let fullRel = RelError.compute(actual: fullActual, reference: fullReference)
        #expect(fullMaxAbs <= 2e-2, "full image mask maxAbs=\(fullMaxAbs) rel=\(fullRel)")
        #expect(fullRel <= 2e-2, "full image mask rel=\(fullRel) maxAbs=\(fullMaxAbs)")
    }

    private static func runAndCompare(_ fixture: Fixture, label: String) throws {
        let actual = try Self.runKernel(fixture)
        let reference = Self.reference(fixture)
        let maxAbs = RelError.maxAbsDiff(actual, reference)
        let rel = RelError.compute(actual: actual, reference: reference)
        #expect(maxAbs <= 2e-2, "\(label) maxAbs=\(maxAbs) rel=\(rel)")
        #expect(rel <= 2e-2, "\(label) rel=\(rel) maxAbs=\(maxAbs)")
    }

    private static func runKernel(
        _ fixture: Fixture,
        kvRingCapacity: UInt32 = 0,
        path: RuntimePrefillAttentionPath = .causalTiled,
        simulatingMissingTensorOps: Bool = false,
        layerKindOverride: PrefillAttentionLayerKind? = nil,
        allowsBidirectionalFullAttention: Bool = false
    ) throws -> [Float] {
        let ctx = try MetalContext()
        let prefill = try PrefillAttention(
            context: ctx, simulatingMissingTensorOps: simulatingMissingTensorOps)
        let qPrefix = 17
        let kPrefix = 19
        let vPrefix = 23
        let oPrefix = 29
        let outCount = oPrefix + fixture.chunk * fixture.oStride

        guard let qBuf = Fp16Buffer.make(ctx.device,
                                         values: [Float](repeating: 0, count: qPrefix) + fixture.q),
              let kBuf = Fp16Buffer.make(ctx.device,
                                         values: [Float](repeating: 0, count: kPrefix) + fixture.k),
              let vBuf = Fp16Buffer.make(ctx.device,
                                         values: [Float](repeating: 0, count: vPrefix) + fixture.v),
              let outBuf = Fp16Buffer.make(ctx.device, count: outCount) else {
            Issue.record("alloc failed")
            return []
        }

        let params = PrefillAttentionParams(
            startPosition: UInt32(fixture.start),
            queryCount: UInt32(fixture.chunk),
            headDim: UInt32(fixture.headDim),
            numQHeads: UInt32(fixture.qHeads),
            numKVHeads: UInt32(fixture.kvHeads),
            kvValidCount: UInt32(fixture.kvValid),
            slidingWindow: UInt32(fixture.window),
            kvTokenStrideElements: UInt32(fixture.kvStride),
            qTokenStrideElements: UInt32(fixture.qStride),
            oTokenStrideElements: UInt32(fixture.oStride),
            scale: fixture.scale,
            bidirectionalBlockStart: UInt32(fixture.bidirectionalBlock?.lowerBound ?? 0),
            bidirectionalBlockEnd: UInt32(fixture.bidirectionalBlock?.upperBound ?? 0))

        let cb = ctx.queue.makeCommandBuffer()!
        prefill.encodeCausal(commandBuffer: cb,
                             q: qBuf,
                             qOffset: qPrefix * MemoryLayout<Float16>.size,
                             k: kBuf,
                             kOffset: kPrefix * MemoryLayout<Float16>.size,
                             v: vBuf,
                             vOffset: vPrefix * MemoryLayout<Float16>.size,
                             out: outBuf,
                             outOffset: oPrefix * MemoryLayout<Float16>.size,
                             params: params,
                             kvRingCapacity: kvRingCapacity,
                             layerKind: layerKindOverride
                                 ?? (fixture.window == 0 ? .full : .slidingWindow),
                             allowsBidirectionalFullAttention: allowsBidirectionalFullAttention,
                             path: path)
        cb.commit()
        cb.waitUntilCompleted()
        try checkCommandBufferError(cb)

        let out = Fp16Buffer.read(outBuf, count: outCount)
        var compact = [Float](repeating: 0, count: fixture.chunk * fixture.qHeads * fixture.headDim)
        for t in 0..<fixture.chunk {
            for h in 0..<fixture.qHeads {
                for d in 0..<fixture.headDim {
                    compact[(t * fixture.qHeads + h) * fixture.headDim + d] =
                        out[oPrefix + t * fixture.oStride + h * fixture.headDim + d]
                }
            }
        }
        return compact
    }



    private static func reference(_ fixture: Fixture) -> [Float] {
        var out = [Float](repeating: 0, count: fixture.chunk * fixture.qHeads * fixture.headDim)
        let qPerKV = fixture.qHeads / fixture.kvHeads
        for t in 0..<fixture.chunk {
            let absQ = fixture.start + t
            let first: Int
            if fixture.window == 0 {
                first = 0
            } else {
                first = max(0, absQ + 1 - fixture.window)
            }
            let isBidirectional = fixture.bidirectionalBlock?.contains(absQ) == true
            let last = min(
                fixture.kvValid,
                isBidirectional ? fixture.bidirectionalBlock!.upperBound : absQ + 1)
            for qh in 0..<fixture.qHeads {
                let kvh = qh / qPerKV
                var scores: [Float] = []
                scores.reserveCapacity(last - first)
                for key in first..<last {
                    var score: Float = 0
                    for d in 0..<fixture.headDim {
                        let qv = fixture.q[t * fixture.qStride + qh * fixture.headDim + d]
                        let kv = fixture.k[key * fixture.kvStride + kvh * fixture.headDim + d]
                        score += qv * kv
                    }
                    scores.append(score * fixture.scale)
                }
                let maxScore = scores.max() ?? -.infinity
                // The same values in the same order as before, computed once
                // per head instead of once per output element.
                let weights = scores.map { Foundation.exp($0 - maxScore) }
                var denom: Float = 0
                for w in weights {
                    denom += w
                }
                for d in 0..<fixture.headDim {
                    var acc: Float = 0
                    for (i, key) in (first..<last).enumerated() {
                        acc += weights[i] * fixture.v[key * fixture.kvStride + kvh * fixture.headDim + d]
                    }
                    out[(t * fixture.qHeads + qh) * fixture.headDim + d] = denom > 0 ? acc / denom : 0
                }
            }
        }
        return out
    }
}
