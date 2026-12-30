import Foundation
import Metal
import Testing
import TUFFValidationSupport
@testable import TUFFEngine
import TUFFTestSupport

/// A speculative verification row must be bit-identical to the decode step
/// for the same token, or a speculative reply can drift from plain decode.
@Suite(.serialized) struct VerifyExactnessTests {
    /// Bonsai 2 2B: the Prism 2-bit path.
    @Test(.enabled(if: laneProvides("TUFF_PRISM_2B_OUTPUT")))
    func prismVerifyMatchesDecode() async throws {
        try await check(ProcessInfo.processInfo.environment["TUFF_PRISM_2B_OUTPUT"])
    }

    /// A dense 4-bit Qwen hybrid (Qwen 3.8 27B in the models lane): the int4
    /// path, whose verification builds q and k with the prefill epilogue.
    @Test(.enabled(if: laneProvides("TUFF_QWEN_DENSE_OUTPUT")))
    func int4VerifyMatchesDecode() async throws {
        try await check(ProcessInfo.processInfo.environment["TUFF_QWEN_DENSE_OUTPUT"])
    }

    /// Any model named by TUFF_VERIFY_MODEL, for quick runs on one model.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TUFF_VERIFY_MODEL"] != nil))
    func namedModelVerifyMatchesDecode() async throws {
        try await check(ProcessInfo.processInfo.environment["TUFF_VERIFY_MODEL"])
    }

    /// The same checks after a prompt longer than the sliding window. On E2B
    /// and E4B (window 512) every sliding layer reads a ring that has
    /// wrapped. On 26B (window 1024) the ring is as long as the context here,
    /// so it checks windowed reads past the window without a wrap.
    /// TUFF_VERIFY_LONG_MODEL names a model with sliding-window layers.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TUFF_VERIFY_LONG_MODEL"] != nil))
    func namedModelVerifyMatchesDecodeAfterRingWrap() async throws {
        try await check(ProcessInfo.processInfo.environment["TUFF_VERIFY_LONG_MODEL"],
                        prefix: 1_100, maxContext: 1_280)
    }

    /// Qwen 4's sparse attention past its 2,048-token budget. The prefix is
    /// prefilled twice, about 7 minutes for Qwen 4 35B-A3B on a 16 GB M2.
    /// TUFF_VERIFY_SPARSE_MODEL names a model with the attention indexer.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TUFF_VERIFY_SPARSE_MODEL"] != nil))
    func namedModelVerifyMatchesDecodeWithSparseAttention() async throws {
        try await check(ProcessInfo.processInfo.environment["TUFF_VERIFY_SPARSE_MODEL"],
                        prefix: 2_100, maxContext: 2_304)
    }

    private func check(_ path: String?, prefix: Int = 0, maxContext requestedContext: Int = 128) async throws {
        let path = try #require(path)
        let context = try MetalContext()
        // A model too large for this Mac streams the layers that do not fit.
        let model = try Model.load(directoryURL: URL(fileURLWithPath: path), device: context.device,
            denseResidency: .automatic(weightBudgetBytes: ProcessInfo.processInfo.physicalMemory / 2))
        // A model with Qwen's attention indexer builds it only for a context
        // past the budget; below the threshold it still keeps the index.
        let indexer = model.config.attentionIndexer
        let maxContext = indexer.isEnabled
            ? max(requestedContext, indexer.budget + indexer.compressRatio + 64) : requestedContext
        let decode = try RealForwardRunner(model: model, context: context, maxContext: maxContext)
        let verify = try RealForwardRunner(model: model, context: context, maxContext: maxContext)
        #expect(verify.supportsSpeculativeVerification)
        // A hyper-connection residual is every stream.
        let hyperConnections = model.config.hyperConnection.isEnabled
        let width = model.config.hiddenSize * max(1, model.config.hyperConnection.streamCount)
        let vocab = model.config.vocabSize
        let logits = try #require(context.device.makeBuffer(length: model.config.vocabSize * 2,
                                                            options: .storageModeShared))
        if prefix > 0 {
            // Arbitrary in-vocabulary tokens, prefilled identically into both.
            let tokens = (0..<prefix).map { Int32(1_000 + ($0 * 7_919) % 20_000) }
            for runner in [decode, verify] {
                _ = try await runner.prefillChunked(tokens: tokens[...], startPosition: 0,
                    outputMode: .logits, config: .production(chunkTokens: 32), into: logits,
                    onProgress: { _ in })
            }
        }
        let prompt: [Int32] = [9707, 11, 1246, 525, 498, 30, 358, 1079, 264, 1273]
        for (offset, token) in prompt.enumerated() {
            try await decode.produce(token: token, position: prefix + offset, into: logits)
            try await verify.produce(token: token, position: prefix + offset, into: logits)
        }
        let token: Int32 = 576
        let position = prefix + prompt.count
        var decodeLayers: [Int: [Float]] = [:]
        decode.debugLayerSink = { layer in
            decodeLayers[layer] = Fp16Buffer.read(decode.debugResidual, count: width).map { Float($0) }
        }
        try await decode.produce(token: token, position: position, into: logits)
        decode.debugLayerSink = nil
        var verifyLayers: [Int: [Float]] = [:]
        verify.debugChunkLayerSink = { layer, row in verifyLayers[layer + 1] = row }
        _ = try await verify.verifySpeculativeBlock(tokens: [token], startPosition: position, into: logits)
        verify.debugChunkLayerSink = nil
        try await verify.commitSpeculativePrefix(1)
        var firstMismatch: Int?
        for layer in 1...model.config.numLayers {
            let a = try #require(decodeLayers[layer], "missing decode output for layer \(layer)")
            let b = try #require(verifyLayers[layer], "missing verify output for layer \(layer)")
            #expect(a.count == b.count, "layer \(layer) width mismatch")
            let differing = zip(a, b).filter { $0.bitPattern != $1.bitPattern }.count
            let worst = zip(a, b).map { abs($0 - $1) }.max() ?? 0
            print("layer \(layer) linear=\(model.config.layerIsLinear(layer - 1)) differing=\(differing) worst=\(worst)")
            if differing > 0, firstMismatch == nil { firstMismatch = layer }
        }
        #expect(firstMismatch == nil, "first differing layer output: \(String(describing: firstMismatch))")

        // Blocks of 1...6 rows from one start: the block's last row must equal
        // the decode step for that position, so every row of a longer block
        // is covered too.
        let continuation: [Int32] = [1207, 374, 264, 1296, 315, 2038]
        let start = position + 1
        let layers = model.config.numLayers
        var decodeFinal: [[Float]] = []
        var decodeTokens: [Int32] = []
        var decodeLogits: [[Float]] = []
        let decodeStart = try decode.capturePrefixCheckpoint()
        for (offset, next) in continuation.enumerated() {
            var final: [Float] = []
            decode.debugLayerSink = { layer in
                if layer == layers {
                    final = Fp16Buffer.read(decode.debugResidual, count: width).map { Float($0) }
                }
            }
            try await decode.produce(token: next, position: start + offset, into: logits)
            decode.debugLayerSink = nil
            decodeFinal.append(final)
            decodeTokens.append(Int32(bitPattern: decode.lastGreedyToken))
            decodeLogits.append(Fp16Buffer.read(logits, count: vocab))
        }
        for count in 1...continuation.count {
            var last: [Float] = []
            verify.debugChunkLayerSink = { layer, row in if layer == layers - 1 { last = row } }
            let result = try await verify.verifySpeculativeBlock(tokens: Array(continuation[0..<count]),
                                                                 startPosition: start, into: logits)
            verify.debugChunkLayerSink = nil
            try await verify.commitSpeculativePrefix(0)
            // The head's token after every row is the decode step's.
            #expect(Array(result.targetTokenIDs.dropFirst()) == Array(decodeTokens[0..<count]))
            let differing = zip(last, decodeFinal[count - 1]).filter { $0 != $1 }.count
            print("block rows=\(count) differing=\(differing)")
            #expect(!last.isEmpty && differing == 0)
            if hyperConnections {
                // Every row's logits, not only its argmax, are decode's.
                for row in 0..<count {
                    let rowLogits = try #require(verify.debugHyperConnectionVerifyLogits(row: row))
                    let differingLogits = zip(rowLogits.map { Float($0) }, decodeLogits[row])
                        .filter { $0.bitPattern != $1.bitPattern }.count
                    #expect(differingLogits == 0, "rows=\(count) row=\(row) logits differing=\(differingLogits)")
                }
            }
        }

        // A sampled request verifies with every row's logits and draws from
        // them as decode would, so each row must be the logits decode's own
        // logits head writes for that token, bit for bit.
        if verify.supportsSampledSpeculativeVerification {
            try decode.rewind(to: decodeStart)
            decode.selectHead(pureGreedy: false)
            var sampledDecodeLogits: [[UInt16]] = []
            for (offset, next) in continuation.enumerated() {
                try await decode.produce(token: next, position: start + offset, into: logits)
                sampledDecodeLogits.append(Array(UnsafeBufferPointer(
                    start: logits.contents().bindMemory(to: UInt16.self, capacity: vocab), count: vocab)))
            }
            decode.selectHead(pureGreedy: true)
            let rowBytes = vocab * MemoryLayout<Float16>.stride
            let rowLogits = try #require(context.device.makeBuffer(
                length: continuation.count * rowBytes, options: .storageModeShared))
            for count in 1...continuation.count {
                memset(rowLogits.contents(), 0xFF, rowLogits.length)
                _ = try await verify.verifySpeculativeBlockLogits(
                    tokens: Array(continuation[0..<count]), startPosition: start, rowLogits: rowLogits)
                try await verify.commitSpeculativePrefix(0)
                for row in 0..<count {
                    let pointer = (rowLogits.contents() + row * rowBytes)
                        .bindMemory(to: UInt16.self, capacity: vocab)
                    let differing = (0..<vocab).filter { pointer[$0] != sampledDecodeLogits[row][$0] }.count
                    print("sampled rows=\(count) row=\(row) logits differing=\(differing)")
                    #expect(differing == 0, "sampled rows=\(count) row=\(row) logits differing=\(differing)")
                }
            }
        }

        // A partial accept rebuilds the recurrent state from the block's
        // journal. The next block must still match decode bit for bit. A
        // hyper-connection model also checks its replay without the journal.
        let blockStart = try verify.capturePrefixCheckpoint()
        let journalModes = hyperConnections ? [true, false] : [true]
        for journal in journalModes {
        verify.debugUsesHyperConnectionJournal = journal
        defer { verify.debugUsesHyperConnectionJournal = true }
        for accepted in 1...4 {
            _ = try await verify.verifySpeculativeBlock(tokens: Array(continuation[0..<5]),
                                                        startPosition: start, into: logits)
            try await verify.commitSpeculativePrefix(accepted)
            var last: [Float] = []
            verify.debugChunkLayerSink = { layer, row in if layer == layers - 1 { last = row } }
            _ = try await verify.verifySpeculativeBlock(tokens: [continuation[accepted]],
                                                        startPosition: start + accepted, into: logits)
            verify.debugChunkLayerSink = nil
            try await verify.commitSpeculativePrefix(0)
            let differing = zip(last, decodeFinal[accepted]).filter { $0 != $1 }.count
            print("partial accept=\(accepted) journal=\(journal) differing=\(differing)")
            #expect(!last.isEmpty && differing == 0)
            // Back to the shared start for the next case.
            try verify.rewind(to: blockStart)
        }
        }

        // TUFF_VERIFY_BENCH=1 times a decode step against verification
        // blocks from the same start, warm, and prints medians. The cases
        // take turns so a change in GPU clocks lands on all of them.
        if ProcessInfo.processInfo.environment["TUFF_VERIFY_BENCH"] == "1" {
            let blockRows = [2, 4, 6]
            var samples: [Int: [Double]] = [:]
            var decodeGPU: [Double] = [], decodeRouted: [Double] = []
            for _ in 0..<21 {
                for rows in [1] + blockRows {
                    try verify.rewind(to: blockStart)
                    let begin = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                    if rows == 1 {
                        let gpu = verify.totalGPULayerNanos + verify.totalGPUHeadNanos
                        let routed = verify.totalGPURoutedNanos + verify.totalGPUSharedNanos
                        try await verify.produce(token: continuation[0], position: start, into: logits)
                        decodeGPU.append(Double(verify.totalGPULayerNanos + verify.totalGPUHeadNanos - gpu) / 1e6)
                        decodeRouted.append(Double(verify.totalGPURoutedNanos + verify.totalGPUSharedNanos - routed) / 1e6)
                    } else {
                        _ = try await verify.verifySpeculativeBlock(tokens: Array(continuation[0..<rows]),
                                                                    startPosition: start, into: logits)
                        try await verify.commitSpeculativePrefix(0)
                    }
                    samples[rows, default: []].append(
                        Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - begin) / 1e6)
                }
            }
            let median = { (rows: Int) in samples[rows]!.sorted()[samples[rows]!.count / 2] }
            let fastest = { (rows: Int) in samples[rows]!.min()! }
            print(String(format: "bench decode step median %.1f ms, fastest %.1f ms", median(1), fastest(1)))
            // Layer and head buffers, then routed and shared, as TUFF_PHASES
            // reports them; with TUFF_VERIFY_GPU_TRACE=1 the blocks print theirs.
            print(String(format: "bench decode gpu median %.1f ms + routed and shared %.1f ms",
                         decodeGPU.sorted()[decodeGPU.count / 2], decodeRouted.sorted()[decodeRouted.count / 2]))
            for rows in blockRows {
                print(String(format: "bench verify rows=%d median %.1f ms (%.2fx), fastest %.1f ms (%.2fx)",
                             rows, median(rows), median(rows) / median(1),
                             fastest(rows), fastest(rows) / fastest(1)))
            }
            try verify.rewind(to: blockStart)
            // With TUFF_GPU_OP_PROFILE=1, the per-kernel times behind these.
            if let profiler = GPUOpProfiler.shared { print(profiler.report()) }
        }
    }
}
