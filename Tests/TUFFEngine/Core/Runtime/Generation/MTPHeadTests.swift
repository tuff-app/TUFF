import Foundation
import Metal
import Testing
@testable import TUFFEngine

@Suite struct MTPBlockPolicyTests {
    private func warmed(_ mode: SpeculativeDecodeMode = .auto, scalar: UInt64 = 100) -> MTPBlockPolicy {
        var policy = MTPBlockPolicy(mode: mode, maximumBlock: 6)
        policy.recordScalar(nanos: scalar * 3)
        policy.recordScalar(nanos: scalar)
        return policy
    }

    @Test func waitsForTheDecodeBaseline() {
        var policy = MTPBlockPolicy(mode: .auto, maximumBlock: 6)
        #expect(!policy.isEnabled)
        policy.recordScalar(nanos: 300)
        #expect(!policy.isEnabled)
        policy.recordScalar(nanos: 100)
        #expect(policy.isEnabled)
        #expect(policy.block == 3)
    }

    /// A head that drafts by confidence is judged by what its rounds and its
    /// declined drafts took, and keeps its own block size.
    @Test func judgesAHeadThatDraftsByConfidence() {
        func policy() -> MTPBlockPolicy {
            var policy = MTPBlockPolicy(mode: .auto, maximumBlock: 6, byConfidence: true)
            #expect(!policy.isEnabled && !policy.allowsLookupOnly && policy.headLimit == 0)
            policy.recordScalar(nanos: 100)
            policy.recordScalar(nanos: 100)
            #expect(policy.isEnabled && policy.headLimit == 6 && policy.block == 3)
            return policy
        }
        // Rounds that pay for the drafts that are declined between them.
        var winning = policy()
        for _ in 0..<30 {
            while !winning.isEnabled {
                #expect(winning.allowsLookupOnly && winning.headLimit == 0)
                winning.recordScalar(nanos: 100)
            }
            winning.recordRound(block: 5, nanos: 300, committed: 4)
            if winning.isEnabled {
                winning.recordDeclined(nanos: 20)
                winning.recordScalar(nanos: 100)
            }
        }
        #expect(winning.pauses == 0 && winning.block == 3)

        // Two declined drafts after a good round are not enough to judge by.
        var early = policy()
        early.recordRound(block: 3, nanos: 290, committed: 3)
        for _ in 0..<2 {
            early.recordDeclined(nanos: 20)
            early.recordScalar(nanos: 100)
        }
        while !early.isEnabled { early.recordScalar(nanos: 100) }
        #expect(early.pauses == 0)

        // Declined drafts alone cost time and win nothing.
        var losing = policy()
        for _ in 0..<MTPBlockPolicy.draftsBeforeJudging {
            while !losing.isEnabled { losing.recordScalar(nanos: 100) }
            #expect(losing.pauses == 0)
            losing.recordDeclined(nanos: 20)
        }
        #expect(losing.pauses == 1 && !losing.isEnabled && losing.allowsLookupOnly)
        for _ in 0..<MTPBlockPolicy.firstPauseTokens { losing.recordScalar(nanos: 100) }
        #expect(losing.isEnabled)
        for _ in 0..<MTPBlockPolicy.draftsBeforeJudging {
            losing.recordRound(block: 4, nanos: 300, committed: 2)
        }
        #expect(losing.pauses == 2)
        // The next reply finishes the pause first.
        let next = MTPBlockPolicy(mode: .auto, maximumBlock: 6, byConfidence: true, memory: losing.memory)
        #expect(!next.isEnabled && next.allowsLookupOnly)
        // Other heads are not affected.
        #expect(warmed().headLimit == nil && !warmed().allowsLookupOnly)
    }

    @Test func growsWhenDraftsAreAcceptedAndVerificationIsCheap() {
        var policy = warmed()
        for _ in 0..<12 {
            // Auto's baseline probes take plain decode steps.
            while !policy.isEnabled { policy.recordScalar(nanos: 100) }
            let size = policy.block
            // Verification costs about one decode step, whatever the size.
            policy.recordRound(block: size, nanos: 110, committed: size)
        }
        while !policy.isEnabled { policy.recordScalar(nanos: 100) }
        #expect(policy.isEnabled)
        #expect(policy.block == 6)
    }

    @Test func pausesWhenRoundsCostMoreThanDecode() {
        var policy = warmed()
        for _ in 0..<3 where policy.isEnabled {
            // Every row costs a decode step and only the pending token lands.
            policy.recordRound(block: policy.block, nanos: UInt64(100 * policy.block), committed: 1)
        }
        #expect(!policy.isEnabled)
        #expect(policy.pauses == 1)
        for _ in 0..<MTPBlockPolicy.firstPauseTokens { policy.recordScalar(nanos: 100) }
        #expect(policy.isEnabled)
    }

    @Test func probesTheDecodeBaselineAndPausesOnAFreshOne() {
        // The baseline from the first steps was slow; rounds look like a win.
        var policy = warmed(scalar: 200)
        for _ in 0..<MTPBlockPolicy.roundsBeforeJudging {
            policy.recordRound(block: policy.block, nanos: UInt64(130 * policy.block), committed: 2)
        }
        #expect(!policy.isEnabled)
        #expect(policy.pauses == 0)
        // Decode is faster now: the probe's steps start a pause.
        for _ in 0..<MTPBlockPolicy.probeSteps { policy.recordScalar(nanos: 80) }
        #expect(!policy.isEnabled)
        #expect(policy.pauses == 1)
    }

    @Test func probesRarelyWhileWinningClearly() {
        var policy = warmed()
        var probeSteps = 0
        for _ in 0..<600 {
            while !policy.isEnabled {
                policy.recordScalar(nanos: 100)
                probeSteps += 1
            }
            // Every draft lands and a round costs little more than a step.
            policy.recordRound(block: policy.block, nanos: 120, committed: policy.block)
        }
        // A probe every 16 rounds would be 37 probes of two steps each.
        #expect(probeSteps <= 16)
        #expect(policy.pauses == 0)
    }

    @Test func ignoresTheFirstRoundAtEachSize() {
        var policy = warmed()
        // The first round builds its pipelines and is far slower than decode.
        policy.recordRound(block: policy.block, nanos: 1_000, committed: policy.block)
        for _ in 0..<8 {
            while !policy.isEnabled { policy.recordScalar(nanos: 100) }
            policy.recordRound(block: policy.block, nanos: 120, committed: policy.block)
        }
        #expect(policy.pauses == 0)
        #expect(policy.block > 3)
    }

    @Test func greedyModeNeverPauses() {
        var policy = MTPBlockPolicy(mode: .greedy, maximumBlock: 4)
        #expect(policy.isEnabled)
        for _ in 0..<10 { policy.recordRound(block: policy.block, nanos: 1_000, committed: 1) }
        #expect(policy.isEnabled)
        #expect(policy.pauses == 0)
    }

    @Test func aLosingModelStartsTheNextReplyPaused() {
        var policy = warmed()
        for _ in 0..<3 where policy.isEnabled {
            policy.recordRound(block: policy.block, nanos: UInt64(100 * policy.block), committed: 1)
        }
        var next = MTPBlockPolicy(mode: .auto, maximumBlock: 6, memory: policy.memory)
        #expect(!next.isEnabled)
        // The unfinished pause carries over at its remaining length and does
        // not grow just because the reply was short.
        for _ in 0..<10 { next.recordScalar(nanos: 100) }
        let after = MTPBlockPolicy(mode: .auto, maximumBlock: 6, memory: next.memory)
        #expect(after.memory.pauseRemaining == MTPBlockPolicy.firstPauseTokens - 10)
        #expect(after.memory.nextPause == policy.memory.nextPause)
        let winning = MTPBlockPolicy(mode: .auto, maximumBlock: 6, memory: {
            var good = warmed()
            for _ in 0..<6 { good.recordRound(block: good.block, nanos: 110, committed: good.block) }
            return good.memory
        }())
        #expect(winning.isEnabled)
    }

    @Test func fixedBlockStaysPut() {
        var policy = MTPBlockPolicy(mode: .auto, maximumBlock: 6, fixedBlock: 4)
        policy.recordScalar(nanos: 100)
        policy.recordScalar(nanos: 100)
        for _ in 0..<6 { policy.recordRound(block: 4, nanos: 110, committed: 4) }
        #expect(policy.block == 4)
    }
}

@Suite struct QwenMTPHeadWeightsTests {
    private let geometry = QwenMTPHeadWeights.Geometry(hidden: 64, heads: 2, kvHeads: 1,
                                                       headDim: 32, intermediate: 128)

    /// A valid head for `geometry`, with one tensor's byte range optionally
    /// stretched past its shape.
    private func headFile(stretching stretched: String? = nil) throws -> URL {
        let g = geometry
        let qDim = g.heads * g.headDim, kvDim = g.kvHeads * g.headDim
        var tensors: [(String, String, [Int], Int)] = []
        for (name, rows, columns) in [("nextn.eh_proj", g.hidden, 2 * g.hidden), ("attn_q", 2 * qDim, g.hidden),
                                      ("attn_k", kvDim, g.hidden), ("attn_v", kvDim, g.hidden),
                                      ("attn_output", g.hidden, qDim), ("ffn_gate", g.intermediate, g.hidden),
                                      ("ffn_up", g.intermediate, g.hidden), ("ffn_down", g.hidden, g.intermediate)] {
            tensors.append((name + ".weight", "U32", [rows, columns / 8], rows * columns / 2))
            tensors.append((name + ".scales", "F16", [rows, columns / 32], rows * columns / 32 * 2))
            tensors.append((name + ".biases", "F16", [rows, columns / 32], rows * columns / 32 * 2))
        }
        for (name, width) in [("nextn.enorm", g.hidden), ("nextn.hnorm", g.hidden), ("attn_norm", g.hidden),
                              ("post_attention_norm", g.hidden), ("attn_q_norm", g.headDim),
                              ("attn_k_norm", g.headDim), ("nextn.shared_head_norm", g.hidden)] {
            tensors.append((name + ".weight", "F32", [width], width * 4))
        }
        var header: [String: Any] = ["__metadata__": ["group_size": "32"]]
        var offset = 0
        for (name, dtype, shape, bytes) in tensors {
            let length = name == stretched ? bytes + 64 : bytes
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [offset, offset + length]]
            offset += length
        }
        let json = try JSONSerialization.data(withJSONObject: header)
        var data = Data()
        var length = UInt64(json.count).littleEndian
        data.append(Data(bytes: &length, count: 8))
        data.append(json)
        data.append(Data(count: offset))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtp-head-\(UUID().uuidString).safetensors")
        try data.write(to: url)
        return url
    }

    @Test func loadsAWellFormedHead() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let url = try headFile()
        defer { try? FileManager.default.removeItem(at: url) }
        let weights = try QwenMTPHeadWeights(url: url, device: device, geometry: geometry)
        #expect(weights.groupSize == 32)
    }

    @Test(arguments: ["attn_q.weight", "ffn_down.scales", "nextn.enorm.weight"])
    func rejectsATensorLongerThanItsShape(_ name: String) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let url = try headFile(stretching: name)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: QwenMTPHeadWeights.LoadError.self) {
            _ = try QwenMTPHeadWeights(url: url, device: device, geometry: geometry)
        }
    }

    @Test func rejectsATruncatedFile() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let url = try headFile()
        defer { try? FileManager.default.removeItem(at: url) }
        let data = try Data(contentsOf: url)
        try data.prefix(data.count - 16).write(to: url)
        #expect(throws: QwenMTPHeadWeights.LoadError.self) {
            _ = try QwenMTPHeadWeights(url: url, device: device, geometry: geometry)
        }
    }
}

@Suite struct GemmaDrafterWeightsTests {
    private let backbone = 64
    private let vocab = 96

    /// A small valid drafter file: two layers (one sliding, one full), with
    /// one tensor optionally stretched past its shape and the metadata
    /// optionally edited.
    private func drafterFile(stretching stretched: String? = nil,
                             metadata edit: [String: String] = [:]) throws -> URL {
        let hidden = 32, heads = 2, headDim = 32, fullHeadDim = 64, intermediate = 64
        var tensors: [(String, String, [Int], Int)] = []
        func linear(_ name: String, _ rows: Int, _ columns: Int) {
            tensors.append((name + ".weight", "U32", [rows, columns / 8], rows * columns / 2))
            tensors.append((name + ".scales", "F16", [rows, columns / 32], rows * columns / 32 * 2))
            tensors.append((name + ".biases", "F16", [rows, columns / 32], rows * columns / 32 * 2))
        }
        func vector(_ name: String, _ width: Int) {
            tensors.append((name + ".weight", "F32", [width], width * 4))
        }
        linear("pre_projection", hidden, 2 * backbone)
        linear("post_projection", backbone, hidden)
        linear("embed_tokens", vocab, hidden)
        vector("norm", hidden)
        for (index, full) in [false, true].enumerated() {
            let qDim = heads * (full ? fullHeadDim : headDim)
            let prefix = "layers.\(index)."
            linear(prefix + "q_proj", qDim, hidden)
            linear(prefix + "o_proj", hidden, qDim)
            linear(prefix + "gate_proj", intermediate, hidden)
            linear(prefix + "up_proj", intermediate, hidden)
            linear(prefix + "down_proj", hidden, intermediate)
            for name in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                         "post_feedforward_layernorm"] { vector(prefix + name, hidden) }
            vector(prefix + "q_norm", full ? fullHeadDim : headDim)
            vector(prefix + "layer_scalar", 1)
        }
        var metadata = ["group_size": "32", "architecture": "gemma4_assistant",
                        "backbone_hidden_size": "\(backbone)", "hidden_size": "\(hidden)",
                        "intermediate_size": "\(intermediate)", "num_attention_heads": "\(heads)",
                        "head_dim": "\(headDim)", "global_head_dim": "\(fullHeadDim)",
                        "layer_types": "sliding_attention,full_attention",
                        "rms_norm_eps": "1e-06", "vocab_size": "\(vocab)"]
        for (key, value) in edit { metadata[key] = value }
        var header: [String: Any] = ["__metadata__": metadata]
        var offset = 0
        for (name, dtype, shape, bytes) in tensors {
            let length = name == stretched ? bytes + 64 : bytes
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [offset, offset + length]]
            offset += length
        }
        let json = try JSONSerialization.data(withJSONObject: header)
        var data = Data()
        var length = UInt64(json.count).littleEndian
        data.append(Data(bytes: &length, count: 8))
        data.append(json)
        data.append(Data(count: offset))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("gemma-drafter-\(UUID().uuidString).safetensors")
        try data.write(to: url)
        return url
    }

    @Test func loadsAWellFormedDrafter() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let url = try drafterFile()
        defer { try? FileManager.default.removeItem(at: url) }
        let weights = try GemmaDrafterWeights(url: url, device: device, backbone: backbone, vocab: vocab)
        #expect(weights.layers.map(\.isFull) == [false, true])
        #expect(weights.layers.map(\.headDim) == [32, 64])
        #expect(weights.layers.allSatisfy { $0.scalar == 0 })
    }

    @Test(arguments: ["layers.1.q_proj.weight", "embed_tokens.scales", "layers.0.q_norm.weight"])
    func rejectsATensorLongerThanItsShape(_ name: String) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let url = try drafterFile(stretching: name)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: GemmaDrafterWeights.LoadError.self) {
            _ = try GemmaDrafterWeights(url: url, device: device, backbone: backbone, vocab: vocab)
        }
    }

    @Test func rejectsADrafterForAnotherModel() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let url = try drafterFile()
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: GemmaDrafterWeights.LoadError.self) {
            _ = try GemmaDrafterWeights(url: url, device: device, backbone: backbone * 2, vocab: vocab)
        }
        #expect(throws: GemmaDrafterWeights.LoadError.self) {
            _ = try GemmaDrafterWeights(url: url, device: device, backbone: backbone, vocab: vocab + 1)
        }
    }

    @Test(arguments: [["architecture": "qwen3"], ["layer_types": "sliding_attention,global"],
                      ["head_dim": "0"], ["group_size": "48"]])
    func rejectsBadMetadata(_ edit: [String: String]) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let url = try drafterFile(metadata: edit)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: GemmaDrafterWeights.LoadError.self) {
            _ = try GemmaDrafterWeights(url: url, device: device, backbone: backbone, vocab: vocab)
        }
    }
}

@Suite struct MTPLookupDraftingTests {
    private final class FakeRunner: MTPDraftingRunner, @unchecked Sendable {
        var pending: Int32 = 7
        func prepareMTPDrafting() -> Bool { true }
        func resetMTPDrafting() {}
        func proposeMTP(history: [Int32], maxTokens: Int, startPosition: Int) async throws -> DraftProposal {
            DraftProposal(tokenIDs: [pending] + Array(repeating: 99, count: maxTokens - 1))
        }
        func setSpeculativeBoundaryToken(_ token: Int32) { pending = token }
        var pendingSpeculativeToken: Int32? { pending }
        var mtpPolicyMemory: MTPBlockPolicy.Memory?
    }

    // "5 6 7 1 2 3 4" earlier, and the text now ends in "5 6" with 7 pending.
    private let history: [Int32] = [9, 5, 6, 7, 1, 2, 3, 4, 8, 5, 6]

    @Test func copiesARepeatedRunWithThePendingTokenFirst() async throws {
        let producer = MTPDraftTokenProducer(runner: FakeRunner())
        producer.lookupLimit = 6
        let proposal = try await producer.propose(history: history, maxTokens: 3, startPosition: history.count)
        #expect(producer.lastProposalFromLookup)
        #expect(proposal.tokenIDs == [7, 1, 2, 3])
    }

    @Test func draftsWithTheHeadWhenNothingRepeats() async throws {
        let producer = MTPDraftTokenProducer(runner: FakeRunner())
        producer.lookupLimit = 6
        let proposal = try await producer.propose(history: [1, 2, 3, 4, 5, 6], maxTokens: 3, startPosition: 6)
        #expect(!producer.lastProposalFromLookup)
        #expect(proposal.tokenIDs == [7, 99, 99])
    }

    /// A head with a limit of its own leaves lookup as it is without a head.
    @Test func theHeadsLimitDoesNotChangeLookup() async throws {
        let producer = MTPDraftTokenProducer(runner: FakeRunner())
        producer.lookupLimit = 6
        for limit in [0, 1, 6] {
            producer.headLimit = limit
            let copied = try await producer.propose(history: history, maxTokens: 3, startPosition: history.count)
            #expect(producer.lastProposalFromLookup && copied.tokenIDs == [7, 1, 2, 3])
            let drafted = try await producer.propose(history: [1, 2, 3, 4, 5, 6], maxTokens: 3, startPosition: 6)
            #expect(drafted.count == (limit < 2 ? 0 : limit))
        }
    }

    @Test func backsOffAfterMissesAndRunsLongWhileLanding() async throws {
        let producer = MTPDraftTokenProducer(runner: FakeRunner())
        producer.lookupLimit = 6
        producer.noteLookupRound(drafts: 3, accepted: 0)
        _ = try await producer.propose(history: history, maxTokens: 3, startPosition: history.count)
        #expect(!producer.lastProposalFromLookup)
        for _ in 0..<12 { producer.noteLookupRound(drafts: 3, accepted: 3) }
        let proposal = try await producer.propose(history: history, maxTokens: 3, startPosition: history.count)
        #expect(producer.lastProposalFromLookup)
        #expect(proposal.tokenIDs == [7, 1, 2, 3, 4, 8])
    }
}
