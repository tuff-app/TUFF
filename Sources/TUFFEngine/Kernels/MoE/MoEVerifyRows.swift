import Foundation
import Metal

/// Routed experts for a speculative verification block, with the decode
/// step's arithmetic per (token, expert) pair. See `moe_verify_phase1_experts`
/// in moe.metal: the prefill tile kernels round each expert's output to FP16
/// before the weighted sum and walk a row on one thread, so their rows differ
/// from decode in the last bits. These read each bound expert once for all
/// the block's pairs that route to it and leave every row equal to what
/// decode computes for that token.
final class MoEVerifyRows {
    private let reducePSO: MTLComputePipelineState
    private let argumentEncoder: MTLArgumentEncoder
    private let device: MTLDevice
    private let context: MetalContext
    private let constants: [MetalFunctionConstant]
    /// Expert-major pipelines, keyed by (maxPairs, downKind).
    private var expertPipelines: [Int: (phase1: MTLComputePipelineState, down: MTLComputePipelineState)] = [:]
    private let argBuffers: [MTLBuffer]
    private var argCursor = 0
    static let maxTileExperts = MoE.maxStreamedExperts
    private static let fastVerifyKernels =
        ProcessInfo.processInfo.environment["TUFF_MOE_FAST_DECODE"] != "off"

    /// The constants mirror `MoE`'s specialized decode pipelines, so the
    /// helpers compile to the same code as the kernels decode runs.
    init(context: MetalContext,
         siluActivation: Bool,
         d: UInt32,
         f: UInt32,
         topKExperts: Int,
         groupSize: Int = Quantization.groupSize) throws {
        let groupConstants: [MetalFunctionConstant] =
            groupSize == Quantization.groupSize
                ? []
                : [MetalFunctionConstant(index: Quantization.groupSizeFunctionConstantIndex,
                                         value: .uint32(UInt32(groupSize)))]
        let expertCountConstants: [MetalFunctionConstant] =
            topKExperts == MoE.defaultStreamedExperts
                ? []
                : [MetalFunctionConstant(index: Quantization.streamedExpertsFunctionConstantIndex,
                                         value: .uint32(UInt32(topKExperts)))]
        let constants: [MetalFunctionConstant] = [
            MetalFunctionConstant(index: 0, value: .uint32(d)),
            MetalFunctionConstant(index: 1, value: .uint32(f)),
            MetalFunctionConstant(index: 2, value: .uint32(UInt32(topKExperts))),
            MetalFunctionConstant(index: 3, value: .bool(true)),
        ] + (siluActivation ? [MetalFunctionConstant(index: 4, value: .bool(true))] : [])
            + groupConstants + expertCountConstants
        reducePSO = try context.pipeline("moe_verify_reduce", constants: expertCountConstants)
        argumentEncoder = try context.function(named: "moe_verify_phase1_experts")
            .makeArgumentEncoder(bufferIndex: 0)
        device = context.device
        self.context = context
        self.constants = constants
        var ring: [MTLBuffer] = []
        ring.reserveCapacity(32)
        for _ in 0..<32 {
            guard let buf = device.makeBuffer(length: max(argumentEncoder.encodedLength, 16),
                                              options: .storageModeShared) else {
                throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding("argument buffer ring allocation failed")
            }
            ring.append(buf)
        }
        argBuffers = ring
    }

    /// The down kernel that keeps each pair's activations in registers
    /// across eight output rows (`moe_verify_down_experts_r8`) covers INT4
    /// weights and an intermediate size of at most 1,024.
    private static func downKind(d: Int, f: Int, bitWidths: MoEExpertBitWidths) -> Int {
        guard bitWidths.down == 4 && d % 8 == 0 && f <= 1024 else { return 0 }
        if Self.fastVerifyKernels && f == 512 { return 2 }
        return 1
    }

    private func expertPipelines(maxPairs: Int, downKind: Int, aligned4: Bool) throws
        -> (phase1: MTLComputePipelineState, down: MTLComputePipelineState) {
        let key = (maxPairs * 4 + downKind) * 2 + (aligned4 ? 1 : 0)
        if let made = expertPipelines[key] { return made }
        let pairs = constants + [MetalFunctionConstant(index: 35, value: .uint32(UInt32(maxPairs)))]
        let phase1Constants = aligned4 ? (pairs + [DequantInt4GEMV.aligned4Constant]) : pairs
        let phase1Name: String
        if Self.fastVerifyKernels {
            switch maxPairs {
            case 1: phase1Name = "moe_verify_phase1_experts_p1"
            case 2: phase1Name = "moe_verify_phase1_experts_p2"
            case 3...4: phase1Name = "moe_verify_phase1_experts_p4"
            default: phase1Name = "moe_verify_phase1_experts"
            }
        } else {
            phase1Name = "moe_verify_phase1_experts"
        }
        let downName: String
        switch downKind {
        case 2: downName = "moe_verify_down_experts_r8_b2"
        case 1: downName = "moe_verify_down_experts_r8"
        default: downName = "moe_verify_down_experts"
        }
        let made = (try context.pipeline(phase1Name, constants: phase1Constants,
                                         maxTotalThreadsPerThreadgroup: 256),
                    try context.pipeline(downName,
                                         constants: phase1Constants, maxTotalThreadsPerThreadgroup: 256))
        expertPipelines[key] = made
        return made
    }

    /// Mirrors `MoEVerifyExpertParams` in moe.metal.
    private struct ExpertParams {
        var hiddenStride: UInt32
        var liveExpertCount: UInt32
        var topK: UInt32
        var reserved: UInt32 = 0
        var pairStart: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
        var pairCount: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
    }

    private static func tuple16(_ values: [UInt32]) -> (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                                                        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32) {
        var v = values + [UInt32](repeating: 0, count: max(0, 16 - values.count))
        v = Array(v.prefix(16))
        return (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15])
    }

    /// One tile, one SIMD group per (expert, row): each expert's weights are
    /// read once for every pair that routes to it. `groups[i]` holds the
    /// sorted pairs of the expert bound at `views[i]`. Writes what
    /// `encodeTile` writes.
    func encodeTileExperts(commandBuffer: MTLCommandBuffer,
                           hidden: MTLBuffer, hiddenStride: Int,
                           sortedPairs: MTLBuffer,
                           groups: ArraySlice<PrefillMoEGroup>,
                           views: [TensorView],
                           offsets: MoEExpertOffsets,
                           bitWidths: MoEExpertBitWidths,
                           routeWeights: MTLBuffer,
                           acts: MTLBuffer,
                           partials: MTLBuffer,
                           d: Int, f: Int, topK: Int) throws {
        guard !groups.isEmpty else { return }
        let maxPairs = groups.map { Int($0.pairCount) }.max() ?? 1
        guard groups.count == views.count, (1...Self.maxTileExperts).contains(views.count),
              (1...8).contains(maxPairs) else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "verification tile needs 1...\(Self.maxTileExperts) bound experts and 1...8 pairs each")
        }
        let argumentBuffer = argBuffers[argCursor & 31]
        argCursor &+= 1
        let kind = Self.downKind(d: d, f: f, bitWidths: bitWidths)
        let aligned4 = DequantInt4GEMV.alignedU32Enabled
            && ((offsets.gateWOff | offsets.upWOff | offsets.downWOff) & 3) == 0
            && views.allSatisfy { (($0.buffer.gpuAddress &+ $0.offset) & 3) == 0 }
        let pipelines = try expertPipelines(maxPairs: maxPairs, downKind: kind, aligned4: aligned4)
        let downRowsPerSIMD = kind > 0 ? 8 : 1
        argumentEncoder.setArgumentBuffer(argumentBuffer, offset: 0)
        for (index, view) in views.enumerated() {
            argumentEncoder.setBuffer(view.buffer, offset: Int(view.offset), index: index)
        }
        var params = ExpertParams(
            hiddenStride: UInt32(hiddenStride), liveExpertCount: UInt32(views.count),
            topK: UInt32(topK),
            pairStart: Self.tuple16(groups.map(\.pairStart)),
            pairCount: Self.tuple16(groups.map(\.pairCount)))
        var offsets = offsets
        var widths = bitWidths
        var dimension = UInt32(d)
        var intermediate = UInt32(f)

        guard let phase1 = commandBuffer.makeComputeCommandEncoder() else {
            throw PrefillGroupedRoutedMoEError.encoderUnavailable("verification routed gate/up")
        }
        phase1.setComputePipelineState(pipelines.phase1)
        phase1.setBuffer(argumentBuffer, offset: 0, index: 0)
        for view in views { phase1.useResource(view.buffer, usage: .read) }
        phase1.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        phase1.setBuffer(hidden, offset: 0, index: 2)
        phase1.setBuffer(acts, offset: 0, index: 3)
        phase1.setBytes(&dimension, length: 4, index: 4)
        phase1.setBytes(&intermediate, length: 4, index: 5)
        phase1.setBuffer(sortedPairs, offset: 0, index: 6)
        phase1.setBytes(&params, length: MemoryLayout<ExpertParams>.stride, index: 7)
        phase1.setBytes(&widths, length: MemoryLayout<MoEExpertBitWidths>.stride, index: 9)
        phase1.dispatchThreadgroups(
            MTLSize(width: (views.count * f + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        phase1.endEncoding()

        guard let down = commandBuffer.makeComputeCommandEncoder() else {
            throw PrefillGroupedRoutedMoEError.encoderUnavailable("verification routed down")
        }
        down.setComputePipelineState(pipelines.down)
        down.setBuffer(argumentBuffer, offset: 0, index: 0)
        for view in views { down.useResource(view.buffer, usage: .read) }
        down.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        down.setBuffer(acts, offset: 0, index: 2)
        down.setBuffer(routeWeights, offset: 0, index: 3)
        down.setBuffer(partials, offset: 0, index: 4)
        down.setBytes(&dimension, length: 4, index: 5)
        down.setBytes(&intermediate, length: 4, index: 6)
        down.setBuffer(sortedPairs, offset: 0, index: 7)
        down.setBytes(&params, length: MemoryLayout<ExpertParams>.stride, index: 8)
        down.setBytes(&widths, length: MemoryLayout<MoEExpertBitWidths>.stride, index: 9)
        down.dispatchThreadgroups(
            MTLSize(width: (views.count * d / downRowsPerSIMD + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        down.endEncoding()
    }

    /// `y[row] = residual[row] + Σ partials[row, rank]` in rank order. A
    /// `residualStride` of 0 reads one shared row (decode's zero residual).
    func encodeReduce(commandBuffer: MTLCommandBuffer,
                      partials: MTLBuffer,
                      residual: MTLBuffer, residualStride: Int,
                      y: MTLBuffer,
                      d: Int, topK: Int, rows: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var values = (UInt32(d), UInt32(topK), UInt32(rows), UInt32(residualStride))
        encoder.setComputePipelineState(reducePSO)
        encoder.setBuffer(partials, offset: 0, index: 0)
        encoder.setBuffer(residual, offset: 0, index: 1)
        encoder.setBuffer(y, offset: 0, index: 2)
        encoder.setBytes(&values.0, length: 4, index: 3)
        encoder.setBytes(&values.1, length: 4, index: 4)
        encoder.setBytes(&values.2, length: 4, index: 5)
        encoder.setBytes(&values.3, length: 4, index: 6)
        encoder.dispatchThreads(MTLSize(width: d, height: rows, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
    }
}
