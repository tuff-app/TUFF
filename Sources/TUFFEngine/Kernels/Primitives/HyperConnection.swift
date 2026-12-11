import Foundation
import Metal

/// Swift wrapper for Qwen4-Exp's multi-stream residual arithmetic.
///
/// The three projections a hyper-connection performs — down, up and the
/// per-stream injection gate — are ordinary INT4 GEMVs and go through the
/// existing dequant path. This owns the pieces between them: the low-rank
/// activation, the weighted collapse of the streams into the width a block
/// expects, and the gated accumulation back into all of them.
///
/// See `hyper_connection.metal` for the arithmetic and where each step sits.
final class HyperConnection {

    private let lowRankSiluPSO: MTLComputePipelineState
    private let combinePSO: MTLComputePipelineState
    private let injectPSO: MTLComputePipelineState
    private let downInjectPSO: MTLComputePipelineState
    private let groupedNormRowsPSO: MTLComputePipelineState
    private let combineRowsPSO: MTLComputePipelineState
    private let injectRowsPSO: MTLComputePipelineState
    private let context: MetalContext
    private let groupConstants: [MetalFunctionConstant]
    /// `hc_down_inject_splitk_rows` by row count, built on first use.
    private var downInjectRowsPSOs: [Int: MTLComputePipelineState] = [:]

    /// `groupSize` is the INT4 affine group of the model's projections, which
    /// `encodeDownInject` dequantizes.
    init(context: MetalContext, groupSize: Int = Quantization.groupSize) throws {
        precondition(Quantization.supportedGroupSizes.contains(groupSize),
                     "unsupported affine group size \(groupSize)")
        let groupConstants: [MetalFunctionConstant] =
            groupSize == Quantization.groupSize
                ? []
                : [MetalFunctionConstant(index: Quantization.groupSizeFunctionConstantIndex,
                                         value: .uint32(UInt32(groupSize)))]
        self.lowRankSiluPSO = try context.pipeline("hc_lowrank_silu_fp16")
        self.combinePSO = try context.pipeline("hc_combine_fp16")
        self.injectPSO = try context.pipeline("hc_inject_fp16")
        self.downInjectPSO = try context.pipeline("hc_down_inject_splitk",
            constants: groupConstants, maxTotalThreadsPerThreadgroup: 256)
        self.groupedNormRowsPSO = try context.pipeline("hc_grouped_norm_centered_rows")
        self.combineRowsPSO = try context.pipeline("hc_combine_rows_fp16")
        self.injectRowsPSO = try context.pipeline("hc_inject_rows_fp16")
        self.context = context
        self.groupConstants = groupConstants
    }

    /// `RMSNorm.encodeBF16WGroupedCentered` over `rowCount` rows of
    /// `streamCount * hiddenSize` values, in one dispatch. Each row's output
    /// equals the one-row encoder's.
    func encodeGroupedNormRows(commandBuffer: MTLCommandBuffer,
                               x: MTLBuffer, weight: MTLBuffer, weightOffset: Int,
                               out: MTLBuffer, hiddenSize: Int, streamCount: Int,
                               rowCount: Int, eps: Float) {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(groupedNormRowsPSO)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        var d = UInt32(hiddenSize)
        var epsVar = eps
        var groups = UInt32(streamCount)
        enc.setBytes(&d, length: 4, index: 3)
        enc.setBytes(&epsVar, length: 4, index: 4)
        enc.setBytes(&groups, length: 4, index: 5)
        // The one-row encoder's width, which the reduction order depends on.
        let width = min(groupedNormRowsPSO.maxTotalThreadsPerThreadgroup, 256)
        precondition(width == 256, "grouped norm rows need 256-thread threadgroups")
        enc.dispatchThreadgroups(MTLSize(width: streamCount, height: rowCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// `encodeCombine` for `rowCount` rows in one dispatch: `up` and `normed`
    /// rows are `streamCount * hiddenSize` apart, `mixed` rows `hiddenSize`.
    func encodeCombineRows(commandBuffer: MTLCommandBuffer,
                           up: MTLBuffer, normed: MTLBuffer, mixed: MTLBuffer,
                           hiddenSize: Int, streamCount: Int, rowCount: Int) {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(combineRowsPSO)
        enc.setBuffer(up, offset: 0, index: 0)
        enc.setBuffer(normed, offset: 0, index: 1)
        enc.setBuffer(mixed, offset: 0, index: 2)
        var d = UInt32(hiddenSize)
        var groups = UInt32(streamCount)
        enc.setBytes(&d, length: 4, index: 3)
        enc.setBytes(&groups, length: 4, index: 4)
        dispatchRows(enc, pipeline: combineRowsPSO, threads: hiddenSize, rows: rowCount)
        enc.endEncoding()
    }

    /// `encodeInject` for `rowCount` rows in one dispatch: `hyper` rows are
    /// `streamCount * hiddenSize` apart, `branch` rows `hiddenSize` and
    /// `injectionRaw` rows `streamCount`.
    func encodeInjectRows(commandBuffer: MTLCommandBuffer,
                          hyper: MTLBuffer, branch: MTLBuffer, injectionRaw: MTLBuffer,
                          hiddenSize: Int, streamCount: Int, rowCount: Int) {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(injectRowsPSO)
        enc.setBuffer(hyper, offset: 0, index: 0)
        enc.setBuffer(branch, offset: 0, index: 1)
        enc.setBuffer(injectionRaw, offset: 0, index: 2)
        var d = UInt32(hiddenSize)
        var groups = UInt32(streamCount)
        var scale = 1.0 / Float(streamCount)
        enc.setBytes(&d, length: 4, index: 3)
        enc.setBytes(&groups, length: 4, index: 4)
        enc.setBytes(&scale, length: 4, index: 5)
        dispatchRows(enc, pipeline: injectRowsPSO, threads: hiddenSize * streamCount, rows: rowCount)
        enc.endEncoding()
    }

    private func dispatchRows(_ encoder: MTLComputeCommandEncoder,
                              pipeline: MTLComputePipelineState, threads: Int, rows: Int) {
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreadgroups(
            MTLSize(width: (threads + width - 1) / width, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    /// `encodeDownInject` for `rowCount` (1...8) token rows through one weight
    /// read, for speculative verification. Row `r` reads `normed` at
    /// `r * stackedWidth` and writes `lowRank` at `r * lowRankCount` and
    /// `injectOut` at `r * streamCount`. Each row's outputs equal
    /// `encodeDownInject` for that row alone.
    func encodeDownInjectRows(commandBuffer: MTLCommandBuffer,
                              down: TensorView,
                              inject: TensorView?,
                              normed: MTLBuffer,
                              lowRank: MTLBuffer,
                              injectOut: MTLBuffer,
                              lowRankCount: Int,
                              stackedWidth: Int,
                              streamCount: Int,
                              rowCount: Int) throws {
        precondition((1...8).contains(rowCount))
        let pipeline: MTLComputePipelineState
        if let cached = downInjectRowsPSOs[rowCount] {
            pipeline = cached
        } else {
            pipeline = try context.pipeline("hc_down_inject_splitk_rows",
                constants: groupConstants + [MetalFunctionConstant(index: 32, value: .uint32(UInt32(rowCount)))],
                maxTotalThreadsPerThreadgroup: 256)
            downInjectRowsPSOs[rowCount] = pipeline
        }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(down.buffer, offset: Int(down.offset), index: 0)
        enc.setBuffer(down.buffer, offset: Int(down.scaleOffset), index: 1)
        enc.setBuffer(down.buffer, offset: Int(down.biasOffset), index: 2)
        let gate = inject ?? down
        enc.setBuffer(gate.buffer, offset: Int(gate.offset), index: 3)
        enc.setBuffer(gate.buffer, offset: Int(gate.scaleOffset), index: 4)
        enc.setBuffer(gate.buffer, offset: Int(gate.biasOffset), index: 5)
        enc.setBuffer(normed, offset: 0, index: 6)
        enc.setBuffer(lowRank, offset: 0, index: 7)
        enc.setBuffer(injectOut, offset: 0, index: 8)
        var rows = UInt32(lowRankCount)
        var injectRows = UInt32(inject == nil ? 0 : streamCount)
        var n = UInt32(stackedWidth)
        var scale = 1.0 / Float(streamCount)
        var strides = (UInt32(stackedWidth), UInt32(lowRankCount), UInt32(streamCount))
        enc.setBytes(&rows, length: 4, index: 9)
        enc.setBytes(&injectRows, length: 4, index: 10)
        enc.setBytes(&n, length: 4, index: 11)
        enc.setBytes(&scale, length: 4, index: 12)
        enc.setBytes(&strides.0, length: 4, index: 13)
        enc.setBytes(&strides.1, length: 4, index: 14)
        enc.setBytes(&strides.2, length: 4, index: 15)
        enc.dispatchThreadgroups(
            MTLSize(width: Int(rows + injectRows), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Whether `encodeDownInject` covers a model's shapes: whole 128-byte
    /// weight blocks over the stacked streams.
    static func supportsFusedRead(stackedWidth: Int, lowRank: Int, streamCount: Int) -> Bool {
        stackedWidth > 0 && stackedWidth % 256 == 0 && lowRank > 0 && streamCount > 0
    }

    /// One token's down and injection projections in one pass:
    /// `lowRank[r] = silu(half(W_down[r] @ normed) / streamCount)` and
    /// `inject[g] = W_inject[g] @ normed`. `inject` is nil for the
    /// model-level mixer, which has no injection gate.
    func encodeDownInject(commandBuffer: MTLCommandBuffer,
                          down: TensorView,
                          inject: TensorView?,
                          normed: MTLBuffer,
                          lowRank: MTLBuffer,
                          injectOut: MTLBuffer,
                          lowRankCount: Int,
                          stackedWidth: Int,
                          streamCount: Int) {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(downInjectPSO)
        enc.setBuffer(down.buffer, offset: Int(down.offset), index: 0)
        enc.setBuffer(down.buffer, offset: Int(down.scaleOffset), index: 1)
        enc.setBuffer(down.buffer, offset: Int(down.biasOffset), index: 2)
        let gate = inject ?? down
        enc.setBuffer(gate.buffer, offset: Int(gate.offset), index: 3)
        enc.setBuffer(gate.buffer, offset: Int(gate.scaleOffset), index: 4)
        enc.setBuffer(gate.buffer, offset: Int(gate.biasOffset), index: 5)
        enc.setBuffer(normed, offset: 0, index: 6)
        enc.setBuffer(lowRank, offset: 0, index: 7)
        enc.setBuffer(injectOut, offset: 0, index: 8)
        var rows = UInt32(lowRankCount)
        var injectRows = UInt32(inject == nil ? 0 : streamCount)
        var n = UInt32(stackedWidth)
        var scale = 1.0 / Float(streamCount)
        enc.setBytes(&rows, length: 4, index: 9)
        enc.setBytes(&injectRows, length: 4, index: 10)
        enc.setBytes(&n, length: 4, index: 11)
        enc.setBytes(&scale, length: 4, index: 12)
        enc.dispatchThreadgroups(
            MTLSize(width: Int(rows + injectRows), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// `out[i] = silu(x[i] / streamCount)` over the low-rank projection.
    func encodeLowRankSilu(commandBuffer: MTLCommandBuffer,
                           x: MTLBuffer, xOffset: Int = 0,
                           out: MTLBuffer, outOffset: Int = 0,
                           count: Int,
                           streamCount: Int) {
        precondition(count > 0 && streamCount > 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(lowRankSiluPSO)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(out, offset: outOffset, index: 1)
        var countVar = UInt32(count)
        var scale = 1.0 / Float(streamCount)
        enc.setBytes(&countVar, length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&scale, length: MemoryLayout<Float>.size, index: 3)
        dispatch(enc, pipeline: lowRankSiluPSO, threads: count)
        enc.endEncoding()
    }

    /// `mixed[i] = mean over streams of sigmoid(up[g][i]) * normed[g][i]`.
    ///
    /// `up` is the raw up-projection: the sigmoid is applied here.
    func encodeCombine(commandBuffer: MTLCommandBuffer,
                       up: MTLBuffer, upOffset: Int = 0,
                       normed: MTLBuffer, normedOffset: Int = 0,
                       mixed: MTLBuffer, mixedOffset: Int = 0,
                       hiddenSize: Int,
                       streamCount: Int) {
        precondition(hiddenSize > 0 && streamCount > 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(combinePSO)
        enc.setBuffer(up, offset: upOffset, index: 0)
        enc.setBuffer(normed, offset: normedOffset, index: 1)
        enc.setBuffer(mixed, offset: mixedOffset, index: 2)
        var d = UInt32(hiddenSize)
        var groups = UInt32(streamCount)
        enc.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&groups, length: MemoryLayout<UInt32>.size, index: 4)
        dispatch(enc, pipeline: combinePSO, threads: hiddenSize)
        enc.endEncoding()
    }

    /// `hyper[g][i] += branch[i] * 2 * sigmoid(injectionRaw[g] / streamCount)`,
    /// accumulating a block's output into every residual stream.
    ///
    /// `injectionRaw` is the raw injection projection, `streamCount` values
    /// wide; the gate is applied here.
    func encodeInject(commandBuffer: MTLCommandBuffer,
                      hyper: MTLBuffer, hyperOffset: Int = 0,
                      branch: MTLBuffer, branchOffset: Int = 0,
                      injectionRaw: MTLBuffer, injectionOffset: Int = 0,
                      hiddenSize: Int,
                      streamCount: Int) {
        precondition(hiddenSize > 0 && streamCount > 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(injectPSO)
        enc.setBuffer(hyper, offset: hyperOffset, index: 0)
        enc.setBuffer(branch, offset: branchOffset, index: 1)
        enc.setBuffer(injectionRaw, offset: injectionOffset, index: 2)
        var d = UInt32(hiddenSize)
        var groups = UInt32(streamCount)
        var scale = 1.0 / Float(streamCount)
        enc.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&groups, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&scale, length: MemoryLayout<Float>.size, index: 5)
        dispatch(enc, pipeline: injectPSO, threads: hiddenSize * streamCount)
        enc.endEncoding()
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder,
                          pipeline: MTLComputePipelineState,
                          threads: Int) {
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        let groups = (threads + width - 1) / width
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }
}
