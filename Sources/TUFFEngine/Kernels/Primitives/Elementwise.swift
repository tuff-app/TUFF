import Foundation
import Metal

/// Small elementwise kernels used by the Qwen 3.6 layer graph: the
/// full-attention output gate, the shared-expert scalar gate, and the plain
/// pre-norm residual add (architectures without Gemma's fused sandwich tail).
final class Elementwise {
    private let sigmoidGateMulPSO: MTLComputePipelineState
    private let sigmoidScalarMulPSO: MTLComputePipelineState
    private let sigmoidScalarMulRowsPSO: MTLComputePipelineState
    private let residualAddPSO: MTLComputePipelineState
    private let floatResidualAddPSO: MTLComputePipelineState
    private let splitQGatePSO: MTLComputePipelineState
    private let splitQGateRowsPSO: MTLComputePipelineState
    private let geluMulPSO: MTLComputePipelineState
    private let residualAddScalePSO: MTLComputePipelineState
    private let scalePSO: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.sigmoidGateMulPSO = try context.pipeline("sigmoid_gate_mul_fp16")
        self.sigmoidScalarMulPSO = try context.pipeline("sigmoid_scalar_mul_fp16")
        self.sigmoidScalarMulRowsPSO = try context.pipeline("sigmoid_scalar_mul_rows_fp16")
        self.residualAddPSO = try context.pipeline("residual_add_fp16")
        self.floatResidualAddPSO = try context.pipeline("residual_add_float_fp16")
        self.splitQGatePSO = try context.pipeline("split_q_gate_fp16")
        self.splitQGateRowsPSO = try context.pipeline("split_q_gate_rows_fp16")
        self.geluMulPSO = try context.pipeline("gelu_mul_fp16")
        self.residualAddScalePSO = try context.pipeline("residual_add_scale_fp16")
        self.scalePSO = try context.pipeline("scale_fp16")
    }

    /// packed [H, 2D] per-head [query ; gate] → q [H, D], gate [H, D].
    /// `rows` > 1 processes consecutive token rows (packed stride 2*H*D,
    /// output strides H*D).
    func encodeSplitQGate(commandBuffer: MTLCommandBuffer,
                          packed: MTLBuffer, packedOffset: Int = 0,
                          q: MTLBuffer, qOffset: Int = 0,
                          gate: MTLBuffer, gateOffset: Int = 0,
                          heads: Int, dim: Int, rows: Int = 1) {
        let rowElems = heads * dim
        if rows == 1 {
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
            encoder.setComputePipelineState(splitQGatePSO)
            encoder.setBuffer(packed, offset: packedOffset, index: 0)
            encoder.setBuffer(q, offset: qOffset, index: 1)
            encoder.setBuffer(gate, offset: gateOffset, index: 2)
            var headCount = UInt32(heads)
            var headDim = UInt32(dim)
            encoder.setBytes(&headCount, length: MemoryLayout<UInt32>.size, index: 3)
            encoder.setBytes(&headDim, length: MemoryLayout<UInt32>.size, index: 4)
            dispatch(encoder, pipeline: splitQGatePSO, threads: rowElems)
            encoder.endEncoding()
            return
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(splitQGateRowsPSO)
        encoder.setBuffer(packed, offset: packedOffset, index: 0)
        encoder.setBuffer(q, offset: qOffset, index: 1)
        encoder.setBuffer(gate, offset: gateOffset, index: 2)
        var headCount = UInt32(heads)
        var headDim = UInt32(dim)
        var rowCount = UInt32(rows)
        encoder.setBytes(&headCount, length: 4, index: 3)
        encoder.setBytes(&headDim, length: 4, index: 4)
        encoder.setBytes(&rowCount, length: 4, index: 5)
        encoder.dispatchThreads(MTLSize(width: rowElems, height: rows, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1))
        encoder.endEncoding()
    }

    /// out[i] *= sigmoid(gate[i])
    func encodeSigmoidGateMul(commandBuffer: MTLCommandBuffer,
                              out: MTLBuffer, outOffset: Int = 0,
                              gate: MTLBuffer, gateOffset: Int = 0,
                              count: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(sigmoidGateMulPSO)
        encoder.setBuffer(out, offset: outOffset, index: 0)
        encoder.setBuffer(gate, offset: gateOffset, index: 1)
        var elementCount = UInt32(count)
        encoder.setBytes(&elementCount, length: MemoryLayout<UInt32>.size, index: 2)
        dispatch(encoder, pipeline: sigmoidGateMulPSO, threads: count)
        encoder.endEncoding()
    }

    /// y[i] *= sigmoid(gate[0])
    func encodeSigmoidScalarMul(commandBuffer: MTLCommandBuffer,
                                y: MTLBuffer, yOffset: Int = 0,
                                gate: MTLBuffer, gateOffset: Int = 0,
                                count: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(sigmoidScalarMulPSO)
        encoder.setBuffer(y, offset: yOffset, index: 0)
        encoder.setBuffer(gate, offset: gateOffset, index: 1)
        var elementCount = UInt32(count)
        encoder.setBytes(&elementCount, length: MemoryLayout<UInt32>.size, index: 2)
        dispatch(encoder, pipeline: sigmoidScalarMulPSO, threads: count)
        encoder.endEncoding()
    }

    /// Batched `y[row, col] *= sigmoid(gate[row])` across `rows` rows of `width`.
    func encodeSigmoidScalarMulRows(commandBuffer: MTLCommandBuffer,
                                    y: MTLBuffer, yOffset: Int = 0,
                                    gate: MTLBuffer, gateOffset: Int = 0,
                                    rows: Int, width: Int) {
        guard rows > 0 && width > 0 else { return }
        if rows == 1 {
            encodeSigmoidScalarMul(commandBuffer: commandBuffer,
                                   y: y, yOffset: yOffset,
                                   gate: gate, gateOffset: gateOffset,
                                   count: width)
            return
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(sigmoidScalarMulRowsPSO)
        encoder.setBuffer(y, offset: yOffset, index: 0)
        encoder.setBuffer(gate, offset: gateOffset, index: 1)
        var rowCount = UInt32(rows)
        var colCount = UInt32(width)
        encoder.setBytes(&rowCount, length: 4, index: 2)
        encoder.setBytes(&colCount, length: 4, index: 3)
        encoder.dispatchThreads(MTLSize(width: width, height: rows, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1))
        encoder.endEncoding()
    }

    /// hidden[i] += delta[i]
    func encodeResidualAdd(commandBuffer: MTLCommandBuffer,
                           hidden: MTLBuffer, hiddenOffset: Int = 0,
                           delta: MTLBuffer, deltaOffset: Int = 0,
                           count: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(residualAddPSO)
        encoder.setBuffer(hidden, offset: hiddenOffset, index: 0)
        encoder.setBuffer(delta, offset: deltaOffset, index: 1)
        var elementCount = UInt32(count)
        encoder.setBytes(&elementCount, length: MemoryLayout<UInt32>.size, index: 2)
        dispatch(encoder, pipeline: residualAddPSO, threads: count)
        encoder.endEncoding()
    }

    /// FP32 residual += FP16 delta.
    func encodeFloatResidualAdd(commandBuffer: MTLCommandBuffer,
                                hidden: MTLBuffer, hiddenOffset: Int = 0,
                                delta: MTLBuffer, deltaOffset: Int = 0,
                                count: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(floatResidualAddPSO)
        encoder.setBuffer(hidden, offset: hiddenOffset, index: 0)
        encoder.setBuffer(delta, offset: deltaOffset, index: 1)
        var elementCount = UInt32(count)
        encoder.setBytes(&elementCount, length: MemoryLayout<UInt32>.size, index: 2)
        dispatch(encoder, pipeline: floatResidualAddPSO, threads: count)
        encoder.endEncoding()
    }

    /// out[i] = GELU(gate[i]) * value[i]
    func encodeGELUMul(commandBuffer: MTLCommandBuffer,
                       gate: MTLBuffer, gateOffset: Int = 0,
                       value: MTLBuffer, valueOffset: Int = 0,
                       out: MTLBuffer, outOffset: Int = 0,
                       count: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(geluMulPSO)
        encoder.setBuffer(gate, offset: gateOffset, index: 0)
        encoder.setBuffer(value, offset: valueOffset, index: 1)
        encoder.setBuffer(out, offset: outOffset, index: 2)
        var elementCount = UInt32(count)
        encoder.setBytes(&elementCount, length: 4, index: 3)
        dispatch(encoder, pipeline: geluMulPSO, threads: count)
        encoder.endEncoding()
    }

    /// hidden[i] = (hidden[i] + delta[i]) * scale
    func encodeResidualAddScale(commandBuffer: MTLCommandBuffer,
                                hidden: MTLBuffer, hiddenOffset: Int = 0,
                                delta: MTLBuffer, deltaOffset: Int = 0,
                                count: Int,
                                scale: Float) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(residualAddScalePSO)
        encoder.setBuffer(hidden, offset: hiddenOffset, index: 0)
        encoder.setBuffer(delta, offset: deltaOffset, index: 1)
        var elementCount = UInt32(count)
        var factor = scale
        encoder.setBytes(&elementCount, length: 4, index: 2)
        encoder.setBytes(&factor, length: 4, index: 3)
        dispatch(encoder, pipeline: residualAddScalePSO, threads: count)
        encoder.endEncoding()
    }

    /// values[i] *= scale
    func encodeScale(commandBuffer: MTLCommandBuffer,
                     values: MTLBuffer, valuesOffset: Int = 0,
                     count: Int, scale: Float) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(scalePSO)
        encoder.setBuffer(values, offset: valuesOffset, index: 0)
        var elementCount = UInt32(count)
        var factor = scale
        encoder.setBytes(&elementCount, length: 4, index: 1)
        encoder.setBytes(&factor, length: 4, index: 2)
        dispatch(encoder, pipeline: scalePSO, threads: count)
        encoder.endEncoding()
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder,
                          pipeline: MTLComputePipelineState,
                          threads: Int) {
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }
}
