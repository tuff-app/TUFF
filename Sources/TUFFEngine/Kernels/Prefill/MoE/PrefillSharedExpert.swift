import Foundation
import Metal

final class PrefillSharedExpert {
    /// `TUFF_VERIFY_SHARED_READS=off` runs a verification block's rows one
    /// at a time. Read once, not on every encode.
    static let verifySharesReads = ProcessInfo.processInfo.environment["TUFF_VERIFY_SHARED_READS"] != "off"
    static let concurrentGateUpEnabled =
        ProcessInfo.processInfo.environment["TUFF_PREFILL_CONCURRENT_PROJ"] != "off"
    private let shared: SharedExpertRuntime
    private let batched: MPPPrefillAffineQMM?
    private let gatedDown: DequantInt4GEMV?
    private let activationPSO: MTLComputePipelineState

    init(context: MetalContext, weightBits: Int = 8,
         siluActivation: Bool = false,
         groupSize: Int = Quantization.groupSize,
         allowBatched: Bool = true) throws {
        self.shared = try SharedExpertRuntime(context: context,
                                              weightBits: weightBits,
                                              siluActivation: siluActivation,
                                              groupSize: groupSize)
        self.gatedDown = weightBits == 4 ? try DequantInt4GEMV(context: context, groupSize: groupSize) : nil
        // INT8 shared weights are grouped at 64 whatever the checkpoint's INT4
        // group, as `dequant_int8.metal` assumes.
        self.batched = allowBatched
            ? MPPPrefillAffineQMM(context: context, bits: weightBits,
                                  groupSize: weightBits == 8 ? Quantization.groupSize : groupSize)
            : nil
        self.activationPSO = try context.pipeline(
            siluActivation ? "silu_mul_fp16" : "gelu_mul_fp16")
    }

    var usesBatchedPath: Bool { batched != nil }

    /// Scratch elements each of gate, up and activation needs for `tokens`
    /// rows: a whole chunk on the batched path, one token otherwise.
    static func scratchElements(tokens: Int, intermediate: Int) -> Int {
        max(1, tokens) * intermediate
    }

    func encodeBlock(commandBuffer cb: MTLCommandBuffer,
                            x: MTLBuffer,
                            xOffset: Int = 0,
                            y: MTLBuffer,
                            yOffset: Int = 0,
                            gate: SharedExpertInt8Proj,
                            up: SharedExpertInt8Proj,
                            down: SharedExpertInt8Proj,
                            scratchGate: MTLBuffer,
                            scratchGateOffset: Int = 0,
                            scratchUp: MTLBuffer,
                            scratchUpOffset: Int = 0,
                            scratchAct: MTLBuffer,
                            scratchActOffset: Int = 0,
                            queryCount: Int,
                            d: Int,
                            intermediate: Int,
                            xStrideElements: Int,
                            yStrideElements: Int,
                            speculativeVerification: Bool = false,
                            outputGate: MTLBuffer? = nil, outputGateOffset: Int = 0) throws {
        precondition(queryCount >= 0, "queryCount must be non-negative")
        precondition(d > 0, "d must be positive")
        precondition(intermediate > 0, "intermediate must be positive")
        precondition(xStrideElements >= d, "x stride is too small")
        precondition(yStrideElements >= d, "y stride is too small")
        guard gate.rows == UInt32(intermediate), gate.cols == UInt32(d),
              up.rows == UInt32(intermediate), up.cols == UInt32(d),
              down.rows == UInt32(d), down.cols == UInt32(intermediate) else {
            throw SharedExpertInt8Error.dimensionMismatch(
                "expected gate/up=(\(intermediate),\(d)) down=(\(d),\(intermediate))")
        }

        let halfBytes = MemoryLayout<Float16>.stride
        if let outputGate {
            guard outputGateOffset >= 0, outputGateOffset % 2 == 0,
                  outputGateOffset <= outputGate.length,
                  queryCount <= (outputGate.length - outputGateOffset) / halfBytes else {
                throw SharedExpertError.scratchTooSmall("prefill scalar gates exceed buffer")
            }
        }
        if PrefillBatchingPolicy.batchesProjections(tokenCount: queryCount,
                                                   speculativeVerification: speculativeVerification),
           xStrideElements == d, yStrideElements == d,
           try encodeBatched(commandBuffer: cb, x: x, xOffset: xOffset,
                             y: y, yOffset: yOffset,
                             gate: gate, up: up, down: down,
                             scratchGate: scratchGate, scratchGateOffset: scratchGateOffset,
                             scratchUp: scratchUp, scratchUpOffset: scratchUpOffset,
                             scratchAct: scratchAct, scratchActOffset: scratchActOffset,
                             queryCount: queryCount, d: d, intermediate: intermediate,
                             outputGate: outputGate, outputGateOffset: outputGateOffset) {
            return
        }
        // A verification block reads each weight once for all its rows, with
        // the per-row arithmetic of the loop below.
        if speculativeVerification, outputGate == nil,
           Self.verifySharesReads,
           try shared.encodeRows(commandBuffer: cb, x: x, xOffset: xOffset,
                             xStride: xStrideElements, gate: gate, up: up, down: down,
                             y: y, yOffset: yOffset, yStride: yStrideElements,
                             scratchGate: scratchGate, scratchGateOffset: scratchGateOffset,
                             scratchUp: scratchUp, scratchUpOffset: scratchUpOffset,
                             scratchAct: scratchAct, scratchActOffset: scratchActOffset,
                             rowCount: queryCount) {
            return
        }
        for row in 0..<queryCount {
            try shared.encode(commandBuffer: cb,
                              x: x,
                              xOffset: xOffset + row * xStrideElements * halfBytes,
                              gate: gate,
                              up: up,
                              down: down,
                              y: y,
                              yOffset: yOffset + row * yStrideElements * halfBytes,
                              scratchGate: scratchGate,
                              scratchGateOffset: scratchGateOffset,
                              scratchUp: scratchUp,
                              scratchUpOffset: scratchUpOffset,
                              scratchAct: scratchAct,
                              scratchActOffset: scratchActOffset,
                              outputGate: outputGate, outputGateOffset: outputGateOffset + row * halfBytes)
        }
    }

    /// The whole chunk as three batched projections around one activation
    /// pass: gate and up [T, I], activation [T, I], down [T, D]. Returns false
    /// before encoding anything when the batched kernel or the scratch cannot
    /// serve it, so the caller falls back to the per-token loop.
    private func encodeBatched(commandBuffer cb: MTLCommandBuffer,
                               x: MTLBuffer, xOffset: Int,
                               y: MTLBuffer, yOffset: Int,
                               gate: SharedExpertInt8Proj,
                               up: SharedExpertInt8Proj,
                               down: SharedExpertInt8Proj,
                               scratchGate: MTLBuffer, scratchGateOffset: Int,
                               scratchUp: MTLBuffer, scratchUpOffset: Int,
                               scratchAct: MTLBuffer, scratchActOffset: Int,
                               queryCount: Int, d: Int, intermediate: Int,
                               outputGate: MTLBuffer? = nil, outputGateOffset: Int = 0) throws -> Bool {
        guard outputGate == nil || gatedDown != nil else { return false }
        guard let batched,
              MPPPrefillAffineQMM.supports(k: d, n: intermediate, m: queryCount),
              MPPPrefillAffineQMM.supports(k: intermediate, n: d, m: queryCount),
              d.isMultiple(of: batched.groupSize),
              intermediate.isMultiple(of: batched.groupSize) else {
            return false
        }
        let bytes = queryCount * intermediate * MemoryLayout<Float16>.stride
        guard scratchGateOffset + bytes <= scratchGate.length,
              scratchUpOffset + bytes <= scratchUp.length,
              scratchActOffset + bytes <= scratchAct.length else {
            return false
        }
        func project(_ projection: SharedExpertInt8Proj,
                     _ input: MTLBuffer, _ inputOffset: Int,
                     _ output: MTLBuffer, _ outputOffset: Int) -> Bool {
            batched.encode(commandBuffer: cb,
                           weights: projection.weights, weightsOffset: projection.weightsOffset,
                           scales: projection.scales, scalesOffset: projection.scalesOffset,
                           biases: projection.biases, biasesOffset: projection.biasesOffset,
                           x: input, xOffset: inputOffset,
                           y: output, yOffset: outputOffset,
                           m: queryCount, n: Int(projection.rows), k: Int(projection.cols))
        }
        var encodedGateUpConcurrently = false
        if Self.concurrentGateUpEnabled,
           batched.accepts(scalesOffset: gate.scalesOffset, biasesOffset: gate.biasesOffset,
                           xOffset: xOffset, yOffset: scratchGateOffset,
                           m: queryCount, n: Int(gate.rows), k: Int(gate.cols)),
           batched.accepts(scalesOffset: up.scalesOffset, biasesOffset: up.biasesOffset,
                           xOffset: xOffset, yOffset: scratchUpOffset,
                           m: queryCount, n: Int(up.rows), k: Int(up.cols)) {
            SharedComputeEncoding.close(cb)
            if let encoder = cb.makeComputeCommandEncoder(dispatchType: .concurrent) {
                batched.encode(into: encoder,
                               weights: gate.weights, weightsOffset: gate.weightsOffset,
                               scales: gate.scales, scalesOffset: gate.scalesOffset,
                               biases: gate.biases, biasesOffset: gate.biasesOffset,
                               x: x, xOffset: xOffset,
                               y: scratchGate, yOffset: scratchGateOffset,
                               m: queryCount, n: Int(gate.rows), k: Int(gate.cols))
                batched.encode(into: encoder,
                               weights: up.weights, weightsOffset: up.weightsOffset,
                               scales: up.scales, scalesOffset: up.scalesOffset,
                               biases: up.biases, biasesOffset: up.biasesOffset,
                               x: x, xOffset: xOffset,
                               y: scratchUp, yOffset: scratchUpOffset,
                               m: queryCount, n: Int(up.rows), k: Int(up.cols))
                encoder.endEncoding()
                encodedGateUpConcurrently = true
            }
        }
        if !encodedGateUpConcurrently {
            guard project(gate, x, xOffset, scratchGate, scratchGateOffset),
                  project(up, x, xOffset, scratchUp, scratchUpOffset) else {
                throw SharedExpertInt8Error.dimensionMismatch(
                    "batched shared-expert projection refused after its shape was accepted")
            }
        }
        guard let encoder = cb.makeComputeCommandEncoder() else { return true }
        encoder.setComputePipelineState(activationPSO)
        encoder.setBuffer(scratchGate, offset: scratchGateOffset, index: 0)
        encoder.setBuffer(scratchUp, offset: scratchUpOffset, index: 1)
        encoder.setBuffer(scratchAct, offset: scratchActOffset, index: 2)
        var count = UInt32(queryCount * intermediate)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.size, index: 3)
        let width = min(activationPSO.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(MTLSize(width: Int(count), height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        encoder.endEncoding()
        if let outputGate, let gatedDown {
            gatedDown.encode(commandBuffer: cb,
                weights: down.weights, weightsOffset: down.weightsOffset,
                scales: down.scales, scalesOffset: down.scalesOffset,
                biases: down.biases, biasesOffset: down.biasesOffset,
                x: scratchAct, xOffset: scratchActOffset, y: y, yOffset: yOffset,
                m: down.rows, n: down.cols, outputGate: outputGate,
                outputGateOffset: outputGateOffset, queryCount: queryCount)
        } else {
            guard project(down, scratchAct, scratchActOffset, y, yOffset) else {
                throw SharedExpertInt8Error.dimensionMismatch(
                    "batched shared-expert down projection refused after its shape was accepted")
            }
        }
        return true
    }
}
