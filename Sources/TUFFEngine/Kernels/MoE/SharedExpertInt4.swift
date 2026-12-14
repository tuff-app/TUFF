import Foundation
import Metal

public enum SharedExpertError: Error, CustomStringConvertible {
    case unsupportedWeightBits(Int)
    case dimensionMismatch(String)
    case scratchTooSmall(String)
    case encoderUnavailable

    public var description: String {
        switch self {
        case .unsupportedWeightBits(let bits):
            return "SharedExpert unsupported weight bits: \(bits)"
        case .dimensionMismatch(let detail):
            return "SharedExpert dimension mismatch: \(detail)"
        case .scratchTooSmall(let detail):
            return "SharedExpert scratch too small: \(detail)"
        case .encoderUnavailable:
            return "SharedExpert could not create a Metal encoder"
        }
    }
}

public final class SharedExpertInt4 {
    static let fusedGateUpEnabled =
        ProcessInfo.processInfo.environment["TUFF_SHARED_INT4_FUSED"] != "off"

    private let int4: DequantInt4GEMV
    private let siluActivation: Bool
    private let geluMulPSO: MTLComputePipelineState

    public init(context: MetalContext,
                siluActivation: Bool = false,
                groupSize: Int = Quantization.groupSize,
                additionalShapes: [(m: Int, n: Int)] = []) throws {
        self.int4 = try DequantInt4GEMV(context: context, additionalShapes: additionalShapes,
                                        groupSize: groupSize)
        self.siluActivation = siluActivation
        self.geluMulPSO = try context.pipeline(
            siluActivation ? "silu_mul_fp16" : "gelu_mul_fp16")
    }

    public func encode(commandBuffer cb: MTLCommandBuffer,
                       x: MTLBuffer, xOffset: Int = 0,
                       gate: SharedExpertProjection,
                       up: SharedExpertProjection,
                       down: SharedExpertProjection,
                       y: MTLBuffer, yOffset: Int = 0,
                       scratchGate: MTLBuffer, scratchGateOffset: Int = 0,
                       scratchUp: MTLBuffer, scratchUpOffset: Int = 0,
                       scratchAct: MTLBuffer, scratchActOffset: Int = 0,
                       outputGate: MTLBuffer? = nil, outputGateOffset: Int = 0) throws {
        guard gate.rows == up.rows, gate.cols == up.cols,
              down.rows == gate.cols, down.cols == gate.rows else {
            throw SharedExpertError.dimensionMismatch(
                "gate=(\(gate.rows),\(gate.cols)) up=(\(up.rows),\(up.cols)) down=(\(down.rows),\(down.cols))")
        }
        let intermediate = Int(gate.rows)
        if let outputGate {
            guard outputGateOffset >= 0, outputGateOffset % 2 == 0,
                  outputGateOffset <= outputGate.length - 2 else {
                throw SharedExpertError.scratchTooSmall("scalar gate range exceeds buffer")
            }
        }
        let required = intermediate * MemoryLayout<Float16>.stride
        guard scratchGateOffset >= 0, scratchGateOffset + required <= scratchGate.length,
              scratchUpOffset >= 0, scratchUpOffset + required <= scratchUp.length,
              scratchActOffset >= 0, scratchActOffset + required <= scratchAct.length else {
            throw SharedExpertError.scratchTooSmall("need \(required) bytes per intermediate buffer")
        }
        let inputBytes = Int(gate.cols) * MemoryLayout<Float16>.stride
        let outputBytes = Int(down.rows) * MemoryLayout<Float16>.stride
        guard xOffset >= 0, xOffset + inputBytes <= x.length else {
            throw SharedExpertError.scratchTooSmall("input range exceeds x buffer")
        }
        guard yOffset >= 0, yOffset + outputBytes <= y.length else {
            throw SharedExpertError.scratchTooSmall("output range exceeds y buffer")
        }

        let fused = Self.fusedGateUpEnabled && int4.encodeGateUpAct(
            commandBuffer: cb,
            gate: (gate.weights, gate.weightsOffset, gate.scales, gate.scalesOffset,
                   gate.biases, gate.biasesOffset),
            up: (up.weights, up.weightsOffset, up.scales, up.scalesOffset,
                 up.biases, up.biasesOffset),
            x: x, xOffset: xOffset,
            act: scratchAct, actOffset: scratchActOffset,
            m: gate.rows, n: gate.cols, silu: siluActivation)
        if !fused {
            let paired = int4.encodePair(
                commandBuffer: cb,
                a: (gate.weights, gate.weightsOffset, gate.scales, gate.scalesOffset,
                    gate.biases, gate.biasesOffset),
                b: (up.weights, up.weightsOffset, up.scales, up.scalesOffset,
                    up.biases, up.biasesOffset),
                x: x, xOffset: xOffset,
                yA: scratchGate, yAOffset: scratchGateOffset,
                yB: scratchUp, yBOffset: scratchUpOffset,
                m: gate.rows, n: gate.cols)
            if !paired {
                int4.encode(commandBuffer: cb,
                            weights: gate.weights, weightsOffset: gate.weightsOffset,
                            scales: gate.scales, scalesOffset: gate.scalesOffset,
                            biases: gate.biases, biasesOffset: gate.biasesOffset,
                            x: x, xOffset: xOffset,
                            y: scratchGate, yOffset: scratchGateOffset,
                            m: gate.rows, n: gate.cols)
                int4.encode(commandBuffer: cb,
                            weights: up.weights, weightsOffset: up.weightsOffset,
                            scales: up.scales, scalesOffset: up.scalesOffset,
                            biases: up.biases, biasesOffset: up.biasesOffset,
                            x: x, xOffset: xOffset,
                            y: scratchUp, yOffset: scratchUpOffset,
                            m: up.rows, n: up.cols)
            }

            guard let encoder = cb.makeComputeCommandEncoder() else { return }
            encoder.setComputePipelineState(geluMulPSO)
            encoder.setBuffer(scratchGate, offset: scratchGateOffset, index: 0)
            encoder.setBuffer(scratchUp, offset: scratchUpOffset, index: 1)
            encoder.setBuffer(scratchAct, offset: scratchActOffset, index: 2)
            var count = UInt32(intermediate)
            encoder.setBytes(&count, length: MemoryLayout<UInt32>.size, index: 3)
            let width = min(geluMulPSO.maxTotalThreadsPerThreadgroup, 256)
            encoder.dispatchThreads(MTLSize(width: intermediate, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
            encoder.endEncoding()
        }

        int4.encode(commandBuffer: cb,
                    weights: down.weights, weightsOffset: down.weightsOffset,
                    scales: down.scales, scalesOffset: down.scalesOffset,
                    biases: down.biases, biasesOffset: down.biasesOffset,
                    x: scratchAct, xOffset: scratchActOffset,
                    y: y, yOffset: yOffset,
                    m: down.rows, n: down.cols,
                    outputGate: outputGate, outputGateOffset: outputGateOffset)
    }

    /// `rowCount` tokens (2...8) through one weight read per projection, for
    /// speculative verification. Row `r` reads `x` at `r * xStride` and writes
    /// `y` at `r * yStride`; the scratch buffers hold `[rowCount, intermediate]`.
    /// Each row's result equals `encode` for that row alone. Returns false,
    /// encoding nothing, when the rows or scratch do not fit; throws when
    /// Metal fails partway.
    func encodeRows(commandBuffer cb: MTLCommandBuffer,
                    x: MTLBuffer, xOffset: Int, xStride: Int,
                    gate: SharedExpertProjection,
                    up: SharedExpertProjection,
                    down: SharedExpertProjection,
                    y: MTLBuffer, yOffset: Int, yStride: Int,
                    scratchGate: MTLBuffer, scratchGateOffset: Int,
                    scratchUp: MTLBuffer, scratchUpOffset: Int,
                    scratchAct: MTLBuffer, scratchActOffset: Int,
                    rowCount: Int) throws -> Bool {
        guard (2...DequantInt4GEMV.maximumSharedRows).contains(rowCount),
              gate.rows == up.rows, gate.cols == up.cols,
              down.rows == gate.cols, down.cols == gate.rows else { return false }
        let intermediate = Int(gate.rows)
        let half = MemoryLayout<Float16>.stride
        let scratchBytes = rowCount * intermediate * half
        guard scratchGateOffset + scratchBytes <= scratchGate.length,
              scratchUpOffset + scratchBytes <= scratchUp.length,
              scratchActOffset + scratchBytes <= scratchAct.length,
              xOffset + ((rowCount - 1) * xStride + Int(gate.cols)) * half <= x.length,
              yOffset + ((rowCount - 1) * yStride + Int(down.rows)) * half <= y.length
        else { return false }
        // Every step must be encodable before any is encoded: returning false
        // after a partial encode would leave the caller's fallback reading a
        // half-written result.
        guard [gate, up, down].allSatisfy({
                  int4.canEncodeRows(n: $0.cols, weightsOffset: $0.weightsOffset, rowCount: rowCount)
              }) else { return false }
        func project(_ p: SharedExpertProjection, x: MTLBuffer, xOffset: Int, xStride: Int,
                     y: MTLBuffer, yOffset: Int, yStride: Int) -> Bool {
            int4.encodeRows(commandBuffer: cb,
                            weights: p.weights, weightsOffset: p.weightsOffset,
                            scales: p.scales, scalesOffset: p.scalesOffset,
                            biases: p.biases, biasesOffset: p.biasesOffset,
                            x: x, xOffset: xOffset, xStride: xStride,
                            y: y, yOffset: yOffset, yStride: yStride,
                            m: p.rows, n: p.cols, rowCount: rowCount)
        }
        // After the checks above, a failure here means Metal could not make
        // an encoder, and part of the block may already be encoded.
        let fused = siluActivation && Self.fusedGateUpEnabled && int4.encodeGateUpSiluRows(
            commandBuffer: cb,
            gate: (gate.weights, gate.weightsOffset, gate.scales, gate.scalesOffset,
                   gate.biases, gate.biasesOffset),
            up: (up.weights, up.weightsOffset, up.scales, up.scalesOffset,
                 up.biases, up.biasesOffset),
            x: x, xOffset: xOffset, xStride: xStride,
            act: scratchAct, actOffset: scratchActOffset, yStride: intermediate,
            m: gate.rows, n: gate.cols, rowCount: rowCount)
        if !fused {
            guard project(gate, x: x, xOffset: xOffset, xStride: xStride,
                          y: scratchGate, yOffset: scratchGateOffset, yStride: intermediate),
                  project(up, x: x, xOffset: xOffset, xStride: xStride,
                          y: scratchUp, yOffset: scratchUpOffset, yStride: intermediate),
                  let encoder = cb.makeComputeCommandEncoder() else {
                throw SharedExpertError.encoderUnavailable
            }
            encoder.setComputePipelineState(geluMulPSO)
            encoder.setBuffer(scratchGate, offset: scratchGateOffset, index: 0)
            encoder.setBuffer(scratchUp, offset: scratchUpOffset, index: 1)
            encoder.setBuffer(scratchAct, offset: scratchActOffset, index: 2)
            var count = UInt32(rowCount * intermediate)
            encoder.setBytes(&count, length: MemoryLayout<UInt32>.size, index: 3)
            let width = min(geluMulPSO.maxTotalThreadsPerThreadgroup, 256)
            encoder.dispatchThreads(MTLSize(width: rowCount * intermediate, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
            encoder.endEncoding()
        }
        guard project(down, x: scratchAct, xOffset: scratchActOffset, xStride: intermediate,
                      y: y, yOffset: yOffset, yStride: yStride) else {
            throw SharedExpertError.encoderUnavailable
        }
        return true
    }
}

public final class SharedExpertRuntime {
    private enum Implementation {
        case int4(SharedExpertInt4)
        case int8(SharedExpertInt8)
    }

    private let implementation: Implementation
    public let weightBits: Int

    /// The INT8 implementation's ushort path (`SharedExpertInt8.u16Enabled`);
    /// always false for INT4.
    var int8U16Enabled: Bool {
        get { if case .int8(let runtime) = implementation { return runtime.u16Enabled }; return false }
        set { if case .int8(let runtime) = implementation { runtime.u16Enabled = newValue } }
    }
    /// INT8 dispatches encoded on the ushort path.
    var int8U16Dispatches: Int {
        if case .int8(let runtime) = implementation { return runtime.u16Dispatches }
        return 0
    }

    /// `groupSize` applies to the INT4 implementation only: an 8-bit shared
    /// expert is grouped at 64 in every architecture.
    public init(context: MetalContext, weightBits: Int,
                siluActivation: Bool = false,
                groupSize: Int = Quantization.groupSize,
                wideInt8: Bool = false,
                int4Shapes: [(m: Int, n: Int)] = []) throws {
        self.weightBits = weightBits
        switch weightBits {
        case 4: self.implementation = .int4(try SharedExpertInt4(
            context: context, siluActivation: siluActivation,
            groupSize: groupSize, additionalShapes: int4Shapes))
        case 8: self.implementation = .int8(try SharedExpertInt8(
            context: context, siluActivation: siluActivation, wide: wideInt8))
        default: throw SharedExpertError.unsupportedWeightBits(weightBits)
        }
    }

    /// Shared weight reads for a verification block; INT4 only. See
    /// `SharedExpertInt4.encodeRows`.
    func encodeRows(commandBuffer: MTLCommandBuffer,
                    x: MTLBuffer, xOffset: Int, xStride: Int,
                    gate: SharedExpertProjection, up: SharedExpertProjection,
                    down: SharedExpertProjection,
                    y: MTLBuffer, yOffset: Int, yStride: Int,
                    scratchGate: MTLBuffer, scratchGateOffset: Int,
                    scratchUp: MTLBuffer, scratchUpOffset: Int,
                    scratchAct: MTLBuffer, scratchActOffset: Int,
                    rowCount: Int) throws -> Bool {
        guard case .int4(let runtime) = implementation else { return false }
        return try runtime.encodeRows(commandBuffer: commandBuffer, x: x, xOffset: xOffset,
                                  xStride: xStride, gate: gate, up: up, down: down,
                                  y: y, yOffset: yOffset, yStride: yStride,
                                  scratchGate: scratchGate, scratchGateOffset: scratchGateOffset,
                                  scratchUp: scratchUp, scratchUpOffset: scratchUpOffset,
                                  scratchAct: scratchAct, scratchActOffset: scratchActOffset,
                                  rowCount: rowCount)
    }

    public func encode(commandBuffer: MTLCommandBuffer,
                       x: MTLBuffer, xOffset: Int = 0,
                       gate: SharedExpertProjection,
                       up: SharedExpertProjection,
                       down: SharedExpertProjection,
                       y: MTLBuffer, yOffset: Int = 0,
                       scratchGate: MTLBuffer, scratchGateOffset: Int = 0,
                       scratchUp: MTLBuffer, scratchUpOffset: Int = 0,
                       scratchAct: MTLBuffer, scratchActOffset: Int = 0,
                       outputGate: MTLBuffer? = nil, outputGateOffset: Int = 0) throws {
        switch implementation {
        case .int4(let runtime):
            try runtime.encode(commandBuffer: commandBuffer, x: x, xOffset: xOffset,
                               gate: gate, up: up, down: down, y: y, yOffset: yOffset,
                               scratchGate: scratchGate, scratchGateOffset: scratchGateOffset,
                               scratchUp: scratchUp, scratchUpOffset: scratchUpOffset,
                               scratchAct: scratchAct, scratchActOffset: scratchActOffset,
                               outputGate: outputGate, outputGateOffset: outputGateOffset)
        case .int8(let runtime):
            guard outputGate == nil else { throw SharedExpertError.unsupportedWeightBits(weightBits) }
            try runtime.encode(commandBuffer: commandBuffer, x: x, xOffset: xOffset,
                               gate: gate, up: up, down: down, y: y, yOffset: yOffset,
                               scratchAct: scratchAct, scratchActOffset: scratchActOffset)
        }
    }
}
