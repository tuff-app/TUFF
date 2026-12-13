import Foundation
import Metal

final class FusedQKVGEMV {
    private struct Shape: Hashable {
        var qRows: UInt32
        var kvRows: UInt32
        var n: UInt32
    }

    let groupSize: Int
    private let pso: MTLComputePipelineState
    private let psoAligned4: MTLComputePipelineState
    private let psoR2: MTLComputePipelineState
    private let psoR2Aligned4: MTLComputePipelineState
    private let specializedPSOs: [Shape: MTLComputePipelineState]
    private let specializedPSOsAligned4: [Shape: MTLComputePipelineState]
    private let specializedR2PSOs: [Shape: MTLComputePipelineState]
    private let specializedR2PSOsAligned4: [Shape: MTLComputePipelineState]

    private static let realDecodeShapes: [Shape] = [
        Shape(qRows: 4096, kvRows: 2048, n: 2816),
        Shape(qRows: 8192, kvRows: 1024, n: 2816),
    ]

    /// `groupSize` reaches the packed q/k/v GEMV, which dequantizes INT4.
    /// Function constants are per-pipeline: omitting it decodes at 64.
    init(context: MetalContext,
         additionalShapes: [(qRows: Int, kvRows: Int, n: Int)] = [],
         groupSize: Int = Quantization.groupSize) throws {
        precondition(Quantization.supportedGroupSizes.contains(groupSize),
                     "unsupported affine group size \(groupSize)")
        self.groupSize = groupSize
        let groupConstants: [MetalFunctionConstant] =
            groupSize == Quantization.groupSize
                ? []
                : [MetalFunctionConstant(
                    index: Quantization.groupSizeFunctionConstantIndex,
                    value: .uint32(UInt32(groupSize)))]
        self.pso = try context.pipeline("dequant_int4_qkv_gemv_simd",
                                        constants: groupConstants,
                                        maxTotalThreadsPerThreadgroup: 256)
        self.psoAligned4 = try context.pipeline("dequant_int4_qkv_gemv_simd",
                                                constants: groupConstants + [DequantInt4GEMV.aligned4Constant],
                                                maxTotalThreadsPerThreadgroup: 256)
        self.psoR2 = try context.pipeline("dequant_int4_qkv_gemv_r2_sg8",
                                          constants: groupConstants,
                                          maxTotalThreadsPerThreadgroup: 256)
        self.psoR2Aligned4 = try context.pipeline("dequant_int4_qkv_gemv_r2_sg8",
                                                  constants: groupConstants + [DequantInt4GEMV.aligned4Constant],
                                                  maxTotalThreadsPerThreadgroup: 256)
        var variants: [Shape: MTLComputePipelineState] = [:]
        var variantsAligned4: [Shape: MTLComputePipelineState] = [:]
        var variantsR2: [Shape: MTLComputePipelineState] = [:]
        var variantsR2Aligned4: [Shape: MTLComputePipelineState] = [:]
        let shapes = Self.realDecodeShapes + additionalShapes.map {
            Shape(qRows: UInt32($0.qRows), kvRows: UInt32($0.kvRows), n: UInt32($0.n))
        }
        for shape in Set(shapes) {
            let c = groupConstants + [
                MetalFunctionConstant(index: 23, value: .uint32(shape.qRows)),
                MetalFunctionConstant(index: 24, value: .uint32(shape.kvRows)),
                MetalFunctionConstant(index: 25, value: .uint32(shape.n)),
                MetalFunctionConstant(index: 26, value: .bool(true)),
            ]
            variants[shape] = try context.pipeline(
                "dequant_int4_qkv_gemv_simd",
                constants: c,
                maxTotalThreadsPerThreadgroup: 256)
            variantsAligned4[shape] = try context.pipeline(
                "dequant_int4_qkv_gemv_simd",
                constants: c + [DequantInt4GEMV.aligned4Constant],
                maxTotalThreadsPerThreadgroup: 256)
            variantsR2[shape] = try context.pipeline(
                "dequant_int4_qkv_gemv_r2_sg8",
                constants: c,
                maxTotalThreadsPerThreadgroup: 256)
            variantsR2Aligned4[shape] = try context.pipeline(
                "dequant_int4_qkv_gemv_r2_sg8",
                constants: c + [DequantInt4GEMV.aligned4Constant],
                maxTotalThreadsPerThreadgroup: 256)
        }
        self.specializedPSOs = variants
        self.specializedPSOsAligned4 = variantsAligned4
        self.specializedR2PSOs = variantsR2
        self.specializedR2PSOsAligned4 = variantsR2Aligned4
    }

    func encode(commandBuffer: MTLCommandBuffer,
                       qWeights: MTLBuffer, qWeightsOffset: Int = 0,
                       qScales: MTLBuffer, qScalesOffset: Int = 0,
                       qBiases: MTLBuffer, qBiasesOffset: Int = 0,
                       kWeights: MTLBuffer, kWeightsOffset: Int = 0,
                       kScales: MTLBuffer, kScalesOffset: Int = 0,
                       kBiases: MTLBuffer, kBiasesOffset: Int = 0,
                       vWeights: MTLBuffer, vWeightsOffset: Int = 0,
                       vScales: MTLBuffer, vScalesOffset: Int = 0,
                       vBiases: MTLBuffer, vBiasesOffset: Int = 0,
                       x: MTLBuffer, xOffset: Int = 0,
                       qOut: MTLBuffer, qOutOffset: Int = 0,
                       kOut: MTLBuffer, kOutOffset: Int = 0,
                       vOut: MTLBuffer, vOutOffset: Int = 0,
                       qRows: UInt32,
                       kvRows: UInt32,
                       n: UInt32) {
        precondition(n % UInt32(groupSize) == 0,
                     "N must be a multiple of \(groupSize)")
        precondition(qWeightsOffset % 2 == 0 &&
                     kWeightsOffset % 2 == 0 &&
                     vWeightsOffset % 2 == 0,
                     "FusedQKVGEMV needs 2-aligned weights offsets")
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        let shape = Shape(qRows: qRows, kvRows: kvRows, n: n)
        let aligned4 = DequantInt4GEMV.isAligned4(qWeights, offset: qWeightsOffset)
            && DequantInt4GEMV.isAligned4(kWeights, offset: kWeightsOffset)
            && DequantInt4GEMV.isAligned4(vWeights, offset: vWeightsOffset)
        let useR2 = DequantInt4GEMV.fastDecodeEnabled
            && (qRows & 1) == 0 && (kvRows & 1) == 0
        if useR2 {
            enc.setComputePipelineState(
                aligned4 ? (specializedR2PSOsAligned4[shape] ?? psoR2Aligned4)
                         : (specializedR2PSOs[shape] ?? psoR2))
        } else {
            enc.setComputePipelineState(
                aligned4 ? (specializedPSOsAligned4[shape] ?? psoAligned4)
                         : (specializedPSOs[shape] ?? pso))
        }
        enc.setBuffer(qWeights, offset: qWeightsOffset, index: 0)
        enc.setBuffer(qScales, offset: qScalesOffset, index: 1)
        enc.setBuffer(qBiases, offset: qBiasesOffset, index: 2)
        enc.setBuffer(kWeights, offset: kWeightsOffset, index: 3)
        enc.setBuffer(kScales, offset: kScalesOffset, index: 4)
        enc.setBuffer(kBiases, offset: kBiasesOffset, index: 5)
        enc.setBuffer(vWeights, offset: vWeightsOffset, index: 6)
        enc.setBuffer(vScales, offset: vScalesOffset, index: 7)
        enc.setBuffer(vBiases, offset: vBiasesOffset, index: 8)
        enc.setBuffer(x, offset: xOffset, index: 9)
        enc.setBuffer(qOut, offset: qOutOffset, index: 10)
        enc.setBuffer(kOut, offset: kOutOffset, index: 11)
        enc.setBuffer(vOut, offset: vOutOffset, index: 12)
        var qVar = qRows
        var kvVar = kvRows
        var nVar = n
        enc.setBytes(&qVar, length: MemoryLayout<UInt32>.size, index: 13)
        enc.setBytes(&kvVar, length: MemoryLayout<UInt32>.size, index: 14)
        enc.setBytes(&nVar, length: MemoryLayout<UInt32>.size, index: 15)
        let totalRows = Int(qRows + 2 * kvRows)
        let rowsPerTG = useR2 ? 16 : 8
        enc.dispatchThreadgroups(MTLSize(width: (totalRows + rowsPerTG - 1) / rowsPerTG,
                                         height: 1,
                                         depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256,
                                                                 height: 1,
                                                                 depth: 1))
        enc.endEncoding()
    }
}
