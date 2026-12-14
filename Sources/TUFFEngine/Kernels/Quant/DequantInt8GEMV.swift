import Foundation
import Metal

/// Swift wrapper for `dequant_int8_gemv_simd`.
///
///   y = W * x
///
/// where W (M rows, N cols) is MLX-affine 8-bit (group=64) with BF16 scale +
/// BF16 bias per group, x is FP16 [N], y is FP16 [M].
///
/// Same kernel, two call sites:
///   * router  — M=128,    N=2816 (one per layer)
///   * lm_head — M=262144, N=2816 (final classifier, tied with embed table)
///
/// One SIMD group (32 threads) runs per output row.
final class DequantInt8GEMV {
    private struct Shape: Hashable {
        var m: UInt32
        var n: UInt32
    }

    private let pso: MTLComputePipelineState
    private let scalarGateRowsPSO: MTLComputePipelineState
    private let specializedPSOs: [Shape: MTLComputePipelineState]
    /// The same kernels reading each lane's byte pair as one ushort and its
    /// inputs as half2, four groups ahead (`FC_INT8_U16`). Same arithmetic in
    /// the same order, so bit-identical; empty for the wide (Flint) kernel.
    private let u16PSO: MTLComputePipelineState?
    private let u16SpecializedPSOs: [Shape: MTLComputePipelineState]

    /// The ushort path took 7.6% off a Gemma 4 12B QAT token on an M2, whose
    /// MLP is INT8.
    /// `TUFF_INT8_GEMV_U16=off` keeps the one-byte loads.
    static let u16Default: Bool =
        ProcessInfo.processInfo.environment["TUFF_INT8_GEMV_U16"]?.lowercased() != "off"
    /// Starts from `TUFF_INT8_GEMV_U16`; tests flip it per instance.
    var u16Enabled = DequantInt8GEMV.u16Default
    /// GEMVs encoded on the ushort path, so tests can see it ran.
    private(set) var u16Dispatches = 0
    static let u16Constant = MetalFunctionConstant(index: 79, value: .bool(true))

    /// The ushort path needs two-byte aligned weight rows and four-byte
    /// aligned input. Rows are a multiple of 64 bytes apart.
    static func u16Aligned(weightsOffset: Int, xOffset: Int) -> Bool {
        weightsOffset % 2 == 0 && xOffset % 4 == 0
    }
    private static let realDecodeShapes: [Shape] = [
        Shape(m: 128, n: 2816),     // router.proj
        Shape(m: 2112, n: 2816),    // shared expert gate/up
        Shape(m: 2816, n: 2112),    // shared expert down
    ]

    /// `wide` selects the four-bytes-per-lane row kernel (Flint).
    init(context: MetalContext,
         additionalShapes: [(m: Int, n: Int)] = [],
         wide: Bool = false) throws {
        let kernelName = "dequant_int8_gemv_simd"
        let wideConstants: [MetalFunctionConstant] = wide
            ? [MetalFunctionConstant(index: 75, value: .bool(true))] : []
        self.pso = try context.pipeline(kernelName, constants: wideConstants)
        self.scalarGateRowsPSO = try context.pipeline("dequant_int8_scalar_gate_rows",
                                                      constants: wideConstants)

        let shapes = Self.realDecodeShapes
            + additionalShapes.map { Shape(m: UInt32($0.m), n: UInt32($0.n)) }
        var variants: [Shape: MTLComputePipelineState] = [:]
        var u16Variants: [Shape: MTLComputePipelineState] = [:]
        for shape in shapes {
            let shapeConstants = [
                MetalFunctionConstant(index: 70, value: .uint32(shape.m)),
                MetalFunctionConstant(index: 71, value: .uint32(shape.n)),
                MetalFunctionConstant(index: 72, value: .bool(true)),
            ]
            variants[shape] = try context.pipeline(kernelName, constants: shapeConstants + wideConstants)
            if !wide {
                u16Variants[shape] = try context.pipeline(kernelName,
                                                          constants: shapeConstants + [Self.u16Constant])
            }
        }
        self.specializedPSOs = variants
        self.u16SpecializedPSOs = u16Variants
        self.u16PSO = wide ? nil : try context.pipeline(kernelName, constants: [Self.u16Constant])
    }

    /// Encodes the GEMV onto `commandBuffer`. Offsets allow passing the same
    /// mmap'd `MTLBuffer` for weights / scales / biases when they share a
    /// page-aligned blob.
    func encode(commandBuffer: MTLCommandBuffer,
                       weights: MTLBuffer, weightsOffset: Int = 0,
                       scales:  MTLBuffer, scalesOffset:  Int = 0,
                       biases:  MTLBuffer, biasesOffset:  Int = 0,
                       x:       MTLBuffer,
                       xOffset: Int = 0,
                       y:       MTLBuffer,
                       yOffset: Int = 0,
                       m: UInt32,
                       n: UInt32) {
        precondition(n % UInt32(Quantization.groupSize) == 0,
                     "N must be a multiple of \(Quantization.groupSize)")
        precondition(xOffset >= 0 && yOffset >= 0, "buffer offsets must be non-negative")
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        let shape = Shape(m: m, n: n)
        if u16Enabled, let u16PSO,
           Self.u16Aligned(weightsOffset: weightsOffset, xOffset: xOffset) {
            enc.setComputePipelineState(u16SpecializedPSOs[shape] ?? u16PSO)
            u16Dispatches += 1
        } else {
            enc.setComputePipelineState(specializedPSOs[shape] ?? pso)
        }
        enc.setBuffer(weights, offset: weightsOffset, index: 0)
        enc.setBuffer(scales,  offset: scalesOffset,  index: 1)
        enc.setBuffer(biases,  offset: biasesOffset,  index: 2)
        enc.setBuffer(x,       offset: xOffset,       index: 3)
        enc.setBuffer(y,       offset: yOffset,       index: 4)
        var mVar = m
        var nVar = n
        enc.setBytes(&mVar, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&nVar, length: MemoryLayout<UInt32>.size, index: 6)

        let rowsPerTG = 8
        let tgSize  = MTLSize(width: 32 * rowsPerTG, height: 1, depth: 1)
        let tgCount = MTLSize(width: (Int(m) + rowsPerTG - 1) / rowsPerTG,
                              height: 1, depth: 1)
        enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
        enc.endEncoding()
    }

    /// Batched `M = 1` scalar gate over `rows` token rows in one dispatch.
    func encodeScalarGateRows(commandBuffer: MTLCommandBuffer,
                              weights: MTLBuffer, weightsOffset: Int = 0,
                              scales:  MTLBuffer, scalesOffset:  Int = 0,
                              biases:  MTLBuffer, biasesOffset:  Int = 0,
                              x:       MTLBuffer, xOffset: Int = 0,
                              y:       MTLBuffer, yOffset: Int = 0,
                              rows: UInt32,
                              n: UInt32,
                              xStride: UInt32) {
        precondition(rows > 0 && n % UInt32(Quantization.groupSize) == 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(scalarGateRowsPSO)
        enc.setBuffer(weights, offset: weightsOffset, index: 0)
        enc.setBuffer(scales,  offset: scalesOffset,  index: 1)
        enc.setBuffer(biases,  offset: biasesOffset,  index: 2)
        enc.setBuffer(x,       offset: xOffset,       index: 3)
        enc.setBuffer(y,       offset: yOffset,       index: 4)
        var tVar = rows, nVar = n, strideVar = xStride
        enc.setBytes(&tVar, length: 4, index: 5)
        enc.setBytes(&nVar, length: 4, index: 6)
        enc.setBytes(&strideVar, length: 4, index: 7)
        let rowsPerTG = 8
        enc.dispatchThreadgroups(
            MTLSize(width: (Int(rows) + rowsPerTG - 1) / rowsPerTG, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * rowsPerTG, height: 1, depth: 1))
        enc.endEncoding()
    }
}
