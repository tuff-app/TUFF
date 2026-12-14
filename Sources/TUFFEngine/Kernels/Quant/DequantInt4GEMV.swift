import Foundation
import Metal

/// MLX-affine INT4 matrix-vector multiplication.
/// Eight SIMD groups process eight output rows per threadgroup.
///
/// Measured on M2 (E2B shapes): this one-row-per-SIMD layout reaches 55-80
/// GB/s and beat wider-load designs (8 or 4 rows per SIMD with 16-byte
/// vector loads ran 1.3-2x slower), so it stays the production kernel.
final class DequantInt4GEMV {
    private struct Shape: Hashable {
        var m: UInt32
        var n: UInt32
    }

    private static let rowsPerThreadgroup = 8
    private static let realDecodeShapes: [Shape] = [
        Shape(m: 4096, n: 2816),
        Shape(m: 2048, n: 2816),
        Shape(m: 2816, n: 4096),
        Shape(m: 8192, n: 2816),
        Shape(m: 1024, n: 2816),
        Shape(m: 2816, n: 8192),
    ]

    static let fastDecodeEnabled =
        ProcessInfo.processInfo.environment["TUFF_INT4_GEMV_FAST"] != "off"
    /// Fewest output rows that take the two-rows-per-SIMD kernel. It is
    /// bit-identical to the one-row kernel; on an M2 it is 7 to 10% faster
    /// from 1,536 rows (Gemma 4 E2B's o_proj and down_proj) and no faster at
    /// 1,024 or below. `TUFF_INT4_R2_MIN_ROWS=2048` restores the old cutoff.
    static let r2MinimumRows: UInt32 =
        UInt32(ProcessInfo.processInfo.environment["TUFF_INT4_R2_MIN_ROWS"] ?? "") ?? 1_536
    static let alignedU32Enabled =
        ProcessInfo.processInfo.environment["TUFF_INT4_ALIGNED_U32"] != "off"
    static let aligned4Constant = MetalFunctionConstant(index: 29, value: .bool(true))

    /// Checks actual GPU virtual address alignment (`buffer.gpuAddress + offset`),
    /// not just `offset`, because `ResidentBufferSet` slices mmap'd regions at
    /// tensor boundaries which may be 2-byte aligned on some checkpoints.
    @inline(__always)
    static func isAligned4(_ buffer: MTLBuffer, offset: Int) -> Bool {
        alignedU32Enabled && ((buffer.gpuAddress &+ UInt64(offset)) & 3) == 0
    }

    private let pipeline: MTLComputePipelineState
    private let pipelineAligned4: MTLComputePipelineState
    private let gatedPipeline: MTLComputePipelineState
    private let splitKPipeline: MTLComputePipelineState
    private let splitKAligned4Pipeline: MTLComputePipelineState
    private let splitKSpecialized: [Shape: MTLComputePipelineState]
    private let splitKSpecializedAligned4: [Shape: MTLComputePipelineState]
    private let specializedPipelines: [Shape: MTLComputePipelineState]
    private let specializedPipelinesAligned4: [Shape: MTLComputePipelineState]
    private var r2Sg8Pipelines: [Shape: MTLComputePipelineState] = [:]
    private var r4Sg8Pipelines: [Shape: MTLComputePipelineState] = [:]
    private var gateUpSiluPipelines: [Shape: MTLComputePipelineState] = [:]
    private var gateUpSiluAligned4Pipelines: [Shape: MTLComputePipelineState] = [:]
    private var gateUpGeluPipelines: [Shape: MTLComputePipelineState] = [:]
    private var gateUpGeluAligned4Pipelines: [Shape: MTLComputePipelineState] = [:]

    /// Affine group size this instance decodes. Every checkpoint in the
    /// lineup uses 64; Qwen3.8 Flash Next is quantized at 32, which its n-gram
    /// PLE rows require — they are 160 values wide, and 160 is not divisible
    /// by 64.
    let groupSize: Int

    /// `dequant_int4_gemv_rows`, one pipeline per row count, built on first
    /// use: only speculative verification needs them.
    private let context: MetalContext
    private let groupConstants: [MetalFunctionConstant]
    private var rowsPipelines: [Int: MTLComputePipelineState] = [:]
    private var rowsAligned4Pipelines: [Int: MTLComputePipelineState] = [:]
    private var pairPipelines: [Shape: MTLComputePipelineState] = [:]
    private var wideRowsPipelines: [Int: MTLComputePipelineState] = [:]
    private var wideRowsAligned4Pipelines: [Int: MTLComputePipelineState] = [:]
    private var gateUpSiluRowsPipelines: [Int: MTLComputePipelineState] = [:]
    private var gateUpSiluRowsAligned4Pipelines: [Int: MTLComputePipelineState] = [:]
    private let rowsLock = NSLock()
    static let maximumSharedRows = 8

    /// `additionalShapes` compiles extra constant-folded variants for a
    /// non-Gemma model's decode shapes. Measured: an unspecialized
    /// 4096x2048 GEMV runs at 102 GB/s, the specialized one at 141 GB/s.
    ///
    /// At the default group size no function constant is set at all, so the
    /// 64 path compiles to exactly what it did before this became variable.
    init(context: MetalContext,
         additionalShapes: [(m: Int, n: Int)] = [],
         groupSize: Int = Quantization.groupSize) throws {
        precondition(Quantization.supportedGroupSizes.contains(groupSize),
                     "unsupported affine group size \(groupSize)")
        self.groupSize = groupSize
        self.context = context
        let groupConstants: [MetalFunctionConstant] =
            groupSize == Quantization.groupSize
                ? []
                : [MetalFunctionConstant(index: Quantization.groupSizeFunctionConstantIndex,
                                       value: .uint32(UInt32(groupSize)))]

        self.groupConstants = groupConstants
        self.pipeline = try context.pipeline(
            "dequant_int4_gemv_simd",
            constants: groupConstants,
            maxTotalThreadsPerThreadgroup: 256)
        self.pipelineAligned4 = try context.pipeline(
            "dequant_int4_gemv_simd",
            constants: groupConstants + [Self.aligned4Constant],
            maxTotalThreadsPerThreadgroup: 256)
        self.gatedPipeline = try context.pipeline("dequant_int4_gemv_gated",
            constants: groupConstants, maxTotalThreadsPerThreadgroup: 256)

        let shapes = Self.realDecodeShapes
            + additionalShapes.map { Shape(m: UInt32($0.m), n: UInt32($0.n)) }
        var specializedPipelines: [Shape: MTLComputePipelineState] = [:]
        var specializedPipelinesAligned4: [Shape: MTLComputePipelineState] = [:]
        for shape in shapes {
            let shapeConstants = groupConstants + [
                MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
                MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
                MetalFunctionConstant(index: 22, value: .bool(true)),
            ]
            specializedPipelines[shape] = try context.pipeline(
                "dequant_int4_gemv_simd",
                constants: shapeConstants,
                maxTotalThreadsPerThreadgroup: 256)
            specializedPipelinesAligned4[shape] = try context.pipeline(
                "dequant_int4_gemv_simd",
                constants: shapeConstants + [Self.aligned4Constant],
                maxTotalThreadsPerThreadgroup: 256)
        }
        self.specializedPipelines = specializedPipelines
        self.specializedPipelinesAligned4 = specializedPipelinesAligned4
        self.splitKPipeline = try context.pipeline("dequant_int4_gemv_splitk",
            constants: groupConstants, maxTotalThreadsPerThreadgroup: 256)
        self.splitKAligned4Pipeline = try context.pipeline("dequant_int4_gemv_splitk",
            constants: groupConstants + [Self.aligned4Constant], maxTotalThreadsPerThreadgroup: 256)
        var splitK: [Shape: MTLComputePipelineState] = [:]
        var splitKAligned4: [Shape: MTLComputePipelineState] = [:]
        for shape in shapes where Self.prefersSplitK(m: shape.m, n: shape.n) {
            let c = groupConstants + [
                MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
                MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
                MetalFunctionConstant(index: 22, value: .bool(true)),
            ]
            splitK[shape] = try context.pipeline(
                "dequant_int4_gemv_splitk",
                constants: c,
                maxTotalThreadsPerThreadgroup: 256)
            splitKAligned4[shape] = try context.pipeline(
                "dequant_int4_gemv_splitk",
                constants: c + [Self.aligned4Constant],
                maxTotalThreadsPerThreadgroup: 256)
        }
        self.splitKSpecialized = splitK
        self.splitKSpecializedAligned4 = splitKAligned4
    }

    /// Few rows over a long input: the shape `dequant_int4_gemv_splitk` is
    /// for. Callers opt in per call; nothing else changes kernel.
    static func prefersSplitK(m: UInt32, n: UInt32) -> Bool {
        m <= 512 && n >= 4_096
    }

    func encode(commandBuffer: MTLCommandBuffer,
                weights: MTLBuffer,
                weightsOffset: Int = 0,
                scales: MTLBuffer,
                scalesOffset: Int = 0,
                biases: MTLBuffer,
                biasesOffset: Int = 0,
                x: MTLBuffer,
                xOffset: Int = 0,
                y: MTLBuffer,
                yOffset: Int = 0,
                m: UInt32,
                n: UInt32, outputGate: MTLBuffer? = nil, outputGateOffset: Int = 0,
                queryCount: Int = 1, splitK: Bool = false) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encode(encoder: encoder,
               weights: weights, weightsOffset: weightsOffset,
               scales: scales, scalesOffset: scalesOffset,
               biases: biases, biasesOffset: biasesOffset,
               x: x, xOffset: xOffset, y: y, yOffset: yOffset,
               m: m, n: n, outputGate: outputGate, outputGateOffset: outputGateOffset,
               queryCount: queryCount, splitK: splitK)
        encoder.endEncoding()
    }

    /// Encode onto an open serial compute encoder (the decode path batches a
    /// whole token into one encoder).
    func encode(encoder: MTLComputeCommandEncoder,
                weights: MTLBuffer,
                weightsOffset: Int = 0,
                scales: MTLBuffer,
                scalesOffset: Int = 0,
                biases: MTLBuffer,
                biasesOffset: Int = 0,
                x: MTLBuffer,
                xOffset: Int = 0,
                y: MTLBuffer,
                yOffset: Int = 0,
                m: UInt32,
                n: UInt32, outputGate: MTLBuffer? = nil, outputGateOffset: Int = 0,
                queryCount: Int = 1, splitK: Bool = false) {
        precondition(queryCount > 0 && (queryCount == 1 || outputGate != nil))
        precondition(n % UInt32(groupSize) == 0,
                     "N must be a multiple of \(groupSize)")
        // The kernel reads packed weights through a `ushort*`; the repacker
        // guarantees two-byte sub-tensor alignment but not four-byte alignment.
        precondition(weightsOffset % 2 == 0,
                     "dequant_int4_gemv_simd needs a 2-aligned weightsOffset, got \(weightsOffset)")
        let aligned4 = Self.isAligned4(weights, offset: weightsOffset)
        let shape = Shape(m: m, n: n)
        let useSplitK = splitK && outputGate == nil && queryCount == 1
            && Self.prefersSplitK(m: m, n: n) && n % 256 == 0
        var rowsPerTG = Self.rowsPerThreadgroup
        if useSplitK {
            let pso = aligned4
                ? (splitKSpecializedAligned4[shape] ?? splitKAligned4Pipeline)
                : (splitKSpecialized[shape] ?? splitKPipeline)
            encoder.setComputePipelineState(pso)
        } else if outputGate == nil && queryCount == 1 && aligned4 && Self.fastDecodeEnabled
                    && m >= Self.r2MinimumRows && n >= 1024,
                  let r2 = r2Sg8Pipeline(shape) {
            encoder.setComputePipelineState(r2)
            rowsPerTG = 16
        } else if outputGate == nil && queryCount == 1 && aligned4 && Self.fastDecodeEnabled
                    && n == 256 && m >= 4096,
                  let r4 = r4Sg8Pipeline(shape) {
            encoder.setComputePipelineState(r4)
            rowsPerTG = 32
        } else if outputGate == nil {
            let pso = aligned4
                ? (specializedPipelinesAligned4[shape] ?? pipelineAligned4)
                : (specializedPipelines[shape] ?? pipeline)
            encoder.setComputePipelineState(pso)
        } else {
            encoder.setComputePipelineState(gatedPipeline)
        }
        if let outputGate { encoder.setBuffer(outputGate, offset: outputGateOffset, index: 7) }
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(scales, offset: scalesOffset, index: 1)
        encoder.setBuffer(biases, offset: biasesOffset, index: 2)
        encoder.setBuffer(x, offset: xOffset, index: 3)
        encoder.setBuffer(y, offset: yOffset, index: 4)
        var mValue = m
        var nValue = n
        encoder.setBytes(&mValue, length: MemoryLayout<UInt32>.size, index: 5)
        encoder.setBytes(&nValue, length: MemoryLayout<UInt32>.size, index: 6)

        let threadgroupSize = MTLSize(
            width: 32 * Self.rowsPerThreadgroup,
            height: 1,
            depth: 1)
        if useSplitK {
            encoder.dispatchThreadgroups(MTLSize(width: Int(m), height: 1, depth: 1),
                                         threadsPerThreadgroup: threadgroupSize)
            return
        }
        let threadgroupCount = MTLSize(
            width: (Int(m) + rowsPerTG - 1) / rowsPerTG,
            height: queryCount,
            depth: 1)
        encoder.dispatchThreadgroups(threadgroupCount,
                                     threadsPerThreadgroup: threadgroupSize)
    }

    typealias Matrix = (weights: MTLBuffer, weightsOffset: Int,
                        scales: MTLBuffer, scalesOffset: Int,
                        biases: MTLBuffer, biasesOffset: Int)

    func encodePair(commandBuffer: MTLCommandBuffer, a: Matrix, b: Matrix,
                    x: MTLBuffer, xOffset: Int,
                    yA: MTLBuffer, yAOffset: Int, yB: MTLBuffer, yBOffset: Int,
                    m: UInt32, n: UInt32) -> Bool {
        guard n % UInt32(groupSize) == 0, a.weightsOffset % 2 == 0, b.weightsOffset % 2 == 0,
              let pipeline = pairPipeline(Shape(m: m, n: n)),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return false }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(a.weights, offset: a.weightsOffset, index: 0)
        encoder.setBuffer(a.scales, offset: a.scalesOffset, index: 1)
        encoder.setBuffer(a.biases, offset: a.biasesOffset, index: 2)
        encoder.setBuffer(b.weights, offset: b.weightsOffset, index: 3)
        encoder.setBuffer(b.scales, offset: b.scalesOffset, index: 4)
        encoder.setBuffer(b.biases, offset: b.biasesOffset, index: 5)
        encoder.setBuffer(x, offset: xOffset, index: 6)
        encoder.setBuffer(yA, offset: yAOffset, index: 7)
        encoder.setBuffer(yB, offset: yBOffset, index: 8)
        var values = (m, n)
        encoder.setBytes(&values.0, length: 4, index: 9)
        encoder.setBytes(&values.1, length: 4, index: 10)
        encoder.dispatchThreadgroups(
            MTLSize(width: (2 * Int(m) + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup,
                    height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
        encoder.endEncoding()
        return true
    }

    /// Fused gate + up + SiLU*up (or GELU*up) in one dispatch, bit-for-bit
    /// identical to `encodePair` followed by `silu_mul_fp16` / `gelu_mul_fp16`.
    func encodeGateUpAct(commandBuffer: MTLCommandBuffer, gate: Matrix, up: Matrix,
                         x: MTLBuffer, xOffset: Int,
                         act: MTLBuffer, actOffset: Int,
                         m: UInt32, n: UInt32, silu: Bool) -> Bool {
        let aligned4 = Self.isAligned4(gate.weights, offset: gate.weightsOffset)
            && Self.isAligned4(up.weights, offset: up.weightsOffset)
        guard Self.fastDecodeEnabled, n % UInt32(groupSize) == 0,
              gate.weightsOffset % 2 == 0, up.weightsOffset % 2 == 0,
              let pipeline = gateUpActPipeline(Shape(m: m, n: n), aligned4: aligned4, silu: silu),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return false }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(gate.weights, offset: gate.weightsOffset, index: 0)
        encoder.setBuffer(gate.scales, offset: gate.scalesOffset, index: 1)
        encoder.setBuffer(gate.biases, offset: gate.biasesOffset, index: 2)
        encoder.setBuffer(up.weights, offset: up.weightsOffset, index: 3)
        encoder.setBuffer(up.scales, offset: up.scalesOffset, index: 4)
        encoder.setBuffer(up.biases, offset: up.biasesOffset, index: 5)
        encoder.setBuffer(x, offset: xOffset, index: 6)
        encoder.setBuffer(act, offset: actOffset, index: 7)
        var values = (m, n)
        encoder.setBytes(&values.0, length: 4, index: 8)
        encoder.setBytes(&values.1, length: 4, index: 9)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(m) + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup,
                    height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
        encoder.endEncoding()
        return true
    }

    func encodeGateUpSilu(commandBuffer: MTLCommandBuffer, gate: Matrix, up: Matrix,
                          x: MTLBuffer, xOffset: Int,
                          act: MTLBuffer, actOffset: Int,
                          m: UInt32, n: UInt32) -> Bool {
        encodeGateUpAct(commandBuffer: commandBuffer, gate: gate, up: up,
                        x: x, xOffset: xOffset, act: act, actOffset: actOffset,
                        m: m, n: n, silu: true)
    }

    private func r2Sg8Pipeline(_ shape: Shape) -> MTLComputePipelineState? {
        let specialized = specializedPipelines[shape] != nil
        let key = specialized ? shape : Shape(m: 0, n: 0)
        rowsLock.lock()
        defer { rowsLock.unlock() }
        if let p = r2Sg8Pipelines[key] { return p }
        let shapeConstants: [MetalFunctionConstant] = specialized ? [
            MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
            MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
            MetalFunctionConstant(index: 22, value: .bool(true)),
        ] : []
        guard let p = try? context.pipeline(
            "dequant_int4_gemv_r2_sg8",
            constants: groupConstants + shapeConstants + [Self.aligned4Constant],
            maxTotalThreadsPerThreadgroup: 256) else { return nil }
        r2Sg8Pipelines[key] = p
        return p
    }

    private func r4Sg8Pipeline(_ shape: Shape) -> MTLComputePipelineState? {
        let specialized = specializedPipelines[shape] != nil
        let key = specialized ? shape : Shape(m: 0, n: 0)
        rowsLock.lock()
        defer { rowsLock.unlock() }
        if let p = r4Sg8Pipelines[key] { return p }
        let shapeConstants: [MetalFunctionConstant] = specialized ? [
            MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
            MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
            MetalFunctionConstant(index: 22, value: .bool(true)),
        ] : []
        guard let p = try? context.pipeline(
            "dequant_int4_gemv_r4_sg8",
            constants: groupConstants + shapeConstants + [Self.aligned4Constant],
            maxTotalThreadsPerThreadgroup: 256) else { return nil }
        r4Sg8Pipelines[key] = p
        return p
    }

    private func gateUpActPipeline(_ shape: Shape, aligned4: Bool, silu: Bool) -> MTLComputePipelineState? {
        let specialized = specializedPipelines[shape] != nil
        let key = specialized ? shape : Shape(m: 0, n: 0)
        rowsLock.lock()
        defer { rowsLock.unlock() }
        if silu {
            if aligned4, let pipeline = gateUpSiluAligned4Pipelines[key] { return pipeline }
            if !aligned4, let pipeline = gateUpSiluPipelines[key] { return pipeline }
        } else {
            if aligned4, let pipeline = gateUpGeluAligned4Pipelines[key] { return pipeline }
            if !aligned4, let pipeline = gateUpGeluPipelines[key] { return pipeline }
        }
        let shapeConstants: [MetalFunctionConstant] = specialized ? [
            MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
            MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
            MetalFunctionConstant(index: 22, value: .bool(true)),
        ] : []
        let extra = aligned4 ? [Self.aligned4Constant] : []
        let name = silu ? "shared_int4_gate_up_silu_simd" : "shared_int4_gate_up_gelu_simd"
        guard let pipeline = try? context.pipeline(
            name,
            constants: groupConstants + shapeConstants + extra,
            maxTotalThreadsPerThreadgroup: 256) else { return nil }
        if silu {
            if aligned4 { gateUpSiluAligned4Pipelines[key] = pipeline }
            else { gateUpSiluPipelines[key] = pipeline }
        } else {
            if aligned4 { gateUpGeluAligned4Pipelines[key] = pipeline }
            else { gateUpGeluPipelines[key] = pipeline }
        }
        return pipeline
    }

    private func pairPipeline(_ shape: Shape) -> MTLComputePipelineState? {
        let specialized = specializedPipelines[shape] != nil
        let key = specialized ? shape : Shape(m: 0, n: 0)
        rowsLock.lock()
        defer { rowsLock.unlock() }
        if let pipeline = pairPipelines[key] { return pipeline }
        let shapeConstants: [MetalFunctionConstant] = specialized ? [
            MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
            MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
            MetalFunctionConstant(index: 22, value: .bool(true)),
        ] : []
        guard let pipeline = try? context.pipeline(
            "dequant_int4_gemv_pair_simd",
            constants: groupConstants + shapeConstants,
            maxTotalThreadsPerThreadgroup: 512) else { return nil }
        pairPipelines[key] = pipeline
        return pipeline
    }

    /// `rowCount` token rows through one weight read. Row `r` reads
    /// `x[xOffset + r * xStride ...]` and writes `y[yOffset + r * yStride ...]`
    /// (strides in elements). Each output equals what `encode` writes for that
    /// row alone. Returns false, encoding nothing, when the row count is
    /// outside 2...8 or the pipeline cannot be built; the caller then falls
    /// back to one `encode` per row.
    /// Whether `encodeRows` accepts this shape. A caller that needs several
    /// projections to all take the shared path checks them first.
    func canEncodeRows(n: UInt32, weightsOffset: Int, rowCount: Int) -> Bool {
        (2...Self.maximumSharedRows).contains(rowCount)
            && n % UInt32(groupSize) == 0 && weightsOffset % 2 == 0
            && rowsPipeline(rowCount) != nil
    }

    func encodeRows(commandBuffer: MTLCommandBuffer,
                    weights: MTLBuffer, weightsOffset: Int,
                    scales: MTLBuffer, scalesOffset: Int,
                    biases: MTLBuffer, biasesOffset: Int,
                    x: MTLBuffer, xOffset: Int = 0, xStride: Int,
                    y: MTLBuffer, yOffset: Int = 0, yStride: Int,
                    m: UInt32, n: UInt32, rowCount: Int) -> Bool {
        guard canEncodeRows(n: n, weightsOffset: weightsOffset, rowCount: rowCount),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return false }
        let ok = encodeRows(into: encoder,
                            weights: weights, weightsOffset: weightsOffset,
                            scales: scales, scalesOffset: scalesOffset,
                            biases: biases, biasesOffset: biasesOffset,
                            x: x, xOffset: xOffset, xStride: xStride,
                            y: y, yOffset: yOffset, yStride: yStride,
                            m: m, n: n, rowCount: rowCount)
        encoder.endEncoding()
        return ok
    }

    @discardableResult
    func encodeRows(into encoder: MTLComputeCommandEncoder,
                    weights: MTLBuffer, weightsOffset: Int,
                    scales: MTLBuffer, scalesOffset: Int,
                    biases: MTLBuffer, biasesOffset: Int,
                    x: MTLBuffer, xOffset: Int = 0, xStride: Int,
                    y: MTLBuffer, yOffset: Int = 0, yStride: Int,
                    m: UInt32, n: UInt32, rowCount: Int) -> Bool {
        let aligned4 = Self.isAligned4(weights, offset: weightsOffset)
        guard canEncodeRows(n: n, weightsOffset: weightsOffset, rowCount: rowCount),
              let pipeline = rowsPipeline(rowCount, aligned4: aligned4) else { return false }
        // Each SIMD group of the pair kernel computes two output rows.
        var outputsPerSIMD = Self.outputsPerSIMD(m: Int(m), rowCount: rowCount)
        if outputsPerSIMD > 1, let wide = wideRowsPipeline(rowCount, outputs: outputsPerSIMD, aligned4: aligned4) {
            encoder.setComputePipelineState(wide)
        } else {
            outputsPerSIMD = 1
            encoder.setComputePipelineState(pipeline)
        }
        let outputsPerGroup = Self.rowsPerThreadgroup * outputsPerSIMD
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(scales, offset: scalesOffset, index: 1)
        encoder.setBuffer(biases, offset: biasesOffset, index: 2)
        encoder.setBuffer(x, offset: xOffset, index: 3)
        encoder.setBuffer(y, offset: yOffset, index: 4)
        var values = (m, n, UInt32(xStride), UInt32(yStride))
        encoder.setBytes(&values.0, length: 4, index: 5)
        encoder.setBytes(&values.1, length: 4, index: 6)
        encoder.setBytes(&values.2, length: 4, index: 7)
        encoder.setBytes(&values.3, length: 4, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(m) + outputsPerGroup - 1) / outputsPerGroup,
                    height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
        return true
    }

    static let wideRowsMinimumOutputs = 512

    /// Output rows per SIMD group for a verification block: 1, 2
    /// (`dequant_int4_gemv_rows_pair`) or 4 (`dequant_int4_gemv_rows_x4`).
    static func outputsPerSIMD(m: Int, rowCount: Int) -> Int {
        // Two rows are cheap enough that the one-output kernel's extra
        // threadgroups win (E2B, 16 GB M2).
        guard rowCount >= 3 else { return 1 }
        // Measured on a 16 GB M2: four outputs win up to five token rows; at
        // six or more the four-output kernel runs out of registers.
        // A narrow matrix needs its one-output threadgroups to fill the GPU.
        guard m >= Self.wideRowsMinimumOutputs else { return 1 }
        return rowCount <= 5 ? 4 : 2
    }

    private func wideRowsPipeline(_ rowCount: Int, outputs: Int, aligned4: Bool = false) -> MTLComputePipelineState? {
        let key = rowCount * 8 + outputs
        rowsLock.lock()
        defer { rowsLock.unlock() }
        if aligned4, let pipeline = wideRowsAligned4Pipelines[key] { return pipeline }
        if !aligned4, let pipeline = wideRowsPipelines[key] { return pipeline }
        let fn: String
        if Self.fastDecodeEnabled && rowCount <= 4 {
            fn = outputs == 4 ? "dequant_int4_gemv_rows_x4_r4" : "dequant_int4_gemv_rows_pair_r4"
        } else {
            fn = outputs == 4 ? "dequant_int4_gemv_rows_x4" : "dequant_int4_gemv_rows_pair"
        }
        let extra = aligned4 ? [Self.aligned4Constant] : []
        guard let pipeline = try? context.pipeline(
            fn,
            constants: groupConstants + [
                MetalFunctionConstant(index: 28, value: .uint32(UInt32(rowCount)))] + extra,
            maxTotalThreadsPerThreadgroup: 256) else { return nil }
        if aligned4 { wideRowsAligned4Pipelines[key] = pipeline }
        else { wideRowsPipelines[key] = pipeline }
        return pipeline
    }

    private func rowsPipeline(_ rowCount: Int, aligned4: Bool = false) -> MTLComputePipelineState? {
        rowsLock.lock()
        defer { rowsLock.unlock() }
        if aligned4, let pipeline = rowsAligned4Pipelines[rowCount] { return pipeline }
        if !aligned4, let pipeline = rowsPipelines[rowCount] { return pipeline }
        let fn = (Self.fastDecodeEnabled && rowCount <= 4)
            ? "dequant_int4_gemv_rows_r4"
            : "dequant_int4_gemv_rows"
        let extra = aligned4 ? [Self.aligned4Constant] : []
        guard let pipeline = try? context.pipeline(
            fn,
            constants: groupConstants + [
                MetalFunctionConstant(index: 28, value: .uint32(UInt32(rowCount)))] + extra,
            maxTotalThreadsPerThreadgroup: 256) else { return nil }
        if aligned4 { rowsAligned4Pipelines[rowCount] = pipeline }
        else { rowsPipelines[rowCount] = pipeline }
        return pipeline
    }

    /// Fused gate + up + SiLU*up over `rowCount` (2...8) speculative verify rows.
    func encodeGateUpSiluRows(commandBuffer: MTLCommandBuffer,
                              gate: Matrix, up: Matrix,
                              x: MTLBuffer, xOffset: Int = 0, xStride: Int,
                              act: MTLBuffer, actOffset: Int = 0, yStride: Int,
                              m: UInt32, n: UInt32, rowCount: Int) -> Bool {
        let aligned4 = Self.isAligned4(gate.weights, offset: gate.weightsOffset)
            && Self.isAligned4(up.weights, offset: up.weightsOffset)
        guard Self.fastDecodeEnabled,
              (2...Self.maximumSharedRows).contains(rowCount),
              n % UInt32(groupSize) == 0,
              gate.weightsOffset % 2 == 0, up.weightsOffset % 2 == 0,
              let pipeline = gateUpSiluRowsPipeline(rowCount, aligned4: aligned4),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return false }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(gate.weights, offset: gate.weightsOffset, index: 0)
        encoder.setBuffer(gate.scales, offset: gate.scalesOffset, index: 1)
        encoder.setBuffer(gate.biases, offset: gate.biasesOffset, index: 2)
        encoder.setBuffer(up.weights, offset: up.weightsOffset, index: 3)
        encoder.setBuffer(up.scales, offset: up.scalesOffset, index: 4)
        encoder.setBuffer(up.biases, offset: up.biasesOffset, index: 5)
        encoder.setBuffer(x, offset: xOffset, index: 6)
        encoder.setBuffer(act, offset: actOffset, index: 7)
        var values = (m, n, UInt32(xStride), UInt32(yStride))
        encoder.setBytes(&values.0, length: 4, index: 8)
        encoder.setBytes(&values.1, length: 4, index: 9)
        encoder.setBytes(&values.2, length: 4, index: 10)
        encoder.setBytes(&values.3, length: 4, index: 11)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(m) + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup,
                    height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
        encoder.endEncoding()
        return true
    }

    private func gateUpSiluRowsPipeline(_ rowCount: Int, aligned4: Bool) -> MTLComputePipelineState? {
        rowsLock.lock()
        defer { rowsLock.unlock() }
        if aligned4, let pipeline = gateUpSiluRowsAligned4Pipelines[rowCount] { return pipeline }
        if !aligned4, let pipeline = gateUpSiluRowsPipelines[rowCount] { return pipeline }
        let fn = rowCount <= 4 ? "shared_int4_gate_up_silu_rows_r4" : "shared_int4_gate_up_silu_rows_r8"
        let extra = aligned4 ? [Self.aligned4Constant] : []
        guard let pipeline = try? context.pipeline(
            fn,
            constants: groupConstants + [
                MetalFunctionConstant(index: 28, value: .uint32(UInt32(rowCount)))] + extra,
            maxTotalThreadsPerThreadgroup: 256) else { return nil }
        if aligned4 { gateUpSiluRowsAligned4Pipelines[rowCount] = pipeline }
        else { gateUpSiluRowsPipelines[rowCount] = pipeline }
        return pipeline
    }
}
