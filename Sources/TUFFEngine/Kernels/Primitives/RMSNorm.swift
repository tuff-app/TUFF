import Foundation
import Metal

/// Swift wrapper for the RMSNorm kernel family.
///
///   inv  = 1 / sqrt(mean(x[i]^2) + eps)
///   y[i] = x[i] * inv * weight[i]            // BF16 weight
///   y[i] = x[i] * inv                        // .noScale
///
/// One row per dispatch — callers needing per-head dispatch (q/k_norm) loop
/// across heads and offset both `x` and `out`. Single-row is the shape we hit
/// at decode: a token at a time, 61 norm dispatches per token before fusion.
final class RMSNorm {

    private let psoBF16: MTLComputePipelineState
    private let psoNoScale: MTLComputePipelineState
    private let psoBF16PerHead: MTLComputePipelineState
    private let psoNoScalePerHead: MTLComputePipelineState
    private let psoBF16D2816: MTLComputePipelineState
    private let psoNoScaleD2816: MTLComputePipelineState
    private let psoBF16PerHead256: MTLComputePipelineState
    private let psoBF16PerHead512: MTLComputePipelineState
    private let psoNoScalePerHead256: MTLComputePipelineState
    private let psoNoScalePerHead512: MTLComputePipelineState
    private let psoFloatBF16: MTLComputePipelineState
    private let psoFloatBF16Block: MTLComputePipelineState
    private let psoBF16GroupedCentered: MTLComputePipelineState
    private let psoBF16PerHeadCentered: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.psoBF16     = try context.pipeline("rmsnorm_bf16w")
        self.psoNoScale  = try context.pipeline("rmsnorm_no_scale")
        self.psoBF16PerHead    = try context.pipeline("rmsnorm_bf16w_perhead")
        self.psoNoScalePerHead = try context.pipeline("rmsnorm_no_scale_perhead")
        self.psoBF16D2816 = try Self.specializedPipeline(context,
                                                         "rmsnorm_bf16w",
                                                         d: 2816)
        self.psoNoScaleD2816 = try Self.specializedPipeline(context,
                                                            "rmsnorm_no_scale",
                                                            d: 2816)
        self.psoBF16PerHead256 = try Self.specializedPipeline(context,
                                                              "rmsnorm_bf16w_perhead",
                                                              d: 256)
        self.psoBF16PerHead512 = try Self.specializedPipeline(context,
                                                              "rmsnorm_bf16w_perhead",
                                                              d: 512)
        self.psoNoScalePerHead256 = try Self.specializedPipeline(context,
                                                                 "rmsnorm_no_scale_perhead",
                                                                 d: 256)
        self.psoNoScalePerHead512 = try Self.specializedPipeline(context,
                                                                 "rmsnorm_no_scale_perhead",
                                                                 d: 512)
        self.psoFloatBF16 = try context.pipeline("rmsnorm_float_bf16w_half")
        self.psoFloatBF16Block = try context.pipeline(
            "rmsnorm_float_bf16w_half_block")
        self.psoBF16GroupedCentered = try context.pipeline(
            "rmsnorm_bf16w_grouped_centered")
        self.psoBF16PerHeadCentered = try context.pipeline(
            "rmsnorm_bf16w_perhead_centered")
        self.residualAddContext = context
    }

    /// `y = x * inv * (1 + weight)` over `groups` independently normalized
    /// spans of `d`, each reading its own slice of a `[groups * d]` weight.
    ///
    /// Qwen4-Exp stores its norm weights centered at zero, so the one has to
    /// be added at use. It is added in float rather than folded into the BF16
    /// weights during repack, because BF16 keeps far more of a stored 0.02
    /// than of a stored 1.02.
    ///
    /// Pass `groups: 1` for an ordinary single-row centered norm.
    func encodeBF16WGroupedCentered(commandBuffer: MTLCommandBuffer,
                                    x: MTLBuffer, xOffset: Int = 0,
                                    weight: MTLBuffer, weightOffset: Int = 0,
                                    out: MTLBuffer, outOffset: Int = 0,
                                    d: UInt32, groups: Int,
                                    eps: Float) {
        precondition(groups > 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoBF16GroupedCentered)
        enc.setBuffer(x,      offset: xOffset,      index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(out,    offset: outOffset,    index: 2)
        var dVar = d
        var epsVar = eps
        enc.setBytes(&dVar,   length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size,  index: 4)
        let w = min(Int(psoBF16GroupedCentered.maxTotalThreadsPerThreadgroup), 256)
        enc.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// `y = x * inv * (1 + weight)` per head, one `[headDim]` weight shared
    /// across heads. Qwen4-Exp's q_norm and k_norm, which unlike Qwen3.6's
    /// are centered at zero.
    func encodeBF16WPerHeadCentered(commandBuffer: MTLCommandBuffer,
                                    x: MTLBuffer, xOffset: Int = 0,
                                    weight: MTLBuffer, weightOffset: Int = 0,
                                    out: MTLBuffer, outOffset: Int = 0,
                                    headDim: UInt32, numHeads: Int,
                                    eps: Float) {
        precondition(numHeads > 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoBF16PerHeadCentered)
        enc.setBuffer(x,      offset: xOffset,      index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(out,    offset: outOffset,    index: 2)
        var hd = headDim
        var epsVar = eps
        enc.setBytes(&hd,     length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size,  index: 4)
        let w = min(Int(psoBF16PerHeadCentered.maxTotalThreadsPerThreadgroup), 256)
        enc.dispatchThreadgroups(
            MTLSize(width: numHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Encode the BF16-weight variant (Gemma 4 norms).
    func encodeBF16W(commandBuffer: MTLCommandBuffer,
                            x: MTLBuffer, xOffset: Int = 0,
                            weight: MTLBuffer, weightOffset: Int = 0,
                            out: MTLBuffer, outOffset: Int = 0,
                            d: UInt32,
                            eps: Float) {
        encodeWeighted(commandBuffer: commandBuffer,
                       pso: d == 2816 ? psoBF16D2816 : psoBF16,
                       x: x, xOffset: xOffset,
                       weight: weight, weightOffset: weightOffset,
                       out: out, outOffset: outOffset,
                       d: d, eps: eps)
    }

    /// Normalize an FP32 residual row with BF16 weights into FP16 projection
    /// input. GPT-OSS uses this to preserve 120B residual range without
    /// changing its FP16 attention, expert, or KV kernels.
    func encodeFloatBF16W(commandBuffer: MTLCommandBuffer,
                          x: MTLBuffer, xOffset: Int = 0,
                          weight: MTLBuffer, weightOffset: Int = 0,
                          out: MTLBuffer, outOffset: Int = 0,
                          d: UInt32,
                          eps: Float) {
        encodeWeighted(commandBuffer: commandBuffer,
                       pso: psoFloatBF16,
                       x: x, xOffset: xOffset,
                       weight: weight, weightOffset: weightOffset,
                       out: out, outOffset: outOffset,
                       d: d, eps: eps)
    }

    /// Normalize several FP32 residual rows with one bounded dispatch. The
    /// output remains FP16, matching `encodeFloatBF16W`; separate strides keep
    /// this usable with the persistent speculative scratch buffers.
    func encodeFloatBF16WRows(commandBuffer: MTLCommandBuffer,
                              x: MTLBuffer, xOffset: Int = 0,
                              xStrideElements: Int,
                              weight: MTLBuffer, weightOffset: Int = 0,
                              out: MTLBuffer, outOffset: Int = 0,
                              outStrideElements: Int,
                              rows: Int,
                              d: UInt32,
                              eps: Float) {
        precondition(rows > 0)
        precondition(xOffset >= 0 && outOffset >= 0)
        precondition(xStrideElements >= Int(d))
        precondition(outStrideElements >= Int(d))
        precondition(xOffset % MemoryLayout<Float>.alignment == 0)
        precondition(outOffset % MemoryLayout<Float16>.alignment == 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoFloatBF16Block)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(out, offset: outOffset, index: 2)
        var rowCount = UInt32(rows)
        var dimension = d
        var epsilon = eps
        var xStride = UInt32(xStrideElements)
        var outStride = UInt32(outStrideElements)
        enc.setBytes(&rowCount, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&dimension, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&epsilon, length: MemoryLayout<Float>.size, index: 5)
        enc.setBytes(&xStride, length: MemoryLayout<UInt32>.size, index: 6)
        enc.setBytes(&outStride, length: MemoryLayout<UInt32>.size, index: 7)
        let threads = min(Int(psoFloatBF16Block.maxTotalThreadsPerThreadgroup), 256)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads,
                                                               height: 1,
                                                               depth: 1))
        enc.endEncoding()
    }

    /// Encode the no-scale variant (v_norm, router internal norm).
    func encodeNoScale(commandBuffer: MTLCommandBuffer,
                              x: MTLBuffer, xOffset: Int = 0,
                              out: MTLBuffer, outOffset: Int = 0,
                              d: UInt32,
                              eps: Float) {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        let pso = d == 2816 ? psoNoScaleD2816 : psoNoScale
        enc.setComputePipelineState(pso)
        enc.setBuffer(x,   offset: xOffset,   index: 0)
        enc.setBuffer(out, offset: outOffset, index: 1)
        var dVar   = d
        var epsVar = eps
        enc.setBytes(&dVar,   length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size,  index: 3)
        dispatchOneRow(enc: enc, pso: pso)
        enc.endEncoding()
    }

    /// BF16-weight RMSNorm applied to `numHeads` contiguous heads of width
    /// `headDim` in one dispatch. `weight` is the shared
    /// [headDim] per-head gain. In-place safe (each head's threadgroup touches
    /// only its own region).
    func encodeBF16WPerHead(commandBuffer: MTLCommandBuffer,
                                   x: MTLBuffer, xOffset: Int = 0,
                                   weight: MTLBuffer, weightOffset: Int = 0,
                                   out: MTLBuffer, outOffset: Int = 0,
                                   headDim: UInt32, numHeads: Int,
                                   eps: Float) {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        let pso = perHeadPipeline(headDim: headDim,
                                  base: psoBF16PerHead,
                                  p256: psoBF16PerHead256,
                                  p512: psoBF16PerHead512)
        enc.setComputePipelineState(pso)
        enc.setBuffer(x,      offset: xOffset,      index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(out,    offset: outOffset,    index: 2)
        var hd = headDim
        var epsVar = eps
        enc.setBytes(&hd,     length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size,  index: 4)
        let w = min(Int(pso.maxTotalThreadsPerThreadgroup), 256)
        enc.dispatchThreadgroups(MTLSize(width: numHeads, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// No-scale RMSNorm over `numHeads` contiguous heads (v_norm), one dispatch.
    func encodeNoScalePerHead(commandBuffer: MTLCommandBuffer,
                                     x: MTLBuffer, xOffset: Int = 0,
                                     out: MTLBuffer, outOffset: Int = 0,
                                     headDim: UInt32, numHeads: Int,
                                     eps: Float) {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        let pso = perHeadPipeline(headDim: headDim,
                                  base: psoNoScalePerHead,
                                  p256: psoNoScalePerHead256,
                                  p512: psoNoScalePerHead512)
        enc.setComputePipelineState(pso)
        enc.setBuffer(x,   offset: xOffset,   index: 0)
        enc.setBuffer(out, offset: outOffset, index: 1)
        var hd = headDim
        var epsVar = eps
        enc.setBytes(&hd,     length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size,  index: 3)
        let w = min(Int(pso.maxTotalThreadsPerThreadgroup), 256)
        enc.dispatchThreadgroups(MTLSize(width: numHeads, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// How the fused residual add scales the updated residual.
    enum ResidualScale: Equatable {
        /// `hidden = half(hidden + d)`, as `residual_add_fp16`.
        case none
        /// `hidden = half(half(hidden + d) * s)`: `residual_add_fp16` then
        /// `scale_fp16`.
        case afterAdd(Float)
        /// `hidden = half((hidden + d) * s)`, as `residual_add_scale_fp16`.
        case withAdd(Float)
    }

    /// The fused residual-add norm (`encodeResidualAddFused`) took 4.4% off
    /// a Gemma 4 12B QAT token on an M2 and about 1% off E2B and E4B. `TUFF_RMSNORM_ADD_FUSED=off` keeps the separate norm,
    /// add and scale dispatches.
    static let residualAddFusedDefault: Bool =
        ProcessInfo.processInfo.environment["TUFF_RMSNORM_ADD_FUSED"]?.lowercased() != "off"
    /// Starts from `TUFF_RMSNORM_ADD_FUSED`; tests flip it per instance.
    var residualAddFusedEnabled = RMSNorm.residualAddFusedDefault
    /// Fused dispatches encoded so far, so tests can see the path ran.
    private(set) var residualAddFusedDispatches = 0

    private struct ResidualAddKey: Hashable {
        var firstNorm: Bool
        var secondNorm: Bool
        var scaleMode: UInt32
    }
    private var residualAddPipelines: [ResidualAddKey: MTLComputePipelineState] = [:]
    private let residualAddLock = NSLock()
    private var residualAddContext: MetalContext?

    private func residualAddPipeline(_ key: ResidualAddKey) -> MTLComputePipelineState? {
        residualAddLock.lock()
        defer { residualAddLock.unlock() }
        if let pipeline = residualAddPipelines[key] { return pipeline }
        guard let context = residualAddContext,
              let pipeline = try? context.pipeline(
                "rmsnorm_residual_add_bf16w",
                constants: [
                    MetalFunctionConstant(index: 36, value: .bool(key.firstNorm)),
                    MetalFunctionConstant(index: 37, value: .bool(key.secondNorm)),
                    MetalFunctionConstant(index: 38, value: .uint32(key.scaleMode)),
                ]),
              // Bit-identity with the separate kernels needs their exact
              // 256-thread group: the reductions walk elements by stride.
              pipeline.maxTotalThreadsPerThreadgroup >= 256,
              psoBF16.maxTotalThreadsPerThreadgroup >= 256 else { return nil }
        residualAddPipelines[key] = pipeline
        return pipeline
    }

    /// One dispatch for a branch norm, the residual add and, optionally,
    /// the next norm:
    ///
    ///     d      = firstNorm == nil ? x : half(rmsnorm(x) * firstNorm)
    ///     hidden = half(hidden + d)              (scaled as `scale` says)
    ///     out    = half(rmsnorm(hidden) * secondNorm)    if secondNorm
    ///
    /// Bit-identical to `encodeBF16W`, `Elementwise.encodeResidualAdd` (or
    /// its scaled forms) and `encodeBF16W` in sequence, except that `d` is
    /// never stored. Returns false, encoding nothing, when the fused kernel
    /// is switched off or unavailable; the caller then encodes the chain.
    @discardableResult
    func encodeResidualAddFused(commandBuffer: MTLCommandBuffer,
                                x: MTLBuffer,
                                firstNorm: (buffer: MTLBuffer, offset: Int)?,
                                hidden: MTLBuffer,
                                scale: ResidualScale = .none,
                                secondNorm: (buffer: MTLBuffer, offset: Int)?,
                                out: MTLBuffer?,
                                d: UInt32,
                                eps: Float) -> Bool {
        guard residualAddFusedEnabled else { return false }
        precondition((secondNorm == nil) == (out == nil))
        let scaleMode: UInt32
        var scaleValue: Float
        switch scale {
        case .none: scaleMode = 0; scaleValue = 1
        case .afterAdd(let s): scaleMode = 1; scaleValue = s
        case .withAdd(let s): scaleMode = 2; scaleValue = s
        }
        let key = ResidualAddKey(firstNorm: firstNorm != nil,
                                 secondNorm: secondNorm != nil,
                                 scaleMode: scaleMode)
        guard let pso = residualAddPipeline(key),
              let enc = commandBuffer.makeComputeCommandEncoder() else { return false }
        enc.setComputePipelineState(pso)
        // Unused slots still need a binding; `x` stands in.
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(firstNorm?.buffer ?? x, offset: firstNorm?.offset ?? 0, index: 1)
        enc.setBuffer(hidden, offset: 0, index: 2)
        enc.setBuffer(secondNorm?.buffer ?? x, offset: secondNorm?.offset ?? 0, index: 3)
        enc.setBuffer(out ?? x, offset: 0, index: 4)
        var dVar = d
        var epsVar = eps
        enc.setBytes(&dVar, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size, index: 6)
        enc.setBytes(&scaleValue, length: MemoryLayout<Float>.size, index: 7)
        // Keeps the FP16 rounds from being folded away; see the kernel.
        var zero: UInt32 = 0
        enc.setBytes(&zero, length: MemoryLayout<UInt32>.size, index: 8)
        let threads = MTLSize(width: 256, height: 1, depth: 1)
        enc.dispatchThreads(threads, threadsPerThreadgroup: threads)
        enc.endEncoding()
        residualAddFusedDispatches += 1
        return true
    }

    private func encodeWeighted(commandBuffer: MTLCommandBuffer,
                                pso: MTLComputePipelineState,
                                x: MTLBuffer, xOffset: Int,
                                weight: MTLBuffer, weightOffset: Int,
                                out: MTLBuffer, outOffset: Int,
                                d: UInt32,
                                eps: Float) {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pso)
        enc.setBuffer(x,      offset: xOffset,      index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(out,    offset: outOffset,    index: 2)
        var dVar   = d
        var epsVar = eps
        enc.setBytes(&dVar,   length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&epsVar, length: MemoryLayout<Float>.size,  index: 4)
        dispatchOneRow(enc: enc, pso: pso)
        enc.endEncoding()
    }

    private func dispatchOneRow(enc: MTLComputeCommandEncoder,
                                pso: MTLComputePipelineState) {
        // One threadgroup, 256 threads. 256 is a multiple of the 32-lane SIMD
        // width on Apple silicon — no trailing partial SIMD-group to special-case.
        let threadsPerGroup = min(Int(pso.maxTotalThreadsPerThreadgroup), 256)
        let gridSize = MTLSize(width: threadsPerGroup, height: 1, depth: 1)
        let tgSize   = MTLSize(width: threadsPerGroup, height: 1, depth: 1)
        enc.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
    }

    private static func specializedPipeline(_ context: MetalContext,
                                            _ name: String,
                                            d: UInt32) throws -> MTLComputePipelineState {
        try context.pipeline(
            name,
            constants: [
                MetalFunctionConstant(index: 30, value: .uint32(d)),
                MetalFunctionConstant(index: 31, value: .bool(true)),
            ])
    }

    private func perHeadPipeline(headDim: UInt32,
                                 base: MTLComputePipelineState,
                                 p256: MTLComputePipelineState,
                                 p512: MTLComputePipelineState) -> MTLComputePipelineState {
        switch headDim {
        case 256: return p256
        case 512: return p512
        default:  return base
        }
    }
}
