import Metal

/// The image tower's BF16 GEMM. Tensor-ops Macs (Apple8 on macOS 26 or later)
/// run the register GEMM; every other Apple Silicon GPU (M1, or macOS 15) runs
/// the portable simdgroup-matrix GEMM. Both implement the fused GeGLU epilogue
/// and the padded head-major store.
public final class VisionLinearBF16 {
    /// Head-major padded store for the QKV projections. `rowStride` is the
    /// per-head row count of the destination; lanes in `[headDim, paddedHeadDim)`
    /// are left untouched and must already be zero.
    public struct PaddedHeadStore: Sendable, Equatable {
        public let rowStride: Int
        public let headDim: Int
        public let paddedHeadDim: Int

        public init(rowStride: Int, headDim: Int, paddedHeadDim: Int) {
            self.rowStride = rowStride
            self.headDim = headDim
            self.paddedHeadDim = paddedHeadDim
        }
    }

    private let pipeline: MTLComputePipelineState
    private let gegluPipeline: MTLComputePipelineState
    private let portable: Bool

    /// Whether this Mac has the tensor ops the default vision kernels use:
    /// an Apple8 (M2) GPU or newer, on macOS 26 or later.
    public static func supportsTensorOps(_ device: MTLDevice) -> Bool {
        device.supportsFamily(.apple8)
            && ProcessInfo.processInfo.operatingSystemVersion.majorVersion >= 26
    }

    /// `portable` defaults to the device's capability; tests pass `true` to
    /// check the portable kernel on a tensor-ops Mac.
    public init(context: MetalContext, portable: Bool? = nil) throws {
        let portable = portable ?? !Self.supportsTensorOps(context.device)
        self.portable = portable
        if portable {
            pipeline = try context.pipeline("vision_portable_gemm")
            gegluPipeline = try context.pipeline("vision_portable_gemm_geglu")
            return
        }
        let library = try MetalContext.privateLibrary(
            device: context.device, module: "vision_register_gemm")
        guard let function = library.makeFunction(name: "tff_vision_register_gemm"),
              let geglu = library.makeFunction(
                name: "tff_vision_register_gemm_geglu") else {
            throw MetalError.missingFunction("tff_vision_register_gemm")
        }
        pipeline = try context.device.makeComputePipelineState(function: function)
        gegluPipeline = try context.device.makeComputePipelineState(function: geglu)
    }

    public func encode(commandBuffer: MTLCommandBuffer,
                       input: MTLBuffer, inputOffset: Int = 0,
                       weights: MTLBuffer, weightsOffset: Int = 0,
                       output: MTLBuffer, outputOffset: Int = 0,
                       m: Int, n: Int, k: Int,
                       paddedHeadStore: PaddedHeadStore? = nil,
                       fusesGeGLU: Bool = false) {
        precondition(m > 0 && n > 0 && k > 0)
        precondition(!(fusesGeGLU && paddedHeadStore != nil))
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setBuffer(input, offset: inputOffset, index: 0)
        encoder.setBuffer(weights, offset: weightsOffset, index: 1)
        encoder.setBuffer(output, offset: outputOffset, index: 2)
        var rows = UInt32(m), columns = UInt32(n), inner = UInt32(k)
        encoder.setBytes(&rows, length: 4, index: 3)
        encoder.setBytes(&columns, length: 4, index: 4)
        encoder.setBytes(&inner, length: 4, index: 5)
        var store = VisionGEMMPaddedStore(
            rowStride: UInt32(paddedHeadStore?.rowStride ?? 0),
            headDim: UInt32(paddedHeadStore?.headDim ?? 0),
            paddedHeadDim: UInt32(paddedHeadStore?.paddedHeadDim ?? 0))
        encoder.setBytes(&store,
                         length: MemoryLayout<VisionGEMMPaddedStore>.stride,
                         index: 6)
        encoder.setComputePipelineState(fusesGeGLU ? gegluPipeline : pipeline)
        if portable {
            encoder.dispatchThreadgroups(
                MTLSize(width: (n + 63) / 64, height: (m + 31) / 32, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            encoder.dispatchThreadgroups(
                MTLSize(width: (n + 127) / 128, height: (m + 63) / 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        encoder.endEncoding()
    }
}

private struct VisionGEMMPaddedStore {
    var rowStride: UInt32
    var headDim: UInt32
    var paddedHeadDim: UInt32
}
