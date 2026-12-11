import Foundation
import Metal

public final class VisionAttention {
    public enum Variant: String, Sendable {
        case native72Q16
        case native64
        case mppTensorOps72
    }

    public static let headDimension = 72
    public static let paddedHeadDimension = 80
    private let pipeline: MTLComputePipelineState
    private let paddedQ: MTLBuffer?
    private let paddedK: MTLBuffer?
    private let paddedV: MTLBuffer?
    /// Query rows per threadgroup in the native kernels.
    private let queryTile: Int
    private let scoreScale: Float
    public let variant: Variant

    /// True for the MPP tensor-ops kernel: the projections write the padded
    /// head-major layout directly and attention writes unpadded row-major
    /// output, so no pad or unpad dispatch runs.
    public var usesFusedPaddedLayout: Bool { variant == .mppTensorOps72 }

    /// Destination buffers for the QKV projections under the fused layout.
    public var fusedQ: MTLBuffer? { paddedQ }
    public var fusedK: MTLBuffer? { paddedK }
    public var fusedV: MTLBuffer? { paddedV }

    public var additionalScratchBytes: Int {
        [paddedQ, paddedK, paddedV]
            .compactMap(\.self)
            .reduce(0) { $0 + $1.length }
    }

    /// Zeroes the padded lanes the projections never write. Called once per image;
    /// nothing writes lanes 72 to 79 afterwards, so they stay zero across layers.
    public func encodeClearPadding(commandBuffer: MTLCommandBuffer) {
        guard usesFusedPaddedLayout,
              let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        for buffer in [paddedQ, paddedK, paddedV].compactMap(\.self) {
            blit.fill(buffer: buffer, range: 0..<buffer.length, value: 0)
        }
        blit.endEncoding()
    }

    /// `usesTensorOps` selects the MPP kernel for 72-lane heads. The runtime
    /// passes it only on tensor-ops Macs, for the Gemma tower, whose register
    /// GEMM writes the padded head-major store that kernel reads. 64-lane heads
    /// always run the native 64 kernel.
    public init(context: MetalContext,
                usesTensorOps: Bool = false,
                scoreScale: Float = 1,
                headDimension: Int = VisionAttention.headDimension) throws {
        precondition(scoreScale.isFinite && scoreScale > 0)
        self.scoreScale = scoreScale
        if headDimension == 64 {
            variant = .native64
            queryTile = 8
            pipeline = try context.pipeline("vision_attention_online_64")
            paddedQ = nil
            paddedK = nil
            paddedV = nil
        } else if usesTensorOps {
            variant = .mppTensorOps72
            queryTile = 16
            let library = try MetalContext.privateLibrary(
                device: context.device, module: "tensorops",
                includeVisionTensorOps: true)
            guard let function = library.makeFunction(
                name: "mpp_vision_attention_bf16") else {
                throw MetalError.missingFunction("mpp_vision_attention_bf16")
            }
            pipeline = try context.device.makeComputePipelineState(function: function)
            // The fused layout is addressed by padded GEMM rows, not patch rows.
            let paddedBytes = Self.paddedRowCount(VisionConfig().maximumPatches)
                * 16 * Self.paddedHeadDimension * MemoryLayout<UInt16>.stride
            paddedQ = try Self.makePrivateBuffer(device: context.device, bytes: paddedBytes)
            paddedK = try Self.makePrivateBuffer(device: context.device, bytes: paddedBytes)
            paddedV = try Self.makePrivateBuffer(device: context.device, bytes: paddedBytes)
        } else {
            variant = .native72Q16
            queryTile = 16
            pipeline = try context.pipeline("vision_attention_online_72_q16")
            paddedQ = nil
            paddedK = nil
            paddedV = nil
        }
    }

    package static func paddedRowCount(_ rows: Int) -> Int {
        ((rows + 63) / 64) * 64
    }

    /// Under the fused layout Q/K/V are head-major with an 80-lane stride and
    /// `inputRowStride` rows per head; otherwise they are row-major and the
    /// stride is ignored.
    public func encode(commandBuffer: MTLCommandBuffer,
                       q: MTLBuffer, k: MTLBuffer, v: MTLBuffer,
                       output: MTLBuffer,
                       sequenceLength: Int, numHeads: Int = 16,
                       inputRowStride: Int = 0) {
        precondition(sequenceLength > 0 && numHeads > 0)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(q, offset: 0, index: 0)
        encoder.setBuffer(k, offset: 0, index: 1)
        encoder.setBuffer(v, offset: 0, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        var length = UInt32(sequenceLength)
        var heads = UInt32(numHeads)
        encoder.setBytes(&length, length: MemoryLayout<UInt32>.size, index: 4)
        encoder.setBytes(&heads, length: MemoryLayout<UInt32>.size, index: 5)
        if usesFusedPaddedLayout {
            precondition(
                inputRowStride >= sequenceLength,
                "the fused layout reads head-major padded Q/K/V and needs their row stride")
            var layout = VisionAttentionLayout(
                inputRowStride: UInt32(inputRowStride),
                scoreScale: scoreScale)
            encoder.setBytes(&layout,
                             length: MemoryLayout<VisionAttentionLayout>.stride,
                             index: 6)
        } else {
            var scale = scoreScale
            encoder.setBytes(&scale, length: MemoryLayout<Float>.size, index: 6)
        }
        encoder.dispatchThreadgroups(
            MTLSize(width: (sequenceLength + queryTile - 1) / queryTile,
                    height: numHeads, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private static func makePrivateBuffer(device: MTLDevice, bytes: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
            throw MetalError.noDevice
        }
        return buffer
    }
}

/// Mirrors `VisionAttentionLayout` in tensorops.metal.
private struct VisionAttentionLayout {
    var inputRowStride: UInt32
    var scoreScale: Float
}
