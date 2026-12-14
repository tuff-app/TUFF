import Testing
import Foundation
import Metal
@testable import TUFFEngine
import TUFFValidationSupport

/// `rmsnorm_residual_add_bf16w` must reproduce the separate norm, add, scale
/// and norm kernels it replaces bit for bit, in every mode dense Gemma 4
/// decode uses, at the hidden sizes the real models have.
@Suite(.serialized) struct RMSNormResidualAddTests {
    private static let eps: Float = 1e-6

    private enum Mode: CaseIterable {
        case normAddNorm          // post-attention norm, add, pre-FFN norm
        case normAdd              // post-FFN norm and add (PLE models)
        case normAddScaleNorm     // post-FFN norm, add, layer scale, next norm
        case normAddScale         // the same on the last layer
        case normAddWithScaleNorm // post-PLE norm, scaled add, next norm
        case normAddWithScale     // the same on the last layer
        case addNorm              // plain add and norm, no branch norm

        var firstNorm: Bool { self != .addNorm }
        var secondNorm: Bool {
            switch self {
            case .normAddNorm, .normAddScaleNorm, .normAddWithScaleNorm, .addNorm: return true
            default: return false
            }
        }
        var scale: RMSNorm.ResidualScale {
            switch self {
            case .normAddScaleNorm, .normAddScale: return .afterAdd(0.4375)
            case .normAddWithScaleNorm, .normAddWithScale: return .withAdd(0.8203125)
            default: return .none
            }
        }
    }

    private static func halfBuffer(_ device: MTLDevice, _ values: [Float16]) throws -> MTLBuffer {
        try #require(device.makeBuffer(bytes: values, length: values.count * 2,
                                       options: .storageModeShared))
    }

    private static func bits(_ buffer: MTLBuffer, count: Int) -> [UInt16] {
        Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: UInt16.self),
                                  count: count))
    }

    private static func check(d: Int, mode: Mode, seed: UInt64) throws {
        var rng = SeedTree(seed).key("rmsnorm-residual-add-d\(d)")
        // Residual values span the range real activations reach, so the
        // FP16 rounds of the add land on many exponents.
        let x = (0..<d).map { _ in Float16(rng.uniform(-3, 3)) }
        let residual = (0..<d).map { i in Float16(rng.uniform(-40, 40) * (i % 7 == 0 ? 8 : 1)) }
        let w1 = (0..<d).map { _ in Quantization.bf16Bits(rng.uniform(0.2, 2.5)) }
        let w2 = (0..<d).map { _ in Quantization.bf16Bits(rng.uniform(0.2, 2.5)) }

        let context = try MetalContext()
        let rms = try RMSNorm(context: context)
        let elementwise = try Elementwise(context: context)
        let device = context.device
        let xBuf = try halfBuffer(device, x)
        let w1Buf = try #require(device.makeBuffer(bytes: w1, length: d * 2, options: .storageModeShared))
        let w2Buf = try #require(device.makeBuffer(bytes: w2, length: d * 2, options: .storageModeShared))
        let hiddenRef = try halfBuffer(device, residual)
        let hiddenFused = try halfBuffer(device, residual)
        let deltaRef = try halfBuffer(device, x)
        let outRef = try halfBuffer(device, [Float16](repeating: 0, count: d))
        let outFused = try halfBuffer(device, [Float16](repeating: 0, count: d))

        // The chain the fused kernel replaces.
        let reference = try #require(context.queue.makeCommandBuffer())
        if mode.firstNorm {
            rms.encodeBF16W(commandBuffer: reference, x: xBuf, weight: w1Buf, out: deltaRef,
                            d: UInt32(d), eps: eps)
        }
        switch mode.scale {
        case .none:
            elementwise.encodeResidualAdd(commandBuffer: reference, hidden: hiddenRef,
                                          delta: deltaRef, count: d)
        case .afterAdd(let s):
            elementwise.encodeResidualAdd(commandBuffer: reference, hidden: hiddenRef,
                                          delta: deltaRef, count: d)
            elementwise.encodeScale(commandBuffer: reference, values: hiddenRef, count: d, scale: s)
        case .withAdd(let s):
            elementwise.encodeResidualAddScale(commandBuffer: reference, hidden: hiddenRef,
                                               delta: deltaRef, count: d, scale: s)
        }
        if mode.secondNorm {
            rms.encodeBF16W(commandBuffer: reference, x: hiddenRef, weight: w2Buf, out: outRef,
                            d: UInt32(d), eps: eps)
        }
        reference.commit()
        reference.waitUntilCompleted()

        let fused = try #require(context.queue.makeCommandBuffer())
        let ran = rms.encodeResidualAddFused(
            commandBuffer: fused, x: xBuf,
            firstNorm: mode.firstNorm ? (w1Buf, 0) : nil,
            hidden: hiddenFused, scale: mode.scale,
            secondNorm: mode.secondNorm ? (w2Buf, 0) : nil,
            out: mode.secondNorm ? outFused : nil,
            d: UInt32(d), eps: eps)
        fused.commit()
        fused.waitUntilCompleted()
        #expect(ran)
        #expect(rms.residualAddFusedDispatches == 1)

        let hiddenMatches = memcmp(hiddenRef.contents(), hiddenFused.contents(), d * 2) == 0
        #expect(hiddenMatches, "hidden differs: D=\(d) mode=\(mode)")
        if mode.secondNorm {
            let outMatches = memcmp(outRef.contents(), outFused.contents(), d * 2) == 0
            #expect(outMatches, "normed output differs: D=\(d) mode=\(mode)")
        }
        // The add must have changed the residual, or the check proves little.
        #expect(bits(hiddenFused, count: d) != residual.map(\.bitPattern))
    }

    /// The hidden sizes of Gemma 4 E2B, E4B, 26B and 12B, and the toy's.
    @Test(arguments: [64, 1536, 2560, 2816, 3840])
    func matchesSeparateKernelsBitForBit(d: Int) throws {
        for (index, mode) in Mode.allCases.enumerated() {
            try Self.check(d: d, mode: mode, seed: 0x5EED_0000 + UInt64(d * 16 + index))
        }
    }

    @Test func offSwitchEncodesNothing() throws {
        let context = try MetalContext()
        let rms = try RMSNorm(context: context)
        rms.residualAddFusedEnabled = false
        let buffer = try #require(context.device.makeBuffer(length: 128, options: .storageModeShared))
        let cb = try #require(context.queue.makeCommandBuffer())
        let ran = rms.encodeResidualAddFused(commandBuffer: cb, x: buffer, firstNorm: nil,
                                             hidden: buffer, secondNorm: nil, out: nil,
                                             d: 64, eps: Self.eps)
        #expect(!ran)
        #expect(rms.residualAddFusedDispatches == 0)
    }
}
