import Foundation
import TUFFValidationSupport
@testable import TUFFEngine

/// Stand-in weights for the toy models.
///
/// A tensor filled with one byte gives every row the same values, so every
/// token has the same embedding and every logit is equal. A test that then
/// compares "the chosen token" between two paths is comparing a tie, and
/// passes whatever the paths did. These fills give every row and every
/// tensor different values, centred on zero, and are the same on every run.
enum ToyWeightFill {
    /// Fills one affine-quantized tensor in place: packed codes, then one
    /// scale and one bias per group.
    ///
    /// `elements` is rows times columns. It tells 4-bit codes (two per byte)
    /// from 8-bit ones, so both end up in about the same value range.
    static func fillAffine(base: UnsafeMutableRawPointer, name: String,
                           weightOffset: Int, weightBytes: Int,
                           scaleOffset: Int, scaleBytes: Int,
                           biasOffset: Int, biasBytes: Int,
                           elements: Int) {
        var rng = SplitMix64(seed: seed(for: name))
        let codes = base.advanced(by: weightOffset).assumingMemoryBound(to: UInt8.self)
        var index = 0
        while index + 8 <= weightBytes {
            var word = rng.next()
            memcpy(codes.advanced(by: index), &word, 8)
            index += 8
        }
        while index < weightBytes {
            codes[index] = UInt8(truncatingIfNeeded: rng.next())
            index += 1
        }
        // weight = code * scale + bias. Codes run 0...15 or 0...255; the
        // bias puts the middle code at zero and the span at about +-0.15.
        let maximumCode: Float = weightBytes * 2 <= elements ? 15 : 255
        let groups = scaleBytes / MemoryLayout<UInt16>.stride
        guard groups > 0 else { return }
        let scales = base.advanced(by: scaleOffset).assumingMemoryBound(to: UInt16.self)
        let biases: UnsafeMutablePointer<UInt16>? = biasBytes > 0
            ? base.advanced(by: biasOffset).assumingMemoryBound(to: UInt16.self) : nil
        for group in 0..<groups {
            // Groups differ a little, so a kernel that read the wrong group's
            // scale or bias gives a different answer.
            let unit = Float(rng.next() >> 40) / Float(1 << 24)
            let span: Float = 0.24 + 0.12 * unit
            let scale = span / maximumCode
            scales[group] = Quantization.bf16Bits(scale)
            biases?[group] = Quantization.bf16Bits(-span / 2)
        }
    }

    /// FNV-1a over the tensor name, so a tensor keeps its values when others
    /// are added or reordered.
    private static func seed(for name: String) -> UInt64 {
        var hash: UInt64 = 0xCBF2_9CE4_8422_2325
        for byte in name.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01B3
        }
        return hash
    }
}
