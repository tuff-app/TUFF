import Foundation

extension WriterCore {
    /// Eight codes are `from` bytes in and `to` bytes out. Both are
    /// little-endian with code i at bit i times the width, which is how MLX
    /// packs every width. Groups are rewritten last to first, so the wider
    /// output never lands on codes that are still to be read.
    private static func widenCodesInPlace(_ buffer: UnsafeMutableRawPointer, byteCount: Int,
                                          from: Int, to: Int) -> Int {
        let raw = buffer.assumingMemoryBound(to: UInt8.self)
        let groups = byteCount / from
        let mask = (UInt64(1) << UInt64(from)) - 1
        for group in stride(from: groups - 1, through: 0, by: -1) {
            var packed: UInt64 = 0
            for byte in 0..<from { packed |= UInt64(raw[group * from + byte]) << UInt64(8 * byte) }
            var widened: UInt64 = 0
            for code in 0..<8 {
                widened |= ((packed >> UInt64(code * from)) & mask) << UInt64(code * to)
            }
            for byte in 0..<to {
                raw[group * to + byte] = UInt8(truncatingIfNeeded: widened >> UInt64(8 * byte))
            }
        }
        return groups * to
    }

    /// 32 BF16 values in; 32 E4M3 codes or their one E8M0 exponent out. The
    /// exponent is the smallest whose range (448 times it) holds the group,
    /// which is how the publisher chose it.
    private static func encodeMXFP8InPlace(_ buffer: UnsafeMutableRawPointer, byteCount: Int,
                                           scales: Bool) throws -> Int {
        let input = buffer.assumingMemoryBound(to: UInt16.self)
        let output = buffer.assumingMemoryBound(to: UInt8.self)
        func inexact() -> RepackError {
            .configurationInvalid(detail: "a BF16 matrix is not exactly MXFP8, so it cannot be stored as it")
        }
        var values = [Float](repeating: 0, count: 32)
        for group in 0..<(byteCount / 64) {
            var largest: Float = 0
            for i in 0..<32 {
                values[i] = Float(bitPattern: UInt32(UInt16(littleEndian: input[group * 32 + i])) << 16)
                guard values[i].isFinite else { throw inexact() }
                largest = max(largest, abs(values[i]))
            }
            var exponent = 0
            if largest > 0 {
                exponent = Int(largest.exponent) - 8
                while largest > Float(sign: .plus, exponent: exponent, significand: 448) { exponent += 1 }
            }
            guard (-127...127).contains(exponent) else { throw inexact() }
            if scales {
                output[group] = UInt8(exponent + 127)
                continue
            }
            for i in 0..<32 {
                let magnitude = Double(abs(values[i])) * Double(sign: .plus, exponent: -exponent, significand: 1)
                var code: UInt8 = values[i].sign == .minus ? 0x80 : 0
                if magnitude > 0 {
                    // Steps of 1/8 of the leading power of two, or 2^-9 below 2^-6.
                    let power = max(Int(magnitude.exponent), -6)
                    let steps = magnitude * Double(sign: .plus, exponent: 3 - power, significand: 1)
                    guard steps == steps.rounded(), steps < 16 else { throw inexact() }
                    let whole = Int(steps)
                    let bits = whole < 8 ? whole : ((power + 7) << 3) | (whole - 8)
                    guard bits < 0x7F else { throw inexact() }
                    code |= UInt8(bits)
                }
                output[group * 32 + i] = code
            }
        }
        return byteCount / 64 * (scales ? 1 : 32)
    }

    /// Input and output share one bounded tile. Every transform but widening
    /// writes no more bytes than it reads, and quantization loads a complete
    /// group before overwriting any of that group's source values. A caller
    /// that widens reads less, so the output fits
    /// (`RangeCopyTransform.maximumSourceBytes`).
    static func convertInPlace(_ buffer: UnsafeMutableRawPointer, byteCount: Int,
                               transform: RangeCopyTransform) throws -> Int {
        guard byteCount > 0, UInt64(byteCount).isMultiple(of: transform.sourceAlignment) else {
            throw RepackError.configurationInvalid(detail: "conversion tile is not group aligned")
        }
        if transform == .identity { return byteCount }
        if case .widenCodes(let from, let to) = transform {
            guard from >= 1, from < to, to <= 8 else {
                throw RepackError.configurationInvalid(detail: "cannot widen \(from)-bit codes to \(to)-bit")
            }
            return widenCodesInPlace(buffer, byteCount: byteCount, from: from, to: to)
        }
        if transform == .fp32ToBF16 { return convertFP32ToBF16InPlace(buffer, byteCount: byteCount) }
        if transform == .bf16MXFP8Weights || transform == .bf16MXFP8Scales {
            return try encodeMXFP8InPlace(buffer, byteCount: byteCount,
                                          scales: transform == .bf16MXFP8Scales)
        }
        let input = buffer.assumingMemoryBound(to: UInt16.self)
        func bf16(_ value: Float) throws -> UInt16 {
            guard value.isFinite else { throw RepackError.configurationInvalid(detail: "nonfinite quantization input") }
            let bits = value.bitPattern
            return UInt16(truncatingIfNeeded: (bits &+ 0x7fff &+ ((bits >> 16) & 1)) >> 16).littleEndian
        }
        if transform == .q4LowNibblesToQ8 || transform == .q4HighNibblesToQ8 {
            // MLX packs code i of a word at bits 4i, little-endian, so the low
            // four codes are the first two bytes and the high four the last two.
            let raw = buffer.assumingMemoryBound(to: UInt8.self)
            let first = transform == .q4LowNibblesToQ8 ? 0 : 2
            for word in stride(from: 0, to: byteCount, by: 4) {
                let a = raw[word + first], b = raw[word + first + 1]
                raw[word] = a & 0x0f
                raw[word + 1] = a >> 4
                raw[word + 2] = b & 0x0f
                raw[word + 3] = b >> 4
            }
            return byteCount
        }
        if [.fp16ToBF16, .fp16SymmetricBias, .bf16NormPlusOne, .bf16NormMinusOne].contains(transform) {
            for index in 0..<(byteCount / 2) {
                let bits = UInt16(littleEndian: input[index])
                let value: Float
                if transform == .bf16NormPlusOne { value = Float(bitPattern: UInt32(bits) << 16) + 1 }
                else if transform == .bf16NormMinusOne { value = Float(bitPattern: UInt32(bits) << 16) - 1 }
                else { value = Float(Float16(bitPattern: bits)) * (transform == .fp16SymmetricBias ? -8 : 1) }
                input[index] = try bf16(value)
            }
            return byteCount
        }
        let group = Int(transform.sourceAlignment / 2)
        let fourBit = group == 32
        let levels: Float = fourBit ? 15 : 255
        let outputWeights = transform == .bf16Q4Weights || transform == .bf16Q8Weights
        let outputScales = transform == .bf16Q4Scales || transform == .bf16Q8Scales
        let raw = buffer.assumingMemoryBound(to: UInt8.self)
        var values = [Float](repeating: 0, count: group)
        var output = 0
        for start in stride(from: 0, to: byteCount / 2, by: group) {
            var low = Float.infinity, high = -Float.infinity
            for index in 0..<group {
                let value = Float(bitPattern: UInt32(UInt16(littleEndian: input[start + index])) << 16)
                guard value.isFinite else { throw RepackError.configurationInvalid(detail: "nonfinite resident matrix") }
                values[index] = value
                low = min(low, value); high = max(high, value)
            }
            let scale = (high - low) / levels
            // Quantize against the actual BF16 affine parameters the engine
            // receives, so rounding metadata cannot invalidate the code range.
            let scaleBits = try bf16(scale), biasBits = try bf16(low)
            let storedScale = Float(bitPattern: UInt32(UInt16(littleEndian: scaleBits)) << 16)
            let storedBias = Float(bitPattern: UInt32(UInt16(littleEndian: biasBits)) << 16)
            if outputWeights {
                func code(_ index: Int) -> UInt8 {
                    guard storedScale > 0 else { return 0 }
                    return UInt8(min(levels, max(0, ((values[index] - storedBias) / storedScale).rounded(.toNearestOrEven))))
                }
                if fourBit {
                    for index in stride(from: 0, to: group, by: 2) {
                        raw[output] = code(index) | (code(index + 1) << 4); output += 1
                    }
                } else {
                    for index in 0..<group { raw[output] = code(index); output += 1 }
                }
            } else {
                let bits = outputScales ? scaleBits : biasBits
                raw[output] = UInt8(truncatingIfNeeded: bits)
                raw[output + 1] = UInt8(truncatingIfNeeded: bits >> 8)
                output += 2
            }
        }
        return output
    }
}
