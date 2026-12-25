import Foundation
import Metal
import TUFFFormat

/// What a DeepSeek V4.1 sequence carries from one token to the next.
///
/// - Every layer: a ring of the last key/value rows, the window plus one
///   prefill block, so a row is still there for every query that can see it.
/// - Each layer that compresses: its pooled rows and their index keys, one per
///   `ratio` tokens and only ever appended, and a ring of the projections
///   being pooled.
/// - The tokens so far, for the Engram look-back.
///
/// Nothing that a later token still needs is ever overwritten by a block: a
/// ring slot is reused only once it is a whole block outside the window. So
/// going back by up to one block, whether after a cancelled prompt block or a
/// rejected draft, only means moving `position`.
final class DeepSeekSequenceState {
    /// One compressing layer's caches.
    struct Source {
        let layer: Int
        let ratio: Int
        /// Pooled key/value rows, FP16.
        fileprivate(set) var rows: MTLBuffer
        /// Index keys of the same rows, FP16.
        fileprivate(set) var keys: MTLBuffer
        /// The projections pooled into them and their weights, FP32 rings.
        /// Nil when `ratio` is 1 and nothing is pooled.
        let pooling: (values: MTLBuffer, scores: MTLBuffer)?
    }

    let headDim: Int
    let keyDim: Int
    let ringCapacity: Int
    let maxContext: Int
    let window: [MTLBuffer]
    private(set) var sources: [Source] = []
    private(set) var capacity: Int
    private(set) var position = 0
    private(set) var tokens: [Int32] = []
    private let device: MTLDevice

    static let initialCapacity = 2_048

    init(device: MTLDevice, config: ArchConfig, blockRows: Int, maxContext: Int) throws {
        let deepseek = config.deepseek
        self.device = device
        self.maxContext = maxContext
        headDim = config.headDim
        keyDim = deepseek.indexHeadDim
        ringCapacity = min(maxContext, config.slidingWindow + blockRows)
        capacity = min(maxContext, Self.initialCapacity)
        let rowBytes = headDim * MemoryLayout<Float16>.stride
        let (ring, rows) = (ringCapacity, capacity)
        window = try (0..<config.numLayers).map {
            try Self.allocate(device, ring * rowBytes, "window.\($0)")
        }
        for layer in deepseek.kvSourceLayers {
            let ratio = deepseek.compressRatios[layer]
            let ringBytes = ring * headDim * MemoryLayout<Float>.stride
            sources.append(Source(
                layer: layer, ratio: ratio,
                rows: try Self.allocate(device, rows / ratio * rowBytes, "pooled.\(layer)"),
                keys: try Self.allocate(device, rows / ratio * keyDim * MemoryLayout<Float16>.stride, "keys.\(layer)"),
                pooling: ratio == 1 ? nil : (
                    values: try Self.allocate(device, ringBytes, "pooling.values.\(layer)"),
                    scores: try Self.allocate(device, ringBytes, "pooling.scores.\(layer)"))))
        }
    }

    private static func allocate(_ device: MTLDevice, _ length: Int, _ label: String) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: max(16, length), options: .storageModeShared) else {
            throw ModelError.residentBufferWrapFailed
        }
        buffer.label = "deepseek." + label
        memset(buffer.contents(), 0, buffer.length)
        return buffer
    }

    func reset() {
        position = 0
        tokens.removeAll(keepingCapacity: true)
    }

    func advance(_ block: [Int32]) {
        tokens.append(contentsOf: block)
        position += block.count
    }

    /// Returns to an earlier position, at most one block back.
    func rewind(to earlier: Int) {
        precondition(earlier >= 0 && earlier <= position)
        position = earlier
        tokens.removeLast(tokens.count - earlier)
    }

    /// Grows the pooled caches to cover `end` tokens. Call only with no GPU
    /// work pending.
    func ensureCapacity(through end: Int, queue: MTLCommandQueue) throws {
        guard end <= maxContext else {
            throw PrefillError.chunkedUnsupported("DeepSeek position \(end) exceeds maxContext \(maxContext)")
        }
        guard end > capacity else { return }
        var grown = capacity
        while grown < end { grown = min(maxContext, grown * 2) }
        guard let commandBuffer = queue.makeCommandBuffer(),
              let blit = commandBuffer.makeBlitCommandEncoder() else { throw MetalError.noQueue }
        var replacements = sources
        do {
            for index in sources.indices {
                let source = sources[index]
                let used = position / source.ratio
                for (path, width) in [(\Source.rows, headDim), (\Source.keys, keyDim)] {
                    let bytes = width * MemoryLayout<Float16>.stride
                    let target = try Self.allocate(device, grown / source.ratio * bytes,
                                                   source[keyPath: path].label ?? "pooled")
                    if used > 0 {
                        blit.copy(from: source[keyPath: path], sourceOffset: 0, to: target,
                                  destinationOffset: 0, size: used * bytes)
                    }
                    replacements[index][keyPath: path] = target
                }
            }
        } catch {
            blit.endEncoding()
            throw error
        }
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        try checkCommandBufferError(commandBuffer)
        sources = replacements
        capacity = grown
    }

    // MARK: Snapshots

    /// The ranges a sequence at `position` has written. With `ringsOnly`, only
    /// what later tokens overwrite in place.
    func addSnapshotRanges(to builder: inout RunnerStateSnapshotBuilder, position: Int, ringsOnly: Bool = false) {
        let ringRows = min(position, ringCapacity)
        for (layer, buffer) in window.enumerated() {
            builder.add("window.\(layer)", buffer, length: ringRows * headDim * MemoryLayout<Float16>.stride)
        }
        for source in sources {
            if let pooling = source.pooling {
                let bytes = ringRows * headDim * MemoryLayout<Float>.stride
                builder.add("pooling.values.\(source.layer)", pooling.values, length: bytes)
                builder.add("pooling.scores.\(source.layer)", pooling.scores, length: bytes)
            }
            if !ringsOnly {
                let rows = position / source.ratio
                builder.add("pooled.\(source.layer)", source.rows, length: rows * headDim * MemoryLayout<Float16>.stride)
                builder.add("keys.\(source.layer)", source.keys, length: rows * keyDim * MemoryLayout<Float16>.stride)
            }
        }
    }

    func snapshotBytes(ringsOnly: Bool = false) -> Int {
        var builder = RunnerStateSnapshotBuilder()
        addSnapshotRanges(to: &builder, position: position, ringsOnly: ringsOnly)
        return builder.byteCount
    }

    /// `lookBack` is the last tokens before `position`; earlier ones are never read.
    func restored(position: Int, lookBack: [Int32]) {
        self.position = position
        tokens = Array(repeating: 0, count: max(0, position - lookBack.count)) + lookBack
    }
}
