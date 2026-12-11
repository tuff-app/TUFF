import Foundation
import Darwin
import Metal

/// Which attention variant a layer runs. Gemma 4 interleaves 25 sliding-window
/// layers with 5 full-attention layers (the latter carry the K=V shared-tensor
/// quirk). Qwen 3.6 interleaves 30 gated-DeltaNet linear-attention layers with
/// 10 full-attention layers; linear layers keep a fixed-size recurrent state
/// (owned by `GDNStateManager`) instead of per-token K/V rows. Sourced from
/// `ArchConfig.fullAttentionLayerMask` (0 = swa, 1 = full, 2 = linear).
public enum LayerKind: Sendable, Equatable { case swa, full, linear }

package typealias KVCacheMemoryPlan = TUFFRuntimeDescriptions.KVCacheMemoryPlan

/// A read view the attention kernels bind. `offset` stays 0; ring-enabled SWA
/// layers expose the physical start slot for diagnostics while kernels map
/// logical positions with the supplied ring capacity.
public struct KVView: @unchecked Sendable {
    public let buffer: MTLBuffer
    /// Byte offset of logical position 0. Always 0 under linear storage.
    public let offset: Int
    /// Bytes per token (numKVHeads * headDim * sizeof(FP16)).
    public let stride: Int
    /// Number of valid positions written so far (== `position`). Attention reads
    /// `[0, validTokenCount]` (inclusive of the just-written token).
    public let validTokenCount: Int
    /// Ring start slot. 0 under linear storage; the hook for the wrap-aware path.
    public let startSlot: Int
}

/// Per-layer FP16 K/V storage for the decode loop.
///
/// One K buffer and one V buffer per layer. Full-attention storage can start
/// small and grow geometrically through `ensureCapacity`; callers must ensure
/// capacity before encoding writes. The default reserves the full window.
/// FP16 ring storage caps SWA layers to their physical capacity.
///
/// Gemma 4 full-attention layers carry the `attention_k_eq_v` quirk: K and V
/// share the `k_proj` weight, so a single 4-bit dequant + GEMV produces the
/// raw projection. But after that the K-slot runs `k_norm` (per-head, with
/// scale) + RoPE while the V-slot runs `v_norm` (per-head, no scale) and
/// skips RoPE — they diverge before entering attention. So the cache buffers
/// must be separate; aliasing them would smash the V values with K's normed,
/// rotated bytes (gemma4-block.md §2.2). We always allocate K and V slots,
/// independent of `attentionKEqV`.
///
/// The K/V projection GEMV writes straight into the slot returned by
/// `kSlot`/`vSlot` (no separate `kv_write` kernel); the runner then norms +
/// optionally RoPE's each slot in place. `advance()` bumps the cursor once
/// both are written.
///
/// Storage is bounded by per-layer physical capacity. `reset()` returns
/// physical pages to the OS via `MADV_DONTNEED` so a
/// finished generation does not keep its KV resident into the next turn.
public final class KVCacheManager {
    /// Full-attention rows the runners allocate at first. Allocating the
    /// whole window up front pinned up to 2.7 GB for Gemma 4 26B at 128K
    /// before a chat needed it, memory that streamed experts then missed in
    /// the file cache (about 20% slower decode on a 16 GB Mac). Storage
    /// doubles as a conversation grows, up to the configured window.
    public static let initialFullAttentionCapacity = 2_048

    public let config: ArchConfig
    public let maxContext: Int
    public let fp16RingEnabled: Bool

    private var kBuffers: [MTLBuffer]
    private var vBuffers: [MTLBuffer]
    private let strides:  [Int]         // bytes per token, per layer
    private let kinds:    [LayerKind]
    private var capacityTokens: [Int]
    private let growsFullAttention: Bool

    public private(set) var position: Int = 0

    public init(device: MTLDevice,
                config: ArchConfig,
                maxContext: Int,
                fp16RingEnabled: Bool = false,
                slidingWindow: Int? = nil,
                maxPrefillChunkTokens: Int = 128,
                fp16RingCapacityOverride: Int? = nil,
                initialFullAttentionCapacityTokens: Int? = nil) throws {
        precondition(maxContext > 0, "maxContext must be positive")
        precondition(maxPrefillChunkTokens > 0, "maxPrefillChunkTokens must be positive")
        self.config = config
        self.maxContext = maxContext
        self.growsFullAttention = initialFullAttentionCapacityTokens != nil
        precondition(initialFullAttentionCapacityTokens.map { $0 > 0 } ?? true)
        let ringEnabled = fp16RingEnabled
        self.fp16RingEnabled = ringEnabled

        let memoryPlan = KVCacheMemoryPlan(
            config: config,
            maxContext: maxContext,
            fp16RingEnabled: ringEnabled,
            slidingWindow: slidingWindow,
            maxPrefillChunkTokens: maxPrefillChunkTokens,
            fp16RingCapacityOverride: fp16RingCapacityOverride)

        var ks: [MTLBuffer] = []
        var vs: [MTLBuffer] = []
        var st: [Int] = []
        var kd: [LayerKind] = []
        var caps: [Int] = []
        ks.reserveCapacity(config.numLayers)
        vs.reserveCapacity(config.numLayers)
        st.reserveCapacity(config.numLayers)
        kd.reserveCapacity(config.numLayers)
        caps.reserveCapacity(config.numLayers)

        // Linear-attention layers keep no per-token K/V rows; they share one
        // page-sized placeholder so the parallel arrays stay non-optional.
        var linearPlaceholder: MTLBuffer? = nil

        for layer in 0..<config.numLayers {
            let maskValue = config.fullAttentionLayerMask[layer]
            if maskValue == 2 {
                let placeholder: MTLBuffer
                if let existing = linearPlaceholder {
                    placeholder = existing
                } else {
                    guard let made = device.makeBuffer(length: Int(getpagesize()),
                                                       options: .storageModeShared) else {
                        throw ModelError.residentBufferWrapFailed
                    }
                    made.label = "kv.linear-placeholder"
                    linearPlaceholder = made
                    placeholder = made
                }
                ks.append(placeholder)
                vs.append(placeholder)
                st.append(0)
                kd.append(.linear)
                caps.append(0)
                continue
            }
            let isFull = maskValue != 0
            let stride = memoryPlan.strides[layer]
            let capacity = isFull
                ? min(memoryPlan.capacities[layer], initialFullAttentionCapacityTokens ?? maxContext)
                : memoryPlan.capacities[layer]
            let length = capacity * stride

            guard let kBuf = device.makeBuffer(length: length, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            kBuf.label = "kv.K.layer\(layer)"
            ks.append(kBuf)

            guard let vBuf = device.makeBuffer(length: length, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            vBuf.label = "kv.V.layer\(layer)"
            vs.append(vBuf)

            st.append(stride)
            kd.append(isFull ? .full : .swa)
            caps.append(capacity)
        }

        self.kBuffers = ks
        self.vBuffers = vs
        self.strides  = st
        self.kinds    = kd
        self.capacityTokens = caps
    }

    /// Grow full-attention storage before encoding a new range. Queue ordering
    /// preserves pending writes, and old buffers remain alive through the copy.
    /// Growth is geometric; a large configured window does not require full-sized
    /// buffers for a short conversation's Metal submissions.
    public func ensureCapacity(through tokenCount: Int, on queue: MTLCommandQueue) throws {
        validateValidTokenCount(tokenCount)
        guard growsFullAttention else { return }
        let layers = (0..<config.numLayers).filter {
            kinds[$0] == .full && capacityTokens[$0] < tokenCount
        }
        guard !layers.isEmpty else { return }
        guard let cb = queue.makeCommandBuffer(),
              let blit = cb.makeBlitCommandEncoder() else { throw MetalError.noQueue }
        var replacements: [(layer: Int, capacity: Int, k: MTLBuffer, v: MTLBuffer)] = []
        for layer in layers {
            var capacity = capacityTokens[layer]
            while capacity < tokenCount { capacity = min(maxContext, capacity * 2) }
            let bytes = capacity * strides[layer]
            guard let k = queue.device.makeBuffer(length: bytes, options: .storageModeShared),
                  let v = queue.device.makeBuffer(length: bytes, options: .storageModeShared) else {
                blit.endEncoding()
                throw ModelError.residentBufferWrapFailed
            }
            k.label = kBuffers[layer].label
            v.label = vBuffers[layer].label
            for (old, new) in [(kBuffers[layer], k), (vBuffers[layer], v)] {
                blit.copy(from: old, sourceOffset: 0, to: new, destinationOffset: 0,
                          size: old.length)
            }
            replacements.append((layer, capacity, k, v))
        }
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        try checkCommandBufferError(cb)
        for replacement in replacements {
            kBuffers[replacement.layer] = replacement.k
            vBuffers[replacement.layer] = replacement.v
            capacityTokens[replacement.layer] = replacement.capacity
        }
    }

    public func layerKind(_ layer: Int) -> LayerKind { kinds[layer] }

    /// Bytes per token for `layer` (K and V share the same stride).
    public func stride(layer: Int) -> Int { strides[layer] }

    /// Physical token capacity for `layer`. Ring-enabled SWA layers can be
    /// smaller than `maxContext`; full layers and ring-off storage stay linear.
    public func capacity(layer: Int) -> Int { capacityTokens[layer] }

    /// Whether `layer` keeps its rows in a ring that later tokens overwrite.
    public func isRingLayer(_ layer: Int) -> Bool {
        fp16RingEnabled && kinds[layer] == .swa
    }

    public func ringCapacity(layer: Int) -> Int {
        guard fp16RingEnabled, kinds[layer] == .swa else { return 0 }
        return capacityTokens[layer]
    }

    /// Write target for this layer's K projection at `position`.
    public func kSlot(layer: Int, position: Int) -> (buffer: MTLBuffer, offset: Int) {
        precondition(kinds[layer] != .linear, "linear layers have no KV slots")
        validateRange(start: position, count: 1)
        return (kBuffers[layer], physicalSlot(layer: layer, position: position) * strides[layer])
    }

    /// Write target for this layer's V projection at `position`. Always
    /// distinct from `kSlot` — full layers no longer alias K and V (Gemma 4
    /// applies different per-head norms + RoPE to K vs V; gemma4-block.md §2.2).
    public func vSlot(layer: Int, position: Int) -> (buffer: MTLBuffer, offset: Int) {
        precondition(kinds[layer] != .linear, "linear layers have no KV slots")
        validateRange(start: position, count: 1)
        return (vBuffers[layer], physicalSlot(layer: layer, position: position) * strides[layer])
    }

    public func kRange(layer: Int, start: Int, count: Int) -> (buffer: MTLBuffer, offset: Int, stride: Int) {
        validateRange(start: start, count: count)
        validateContiguousPhysicalRange(layer: layer, start: start, count: count)
        if kinds[layer] == .full {
            precondition(start + count <= capacityTokens[layer], "grow full KV before writing")
        }
        return (kBuffers[layer], physicalSlot(layer: layer, position: start) * strides[layer], strides[layer])
    }

    public func vRange(layer: Int, start: Int, count: Int) -> (buffer: MTLBuffer, offset: Int, stride: Int) {
        validateRange(start: start, count: count)
        validateContiguousPhysicalRange(layer: layer, start: start, count: count)
        if kinds[layer] == .full {
            precondition(start + count <= capacityTokens[layer], "grow full KV before writing")
        }
        return (vBuffers[layer], physicalSlot(layer: layer, position: start) * strides[layer], strides[layer])
    }

    public func keyView(layer: Int) -> KVView {
        keyView(layer: layer, validTokenCount: position)
    }

    public func keyView(layer: Int, validTokenCount: Int) -> KVView {
        validateValidTokenCount(validTokenCount)
        return KVView(buffer: kBuffers[layer], offset: 0, stride: strides[layer],
                      validTokenCount: validTokenCount, startSlot: ringStartSlot(layer: layer,
                                                                                 validTokenCount: validTokenCount))
    }

    func keyBuffer(layer: Int, validTokenCount: Int) -> MTLBuffer {
        keyView(layer: layer, validTokenCount: validTokenCount).buffer
    }

    func valueBuffer(layer: Int, validTokenCount: Int) -> MTLBuffer {
        valueView(layer: layer, validTokenCount: validTokenCount).buffer
    }

    public func valueView(layer: Int, validTokenCount: Int) -> KVView {
        validateValidTokenCount(validTokenCount)
        return KVView(buffer: vBuffers[layer], offset: 0, stride: strides[layer],
                      validTokenCount: validTokenCount, startSlot: ringStartSlot(layer: layer,
                                                                                 validTokenCount: validTokenCount))
    }

    /// Advance the position cursor once the current token's K/V are written
    /// across all layers.
    public func advance() { advance(by: 1) }

    public func advance(by count: Int) {
        precondition(count >= 0, "advance count must be non-negative")
        precondition(position + count <= maxContext, "advance would exceed maxContext")
        position += count
    }

    /// Rewind only the logical cursor after a bounded speculative write. The
    /// physical K/V tail is intentionally left in place: attention is bounded
    /// by `position`, and the next committed write overwrites that tail. This
    /// keeps rollback O(1) and preserves ring-buffer geometry.
    public func rewind(to target: Int) {
        precondition(target >= 0 && target <= position,
                     "KV rewind target must be within the current logical range")
        position = target
    }

    /// Drop all cached positions and return physical pages to the OS.
    ///
    /// No buffer zeroing — the attention kernels read only `[0, validTokenCount]`,
    /// and `validTokenCount` is now 0. `MADV_DONTNEED` on the page-aligned span
    /// releases resident memory between turns; pages fault back in on next write.
    public func reset() {
        position = 0
        let pageSize = Int(getpagesize())
        var advised = Set<ObjectIdentifier>()
        for layer in 0..<config.numLayers {
            advise(kBuffers[layer], pageSize: pageSize, seen: &advised)
            advise(vBuffers[layer], pageSize: pageSize, seen: &advised)
        }
    }

    /// Adds the rows a sequence of `position` tokens has written to a
    /// snapshot. A ring layer holds at most its capacity, in physical order,
    /// so its rows are copied as they lie; restore puts them back in the same
    /// slots. `skipLayer` excludes layers that read another layer's KV and
    /// never write their own.
    func addSnapshotRanges(to builder: inout RunnerStateSnapshotBuilder,
                           position: Int, skipLayer: (Int) -> Bool = { _ in false }) {
        precondition(position >= 0 && position <= maxContext)
        for layer in 0..<config.numLayers where kinds[layer] != .linear && !skipLayer(layer) {
            let rows = kinds[layer] == .swa && fp16RingEnabled
                ? min(position, capacityTokens[layer])
                : position
            precondition(rows <= capacityTokens[layer], "KV rows exceed layer capacity")
            let bytes = rows * strides[layer]
            builder.add("kv.K.\(layer)", kBuffers[layer], length: bytes)
            builder.add("kv.V.\(layer)", vBuffers[layer], length: bytes)
        }
    }

    /// Bytes `addSnapshotRanges` would copy, without building anything.
    func snapshotBytes(position: Int, skipLayer: (Int) -> Bool = { _ in false }) -> Int {
        var total = 0
        for layer in 0..<config.numLayers where kinds[layer] != .linear && !skipLayer(layer) {
            let rows = kinds[layer] == .swa && fp16RingEnabled
                ? min(position, capacityTokens[layer])
                : position
            total += 2 * RunnerStateSnapshotBuilder.aligned(rows * strides[layer])
        }
        return total
    }

    /// Sets the cursor to a restored sequence's length. The rows must already
    /// be in place; storage for `position` must exist (see `ensureCapacity`).
    func restorePosition(_ target: Int) {
        validateValidTokenCount(target)
        position = target
    }

    private func validateRange(start: Int, count: Int) {
        precondition(count >= 0, "count must be non-negative")
        precondition(start >= 0, "start must be non-negative")
        precondition(start + count <= maxContext,
                     "range \(start)..<\(start + count) exceeds maxContext \(maxContext)")
    }

    private func validateValidTokenCount(_ count: Int) {
        precondition(count >= 0, "validTokenCount must be non-negative")
        precondition(count <= maxContext,
                     "validTokenCount \(count) exceeds maxContext \(maxContext)")
    }

    private func physicalSlot(layer: Int, position: Int) -> Int {
        precondition(capacityTokens[layer] > 0, "layer has no KV storage")
        if kinds[layer] == .full {
            precondition(position < capacityTokens[layer], "grow full KV before writing")
            return position
        }
        return position % capacityTokens[layer]
    }

    private func ringStartSlot(layer: Int, validTokenCount: Int) -> Int {
        guard fp16RingEnabled, kinds[layer] == .swa else { return 0 }
        let capacity = capacityTokens[layer]
        guard validTokenCount > capacity else { return 0 }
        return validTokenCount % capacity
    }

    private func validateContiguousPhysicalRange(layer: Int, start: Int, count: Int) {
        guard count > 0, fp16RingEnabled, kinds[layer] == .swa else { return }
        let capacity = capacityTokens[layer]
        let physicalStart = start % capacity
        precondition(physicalStart + count <= capacity,
                     "range \(start)..<\(start + count) wraps FP16 KV ring capacity \(capacity)")
    }

    private func advise(_ buffer: MTLBuffer, pageSize: Int, seen: inout Set<ObjectIdentifier>) {
        let id = ObjectIdentifier(buffer)
        if seen.contains(id) { return }
        seen.insert(id)
        // MTLBuffer allocations are page-aligned; round the length down to a
        // whole number of pages so we never hand madvise a partial tail page.
        let len = (buffer.length / pageSize) * pageSize
        if len > 0 {
            _ = posix_madvise(buffer.contents(), len, POSIX_MADV_DONTNEED)
        }
    }
}
