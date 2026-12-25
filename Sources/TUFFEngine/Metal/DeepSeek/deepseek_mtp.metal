// ============================================================================
// deepseek_mtp — what DeepSeek V4.1's drafter needs beyond deepseek.metal.
// ============================================================================

// Keeps the mean of a layer's input streams for the drafter. A slot of the
// ring holds one position's `slot_width` values, one run per tapped layer.
kernel void ds_mtp_tap(
    device const float* stream [[buffer(0)]],
    device float* ring [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant uint& streams [[buffer(3)]],
    constant uint& slot_width [[buffer(4)]],
    constant uint& first [[buffer(5)]],
    constant uint& capacity [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
    device const float* s = stream + size_t(gid.y) * streams * width + gid.x;
    float total = 0.0f;
    for (uint j = 0u; j < streams; ++j) total += s[size_t(j) * width];
    ring[size_t((first + gid.y) % capacity) * slot_width + gid.x] = total / float(streams);
}
