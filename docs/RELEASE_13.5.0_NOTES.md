# TUFF 13.5.0

## Faster prefill and decode for Qwen 4 and Gemma 4

All GPU optimizations are bit-exact against 13.4.0 (0 differing bits across all layers and logits in `VerifyExactnessTests` on Qwen 4 35B-A3B and Gemma 4 E2B, E4B, 12B QAT, and 26B-A4B) and include engine-process off switches:

### Prefill (Qwen 4 and Gemma 4)
- Projections and chunk tails of 8 rows or fewer now use a register-dequantizing `simdgroup_matrix` tile (`_m8t`), verified at load time against the reference tile (`TUFF_PREFILL_MPP_FAST=off`).
- On a 16 GB M2 MacBook Air, this speeds up routed-expert prefill GPU time by **+24% to +27%** on Qwen 4 35B-A3B (1.40x to 1.54x at the kernel level) and **+15%** on Gemma 4 26B-A4B (1.45x to 1.46x at the kernel level), and speeds up small-row dense MLP tails by **1.34x to 2.18x** across Gemma 4 E2B, E4B, and 12B QAT.

### Decode (Gemma 4 E2B, E4B, 12B QAT, and Qwen 4)
- **Gemma 4 12B QAT decode is 25% faster** (181 ms to 128 ms median per token in paired runs) from three dense/INT8 optimizations:
  - One shared Metal compute encoder per decode command buffer on dense models (`TUFF_DECODE_SHARED_ENCODER=off`).
  - Fused residual-add + RMSNorm in dense Gemma 4 decode (`TUFF_RMSNORM_ADD_FUSED=off`), preserving exact intermediate FP16 rounding.
  - 16-bit (`u16`) vectorized loads in INT8 GEMV (`TUFF_INT8_GEMV_U16=off`), lifting INT8 `gate_up` bandwidth from 65 to 87 GB/s on M2.
- **Gemma 4 E2B and E4B decode** also benefit from lowering the INT4 two-row-per-SIMD (`r2`) threshold from 2048 to 1536 rows (`TUFF_INT4_R2_MIN_ROWS=2048`), giving +1.2% to +3.0% faster decode at 1k+ context.
- **Decode attention** now reuses specialized split-KV combine pipelines (`TUFF_ATTENTION_SPECIALIZE_COMBINE=0`) and aligned `half4` KV loads (`TUFF_ATTENTION_VECTOR_LOADS=0`), cutting decode attention kernel latency at 512 visible keys by **27%** on Gemma 4 E2B/E4B sliding layers, **19% to 20%** on E2B/E4B full layers, **11%** on Gemma 4 12B QAT, and **13% to 20%** on Qwen 4 35B-A3B.

## Compatibility

All six inference engines are published at 13.5.0 and download automatically when you load a model. Models, chats, and settings are preserved. The app is ad-hoc signed and not notarized.
