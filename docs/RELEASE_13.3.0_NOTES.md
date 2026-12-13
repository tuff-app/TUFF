# TUFF 13.3.0

## Faster prefill and decoding

- Prefill is faster on Qwen 4 and Gemma 4. A tiled FP32 prefill router replaces uncoalesced per-row router scans, large chunks use whole-layer sequential expert read-ahead, batched MPP projections split small tails past 32- and 64-row boundaries and use a 16x32 tile for narrow widths, hyper-connection and n-gram prefill kernels are batched and vectorized, mapped-expert prefill pipelines tile reads with compute and chains layer tails when dense layers are resident, and Qwen 4 overlaps its shared expert with routed expert fetches by default.
- Decoding and Faster replies verification use 32-bit aligned INT4 weight loads when a tensor's GPU address is 4-byte aligned, wider 2-row and 4-row INT4 GEMV kernels (including 2-row fused QKV and GDN input projections and the LM head), a coalesced Dk=128 GDN decode kernel, a barrier-free MoE down-projection reduction, fused shared-expert gate/up/SiLU and gate/up/GELU kernels, fused hyper-connection inject+norm, and lower-register verification kernels with earlier next-layer read-ahead.
- Output matches 13.2.0 byte for byte on the measured prompts with the same seed, verify matches decode bit for bit across all layers of Qwen 4 35B-A3B, Gemma 4 26B-A4B, Gemma 4 E4B and Bonsai 2 2B, and each of the listed prefill, decode and verification optimizations can be turned off with its environment switch when running the inference engine directly.
- Measured on my 16 GB M2 MacBook Air against 13.2.0 (alternating runs, greedy, identical text; remaining wall time on 16 GB is mostly SSD expert reads):
  - Qwen 4 35B-A3B long prompt (1,093 tokens): 7.68 s to 6.11 s (+26% on the unthrottled pair, +36% across alternating runs; GPU wait dropped 1.8x from 6.86 s to 3.82 s). Short prompt (47 tokens): +12% to +40%.
  - Qwen 4 35B-A3B plain decode (48 tokens): 8.14 to 9.53 tokens/s (+17%). Faster replies (64 tokens, greedy): 5.59 to 5.86 tokens/s (+5%, with +40% faster prefill).
  - Gemma 4 26B-A4B long prompt (1,109 tokens): 5.84 s to 4.69 s (+25% on the unthrottled pair). Short prompt (36 tokens): 2.75 s to 2.25 s (+22%). Plain decode (48 tokens): 13.65 to 13.99 tokens/s (+2.5%).

## Bug fixes

- Fixed streaming before web searches and tool calls. The last token emitted before a tool call or a return to thinking now flushes in order instead of stalling until the search finishes, and the chat shows a running tool indicator as soon as a local or remote model starts writing a tool call rather than pausing until execution begins.
- Fixed automatic memory step-down after paging. When a smaller plan fits without dropping resident dense layers, Auto prefers keeping at least 16 expert slots and stepping through intermediate chunk sizes instead of jumping straight to 8 slots and turning off chunked prefill.

## Smaller app bundle

- `TUFFRepack` now shares the main `TUFF` executable alongside `TUFFCLI` and `TUFFServer`, the host app builds with `-Osize` and dead-code stripping (inference engines keep `-O`), and the bundled Sparkle framework drops its unused x86_64 slice.
- The packaged `TUFF.app` bundle shrinks from 24.3 MiB to 17.6 MiB (27% smaller).

## Compatibility

All six inference engines are 13.3.0. TUFF downloads the ones your installed models need when it opens. Models, chats and settings are preserved. The app is ad-hoc signed and not notarized.
