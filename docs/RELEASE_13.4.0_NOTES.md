# TUFF 13.4.0

## Faster startup and model loading

- Tokenizer loading is roughly 2x faster on a 16 GB M2 MacBook Air: Qwen 4 35B-A3B drops from 507 ms to 246 ms (-52%), cutting total warm engine load from 874 ms to 632 ms (-28%). Gemma 4 26B-A4B drops from 697 ms to 374 ms (-46%), cutting warm engine load from 875 ms to 546 ms (-38%). This comes from parallel yyjson parsing, removing per-token NSString bridging, and building BPE merge and vocabulary tables in parallel (`TUFF_FAST_TOKENIZER_LOAD=off` restores the old path).
- The app now streams real load phases (tokenizer, verifying weights, preparing runner, mapping image tower) from the inference helper instead of staying stuck on "Preparing inference engine" for the whole load. Older helpers and older clients remain compatible.
- Engine verification now skips re-hashing unchanged engine binaries on repeat launches (`TUFF_VERIFIED_FILE_MEMO=off` restores full hashing every launch) while still checking ownership, permissions, sizes, and unexpected files on every acquire.
- Helper startup now polls the socket with exponential backoff (1 ms to 10 ms) and waits up to 60 ms after `launchctl bootstrap` before running `launchctl kickstart`.

## Qwen 4 prefill and decode

All GPU changes are bit-exact against 13.3.0 with the same seed and include engine-process off switches:

- Independent batched MPP prefill projections (GDN `qkv`/`z`/`a`/`b`, full-attention `q`/`k`/`v`, and shared-expert `gate`/`up`) now run concurrently in one Metal compute encoder (`TUFF_PREFILL_CONCURRENT_PROJ=off`). On Qwen 4 35B-A3B, shared-expert prefill GPU time is 12-24% faster.
- Greedy INT4 LM head decoding now computes 4 vocabulary rows per SIMD group (`TUFF_LM_HEAD_R4=off`), speeding up LM head GPU time by ~2.5% clock-normalized on Qwen 4's 248k vocabulary.
- GDN decode now fuses `conv + qk_norm` and `delta_step + gated_norm` for `Dk = 128` (`TUFF_GDN_DECODE_FUSED=off`), eliminating 60 compute encoders and barriers per decode token on Qwen 4.

## Window closing

- Closing the main TUFF window with the red close button now quits the app even when the About panel, Sparkle, or hidden SwiftUI windows are still around. The Background API server runs in its own process and stays running.

## Compatibility

All six inference engines are published at 13.4.0 and download automatically when you load a model. Models, chats, and settings are preserved. The app is ad-hoc signed and not notarized.
