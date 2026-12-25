# TUFF 15.0.0

## DeepSeek V4.1 Flash

- TUFF can now run DeepSeek V4.1 Flash, a 552B mixture-of-experts model, on Macs with 16 GB of memory or more. It installs from the latest 4-bit `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-mtp` checkpoint and takes 422 GB of disk, so check your free space first. It is in the MoE section as DeepSeek V4.1 Flash Q4, and in the CLI and API as `deepseek-v4.1-flash` (or `deepseek`).
- Older or custom DeepSeek V4.1 Flash checkpoints in the same format (such as `DeepSeek-V4.1-Flash-1017-oQ4e-mtp`) can be repacked with `tuff-repack` and imported under Settings -> Advanced -> Custom checkpoints.
- On a 16 GB M2 MacBook Air, plain decoding writes about 0.70 to 0.72 tokens a second (1.38 to 1.49 s per token). A 14-token prompt takes about 10 to 11 seconds to read, a 223-token prompt takes about 48 seconds, and a 2,110-token prompt takes about 88 seconds (down from 166 to 178 seconds before lending the output head's memory and batching Engram reads), with near-zero swap growth (0 to 30 MB).
- The SSD sets the pace on small Macs. The 8.7 GB that every token needs stays in memory, and each token reads 4.5 GB of routed experts. On Macs with 24 GB or more, Auto scales the shared expert cache and reads up to 8,192 prompt rows in a single sweep.
- Faster replies is supported for DeepSeek V4.1 Flash. Prompt lookup works out of the box with no extra download and speeds up code edits by about 23% to 35% (up to 0.85 to 0.90 tokens a second on a 16 GB M2 Air). Installing the optional DSpark multi-token drafter adds exact speculative drafting across JSON (up to 0.91 to 0.94 tokens a second, +28%), code edits (+23%), reasoning (up to 0.79 to 0.82 tokens a second, +14%), and new code (up to 0.78 to 0.80 tokens a second, +7%). Plain prose was about 4% slower with the drafter active; turning off Faster replies or setting `TUFF_SPECULATIVE=off` disables it.
- Chat, the Thinking switch, and tool calls are supported. It is text only: TUFF does not install the vision tower in the checkpoint.

## How it was checked

- Output was compared with the publisher's own code on the real 394 GiB weights. The top token matched at all four positions compared on a 164-token prompt, and all 40 layers agreed to rounding error given the publisher's input on both batched and per-row paths.
- Every decode optimization, shared-weight multi-row kernel, prompt lookup check, and DSpark draft verification produced bit-identical logits and identical token IDs against plain decoding on the real weights.
- Expert lookahead does not change replies: the router still decides which experts are used. `TUFF_EXPERT_LOOKAHEAD=off` turns it off, and `TUFF_SPECULATIVE=off`, `TUFF_MTP=off`, and `TUFF_MTP_LOOKUP=off` disable drafting.

## Compatibility

DeepSeek V4.1 Flash downloads its own `deepseek-mxfp4` inference engine the first time it loads. Every other model keeps the engine it has. Existing models, chats, and settings are preserved.
