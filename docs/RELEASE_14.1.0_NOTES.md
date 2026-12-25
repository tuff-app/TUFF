# TUFF 14.1.0

## DeepSeek V4.1 Flash

- TUFF can now run DeepSeek V4.1 Flash, a 552B mixture-of-experts model, on Macs with 16 GB of memory or more. It installs from the 4-bit `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-mtp` checkpoint and takes 422 GB of disk, so check your free space first. It is in the MoE section as DeepSeek V4.1 Flash Q4, and in the CLI and API as `deepseek-v4.1-flash`.
- It is slow on a small Mac. On a 16 GB M2 MacBook Air it writes about 0.65 tokens a second, so a 100-token answer takes about two and a half minutes. A 14-token prompt takes about 10 seconds to read and a 2,142-token prompt took 138 seconds.
- The SSD sets that pace. The 8.7 GB that every token needs stays in memory, and each token reads another 4.5 GB of experts. A faster SSD should help. I could only measure this one Mac.
- Close other large apps first. With a long prompt this Mac moved about 1.1 GB of other apps' memory to swap.
- Chat, the Thinking switch and tool calls are supported. It is text only: TUFF does not install the image encoder in the checkpoint. It does not install the multi-token drafter either, so Faster replies is not available for this model yet.

## How it was checked

- Output was compared with the publisher's own code on the real weights. The top token was the same at all four positions compared in a 164-token prompt. Given the publisher's own input, each of the 40 layers agrees to rounding error for most tokens. Some scores differ by up to 2.9, because this model picks experts by score and rounding sometimes decides a close call.
- Reading ahead does not change replies: the router still decides which experts are used. `TUFF_EXPERT_LOOKAHEAD=off` turns it off.

## Compatibility

DeepSeek V4.1 Flash downloads its own inference engine the first time it loads. Every other model keeps the engine it has. Existing models, chats and settings are preserved.
