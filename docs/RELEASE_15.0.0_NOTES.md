# TUFF 15.0.0

## DeepSeek V4.1 Flash

- TUFF can now run DeepSeek V4.1 Flash, a 552B mixture-of-experts model, on Macs with 16 GB of memory or more. It installs from the latest 4-bit `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-mtp` checkpoint and takes 422 GB of disk, so check your free space first. It is in the MoE section as DeepSeek V4.1 Flash Q4, and in the CLI and API as `deepseek-v4.1-flash` (or `deepseek`).
- Older or custom DeepSeek V4.1 Flash checkpoints in the same format (such as `DeepSeek-V4.1-Flash-1017-oQ4e-mtp`) can be repacked with `tuff-repack` and imported under Settings -> Advanced -> Custom checkpoints.
- It is slow on a small Mac. On a 16 GB M2 MacBook Air, plain decoding writes about 0.7 tokens a second. A 14-token prompt takes about 10 seconds to read and a 223-token prompt about 48 seconds. A 2,110-token prompt takes 85 to 88 seconds while the Mac is cool, and 151 to 161 seconds once it has heated up and slowed down. Prompts of about 2,000 tokens or more can push some memory to swap.
- The SSD sets the pace on small Macs. The 8.7 GB that every token needs stays in memory, and each token reads 4.5 GB of routed experts. On Macs with 24 GB or more, Auto uses a larger expert cache and reads up to 8,192 prompt tokens in one pass. Only a 16 GB M2 has been measured.
- Faster replies is supported for DeepSeek V4.1 Flash. TUFF guesses repeated text from the chat with no extra download. The optional DSpark drafter, an 8 GB add-on on the model's card, predicts new text too. With both on, 64-token replies averaged about 28% faster for JSON (0.85 to 0.94 tokens a second), 23% for code edits, 14% for reasoning and 7% for new code. Plain prose was about 4% slower. The replies are the same either way. You can turn Faster replies off in Settings.
- Chat, the Thinking switch, and tool calls are supported. It is text only: TUFF does not install the vision tower in the checkpoint.

## Fixes

- Sending a message while TUFF was still writing the chat's title could fail with "Another TUFF process holds model memory" when the model had room for one session. This was most likely with slow models. The message now stops the title, and TUFF tries it again after the answer. Unloading or reloading the model stops it too. With "Before first reply" chosen in Settings, the title is now finished before the answer starts.

## How it was checked

- Output was compared with the publisher's own code on the real 394 GiB weights. The top token matched at all four positions compared on a 164-token prompt, and all 40 layers agreed to rounding error given the publisher's input on both batched and per-row paths.
- On the real weights, passes over one to six tokens gave bit-identical logits before and after the speed work, and replies had the same tokens with drafts on and off. Prompts read in blocks of a different length can differ in the last bits of rounding, so a prompt over 4,096 tokens can round differently on a 16 GB Mac than on one with 24 GB or more.
- Expert lookahead does not change replies: the router still decides which experts are used. `TUFF_EXPERT_LOOKAHEAD=off` turns it off, and `TUFF_SPECULATIVE=off`, `TUFF_MTP=off`, and `TUFF_MTP_LOOKUP=off` disable drafting.

## Compatibility

DeepSeek V4.1 Flash downloads its own `deepseek-mxfp4` inference engine the first time it loads. Every other model keeps the engine it has. Existing models, chats, and settings are preserved.
