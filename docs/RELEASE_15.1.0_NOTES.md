# TUFF 15.1.0

## Faster dense models that don't fit in memory

- Qwen 3.8 27B is about 4 times faster on a 16 GB Mac, with the same replies.
- Auto used to keep none of its layers in memory, and the GPU waited while each one was read from the SSD. Now Auto keeps as many layers as fit, 34 of 64 on a 16 GB Mac, and TUFF reads the next layer while the GPU works on the current one.
- On a 16 GB M2 MacBook Air, compared with 13.8.0 (the last Qwen engine), taking turns, median of every run:

| Qwen 3.8 27B | 13.8.0 | 15.1.0 | Runs each |
| --- | --- | --- | --- |
| Plain replies, 12 tokens | 0.138 tok/s | 0.559 tok/s | 3 |
| Code with Faster replies, 48 tokens | 0.290 tok/s | 1.214 tok/s | 3 |
| Reading a 918-token prompt | 52.2 s | 19.3 s | 2 |

- It is still a slow model on 16 GB, and it now uses more memory. Auto sets aside about 11.6 GB for it instead of 4.1 GB, and the app showed 9.3 GB in use. In some runs macOS moved up to about 2 GB of other apps' memory to swap. Auto leaves an extra 1 GB free for this kind of model, and keeps fewer layers when the Mac is short of memory.
- If you'd rather have the memory back, pick Context under Settings > Generation > Auto profile. It keeps no layers of a dense model that doesn't fit, like before. In the app, a short chat on Context used 1 to 2.2 GB. In one 6-token run each, Context gave 0.19 tok/s, Balanced 0.61, and 13.8.0 0.12. The memory it uses grows with the chat, up to 64K tokens.
- The same change applies to Bonsai 27B and Gemma 4 12B on Macs with 8 GB, if you bypass TUFF's 16 GB minimum for them. I haven't tested on one. With the layers Auto would keep there, Gemma 4 12B went from 0.27 to 0.73 tok/s on my 16 GB Mac, in one run of each.
- `TUFF_DENSE_READAHEAD=off` goes back to the old way.

## Compatibility

The Qwen and Gemma engines are updated to 15.1.0, and TUFF downloads the new one the first time you load one of those models. Other models keep the engine they have. Auto tunes dense models again once. Mixture-of-experts models keep their saved tuning. Existing models, chats, and settings are preserved.
