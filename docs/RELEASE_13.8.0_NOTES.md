# TUFF 13.8.0

More low-bit checkpoints import, and the local API accepts presence penalty.

- The importer widens affine Gemma and Qwen weights to a width the engine can read without changing their values, scales or biases. Routed experts can mix widths from 2 to 6 bits. I tested a mixed 2/3/5-bit fixture and real 3-bit Gemma 4 E2B and Qwen 4 35B-A3B checkpoints.
- This does not support every bit width. Checkpoints that need wider embedding or attention kernels are refused before downloading weights. Invalid quantization metadata is also caught while planning the import.
- The local API accepts `presence_penalty` from -2 to 2. It applies once to each token already generated in the current answer. The default is still 0. Apple and remote models refuse a nonzero value. Written by @betamuh in #89. Thank you!
- Earlier thinking-off answers use the same empty thinking markers as continued chats, so rendering the history stays consistent.
- I removed the duplicate New Chat button beside Send. New Chat stays in the sidebar.

The importer also includes fixes for Qwen 4 per-tensor bit settings and n-gram table space accounting identified by @betamuh in #91. Thank you!

All six engine families are updated for presence penalty.
