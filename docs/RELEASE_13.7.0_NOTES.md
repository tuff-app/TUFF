# TUFF 13.7.0

Qwen 4 answers faster. Written by @betamuh in #86. Thank you!

- On Qwen 4, TUFF now starts part of each layer's work before the router has picked its experts, using the experts it expects to be picked. The router still decides, so the text is the same as before. On my 16 GB M2 Air with Qwen 4 35B-A3B, a 200 token answer went from 7.9 to 8.9 tokens per second (medians of four runs each), and all eight answers were identical. I also checked a sampled answer with a fixed seed and one after a 2,000 token prompt, and those matched too.
- `TUFF_EARLY_EXPERT_PREFETCH=off` goes back to the old path.

The Qwen engine is updated to 13.7.0 and downloads automatically the next time you load one of its models. The other engines stay where they are.
