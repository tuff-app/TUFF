# TUFF 13.2.0

- Messages now scroll under the bar at the top of a chat and blur behind it, instead of being cut off below it. The bar uses the same surface as the message box in light and dark. With Reduce Transparency on it stays solid.
- `tuff prompt` with automatic settings now plans for the real length of the prompt. Before, it always looked up its timing history as if the prompt were short, so medium and long prompts never used their own history.
- `tuff prompt` starts bringing the model into memory as soon as the weights are open, so a short first prompt starts sooner. On my M2 with Gemma 4 E2B, a 19-token prompt took about 0.3 s to process, against 0.3 to 0.7 s before. The app does the same while a model loads.
- Faster replies does a little less work per round: the search for repeated text no longer copies the conversation each time. I couldn't measure a speed change from it. Replies are identical.
- I also profiled plain decoding and the checking step of Faster replies on Gemma 4 E2B. Both are already at what the GPU can do, so there is no kernel change in this release.
