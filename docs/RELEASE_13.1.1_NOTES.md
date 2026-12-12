# TUFF 13.1.1

- The memory figure at the top of the chat now shows everything the model has in RAM. Before, it only counted what macOS charges to the app itself, mostly the KV cache and working buffers. The model's weights and experts sit in the file cache, which macOS lists under Cached Files instead, so a 31 GB model running mostly from RAM could show under 1 GB. Click the info button next to it to see the two parts. Thanks to @gg-dm for noticing ([#79](https://github.com/tuff-app/TUFF/discussions/79)).
