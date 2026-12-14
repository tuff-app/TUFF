# TUFF 13.5.1

Fixes from issue #82, reported by @betamuh. Thanks!

- Engine downloads retry with a fresh connection when they time out or lose the connection. Some VPNs and hotspots (Cloudflare WARP on an iPhone hotspot, for one) stalled them every time. If a download still times out, TUFF now says so and suggests trying without the VPN, instead of saying you're offline.
- A tokenizer that's already downloaded is read from disk, without asking Hugging Face first.
- The INT4 kernels worked out the wrong scale for quantization groups of 128. TUFF only loads groups of 32 and 64, so this changes nothing in the app today. It matters for forks that use 128.
- A new check catches two Metal function constants sharing an index before it breaks model loading.

All six engines are updated to 13.5.1 and download automatically the next time you load a model. Output is unchanged.
