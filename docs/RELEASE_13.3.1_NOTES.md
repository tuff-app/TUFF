# TUFF 13.3.1

## Auto tuning

- Auto now runs its short one-time tune automatically the first time each model loads on your Mac (including right after a model finishes installing), and remembers that model so it does not repeat on later loads.
- Calibration results now carry into normal chats until enough comparable chat runs replace them, instead of staying isolated to the calibration workload key.
- Auto calibration now also probes prefill chunk sizes alongside cache and residency tradeoffs, and supports custom imported checkpoints.
- Fixed spacing between the `Tune Auto on this Mac` and `Reset Auto learning` buttons in Settings > Memory > Auto tuning so their borders no longer touch.

## Compatibility

All six inference engines remain 13.3.0; no engine re-download is needed when updating from 13.3.0. Models, chats and settings are preserved. The app is ad-hoc signed and not notarized.
