# Guide for coding agents

This file gives coding agents context on the TUFF codebase and what is expected
in contributions. Read [CONTRIBUTING.md](CONTRIBUTING.md) for full building,
testing, and PR rules, and [How TUFF works](docs/HOW_TUFF_WORKS.md) for deeper
architecture notes.

## Codebase overview

TUFF is a native macOS app, CLI, local HTTP server, and Metal inference engine
for running open models on Apple Silicon (including streaming MoE experts from
SSD). It targets macOS 15, Swift 6.2, Metal 3.2, and Apple Silicon.

The app ships one host executable whose role depends on its invoked name
(`Sources/TUFFApp/Mac/App/ProcessRole.swift`):

- `TUFF`: the SwiftUI macOS app (or benchmarks with `--benchmark`)
- `TUFFServer`: the local Background API server (`127.0.0.1`)
- `TUFFCLI`: launches the installed inference helper for command-line use

Model-family engines and shaders live in authenticated external packages
(`TUFFInferenceEngine`) rather than inside the host executable. Chat talks to
the decode service over a Unix socket so GPU errors cannot crash the app.

| Directory | Purpose |
| --- | --- |
| `Sources/TUFFModelCatalog` | Model sources, hashes, memory floors, defaults, and Legacy status. |
| `Sources/TUFFRuntimeManagement` | Signed engine manifests, downloads, installs, repair, bindings, and leases. |
| `Sources/TUFFRuntimeDescriptions` | Architecture and runtime contracts without Metal. |
| `Sources/TUFFModelMetadata` | Pack metadata, receipts, and weight layout calculations. |
| `Sources/TUFFFormat` | The `.gturbo` on-disk layout. |
| `Sources/TUFFRepack` | Resumable checkpoint download, verification, repacking, and MTP conversion. |
| `Sources/TUFFEngine` | Metal kernels, expert streaming, forward passes, prefill, KV cache, sampling, and tokenizers. |
| `Sources/TUFFServer` | OpenAI-compatible local HTTP server and API adapters. |
| `Sources/TUFFApp/Core` | App state, chats, tools, installs, and benchmarks (no UI). |
| `Sources/TUFFApp/Mac` | SwiftUI views. |
| `Sources/TUFFValidation` | CPU reference implementations for kernel tests. |
| `Scripts` | Test runner, packaging, verification, and benchmark scripts. |

Tests mirror `Sources/` under `Tests/`. Most tests run without downloading
model weights (kernels are checked against CPU references; model families use
toy models and tokenizer goldens).

## Building and testing

Run tests through `Scripts/test.sh` because shared Metal state makes parallel
test runs flaky:

```sh
swift package resolve
Scripts/test.sh fast                 # app, server, installer, formats (no GPU)
Scripts/test.sh gpu                  # Metal kernels and toy-model runners
Scripts/test.sh security             # command sandbox checks
Scripts/test.sh models               # installed models, if present
Scripts/test.sh --filter SuiteName   # single suite
Scripts/check.sh --source-only       # full source test suite and repo checks
```

Use `.enabled(if: laneProvides(...))` from `Tests/Support` for tests requiring
installed models, containers, or network access. Never return early from a test
to skip it (that reports as a pass).

See [CONTRIBUTING.md](CONTRIBUTING.md#building-and-testing) for building
local engine packages and release builds.

## Engineering rules

- **Exactness:** Speedups must produce the same output as plain 4-bit decoding
  for the same seed, be on by default only when exact, and include an off
  switch. Do not add approximate speedups.
- **Bounded memory:** Never load a whole checkpoint or large tensor into Swift
  heap memory, and never stage a second full copy of a model on disk.
- **Backward compatibility:** Chats, settings, and model installs from earlier
  versions must keep loading. Unknown model-format features must fail clearly.
- **Fail closed:** Images are never accepted and silently ignored. The local
  server stays bound to `127.0.0.1` unless explicitly configured otherwise.
  Keep security and sandbox boundaries intact.
- **Platform floor:** Keep macOS 15, Swift 6.2, Metal 3.2, and Apple Silicon
  compatibility. Newer Metal features need a tested fallback.
- **Real verification:** Do not claim a model or runtime path works without a
  real run showing it.

## Before opening a pull request

- **Keep changes minimal and focused.** One clear change per PR. Avoid extra
  settings, speculative abstractions, or unrelated refactors.
- **Review your own diff carefully** before submitting. Check for real bugs,
  races, error-handling gaps, security/sandbox regressions, and unnecessary
  complexity.
- **Verify behavior, not just compilation.**
  - Behavior changes need focused tests.
  - UI changes need to be checked in the running app with screenshots.
  - Kernel changes need CPU reference tests.
  - Speed claims need every repetition (not just the best one), commit hash,
    Mac specs, exact command, and token counts (see `Scripts/benchmark_inference.py`).
- **Protect data and secrets.** Never commit model weights, API keys, tokens,
  private keys, `.env` files, or local transcripts/logs. Never touch or delete
  a user's installed models, chats, or settings during tests.
- **Keep commits clean.** Do not add AI co-author or session trailers. Do not
  add hidden runtime switches or quietly change defaults.
- **Write plainly.** Short, direct descriptions grounded strictly in what was
  tested and measured.
