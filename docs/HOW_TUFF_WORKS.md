# How TUFF works

You don't need any of this to use TUFF. It's here for anyone who wants to
change the engine or just wonders how a 111 GB model fits on a 16 GB Mac.

## Expert streaming

Most big open models are mixture-of-experts (MoE) models. Each layer has many
small networks, the experts, and a router picks a few for each token.
GPT-OSS 120B has 128 experts per layer and uses 4, so a token only touches a
small part of the model.

When you install a model, TUFF repacks it into its own `.gturbo` layout:

- **Shared weights** (attention, embeddings, routers) are memory-mapped from
  disk.
- **Experts** are stored so any one can be read with a single `pread`. Each
  layer gets a fixed number of cache slots. When the router asks for an
  expert that isn't cached, TUFF reads it from the SSD into a slot, evicting
  the least frequently used one.

So memory use depends on the number of slots, not the model's size, and
speed depends mostly on how often an expert has to come off the SSD. Two
things help:

- **Lookahead.** While one layer is still computing, TUFF guesses the next
  layer's experts and starts reading them early. A wrong guess only wastes a
  read; the layer still routes on its real input. It switches itself off if
  its guesses are mostly wrong.
- **Batched prefill.** Prompts are processed in chunks, so each expert is
  read once per chunk instead of once per token.

DeepSeek V4.1 Flash is the extreme case: 552B parameters and 270 GB of
experts, of which a token reads 240, about 4.5 GB. On a Mac with 16 GB a cache
per layer would take all of that for one token, so its layers share a small
pool of buffers instead. The 8.7 GB every token needs stays in memory. While a
layer's attention runs, TUFF reads the experts it will probably choose, and it
computes each expert as soon as it arrives. The SSD still sets the pace: at
3.4 GB/s, 4.5 GB takes 1.3 seconds a token. The model also looks up its last few tokens in a
123 GB table on disk (Engram), a few dozen small reads per token.

Dense models have no routed experts. Auto keeps every projection resident when
it safely fits. A dense model larger than memory keeps as many whole layers as
fit, spread evenly, and streams the others through two buffers: one layer is read
while the GPU computes an earlier one. The Context profile keeps none of the
layers of such a model, so it uses the least memory in short chats. Reading weights for every token is still
slow. Affine MoE models can also
stage their attention/shared projections; lookahead is disabled while staging.
GPT-OSS row-access projections currently remain resident.

## Faster replies

A model normally writes one token per pass over its weights. With Faster
replies, a small prediction head guesses the next few tokens, and the model
checks all of them in one pass. Every guess up to the first wrong one is kept,
and the model's own token replaces the wrong one.

- **Where heads come from.** Gemma 4 has drafter models from Google, and Qwen
  3.8 27B and Qwen 4 35B-A3B ship an MTP layer. TUFF reads the pinned upstream
  files, converts them on the Mac and stores the result as
  `<model>.mtp/head.safetensors` beside the model. The code is in
  [`Sources/TUFFRepack/Core/MTP`](../Sources/TUFFRepack/Core/MTP).
- **Same output.** The pass that checks guesses computes every row with the
  same arithmetic as a normal decode step, and sampling is replayed row by
  row with the same seed. For a fixed seed the reply is byte for byte the same
  with or without Faster replies. `VerifyExactnessTests` compares every layer.
- **Only where it pays.** Auto measures how many guesses are kept and what a
  check costs, and pauses when guessing is slower than plain decoding.

## Memory planning

Before loading, TUFF estimates everything it will allocate: expert slots, the
KV cache for the chosen context, prefill scratch and a safety margin.
**Auto** settings must fit in 75% of the Mac's memory. The estimate is
deliberately cautious and includes resident mappings, all expert layers, row
tables, state, scratch, staging, retained snapshots and transition overlap.
Sustained pressure reduces the budget. Repeated comparable local timings can
favor a smaller cache; one fast warm run does not establish SSD speed.
See [`AppAutomaticLayoutPlanner.swift`](../Sources/TUFFApp/Core/Configuration/AppAutomaticLayoutPlanner.swift).

## Processes

The app ships a lightweight host executable whose role depends on its invoked
name ([`ProcessRole.swift`](../Sources/TUFFApp/Mac/App/ProcessRole.swift)):

| Started as | Does |
| --- | --- |
| `TUFF` | The app (or the benchmark, with `--benchmark`) |
| `TUFFServer` | The Background API |
| `TUFFCLI` | Launches the installed helper for command-line inference |

Family inference helpers and shaders are authenticated external packages,
installed with their first dependent model and shared by compatible models.
The host, CLI and HTTP server contain no family engine. The installed
`TUFFInferenceEngine` handles chat sockets, CLI requests and API RPC. Required
model bindings and live helper leases protect engines during cleanup. At
launch the app removes engine versions that an update replaced, once no model
is bound to them.

Chat talks to the decode service over a Unix socket, so a GPU problem can't
take your chats down with it.

## Code map

| Directory | What's there |
| --- | --- |
| [`Sources/TUFFModelCatalog`](../Sources/TUFFModelCatalog) | Sources, hashes, memory floors, defaults and Legacy maintenance status. |
| [`Sources/TUFFRuntimeManagement`](../Sources/TUFFRuntimeManagement) | Signed engine manifests, downloads, installation, repair, bindings and leases. |
| [`Sources/TUFFRuntimeDescriptions`](../Sources/TUFFRuntimeDescriptions) | Architecture and runtime contracts without Metal. |
| [`Sources/TUFFModelMetadata`](../Sources/TUFFModelMetadata) | Pack metadata, receipts and calculated weight layouts. |
| [`Sources/TUFFFormat`](../Sources/TUFFFormat) | The `.gturbo` format. |
| [`Sources/TUFFRepack`](../Sources/TUFFRepack) | Download, verify and repack, with resume. |
| [`Sources/TUFFEngine`](../Sources/TUFFEngine) | Metal setup, expert streaming, forward passes, prefill, KV cache, sampling, tokenizers, and the shaders. |
| [`Sources/TUFFServer`](../Sources/TUFFServer) | The HTTP server and API adapters. |
| [`Sources/TUFFApp/Core`](../Sources/TUFFApp/Core) | App state, chats, installs, search tools and benchmarks. No UI, well tested. |
| [`Sources/TUFFApp/Mac`](../Sources/TUFFApp/Mac) | SwiftUI views. |
| [`Sources/TUFFValidation`](../Sources/TUFFValidation) | CPU references the Metal kernels are tested against. |
| [`Scripts`](../Scripts) | Tests, packaging, release checks and measurement tools. |

Tests mirror `Sources` under `Tests` and run without a model: kernels are
checked against CPU references, and each model family against toy models and
tokenizer goldens.

## Switches for measurements

These aren't app settings; they exist so changes can be compared.

| Variable | Effect |
| --- | --- |
| `TUFF_PHASES=1` | Print expert-cache and timing counters. |
| `TUFF_EXPERT_LOOKAHEAD=off` | Turn off lookahead. |
| `TUFF_DENSE_READAHEAD=off` | For dense models larger than memory, read layers one after another and have Auto keep none, as before 15.1. |
| `TUFF_EARLY_EXPERT_PREFETCH=off` | Run the shared branch and the predicted cached experts only after the router result, as TUFF did up to 13.6.0. |
| `TUFF_SPECULATIVE=off` | Never turn speculation on automatically (Faster replies and guesses from the chat). An explicit `--speculative` still applies. |
| `TUFF_EXPERT_LOOKAHEAD=staged` | Experimental: read only the best predicted expert into a spare buffer, used only if the next layer misses it, so the expert cache behaves as with lookahead off. |
| `TUFF_SHARED_EXPERT_OVERLAP=on` | Overlap the shared expert with routed reads (Gemma 26B and Flash Next). |
| `TUFF_KERNEL_GROUPS=combined` | Compile every shader at load, as before 8.0. |
| `TUFF_LOG_KERNELS=1` | Log which shader groups were compiled. |
| `TUFF_TOKENIZATION_CACHE=off` | Turn off the tokenization cache. |
| `TUFF_CONVERSATION_CACHE_MB=N` | Lower the saved-conversation budget. |
| `TUFF_LOG_CACHE=1` | Log conversation reuse decisions. |
| `TUFF_SAVED_CHATS=off` | Keep chat state in memory only, never on disk. |
| `TUFF_SOFTMAX_SPLIT=off` | Run the sampler's softmax as one kernel, as before 11.3. |
| `TUFF_ROUTER_SELECT=serial` | Pick each layer's experts with the single-thread scan, as before 11.4. |
| `TUFF_INKLING_ROW_KERNELS=off` | Run Inkling's expert kernels one row per SIMD group, as before 11.6. |
| `TUFF_INKLING_PREFILL_READAHEAD=off` | Read Inkling's prompt-block experts only when a block needs them, as before 11.6. |
