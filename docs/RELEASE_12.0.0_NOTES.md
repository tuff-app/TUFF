# TUFF 12.0.0

## Qwen 4 35B-A3B

- Qwen 4 35B-A3B is in the model list: 35B total, 3B active per token, with
  thinking on or off, tool calls and optional image input. It is a 31.3 GB
  download and runs on any Apple Silicon Mac with 8 GB of memory or more.
- It comes from the 4-bit MLX conversion (`mlx-community/Qwen4-35B-A3B-4bit`).
  TUFF repacks it on install and checks every file against a pinned hash.
- 12.8 GB of the download is an n-gram embedding table that a token reads only
  a few rows of. It stays on the SSD. Routed experts stream the same way as
  Qwen 3.6. On a Mac with enough memory, Auto keeps all of them in memory.
- Image support is a separate 1.06 GB add-on, as with Qwen 3.6.

## Legacy

Qwen 3.6 35B-A3B and Qwen 3.8 Flash Next move to Legacy. Qwen 4 replaces Qwen
3.6 and is the released version of the architecture Flash Next previewed.
Installed copies keep working and stay in the model list.

## Every Apple Silicon Mac

- No model needs an M2 any more. Image input on M1, and on macOS 15, uses new
  portable kernels instead of the Metal 4 tensor operations. I have checked
  them on an M2 against a reference; I have not been able to test an M1.
- Chips from the A series, such as the one in MacBook Neo, are recognized and
  treated like the matching M generation.

## External providers

- Settings > Providers adds an OpenAI-compatible server (OpenAI, OpenRouter,
  Ollama, LM Studio and most others) or Anthropic. Check Connection lists its
  models, and the ones you pick appear in the model menu under the provider's
  name. The chat marks them as remote.
- Streaming, tool calls, thinking text and images work where the provider
  supports them. Tool calls still go through TUFF's approval.
- Keys stay in the Keychain, tied to the host you entered, and are only sent
  there. Plain `http://` works only for `localhost` and local network
  addresses such as `192.168.1.20`.
- The Background API can forward `provider:<id>/<model>` requests to a
  provider you allow there. It then keeps a copy of that key in a file only
  your account can read, and deletes it when you turn the option off.
- With no provider added, nothing is sent anywhere.

## Speculative decoding

- Greedy requests (temperature 0) on dense models now guess the next few
  tokens from text already in the chat and check them in one pass. Output is
  identical to plain decoding.
- It helps most when a reply repeats earlier text: code edits, quoting,
  lists. On my M2 Air, repeating a list went from 16.6 to 24.2 tokens a second
  on Ornith 9B and from 28.3 to 40.3 on Gemma 4 E4B.
- When guesses stop paying, it pauses and tries again later, so ordinary
  replies run at the usual speed. Mixture-of-experts models such as Qwen 4
  skip it, because checking a guess there costs as much as writing it.
- Sampled requests (temperature above 0) are unchanged. `TUFF_SPECULATIVE=off`
  turns it off.

## Speed

- N-gram table rows are read in parallel and while the previous layer is
  still computing. Before this, they cost about 8 ms per token in serial reads.
- Hyper-connection projections over all four streams split the work across a
  threadgroup, and the down and injection projections share one pass. Output
  is unchanged.

## Compatibility

Qwen-family and Gemma-family models download the 12.0.0 inference engine the
first time they load. Existing models, chats and settings are preserved. The
app is ad-hoc signed and not notarized.
