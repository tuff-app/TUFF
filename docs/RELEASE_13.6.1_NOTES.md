# TUFF 13.6.1

Fixes written by @betamuh in #87, #90 and #93. Thank you! The last one in the list came out of reviewing them.

- Bonsai 2.5 27B and Qwen 3.8 27B were given Qwen 4's prompt format, because TUFF recognised Qwen 4 by a sentence their chat template also contains. They now get their own format. With thinking on it states the reasoning effort in the system turn, the way the publisher's template does. I compared fresh prompts against the template on both models, with thinking on and off, and they match token for token. In my runs on Bonsai 2.5 27B, answers on 13.6.0 started with two blank lines. They don't any more.
- `tuff serve` and the Server screen reconnect when the inference host goes away at the wrong moment. A status, load or unload call caught by that could fail before.
- With unload set to immediately, the server could sometimes leave the model loaded until the next request. That race is fixed.
- Importing a model whose routed experts are 3, 5 or 6 bits now gets the tensor shapes right. A 2,048-wide tensor used to come out as 1,920. A model whose routed experts use different widths in different layers is refused with a message that says why. No real model at these widths has been imported yet, only test models.
- A model file that names a tensor too large to exist is refused. It used to crash the import.

The Qwen engine is updated to 13.6.1 and downloads automatically the next time you load one of its models. The other engines stay where they are.
