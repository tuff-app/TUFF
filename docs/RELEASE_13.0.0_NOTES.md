# TUFF 13.0.0

## Faster replies

- Gemma 4 E2B, E4B, 12B, 26B-A4B and Heretic, Qwen 3.8 27B and Qwen 4
  35B-A3B can now use **Faster replies**: a small prediction head guesses the
  next few tokens, and the model checks them all in one pass.
- Replies are the same as without it. The check uses the same arithmetic as
  normal decoding, and sampling is replayed token by token with the same seed,
  so a reply with a fixed seed is byte for byte identical either way. This
  holds for sampled chats, not only temperature 0.
- It is an optional add-on. Each model's card in Models shows "Faster
  replies" with its size and Download or Remove, once the model is installed.
  A head is a 154 MB to 1.72 GB download and takes 48 to 483 MB once
  converted. Like the models, heads are never redistributed: TUFF downloads
  the pinned files from Google or Qwen and converts them on your Mac.
- Auto uses it only where it is faster on your Mac and pauses it where it is
  not. You can turn it off in Settings.
- Measured on a 16 GB M2 MacBook Air, sampled with each model's usual
  settings, runs alternated, identical text:

  | Model | Code | Prose |
  | --- | --- | --- |
  | Gemma 4 E2B | 49 to 65 tokens/s (1.3x) | about the same |
  | Gemma 4 E4B | 27 to 44 (1.6x) | 15 to 23 (1.5x) |
  | Gemma 4 26B-A4B | 18.6 to 23.0 (1.24x) | within noise |
  | Gemma Heretic | 17.5 to 20.1 (1.15x) | 11.4 to 13.0 (1.15x) |
  | Qwen 3.8 27B | 0.11 to 0.26 (2.3x) | not measured |

  Qwen 3.8 27B does not fit in 16 GB, so each token reads most of the model
  from the SSD; checking several guesses per read is where the head pays
  most. Code gains the most because code repeats more. On a 16 GB Mac, Qwen 4
  35B-A3B spends most of each token reading experts from the SSD, so Auto
  keeps its head paused there; Macs that keep the experts in memory gain from
  it. Gemma 4 12B is too large to measure on a 16 GB Mac.

## Current and Legacy models

- Qwen 4 35B-A3B is the new default model. If you never picked a model, TUFF
  opens an installed one: Qwen 4 if you have it, then Gemma 4 26B-A4B, then
  any other. It only offers a download when nothing is installed.
- The four Ornith 1.5 models and Flint 40B move to Legacy. Legacy models keep
  working and stay in the model list, but speed work goes to the current ones:
  Gemma 4 E2B, E4B, 12B, 26B-A4B and Heretic, Qwen 4 35B-A3B, Qwen 3.8 27B,
  Bonsai 2 2B, Bonsai 2.5 27B and Inkling 2 Mini.

## Chat

- Thinking and tool calls now appear inside the answer, where they happened,
  instead of in one block above it. Steps that follow each other share a
  box with a short header.
- Gemma tool calls keep backslashes and spaces in their arguments exactly,
  and accept tool names with hyphens and quoted keys, including in nested
  objects. A tool argument of `null` no longer breaks the chat template.

## Other changes

- When a model is deleted, the image add-on and Faster replies head it leaves
  behind are removed the next time TUFF opens, once they are a day old.
- Unused code and duplicate tests are gone,
  including the experimental small-block prefill and unused kernel variants.
- `TUFF_EXPERT_LOOKAHEAD=staged` tries upstream's staged expert read: the
  likeliest next expert is read into a spare buffer and used only if the next
  layer needs it. It is off by default. On the 16 GB M2 it was within 3
  percent of the current lookahead on Gemma 4 26B and Qwen 4, with identical
  text.

## Compatibility

All six inference engines are 13.0.0. TUFF downloads the ones your
installed models need when it opens. Models, chats and settings are
preserved. Settings saved by a version before 9.0 are no longer converted:
TUFF starts with default settings and keeps the old file as
`mac-app-settings.before-9.0.json`. Auto measures its choices again once
after the update. The app is ad-hoc signed and not notarized.
