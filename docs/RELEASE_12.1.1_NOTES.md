# TUFF 12.1.1

## A fix TUFF made itself

- A model download with just under an hour left said "About 60 min remaining". It now says "About 1 hr remaining".
- This fix was made entirely by TUFF. Qwen 4 35B-A3B, running in TUFF with the built-in file tools, read the code, changed it and wrote the test. The change was read and applied in Review Changes.

## Opening Thinking no longer crashes TUFF with VoiceOver

- TUFF crashed when VoiceOver, or any app that reads the screen through Accessibility, read an answer while its Thinking section was open.
- The reasoning under Thinking and the calls under the tool summary are now read as their own text. Before, VoiceOver read each of them as "Model thinking" or "Tool activity".

## Compatibility

This patch uses the existing inference engines. Models, chats and settings are preserved. The app is ad-hoc signed and not notarized.
