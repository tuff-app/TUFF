# DeepSeek tokenizer fixture

`tokenizer.json` is a 257-entry byte-level vocabulary with the control tokens
DeepSeek V4.1's chat format uses, so prompt and decoder tests run without the
8 MB tokenizer. Its pre-tokenizer and decoder are the real ones.

`prompt_cases.json` holds conversations written by the publisher's
`encoding.py`, with the token IDs its `tokenize_prompt` gives them, and
`tokenizer_cases.json` holds strings encoded by Hugging Face `tokenizers`.
Both sets of IDs come from the real `tokenizer.json` and are only compared
when it is available: set `TUFF_DEEPSEEK_TOKENIZER_DIR` to its folder.
