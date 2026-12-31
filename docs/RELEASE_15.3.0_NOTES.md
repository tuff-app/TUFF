# TUFF 15.3.0

More coding agents work with TUFF's local server, with setup guides I tested on a real task.

## Coding agents

- There are new setup guides for [opencode, Crush, Pi, aider and Qwen Code](https://github.com/tuff-app/TUFF/blob/main/docs/CODING_AGENTS.md). Each one ran a small project's tests, fixed the bug they showed and ran them again, using Gemma 4 26B-A4B on my 16 GB M2.
- opencode's chat titles work. The server used to refuse two user messages in a row, which is how opencode and Cline start. They are now joined into one message.
- You can stop an agent after it ran a tool and send something else. The server used to refuse a user message straight after a tool result, so that session was stuck.
- A chat that ends in a partial assistant reply now gets a clear error if it has images or goes to a GPT-OSS model. The server used to ignore the partial reply and start over.

## Gemma 4 26B

- Replies in the app and from the local server no longer fail when memory is tight. With the faster replies download installed, Auto could pick an expert cache too small for it, and every reply ended in an error. TUFF now leaves faster replies off until the cache is big enough.

## Search

- Bonsai 2 2B is no longer marked as unchecked for web and file search. I had tested it for 11.4.1 but never updated the label.
- The docs now list every model with no recorded search check, not only GPT-OSS 120B and MiniMax M2.7.

## Compatibility

Only the app and its server changed. It uses the same engines as 15.1.1, and existing models, chats and settings are preserved.
