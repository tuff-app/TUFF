# TUFF 15.1.1

Security and bug fixes for the tools added in 14.0.0. I'd update if you use MCP servers, web search, file tools or sub-agents.

## Security

- Text from a web page, file, attachment, tool result or another chat can no longer pass itself off as a new message or a tool call by spelling out a model's special tokens. This part is in the new Gemma and Qwen engines. A model can still be talked into things by what it reads, so check a call before you allow it.
- Answering an MCP approval now applies only to the request you were shown. If the server's settings change, or you turn off the server, the tool or MCP while the card is open, the call doesn't run and "Always allow" isn't saved.
- A web page that can't be read now counts as web content too, so an MCP tool you always allow asks again after it.
- A file path with an unusual character after a slash could follow a link out of the chosen folder. It can't now.
- Continue is no longer offered for a cut-off answer that used tools. It dropped what the tools had returned, so an MCP tool you always allow could run without asking after the model had read a web page. Send a new message instead.
- If you press Send while the model loads and then open another chat or change the message, TUFF no longer sends whatever is in the message box when the model is ready. It sends what you pressed Send on, or nothing.
- If Continue can't start, the unfinished answer stays where it is. It used to be removed, and its text went out with your next message, even in another chat.
- The approval card spells out hidden characters and ones that reorder text, so what you read is what runs.
- If you moved TUFF's data folder to another disk, chat file tools and commands can no longer change it there.

## MCP

- A call you denied, or one that timed out, isn't tried again in the same answer, by the model or its sub-agents.
- If you turn off MCP, a server or a tool, or revoke an approval, while its server is restarting, the waiting call doesn't run. A call you just allowed on its card still runs if you only revoke approvals.
- Approvals you revoke, and servers and tools you turn off, stay that way after a restart even if the disk was full.
- `tuff mcp` answers other requests while a chat is running. Cancelling a chat, or closing the app that started it, now stops the model. Before, the chat ran to the end and held up other API requests.
- `tuff mcp` no longer gives up on a reply after 5 minutes.
- The MCP `chat` tool reports a setting it can't read instead of ignoring it, and says so when the model runs out of tokens before it writes an answer.

## Chats, files and settings

- If your chats are on a drive that was away when TUFF opened, they join the list when it's back. TUFF doesn't write over them.
- If saving a chat fails once, for example on a full disk, TUFF tries again on the next change and tells you. It used to stop saving until you restarted it.
- Continue keeps what was already written if you quit before it's done, leaves earlier file changes waiting for review alone, doesn't repeat the start of the answer after a tool call, and counts the unfinished answer when Auto picks a context size. It turns thinking off for the rest of the answer, and isn't offered for a model that always thinks.
- Stop works from a sub-agent's chat.
- A late update from a sub-agent can't change a newer answer.
- When you approve a deletion, a version another program saves over the file at that moment is kept.
- A settings file TUFF can't read is kept as `mac-app-settings.unreadable.json`, not deleted.

## Compatibility

The Gemma and Qwen engines are updated to 15.1.1, and TUFF downloads the new one the first time you load one of those models. If the download fails, the model doesn't load, because going back to the old engine would undo the fix above. Other models keep the engine they have. Existing models, chats and settings are preserved.
