# TUFF 14.0.0

A redesigned sidebar, nested sub-agents, bidirectional MCP, file delete review, and smarter defaults.

- Redesigned the chat sidebar at 216pt with a search and New Chat toolbar row, Done (expanded) at the top, Working (expanded) above Settled at the bottom, persisted section state, smooth top and bottom scroll fades, and the Settings gear beside the sidebar toggle. I also decluttered the composer by grouping Web search, MCP tools, Sub-agents, and Other chats into a Tools popover that adapts cleanly down to the 688x440 minimum window size.
- Added nested, promptable sub-agents adapted from @betamuh in #92. When a chat spawns sub-agents, they group inside a rounded pill under the parent chat so you can open and prompt them directly. Inherited local and web context flags stay persisted on saved child chats, delegation stays disabled inside child chats, active delegated children block conflicting edits or submissions, and empty parent chats with children are kept.
- Added MCP client support adapted from @betamuh in #85. Configure servers in `mcp.json` and manage them in Settings -> Tools -> MCP servers. Tool calls ask before running via a per-chat FIFO approval sheet, and removing a server or changing its config clears its approvals. MCP and networked command results (including failures) mark web content so always-allowed tools ask again.
- Added an MCP server endpoint at `POST /mcp` on `TUFFServer` (reusing the same loopback, Origin, and API key checks as the API) and a `tuff mcp` stdio bridge so other apps can call TUFF's local models.
- Added `delete_file` with a Review changes diff preview, trailing slashes for directories in `list_files`, a Test search button in Settings -> Tools, and an explicit workspace selection rule so adding a search folder never grants write or command access automatically. Tightened Application Support and Preferences write blocks using inode checks and parent-folder sandbox denies.
- Added toggleable cross-chat context (`list_chats`, `search_chats`, and `read_chat`, off by default). Reading other chats marks both local and web context.
- Added configurable hidden auto-title generation in Settings -> General -> Chat. Chats start with the first prompt and default to renaming after the first reply with a short prompt kept outside chat history (you can also choose before the first reply or keep the start of the message, using either the same model as the chat or Apple Foundation Model). Finished top-level chats move to Done automatically, and manual renames are never overwritten.
- The 15-second Auto tuning probe now runs after install or an explicit load when plugged in. If you are on battery or loading to send a message, TUFF skips it and offers Run Tune or Not Now above the composer instead.

Thank you to @betamuh for the MCP tool support in #85 and the sub-agents work in #92!

No engine update is required for 14.0.0.
