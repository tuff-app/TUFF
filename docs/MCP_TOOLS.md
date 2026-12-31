# MCP tools in the chat

TUFF can use local [Model Context Protocol](https://modelcontextprotocol.io/) servers as chat tools. The feature is off until you turn it on.

## Set up

1. Add a server to `~/Library/Application Support/TUFF/mcp.json`:

   ```json
   {
     "mcpServers": {
       "files": {
         "command": "/opt/homebrew/bin/npx",
         "args": ["-y", "@modelcontextprotocol/server-filesystem", "/Users/me/notes"]
       }
     }
   }
   ```

   `command`, `args` (strings) and `env` (string values) are supported. Each server starts **disabled**. A bare `npx` or `uvx` often is not found from a GUI app: the app's search path does not include a login shell's `PATH`, so use the full path shown by `which npx` / `which uvx`.

2. Open **Settings → Tools → MCP servers** and turn the server on. TUFF lists its tools; each tool is on by default, and can be turned off there.

3. Turn on the **MCP** switch in the composer (next to Web and Files). Tools from enabled servers are then offered for that chat. The switch is off by default, so an enabled server does not add its schemas to every chat.

## Approval

Every call asks first: **Deny** (the default), **Allow once**, or **Always allow this tool**. The whole call — including all arguments — is shown before you decide; the card scrolls for long arguments. Permissions belong to the (server, tool) pair and are dropped when the server's command, arguments or environment change. A change while the card is open, or turning the server, tool or MCP off, cancels the call. **Revoke all MCP approvals** in Settings clears them.

A stored "Always allow" does not cover a chat that has web content: a page can contain text that drives a tool, so TUFF asks again. Tool results count as local context and limit web access in the same answer, as files do.

MCP servers are separate local programs running with your user privileges, outside TUFF's command sandbox. Only servers you configure are started. TUFF's own Application Support files (`mcp.json`, `mcp-permissions.json`, settings and chats) cannot be written by the chat's file or command tools, even with Whole Mac file access.

## Limits

- Only local stdio servers. Remote HTTP servers, OAuth, resources, prompts, sampling and image results are not supported.
- Changes to `mcp.json` are read at launch or when Settings is refreshed, not live.
- Servers start disabled, but once enabled they start when the app launches.
- The background API server does not expose MCP tools.
- A tool call times out after 30 seconds and restarts its server. The same call isn't run again in that answer, and neither is one you denied. Set `TUFF_MCP_CALL_TIMEOUT=120` in the environment for slow tools (see `HOW_TUFF_WORKS.md`).
