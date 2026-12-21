# TUFF 14.0.1

More reliable web search, smoother sidebar motion, and a few small polish fixes.

- Added **Wikipedia** as a selectable zero-key search provider using the public MediaWiki API, and added **DuckDuckGo Instant Answer** plus optional **Wikipedia** fallback when DuckDuckGo blocks automated requests (Settings > Tools). Fresh installs default fallback on; upgraded installs keep it off until you turn it on.
- Pinned `sandbox-v5` (`ghcr.io/tuff-app/tuff-sandbox@sha256:b8abd3559bfc14c8f5a4a56ab3752f0ccb001a6d6e813ae9ddbad9b25d05335b`) so the web sandbox can reach `lite.duckduckgo.com`, `api.duckduckgo.com`, and `en.wikipedia.org`.
- Fixed the blank gap that split `Thought` and `Searching the web` when a model emitted whitespace before calling a tool, updated the HTTP User-Agent to match the current app version, and improved DuckDuckGo block messages to point to Brave Search or Tavily.
- Polished the sidebar open/close animation so it glides cleanly off the left edge with a gentle fade, stays animated while a model is answering, and respects Reduce Motion in the status strip.
- New top-level chats now start in **Done** instead of **Settled**, and the chat context menu now says **Settle** / **Unsettle**.

No engine update is required for 14.0.1.
