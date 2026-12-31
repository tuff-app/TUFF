# TUFF 15.2.0

An accessibility and polish pass on the 14.0.0 redesign. The layout is the same, but more of it works with VoiceOver, the keyboard and larger text.

## VoiceOver

- The sidebar is read before the page beside it, and chat rows say when they were last used. Settle, Rename and Delete are in a chat's VoiceOver actions.
- Buttons say what they act on, like "Download Gemma 4 E2B" or "Discard notes.txt". Switches, sliders and menus in Settings all have names now.
- Proposed file edits are read as "Added" and "Removed" lines, and code blocks offer their Copy button.
- TUFF tells you when a model has loaded, an answer has finished, changes were applied or something went wrong.

## Keyboard

- The message box has the cursor when chat opens, and Command-L takes you back to it. Command-L did nothing before.
- Tab leaves the message box. Use Option-Tab to type a tab.
- With macOS keyboard navigation on, you can reach and flip every switch, and lists scroll to the control you're on.
- Escape denies an MCP tool, the same as Return. In Report a Bug, Escape cancels and Return opens the form.

## Looks

- Small gray text, accent text and the green "Installed" label are darker in light mode or lighter in dark mode, so they're easier to read.
- TUFF follows Reduce Motion, Increase Contrast and Reduce Transparency in more places.
- Notices are solid, so chat text no longer shows through the message.
- Whole Mac access asks in TUFF's own card, and the last red and orange marks use your accent, as does the typing cursor.
- Notes in the Tools popover are no longer cut off.
- Links to other chats show the chat's title, and tool results follow the zoom level.
- The Current model card shows the right status for online models, and all of it can be clicked.

## Compatibility

Only the app changed. It uses the same engines as 15.1.1, and existing models, chats and settings are preserved.
