# TUFF 11.8.0

## File edits you can review

- The Files popover has a **File edits** setting for the workspace: Read Only,
  Review Changes, or Apply Immediately. It replaces the old "Write and edit
  files" switch, and Read Only is the default.
- In Review Changes, the model's writes and edits become proposals. A card
  under the answer shows each file's diff, with Apply and Discard for each file
  and for all of them. A proposal only applies if the file is still the one the
  model read; if it changed on disk, TUFF says so and leaves it alone.
- The composer shows the chosen workspace by name while file access is on.

## Whole Mac

- **Whole Mac** is a new workspace choice. It asks for confirmation, then lets
  the model search with Spotlight and read any file TUFF has permission to open.
  It starts in Read Only. Commands are not available with Whole Mac.

## Search

- File search lists files whose names match before passages from inside files,
  with exact name matches first.

The inference engines are unchanged. The app is ad-hoc signed.
