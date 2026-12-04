# TUFF 12.1.0

## TUFF's folder can live on another drive

- You can move `~/Library/Application Support/TUFF` to a larger drive, such as an external SSD, and leave a symlink in its place. Before, every model load failed with "TUFF serving directory is unsafe: TUFF" ([#69](https://github.com/tuff-app/TUFF/issues/69)).
- TUFF keeps private files in that folder, such as the token its apps use to reach the shared model host, so two things are required, and TUFF says which one is missing instead of loading:
  - The drive keeps file ownership: APFS or Mac OS Extended, with "Ignore ownership on this volume" turned off in Finder's Get Info. exFAT drives don't keep ownership.
  - Other users can't change TUFF's folder or any folder on the way to it. If one can, TUFF names it.
- If the drive isn't connected, TUFF says which folder it can't reach.

## Compatibility

This release uses the existing inference engines. Models, chats and settings are preserved. The app is ad-hoc signed and not notarized.
