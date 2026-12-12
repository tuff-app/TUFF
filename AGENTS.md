# Notes for coding agents

This file is for any agent working on TUFF: Claude Code, Codex, Antigravity
or anything else. `CLAUDE.md` points here, so there's one copy.
[CONTRIBUTING.md](CONTRIBUTING.md) covers building and testing, and
[How TUFF works](docs/HOW_TUFF_WORKS.md) maps the code.

## Ground rules

- Ask Rex before anything other people can see: pushing, releasing, posting
  or editing issues, discussions and comments. A yes covers what it was for,
  not the next thing.
- The engine is exact. A speedup has to give the same text as plain decoding
  of the 4-bit model with the same seed. Exact speedups are on by default and
  have an off switch. Don't add approximate ones.
- Commits have no AI co-author or session trailers.
- Check behaviour changes in the running app, not only in tests.
- Write docs, release notes and comments plainly, in Rex's voice: first
  person, short, no em dashes, nothing beyond what was measured.
- Leave the Mac as you found it. The only lasting change from a release is the
  newer TUFF in /Applications. Test builds use a fixture bundle id and a
  scratch home, and `Scripts/dev_cleanup.sh --check` lists anything left over.

## Working alongside other agents

Several agents often work on this Mac at once.

- Before touching the main checkout, run `git status` and `git worktree list`.
  If there are changes you didn't make, work in your own worktree
  (`git worktree add`), and never stash, reset or commit someone else's work.
- The GPU is shared. Say so before timing or benchmarking, because a second
  GPU job skews both results.
- Before pushing to main, check that nobody else is partway through a
  release.

## Releasing

Releases are small and frequent. The same steps apply whichever agent does
them.

1. Bump `Sources/TUFFModelCatalog/TUFFVersion.swift`, write the notes in
   `docs/RELEASE_X_NOTES.md`, and commit.
2. `Scripts/check.sh --source-only`.
3. Get an independent review of the diff from a different agent than the one
   that wrote it, for bugs and vulnerabilities. Fix what it finds and repeat
   until it's clean.
4. Package. For an app-only release, reuse the last release's engine catalog:

   ```sh
   gh release download vLAST --repo tuff-app/TUFF -p engine-catalog.json -D dist/vX
   TUFF_ENGINE_CATALOG_PATH=dist/vX/engine-catalog.json Scripts/package_app.sh X dist/vX
   ```

   For an engine release, build the changed families with
   `Scripts/package_engines.sh`, put their entries into a copy of the last
   catalog (same publisher key), package the app with it, and pass the engine
   folder to the release script with `--engine-assets`.
5. `python3 Scripts/test_packaging.py --app dist/vX/TUFF.app` and
   `python3 Scripts/test_updater_fixtures.py --app dist/vX/TUFF.app`.
6. `python3 Scripts/release.py X` checks everything and prints the plan
   without changing anything. Show Rex and wait for a go.
7. `python3 Scripts/release.py X --publish` signs the update feed, pushes,
   tags, creates the GitHub release, pins the Homebrew cask, updates the
   website links, upgrades TUFF on this Mac and clears its quarantine flag.
   If a step fails, fix it and run the same command again. A step is skipped
   only when what's published matches the local files byte for byte. The
   package must come from the commit being released: `package_app.sh` stamps
   the commit into the app, and the script refuses anything else.
8. Remove the release's `.build`, `dist` and any worktree, and run
   `Scripts/dev_cleanup.sh --check`.

To withdraw or fix a bad release, see
[RELEASE_RECOVERY.md](docs/RELEASE_RECOVERY.md).

### Signing and the macOS warning

TUFF is ad-hoc signed and not notarized, because there's no paid Apple
developer account.

- **Website downloads:** macOS shows its "can't verify this app" warning on
  the first launch.
- **In-app updates:** Sparkle checks each update's EdDSA signature and clears
  the quarantine flag, so updating from inside the app shows no warning.
- **Homebrew:** Homebrew marks every install and upgrade as quarantined, which
  brings the warning back. The release script clears the flag on Rex's Mac
  only when the installed app's code signature hash matches the released
  archive's. The cask doesn't do this for other people.

Don't change the signing or quarantine setup without asking Rex.
