#!/usr/bin/env python3
"""Model-free tests for Scripts/release.py, using local Git remotes and a fake gh."""

import io
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import release


SCRIPTS = Path(__file__).resolve().parent

SITE = """<a class="download-button" href="https://github.com/tuff-app/TUFF/releases/download/v1.2.2/TUFF-v1.2.2-macos-arm64.zip">Download TUFF</a>
<a href="https://github.com/tuff-app/TUFF/releases/tag/v1.2.2">Version 1.2.2 release notes</a>
"""

CASK = """cask "tuff" do
  version "1.2.2"
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"

  url "https://github.com/tuff-app/TUFF/releases/download/v#{version}/TUFF-v#{version}-macos-arm64.zip"
  app "TUFF.app"
end
"""

FAKE_GH = r"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
state = Path(os.environ["FAKE_GH_STATE"])
data = json.loads(state.read_text()) if state.exists() else {}
args = sys.argv[1:]
with open(os.environ["FAKE_GH_LOG"], "a") as log:
    log.write(" ".join(args) + "\n")
def files(rest):
    found, skip = [], False
    for item in rest:
        if skip:
            skip = False
        elif item in ("--repo", "--title", "--notes-file"):
            skip = True
        elif not item.startswith("--"):
            found.append(os.path.basename(item))
    return found
if args[:2] == ["auth", "status"]:
    sys.exit(0)
if args[:2] == ["release", "view"]:
    if args[2] not in data:
        sys.exit(1)
    print(json.dumps({"assets": [{"name": name} for name in data[args[2]]]}))
    sys.exit(0)
if args[:2] in (["release", "create"], ["release", "upload"]):
    data.setdefault(args[2], []).extend(files(args[3:]))
    state.write_text(json.dumps(data))
    sys.exit(0)
sys.exit(2)
"""

FAKE_APPCAST = """#!/bin/bash
printf '<rss><sparkle:shortVersionString>%s</sparkle:shortVersionString></rss>\\n' "$1" > "$2/appcast.xml"
"""


class PureHelperTests(unittest.TestCase):
    def test_site_links_move_to_the_new_version(self):
        updated = release.rewrite_site(SITE, "1.2.3")
        self.assertNotIn("1.2.2", updated)
        self.assertIn("releases/download/v1.2.3/TUFF-v1.2.3-macos-arm64.zip", updated)
        self.assertIn("releases/tag/v1.2.3", updated)
        self.assertIn("Version 1.2.3 release notes", updated)
        self.assertEqual(release.rewrite_site(updated, "1.2.3"), updated)

    def test_site_never_moves_backwards_or_guesses(self):
        with self.assertRaises(release.ReleaseError):
            release.rewrite_site(SITE, "1.2.1")
        with self.assertRaises(release.ReleaseError):
            release.rewrite_site("<p>no links</p>", "1.2.3")
        # 1.2.2 must not match inside 1.2.20.
        self.assertEqual(release.site_version(SITE.replace("1.2.2", "1.2.20")), "1.2.20")

    def test_catalog_assets_only_counts_this_release(self):
        catalog = json.dumps({"engines": [
            {"url": "https://github.com/tuff-app/TUFF/releases/download/v1.2.3/gemma-affine-1.2.3.tar"},
            {"url": "https://github.com/tuff-app/TUFF/releases/download/v1.2.2/qwen-1.2.2.tar"},
        ]})
        self.assertEqual(release.catalog_assets(catalog, "1.2.3"), {"gemma-affine-1.2.3.tar"})

    def test_open_app_is_found_but_background_server_is_not(self):
        ps = ("  101 /Applications/TUFF.app/Contents/MacOS/TUFF\n"
              "  102 TUFFServer --background\n"
              "  103 /Applications/TUFF.app/Contents/MacOS/TUFF --background\n"
              "  104 /Applications/TUFF.app/Contents/Resources/bin/tuff serve\n")
        self.assertEqual(release.app_processes(ps), ["101"])

    def test_version_and_notes(self):
        self.assertEqual(release.declared_version('static let current = "13.1.1"'), "13.1.1")
        self.assertEqual(release.notes_problems("- Fixed it."), [])
        self.assertEqual(len(release.notes_problems("Fixed — it")), 1)
        self.assertEqual(len(release.notes_problems("  \n")), 1)


class WorkspaceTests(unittest.TestCase):
    """A TUFF checkout, tap and site with local bare remotes."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        bin_directory = self.base / "bin"
        bin_directory.mkdir()
        self.write_tool(bin_directory / "gh", FAKE_GH)
        self.write_tool(bin_directory / "brew", "#!/bin/sh\nexit 1\n")
        environment = {
            "PATH": f"{bin_directory}:{os.environ['PATH']}",
            "FAKE_GH_STATE": str(self.base / "gh-state.json"),
            "FAKE_GH_LOG": str(self.base / "gh-log.txt"),
            "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.invalid",
            "TUFF_INSTALLED_APP": str(self.base / "Applications/TUFF.app"),
        }
        patcher = patch.dict(os.environ, environment)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.workspace = self.base / "workspace"
        self.workspace.mkdir()

        self.root = self.make_repo("TUFF", {
            "Sources/TUFFModelCatalog/TUFFVersion.swift": 'static let current = "1.2.2"\n',
        })
        scripts = self.root / "Scripts"
        scripts.mkdir()
        shutil.copy(SCRIPTS / "update_homebrew.py", scripts / "update_homebrew.py")
        self.write_tool(scripts / "generate_update_appcast.sh", FAKE_APPCAST)
        self.commit(self.root, "TUFF 1.2.2", push=True)
        (self.root / "Sources/TUFFModelCatalog/TUFFVersion.swift").write_text(
            'static let current = "1.2.3"\n')
        self.commit(self.root, "TUFF 1.2.3")
        self.head = self.git(self.root, "rev-parse", "HEAD")

        self.tap = self.make_repo("homebrew-tap", {"Casks/tuff.rb": CASK})
        self.commit(self.tap, "TUFF 1.2.2", push=True)
        self.site = self.make_repo("tuff-app.github.io", {"index.html": SITE})
        self.commit(self.site, "TUFF 1.2.2", push=True)
        self.dist = self.package("1.2.3")
        generator = self.root / ".build/artifacts/sparkle/Sparkle/bin/generate_appcast"
        generator.parent.mkdir(parents=True)
        self.write_tool(generator, "#!/bin/sh\n")

    # Helpers.

    def write_tool(self, path, text):
        path.write_text(text)
        path.chmod(0o755)

    def git(self, repo, *arguments):
        return subprocess.run(["git", *arguments], cwd=repo, check=True,
                              capture_output=True, text=True).stdout.strip()

    def make_repo(self, name, files):
        remote = self.base / "remotes" / f"{name}.git"
        remote.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", remote], check=True)
        repo = self.workspace / name
        subprocess.run(["git", "init", "-q", "-b", "main", repo], check=True)
        self.git(repo, "remote", "add", "origin", str(remote))
        for path, text in files.items():
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text(text)
        return repo

    def commit(self, repo, message, push=False):
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "-q", "-m", message)
        if push:
            self.git(repo, "push", "-q", "-u", "origin", "main")

    def remote_file(self, repo, path):
        self.git(repo, "fetch", "-q", "origin")
        return self.git(repo, "show", f"origin/main:{path}")

    def package(self, version):
        dist = self.root / "dist" / f"v{version}"
        (dist / "TUFF.app/Contents").mkdir(parents=True)
        info = plistlib.dumps({"CFBundleShortVersionString": version, "CFBundleVersion": version})
        (dist / "TUFF.app/Contents/Info.plist").write_bytes(info)
        archive = dist / f"TUFF-v{version}-macos-arm64.zip"
        with zipfile.ZipFile(archive, "w") as package:
            package.writestr("TUFF.app/Contents/Info.plist", info)
        (dist / f"{archive.name}.sha256").write_text(
            f"{release.file_sha256(archive)}  {archive.name}\n")
        (dist / f"TUFF-v{version}-symbols").mkdir()
        (dist / f"TUFF-v{version}-symbols/TUFF").write_text("symbols")
        (dist / "engine-catalog.json").write_text(json.dumps({"engines": [
            {"url": "https://github.com/tuff-app/TUFF/releases/download/v1.2.2/gemma-1.2.2.tar"}]}))
        (dist / "RELEASE_NOTES.md").write_text("- Made it better.\n")
        return dist

    def run_release(self, publish, **options):
        output = io.StringIO()
        checksum = (self.dist / f"TUFF-v1.2.3-macos-arm64.zip.sha256").read_text()

        def fake_fetch(url):
            return checksum if url.endswith(".sha256") else "<sparkle:shortVersionString>1.2.3</"

        lines = []
        with patch.object(release, "fetch", fake_fetch):
            result = release.Release("1.2.3", root=self.root, dist=self.dist,
                                     out=lines.append, **options).execute(publish)
        return result, "\n".join(lines)

    def gh_log(self):
        path = self.base / "gh-log.txt"
        return path.read_text() if path.exists() else ""

    # Tests.

    def test_dry_run_plans_everything_and_changes_nothing(self):
        result, output = self.run_release(publish=False)
        self.assertEqual(result, 0, output)
        self.assertEqual(output.count("[todo]"), 9, output)
        self.assertNotIn("release create", self.gh_log())
        self.assertNotEqual(self.git(self.root, "rev-parse", "origin/main"), self.head)
        self.assertFalse((self.dist / "appcast.xml").exists())

    def test_publish_does_every_step_once(self):
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 0, output)
        self.git(self.root, "fetch", "-q", "origin", "--tags")
        self.assertEqual(self.git(self.root, "rev-parse", "origin/main"), self.head)
        self.assertEqual(self.git(self.root, "rev-parse", "v1.2.3^{commit}"), self.head)
        assets = json.loads((self.base / "gh-state.json").read_text())["v1.2.3"]
        self.assertEqual(sorted(assets), sorted([
            "appcast.xml", "engine-catalog.json", "TUFF-v1.2.3-macos-arm64.zip",
            "TUFF-v1.2.3-macos-arm64.zip.sha256", "TUFF-v1.2.3-symbols.zip"]))
        self.assertIn('version "1.2.3"', self.remote_file(self.tap, "Casks/tuff.rb"))
        self.assertIn("releases/tag/v1.2.3", self.remote_file(self.site, "index.html"))
        self.assertIn("TUFF 1.2.3", self.git(self.tap, "log", "-1", "--format=%s"))
        self.assertIn("isn't installed with Homebrew", output)

        # Running it again only repeats the live check.
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 0, output)
        self.assertEqual(output.count("[todo]"), 2, output)  # live check, local install
        self.assertEqual(self.gh_log().count("release create"), 1)

    def test_problems_block_publishing(self):
        (self.dist / "RELEASE_NOTES.md").write_text("Better — faster\n")
        (self.root / "Sources/TUFFModelCatalog/TUFFVersion.swift").write_text("changed\n")
        (self.dist / "engine-catalog.json").write_text(json.dumps({"engines": [
            {"url": "https://github.com/tuff-app/TUFF/releases/download/v1.2.3/gemma-1.2.3.tar"}]}))
        self.git(self.site, "commit", "-q", "--allow-empty", "-m", "local only")
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 1)
        for expected in ["uncommitted changes", "em dash", "gemma-1.2.3.tar",
                         "website clone has commits", "TUFFVersion.swift says"]:
            self.assertIn(expected, output)
        self.assertEqual(self.gh_log().count("release create"), 0)
        self.assertNotEqual(self.git(self.root, "rev-parse", "origin/main"), self.head)

    def test_tag_on_another_commit_is_refused(self):
        self.git(self.root, "tag", "v1.2.3", "HEAD~1")
        self.git(self.root, "push", "-q", "origin", "v1.2.3")
        self.git(self.root, "tag", "-d", "v1.2.3")
        result, output = self.run_release(publish=False)
        self.assertEqual(result, 1)
        self.assertIn("already exists on GitHub at another commit", output)

    def test_engine_assets_are_uploaded(self):
        engines = self.base / "engines"
        engines.mkdir()
        (engines / "gemma-1.2.3.tar").write_text("tar")
        (engines / "gemma-1.2.3.json").write_text("{}")
        (engines / "engine-catalog.json").write_text("{}")
        (self.dist / "engine-catalog.json").write_text(json.dumps({"engines": [
            {"url": "https://github.com/tuff-app/TUFF/releases/download/v1.2.3/gemma-1.2.3.tar"}]}))
        result, output = self.run_release(publish=True, engine_assets=engines)
        self.assertEqual(result, 0, output)
        assets = json.loads((self.base / "gh-state.json").read_text())["v1.2.3"]
        self.assertIn("gemma-1.2.3.tar", assets)
        self.assertIn("gemma-1.2.3.json", assets)
        self.assertEqual(assets.count("engine-catalog.json"), 1)


if __name__ == "__main__":
    unittest.main()
