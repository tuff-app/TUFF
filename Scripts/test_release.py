#!/usr/bin/env python3
"""Model-free tests for Scripts/release.py, using local Git remotes and a fake gh."""

import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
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

# Release state lives in FAKE_GH_STATE as {tag: {asset name: sha256}}.
FAKE_GH = r"""#!/usr/bin/env python3
import hashlib, json, os, sys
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
            found.append(Path(item))
    return found
if args[:2] == ["auth", "status"]:
    sys.exit(0)
if args[:2] == ["release", "view"]:
    if args[2] not in data:
        sys.exit(1)
    assets = [{"name": name, "digest": "sha256:" + digest}
              for name, digest in data[args[2]].items()]
    print(json.dumps({"assets": assets}))
    sys.exit(0)
if args[:2] in (["release", "create"], ["release", "upload"]):
    release = data.setdefault(args[2], {})
    for path in files(args[3:]):
        release[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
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
        with self.assertRaises(release.ReleaseError):
            release.rewrite_site(SITE.replace("1.2.2", "1.2.20"), "1.2.3")

    def test_each_site_link_moves_on_its_own(self):
        half = SITE.replace("download/v1.2.2/TUFF-v1.2.2", "download/v1.2.3/TUFF-v1.2.3")
        self.assertIn("releases/tag/v1.2.3", release.rewrite_site(half, "1.2.3"))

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


def signed_app(folder: Path, version: str, marker: str) -> Path:
    """A tiny ad-hoc signed TUFF.app."""
    app = folder / "TUFF.app"
    (app / "Contents/MacOS").mkdir(parents=True)
    (app / "Contents/Info.plist").write_bytes(plistlib.dumps({
        "CFBundleIdentifier": "com.example.tuff-release-test", "CFBundleExecutable": "TUFF",
        "CFBundleShortVersionString": version, "CFBundleVersion": version, "Marker": marker}))
    shutil.copy("/usr/bin/true", app / "Contents/MacOS/TUFF")
    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", app],
                   check=True, capture_output=True)
    return app


class QuarantineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        (self.base / "build").mkdir()
        built = signed_app(self.base / "build", "1.2.3", "released")
        self.dist = self.base / "dist"
        self.dist.mkdir()
        self.archive = self.dist / "TUFF-v1.2.3-macos-arm64.zip"
        subprocess.run(["ditto", "-c", "-k", "--keepParent", built, self.archive], check=True)
        self.installed = self.base / "Applications"
        self.installed.mkdir()

    def make_release(self):
        item = release.Release.__new__(release.Release)
        item.archive, item.installed_app, item.version = self.archive, self.installed / "TUFF.app", "1.2.3"
        return item

    def quarantine(self, app):
        subprocess.run(["xattr", "-w", "com.apple.quarantine", "0081;00000000;Test;", app], check=True)

    def is_quarantined(self, app):
        return release.succeeds(["xattr", "-p", "com.apple.quarantine", app])

    def test_released_app_is_unquarantined(self):
        subprocess.run(["ditto", "-x", "-k", self.archive, self.installed], check=True)
        app = self.installed / "TUFF.app"
        self.quarantine(app)
        self.make_release().clear_quarantine()
        self.assertFalse(self.is_quarantined(app))

    def test_other_app_with_the_same_version_stays_quarantined(self):
        app = signed_app(self.installed, "1.2.3", "something else")
        self.quarantine(app)
        with self.assertRaises(release.ReleaseError):
            self.make_release().clear_quarantine()
        self.assertTrue(self.is_quarantined(app))

    def test_modified_app_stays_quarantined(self):
        subprocess.run(["ditto", "-x", "-k", self.archive, self.installed], check=True)
        app = self.installed / "TUFF.app"
        (app / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable": "TUFF"}))
        self.quarantine(app)
        with self.assertRaises(release.ReleaseError):
            self.make_release().clear_quarantine()
        self.assertTrue(self.is_quarantined(app))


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
        self.state = self.base / "gh-state.json"
        environment = {
            "PATH": f"{bin_directory}:{os.environ['PATH']}",
            "FAKE_GH_STATE": str(self.state),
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
        generator = self.root / ".build/artifacts/sparkle/Sparkle/bin/generate_appcast"
        generator.parent.mkdir(parents=True)
        self.write_tool(generator, "#!/bin/sh\n")

        self.tap = self.make_repo("homebrew-tap", {"Casks/tuff.rb": CASK})
        self.commit(self.tap, "TUFF 1.2.2", push=True)
        self.site = self.make_repo("tuff-app.github.io", {"index.html": SITE})
        self.commit(self.site, "TUFF 1.2.2", push=True)
        self.dist = self.package("1.2.3", self.head)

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

    def package(self, version, commit):
        dist = self.root / "dist" / f"v{version}"
        shutil.rmtree(dist, ignore_errors=True)
        (dist / "TUFF.app/Contents").mkdir(parents=True)
        info = plistlib.dumps({"CFBundleShortVersionString": version, "CFBundleVersion": version,
                               "TUFFSourceCommit": commit})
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
        def fake_fetch(url):
            self.assertTrue(url.endswith("/latest/download/appcast.xml"), url)
            return (self.dist / "appcast.xml").read_bytes()

        lines = []
        with patch.object(release, "fetch", fake_fetch):
            result = release.Release("1.2.3", root=self.root, dist=self.dist,
                                     out=lines.append, **options).execute(publish)
        return result, "\n".join(lines)

    def gh_log(self):
        path = self.base / "gh-log.txt"
        return path.read_text() if path.exists() else ""

    def published(self):
        return json.loads(self.state.read_text())["v1.2.3"]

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
        self.assertEqual(sorted(self.published()), sorted([
            "appcast.xml", "engine-catalog.json", "TUFF-v1.2.3-macos-arm64.zip",
            "TUFF-v1.2.3-macos-arm64.zip.sha256", "TUFF-v1.2.3-symbols.zip"]))
        cask = self.remote_file(self.tap, "Casks/tuff.rb")
        self.assertIn('version "1.2.3"', cask)
        self.assertIn(release.file_sha256(self.dist / "TUFF-v1.2.3-macos-arm64.zip"), cask)
        self.assertIn("releases/tag/v1.2.3", self.remote_file(self.site, "index.html"))
        self.assertIn("TUFF 1.2.3", self.git(self.tap, "log", "-1", "--format=%s"))
        self.assertIn("isn't installed with Homebrew", output)

        # Running it again only repeats the live check and the local install.
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 0, output)
        self.assertEqual(output.count("[todo]"), 2, output)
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

    def test_package_from_another_commit_is_refused(self):
        self.dist = self.package("1.2.3", self.git(self.root, "rev-parse", "HEAD~1"))
        result, output = self.run_release(publish=False)
        self.assertEqual(result, 1)
        self.assertIn("the package was built from", output)
        self.dist = self.package("1.2.3", self.head + "-modified")
        self.assertIn("the package was built from", self.run_release(publish=False)[1])

    def test_package_with_another_version_is_refused(self):
        self.dist = self.package("1.2.3", self.head)
        archive = self.dist / "TUFF-v1.2.3-macos-arm64.zip"
        with zipfile.ZipFile(archive, "w") as package:
            package.writestr("TUFF.app/Contents/Info.plist", plistlib.dumps(
                {"CFBundleShortVersionString": "1.2.2", "CFBundleVersion": "1.2.2",
                 "TUFFSourceCommit": self.head}))
        (self.dist / f"{archive.name}.sha256").write_text(f"{release.file_sha256(archive)}  x\n")
        result, output = self.run_release(publish=False)
        self.assertEqual(result, 1)
        self.assertIn("CFBundleShortVersionString is 1.2.2", output)

    def test_tag_on_another_commit_is_refused(self):
        self.git(self.root, "tag", "v1.2.3", "HEAD~1")
        self.git(self.root, "push", "-q", "origin", "v1.2.3")
        self.git(self.root, "tag", "-d", "v1.2.3")
        result, output = self.run_release(publish=False)
        self.assertEqual(result, 1)
        self.assertIn("already exists on GitHub at another commit", output)

    def test_partial_release_without_a_feed_is_finished(self):
        archive = self.dist / "TUFF-v1.2.3-macos-arm64.zip"
        self.state.write_text(json.dumps({"v1.2.3": {archive.name: release.file_sha256(archive)}}))
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 0, output)
        self.assertIn("release upload", self.gh_log())
        self.assertTrue((self.dist / "appcast.xml").exists())
        self.assertEqual(len(self.published()), 5)

    def test_published_file_that_differs_is_refused(self):
        archive = self.dist / "TUFF-v1.2.3-macos-arm64.zip"
        self.state.write_text(json.dumps({"v1.2.3": {archive.name: "0" * 64}}))
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 1)
        self.assertIn(f"the release's {archive.name} differs", output)

    def test_cask_with_the_wrong_checksum_is_fixed(self):
        (self.tap / "Casks/tuff.rb").write_text(CASK.replace('version "1.2.2"', 'version "1.2.3"'))
        self.commit(self.tap, "wrong checksum", push=True)
        result, output = self.run_release(publish=False)
        self.assertIn("[todo] Pin the Homebrew cask", output)
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 0, output)
        self.assertIn(release.file_sha256(self.dist / "TUFF-v1.2.3-macos-arm64.zip"),
                      self.remote_file(self.tap, "Casks/tuff.rb"))

    def test_failed_tap_push_is_retried(self):
        subprocess.run([sys.executable, str(self.root / "Scripts/update_homebrew.py"), "--cask",
                        str(self.tap / "Casks/tuff.rb"), "1.2.3",
                        str(self.dist / "TUFF-v1.2.3-macos-arm64.zip")], check=True,
                       capture_output=True)
        self.commit(self.tap, "TUFF 1.2.3")
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 0, output)
        self.assertIn('version "1.2.3"', self.remote_file(self.tap, "Casks/tuff.rb"))
        self.assertEqual(self.git(self.tap, "rev-list", "--count", "origin/main"), "2")

    def test_half_updated_site_is_finished(self):
        (self.site / "index.html").write_text(
            SITE.replace("download/v1.2.2/TUFF-v1.2.2", "download/v1.2.3/TUFF-v1.2.3"))
        self.commit(self.site, "download link only", push=True)
        result, output = self.run_release(publish=False)
        self.assertIn("[todo] Update the website links", output)
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 0, output)
        published = self.remote_file(self.site, "index.html")
        self.assertIn("releases/tag/v1.2.3", published)
        self.assertNotIn("1.2.2", published)

    def test_unpushed_commits_touching_other_files_are_refused(self):
        (self.tap / "README.md").write_text("changed")
        self.commit(self.tap, "TUFF 1.2.3")
        (self.tap / "README.md").unlink()
        self.commit(self.tap, "TUFF 1.2.3")
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 1)
        self.assertIn("Homebrew tap clone has commits", output)

    def test_symbols_zip_without_its_folder_is_uploaded(self):
        symbols = self.dist / "TUFF-v1.2.3-symbols"
        subprocess.run(["ditto", "-c", "-k", "--keepParent", symbols,
                        self.dist / "TUFF-v1.2.3-symbols.zip"], check=True)
        shutil.rmtree(symbols)
        result, output = self.run_release(publish=True)
        self.assertEqual(result, 0, output)
        self.assertIn("TUFF-v1.2.3-symbols.zip", self.published())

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
        self.assertIn("gemma-1.2.3.tar", self.published())
        self.assertIn("gemma-1.2.3.json", self.published())
        self.assertEqual(release.file_sha256(self.dist / "engine-catalog.json"),
                         self.published()["engine-catalog.json"])


if __name__ == "__main__":
    unittest.main()
