#!/usr/bin/env python3
"""Publish a packaged TUFF release.

    python3 Scripts/release.py 13.2.0              # check and show the plan
    python3 Scripts/release.py 13.2.0 --publish    # do it

This covers everything after packaging: the signed update feed, the push and
tag, the GitHub release, the Homebrew cask, the website links, and the copy of
TUFF on this Mac. Without --publish it only checks and prints what it would
do. Every step is skipped when it's already done, so after a failure fix the
cause and run --publish again.

It expects the tap and website clones next to the main TUFF checkout
(../homebrew-tap and ../tuff-app.github.io), even when run from a worktree.
TUFF_HOMEBREW_TAP and TUFF_SITE override those paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import time
from typing import Callable
import urllib.request


REPOSITORY = "tuff-app/TUFF"
RELEASES = f"https://github.com/{REPOSITORY}/releases"
SEMVER = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
DEFAULT_ROOT = Path(__file__).resolve().parent.parent


class ReleaseError(Exception):
    pass


# Pure helpers, tested in Scripts/test_release.py.

def declared_version(swift_source: str) -> str | None:
    match = re.search(r'static let current\s*=\s*"([^"]+)"', swift_source)
    return match.group(1) if match else None


def version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def notes_problems(text: str) -> list[str]:
    problems = []
    if not text.strip():
        problems.append("the release notes are empty")
    if "—" in text:
        problems.append("the release notes contain an em dash")
    return problems


def site_version(html: str) -> str | None:
    match = re.search(r"releases/download/v([0-9.]+)/TUFF-v\1-macos-arm64\.zip", html)
    return match.group(1) if match else None


def rewrite_site(html: str, version: str) -> str:
    """Point the download button and release notes link at `version`."""
    old = site_version(html)
    if old is None:
        raise ReleaseError("index.html has no TUFF download link")
    if old == version:
        return html
    if version_tuple(old) > version_tuple(version):
        raise ReleaseError(f"index.html already links {old}, newer than {version}")
    escaped = re.escape(old)
    replacements = [
        (rf"releases/download/v{escaped}/TUFF-v{escaped}-macos-arm64\.zip",
         f"releases/download/v{version}/TUFF-v{version}-macos-arm64.zip", True),
        (rf"releases/tag/v{escaped}\b", f"releases/tag/v{version}", True),
        (rf"Version {escaped} release notes", f"Version {version} release notes", False),
    ]
    for pattern, replacement, required in replacements:
        html, count = re.subn(pattern, replacement, html)
        if required and count == 0:
            raise ReleaseError(f"index.html has no link matching {pattern}")
    return html


def catalog_assets(catalog_text: str, version: str) -> set[str]:
    """Files the engine catalog expects to download from this release."""
    prefix = f"{RELEASES}/download/v{version}/"
    names = set()
    for url in re.findall(r"https://[^\"\s]+", catalog_text):
        if url.startswith(prefix):
            names.add(url[len(prefix):])
    return names


def app_processes(ps_output: str) -> list[str]:
    """TUFF windows from `ps -axo pid=,args=`. The background server renames
    itself TUFFServer, so it doesn't match."""
    found = []
    for line in ps_output.splitlines():
        line = line.strip()
        if re.search(r"TUFF\.app/Contents/MacOS/TUFF(\s|$)", line) and "--background" not in line:
            found.append(line.split(None, 1)[0])
    return found


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# Shell helpers.

def run(arguments: list[str], cwd: Path | None = None, check: bool = True,
        stream: bool = False) -> str:
    result = subprocess.run([str(part) for part in arguments], cwd=cwd, text=True,
                            capture_output=not stream)
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise ReleaseError(f"`{' '.join(map(str, arguments))}` failed\n{detail}")
    return (result.stdout or "").strip()


def succeeds(arguments: list[str], cwd: Path | None = None) -> bool:
    return subprocess.run([str(part) for part in arguments], cwd=cwd,
                          capture_output=True).returncode == 0


def git(repo: Path, *arguments: str, check: bool = True) -> str:
    return run(["git", *arguments], cwd=repo, check=check)


def contains(repo: Path, ancestor: str, descendant: str) -> bool:
    return succeeds(["git", "merge-base", "--is-ancestor", ancestor, descendant], cwd=repo)


class Step:
    def __init__(self, title: str, done: bool, action: Callable[[], None]):
        self.title, self.done, self.action = title, done, action


class Release:
    def __init__(self, version: str, root: Path = DEFAULT_ROOT, dist: Path | None = None,
                 engine_assets: Path | None = None, out=print):
        if not SEMVER.fullmatch(version):
            raise ReleaseError("version must be MAJOR.MINOR.PATCH")
        self.version, self.root, self.out = version, root, out
        self.tag = f"v{version}"
        self.dist = (dist or root / "dist" / self.tag).resolve()
        self.engine_assets = engine_assets.resolve() if engine_assets else None
        common = Path(git(root, "rev-parse", "--path-format=absolute", "--git-common-dir"))
        workspace = common.parent.parent
        self.tap = Path(os.environ.get("TUFF_HOMEBREW_TAP", workspace / "homebrew-tap"))
        self.site = Path(os.environ.get("TUFF_SITE", workspace / "tuff-app.github.io"))
        self.installed_app = Path(os.environ.get("TUFF_INSTALLED_APP", "/Applications/TUFF.app"))
        self.archive = self.dist / f"TUFF-{self.tag}-macos-arm64.zip"
        self.checksum = self.dist / f"{self.archive.name}.sha256"
        self.symbols = self.dist / f"TUFF-{self.tag}-symbols"
        self.symbols_zip = self.dist / f"TUFF-{self.tag}-symbols.zip"
        self.appcast = self.dist / "appcast.xml"
        self.catalog = self.dist / "engine-catalog.json"
        self.generator = root / ".build/artifacts/sparkle/Sparkle/bin/generate_appcast"
        self.notes: Path | None = None
        self.head = ""
        self.release_assets: set[str] | None = None

    # Checks. Nothing here changes anything except `git fetch`.

    def problems(self) -> list[str]:
        found: list[str] = []
        version_file = self.root / "Sources/TUFFModelCatalog/TUFFVersion.swift"
        declared = declared_version(version_file.read_text()) if version_file.exists() else None
        if declared != self.version:
            found.append(f"TUFFVersion.swift says {declared}, not {self.version}")

        if git(self.root, "status", "--porcelain", "--untracked-files=no"):
            found.append("this checkout has uncommitted changes; commit the release first")
        git(self.root, "fetch", "--quiet", "origin", "main")
        self.head = git(self.root, "rev-parse", "HEAD")
        if not contains(self.root, "origin/main", self.head):
            found.append("origin/main has commits this checkout doesn't; rebase onto it")
        remote_tag = self.remote_tag()
        if remote_tag and remote_tag != self.head:
            found.append(f"{self.tag} already exists on GitHub at another commit ({remote_tag[:8]})")
        local_tag = git(self.root, "rev-parse", "--verify", "--quiet",
                        f"refs/tags/{self.tag}^{{commit}}", check=False)
        if local_tag and local_tag != self.head:
            found.append(f"local tag {self.tag} points at another commit ({local_tag[:8]})")

        found += self.package_problems()
        found += self.notes_check()
        if not succeeds(["gh", "auth", "status"]):
            found.append("gh isn't signed in (gh auth login)")
        self.release_assets = self.published_assets()
        if self.release_assets is None and not self.appcast_current() and not self.generator.exists():
            found.append("missing the Sparkle appcast tool; run swift package resolve")

        for name, clone in [("Homebrew tap", self.tap), ("website", self.site)]:
            found += self.clone_problems(name, clone)
        index = self.site / "index.html"
        if index.exists():
            try:
                rewrite_site(index.read_text(), self.version)
            except ReleaseError as error:
                found.append(str(error))
        return found

    def package_problems(self) -> list[str]:
        found = []
        if not self.archive.exists():
            return [f"missing {self.archive}; package with Scripts/package_app.sh {self.version} {self.dist}"]
        recorded = self.checksum.read_text().split()[0] if self.checksum.exists() else ""
        if recorded != file_sha256(self.archive):
            found.append(f"{self.checksum.name} doesn't match the archive")
        info = self.dist / "TUFF.app/Contents/Info.plist"
        if info.exists():
            built = plistlib.loads(info.read_bytes()).get("CFBundleShortVersionString")
            if built != self.version:
                found.append(f"dist/TUFF.app is version {built}")
        committed = int(git(self.root, "log", "-1", "--format=%ct", "HEAD"))
        if self.archive.stat().st_mtime < committed:
            found.append("the archive is older than the last commit; package again")
        if not self.symbols.is_dir() and not self.symbols_zip.exists():
            found.append(f"missing {self.symbols.name}")
        if not self.catalog.exists():
            found.append(f"missing {self.catalog}; for an app-only release copy the last "
                         "release's (gh release download vLAST -p engine-catalog.json)")
        elif self.engine_assets and not self.engine_assets.is_dir():
            found.append(f"no engine assets folder at {self.engine_assets}")
        else:
            expected = catalog_assets(self.catalog.read_text(), self.version)
            have = {path.name for path in self.engine_asset_files()}
            missing = sorted(expected - have)
            if missing:
                found.append("the engine catalog points at files from this release that aren't "
                             f"in --engine-assets: {', '.join(missing)}")
        return found

    def notes_check(self) -> list[str]:
        for candidate in [self.dist / "RELEASE_NOTES.md",
                          self.root / "docs" / f"RELEASE_{self.version}_NOTES.md"]:
            if candidate.exists():
                self.notes = candidate
                return notes_problems(candidate.read_text())
        return [f"missing release notes: docs/RELEASE_{self.version}_NOTES.md"]

    def clone_problems(self, name: str, clone: Path) -> list[str]:
        if not (clone / ".git").exists():
            return [f"no {name} clone at {clone}"]
        found = []
        if git(clone, "branch", "--show-current") != "main":
            found.append(f"the {name} clone isn't on main")
        if git(clone, "status", "--porcelain", "--untracked-files=no"):
            found.append(f"the {name} clone has uncommitted changes")
        git(clone, "fetch", "--quiet", "origin", "main")
        if not contains(clone, "HEAD", "origin/main"):
            found.append(f"the {name} clone has commits that aren't on GitHub")
        return found

    # State.

    def remote_tag(self) -> str:
        lines = git(self.root, "ls-remote", "--tags", "origin",
                    f"refs/tags/{self.tag}", f"refs/tags/{self.tag}^{{}}").splitlines()
        refs = {}
        for line in lines:
            sha, _, ref = line.partition("\t")
            refs[ref] = sha
        return refs.get(f"refs/tags/{self.tag}^{{}}") or refs.get(f"refs/tags/{self.tag}", "")

    def published_assets(self) -> set[str] | None:
        result = subprocess.run(["gh", "release", "view", self.tag, "--repo", REPOSITORY,
                                 "--json", "assets"], capture_output=True, text=True)
        if result.returncode != 0:
            return None
        return {asset["name"] for asset in json.loads(result.stdout)["assets"]}

    def appcast_current(self) -> bool:
        return (self.appcast.exists()
                and f"<sparkle:shortVersionString>{self.version}<" in self.appcast.read_text()
                and self.appcast.stat().st_mtime >= self.archive.stat().st_mtime)

    def engine_asset_files(self) -> list[Path]:
        if not self.engine_assets:
            return []
        return sorted(path for path in self.engine_assets.iterdir()
                      if path.suffix in {".tar", ".json"} and path.name != "engine-catalog.json")

    def assets(self) -> list[Path]:
        return [self.appcast, self.catalog, self.archive, self.checksum, self.symbols_zip,
                *self.engine_asset_files()]

    def published_file(self, clone: Path, path: str) -> str:
        return git(clone, "show", f"origin/main:{path}", check=False)

    def installed_version(self) -> str | None:
        info = self.installed_app / "Contents/Info.plist"
        if not info.exists():
            return None
        return plistlib.loads(info.read_bytes()).get("CFBundleShortVersionString")

    def quarantined(self) -> bool:
        return succeeds(["xattr", "-p", "com.apple.quarantine", self.installed_app])

    # Plan.

    def steps(self) -> list[Step]:
        published = self.release_assets is not None
        on_main = contains(self.root, self.head, "origin/main")
        cask = f'version "{self.version}"' in self.published_file(self.tap, "Casks/tuff.rb")
        site = site_version(self.published_file(self.site, "index.html")) == self.version
        installed = self.installed_version() == self.version and not self.quarantined()
        return [
            Step("Sign the update feed (appcast.xml)", published or self.appcast_current(),
                 self.sign_feed),
            Step("Zip the debug symbols", self.symbols_zip.exists(), self.zip_symbols),
            Step(f"Push {self.head[:8]} to main", on_main, self.push_main),
            Step(f"Tag {self.tag}", self.remote_tag() == self.head, self.push_tag),
            Step(f"Create the GitHub release {self.tag}",
                 published and not self.missing_assets(), self.create_release),
            Step("Check the live update feed and checksum", False, self.check_live),
            Step("Pin the Homebrew cask", cask, self.update_cask),
            Step("Update the website links", site, self.update_site),
            Step("Upgrade TUFF on this Mac and clear its quarantine flag", installed,
                 self.upgrade_local),
        ]

    def missing_assets(self) -> list[Path]:
        have = self.release_assets or set()
        return [path for path in self.assets() if path.name not in have]

    # Actions.

    def sign_feed(self):
        run([self.root / "Scripts/generate_update_appcast.sh", self.version, self.dist],
            cwd=self.root, stream=True)

    def zip_symbols(self):
        run(["ditto", "-c", "-k", "--keepParent", self.symbols, self.symbols_zip])

    def push_main(self):
        git(self.root, "push", "origin", f"{self.head}:refs/heads/main")

    def push_tag(self):
        if not git(self.root, "rev-parse", "--verify", "--quiet", f"refs/tags/{self.tag}", check=False):
            git(self.root, "tag", self.tag, self.head)
        git(self.root, "push", "origin", f"refs/tags/{self.tag}")

    def create_release(self):
        if self.release_assets is None:
            run(["gh", "release", "create", self.tag, "--repo", REPOSITORY, "--verify-tag",
                 "--title", f"TUFF {self.version}", "--notes-file", self.notes, *self.assets()])
        else:
            run(["gh", "release", "upload", self.tag, "--repo", REPOSITORY,
                 *self.missing_assets()])
        self.release_assets = self.published_assets()
        if self.missing_assets():
            raise ReleaseError("the release is missing assets: "
                               + ", ".join(path.name for path in self.missing_assets()))

    def check_live(self):
        expected = self.checksum.read_text().split()[0]
        published = fetch(f"{RELEASES}/download/{self.tag}/{self.checksum.name}").split()[0]
        if published != expected:
            raise ReleaseError("the published checksum doesn't match the local archive")
        for _ in range(12):
            feed = fetch(f"{RELEASES}/latest/download/appcast.xml")
            if f"<sparkle:shortVersionString>{self.version}<" in feed:
                return
            time.sleep(5)
        raise ReleaseError(f"the live update feed doesn't offer {self.version} yet")

    def update_cask(self):
        git(self.tap, "pull", "--quiet", "--ff-only", "origin", "main")
        run([sys.executable, self.root / "Scripts/update_homebrew.py", "--cask",
             self.tap / "Casks/tuff.rb", self.version, self.archive])
        git(self.tap, "add", "Casks/tuff.rb")
        git(self.tap, "commit", "--quiet", "-m", f"TUFF {self.version}")
        git(self.tap, "push", "--quiet", "origin", "HEAD:refs/heads/main")

    def update_site(self):
        git(self.site, "pull", "--quiet", "--ff-only", "origin", "main")
        index = self.site / "index.html"
        index.write_text(rewrite_site(index.read_text(), self.version))
        git(self.site, "add", "index.html")
        git(self.site, "commit", "--quiet", "-m", f"TUFF {self.version}")
        git(self.site, "push", "--quiet", "origin", "HEAD:refs/heads/main")

    def upgrade_local(self):
        running = app_processes(run(["ps", "-axo", "pid=,args="]))
        if running:
            self.out("  TUFF is open, so it wasn't upgraded. When it's free, run:\n"
                     "    brew update && brew upgrade --cask tuff\n"
                     f"    python3 Scripts/release.py {self.version} --publish")
            return
        if not succeeds(["brew", "list", "--cask", "tuff"]):
            self.out("  TUFF isn't installed with Homebrew here; skipped.")
            return
        run(["brew", "update", "--quiet"], stream=True)
        if self.installed_version() != self.version:
            run(["brew", "upgrade", "--cask", "tuff"], stream=True)
        if self.installed_version() != self.version:
            raise ReleaseError(f"{self.installed_app} is still {self.installed_version()}")
        download = Path(run(["brew", "--cache", "--cask", "tuff"]))
        if download.exists() and file_sha256(download) != file_sha256(self.archive):
            raise ReleaseError("Homebrew's download doesn't match the released archive")
        # Homebrew quarantines every install, and an unnotarized app then
        # shows macOS's malware warning. This is our own checked build.
        run(["xattr", "-dr", "com.apple.quarantine", self.installed_app])
        run(["codesign", "--verify", "--deep", "--strict", self.installed_app])

    # Driver.

    def execute(self, publish: bool) -> int:
        problems = self.problems()
        if problems:
            self.out(f"Can't release {self.version} yet:")
            for problem in problems:
                self.out(f"  - {problem}")
            return 1
        steps = self.steps()
        self.out(f"TUFF {self.version} from {self.head[:8]}, notes {self.notes}")
        for step in steps:
            self.out(f"  [{'done' if step.done else 'todo'}] {step.title}")
        if not publish:
            self.out("Nothing changed. Run again with --publish after Rex says go.")
            return 0
        for step in steps:
            if step.done:
                continue
            self.out(f"-> {step.title}")
            step.action()
        self.out(f"Released: {RELEASES}/tag/{self.tag}")
        self.out("Next: Scripts/dev_cleanup.sh --check, and remove this release's .build and dist "
                 "when you're done with them.")
        return 0


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "tuff-release-check"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version")
    parser.add_argument("--dist", type=Path, help="package folder (default dist/vVERSION)")
    parser.add_argument("--engine-assets", type=Path,
                        help="folder with this release's engine .tar and .json files")
    parser.add_argument("--publish", action="store_true", help="actually publish")
    arguments = parser.parse_args()
    try:
        release = Release(arguments.version, dist=arguments.dist,
                          engine_assets=arguments.engine_assets)
        return release.execute(arguments.publish)
    except ReleaseError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
