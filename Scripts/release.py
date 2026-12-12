#!/usr/bin/env python3
"""Publish a packaged TUFF release.

    python3 Scripts/release.py 13.2.0              # check and show the plan
    python3 Scripts/release.py 13.2.0 --publish    # do it

This covers everything after packaging: the signed update feed, the push and
tag, the GitHub release, the Homebrew cask, the website links, and the copy of
TUFF on this Mac. Without --publish it only checks and prints what it would
do. A step counts as done only when what's published matches the local files
byte for byte, so after a failure fix the cause and run --publish again.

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
import tempfile
import time
from typing import Callable
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import update_homebrew  # noqa: E402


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


SITE_LINKS = [
    # (pattern with the version as group 1, replacement template, required)
    (r"github\.com/tuff-app/TUFF/releases/download/v([0-9.]+)/TUFF-v\1-macos-arm64\.zip",
     "github.com/tuff-app/TUFF/releases/download/v{v}/TUFF-v{v}-macos-arm64.zip", True),
    (r"github\.com/tuff-app/TUFF/releases/tag/v([0-9.]+)\b",
     "github.com/tuff-app/TUFF/releases/tag/v{v}", True),
    (r"Version ([0-9.]+) release notes", "Version {v} release notes", False),
]


def rewrite_site(html: str, version: str) -> str:
    """Point the download button and the release notes link at `version`.
    Each link is checked and moved on its own."""
    for pattern, template, required in SITE_LINKS:
        found = re.findall(pattern, html)
        if required and not found:
            raise ReleaseError(f"index.html has no link matching {pattern}")
        for old in found:
            if SEMVER.fullmatch(old) and version_tuple(old) > version_tuple(version):
                raise ReleaseError(f"index.html already links {old}, newer than {version}")
        html = re.sub(pattern, template.format(v=version), html)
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


def code_directory_hash(app: Path) -> str:
    """Verify an app's signature and return its CDHash. The signature seals
    Info.plist, resources and nested code, so two bundles that both verify with
    the same CDHash have the same contents."""
    run(["codesign", "--verify", "--deep", "--strict", app])
    details = subprocess.run(["codesign", "-d", "--verbose=4", str(app)],
                             capture_output=True, text=True)
    match = re.search(r"^CDHash=([0-9a-f]+)$", details.stderr, re.M)
    if not match:
        raise ReleaseError(f"no code signature hash for {app}")
    return match.group(1)


# Shell helpers.

def run(arguments: list, cwd: Path | None = None, check: bool = True,
        stream: bool = False) -> str:
    result = subprocess.run([str(part) for part in arguments], cwd=cwd, text=True,
                            capture_output=not stream)
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise ReleaseError(f"`{' '.join(map(str, arguments))}` failed\n{detail}")
    return (result.stdout or "").strip()


def succeeds(arguments: list, cwd: Path | None = None) -> bool:
    return subprocess.run([str(part) for part in arguments], cwd=cwd,
                          capture_output=True).returncode == 0


def git(repo: Path, *arguments: str, check: bool = True) -> str:
    return run(["git", *arguments], cwd=repo, check=check)


def contains(repo: Path, ancestor: str, descendant: str) -> bool:
    return succeeds(["git", "merge-base", "--is-ancestor", ancestor, descendant], cwd=repo)


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "tuff-release-check"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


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
        # name -> sha256 of the GitHub release's assets, None before it exists.
        self.release_assets: dict[str, str] | None = None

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

        if not succeeds(["gh", "auth", "status"]):
            found.append("gh isn't signed in (gh auth login)")
        self.release_assets = self.published_assets()
        found += self.package_problems()
        found += self.notes_check()
        found += self.release_problems()

        for name, clone, path in [("Homebrew tap", self.tap, "Casks/tuff.rb"),
                                  ("website", self.site, "index.html")]:
            found += self.clone_problems(name, clone, path)
        index = self.site / "index.html"
        if index.exists():
            try:
                rewrite_site(index.read_text(), self.version)
            except ReleaseError as error:
                found.append(str(error))
        return found

    def package_problems(self) -> list[str]:
        if not self.archive.exists():
            return [f"missing {self.archive}; package with Scripts/package_app.sh {self.version} {self.dist}"]
        found = []
        recorded = self.checksum.read_text().split()[0] if self.checksum.exists() else ""
        if recorded != file_sha256(self.archive):
            found.append(f"{self.checksum.name} doesn't match the archive")
        try:
            with zipfile.ZipFile(self.archive) as package:
                info = plistlib.loads(package.read("TUFF.app/Contents/Info.plist"))
        except (KeyError, zipfile.BadZipFile, plistlib.InvalidFileException):
            return found + [f"{self.archive.name} has no readable TUFF.app/Contents/Info.plist"]
        for key in ["CFBundleShortVersionString", "CFBundleVersion"]:
            if info.get(key) != self.version:
                found.append(f"the packaged app's {key} is {info.get(key)}, not {self.version}")
        # Once the archive is published, it's the release whatever it was built
        # from. Before that it has to come from exactly this commit.
        if not self.is_published(self.archive):
            built_from = info.get("TUFFSourceCommit")
            if built_from != self.head:
                found.append(f"the package was built from {built_from or 'an unknown commit'}, "
                             f"not {self.head[:8]}; package again")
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

    def release_problems(self) -> list[str]:
        """A partly published release is only resumed when what's already up
        matches the local files."""
        found = []
        published = self.release_assets or {}
        if "appcast.xml" in published and not self.is_published(self.appcast):
            found.append("the release's appcast.xml differs from dist/appcast.xml (or that's "
                         "missing); sort it out by hand before going on")
        elif "appcast.xml" not in published and not self.generator.exists():
            found.append("missing the Sparkle appcast tool; run swift package resolve")
        for path in self.assets():
            if path.name in published and path.name != "appcast.xml" and not self.is_published(path):
                found.append(f"the release's {path.name} differs from the local file; "
                             "replace it by hand before going on")
        return found

    def clone_problems(self, name: str, clone: Path, path: str) -> list[str]:
        if not (clone / ".git").exists():
            return [f"no {name} clone at {clone}"]
        found = []
        if git(clone, "branch", "--show-current") != "main":
            found.append(f"the {name} clone isn't on main")
        if git(clone, "status", "--porcelain", "--untracked-files=no"):
            found.append(f"the {name} clone has uncommitted changes")
        git(clone, "fetch", "--quiet", "origin", "main")
        if not self.only_own_commits_ahead(clone, path):
            found.append(f"the {name} clone has commits that aren't on GitHub")
        return found

    def only_own_commits_ahead(self, clone: Path, path: str) -> bool:
        """True when the clone is at or behind GitHub, or ahead only by this
        release's own unpushed commit (a push that failed last time)."""
        if contains(clone, "HEAD", "origin/main"):
            return True
        if not contains(clone, "origin/main", "HEAD"):
            return False
        if git(clone, "rev-list", "--merges", "origin/main..HEAD"):
            return False
        for commit in git(clone, "rev-list", "origin/main..HEAD").splitlines():
            subject = git(clone, "log", "-1", "--format=%s", commit)
            files = set(git(clone, "diff-tree", "--no-commit-id", "--name-only", "-r",
                            commit).splitlines())
            if subject != f"TUFF {self.version}" or not files <= {path}:
                return False
        return True

    # State.

    def remote_tag(self) -> str:
        refs = {}
        for line in git(self.root, "ls-remote", "--tags", "origin", f"refs/tags/{self.tag}",
                        f"refs/tags/{self.tag}^{{}}").splitlines():
            sha, _, ref = line.partition("\t")
            refs[ref] = sha
        return refs.get(f"refs/tags/{self.tag}^{{}}") or refs.get(f"refs/tags/{self.tag}", "")

    def published_assets(self) -> dict[str, str] | None:
        result = subprocess.run(["gh", "release", "view", self.tag, "--repo", REPOSITORY,
                                 "--json", "assets"], capture_output=True, text=True)
        if result.returncode != 0:
            return None
        return {asset["name"]: (asset.get("digest") or "").removeprefix("sha256:")
                for asset in json.loads(result.stdout)["assets"]}

    def is_published(self, path: Path) -> bool:
        digest = (self.release_assets or {}).get(path.name)
        return bool(digest) and path.exists() and digest == file_sha256(path)

    def engine_asset_files(self) -> list[Path]:
        if not self.engine_assets or not self.engine_assets.is_dir():
            return []
        return sorted(path for path in self.engine_assets.iterdir()
                      if path.suffix in {".tar", ".json"} and path.name != "engine-catalog.json")

    def assets(self) -> list[Path]:
        return [self.appcast, self.catalog, self.archive, self.checksum, self.symbols_zip,
                *self.engine_asset_files()]

    def unpublished_assets(self) -> list[Path]:
        return [path for path in self.assets() if not self.is_published(path)]

    def published_file(self, clone: Path, path: str) -> str:
        return git(clone, "show", f"origin/main:{path}", check=False)

    def cask_is_published(self) -> bool:
        cask = self.published_file(self.tap, "Casks/tuff.rb")
        try:
            return cask == update_homebrew.cask_for_release(cask, self.version,
                                                            file_sha256(self.archive))
        except ValueError:
            return False

    def installed_version(self) -> str | None:
        info = self.installed_app / "Contents/Info.plist"
        if not info.exists():
            return None
        return plistlib.loads(info.read_bytes()).get("CFBundleShortVersionString")

    def quarantined(self) -> bool:
        return succeeds(["xattr", "-p", "com.apple.quarantine", self.installed_app])

    # Plan.

    def steps(self) -> list[Step]:
        on_main = contains(self.root, self.head, "origin/main")
        published_site = self.published_file(self.site, "index.html")
        try:
            site = rewrite_site(published_site, self.version) == published_site
        except ReleaseError:
            site = False
        installed = self.installed_version() == self.version and not self.quarantined()
        return [
            Step("Sign the update feed (appcast.xml)", self.is_published(self.appcast),
                 self.sign_feed),
            Step("Zip the debug symbols", self.is_published(self.symbols_zip), self.zip_symbols),
            Step(f"Push {self.head[:8]} to main", on_main, self.push_main),
            Step(f"Tag {self.tag}", self.remote_tag() == self.head, self.push_tag),
            Step(f"Create the GitHub release {self.tag} and upload its files",
                 self.release_assets is not None and not self.unpublished_assets(),
                 self.create_release),
            Step("Check the live update feed", False, self.check_live),
            Step("Pin the Homebrew cask", self.cask_is_published(), self.update_cask),
            Step("Update the website links", site, self.update_site),
            Step("Upgrade TUFF on this Mac and clear its quarantine flag", installed,
                 self.upgrade_local),
        ]

    # Actions.

    def sign_feed(self):
        # Always regenerated until published: the helper signs the feed and
        # checks it against this archive and the app's public key.
        run([self.root / "Scripts/generate_update_appcast.sh", self.version, self.dist],
            cwd=self.root, stream=True)

    def zip_symbols(self):
        if not self.symbols.is_dir():
            if self.symbols_zip.exists():
                return  # only the zip was kept; upload it as it is
            raise ReleaseError(f"missing {self.symbols}")
        self.symbols_zip.unlink(missing_ok=True)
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
                 *self.unpublished_assets()])
        self.release_assets = self.published_assets()
        unpublished = self.unpublished_assets()
        if unpublished:
            raise ReleaseError("these release files don't match the local ones: "
                               + ", ".join(path.name for path in unpublished))

    def check_live(self):
        expected = self.appcast.read_bytes()
        for _ in range(12):
            if fetch(f"{RELEASES}/latest/download/appcast.xml") == expected:
                return
            time.sleep(5)
        raise ReleaseError("the live update feed isn't this release's appcast.xml yet")

    def update_cask(self):
        git(self.tap, "pull", "--quiet", "--ff-only", "origin", "main")
        run([sys.executable, self.root / "Scripts/update_homebrew.py", "--cask",
             self.tap / "Casks/tuff.rb", self.version, self.archive])
        self.commit_and_push(self.tap, "Casks/tuff.rb")

    def update_site(self):
        git(self.site, "pull", "--quiet", "--ff-only", "origin", "main")
        index = self.site / "index.html"
        index.write_text(rewrite_site(index.read_text(), self.version))
        self.commit_and_push(self.site, "index.html")

    def commit_and_push(self, clone: Path, path: str):
        if git(clone, "status", "--porcelain", "--", path):
            git(clone, "add", "--", path)
            git(clone, "commit", "--quiet", "-m", f"TUFF {self.version}")
        git(clone, "push", "--quiet", "origin", "HEAD:refs/heads/main")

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
        self.clear_quarantine()

    def clear_quarantine(self):
        """Homebrew quarantines every install, and an unnotarized app then shows
        macOS's malware warning. Clear it only when the installed app is the
        released archive's app."""
        with tempfile.TemporaryDirectory() as directory:
            run(["ditto", "-x", "-k", self.archive, directory])
            released = code_directory_hash(Path(directory) / "TUFF.app")
        if code_directory_hash(self.installed_app) != released:
            raise ReleaseError(f"{self.installed_app} isn't the released {self.version}; "
                               "left it quarantined")
        run(["xattr", "-dr", "com.apple.quarantine", self.installed_app])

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
