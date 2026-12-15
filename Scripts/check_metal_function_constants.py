#!/usr/bin/env python3
"""Check that no two distinct Metal function_constant names share an index.

All Metal shader files in Sources/TUFFEngine/Metal are compiled into shared
libraries, so reusing a [[function_constant(N)]] index under two different
names causes a runtime library compilation failure.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METAL_DIR = ROOT / "Sources" / "TUFFEngine" / "Metal"

# Matches e.g. `constant bool FC_INT8_U16 [[function_constant(79)]];`
# while ignoring line comments (`// ...`) and block comments (`/* ... */`).
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
LINE_COMMENT = re.compile(r"//[^\n]*")
DECL = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\[\s*function_constant\s*\(\s*(\d+)\s*\)\s*\]\]"
)


def strip_comments(source: str) -> str:
    without_blocks = BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), source)
    return LINE_COMMENT.sub("", without_blocks)


def find_declarations(directory: Path) -> dict[int, list[tuple[str, Path, int]]]:
    by_index: dict[int, list[tuple[str, Path, int]]] = {}
    for path in sorted(directory.rglob("*.metal")):
        cleaned = strip_comments(path.read_text(encoding="utf-8"))
        # Scan the whole file: a declaration may wrap before its attribute.
        for match in DECL.finditer(cleaned):
            name = match.group(1)
            index = int(match.group(2))
            lineno = cleaned.count("\n", 0, match.start()) + 1
            by_index.setdefault(index, []).append((name, path, lineno))
    return by_index


def find_collisions(directory: Path) -> list[str]:
    by_index = find_declarations(directory)
    problems: list[str] = []
    for index, entries in sorted(by_index.items()):
        names = sorted({name for name, _, _ in entries})
        if len(names) > 1:
            locations = ", ".join(
                f"{name} ({path.relative_to(directory)}:{lineno})"
                for name, path, lineno in entries
            )
            problems.append(f"function_constant({index}) collision: {locations}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "metal_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_METAL_DIR,
        help="Directory containing .metal shader files",
    )
    args = parser.parse_args(argv)
    if not args.metal_dir.is_dir():
        print(f"error: Metal shader directory not found: {args.metal_dir}", file=sys.stderr)
        return 2

    by_index = find_declarations(args.metal_dir)
    problems = find_collisions(args.metal_dir)
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1

    print(f"checked {len(by_index)} Metal function_constant indices; no collisions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
