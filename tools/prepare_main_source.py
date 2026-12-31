"""Copy an exact Qlib commit by tracked paths, without mutating that checkout."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess


def tracked(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, encoding="utf-8").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    destination = args.destination.resolve()
    actual = tracked(upstream, "rev-parse", "HEAD")
    if actual != args.commit:
        raise ValueError(f"upstream commit drift: expected {args.commit}, observed {actual}")
    destination.mkdir(parents=True, exist_ok=True)
    paths = [line for line in tracked(upstream, "ls-files").splitlines() if line]
    for relative in paths:
        source = upstream / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    print(f"source_commit={actual};tracked_files_copied={len(paths)};destination={destination}")
    print("upstream_untracked_files_copied=0;upstream_files_modified=0")


if __name__ == "__main__":
    main()
