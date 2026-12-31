"""Build from a filtered temporary copy, never generate metadata in the source tree."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from public_release_gate import publishable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--dist-dir", required=True, type=Path)
    parser.add_argument("--wheel-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    work = args.work.resolve()
    dist = args.dist_dir.resolve()
    stage = work / "public-src"
    if stage.exists():
        if stage.parent != work or stage.name != "public-src":
            raise ValueError("refusing to replace an unexpected staging directory")
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    count = 0
    for source in publishable(root):
        if "__pycache__" in source.parts or source.suffix in {".pyc", ".pyo"}:
            continue
        target = stage / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        count += 1
    (stage / "MANIFEST.in").write_text(
        "graft docs\ngraft examples\ngraft .github\ngraft tools\n"
        "global-exclude __pycache__ *.py[cod]\n",
        encoding="utf-8",
    )
    dist.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "build", "--outdir", str(dist)]
    if args.wheel_only:
        command.append("--wheel")
    command.append(str(stage))
    subprocess.run(command, check=True)
    print(f"staged_public_files={count};source_tree_build_directory={stage};dist_dir={dist}")


if __name__ == "__main__":
    main()
