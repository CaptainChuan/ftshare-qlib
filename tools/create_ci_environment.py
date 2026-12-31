"""Create the temporary CI interpreter, then expose it to subsequent steps."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import venv


def main() -> None:
    profile = sys.argv[1] if len(sys.argv) > 1 else "core"
    if profile not in {"core", "qlib"}:
        raise SystemExit("usage: create_ci_environment.py core|qlib")
    # Short paths also avoid the separately reproduced Windows nested-path limit.
    root = Path(os.environ["RUNNER_TEMP"]) / f"ftshare-{profile}-venv"
    venv.create(root, with_pip=True, clear=True)
    scripts = root / ("Scripts" if os.name == "nt" else "bin")
    with Path(os.environ["GITHUB_PATH"]).open("a", encoding="utf-8") as stream:
        stream.write(str(scripts) + os.linesep)
    with Path(os.environ["GITHUB_ENV"]).open("a", encoding="utf-8") as stream:
        stream.write(f"VIRTUAL_ENV={root}{os.linesep}")
    print(f"created isolated {profile} environment under the runner temporary directory")


if __name__ == "__main__":
    main()
