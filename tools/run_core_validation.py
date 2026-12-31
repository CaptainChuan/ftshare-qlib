"""Reproduce non-editable core installation and fully offline tests."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    workspace = args.work.resolve()
    environment = Path(sys.prefix).resolve()
    if environment == (root / ".venv-public").resolve() or not environment.is_relative_to((root / "tools").resolve()):
        raise ValueError("use a new isolated interpreter under this candidate's tools directory")
    if workspace == (root / ".venv-public").resolve() or root / ".venv-public" == workspace:
        raise ValueError("the established core environment must not be reused")
    if not workspace.is_relative_to((root / "tools").resolve()):
        raise ValueError("local validation output must remain inside tools")
    for relative in ("core-build.log", "core-install.log", "core-pip-check.txt", "core-pytest.txt", "core-audit-selftest.txt"):
        if (workspace / relative).exists():
            raise FileExistsError("refusing to overwrite an earlier evidence log: " + relative)
    build = workspace / "build"
    dist = workspace / "dist"
    # build_public_dist also filters all virtual environments and generated data.
    script = root / "tools" / "build_public_dist.py"
    build_command = [sys.executable, str(script), "--root", str(root), "--work", str(build), "--dist-dir", str(dist)]
    environment_variables = os.environ.copy()
    for name in ("FTSHARE_API_KEY", "FTSHARE_SDK_SRC", "PYTHONPATH"):
        environment_variables.pop(name, None)
    environment_variables["PYTHONUTF8"] = "1"
    environment_variables["PIP_CONSTRAINT"] = str(root / ".github" / "ci" / "constraints.txt")
    workspace.mkdir(parents=True, exist_ok=True)
    with (workspace / "core-build.log").open("w", encoding="utf-8") as log:
        subprocess.run(build_command, cwd=workspace, env=environment_variables, stdout=log, stderr=subprocess.STDOUT, check=True)
    wheels = list(dist.glob("*.whl"))
    if len(wheels) != 1:
        raise AssertionError(f"expected one wheel, found {len(wheels)}")
    # The complete existing offline suite imports LightGBM unconditionally.
    # Include optional research dependencies without relaxing network guard.
    install = [sys.executable, "-m", "pip", "install", str(wheels[0]) + "[dev,qlib]"]
    with (workspace / "core-install.log").open("w", encoding="utf-8") as log:
        subprocess.run(install, cwd=workspace, env=environment_variables, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (workspace / "core-pip-check.txt").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-m", "pip", "check"], cwd=workspace, env=environment_variables, stdout=log, stderr=subprocess.STDOUT, check=True)
    outside = workspace / "outside"
    outside.mkdir(exist_ok=True)
    with (workspace / "core-pytest.txt").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, str(root / "tools" / "offline_test_guard.py"), str(root / "tests"), "-o", "addopts=", "-q"], cwd=outside, env=environment_variables, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (workspace / "core-audit-selftest.txt").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, str(root / "tools" / "test_public_release_gate.py")], cwd=outside, env=environment_variables, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("core build, wheel install, pip check, offline tests and audit self-tests passed")
    print("evidence_directory=" + str(workspace))
    print("wheel=" + str(wheels[0]))


if __name__ == "__main__":
    main()
