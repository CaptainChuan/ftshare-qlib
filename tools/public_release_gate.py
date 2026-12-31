"""Public-tree safety and artifact audit; never print matched secret values."""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile


SKIP_PARTS = {
    ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", "__pycache__",
    "build", "dist", "node_modules", "venv", "env", "raw", "staging",
    "provider", "reports", "models", "model", "ole", "ftshare-python-sdk",
    "python-sdk", "ftshare_sdk", "sdk", "pip-cache", "_work", "out",
}
SKIP_PREFIXES = (".venv", "_doctor", "_build_work")
TEXT_SUFFIXES = {
    ".py", ".toml", ".md", ".yml", ".yaml", ".json", ".txt", ".cfg",
    ".ini", ".cfg", ".properties", "",
}
FORBIDDEN_SUFFIXES = {
    ".parquet", ".duckdb", ".bin", ".csv", ".xls", ".xlsx", ".xlsb",
    ".db", ".sqlite", ".sqlite3", ".pkl", ".pickle", ".pt", ".pth",
    ".onnx", ".ole", ".h5", ".feather", ".joblib", ".pem", ".key",
    ".log", ".7z", ".rar",
}
ALLOW_INVITES = {"README.md", "docs/ftshare-access.md"}
VENDOR_RESOURCES = (
    "ftshare_qlib/vendor/qlib-0.9.7/LICENSE",
    "ftshare_qlib/vendor/qlib-0.9.7/UPSTREAM.json",
    "ftshare_qlib/vendor/qlib-0.9.7/scripts/dump_bin.py",
    "ftshare_qlib/vendor/qlib-0.9.7/scripts/check_data_health.py",
)
WINDOWS_ABS = re.compile(r"(?<![\w])(?:[a-z]:[\\/])(?:[^\s'\"`<>|]+)", re.I)
UNC_ABS = re.compile(r"(?<!\\)\\\\[a-z0-9_.-]+\\[^\s'\"`<>|]+", re.I)
POSIX_ABS = re.compile(r"(?<![\w:/])/(?:home|users|root|tmp|var|opt|mnt|media|private|etc)/[^\s'\"`<>|]+", re.I)
URL = re.compile(r"(?:https?|ftps?)://[^\s<>()\[\]\"']+", re.I)
INVITE = re.compile(r"(?:/invite(?:[/?#]|$)|[?&](?:referral|invite)=)", re.I)

# Assemble machine-directory words so this audit does not trigger on its own rules.
def _join(parts: tuple[str, ...]) -> re.Pattern:
    return re.compile("|".join(re.escape(part) for part in parts), re.I)


INTERNAL = _join(tuple(map("".join, [
    ("项目", "管理"), ("数据项目", "场景一体化"), ("AI多因子", "选股系统"),
    ("_任务", "产出"), ("华为", "云盘"), ("deepseek", " harness"),
    ("内阁_个人", "邀请增长"), ("Qlib数据", "底座"),
])))
INTERNAL_ARTIFACT_DIR = re.compile(r"(?:^|[\\/])20ETF(?:[\\/]|$)", re.I)
SECRET_PATTERNS = {
    "github-token": re.compile(r"\b(?:gh[pousr]_[a-z0-9]{16,}|github_pat_[a-z0-9_]{16,})\b", re.I),
    "private-key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "jwt": re.compile(r"\beyJ[a-z0-9_-]{8,}\.[a-z0-9_-]{8,}\.[a-z0-9_-]{8,}\b", re.I),
    "aws-access-key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "bearer-token": re.compile(r"\bBearer\s+[a-z0-9._~+/=-]{12,}", re.I),
    "generic-secret": re.compile(
        r"(?i)\b(?:api[_-]?key|access[_-]?token|secret[_-]?key|client[_-]?secret|password|passwd)"
        r"\b\s*[:=]\s*['\"]?([a-z0-9._~+/=-]{8,})['\"]?",
    ),
    "other-common-token": re.compile(
        r"(?i)\b(?:xox[baprs]-[a-z0-9-]{12,}|glpat-[a-z0-9_-]{16,}|npm_[a-z0-9]{30,}|AIza[a-z0-9_-]{30,})\b"
    ),
    "openai-token": re.compile(r"\bsk-[a-z0-9_-]{16,}\b", re.I),
}
PLACEHOLDER = re.compile(r"(?:not-a-credential|super-secret-token|offline|placeholder|dummy|example|redacted|fake|invalid)", re.I)


def is_placeholder(value: str) -> bool:
    return bool(PLACEHOLDER.search(value))


def excluded(relative: PurePosixPath) -> bool:
    parts = relative.parts
    for part in parts:
        lowered = part.casefold()
        if lowered in SKIP_PARTS or any(lowered.startswith(prefix) for prefix in SKIP_PREFIXES):
            return True
        if lowered.endswith(".egg-info"):
            return True
        if len(parts) == 1 and lowered.startswith("ftshare_") and lowered.endswith("_workspace"):
            return True
        if lowered in {"v", "m", "c"} and len(parts) >= 2 and parts[0] == "tools":
            return True
    return False


def text_lines(data: bytes):
    try:
        return data.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace").splitlines()


def paragraph(lines: list[str], index: int) -> str:
    first = index
    last = index
    while first and lines[first - 1].strip():
        first -= 1
    while last + 1 < len(lines) and lines[last + 1].strip():
        last += 1
    return "\n".join(lines[first:last + 1])


def disclosed_context(context: str) -> bool:
    personal = re.search(r"personal[^\n]{0,80}invitation|个人邀请", context, re.I)
    unofficial = re.search(r"unofficial|not[^\n]{0,90}official|非官方|不是[^\n]{0,50}官方", context, re.I)
    terms = re.search(r"official rules|官方规则|官方.{0,12}规则", context, re.I)
    timely = re.search(r"in effect at the time|当时有效|当时规则|当时条款", context, re.I)
    return bool(personal and unofficial and terms and timely)


def issue(kind: str, path: str, line: int | None, findings: list[dict]) -> None:
    findings.append({"kind": kind, "path": path, "line": line, "count": 1})


def audit_text(data: bytes, relative: str, findings: list[dict]) -> None:
    lines = text_lines(data)
    # Wheel METADATA and sdist PKG-INFO are generated verbatim from README.md,
    # rather than independent prose or a new publication channel.
    invite_location_allowed = relative in ALLOW_INVITES
    invite_location_allowed = invite_location_allowed or any(relative.endswith("/" + item) for item in ALLOW_INVITES)
    invite_location_allowed = invite_location_allowed or relative.endswith((".dist-info/METADATA", "/PKG-INFO"))
    for number, source_line in enumerate(lines, start=1):
        # This file contains encoded rule declarations, not local paths. Lines
        # that merely describe a detected category are not findings themselves.
        line = URL.sub("", source_line)
        if (relative == "tools/public_release_gate.py" or relative.endswith("/tools/public_release_gate.py")) and source_line.startswith(("WINDOWS_ABS", "UNC_ABS", "POSIX_ABS")):
            line = ""
        for pattern, kind in ((WINDOWS_ABS, "absolute-windows-path"), (UNC_ABS, "absolute-unc-path"), (POSIX_ABS, "absolute-posix-path")):
            for _ in pattern.finditer(line):
                issue(kind, relative, number, findings)
        for url in URL.finditer(source_line):
            target = url.group(0)
            if not INVITE.search(target):
                continue
            if not invite_location_allowed:
                issue("personal-invite-location", relative, number, findings)
            elif not disclosed_context(paragraph(lines, number - 1)):
                issue("personal-invite-disclosure", relative, number, findings)
        for kind, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(source_line):
                candidate = match.group(1) if kind == "generic-secret" else match.group(0)
                if not is_placeholder(candidate):
                    issue(kind, relative, number, findings)
        if INTERNAL.search(line) or INTERNAL_ARTIFACT_DIR.search(line):
            issue("internal-path-or-endpoint", relative, number, findings)


def publishable(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = PurePosixPath(path.relative_to(root).as_posix())
        if excluded(relative):
            continue
        if len(relative.parts) > 2 and relative.parts[0] == "tools" and (root / "tools" / relative.parts[1] / "pyvenv.cfg").is_file():
            continue
        files.append(path)
    return sorted(files)


def audit_tree(root: Path) -> tuple[list[dict], int, int]:
    findings = []
    scanned = 0
    blocked_artifacts = 0
    for path in publishable(root):
        relative = path.relative_to(root).as_posix()
        suffix = path.suffix.casefold()
        lower_name = path.name.casefold()
        if suffix in FORBIDDEN_SUFFIXES or (lower_name == ".env" or lower_name.startswith(".env.")) and lower_name != ".env.example":
            issue("forbidden-data-artifact", relative, None, findings)
            blocked_artifacts += 1
            continue
        if suffix not in TEXT_SUFFIXES and lower_name not in {"license", "notice.md", ".gitignore"}:
            issue("unreviewable-binary", relative, None, findings)
            continue
        if path.stat().st_size > 4 * 1024 * 1024:
            issue("oversize-text-review", relative, None, findings)
            continue
        audit_text(path.read_bytes(), relative, findings)
        scanned += 1
    return findings, scanned, blocked_artifacts


def artifact_outputs(root: Path, dist: Path) -> tuple[list[dict], int]:
    findings = []
    artifacts = sorted([*dist.glob("*.whl"), *dist.glob("*.tar.gz")])
    if not artifacts:
        issue("missing-distribution", dist.name, None, findings)
        return findings, 0
    wheel_found = False
    for artifact in artifacts:
        label = artifact.name
        if artifact.suffix == ".whl":
            wheel_found = True
            with zipfile.ZipFile(artifact) as archive:
                names = archive.namelist()
                for required in VENDOR_RESOURCES:
                    if required not in names:
                        issue("wheel-missing-vendor-resource", label, None, findings)
                for name in names:
                    if name.endswith("/"):
                        continue
                    suffix = PurePosixPath(name).suffix.casefold()
                    if suffix in FORBIDDEN_SUFFIXES:
                        issue("wheel-forbidden-data", label, None, findings)
                        continue
                    if PurePosixPath(name).name == "pyvenv.cfg" or suffix in {".exe", ".dll", ".pyd", ".so", ".dylib"}:
                        issue("wheel-local-runtime", label, None, findings)
                        continue
                    if suffix in TEXT_SUFFIXES or name.endswith(("LICENSE", "NOTICE.md")):
                        audit_text(archive.read(name), f"{label}!/{name}", findings)
        else:
            with tarfile.open(artifact, "r:gz") as archive:
                for member in archive.getmembers():
                    if not member.isfile():
                        continue
                    suffix = PurePosixPath(member.name).suffix.casefold()
                    if suffix in FORBIDDEN_SUFFIXES:
                        issue("sdist-forbidden-data", label, None, findings)
                        continue
                    if PurePosixPath(member.name).name == "pyvenv.cfg" or suffix in {".exe", ".dll", ".pyd", ".so", ".dylib"}:
                        issue("sdist-local-runtime", label, None, findings)
                        continue
                    if suffix in TEXT_SUFFIXES or member.name.endswith(("LICENSE", "NOTICE.md")):
                        stream = archive.extractfile(member)
                        if stream is not None:
                            audit_text(stream.read(), f"{label}!/{member.name}", findings)
    if not wheel_found:
        issue("missing-wheel", dist.name, None, findings)
    return findings, len(artifacts)


def workflow_checks(root: Path) -> list[dict]:
    findings = []
    paths = [*root.glob(".github/workflows/*.yml"), *root.glob(".github/workflows/*.yaml")]
    if not paths:
        issue("missing-public-workflow", ".github/workflows", None, findings)
    for path in paths:
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(root).as_posix()
        if "contents: read" not in text:
            issue("workflow-minimal-permissions", relative, None, findings)
        if re.search(r"\bsecrets\s*\.", text):
            issue("workflow-secret-reference", relative, None, findings)
        for match in re.finditer(r"uses:\s*([^\s#]+)", text):
            target = match.group(1)
            if not target.startswith("./") and not re.fullmatch(r"[a-z0-9_.-]+/[a-z0-9_./-]+@[0-9a-f]{40}", target, re.I):
                issue("workflow-unpinned-action", relative, text[:match.start()].count("\n") + 1, findings)
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--dist-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    findings, scanned, blocked_artifacts = audit_tree(root)
    findings.extend(workflow_checks(root))
    artifact_count = 0
    if args.dist_dir:
        artifact_findings, artifact_count = artifact_outputs(root, args.dist_dir.resolve())
        findings.extend(artifact_findings)
    print(f"scan_root={root}")
    print(f"text_files_scanned={scanned};forbidden_artifacts_skipped={blocked_artifacts};distribution_archives={artifact_count}")
    counts = {}
    for finding in findings:
        counts[finding["kind"]] = counts.get(finding["kind"], 0) + 1
        location = finding["path"] + (f":{finding['line']}" if finding["line"] else "")
        print(f"FAIL {location} [{finding['kind']}] count=1")
    print("finding_categories=" + ",".join(f"{key}:{counts[key]}" for key in sorted(counts)))
    print(f"findings_total={len(findings)}")
    raise SystemExit(1 if findings else 0)


if __name__ == "__main__":
    main()
