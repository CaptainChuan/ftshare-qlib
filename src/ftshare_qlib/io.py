"""Atomic, UTF-8 disk writes. No API key is ever serialized by this module."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_bytes(path: Path, data: bytes, attempts: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    for attempt in range(attempts):
        try:
            with tmp.open("wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.3 + attempt * 0.15)


def atomic_json(path: Path, value: object) -> None:
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def scan_secret(root: Path, key: str = "") -> list[str]:
    """Check data/log files for the secret, never print it. Floating point `.bin` is binary data too."""
    if not key:
        return []
    marker = key.encode("utf-8")
    hits = []
    for p in root.rglob("*"):
        if p.is_file() and marker in p.read_bytes():
            hits.append(str(p.relative_to(root)))
    return hits
