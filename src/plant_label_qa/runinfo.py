"""Provenance recorded next to every output: command, commit, versions, hashes."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .config import REPO_ROOT


def git_commit() -> str:
    """Current commit hash, with '-dirty' if tracked files have uncommitted changes.

    results/ is ignored: the scripts write there, so it always changes during a run."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True,
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no",
                                "--", ".", ":(exclude)results"],
                               cwd=REPO_ROOT, check=True, capture_output=True,
                               text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_fingerprint(root: Path, paths: Iterable[Path]) -> str:
    """Hash of every image's relative path and byte size (cheap, order-independent)."""
    lines = sorted(f"{p.relative_to(root).as_posix()}:{p.stat().st_size}" for p in paths)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def base_metadata(args: dict) -> dict:
    return {
        "command": " ".join(sys.argv),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in args.items()},
        "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
