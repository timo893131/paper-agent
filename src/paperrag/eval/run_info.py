"""Run ids and the config.json written next to every result, so each number can be traced."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def git_sha() -> tuple[str, bool]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--", "src", "evals"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def new_run(kind: str, root: Path = Path("results"), label: str = "") -> tuple[str, Path]:
    sha, dirty = git_sha()
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-{sha}{'-dirty' if dirty else ''}{'-' + label if label else ''}"
    out = root / kind / run_id
    out.mkdir(parents=True, exist_ok=True)
    return run_id, out


def environment() -> dict:
    sha, dirty = git_sha()
    return {
        "git_commit": sha,
        "git_dirty": dirty,
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
