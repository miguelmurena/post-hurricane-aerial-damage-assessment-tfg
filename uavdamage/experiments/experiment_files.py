"""Repository paths, branch checks and JSON I/O for the advisor and seed commands."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from uavdamage._paths import ROOT


def require(condition: bool, message: str) -> None:
    """Raise RuntimeError with the supplied message if a prerequisite fails."""
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    """Resolve a relative path from the checkout root and leave absolute paths intact."""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_json(path: Path) -> dict[str, Any]:
    """Decode a UTF-8 JSON object from the supplied file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    """Create missing directories and write sorted, indented JSON with a final newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    """Return the file digest in hexadecimal without loading the entire file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def active_branch() -> str:
    """Return the current Git branch, or an empty string for a detached checkout."""
    completed = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()
