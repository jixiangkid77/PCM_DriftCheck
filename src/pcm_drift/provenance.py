"""File hashes of a run against the repository.

A run stores the SHA-256 of every input file in its config.json. Files are edited and moved later, so
a hash is looked up in the file as it is now and, if that differs, in the versions of the file in the
git history. Runs before 24 December 2026 name the experiment files without their folder
(experiments/E3_2_config.py for experiments/E3.2/E3_2_config.py).
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from functools import lru_cache
from pathlib import Path

__all__ = ["present_name", "present_names", "same_version"]


def present_name(key: str) -> str:
    """The path of a file named in a config.json as it is now."""
    m = re.match(r"experiments/E(\d+)(?:_(\d+))?_(.+)$", key)
    if not m:
        return key
    folder = f"experiments/E{m[1]}" + (f".{m[2]}" if m[2] else "")
    return f"{folder}/{m[3]}" if m[3].startswith("independent/") else f"{folder}/{key.split('/', 1)[1]}"


def present_names(hashes: dict) -> dict:
    return {present_name(k): v for k, v in hashes.items()}


def _former_name(key: str) -> str:
    m = re.match(r"experiments/(E[\d.]+)/(?:training/)?(.+)$", key)
    if not m:
        return key
    return f"experiments/{m[1].replace('.', '_')}_{m[2]}" if m[2].startswith("independent/") else f"experiments/{m[2]}"


def _git(root: str, *args: str) -> bytes:
    try:
        return subprocess.run(["git", "-C", root, *args], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return b""


@lru_cache(maxsize=None)
def _versions(root: str, path: str) -> frozenset:
    """SHA-256 of every version of a path in the git history."""
    out = set()
    for commit in _git(root, "log", "--format=%H", "--", path).decode().split():
        blob = _git(root, "show", f"{commit}:{path}")
        if blob:
            out.add(hashlib.sha256(blob).hexdigest())
    return frozenset(out)


def same_version(root, key: str, sha: str | None) -> bool:
    """Whether the file has this hash now or had it in an earlier version."""
    if sha is None:
        return False
    p = Path(root) / key
    if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
        return True
    return any(sha in _versions(str(root), path) for path in {key, _former_name(key)})
