"""Path and hashing helpers shared by config, staging and output validation."""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath


def posix(raw: str) -> PurePosixPath:
    """Normalize a user-supplied relative path, accepting Windows separators."""
    return PurePosixPath(raw.replace("\\", "/"))


def is_safe_relative(raw: object) -> bool:
    """True for a non-empty relative path that cannot escape its root."""
    if not isinstance(raw, str) or not raw:
        return False
    path = posix(raw)
    return not path.is_absolute() and ".." not in path.parts and str(path) not in {"", "."}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
