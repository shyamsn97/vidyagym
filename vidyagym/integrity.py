"""Streaming content-integrity helpers shared across subsystems."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Return a file's SHA-256 hex digest without loading it all into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    """Return the SHA-256 hex digest of bytes."""

    return hashlib.sha256(value).hexdigest()


def canonical_sha256(value: Any) -> str:
    """Hash JSON-compatible data independently of mapping insertion order."""

    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return sha256_bytes(encoded)


__all__ = ["canonical_sha256", "sha256_bytes", "sha256_file"]
