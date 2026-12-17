"""Best-effort evidence from a failed bridge operation. Never query a stalled game."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from vidyagym.gym.rollout import write_png


_SENSITIVE = re.compile(
    r"(?i)authorization|cookie|bearer|password|passwd|secret|token|api[_-]?key|ticket|"
    r"private.key|://[^/\s]+:[^/\s]+@"
)


def _redact(text: str) -> str:
    return "\n".join("[redacted]" if _SENSITIVE.search(line) else line for line in text.splitlines())


def _log_tail(game: Any) -> str:
    # LocalGame.log_tail normally reads the whole file. Bound I/O on the failure path.
    path = getattr(game, "log_path", None)
    if path is None:
        return _redact(game.log_tail()[-8192:])
    with Path(path).open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - 8192))
        if size > 8192:
            stream.readline(8192)  # Don't retain a partial line without its redaction key.
        return _redact(stream.read(8192).decode(errors="replace"))


def save_failure(
    phase: str, error: str, started: float, *, previous: str | None = None,
    game: Any = None, seed: int | None = None, options: dict | None = None, pixels: Any = None,
) -> Path | None:
    """Use only existing log handles and cached game pixels, never desktop capture or RPC."""
    try:
        data = {
            "phase": phase, "last_completed": previous, "elapsed_s": time.monotonic() - started,
            "error": _redact(error[:4096]), "seed": seed,
            "reset_options": {
                k: v for k, v in (options or {}).items()
                if k in ("speed", "scene", "difficulty", "objective", "stage", "map")
                and isinstance(v, (bool, int, float, str)) and len(str(v)) <= 128
            },
            "frame": "unavailable",
        }
        root = Path(os.getenv("VIDYAGYM_DEV_DIR") or "notes/dev") / "diagnostics"
        root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f"{phase}-", dir=root))
        if game is not None:
            with suppress(Exception):
                data["log_tail"] = _log_tail(game)
        if pixels is not None:
            with suppress(Exception):
                # A previous episode's last observation is not a view of the failed reset.
                h, w, channels = pixels.shape
                if channels == 3 and min(h, w) > 0:
                    stride = max(1, (max(h, w) + 639) // 640)
                    write_png(out / "last_frame.png", pixels[::stride, ::stride], scale=1)
                    data["frame"] = "last_frame.png (cached, possibly stale)"
        path = out / "failure.json"
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return path
    except Exception:
        return None


@contextmanager
def diagnose(phase: str, **context: Any):
    started = time.monotonic()
    try:
        yield
    except Exception as exc:
        # Keep the exception type (including BridgeTimeout) through the existing report paths.
        with suppress(Exception):
            path = save_failure(phase, f"{type(exc).__name__}: {exc}", started, **context)
            if path:
                suffix = f" [diagnostics: {path}]"
                if isinstance(exc, OSError) and exc.strerror:
                    exc.strerror += suffix
                elif len(exc.args) == 1 and isinstance(exc.args[0], str):
                    exc.args = (exc.args[0] + suffix,)
                else:
                    exc.add_note(suffix)
        raise
