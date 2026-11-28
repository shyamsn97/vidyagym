"""Talk to a running bridge by hand: send one command, or watch `observe` replies.

`vidyagym bridge send` wraps these, so an agent debugging a bridge never writes its own socket
client. Neither launches the game (`vidyagym host launch` does).
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from vidyagym.runtime.bridge.client import BridgeClient, BridgeError, bridge_host
from vidyagym.gym.frames import frame_digest
from vidyagym.gym.rollout import write_png

FROZEN_REPLIES = 3
"""Identical window captures in a row before `watch` flags the window as frozen."""


def package_manifest(adapter: str) -> Any:
    """An installed package's manifest (its port, window, ...)."""

    resolve_installed_environment = importlib.import_module(
        "vidyagym.package.installed"
    ).resolve_installed_environment
    installed = resolve_installed_environment(adapter)
    manifest = installed.manifest
    installed.close()
    if getattr(manifest, "port", None) is None:
        raise ValueError(f"{adapter!r} declares no bridge port; pass --port")
    return manifest


def window_capture(manifest: Any, port: int) -> Callable[[], np.ndarray]:
    """The package's game window, captured on the host at its full size."""

    host = importlib.import_module("vidyagym.runtime.host").host
    return lambda: host().capture(manifest, port=port).pixels


def connect(host: str | None, port: int, timeout: float = 30) -> BridgeClient:
    client = BridgeClient(host or bridge_host(), port, timeout=timeout)
    if not client.try_connect(timeout=2.0):
        raise BridgeError(
            f"nothing accepts connections on {client.host}:{port}; is the game running "
            "(`vidyagym host status`), and is no session or env holding the bridge?"
        )
    return client


def send(
    client: BridgeClient,
    message: dict[str, Any],
    frame: Path | None = None,
    scale: int = 1,
    capture: Callable[[], np.ndarray] | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """Send `message` and return the reply; with `frame` and `capture` (the game window now),
    also save the window after the reply and return where."""

    reply = client.request(message)
    saved = None
    if frame is not None and capture is not None:
        saved = write_png(frame, capture(), scale)
    return reply, saved


def watch(
    client: BridgeClient,
    seconds: float,
    interval: float = 1.0,
    *,
    capture: Callable[[], np.ndarray] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[dict[str, Any]]:
    """`observe` every `interval` seconds for `seconds`; yields one row per reply. With
    `capture` (the game window now) each row says whether the window changed, and `frozen`
    once it stayed identical for `FROZEN_REPLIES` replies while the bridge's `frames` count
    kept rising (the game renders, the capture does not follow).

    Each `observe` consumes the bridge's pending events."""

    previous, same, first_frames = None, 0, None
    deadline = time.monotonic() + seconds
    while True:
        began = time.monotonic()
        reply = client.request({"cmd": "observe"})
        key = _hash(capture()) if capture is not None else None
        changed = key is not None and key != previous
        if changed or key is None:
            same, first_frames = 0, reply.get("frames")
        else:
            same += 1
        frames = reply.get("frames")
        rendered = first_frames is None or frames is None or frames > first_frames
        previous = key
        yield {
            "t": round(began, 3),
            "epoch": reply.get("epoch"),
            "seq": reply.get("seq"),
            "tick": reply.get("tick"),
            "frames": reply.get("frames"),
            "ready": reply.get("ready"),
            "events": len(reply.get("events") or []),
            "frame": key,
            "changed": changed,
            "frozen": same + 1 >= FROZEN_REPLIES and rendered,
        }
        if time.monotonic() + interval > deadline:
            return
        sleep(max(0.0, interval - (time.monotonic() - began)))


def _hash(pixels: np.ndarray) -> str:
    return str(frame_digest(pixels, length=16))


class BridgeArgumentError(ValueError):
    """Invalid user arguments passed to `bridge send`."""


def run_send(
    adapter: str | None = None,
    message: str | None = None,
    *,
    port: int | None = None,
    host: str | None = None,
    frame: Path | None = None,
    scale: int = 1,
    watch_seconds: float | None = None,
    interval: float = 1.0,
    timeout: float = 30.0,
    echo: Callable[[str], None] = print,
) -> None:
    """Parse and run one `bridge send` or `bridge send --watch` interaction."""
    import json

    if message is None and adapter is not None and adapter.lstrip().startswith("{"):
        adapter, message = None, adapter
    try:
        request = json.loads(message) if message else {"cmd": "observe"}
    except ValueError as exc:
        raise BridgeArgumentError(f"message is not JSON: {exc}") from exc
    if not isinstance(request, dict) or "cmd" not in request:
        raise BridgeArgumentError('message must be a JSON object with "cmd"')
    manifest = package_manifest(adapter) if adapter is not None else None
    if port is None:
        if manifest is None:
            raise BridgeArgumentError("pass an adapter id or --port")
        port = manifest.port
    capture = window_capture(manifest, port) if manifest is not None else None
    client = connect(host, port, timeout)
    try:
        if request["cmd"] != "hello":
            client.hello()
        if watch_seconds is not None:
            for row in watch(client, watch_seconds, interval, capture=capture):
                flag = (
                    "  UNCHANGED"
                    if row["frozen"]
                    else "  changed"
                    if row["changed"]
                    else ""
                )
                echo(
                    f"tick={row['tick']} frames={row['frames']} ready={row['ready']} "
                    f"seq={row['seq']} events={row['events']} frame={row['frame']}{flag}"
                )
            return
        if frame is not None and capture is None:
            raise BridgeArgumentError("--frame captures the game window; pass the adapter id")
        reply, saved = send(client, request, frame, scale, capture)
        echo(json.dumps(reply, indent=2, default=str))
        if saved is not None:
            echo(f"frame: {saved.resolve()}")
    finally:
        client.close()


__all__ = [
    "BridgeArgumentError",
    "FROZEN_REPLIES",
    "connect",
    "package_manifest",
    "run_send",
    "send",
    "watch",
    "window_capture",
]
