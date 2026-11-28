"""Newline-delimited JSON over TCP, with optional raw pixel frames after a reply."""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Callable
from typing import Any


from vidyagym.gym.codec import BridgeProtocolError, to_wire
from vidyagym.gym.env import ContractViolation
from vidyagym.schemas import GameEvent, Observed

BRIDGE_PROTOCOL_VERSION = 3
BRIDGE_HOST_ENV = "VIDYAGYM_BRIDGE_HOST"


def bridge_host() -> str:
    """Where bridges listen: this machine, or the host as seen from the builder sandbox."""

    return os.environ.get(BRIDGE_HOST_ENV, "127.0.0.1")


def listening(host: str, port: int) -> bool:
    client = BridgeClient(host, port)
    connected = client.try_connect()
    client.close()
    return connected


class BridgeError(RuntimeError):
    """The bridge reported an error, closed the connection, or could not be reached."""


class BridgeTimeout(BridgeError, TimeoutError):
    """The bridge did not reply within the command's timeout."""


class BridgeVersionMismatch(BridgeProtocolError):
    """The bridge speaks another protocol version than this VidyaGym."""


class BridgeClient:
    def __init__(self, host: str, port: int, timeout: float = 60):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._reader: Any = None

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def try_connect(self, timeout: float = 1.0) -> bool:
        try:
            sock = socket.create_connection((self.host, self.port), timeout=timeout)
        except OSError:
            return False
        self._attach(sock)
        return True

    def connect(
        self,
        wait: float,
        alive: Callable[[], bool] | None = None,
        interval: float = 0.5,
    ) -> None:
        deadline = time.monotonic() + wait
        while True:
            if self.try_connect():
                return
            if alive is not None and not alive():
                raise BridgeError(
                    "game process exited before the bridge accepted connections"
                )
            if time.monotonic() >= deadline:
                raise BridgeError(
                    f"no bridge accepted connections on {self.host}:{self.port} within {wait:.0f}s"
                )
            time.sleep(interval)

    def _attach(self, sock: socket.socket) -> None:
        sock.settimeout(self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        self._reader = sock.makefile("rb")

    def request(self, message: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        if self._sock is None:
            raise BridgeError("not connected")
        timeout = timeout or self.timeout
        try:
            self._sock.settimeout(timeout)
            self._sock.sendall(
                json.dumps(message, separators=(",", ":")).encode() + b"\n"
            )
            line = self._reader.readline()
        except TimeoutError as exc:
            self.close()
            raise BridgeTimeout(
                f"no reply to {message.get('cmd')!r} within {timeout:g}s"
            ) from exc
        except OSError as exc:
            self.close()
            raise BridgeError(f"bridge connection failed: {exc}") from exc
        if not line:
            self.close()
            raise BridgeError("bridge closed the connection")
        try:
            reply = json.loads(line)
        except ValueError as exc:
            raise BridgeProtocolError(f"reply is not JSON: {line[:200]!r}") from exc
        if not isinstance(reply, dict):
            raise BridgeProtocolError("reply must be a JSON object")
        if "pixels" in reply:
            self.close()
            raise BridgeProtocolError(
                "the bridge sent a frame; bridges never send pixels, VidyaGym captures the "
                "game window (protocol 3)"
            )
        if "error" in reply:
            raise BridgeError(
                f"bridge error on {message.get('cmd')!r}: {reply['error']}"
            )
        return reply

    def hello(self) -> dict[str, Any]:
        """The handshake: the bridge's game, versions, and capabilities."""

        reply = self.request({"cmd": "hello", "protocol": BRIDGE_PROTOCOL_VERSION})
        if reply.get("protocol") != BRIDGE_PROTOCOL_VERSION:
            raise BridgeVersionMismatch(
                f"bridge speaks protocol {reply.get('protocol')!r}, "
                f"VidyaGym expects {BRIDGE_PROTOCOL_VERSION}"
            )
        return reply

    def reset(
        self, seed: int | None, options: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        """Build the start state `options` describe; options are converted to wire values."""

        return self.request(
            {"cmd": "reset", "seed": seed, "options": to_wire(options)}, timeout
        )

    def act(
        self,
        seq: int,
        action: Any,
        *,
        ticks: int | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send one wire-encoded action to apply now and hold; the reply must echo `seq`."""

        payload: dict[str, Any] = {"cmd": "act", "seq": seq, "action": action}
        if ticks is not None:
            payload["ticks"] = ticks
        reply = self.request(payload, timeout)
        if reply.get("seq") != seq:
            raise ContractViolation(
                f"bridge acknowledged seq {reply.get('seq')!r}, expected {seq} (stale reply)"
            )
        return reply

    def observe(self, timeout: float | None = None) -> tuple[dict[str, Any], float]:
        """The bridge's newest state; returns `(reply, t)` where `t` is the host time at the
        middle of the round trip, the best estimate of when the bridge read it."""

        sent = time.perf_counter()
        reply = self.request({"cmd": "observe"}, timeout)
        received = time.perf_counter()
        return reply, (sent + received) / 2

    def close(self) -> None:
        for resource in (self._reader, self._sock):
            try:
                if resource is not None:
                    resource.close()
            except OSError:
                pass
        self._reader = None
        self._sock = None


def _seconds(reply: dict[str, Any], key: str) -> float | None:
    value = reply.get(key)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or value < 0:
        raise BridgeProtocolError(f"{key} must be a non-negative number of ms, got {value!r}")
    return float(value) / 1000


def observed_from_reply(
    reply: dict[str, Any],
    t: float,
    observation: Any = None,
    epoch: int | None = None,
    frame_age: float | None = None,
) -> Observed:
    """An `observe` reply as an `Observed`. Event ages are converted to host time: the bridge
    measured them at reply time, which is `t` (the middle of the round trip)."""

    epoch = reply.get("epoch", epoch)
    events = []
    for event in reply.get("events", []):
        age = _seconds(event, "age_ms")
        events.append(
            GameEvent(
                seq=event["seq"],
                epoch=epoch,
                t=None if age is None else t - age,
                tick=event.get("tick"),
                kind=event["kind"],
                actor=event.get("actor"),
                payload=event.get("payload", {}),
            )
        )
    frame_interval = _seconds(reply, "frame_interval_ms")
    ready = reply.get("ready")
    frames = reply.get("frames")
    return Observed(
        observation=observation,
        t=t,
        events=tuple(events),
        epoch=epoch,
        action_seq=reply.get("seq"),
        ready=ready if isinstance(ready, bool) else None,
        frame_age=frame_age,
        frame_interval=frame_interval or None,
        frames=frames if isinstance(frames, int) else None,
        tick=reply.get("tick"),
        info=dict(reply.get("info", {})),
    )
