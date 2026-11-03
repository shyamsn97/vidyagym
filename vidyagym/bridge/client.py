"""Newline-delimited JSON over TCP, with optional raw pixel frames after a reply."""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.bridge.codec import BridgeProtocolError, to_wire
from vidyagym.runtime.env import ContractViolation
from vidyagym.schemas import GameEvent, Observed

BRIDGE_PROTOCOL_VERSION = 2
BRIDGE_HOST_ENV = "VIDYAGYM_BRIDGE_HOST"


def bridge_host() -> str:
    """Where bridges listen: this machine, or the host as seen from the builder sandbox."""

    return os.environ.get(BRIDGE_HOST_ENV, "127.0.0.1")


def frame_option(observation_space: gym.Space | None) -> dict[str, Any]:
    """The `frame: [height, width]` reset option a pixel observation space asks for."""

    if isinstance(observation_space, gym.spaces.Dict) and "pixels" in observation_space.spaces:
        height, width, _ = observation_space["pixels"].shape
        return {"frame": [height, width]}
    return {}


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

    def request(
        self, message: dict[str, Any], timeout: float | None = None
    ) -> tuple[dict[str, Any], np.ndarray | None]:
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
        pixels = self._read_pixels(reply.get("pixels"))
        if "error" in reply:
            raise BridgeError(
                f"bridge error on {message.get('cmd')!r}: {reply['error']}"
            )
        return reply, pixels

    def hello(self) -> dict[str, Any]:
        """The handshake: the bridge's game, versions, and capabilities."""

        reply, _ = self.request({"cmd": "hello", "protocol": BRIDGE_PROTOCOL_VERSION})
        if reply.get("protocol") != BRIDGE_PROTOCOL_VERSION:
            raise BridgeVersionMismatch(
                f"bridge speaks protocol {reply.get('protocol')!r}, "
                f"VidyaGym expects {BRIDGE_PROTOCOL_VERSION}"
            )
        return reply

    def reset(
        self, seed: int | None, options: dict[str, Any], timeout: float | None = None
    ) -> tuple[dict[str, Any], np.ndarray | None]:
        """Build the start state `options` describe; options are converted to wire values."""

        return self.request(
            {"cmd": "reset", "seed": seed, "options": to_wire(options)}, timeout
        )

    def act(self, seq: int, action: Any, timeout: float | None = None) -> dict[str, Any]:
        """Send one wire-encoded action to apply now and hold; the reply must echo `seq`."""

        reply, _ = self.request({"cmd": "act", "seq": seq, "action": action}, timeout)
        if reply.get("seq") != seq:
            raise ContractViolation(
                f"bridge acknowledged seq {reply.get('seq')!r}, expected {seq} (stale reply)"
            )
        return reply

    def observe(
        self, *, pixels: bool = True, timeout: float | None = None
    ) -> tuple[dict[str, Any], np.ndarray | None, float]:
        """The bridge's newest state; returns `(reply, pixels, t)` where `t` is the host time
        at the middle of the round trip, the best estimate of when the bridge read it."""

        message: dict[str, Any] = {"cmd": "observe"}
        if not pixels:
            message["pixels"] = False
        sent = time.perf_counter()
        reply, frame = self.request(message, timeout)
        received = time.perf_counter()
        return reply, frame, (sent + received) / 2

    def _read_pixels(self, header: Any) -> np.ndarray | None:
        if header is None:
            return None
        if (
            not isinstance(header, dict)
            or "shape" not in header
            or "nbytes" not in header
        ):
            raise BridgeProtocolError("pixels header needs 'shape' and 'nbytes'")
        dtype = np.dtype(header.get("dtype", "uint8"))
        shape = tuple(int(n) for n in header["shape"])
        nbytes = int(header["nbytes"])
        if nbytes != int(np.prod(shape)) * dtype.itemsize:
            raise BridgeProtocolError(
                f"pixels nbytes {nbytes} does not match shape {shape}"
            )
        try:
            data = self._reader.read(nbytes)
        except TimeoutError as exc:
            self.close()
            raise BridgeTimeout(
                "the frame after the reply did not arrive in time"
            ) from exc
        if len(data) != nbytes:
            self.close()
            raise BridgeError("bridge closed the connection mid-frame")
        return np.frombuffer(data, dtype=dtype).reshape(shape).copy()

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
    reply: dict[str, Any], t: float, observation: Any = None, epoch: int | None = None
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
        frame_age=_seconds(reply, "frame_age_ms"),
        frame_interval=frame_interval or None,
        frames=frames if isinstance(frames, int) else None,
        tick=reply.get("tick"),
        info=dict(reply.get("info", {})),
    )
