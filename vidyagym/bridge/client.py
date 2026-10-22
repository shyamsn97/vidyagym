"""Newline-delimited JSON over TCP, with optional raw pixel frames after a reply."""

from __future__ import annotations

import json
import socket
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from vidyagym.bridge.codec import BridgeProtocolError

BRIDGE_PROTOCOL_VERSION = 1


class BridgeError(RuntimeError):
    """The bridge reported an error, closed the connection, or could not be reached."""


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
        self, message: dict[str, Any]
    ) -> tuple[dict[str, Any], np.ndarray | None]:
        if self._sock is None:
            raise BridgeError("not connected")
        try:
            self._sock.sendall(
                json.dumps(message, separators=(",", ":")).encode() + b"\n"
            )
            line = self._reader.readline()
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
        data = self._reader.read(nbytes)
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
