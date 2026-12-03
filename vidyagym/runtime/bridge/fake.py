"""A tiny reference bridge in Python: a real-time 1-D jump course over the wire protocol.

It exists for tests and as a readable example of what a game-side bridge does. The world runs
on its own thread at `fps` frames per second whether or not anyone is connected, like a game:
`act` only changes the held input, `observe` reads the newest state. It holds no task data:
`reset` builds the course in `options["course"]` (`{"length": L, "gaps": [...]}`) and echoes
what it built. Run it standalone with `python -m vidyagym.bridge.fake --port 7777`.

Like every bridge it sends no frames. The fake game has no real window either, so when
`$VIDYAGYM_FAKE_WINDOWS` is set it shows each frame in `<dir>/<port>.npy` instead, and
`read_window` stands in for capturing it (the tests patch `LocalHost.capture` with it).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
import socket
import threading
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

MAX_LENGTH = 15
FRAME = (16, 16, 3)
SPEED = 10.0
"""Cells per second while `move` is held."""
AIRTIME = 0.25
"""Seconds a jump stays in the air."""
# Only for the `ignore_course` fault: a bridge with the task hardcoded.
BUILT_IN = {"length": 12, "gaps": [3, 7, 10]}

OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=FRAME, dtype=np.uint8),
        "state": gym.spaces.Dict(
            {
                "x": gym.spaces.Box(0, MAX_LENGTH, shape=(), dtype=np.float32),
                "airborne": gym.spaces.Discrete(2),
            }
        ),
    }
)
ACTION_SPACE = gym.spaces.Dict(
    {"move": gym.spaces.Discrete(2), "jump": gym.spaces.Discrete(2)}
)

CAPABILITIES = {
    "reset": "construct",
    "events_lossless": True,
    "deterministic": False,
    "snapshot": True,
    "headless": True,
    "ready": True,
    "frame_times": True,
    "timescale": True,
}

FAKE_WINDOWS = "VIDYAGYM_FAKE_WINDOWS"
"""Directory where fake games show their window, one `<port>.npy` each."""

_LIVE_WINDOWS: dict[Path, tuple[float, np.ndarray]] = {}
"""In-process fast path for `read_window` so local tests avoid APFS rename spikes."""

FAULTS = {
    "stale_seq": "observe reports the action before the newest one",
    "hang_observe": "observe never answers",
    "slow_observe": "observe takes 30 ms to answer",
    "frozen_frames": "the window stops updating after reset",
    "blank_frames": "the window is black",
    "not_ready": "observe always says ready: false",
    "ignore_course": "reset builds a hardcoded course instead of options.course",
    "fps_physics": "movement is per frame, so it runs faster at a higher frame rate",
}


class FakeGame:
    """The world. `run()` advances it in real time; every other method holds `lock`."""

    def __init__(
        self,
        faults: frozenset[str] = frozenset(),
        fps: float = 60.0,
        jitter: float = 0.0,
        render_lag: float = 0.0,
        seed: int | None = None,
    ):
        self.faults = faults
        self.fps = fps
        self.jitter = jitter
        self.render_lag = render_lag
        self.lock = threading.Lock()
        self._io_lock = threading.Lock()
        self.stopped = threading.Event()
        self._random = random.Random(seed)
        self.epoch = -1
        self.tick = 0
        self.course: dict[str, Any] = {"length": MAX_LENGTH, "gaps": []}
        self.window: Path | None = None
        """Where this game shows its frames (see `read_window`)."""
        self.speed = SPEED
        self.x = 0.0
        self.air_left = 0.0
        self.held: dict[str, int] = {}
        self.pending: tuple[int, dict[str, int]] | None = None
        self.applied = -1
        self.acts = 0
        self.events: list[tuple[float, dict[str, Any]]] = []
        self.event_seq = 0
        self.reported: set[str] = set()
        self.frame = self._render()
        self.frame_t = time.perf_counter()
        self.shown: list[tuple[float, np.ndarray]] = [(self.frame_t, self.frame)]
        """Rendered frames not yet on screen (`render_lag`), oldest first."""
        self.frame_dt = 1 / fps
        self.frames = 0
        self.frames_since = 0
        self.snapshots: dict[str, tuple[Any, ...]] = {}

    # ------------------------------------------------------------------ world thread

    def run(self) -> None:
        """Frames on a fixed schedule (with `jitter` around it), like a vsynced game."""

        last = deadline = time.perf_counter()
        while not self.stopped.is_set():
            period = 1 / self.fps
            if self.jitter:
                period *= max(0.1, 1 + self._random.uniform(-self.jitter, self.jitter))
            deadline = max(deadline + period, time.perf_counter() - 1 / self.fps)
            while (remaining := deadline - time.perf_counter()) > 0:
                time.sleep(remaining if remaining > 0.002 else 0)
            now = time.perf_counter()
            with self.lock:
                shown = self._frame(now - last, now)
            if shown is not None:
                self._write_window(*shown)
            last = now

    def _frame(self, dt: float, now: float) -> tuple[float, np.ndarray] | None:
        self.tick += 1
        if self.pending is not None:
            self.applied, self.held = self.pending
            self.pending = None
        if "fps_physics" in self.faults:
            dt = 1 / 60
        if self.held.get("jump") and self.air_left <= 0:
            self.air_left = AIRTIME
        elif self.air_left > 0:
            self.air_left = max(0.0, self.air_left - dt)
        if self.held.get("move"):
            self.x = min(self.x + self.speed * dt, float(self.course["length"]))
        cell = int(self.x)
        if cell in self.course["gaps"] and self.air_left <= 0:
            self._event(now, f"fell:{cell}", "fell", {"x": cell})
        if self.x >= self.course["length"]:
            self._event(now, "goal", "goal_reached", {"x": cell})
        shown: tuple[float, np.ndarray] | None = None
        if "frozen_frames" not in self.faults or self.frames_since == 0:
            self.shown.append((now, self._render()))
            while len(self.shown) > 1 and self.shown[1][0] <= now - self.render_lag:
                self.shown.pop(0)
            self.frame_dt, self.frame_t, self.frame = now - self.frame_t, now, self.shown[0][1]
            if self.window is not None:
                _LIVE_WINDOWS[self.window] = (self.frame_t, self.frame.copy())
                shown = (self.frame_t, self.frame)
            self.frames += 1
        self.frames_since += 1
        return shown

    def _event(self, now: float, key: str, kind: str, payload: dict[str, Any]) -> None:
        if key in self.reported:
            return
        self.reported.add(key)
        self.events.append(
            (now, {"seq": self.event_seq, "tick": self.tick, "kind": kind, "payload": payload})
        )
        self.event_seq += 1

    # ------------------------------------------------------------------ commands

    def reset(self, seed: int | None, options: dict[str, Any]) -> dict[str, Any]:
        if "course" not in options:
            return {"error": "reset needs options.course {length, gaps}"}
        course = BUILT_IN if "ignore_course" in self.faults else options["course"]
        length = int(course["length"])
        if not 1 <= length <= MAX_LENGTH:
            return {"error": f"course length must be 1..{MAX_LENGTH}, got {length}"}
        self.course = {"length": length, "gaps": sorted(int(g) for g in course["gaps"])}
        self.speed = float(options.get("speed", self.speed))
        self.x = float(options.get("start_x", 0))
        self.air_left = 0.0
        reply = self._started()
        reply["info"] = {
            "built": {"course": self.course, "start_x": options.get("start_x", 0)}
        }
        return reply

    def snapshot(self) -> dict[str, Any]:
        snapshot_id = str(len(self.snapshots))
        self.snapshots[snapshot_id] = (dict(self.course), self.x, self.air_left)
        return {"id": snapshot_id}

    def restore(self, snapshot_id: str) -> dict[str, Any]:
        course, self.x, self.air_left = self.snapshots[snapshot_id]
        self.course = dict(course)
        return self._started()

    def _started(self) -> dict[str, Any]:
        self.epoch += 1
        self.held, self.pending, self.applied = {}, None, -1
        self.events, self.event_seq, self.reported = [], 0, set()
        self.frame = self._render()
        self.frame_t, self.frames_since = time.perf_counter(), 0
        self.shown = [(self.frame_t, self.frame)]
        self._show()
        state = f"{json.dumps(self.course)}:{self.x}:{self.air_left > 0}".encode()
        return {
            "epoch": self.epoch,
            "tick": self.tick,
            "fingerprint": hashlib.sha256(state).hexdigest(),
            "state": self.state(),
        }

    def act(self, seq: int, action: dict[str, int]) -> dict[str, Any]:
        self.acts += 1
        self.pending = (seq, dict(action))
        return {"seq": seq}

    def observe(self) -> dict[str, Any]:
        now = time.perf_counter()
        events = [
            {**event, "age_ms": (now - t) * 1000} for t, event in self.events
        ]
        self.events = []
        applied = self.applied - 1 if "stale_seq" in self.faults else self.applied
        reply = {
            "epoch": self.epoch,
            "seq": applied if applied >= 0 else None,
            "tick": self.tick,
            "state": self.state(),
            "events": events,
            "ready": self.pending is None
            and self.air_left <= 0
            and "not_ready" not in self.faults,
            "frame_interval_ms": self.frame_dt * 1000,
            "frames": self.frames,
        }
        return reply

    def state(self) -> dict[str, Any]:
        return {"x": round(self.x, 3), "airborne": int(self.air_left > 0)}

    def _show(self) -> None:
        """Put the newest shown frame on the window, with when it got there."""

        if self.window is None:
            return
        _LIVE_WINDOWS[self.window] = (self.frame_t, self.frame.copy())
        self._write_window(self.frame_t, self.frame)

    def _write_window(self, frame_t: float, frame: np.ndarray) -> None:
        if self.window is None or self.stopped.is_set():
            return
        with self._io_lock:
            if self.stopped.is_set():
                return
            scratch = self.window.with_suffix(".tmp")
            with open(scratch, "wb") as f:
                np.save(f, np.array([frame_t]))
                np.save(f, frame)
            os.replace(scratch, self.window)

    def _render(self) -> np.ndarray:
        image = np.zeros(FRAME, dtype=np.uint8)
        if "blank_frames" in self.faults:
            return image
        image[12:, :, 1] = 120
        for gap in self.course["gaps"]:
            image[12:, gap, :] = 0
        airborne = int(self.air_left > 0)
        cell = min(int(self.x), FRAME[1] - 1)
        # Brightness carries the position within the cell, so the frame moves with the state.
        image[10 - 3 * airborne, cell, :] = 128 + int(127 * (self.x - cell))
        return image


def read_window(directory: Path, port: int, shape: tuple[int, int] | None = None):
    """Capture the fake game on `port`: its window as a `vidyagym.capture.Frame`, scaled to
    `shape` = `(height, width)`."""

    from vidyagym.runtime.capture import Frame, resize
    HostError = importlib.import_module("vidyagym.runtime.host").HostError
    path = Path(directory) / f"{port}.npy"
    live = _LIVE_WINDOWS.get(path)
    if live is not None:
        shown, image = live[0], live[1].copy()
    else:
        try:
            with open(path, "rb") as f:
                shown, image = float(np.load(f)[0]), np.load(f)
        except (OSError, ValueError) as exc:
            raise HostError(503, f"no fake game window on port {port}") from exc
    if shape is not None:
        image = resize(image, *shape)
    return Frame(image, shown, {"pid": None, "title": f"fake-jump:{port}"})


def _send(conn: socket.socket, reply: dict[str, Any]) -> None:
    conn.sendall(json.dumps(reply).encode() + b"\n")


def serve_connection(conn: socket.socket, game: FakeGame, crash_after: int | None) -> bool:
    """Serve one client; returns False when the client asked the game to close."""

    reader = conn.makefile("rb")
    for line in reader:
        request = json.loads(line)
        cmd = request.get("cmd")
        if cmd == "hello":
            _send(
                conn,
                {
                    "protocol": 3,
                    "game": "fake-jump",
                    "game_version": "1",
                    "bridge_version": "2",
                    "capabilities": CAPABILITIES,
                },
            )
            continue
        if cmd == "close":
            _send(conn, {"ok": True})
            return False
        if cmd == "act" and crash_after is not None and game.acts >= crash_after:
            return True
        if cmd == "observe" and "hang_observe" in game.faults:
            time.sleep(2)
            return True
        if cmd == "observe" and "slow_observe" in game.faults:
            time.sleep(0.03)
        with game.lock:
            if cmd == "reset":
                reply = game.reset(request.get("seed"), request.get("options") or {})
            elif cmd == "act":
                reply = game.act(request["seq"], request.get("action") or {})
            elif cmd == "observe":
                reply = game.observe()
            elif cmd == "snapshot":
                reply = game.snapshot()
            elif cmd == "restore":
                if request.get("id") in game.snapshots:
                    reply = game.restore(request["id"])
                else:
                    reply = {"error": f"unknown snapshot {request.get('id')!r}"}
            else:
                reply = {"error": f"unknown cmd {cmd!r}"}
        _send(conn, reply)
    return True


class FakeBridgeServer:
    """Threaded fake bridge; `port=0` picks a free port."""

    def __init__(
        self,
        port: int = 0,
        faults: frozenset[str] | set[str] = frozenset(),
        crash_after: int | None = None,
        exit_on_close: bool = False,
        fps: float = 60.0,
        jitter: float = 0.0,
        render_lag: float = 0.0,
    ):
        """`render_lag` seconds pass between rendering a frame and showing it (in `observe`)."""

        unknown = set(faults) - set(FAULTS)
        if unknown:
            raise ValueError(f"unknown faults {sorted(unknown)}; choose from {sorted(FAULTS)}")
        self.faults = frozenset(faults)
        self.crash_after = crash_after
        self.exit_on_close = exit_on_close
        self.game = FakeGame(self.faults, fps=fps, jitter=jitter, render_lag=render_lag)
        self._server = socket.create_server(("127.0.0.1", port))
        self.port = self._server.getsockname()[1]
        if os.environ.get(FAKE_WINDOWS):
            self.game.window = Path(os.environ[FAKE_WINDOWS]) / f"{self.port}.npy"
            self.game._show()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._world = threading.Thread(target=self.game.run, daemon=True)
        self._stopped = threading.Event()

    def start(self) -> "FakeBridgeServer":
        self._world.start()
        self._thread.start()
        return self

    def _serve(self) -> None:
        while not self._stopped.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with conn:
                try:
                    keep_running = serve_connection(conn, self.game, self.crash_after)
                except OSError:
                    keep_running = True
            if not keep_running and self.exit_on_close:
                self.stop()

    def wait(self) -> None:
        self._thread.join()

    def stop(self) -> None:
        self._stopped.set()
        self.game.stopped.set()
        if self._world.is_alive():
            self._world.join(timeout=1.0)
        if self.game.window is not None:
            _LIVE_WINDOWS.pop(self.game.window, None)
        self._server.close()

    def __enter__(self) -> "FakeBridgeServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7777)
    parser.add_argument("--fault", action="append", default=[], choices=sorted(FAULTS))
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--jitter", type=float, default=0.0)
    parser.add_argument("--render-lag", type=float, default=0.0, help="Seconds.")
    parser.add_argument(
        "--exit-on-close",
        action="store_true",
        help="Exit when a client sends close (by default, keep running like a real game).",
    )
    args = parser.parse_args()
    server = FakeBridgeServer(
        args.port,
        faults=set(args.fault),
        exit_on_close=args.exit_on_close,
        fps=args.fps,
        jitter=args.jitter,
        render_lag=args.render_lag,
    ).start()
    print(f"fake bridge listening on 127.0.0.1:{server.port}", flush=True)
    server.wait()


if __name__ == "__main__":
    main()
