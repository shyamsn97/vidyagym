"""A tiny reference bridge in Python: a 1-D jump course over the real wire protocol.

It exists for tests and as a readable example of what a game-side bridge does. It holds no task
data: `reset` builds the course in `options["course"]` (`{"length": L, "gaps": [...]}`), renders
frames at `options["frame"]`, and echoes what it built. Run it standalone with
`python -m vidyagym.bridge.fake --port 7777`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import threading
from typing import Any

import gymnasium as gym
import numpy as np

MAX_LENGTH = 15
FRAME = (16, 16, 3)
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
    "clock": "exact_tick",
    "exact_action_ticks": True,
    "reset": "construct",
    "events_lossless": True,
    "pixels": "synced",
    "deterministic": True,
    "snapshot": True,
    "headless": True,
}


class FakeGame:
    def __init__(self, faults: frozenset[str] = frozenset()):
        self.faults = faults
        self.epoch = -1
        self.tick = 0
        self.x = 0
        self.airborne = 0
        self.event_seq = 0
        self.steps = 0
        self.snapshots: dict[str, tuple[dict[str, Any], int, int, int]] = {}
        self.course: dict[str, Any] = {"length": MAX_LENGTH, "gaps": []}
        self.shape = FRAME

    def reset(self, seed: int | None, options: dict[str, Any]) -> dict[str, Any]:
        if "course" not in options or "frame" not in options:
            return {
                "error": "reset needs options.course {length, gaps} and options.frame"
            }
        course = BUILT_IN if "ignore_course" in self.faults else options["course"]
        length = int(course["length"])
        if not 1 <= length <= MAX_LENGTH:
            return {"error": f"course length must be 1..{MAX_LENGTH}, got {length}"}
        self.course = {"length": length, "gaps": sorted(int(g) for g in course["gaps"])}
        self.shape = (*options["frame"], 3)
        self.tick = 0
        self.x = int(options.get("start_x", 0))
        self.airborne = 0
        reply = self._started()
        reply["info"] = {
            "built": {"course": self.course, "start_x": options.get("start_x", 0)}
        }
        return reply

    def snapshot(self) -> dict[str, Any]:
        snapshot_id = str(len(self.snapshots))
        self.snapshots[snapshot_id] = (self.course, self.tick, self.x, self.airborne)
        return {"id": snapshot_id}

    def restore(self, snapshot_id: str) -> dict[str, Any]:
        self.course, self.tick, self.x, self.airborne = self.snapshots[snapshot_id]
        return self._started()

    def _started(self) -> dict[str, Any]:
        self.epoch += 1
        self.event_seq = 0
        self.steps = 0
        state = f"{json.dumps(self.course)}:{self.x}:{self.airborne}".encode()
        return {
            "epoch": self.epoch,
            "tick": self.tick,
            "fingerprint": hashlib.sha256(state).hexdigest(),
            "state": self.state(),
        }

    def step(self, seq: int, action: dict[str, int], ticks: int) -> dict[str, Any]:
        self.steps += 1
        start = self.tick
        events = []
        if action.get("jump") and not self.airborne:
            self.airborne = 1
        elif self.airborne:
            self.airborne = 0
        if action.get("move"):
            self.x = min(self.x + 1, self.course["length"])
        self.tick += ticks + ("bad_ticks" in self.faults)
        if self.x in self.course["gaps"] and not self.airborne:
            events.append(self._event("fell", {"x": self.x}))
        if self.x >= self.course["length"]:
            events.append(self._event("goal_reached", {"x": self.x}))
        return {
            "seq": seq - 1 if "stale_seq" in self.faults else seq,
            "epoch": self.epoch,
            "start_tick": start,
            "end_tick": self.tick,
            "state": self.state(),
            "events": events,
        }

    def _event(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        event = {
            "seq": self.event_seq,
            "tick": self.tick,
            "kind": kind,
            "payload": payload,
        }
        self.event_seq += 1
        return event

    def state(self) -> dict[str, Any]:
        return {"x": float(self.x), "airborne": self.airborne}

    def frame(self) -> np.ndarray:
        """The rendered view, downscaled to the size reset asked for."""

        image = np.zeros(FRAME, dtype=np.uint8)
        image[12:, :, 1] = 120
        for gap in self.course["gaps"]:
            image[12:, gap, :] = 0
        image[10 - 3 * self.airborne, min(self.x, FRAME[1] - 1), :] = 255
        rows = np.arange(self.shape[0]) * FRAME[0] // self.shape[0]
        cols = np.arange(self.shape[1]) * FRAME[1] // self.shape[1]
        return image[rows][:, cols]


def _send(
    conn: socket.socket, reply: dict[str, Any], frame: np.ndarray | None = None
) -> None:
    if frame is not None and "error" not in reply:
        data = frame.tobytes()
        reply["pixels"] = {
            "shape": list(frame.shape),
            "dtype": "uint8",
            "nbytes": len(data),
        }
        conn.sendall(json.dumps(reply).encode() + b"\n" + data)
        return
    conn.sendall(json.dumps(reply).encode() + b"\n")


def serve_connection(
    conn: socket.socket, game: FakeGame, crash_after: int | None
) -> bool:
    """Serve one client; returns False when the client asked the game to close."""

    reader = conn.makefile("rb")
    for line in reader:
        request = json.loads(line)
        cmd = request.get("cmd")
        if cmd == "hello":
            _send(
                conn,
                {
                    "protocol": 1,
                    "game": "fake-jump",
                    "game_version": "1",
                    "bridge_version": "1",
                    "capabilities": CAPABILITIES,
                },
            )
        elif cmd == "reset":
            reply = game.reset(request.get("seed"), request.get("options") or {})
            _send(conn, reply, None if "no_pixels" in game.faults else game.frame())
        elif cmd == "snapshot":
            _send(conn, game.snapshot())
        elif cmd == "restore":
            if request.get("id") not in game.snapshots:
                _send(conn, {"error": f"unknown snapshot {request.get('id')!r}"})
                continue
            reply = game.restore(request["id"])
            _send(conn, reply, None if "no_pixels" in game.faults else game.frame())
        elif cmd == "step":
            if crash_after is not None and game.steps >= crash_after:
                return True
            reply = game.step(
                request["seq"], request.get("action") or {}, request.get("ticks", 1)
            )
            _send(conn, reply, None if "no_pixels" in game.faults else game.frame())
        elif cmd == "close":
            _send(conn, {"ok": True})
            return False
        else:
            _send(conn, {"error": f"unknown cmd {cmd!r}"})
    return True


class FakeBridgeServer:
    """Threaded fake bridge; `port=0` picks a free port."""

    def __init__(
        self,
        port: int = 0,
        faults: frozenset[str] | set[str] = frozenset(),
        crash_after: int | None = None,
        exit_on_close: bool = False,
    ):
        self.faults = frozenset(faults)
        self.crash_after = crash_after
        self.exit_on_close = exit_on_close
        self._server = socket.create_server(("127.0.0.1", port))
        self.port = self._server.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._stopped = threading.Event()

    def start(self) -> "FakeBridgeServer":
        self._thread.start()
        return self

    def _serve(self) -> None:
        game = FakeGame(self.faults)
        while not self._stopped.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            with conn:
                keep_running = serve_connection(conn, game, self.crash_after)
            if not keep_running and self.exit_on_close:
                self._stopped.set()

    def wait(self) -> None:
        self._thread.join()

    def stop(self) -> None:
        self._stopped.set()
        self._server.close()

    def __enter__(self) -> "FakeBridgeServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7777)
    parser.add_argument("--fault", action="append", default=[])
    parser.add_argument(
        "--exit-on-close",
        action="store_true",
        help="Exit when a client sends close (by default, keep running like a real game).",
    )
    args = parser.parse_args()
    server = FakeBridgeServer(
        args.port, faults=set(args.fault), exit_on_close=args.exit_on_close
    ).start()
    print(f"fake bridge listening on 127.0.0.1:{server.port}", flush=True)
    server.wait()


if __name__ == "__main__":
    main()
