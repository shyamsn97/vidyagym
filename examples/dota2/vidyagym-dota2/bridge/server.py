"""VidyaGym bridge for Dota 2, host side.

Speaks the VidyaGym bridge protocol on 127.0.0.1:<port> and relays it to the vidyagym_dota2
custom game through the Dota 2 console (-netconport). The game side is
bridge/addon/scripts/vscripts/addon_game_mode.lua; this process only translates.

Started by bridge/launch.sh next to the game, it exits when the game exits. Standard library only.
Usage: python bridge/server.py --port 7797 --netcon 7798 --game-dir <dota 2 beta>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import sys
import threading
import time
from pathlib import Path

PROTOCOL = 3
BRIDGE_VERSION = "0.1.0"
ADDON = "vidyagym_dota2"
LAUNCH_CMD = f"dota_launch_custom_game {ADDON} dota"
MAX_UNITS = 16
UNIT_FIELDS = 7
N_ORDERS = 30
OBSERVE_TIMEOUT_S = 0.08
LINE = re.compile(r"(VG[A-Z_]+)(?: (.*))?$")
NOTABLE = re.compile(r"script error|vscript.*error|error.*\.lua|attempt to|stack traceback", re.I)

# Options a reset may carry; every key is required (the task sends them all).
OPTION_KEYS = {
    "hero", "opponent", "difficulty", "spawn", "enemy_spawn", "abilities", "build", "items",
    "pregame_s", "remove_neutrals", "side_lanes", "auto_attack",
}
DIFFICULTIES = {"passive", "easy", "medium", "hard", "unfair"}
NAME = re.compile(r"^[a-z0-9_]+$")

HERO_FIELDS = ["alive", "x", "y", "facing", "hp", "max_hp", "mana", "max_mana", "level", "gold",
               "last_hits", "denies", "kills", "deaths", "respawn_s", "souls", "damage", "move_speed"]
ENEMY_FIELDS = ["enemy_visible", "enemy_alive", "enemy_x", "enemy_y", "enemy_hp", "enemy_max_hp",
                "enemy_mana", "enemy_max_mana", "enemy_level", "enemy_kills", "enemy_deaths",
                "enemy_last_hits", "enemy_denies"]
INT_FIELDS = {"alive", "level", "enemy_visible", "enemy_alive", "enemy_level"}


def log(*parts: object) -> None:
    print("[vidyagym-bridge]", *parts, file=sys.stderr, flush=True)


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",")] if text else []


def decode_state(body: str) -> tuple[dict, int | None, list[dict], bool]:
    """Turn a VGS body (key=v,v|key=...) into (state, seq, events, started)."""

    fields = dict(part.split("=", 1) for part in body.split("|") if "=" in part)
    seq = int(float(fields.get("seq", "-1")))
    hero = _floats(fields.get("hero", "")) or [0.0] * len(HERO_FIELDS)
    enemy = _floats(fields.get("enemy", "")) or [0.0] * len(ENEMY_FIELDS)
    abilities = _floats(fields.get("abilities", "")) or [0.0] * 8
    towers = _floats(fields.get("towers", "")) or [0.0, 1.0, 0.0, 1.0]
    rows = [_floats(r) for r in fields.get("units", "").split(";") if r]
    units = [r[:UNIT_FIELDS] for r in rows[:MAX_UNITS]]
    units += [[0.0] * UNIT_FIELDS for _ in range(MAX_UNITS - len(units))]
    state: dict = {"phase": int(float(fields.get("phase", "0"))), "game_time": float(fields.get("t", "0"))}
    for name, value in list(zip(HERO_FIELDS, hero)) + list(zip(ENEMY_FIELDS, enemy)):
        state[name] = int(value) if name in INT_FIELDS else value
    state["ability_levels"] = abilities[:4]
    state["ability_cooldowns"] = abilities[4:8]
    state["units"] = units
    state["unit_count"] = min(len(rows), MAX_UNITS)
    state["tower_hp"], state["tower_max_hp"], state["enemy_tower_hp"], state["enemy_tower_max_hp"] = towers
    events = []
    for item in fields.get("events", "").split(";"):
        if not item:
            continue
        seq_text, kind, age, payload = (item.split(":", 3) + ["", "", "", ""])[:4]
        events.append({"seq": int(seq_text), "kind": kind, "age_ms": float(age), "payload": {"name": payload}})
    return state, (None if seq < 0 else seq), events, fields.get("started") == "1"


class Console:
    """The game's console over -netconport: send commands, dispatch the VG lines it prints."""

    def __init__(self, port: int, on_line) -> None:
        self.port = port
        self.on_line = on_line
        self.sock: socket.socket | None = None
        self.lock = threading.Lock()
        self.connected = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            try:
                sock = socket.create_connection(("127.0.0.1", self.port), timeout=2)
            except OSError:
                time.sleep(1)
                continue
            sock.settimeout(None)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self.lock:
                self.sock = sock
            self.connected.set()
            log("console connected on port", self.port)
            buf = b""
            try:
                while True:
                    data = sock.recv(65536)
                    if not data:
                        break
                    buf += data
                    *lines, buf = buf.split(b"\n")
                    for raw in lines:
                        text = raw.decode("utf-8", "replace").rstrip("\r")
                        match = LINE.search(text) if "VG" in text else None
                        if match:
                            self.on_line(match.group(1), match.group(2) or "")
                        elif NOTABLE.search(text):
                            log("game:", text[:400])
            except OSError:
                pass
            self.connected.clear()
            with self.lock:
                self.sock = None
            log("console disconnected")
            time.sleep(1)

    def send(self, *commands: str) -> None:
        if not self.connected.wait(timeout=30):
            raise RuntimeError("the game console (-netconport) is not reachable")
        payload = "".join(c + "\n" for c in commands).encode()
        with self.lock:
            if self.sock is None:
                raise RuntimeError("the game console disconnected")
            self.sock.sendall(payload)


class Game:
    """What the helper knows about the custom game, fed by console lines."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.ready_count = 0          # VGREADY lines seen (one per map load)
        self.configured_at = -1       # ready_count when the last config was sent
        self.acks: dict[str, str] = {}
        self.started: dict[str, str] = {}
        self.errors: dict[str, str] = {}
        self.chunks: dict[str, dict[int, str]] = {}
        self.replies: dict[str, tuple[dict, int | None]] = {}
        self.events: list[dict] = []  # from every state reply, also late ones nobody waited for
        self.latest: tuple[dict, int | None] | None = None

    def on_line(self, kind: str, rest: str) -> None:
        with self.cond:
            if kind == "VGREADY":
                self.ready_count += 1
                log("game script ready (map load", self.ready_count, ")")
            elif kind == "VGCONFIG":
                self.acks[rest.strip()] = rest
            elif kind == "VGSTARTED":
                tag, _, info = rest.partition(" ")
                self.started[tag] = info
                log("match started", rest)
            elif kind == "VGERROR":
                tag, _, msg = rest.partition(" ")
                self.errors[tag] = msg
                log("game error", rest)
            elif kind == "VGS":
                req, part, body = (rest.split(" ", 2) + ["", ""])[:3]
                index, _, total = part.partition("/")
                got = self.chunks.setdefault(req, {})
                got[int(index)] = body
                if len(got) == int(total):
                    del self.chunks[req]
                    state, seq, events, _ = decode_state("".join(got[i] for i in sorted(got)))
                    self.events += events
                    self.latest = (state, seq)
                    self.replies = {req: (state, seq)}
            elif kind in {"VGBOT", "VGSTATE_CHANGE", "VGDEBUG", "VGSTATUS"}:
                log(kind, rest)
            self.cond.notify_all()

    def wait(self, predicate, timeout: float):
        deadline = time.monotonic() + timeout
        with self.cond:
            while True:
                value = predicate()
                if value:
                    return value
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self.cond.wait(left)


class Bridge:
    def __init__(self, netcon: int, game_dir: Path) -> None:
        self.game = Game()
        self.console = Console(netcon, self.game.on_line)
        self.game_version = self._version(game_dir)
        self.epoch = 0
        self.seq: int | None = None
        self.req = 0
        self.options: dict | None = None
        self.lock = threading.Lock()
        threading.Thread(target=self._boot, daemon=True).start()

    @staticmethod
    def _version(game_dir: Path) -> str:
        try:
            text = (game_dir / "game" / "dota" / "steam.inf").read_text()
        except OSError:
            return "unknown"
        found = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        return f"{found.get('ClientVersion', '?')} ({found.get('VersionDate', '?')})"

    def _boot(self) -> None:
        """Load the custom game as soon as the console answers, so the first reset is quick."""
        try:
            self.console.send(LAUNCH_CMD)
            log("requested", LAUNCH_CMD)
        except RuntimeError as exc:
            log("boot:", exc)

    # protocol -------------------------------------------------------------------------
    def handle(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        if cmd == "hello":
            return {"protocol": PROTOCOL, "game": "dota2", "game_version": self.game_version,
                    "bridge_version": BRIDGE_VERSION,
                    "capabilities": {"reset": "construct (reloads the custom game map)",
                                     "events_lossless": True, "deterministic": False,
                                     "ready": False, "frame_times": False}}
        if cmd == "reset":
            return self.reset(msg.get("options") or {}, msg.get("seed"))
        if cmd == "act":
            return self.act(msg)
        if cmd == "observe":
            return self.observe()
        if cmd == "close":
            if self.seq is not None:
                self.console.send(f"vg_act {self.seq} 1")
            return {"ok": True}
        return {"error": f"unknown command {cmd!r}"}

    def _validate(self, options: dict) -> dict:
        unknown = set(options) - OPTION_KEYS
        missing = OPTION_KEYS - set(options)
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        if missing:
            raise ValueError(f"missing reset options: {sorted(missing)}")
        for key in ("hero", "opponent"):
            if not NAME.match(str(options[key])):
                raise ValueError(f"bad {key}: {options[key]!r}")
        if options["difficulty"] not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {sorted(DIFFICULTIES)}")
        if len(options["abilities"]) != 4:
            raise ValueError("abilities must name exactly 4 abilities (cast orders 26..29)")
        for key in ("abilities", "build", "items"):
            for name in options[key]:
                if not NAME.match(str(name)):
                    raise ValueError(f"bad name in {key}: {name!r}")
        for key in ("spawn", "enemy_spawn"):
            if len(options[key]) != 2:
                raise ValueError(f"{key} must be [x, y]")
        return options

    def reset(self, options: dict, seed) -> dict:
        try:
            options = self._validate(options)
        except ValueError as exc:
            return {"error": str(exc)}
        with self.lock:
            self.epoch += 1
            tag = f"e{self.epoch}-{os.getpid()}"
        game = self.game
        # A map whose script has not been configured yet can be used as is; otherwise reload.
        if not (game.ready_count > 0 and game.configured_at < game.ready_count):
            seen = game.ready_count
            self.console.send(LAUNCH_CMD)
            log("reset", tag, "reloading the map")
            if game.wait(lambda: game.ready_count > seen, 240) is None:
                return {"error": "the custom game did not load within 240 s"}
        game.configured_at = game.ready_count
        commands = []
        for key, value in (("hero", options["hero"]), ("opponent", options["opponent"]),
                           ("difficulty", options["difficulty"]),
                           ("spawn_x", options["spawn"][0]), ("spawn_y", options["spawn"][1]),
                           ("enemy_spawn_x", options["enemy_spawn"][0]),
                           ("enemy_spawn_y", options["enemy_spawn"][1]),
                           ("pregame", options["pregame_s"]),
                           ("remove_neutrals", int(bool(options["remove_neutrals"]))),
                           ("side_lanes", int(bool(options["side_lanes"]))),
                           ("auto_attack", int(bool(options["auto_attack"])))):
            commands.append(f"vg_set {key} {value}")
        for key in ("abilities", "build", "items"):
            commands += [f"vg_add {key} {name}" for name in options[key]]
        commands.append(f"vg_go {tag}")
        self.console.send(*commands)
        if game.wait(lambda: tag in game.acks or tag in game.errors, 20) is None:
            return {"error": "the game did not accept the reset settings"}
        if tag in game.errors:
            return {"error": game.errors[tag]}
        started = game.wait(lambda: game.started.get(tag), 180)
        if started is None:
            return {"error": "the match did not start within 180 s of the settings"}
        info = dict(kv.split("=", 1) for kv in started.split() if "=" in kv)
        if info.get("hero") != options["hero"] or info.get("enemy") != options["opponent"]:
            return {"error": f"wrong heroes spawned: {started}"}
        self.seq = None
        self.options = options
        reply = self._read_state(timeout=2.0)
        if reply is None:
            return {"error": "no state after the match started"}
        state = reply[0]
        with game.cond:
            game.events = []
        built = dict(options)
        fingerprint = hashlib.sha256(json.dumps(built, sort_keys=True).encode()).hexdigest()[:16]
        return {"epoch": self.epoch, "fingerprint": fingerprint, "state": state,
                "info": {"built": built, "spawned": info}}

    def act(self, msg: dict) -> dict:
        seq = int(msg["seq"])
        order = (msg.get("action") or {}).get("order", 0)
        if not isinstance(order, int) or not 0 <= order < N_ORDERS:
            return {"error": f"order must be an int in [0, {N_ORDERS})"}
        self.console.send(f"vg_act {seq} {order}")
        self.seq = seq
        return {"seq": seq}

    def _read_state(self, timeout: float) -> tuple[dict, int | None] | None:
        with self.lock:
            self.req += 1
            req = str(self.req)
        self.console.send(f"vg_obs {req}")
        return self.game.wait(lambda: self.game.replies.get(req), timeout)

    def observe(self) -> dict:
        reply = self._read_state(OBSERVE_TIMEOUT_S)
        game = self.game
        with game.cond:
            fresh = reply is not None
            reply = reply or game.latest
            events, game.events = game.events, []
        if reply is None:
            return {"error": "no state from the game yet"}
        state, seq = reply
        return {"epoch": self.epoch, "seq": seq, "state": state, "events": events,
                "info": {"fresh": fresh}}


def serve(bridge: Bridge, port: int) -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port))
    server.listen(1)
    log("listening on 127.0.0.1:%d" % port)
    while True:
        conn, _ = server.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with conn, conn.makefile("rwb") as stream:
            for raw in stream:
                try:
                    reply = bridge.handle(json.loads(raw))
                except Exception as exc:  # report, keep serving
                    reply = {"error": f"{type(exc).__name__}: {exc}"}
                stream.write((json.dumps(reply) + "\n").encode())
                stream.flush()


def watch_parent() -> None:
    parent = os.getppid()
    while os.getppid() == parent:
        time.sleep(1)
    log("game exited; stopping")
    os._exit(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--netcon", type=int, required=True)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--no-watch-parent", action="store_true")
    args = ap.parse_args()
    if not args.no_watch_parent:
        threading.Thread(target=watch_parent, daemon=True).start()
    serve(Bridge(args.netcon, args.game_dir), args.port)


if __name__ == "__main__":
    main()
