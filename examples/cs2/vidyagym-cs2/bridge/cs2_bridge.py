#!/usr/bin/env python3
"""VidyaGym bridge for Counter-Strike 2 (Source 2), reusable game-wide.

Route: official, unmodified client on a local `-insecure` listen server (never VAC-secured).
  * world setup (`reset`): Source 2's built-in loopback developer console (`-netconport`);
  * state + events (`observe`): Game State Integration (GSI) JSON posted by the game to a local
    HTTP listener (cfg/gamestate_integration_vidyagym.cfg, placed by `vidyagym install`);
  * actions: none here. `input.mode: host` means VidyaGym injects OS keyboard/mouse itself, so
    `act` only records `seq`. Frames are captured by VidyaGym, never by this bridge.

This process is the launch command: it starts the game, waits until the map is live, and only
then opens the bridge TCP port. It holds no task data: everything arrives in `reset` options.

Ports: bridge = PORT, GSI listener = PORT+1 (fixed in the cfg: 7778), netcon = PORT+2.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time

BRIDGE_VERSION = "0.1.0"
RESET_KEYS = {"map", "cvars", "console", "player", "bots", "speed", "settle_s"}
PLAYER_KEYS = {"pos", "yaw", "pitch", "weapon", "team"}
BOT_KEYS = {"team", "difficulty", "positions", "hold_hz"}


def log(msg: str) -> None:
    print(f"[cs2-bridge] {msg}", flush=True)


# --------------------------------------------------------------------------- netcon
class Netcon:
    """Client of Source 2's `-netconport` loopback console. A reader thread keeps all output."""

    def __init__(self, port: int):
        self.port = port
        self.sock: socket.socket | None = None
        self.lines: list[str] = []
        self.lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.counter = 0
        self.alive = False
        self.on_line = None  # optional callback(str) for every console line

    def connect(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), 2)
                self.sock.settimeout(None)
                self.alive = True
                threading.Thread(target=self._reader, daemon=True).start()
                return True
            except OSError:
                time.sleep(1.0)
        return False

    def _reader(self) -> None:
        buf = b""
        assert self.sock
        while True:
            try:
                data = self.sock.recv(65536)
            except OSError:
                break
            if not data:
                break
            buf += data
            *done, buf = buf.split(b"\n")
            with self.lock:
                for raw in done:
                    ln = raw.decode(errors="replace").rstrip("\r")
                    if ln.startswith("setpos ") and self.on_line:
                        self.on_line(ln)  # `getpos` replies: pose telemetry, not for the buffer
                        continue
                    self.lines.append(ln)
                if len(self.lines) > 5000:
                    del self.lines[:2500]
        self.alive = False

    def send(self, line: str) -> None:
        with self.send_lock:
            assert self.sock
            self.sock.sendall((line.strip() + "\n").encode())

    def query(self, line: str, timeout: float = 3.0, settle: float = 0.4) -> list[str]:
        """Run `line` and return the console output that follows it. Some commands (listplayers,
        status) answer asynchronously, after an echo sent behind them, so wait `settle` seconds."""
        with self.send_lock:
            self.counter += 1
            n = self.counter
        self.send(f"echo __VGS{n}__")
        self.send(line)
        time.sleep(settle)
        self.send(f"echo __VGE{n}__")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                try:
                    a = max(i for i, s in enumerate(self.lines) if s.strip() == f"__VGS{n}__")
                    b = max(i for i, s in enumerate(self.lines) if s.strip() == f"__VGE{n}__")
                    return [x for x in self.lines[a + 1 : b]]
                except ValueError:
                    pass
            time.sleep(0.02)
        return []


# --------------------------------------------------------------------------- bridge
class Bridge:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.nc = Netcon(args.netcon_port)
        self.gsi: dict | None = None
        self.gsi_at = 0.0
        self.gsi_count = 0
        self.lock = threading.Lock()
        self.epoch = 0
        self.tick = 0
        self.applied_seq: int | None = None
        self.events: list[dict] = []
        self.event_seq = 0
        self.prev: dict | None = None  # last cumulative counters seen by the event ledger
        self.base: dict = {}  # baselines captured at reset
        self.t0 = time.monotonic()
        self.bot_slots: list[list[float]] = []
        self.bot_ids: list[int] = []
        self.bot_hz = 10.0
        self.pump_stop = threading.Event()
        self.pump_gen = 0
        self.cur_map = args.map
        self.proc: subprocess.Popen | None = None
        self.built: dict = {}
        self.speed = 1.0
        self.pose: tuple[float, ...] | None = None  # x y z pitch yaw roll from `getpos`
        self.pose_at = 0.0
        self.nc.on_line = self._on_pose_line

    POSE_RE = re.compile(
        r"^setpos\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+);setang\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)")

    def _on_pose_line(self, ln: str) -> None:
        m = self.POSE_RE.match(ln)
        if m:
            self.pose, self.pose_at = tuple(float(v) for v in m.groups()), time.monotonic()

    def _pose_poll(self) -> None:
        """GSI hides the local player's position/view, so read it with `getpos` (~20 Hz)."""
        while self.nc.alive:
            try:
                self.nc.send("getpos")
            except OSError:
                return
            time.sleep(0.05)

    # ---- game process
    def start_game(self) -> None:
        a = self.args
        exe = os.path.join(a.game_dir, "game", "bin", "linuxsteamrt64", "cs2")
        cmd = [
            exe, "-insecure", "-novid", "-windowed", "-w", str(a.width), "-h", str(a.height),
            "-netconport", str(a.netcon_port), "+sv_lan", "1", "+sv_cheats", "1", "+map", a.map,
        ]
        log("launching: " + " ".join(cmd))
        self.proc = subprocess.Popen(cmd, cwd=os.path.dirname(exe))

    def stop_game(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    # ---- GSI ingestion + event ledger
    @staticmethod
    def _vec(s) -> list[float] | None:
        try:
            v = [float(x) for x in str(s).split(",")]
            return v if len(v) == 3 else None
        except ValueError:
            return None

    def _counters(self, data: dict) -> dict:
        p = data.get("player") or {}
        st = p.get("state") or {}
        ms = p.get("match_stats") or {}
        return {
            "kills": int(ms.get("kills", 0) or 0),
            "deaths": int(ms.get("deaths", 0) or 0),
            "score": int(ms.get("score", 0) or 0),
            "hs": int(st.get("round_killhs", 0) or 0),
            "health": int(st.get("health", 0) or 0),
        }

    def on_gsi(self, data: dict) -> None:
        now = time.monotonic()
        cur = self._counters(data)
        with self.lock:
            prev = self.prev
            self.gsi, self.gsi_at = data, now
            self.gsi_count += 1
            if prev is not None:
                dk = cur["kills"] - prev["kills"]
                for _ in range(max(0, min(dk, 10))):
                    self._event("kill", {"total": cur["kills"]}, now)
                dh = cur["hs"] - prev["hs"]
                if dh > 0 and dk > 0:
                    self._event("headshot", {"count": dh}, now)
                if cur["deaths"] > prev["deaths"]:
                    self._event("death", {}, now)
                if cur["health"] < prev["health"]:
                    self._event("hurt", {"health": cur["health"]}, now)
            self.prev = cur

    def _event(self, kind: str, payload: dict, at: float) -> None:
        self.events.append({"seq": self.event_seq, "kind": kind, "payload": payload, "at": at})
        self.event_seq += 1

    # ---- state snapshot (what the screen does not show plainly)
    def state(self) -> dict:
        with self.lock:
            d = self.gsi
            at = self.gsi_at
            base = dict(self.base)
        p = (d or {}).get("player") or {}
        st = p.get("state") or {}
        ms = p.get("match_stats") or {}
        pose = self.pose
        fresh_pose = pose is not None and time.monotonic() - self.pose_at < 3.0
        x, y, z, pit, yaw_, _roll = pose if pose else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        cp = math.cos(math.radians(pit))
        fwd = [cp * math.cos(math.radians(yaw_)), cp * math.sin(math.radians(yaw_)),
               -math.sin(math.radians(pit))]
        yaw, pitch = yaw_, pit
        pos = [x, y, z]
        clip, reserve = 0, 0
        for w in (p.get("weapons") or {}).values():
            if w.get("state") == "active":
                clip = int(w.get("ammo_clip", 0) or 0)
                reserve = int(w.get("ammo_reserve", 0) or 0)
        cur = self._counters(d or {})
        rnd = (d or {}).get("round") or {}
        return {
            "x": pos[0], "y": pos[1], "z": pos[2],
            "yaw": yaw, "pitch": pitch,
            "fwd_x": fwd[0], "fwd_y": fwd[1], "fwd_z": fwd[2],
            "health": float(cur["health"]), "alive": 1 if cur["health"] > 0 else 0,
            "ammo_clip": clip, "ammo_reserve": reserve,
            "kills": max(0, cur["kills"] - base.get("kills", 0)),
            "deaths": max(0, cur["deaths"] - base.get("deaths", 0)),
            "headshots": float(max(0, cur["hs"] - base.get("hs", 0))),
            "armor": float(st.get("armor", 0) or 0),
            "elapsed_s": time.monotonic() - self.t0,
            "bots": len(self.bot_ids),
            "live": 1 if (d is not None and time.monotonic() - at < 2.0 and fresh_pose) else 0,
            "round_live": 1 if rnd.get("phase") in ("live", None) else 0,
        }

    # ---- bot hold: keep (respawning) bots on their slots
    def _pump(self, gen: int) -> None:
        while not self.pump_stop.is_set() and gen == self.pump_gen:
            slots, ids = self.bot_slots, self.bot_ids
            if slots and ids and self.nc.alive:
                try:
                    self.nc.send(";".join(
                        f"setpos_player {uid} {s[0]:.2f} {s[1]:.2f} {s[2]:.2f}"
                        for uid, s in zip(ids, slots)))
                except OSError:
                    return
            time.sleep(1.0 / max(1.0, self.bot_hz * self.speed))

    def _active_weapon(self) -> str | None:
        p = (self.gsi or {}).get("player") or {}
        for w in (p.get("weapons") or {}).values():
            if w.get("state") == "active":
                return w.get("name")
        return None

    def _probe_bot(self, uid: int, spot, pos, home) -> bool:
        """True if `setpos_player uid` moved a real bot. For an unspawned bot id the engine moves
        the local player instead; detect that and put the player back."""
        if home:
            self.nc.send(home)
            time.sleep(0.12)
        self.nc.send(f"setpos_player {uid} {spot[0]} {spot[1]} {spot[2]}")
        time.sleep(0.2)
        pose = self.pose
        moved = bool(pose and pos and math.hypot(pose[0] - pos[0], pose[1] - pos[1]) > 30)
        if moved and home:
            self.nc.send(home)
            time.sleep(0.12)
        return not moved

    def _bot_ids(self) -> list[int]:
        ids = []
        for ln in self.nc.query("listplayers"):
            m = re.match(r"^B\s+(\d+)\s*:", ln.strip())
            if m:
                ids.append(int(m.group(1)))
        return sorted(ids)

    # ---- protocol
    def hello(self) -> dict:
        return {
            "protocol": 3, "game": "cs2", "game_version": "source2", "bridge_version": BRIDGE_VERSION,
            "capabilities": {"reset": "construct", "events_lossless": False, "deterministic": False,
                             "ready": False, "frame_times": False, "timescale": True},
        }

    def reset(self, seed, options: dict) -> dict:
        unknown = set(options) - RESET_KEYS
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        nc = self.nc
        self.pump_gen += 1  # stop the old pump
        self.bot_slots, self.bot_ids = [], []
        self.speed = float(options.get("speed", 1.0))
        nc.send("host_timescale 1")
        want_map = options.get("map")
        if want_map and want_map != self.cur_map:
            nc.send(f"map {want_map}")
            self.cur_map = want_map
            self._wait_live(90, need_new=True)
        for k, v in (options.get("cvars") or {}).items():
            nc.send(f"{k} {v}")
        for line in options.get("console") or []:
            nc.send(line)
        bots = options.get("bots") or {}
        if bots:
            bad = set(bots) - BOT_KEYS
            if bad:
                raise ValueError(f"unknown bots options: {sorted(bad)}")
        pl = options.get("player") or {}
        bad = set(pl) - PLAYER_KEYS
        if bad:
            raise ValueError(f"unknown player options: {sorted(bad)}")

        # bots: replace all existing ones with exactly the requested set
        slots = [list(map(float, s)) for s in bots.get("positions", [])]
        team = str(bots.get("team", "ct")).lower()
        diff = str(bots.get("difficulty", "")).strip()
        # Ensure team limits never block joining or spawning bots.
        nc.send("mp_limitteams 0;mp_autoteambalance 0;mp_humanteam any")
        nc.send(f"bot_join_team {team}")
        team_id = {"t": 2, "ct": 3}.get(str(pl.get("team", "ct")).lower(), 3)
        if not self.state()["alive"]:
            nc.send(f"jointeam {team_id}")
        self._wait_playable(None, 25, retry_team=team_id)
        pos = pl.get("pos")
        ang = f"setang {pl.get('pitch', 0)} {pl.get('yaw', 0)} 0"
        home = f"setpos {pos[0]} {pos[1]} {pos[2]};{ang}" if pos else None
        deadline = time.monotonic() + 40
        good: list[int] = []
        bad: set[int] = set()
        while time.monotonic() < deadline and len(good) < len(slots):
            for uid in self._bot_ids():
                if uid in good or uid in bad:
                    continue
                if self._probe_bot(uid, slots[len(good) % max(1, len(slots))], pos, home):
                    good.append(uid)
                else:  # never spawned (unassigned / team full): setpos_player would move *us*
                    bad.add(uid)
                    nc.send(f"kickid {uid}")
                if len(good) >= len(slots):
                    break
            if len(good) < len(slots):
                nc.send(f"bot_add_{team} {diff}".strip())
                time.sleep(0.6)
        for uid in set(self._bot_ids()) - set(good):  # surplus bots (bot_add adds in pairs)
            nc.send(f"kickid {uid}")
        ids = good
        self.bot_ids, self.bot_slots = ids[: len(slots)], slots
        self.bot_hz = float(bots.get("hold_hz", 10.0))
        if slots:
            threading.Thread(target=self._pump, args=(self.pump_gen,), daemon=True).start()
        # player pose + loadout
        weapon = pl.get("weapon")
        if weapon:
            nc.send(f"give {weapon}")
            nc.send(f"use {weapon}")
        pos = pl.get("pos")
        if pos:
            nc.send(f"setpos {pos[0]} {pos[1]} {pos[2]};setang {pl.get('pitch', 0)} {pl.get('yaw', 0)} 0")
        self._wait_playable(pos, 30)
        time.sleep(float(options.get("settle_s", 0.5)))
        if pos:  # one more nudge in case spawn/respawn moved us
            nc.send(f"setpos {pos[0]} {pos[1]} {pos[2]};setang {pl.get('pitch', 0)} {pl.get('yaw', 0)} 0")
            time.sleep(0.3)
        if weapon:  # make sure the requested weapon is actually in hand with ammo
            end = time.monotonic() + 8
            tries = 0
            while time.monotonic() < end:
                # `use <name>` is ignored by some builds; the slot keys always switch
                nc.send(f"use {weapon}" if tries % 4 == 0 else f"slot{(1, 2, 3)[tries % 3]}")
                tries += 1
                time.sleep(0.5)
                if self._active_weapon() == weapon and self.state()["ammo_clip"] > 0:
                    break
            else:
                raise RuntimeError(f"could not equip {weapon}")
        nc.send(f"host_timescale {self.speed}")
        # fresh ledger
        with self.lock:
            self.epoch += 1
            self.events, self.event_seq = [], 0
            self.applied_seq = None
            self.t0 = time.monotonic()
            self.prev = self._counters(self.gsi or {})
            self.base = dict(self.prev)
        built = {k: v for k, v in options.items() if k != "speed"}
        fp = hashlib.sha1(json.dumps(built, sort_keys=True).encode()).hexdigest()[:16]
        self.built = built
        return {"epoch": self.epoch, "tick": self.tick, "fingerprint": fp, "state": self.state(),
                "info": {"built": built, "bot_ids": self.bot_ids}}

    def _wait_live(self, timeout: float, need_new: bool = False) -> None:
        start_count = self.gsi_count
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.gsi and (not need_new or self.gsi_count > start_count + 3):
                m = (self.gsi.get("map") or {}).get("name", "")
                if m.endswith(self.cur_map):
                    return
            time.sleep(0.25)
        raise RuntimeError(f"map {self.cur_map} not live (no GSI)")

    def _wait_playable(self, pos, timeout: float, retry_team: int | None = None) -> None:
        deadline = time.monotonic() + timeout
        last_retry = 0.0
        s = self.state()
        while time.monotonic() < deadline:
            now = time.monotonic()
            s = self.state()
            ok = s["live"] and s["alive"] and (now - self.gsi_at < 2.0)
            if ok and pos:
                ok = abs(s["x"] - pos[0]) < 16 and abs(s["y"] - pos[1]) < 16
            if ok:
                return
            if now - last_retry >= 2.5:
                last_retry = now
                try:
                    self.nc.send("getpos")
                    if retry_team is not None and not s["alive"]:
                        self.nc.send(f"jointeam {retry_team}")
                    elif pos and s["alive"]:
                        self.nc.send(f"setpos {pos[0]} {pos[1]} {pos[2]}")
                except OSError:
                    pass
            time.sleep(0.2)
        raise RuntimeError(
            f"player not playable after reset (live={s['live']} alive={s['alive']} "
            f"gsi_age={time.monotonic() - self.gsi_at:.2f}s pose_age={time.monotonic() - self.pose_at:.2f}s "
            f"pos=({s['x']:.1f},{s['y']:.1f}) want={pos})"
        )

    def act(self, seq: int, action: dict) -> dict:
        self.applied_seq = seq  # host input driver applies keys/mouse; nothing to execute here
        return {"seq": seq}

    def observe(self) -> dict:
        now = time.monotonic()
        s = self.state()
        with self.lock:
            evs = self.events
            self.events = []
        out_ev = [{"seq": e["seq"], "kind": e["kind"], "age_ms": max(0.0, (now - e["at"]) * 1000),
                   "payload": e["payload"]} for e in evs]
        self.tick += 1
        return {"epoch": self.epoch, "seq": self.applied_seq, "tick": self.tick, "state": s,
                "events": out_ev, "info": {}}

    def close(self) -> dict:
        self.pump_gen += 1
        self.bot_slots = []
        try:
            self.nc.send("host_timescale 1")
        except OSError:
            pass
        return {"ok": True}

    def dispatch(self, req: dict) -> dict:
        cmd = req.get("cmd")
        if cmd == "hello":
            return self.hello()
        if cmd == "reset":
            return self.reset(req.get("seed"), req.get("options") or {})
        if cmd == "act":
            return self.act(int(req["seq"]), req.get("action") or {})
        if cmd == "observe":
            return self.observe()
        if cmd == "close":
            return self.close()
        if cmd == "debug_console":  # developer aid for `vidyagym bridge send`
            return {"lines": self.nc.query(str(req.get("line", "")), float(req.get("timeout", 3)))}
        if cmd == "debug_gsi":
            return {"gsi": self.gsi, "age_s": time.monotonic() - self.gsi_at}
        raise ValueError(f"unknown cmd {cmd!r}")

    # ---- servers
    def serve(self, port: int) -> None:
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(4)
        log(f"bridge listening on 127.0.0.1:{port}")
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn: socket.socket) -> None:
        f = conn.makefile("rwb")
        try:
            for raw in f:
                if not raw.strip():
                    continue
                try:
                    reply = self.dispatch(json.loads(raw))
                except Exception as e:  # reported to VidyaGym as an error reply
                    reply = {"error": f"{type(e).__name__}: {e}"}
                f.write((json.dumps(reply) + "\n").encode())
                f.flush()
        except OSError:
            pass
        finally:
            conn.close()


def gsi_server(bridge: Bridge, port: int) -> None:
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length", 0))
            try:
                bridge.on_gsi(json.loads(self.rfile.read(n) or b"{}"))
            except Exception as e:
                log(f"bad GSI payload: {e}")
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"GSI listener on 127.0.0.1:{port}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("VIDYAGYM_BRIDGE_PORT", 7777)))
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--map", default="aim_botz")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--ready-timeout", type=float, default=170)
    args = ap.parse_args()
    args.netcon_port = args.port + 2
    b = Bridge(args)
    signal.signal(signal.SIGTERM, lambda *_: (b.stop_game(), os._exit(0)))
    gsi_server(b, args.port + 1)
    b.start_game()
    if not b.nc.connect(args.ready_timeout):
        log("netcon never came up")
        b.stop_game()
        return 2
    b.nc.send("sv_cheats 1")
    threading.Thread(target=b._pose_poll, daemon=True).start()
    deadline = time.monotonic() + args.ready_timeout
    while time.monotonic() < deadline:
        if b.proc and b.proc.poll() is not None:
            log("game exited during boot")
            return 3
        out = " ".join(b.nc.query("status"))
        if "Running" in out and "Connected" in out:
            break
        time.sleep(1)
    else:
        log("server never reached Running/Connected")
        b.stop_game()
        return 4
    # world is ticking; the human may still be unassigned, so reset() handles joining a team.
    b.nc.send("jointeam 3")
    gsi_deadline = time.monotonic() + 25
    while b.gsi is None and time.monotonic() < gsi_deadline:
        time.sleep(0.5)
    threading.Thread(target=b.serve, args=(args.port,), daemon=True).start()
    while b.proc and b.proc.poll() is None:
        time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
