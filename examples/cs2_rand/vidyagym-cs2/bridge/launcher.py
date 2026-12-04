"""VidyaGym bridge for Counter-Strike 2 (host side).

Starts the game (local -insecure listen server) and serves the VidyaGym bridge protocol (v3).
World setup and ground-truth telemetry come from the in-engine VScript (`vscripts/cs2_bridge.js`,
installed over a map script): it logs `VGS`/`VGE` lines which arrive on the game's own netconport
console; world-building is requested with the `vg reset <json>` console command. Input is injected
by VidyaGym on the host (`input.mode: host`), so `act` only acknowledges `seq`.

Nothing here knows a task: every number (arena region, bot count, cvars, spawn) arrives in
`reset(options)`.
"""

import argparse
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque

CON_PORT = 2121
BRIDGE_VERSION = "0.1.0"


def log(msg):
    print(f"[cs2-bridge] {msg}", flush=True)


class Console:
    """Plain-text netconport client: sends commands, parses VGS/VGE lines from the stream."""

    def __init__(self, port):
        self.port = port
        self.sock = None
        self.lock = threading.Lock()
        self.state = None
        self.state_at = 0.0
        self.events = deque()
        self.script_live = False
        self.lines = deque(maxlen=200)
        self.errors = deque(maxlen=20)
        self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        buf = b""
        while not self.stop:
            if self.sock is None:
                try:
                    self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=2)
                    self.sock.settimeout(1.0)
                    log("netconport connected")
                except OSError:
                    time.sleep(1.0)
                    continue
            try:
                data = self.sock.recv(1 << 16)
                if not data:
                    self.sock = None
                    continue
            except socket.timeout:
                continue
            except OSError:
                self.sock = None
                continue
            buf += data
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                self._line(raw.decode(errors="replace").rstrip("\r"), time.monotonic())

    def _line(self, line, now):
        i = line.find("VG")
        if i < 0:
            return
        line = line[i:]
        tag, _, body = line.partition(" ")
        try:
            if tag == "VGS":
                st = json.loads(body)
                with self.lock:
                    self.state, self.state_at = st, now
            elif tag == "VGE":
                ev = json.loads(body)
                with self.lock:
                    self.events.append((now, ev))
            elif tag == "VGH":
                self.script_live = True
                log("in-engine script is live")
            elif tag == "VGERR":
                self.errors.append(body)
                log(f"script error: {body}")
        except ValueError:
            pass

    def send(self, cmd):
        with self.lock:
            sock = self.sock
        if sock is None:
            raise RuntimeError("netconport not connected")
        sock.sendall((cmd + "\n").encode())

    def send_json(self, cmd, obj, piece=150):
        """Console lines are length-limited: ship big payloads in numbered chunks."""
        body = json.dumps(obj, separators=(",", ":"))
        parts = [body[i:i + piece] for i in range(0, len(body), piece)] or [""]
        for k, part in enumerate(parts):
            self.send(f"vg chunk {k} {len(parts)} {cmd} {part}")

    def snapshot(self):
        with self.lock:
            return self.state, self.state_at

    def drain(self):
        with self.lock:
            out, self.events = list(self.events), deque()
        return out


class Bridge:
    def __init__(self, con, args):
        self.con = con
        self.args = args
        self.epoch = 0
        self.seq = None
        self.applied = None
        self.cvars = {}
        self.ev_seq = 0
        self.bots_built = None

    # -- helpers ------------------------------------------------------------------------------
    def wait(self, pred, timeout, what):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            v = pred()
            if v:
                return v
            time.sleep(0.05)
        raise RuntimeError(f"timeout waiting for {what}")

    def fresh_state(self, max_age=0.5):
        st, at = self.con.snapshot()
        if st is None or time.monotonic() - at > max_age:
            return None
        return st

    def ready(self):
        st = self.fresh_state(2.0)
        return bool(self.con.script_live and st and st.get("p") and st["p"]["alive"])

    # -- protocol -----------------------------------------------------------------------------
    def hello(self):
        return {
            "protocol": 3,
            "game": "cs2",
            "game_version": "aim_botz",
            "bridge_version": BRIDGE_VERSION,
            "capabilities": {
                "reset": "construct",
                "events_lossless": True,
                "deterministic": False,
                "ready": False,
                "frame_times": False,
                "timescale": True,
            },
        }

    def reset(self, seed, options):
        options = dict(options or {})
        speed = float(options.pop("speed", 1.0))
        known = {"rules", "player", "bots"}
        unknown = set(options) - known
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        rules = options.get("rules") or {}
        bots = options.get("bots") or {}
        player = options.get("player")
        if not player or not bots.get("region"):
            raise ValueError("reset needs options.player and options.bots.region")
        self.wait(self.ready, 60, "player alive with script live")
        cmds = dict(rules.get("cvars") or {})
        cmds["host_timescale"] = speed
        for name, value in cmds.items():
            self.con.send(f"{name} {value}")
        count = int(bots["count"])
        self.con.send(f"bot_quota {count}")
        try:
            self.wait(lambda: self._bot_count() == count, 4, "quota")
        except RuntimeError:
            # map configs may pin extra bots; kick all and let the quota refill to exactly `count`
            self.con.send("bot_kick")
            time.sleep(0.5)
            self.con.send(f"bot_quota {count}")
            for i in range(count * 3):
                have = self._bot_count()
                print(f"[cs2-bridge] bots after kick: {have}/{count}", flush=True)
                if have == count:
                    break
                if have < count:
                    self.con.send("bot_add_t" if i % 2 else "bot_add_ct")
                time.sleep(1.0)
        self.wait(lambda: self._bot_count() == count, 40, f"{count} bots present (have {self._bot_count()})")
        self.con.drain()
        prev_epoch = self.epoch
        self._region = bots["region"]
        payload = {"seed": int(seed or 0), "player": player, "bots": bots}
        self.con.send_json("reset", payload)
        self.wait(lambda: self._reset_seen(), 20, "script reset ack")
        self.seq, self.applied = None, None
        self.epoch = max(prev_epoch + 1, int(self.fresh_state(5)["ep"]))
        st = self.wait(lambda: self._placed(count), 20, "bots placed at sampled positions")
        self.ev_seq = 0
        self.con.drain()  # reset/placement events belong to the start state, not to step 1
        return {
            "epoch": self.epoch,
            "tick": int(st["t"] * 64),
            "fingerprint": self._fingerprint(seed, options, st),
            "state": self._state(st),
            "info": {"built": {"rules": rules, "player": player, "bots": bots}, "privileged": self._priv(st)},
        }

    def _bot_count(self):
        st = self.fresh_state()
        return len(st["bots"]) if st else -1

    def _reset_seen(self):
        for _, ev in list(self.con.events):
            if ev.get("k") == "reset":
                return True
        return False

    def _placed(self, count):
        st = self.fresh_state()
        if not st or st["ep"] < 1 or not st["p"] or not st["p"]["alive"]:
            return None
        alive = [b for b in st["bots"] if b["alive"]]
        if len(alive) != count:
            return None
        reg = self._region
        for b in alive:
            d = math.hypot(b["pos"][0] - reg["center"][0], b["pos"][1] - reg["center"][1])
            if not (reg["min_dist"] - 5 <= d <= reg["max_dist"] + 5):
                return None
        return st

    def _fingerprint(self, seed, options, st):
        spots = sorted(tuple(b["pos"]) for b in st["bots"])
        blob = json.dumps({"o": options, "seed": seed, "spots": spots}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:12]

    def act(self, seq, action):
        self.seq = seq
        self.applied = seq
        return {"seq": seq}

    def _state(self, st):
        p = st["p"] or {}
        pos = p.get("pos") or [0, 0, 0]
        ang = p.get("ang") or [0, 0]
        return {
            "x": pos[0], "y": pos[1], "z": pos[2],
            "pitch": ang[0], "yaw": ang[1],
            "health": p.get("hp", 0), "ammo": p.get("ammo", 0),
            "kills": st["kills"], "shots": st["shots"], "hits": st["hits"], "time": st["el"],
            "bots": sum(1 for b in st["bots"] if b["alive"]),
        }

    def _priv(self, st):
        p = st["p"] or {}
        return {"eye": p.get("eye"), "bots": [b for b in st["bots"] if b["alive"]]}

    def observe(self):
        st = self.fresh_state(1.0)
        if st is None:
            raise RuntimeError("no fresh game state (game stalled?)")
        now = time.monotonic()
        events = []
        for at, ev in self.con.drain():
            if ev.get("ep") != st["ep"]:
                continue
            events.append({"seq": self.ev_seq, "kind": ev["k"], "age_ms": max(0.0, (now - at) * 1000.0),
                           "payload": ev.get("p", {})})
            self.ev_seq += 1
        return {
            "epoch": self.epoch, "seq": self.applied, "tick": int(st["t"] * 64),
            "state": self._state(st), "events": events,
            "info": {"privileged": self._priv(st)},
        }

    def dispatch(self, req):
        cmd = req.get("cmd")
        if cmd == "hello":
            return self.hello()
        if cmd == "reset":
            return self.reset(req.get("seed"), req.get("options"))
        if cmd == "act":
            return self.act(req["seq"], req.get("action"))
        if cmd == "observe":
            return self.observe()
        if cmd == "close":
            return {}
        raise ValueError(f"unknown cmd {cmd!r}")


def serve(bridge, port):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    log(f"listening on 127.0.0.1:{port}")
    while True:
        conn, _ = srv.accept()
        f = conn.makefile("rwb")
        try:
            for line in f:
                try:
                    reply = bridge.dispatch(json.loads(line))
                except Exception as exc:  # protocol error reply
                    log(f"protocol error: {exc!r}")
                    reply = {"error": str(exc)}
                f.write((json.dumps(reply) + "\n").encode())
                f.flush()
        except OSError:
            pass
        finally:
            conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--map", default="aim_botz")
    args = ap.parse_args()
    port = int(os.environ.get("VIDYAGYM_BRIDGE_PORT", args.port))
    exe = os.path.join(args.game_dir, "game/bin/linuxsteamrt64/cs2")
    cmd = [exe, "-insecure", "-novid", "-windowed", "-w", str(args.width), "-h", str(args.height),
           "-netconport", str(CON_PORT), "+sv_cheats", "1", "+map", args.map]
    log("starting game: " + " ".join(cmd))
    child = subprocess.Popen(cmd)

    def bye(*_):
        child.terminate()
        sys.exit(0)

    signal.signal(signal.SIGTERM, bye)
    con = Console(CON_PORT)
    bridge = Bridge(con, args)
    # Do not open the bridge port until the map is loaded and the in-engine script reports a live player.
    deadline = time.monotonic() + 170
    while time.monotonic() < deadline and child.poll() is None:
        if bridge.ready():
            break
        time.sleep(0.5)
    else:
        log("game never became ready")
        child.terminate()
        sys.exit(2)
    try:
        serve(bridge, port)
    finally:
        child.terminate()


if __name__ == "__main__":
    main()
