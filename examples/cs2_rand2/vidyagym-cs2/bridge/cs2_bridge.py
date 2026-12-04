#!/usr/bin/env python3
"""Reusable CS2 bridge: launches CS2 (-insecure local listen server, -netconport) and speaks the
VidyaGym bridge protocol. Frames and keyboard/mouse are handled by VidyaGym (input.mode: host).
World setup and telemetry go through CS2's built-in loopback developer console (netcon).
No task constants live here: everything arrives through reset options."""
import argparse, json, math, os, random, re, signal, socket, subprocess, sys, threading, time

NC_PORT = 2121
NOISE = re.compile(r"SteamNetworking|thread starvation|^Waited |^VG[SEPH] |VGERR|ALSA")
GETPOS = re.compile(r"setpos\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+);\s*setang\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)")


class Netcon:
    def __init__(self, port):
        self.port, self.sock, self.lines, self.lock = port, None, [], threading.Lock()
        self.total = 0
        self.kill_times = []

    def connect(self, timeout=150):
        end = time.time() + timeout
        while time.time() < end:
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), 2)
                self.sock.settimeout(None)
                threading.Thread(target=self._read, daemon=True).start()
                return True
            except OSError:
                time.sleep(1)
        return False

    def _read(self):
        buf = b""
        while True:
            try:
                d = self.sock.recv(65536)
            except OSError:
                return
            if not d:
                return
            buf += d
            *done, buf = buf.split(b"\n")
            with self.lock:
                for raw in done:
                    ln = raw.decode("utf8", "replace").rstrip("\r\x00")
                    if NOISE.search(ln):
                        continue
                    now = time.time()
                    if "OnPlayerKill" in ln:
                        self.kill_times.append(now)
                    self.lines.append((now, ln))
                    self.total += 1
                if len(self.lines) > 5000:
                    del self.lines[:2500]

    def send(self, cmd):
        self.sock.sendall((cmd + "\n").encode())

    def mark(self):
        with self.lock:
            return self.total

    def since(self, mark):
        with self.lock:
            n = self.total - mark
            return [l for _, l in self.lines[-n:]] if n > 0 else []

    def run(self, cmd, wait=0.25):
        m = self.mark()
        self.send(cmd)
        time.sleep(wait)
        return self.since(m)

    def query(self, cmd, pattern, timeout=2.0):
        m = self.mark()
        self.send(cmd)
        end = time.time() + timeout
        while time.time() < end:
            for ln in self.since(m):
                r = pattern.search(ln)
                if r:
                    return r
            time.sleep(0.03)
        return None


class Bridge:
    KNOWN = {"map", "cvars", "player", "bots", "respawn", "episode_s", "settle_s"}

    def __init__(self, a):
        self.a, self.nc = a, Netcon(a.netcon_port)
        self.io = threading.RLock()
        self.ev_lock = threading.Lock()
        self.epoch, self.seq, self.ev_seq = 0, None, 0
        self.events, self.t0 = [], time.time()
        self.cfg, self.targets, self.slots = {}, {}, []
        self.kills = self.deaths = 0
        self.rng = random.Random(0)
        self.game, self.speed = None, 1.0
        self.last_pos = None
        self.pending = {}      # slot -> deadline until which we keep (re)placing it
        self.active = False

    # ---------------------------------------------------------------- game
    def launch_game(self):
        a = self.a
        exe = os.path.join(a.game_dir, "game/bin/linuxsteamrt64/cs2")
        cmd = [exe, "-insecure", "-novid", "-nojoy", "-windowed", "-w", str(a.width), "-h", str(a.height),
               "-netconport", str(a.netcon_port), "+sv_cheats", "1", "+map", a.map]
        self.game = subprocess.Popen(cmd, cwd=a.game_dir)

    def wait_ready(self, timeout=170):
        if not self.nc.connect(timeout):
            raise RuntimeError("netcon never opened")
        end = time.time() + timeout
        while time.time() < end:
            if self.game and self.game.poll() is not None:
                raise RuntimeError("game exited")
            st = " ".join(self.nc.run("status", 0.8))
            if "Server:  Running" in st and "Client:  Connected" in st and self.pos(1.0):
                time.sleep(2)
                threading.Thread(target=self.loop, daemon=True).start()
                return
            time.sleep(1)
        raise RuntimeError("map never became playable")

    def pos(self, timeout=0.5):
        r = self.nc.query("getpos", GETPOS, timeout)
        if not r:
            return None
        self.last_pos = [float(x) for x in r.groups()]
        return self.last_pos

    def ev(self, kind, payload=None):
        self.ev_seq += 1
        with self.ev_lock:
            self.events.append({"seq": self.ev_seq, "kind": kind, "t": time.time(), "payload": payload or {}})

    # ---------------------------------------------------------------- bots
    def sample_target(self):
        r = self.cfg["bots"]["region"]
        o = r["origin"]
        for _ in range(50):
            yaw = math.radians(r["yaw"] + self.rng.uniform(-r["spread_deg"], r["spread_deg"]))
            d = self.rng.uniform(r["dist_min"], r["dist_max"])
            p = [o[0] + d * math.cos(yaw), o[1] + d * math.sin(yaw), r["z"]]
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= r.get("min_sep", 0) for q in self.targets.values()):
                return p
        return p

    def put(self, slot, p):
        self.nc.send(f"setpos_player {slot} {p[0]:.1f} {p[1]:.1f} {p[2]:.2f}")

    def aim_dir(self):
        p = self.last_pos
        pit, yaw = math.radians(p[3]), math.radians(p[4])
        return (math.cos(pit) * math.cos(yaw), math.cos(pit) * math.sin(yaw), -math.sin(pit))

    def nearest_slot(self):
        """Slot of the target closest to the crosshair: identifies which bot a kill line refers to."""
        if not self.last_pos or not self.targets:
            return None
        d, eye = self.aim_dir(), self.last_pos[:3]
        best, bs = None, 9e9
        for slot, t in self.targets.items():
            v = (t[0] - eye[0], t[1] - eye[1], t[2] + 40 - eye[2])
            n = math.sqrt(sum(c * c for c in v)) or 1.0
            ang = math.acos(max(-1, min(1, sum(a * b for a, b in zip(v, d)) / n)))
            if ang < bs:
                best, bs = slot, ang
        return best

    def loop(self):
        """Background poller: player pose, kill lines, bot respawn re-placement, enforcement."""
        last_enf = 0.0
        while True:
            time.sleep(0.04)
            if not self.active:
                continue
            with self.io:
                try:
                    self.pos(0.3)
                    with self.nc.lock:
                        kt, self.nc.kill_times = self.nc.kill_times, []
                    now = time.time()
                    for t in kt:
                        slot = self.nearest_slot()
                        if slot is None:
                            continue
                        self.kills += 1
                        old = self.targets[slot]
                        if self.cfg["respawn"]["enabled"]:
                            self.targets[slot] = self.sample_target()
                        self.pending[slot] = now + self.cfg["respawn"]["delay_s"] + 1.2
                        self.ev("kill", {"slot": slot, "pos": old})
                        self.ev("spawn", {"slot": slot, "pos": self.targets[slot]})
                        self.t_place = now + self.cfg["respawn"]["delay_s"]
                    # (re)place freshly respawned bots, then periodically enforce all positions
                    for slot, dl in list(self.pending.items()):
                        if now >= dl:
                            del self.pending[slot]
                        elif now >= getattr(self, "t_place", 0):
                            self.put(slot, self.targets[slot])
                    if now - last_enf > 1.5:
                        last_enf = now
                        for slot, p in self.targets.items():
                            self.put(slot, p)
                except Exception as e:  # noqa
                    sys.stderr.write(f"loop error {e}\n")

    # ---------------------------------------------------------------- reset
    def do_reset(self, seed, o):
        unknown = set(o) - self.KNOWN - {"speed"}
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        with self.io:
            self.active = False
            self.cfg, self.rng = o, random.Random(seed)
            self.epoch += 1
            self.seq, self.ev_seq, self.pending = None, 0, {}
            with self.ev_lock:
                self.events = []
            self.kills = self.deaths = 0
            self.speed = float(o.get("speed", 1.0))
            nc = self.nc
            self.cfg.setdefault("respawn", {"enabled": True, "delay_s": 0.4})
            if o.get("map") and o["map"] != self.a.map:
                raise ValueError("map switching not supported mid-session; set --map")
            for k, v in (o.get("cvars") or {}).items():
                nc.send(f"{k} {v}")
                time.sleep(0.03)
            nc.send(f"host_timescale {self.speed}")
            b = o["bots"]
            self.slots = list(b["slots"])
            pl = o["player"]
            nc.send(f"setpos {pl['pos'][0]} {pl['pos'][1]} {pl['pos'][2]}")
            nc.send(f"setang {pl['pitch']} {pl['yaw']} 0")
            self.targets = {}
            n = b["count"]
            for i, slot in enumerate(self.slots):
                if i < n:
                    self.targets[slot] = self.sample_target()
                    self.put(slot, self.targets[slot])
                else:
                    self.put(slot, b["park"])
                time.sleep(0.03)
            with nc.lock:
                nc.kill_times = []
            time.sleep(float(o.get("settle_s", 0.8)))
            with nc.lock:
                nc.kill_times = []
            for slot in self.targets:
                self.put(slot, self.targets[slot])
            self.t0 = time.time()
            if not self.pos(1.0):
                raise RuntimeError("player pose unavailable after reset")
            n_ready = len(self.targets)
            if n_ready < n:
                raise RuntimeError("bots not placed")
            self.active = True

    # ---------------------------------------------------------------- protocol
    def state(self):
        p = self.last_pos or [0, 0, 0, 0, 0, 0]
        el = (time.time() - self.t0) * self.speed
        lim = float(self.cfg.get("episode_s", 0) or 0)
        return {"x": p[0], "y": p[1], "z": p[2], "pitch": p[3], "yaw": p[4], "kills": self.kills,
                "deaths": self.deaths, "elapsed_s": el, "time_left_s": max(0.0, lim - el) if lim else 0.0,
                "bots_alive": len(self.targets), "player_alive": 1.0}

    def handle(self, m):
        c = m.get("cmd")
        if c == "hello":
            return {"protocol": 3, "game": "cs2", "game_version": "1", "bridge_version": "0.2.0",
                    "capabilities": {"reset": "in-place", "events_lossless": False, "deterministic": False,
                                     "timescale": True}}
        if c == "reset":
            self.do_reset(m.get("seed") or 0, dict(m.get("options") or {}))
            fp = abs(hash(json.dumps(sorted((k, [round(x) for x in v]) for k, v in self.targets.items())))) % 10**8
            return {"epoch": self.epoch, "tick": 0, "fingerprint": str(fp), "state": self.state(),
                    "info": {"built": self.cfg, "privileged": self.priv()}}
        if c == "act":
            self.seq = m["seq"]
            return {"seq": self.seq}
        if c == "observe":
            with self.state_snapshot() as (st, evs, priv):
                now = time.time()
                return {"epoch": self.epoch, "seq": self.seq, "tick": 0, "state": st, "ready": True,
                        "events": [{"seq": e["seq"], "kind": e["kind"], "age_ms": (now - e["t"]) * 1000 * self.speed,
                                    "payload": e["payload"]} for e in evs], "info": {"privileged": priv}}
        if c == "console":
            with self.io:
                return {"lines": self.nc.run(m["line"], float(m.get("wait", 0.6)))}
        if c == "close":
            self.active = False
            return {}
        return {"error": f"unknown cmd {c}"}

    def priv(self):
        return {"targets": {str(k): v for k, v in self.targets.items()}, "eye": (self.last_pos or [0] * 6)[:3],
                "angles": (self.last_pos or [0] * 6)[3:5]}

    def state_snapshot(self):
        bridge = self

        class Ctx:  # lock-free w.r.t. the poller so observe replies immediately with the newest cache
            def __enter__(s):
                with bridge.ev_lock:
                    evs, bridge.events = bridge.events, []
                return bridge.state(), evs, bridge.priv()

            def __exit__(s, *a):
                return False
        return Ctx()

    def serve(self):
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", self.a.port))
        srv.listen(4)
        while True:
            conn, _ = srv.accept()
            f = conn.makefile("rwb")
            try:
                for line in f:
                    try:
                        r = self.handle(json.loads(line))
                    except Exception as e:  # noqa
                        r = {"error": f"{type(e).__name__}: {e}"}
                    f.write((json.dumps(r) + "\n").encode())
                    f.flush()
            except OSError:
                pass
            finally:
                conn.close()

    def shutdown(self, *_):
        if self.game and self.game.poll() is None:
            self.game.terminate()
        os._exit(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--netcon-port", type=int, default=NC_PORT)
    p.add_argument("--game-dir", required=True)
    p.add_argument("--map", default="aim_botz")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    a = p.parse_args()
    b = Bridge(a)
    signal.signal(signal.SIGTERM, b.shutdown)
    b.launch_game()
    b.wait_ready()           # only bind the bridge port once the world is live
    b.serve()


if __name__ == "__main__":
    main()
