#!/usr/bin/env python3
"""VidyaGym bridge for Counter-Strike 2 (Source 2), reusable and game-wide.

Launches the game (offline, -insecure) and speaks VidyaGym bridge protocol 3 on TCP.
  * world control + player pose: Source 2 developer console over `-netconport`
  * vitals / weapons / kills / deaths / round phase: Game State Integration (GSI) HTTP posts
    (cfg installed by `vidyagym install`: bridge/gsi/gamestate_integration_vidyagym.cfg)
  * input: done by VidyaGym on the host (input.mode: host); `act` only acks `seq`.
Holds no task constants: everything about the scenario arrives in reset options.
"""
import argparse, atexit, hashlib, http.server, json, os, re, signal, socket, subprocess
import sys, threading, time, collections, math

LOG = lambda *a: print("[cs2-bridge]", *a, file=sys.stderr, flush=True)
POS_RE = re.compile(r"setpos ([-\d.]+) ([-\d.]+) ([-\d.]+);setang ([-\d.]+) ([-\d.]+) ([-\d.]+)")
LP_RE = re.compile(r"^B\s+(\d+)\s*:\s*(.*)$")  # `listplayers` bot rows (human row has no B prefix)
RESET_KEYS = {"map", "cvars", "bots", "placements", "loadout", "spawn", "speed", "settle_s"}


class NetCon:
    """Source 2 loopback console: one reader thread, timestamped line log, pose parsing."""

    def __init__(self, port):
        self.port, self.sock = port, None
        self.lines = collections.deque(maxlen=5000)  # (t, text)
        self.pose = None  # (t, x,y,z,pitch,yaw,roll)
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def connected(self):
        return self.sock is not None

    def _run(self):
        while True:
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=2)
                s.settimeout(None)
                self.sock = s
                buf = b""
                while True:
                    d = s.recv(65536)
                    if not d:
                        break
                    buf += d
                    *done, buf = buf.split(b"\n")
                    now = time.time()
                    for raw in done:
                        text = raw.decode("utf-8", "replace").rstrip("\r")
                        m = POS_RE.search(text)
                        if m:
                            self.pose = (now, *map(float, m.groups()))
                        else:
                            self.lines.append((now, text))
            except OSError:
                pass
            self.sock = None
            time.sleep(0.5)

    def send(self, cmd):
        s = self.sock
        if s is None:
            raise RuntimeError("netcon not connected")
        with self.lock:
            s.sendall((cmd + "\n").encode())

    def run(self, cmd, wait=0.25):
        """Send a command and return the console lines that appear within `wait` seconds."""
        t0 = time.time()
        self.send(cmd)
        time.sleep(wait)
        return [t for ts, t in list(self.lines) if ts >= t0]


class Gsi:
    """Game State Integration receiver; keeps the newest payload."""

    def __init__(self, port, on_update):
        self.data, self.t = {}, 0.0
        gsi = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                try:
                    body = self.rfile.read(int(self.headers.get("content-length", 0)))
                    gsi.data, gsi.t = json.loads(body), time.time()
                    on_update(gsi.data, gsi.t)
                except Exception as e:  # noqa
                    LOG("gsi error", e)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


class Bridge:
    def __init__(self, a):
        self.a = a
        self.nc = NetCon(a.netcon_port)
        self.epoch, self.seq, self.applied = 0, None, None
        self.events, self.ev_seq = [], 0
        self.ev_lock = threading.Lock()
        self.base = {"kills": 0, "deaths": 0}
        self.last = {"kills": 0, "deaths": 0, "clip": None, "health": None, "wname": None}
        self.place = None
        self.pending = []
        self.bot_ids = {}  # id -> name, from `listplayers` (authoritative server roster)
        self.slot_alive = []  # per slot: bot believed standing on it (cleared by kill, set by a confirmed place pass)
        self.placed_ok = False
        self.t_reset = time.time()
        self.speed = 1.0
        self.gsi = Gsi(a.gsi_port, self._on_gsi)
        self.proc = None
        self.built = {}

    # ---- game process ---------------------------------------------------------------------
    def start_game(self):
        gd = self.a.game_dir
        exe = os.path.join(gd, "game/bin/linuxsteamrt64/cs2")
        cmd = [exe, "-insecure", "-novid", "-windowed", "-w", str(self.a.width), "-h", str(self.a.height),
               "-netconport", str(self.a.netcon_port), "-nojoy"] + self.a.game_args
        if self.a.boot_map:
            cmd += ["+map", self.a.boot_map]
        LOG("starting game:", " ".join(cmd))
        # Keep the inherited environment (LD_LIBRARY_PATH etc.): the game needs its bundled libs.
        self.proc = subprocess.Popen(cmd, cwd=os.path.dirname(exe))
        atexit.register(self.stop_game)

    def stop_game(self):
        p = self.proc
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(10)
            except Exception:
                p.kill()

    # ---- telemetry --------------------------------------------------------------------------
    def event(self, kind, payload=None):
        with self.ev_lock:
            self.ev_seq += 1
            self.events.append({"seq": self.ev_seq, "kind": kind, "at": time.time(), "payload": payload or {}})

    def _on_gsi(self, d, t):
        p = d.get("player") or {}
        if p.get("activity") != "playing":
            return
        st, ms = p.get("state", {}), p.get("match_stats", {})
        kills, deaths, health = ms.get("kills", 0), ms.get("deaths", 0), st.get("health", 0)
        weapons = p.get("weapons", {})
        active = next((w for w in weapons.values() if w.get("state") == "active"), {})
        clip = active.get("ammo_clip")
        L = self.last
        if kills > L["kills"] and self.place:
            now = time.time()
            self.pending += [now + dt for dt in self.place["after"]]
        if kills > L["kills"]:
            for _ in range(kills - L["kills"]):
                self.mark_slot_dead()
                self.event("kill", {"weapon": active.get("name")})
        if deaths > L["deaths"]:
            self.event("death")
        if clip is not None and L["clip"] is not None and clip < L["clip"] and active.get("name") == L["wname"]:
            self.event("shot", {"weapon": active.get("name")})
        L.update(kills=kills, deaths=deaths, clip=clip, wname=active.get("name"), health=health)

    def refresh_bots(self):
        """Read the server's bot roster with `listplayers` (rows prefixed `B`)."""
        lines = self.nc.run("listplayers", 0.3)
        self.bot_ids = {m.group(1): m.group(2).strip() for m in map(LP_RE.match, lines) if m}
        return self.bot_ids

    def bots_loop(self):
        while True:
            time.sleep(1.0)
            try:
                if self.nc.connected():
                    self.refresh_bots()
            except Exception:
                pass

    def view_errors(self):
        """Per slot: (pitch_err, yaw_err, alive) from the current view to the slot's chest, in degrees.
        Privileged telemetry, reported in `info` only (never in the student observation)."""
        if not self.place or not self.nc.pose:
            return []
        pitch, yaw = self.nc.pose[4], self.nc.pose[5]
        out = []
        for i, (sp, sy) in enumerate(self.place["slots"]):
            dist = 64.0 / max(math.tan(math.radians(sp)), 1e-3)  # eye height above the floor spot / tan(pitch)
            chest = math.degrees(math.atan2(64.0 - 40.0, dist))
            ey = (sy - yaw + 180) % 360 - 180
            out.append({"slot": i, "pitch_err": chest - pitch, "yaw_err": ey, "dist": dist,
                        "alive": bool(self.slot_alive[i]) if i < len(self.slot_alive) else False})
        return out

    def mark_slot_dead(self):
        """The player just killed the bot it was aiming at: clear the nearest live slot."""
        errs = [e for e in self.view_errors() if e["alive"]]
        if errs:
            e = min(errs, key=lambda e: abs(e["yaw_err"]) + abs(e["pitch_err"]))
            self.slot_alive[e["slot"]] = False

    def gsi_ready(self):
        p = self.gsi.data.get("player") or {}
        return p.get("activity") == "playing" and time.time() - self.gsi.t < 3

    def map_name(self):
        return (self.gsi.data.get("map") or {}).get("name")

    def poll_pose(self):
        while True:
            try:
                if self.nc.connected():
                    self.nc.send("getpos")
            except Exception:
                pass
            time.sleep(0.02)

    def state(self):
        d = self.gsi.data
        p = d.get("player") or {}
        st, ms = p.get("state", {}), p.get("match_stats", {})
        weapons = p.get("weapons", {})
        active = next((w for w in weapons.values() if w.get("state") == "active"), {})
        pose = self.nc.pose or (0, 0, 0, 0, 0, 0, 0)
        return {
            "x": pose[1], "y": pose[2], "z": pose[3], "pitch": pose[4], "yaw": pose[5],
            "health": float(st.get("health", 0)), "armor": float(st.get("armor", 0)),
            "alive": int(st.get("health", 0) > 0 and p.get("activity") == "playing"),
            "kills": int(ms.get("kills", 0)) - self.base["kills"],
            "deaths": int(ms.get("deaths", 0)) - self.base["deaths"],
            "ammo_clip": float(active.get("ammo_clip", 0)), "ammo_reserve": float(active.get("ammo_reserve", 0)),
            "bots": len(self.bot_ids),
            "bots_alive": sum(self.slot_alive) if self.place else len(self.bot_ids),
            "slots_ok": int(self.placed_ok),
            "map_ok": int(self.map_name() == self.built.get("map")),
            "elapsed": time.time() - self.t_reset,
        }

    # ---- protocol ---------------------------------------------------------------------------
    def hello(self):
        return {"protocol": 3, "game": "cs2", "game_version": str((self.gsi.data.get("provider") or {}).get("version", "")),
                "bridge_version": "0.1.0",
                "capabilities": {"reset": "construct", "events_lossless": True, "deterministic": False,
                                 "ready": False, "frame_times": False, "timescale": True}}

    def wait(self, cond, timeout, what):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return
            time.sleep(0.05)
        raise RuntimeError(f"timeout waiting for {what}")

    def reset(self, seed, o):
        unknown = set(o) - RESET_KEYS
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        nc = self.nc
        self.speed = float(o.get("speed", 1.0))
        nc.run("host_timescale 1", 0.05)
        want = o.get("map")
        if want and self.map_name() != want:
            nc.run(f"map {want}", 0.1)
            time.sleep(2)
            self.wait(lambda: self.map_name() == want and self.gsi_ready(), 90, f"map {want}")
            time.sleep(1.0)
        self.built = {"map": self.map_name()}
        for k, v in (o.get("cvars") or {}).items():
            nc.run(f"{k} {v}", 0.03)
        b = o.get("bots")
        self.place = None
        self.pending = []
        self.slot_alive, self.placed_ok = [], False
        self.bot_ids = {}
        if b is not None:
            n = int(b.get("count", 0))
            for k, v in (b.get("cvars") or {}).items():
                nc.run(f"{k} {v}", 0.03)
            nc.run("mp_limitteams 0", 0.03)
            nc.run("mp_autoteambalance 0", 0.03)
            nc.run("bot_quota 0", 0.1)
            nc.run("bot_kick", 0.1)
            self.wait(lambda: not self.refresh_bots(), 15, "old bots to be kicked")
            nc.run(f"bot_join_team {b.get('team', 'any')}", 0.05)
            nc.run("bot_quota_mode normal", 0.05)
            nc.run(f"bot_quota {n + 1}", 0.1)
            end = time.time() + 25
            while time.time() < end and len(self.refresh_bots()) < n:
                time.sleep(0.25)
            if len(self.bot_ids) < n:
                raise RuntimeError(f"timeout waiting for {n} bots (have {len(self.bot_ids)})")
            time.sleep(1.0)
        lo = o.get("loadout")
        if lo:
            for w in lo.get("give", []):
                nc.run(f"give {w}", 0.1)
            if lo.get("use"):
                nc.run(f"use {lo['use']}", 0.1)
        time.sleep(float(o.get("settle_s", 1.0)))
        sp = o.get("spawn")
        if sp:
            x, y, z = sp["origin"]
            pitch, yaw = sp.get("angles", [0, 0])[:2]
            nc.run(f"setpos {x} {y} {z}", 0.05)
            nc.run(f"setang {pitch} {yaw} 0", 0.05)
        if self.speed != 1.0:
            nc.run(f"host_timescale {self.speed}", 0.05)
        self.wait(lambda: self.gsi_ready() and self.nc.pose and time.time() - self.nc.pose[0] < 1, 30, "player pose")
        if sp:
            self.wait(lambda: abs(self.nc.pose[1] - x) < 20 and abs(self.nc.pose[2] - y) < 20, 10, "spawn teleport")
        pl = o.get("placements")
        if pl:
            if not sp:
                raise ValueError("placements need a spawn pose to aim from")
            self.place = {"slots": [list(map(float, q)) for q in pl["slots"]], "home": (float(pitch), float(yaw)),
                          "after": [float(t) for t in pl.get("replace_after_s", [])]}
            if len(self.refresh_bots()) < len(self.place["slots"]):
                raise ValueError(f"{len(self.place['slots'])} placement slots for {len(self.bot_ids)} bots")
            self.place_all()
            if not self.placed_ok:
                raise RuntimeError("bot placement not confirmed")
        self.base = {"kills": self.last["kills"], "deaths": self.last["deaths"]}
        self.epoch += 1
        self.seq = self.applied = None
        with self.ev_lock:
            self.events, self.ev_seq = [], 0
        self.t_reset = time.time()
        fp = hashlib.sha1(json.dumps([o, self.map_name(), len(self.bot_ids)], sort_keys=True, default=str).encode()).hexdigest()[:16]
        return {"epoch": self.epoch, "tick": 0, "fingerprint": fp, "state": self.state(),
                "info": {"built": dict(o), "bot_targets": self.view_errors()}}

    def place_all(self):
        """Teleport every bot onto its slot: aim at the floor spot, bot_place, restore the view.
        bot_place cycles through the bots, so one full pass fills every slot. Sent as one console
        line so the camera never renders the temporary angles."""
        p = self.place
        if not p or not self.nc.pose:
            return
        pitch, yaw = self.nc.pose[4], self.nc.pose[5]  # current view, restored afterwards
        if not any(re.match(r"^sv_cheats\s*=\s*(true|1)\b", l.strip()) for l in self.nc.run("sv_cheats", 0.3)):
            raise RuntimeError("sv_cheats is not 1: bot_place would be rejected")
        line = ";".join(f"setang {a} {b} 0;bot_place" for a, b in p["slots"]) + f";setang {pitch} {yaw} 0"
        self.nc.send(line)
        time.sleep(0.4)
        # confirm: the roster must still hold at least one bot per slot (none kicked/lost by placing)
        ok = len(self.refresh_bots()) >= len(p["slots"])
        self.placed_ok = ok
        self.slot_alive = [ok] * len(p["slots"])

    def place_manager(self):
        """After a kill the bot respawns on the map's own spawn: put every bot back on its slot."""
        while True:
            time.sleep(0.05)
            now = time.time()
            due = [t for t in self.pending if t <= now]
            if due:
                self.pending = [t for t in self.pending if t > now]
                try:
                    self.place_all()
                except Exception as e:
                    LOG("place error", e)

    def act(self, seq, action):
        self.seq = self.applied = seq  # host input driver injects keys/mouse; nothing to apply here
        return {"seq": seq}

    def observe(self):
        now = time.time()
        with self.ev_lock:
            evs, self.events = self.events, []
        out = [{"seq": e["seq"], "kind": e["kind"], "age_ms": (now - e["at"]) * 1000, "payload": e["payload"]} for e in evs]
        return {"epoch": self.epoch, "seq": self.applied, "tick": int((now - self.t_reset) * 64), "state": self.state(),
                "events": out, "info": {"bot_targets": self.view_errors()}}

    def dispatch(self, req):
        c = req.get("cmd")
        if c == "hello":
            return self.hello()
        if c == "reset":
            return self.reset(req.get("seed"), req.get("options") or {})
        if c == "act":
            return self.act(req["seq"], req.get("action"))
        if c == "observe":
            return self.observe()
        if c == "console":  # debug: run console commands, return their output
            return {"out": {k: self.nc.run(k, float(req.get("wait", 0.5))) for k in req.get("cmds", [])}}
        if c == "gsi":  # debug: newest GSI payload
            return {"gsi": self.gsi.data, "age": time.time() - self.gsi.t}
        if c == "close":
            return {"ok": True}
        return {"error": f"unknown cmd {c}"}

    def serve(self, port):
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(4)
        LOG("listening on", port)
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn):
        f = conn.makefile("rwb")
        try:
            for line in f:
                try:
                    rep = self.dispatch(json.loads(line))
                except Exception as e:
                    LOG("error:", repr(e))
                    rep = {"error": str(e)}
                f.write((json.dumps(rep) + "\n").encode())
                f.flush()
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--netcon-port", type=int, default=27602)
    ap.add_argument("--gsi-port", type=int, default=27601)
    ap.add_argument("--boot-map", default="")
    ap.add_argument("game_args", nargs="*")
    a = ap.parse_args()
    b = Bridge(a)
    b.start_game()
    threading.Thread(target=b.poll_pose, daemon=True).start()
    threading.Thread(target=b.place_manager, daemon=True).start()
    threading.Thread(target=b.bots_loop, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: (b.stop_game(), os._exit(0)))
    LOG("waiting for game")
    end = time.time() + 400
    while time.time() < end:
        if b.proc.poll() is not None:
            LOG("game exited", b.proc.returncode)
            sys.exit(1)
        if b.nc.connected() and b.gsi_ready() and b.nc.pose:
            break
        time.sleep(0.5)
    else:
        LOG("game never became ready")
        b.stop_game()
        sys.exit(1)
    b.serve(a.port)


if __name__ == "__main__":
    main()
