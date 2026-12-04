#!/usr/bin/env python3
"""Reusable game-wide VidyaGym bridge for Counter-Strike 2 (Source 2), local -insecure only.

Launches the game, talks to its built-in loopback console (-netconport) and receives Game State
Integration (GSI) JSON. Holds no task constants: everything arrives via reset options.
"""
import argparse, hashlib, http.server, json, math, os, re, signal, socket, socketserver, subprocess, sys, threading, time

GSI_NAME = "vidyagym"


class Console:
    def __init__(self, port, on_line=None):
        self.port, self.sock, self.lines, self.lock = port, None, [], threading.Lock()
        self.total = 0
        self.on_line = on_line

    def connect(self, timeout=120):
        end = time.time() + timeout
        while time.time() < end:
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=2)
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
                for l in done:
                    text = l.decode("utf-8", "replace").rstrip("\r")
                    self.lines.append(text)
                    self.total += 1
                    if self.on_line:
                        try:
                            self.on_line(text)
                        except Exception:
                            pass
                del self.lines[:-4000]

    def send(self, cmd):
        self.sock.sendall((cmd + "\n").encode())

    def run(self, cmd, wait=0.4):
        with self.lock:
            mark = self.total
        self.send(cmd)
        time.sleep(wait)
        with self.lock:
            n = self.total - mark
            return self.lines[-n:] if n > 0 else []


class Gsi:
    def __init__(self, port):
        self.data, self.t, self.n = {}, 0.0, 0
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                try:
                    outer.data = json.loads(body)
                    outer.t = time.time()
                    outer.n += 1
                except ValueError:
                    pass
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        socketserver.TCPServer.allow_reuse_address = True
        self.srv = socketserver.ThreadingTCPServer(("127.0.0.1", port), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()



KNOWN_OPTIONS = {"speed", "map", "cvars", "bots", "player", "loadout"}
SETPOS_RE = re.compile(r"setpos\s+(\S+)\s+(\S+)\s+(\S+);setang\s+(\S+)\s+(\S+)")
EYE_Z = 64.03125


def aim_angles(eye, target):
    """Source angles (pitch down-positive, yaw ccw) from eye to target."""
    dx, dy, dz = target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]
    return (-math.degrees(math.atan2(dz, math.hypot(dx, dy))), math.degrees(math.atan2(dy, dx)))


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class Bridge:
    def __init__(self, a):
        self.a = a
        self.con = Console(a.netcon, self.on_line)
        self.gsi = Gsi(a.gsi)
        self.epoch, self.seq_applied = 0, None
        self.lock = threading.RLock()
        self.events, self.event_seq = [], 0
        self.pos = None  # (x, y, z, pitch, yaw)
        self.pos_t = 0.0
        self.kills0 = 0
        self.last_kills = 0
        self.bots = []  # {"id","home","alive","dead_until"}
        self.respawn_s = 1.0
        self.proc = None
        self.stop = False
        self.t0 = time.time()
        self.map_name = None

    # ---- game process
    def start_game(self):
        g = self.a.game_dir
        cfg = os.path.join(g, "game", "csgo", "cfg", f"gamestate_integration_{GSI_NAME}.cfg")
        with open(cfg, "w") as f:
            f.write('"VidyaGym"\n{\n "uri" "http://127.0.0.1:%d"\n "timeout" "5.0"\n "buffer" "0.0"\n'
                    ' "throttle" "0.05"\n "heartbeat" "0.5"\n "data"\n {\n  "provider" "1"\n  "map" "1"\n'
                    '  "round" "1"\n  "player_id" "1"\n  "player_state" "1"\n  "player_weapons" "1"\n'
                    '  "player_match_stats" "1"\n }\n}\n' % self.a.gsi)
        env = dict(os.environ)
        bins = [os.path.join(g, "game", "bin", "linuxsteamrt64"), os.path.join(g, "game", "csgo", "bin", "linuxsteamrt64")]
        env["LD_LIBRARY_PATH"] = ":".join(bins + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
        env.setdefault("SteamAppId", "730")
        cmd = [os.path.join(bins[0], "cs2"), "-novid", "-insecure", "-windowed", "-w", str(self.a.width),
               "-h", str(self.a.height), "-console", "-nojoy", "-netconport", str(self.a.netcon),
               "+sv_lan", "1", "+map", self.a.boot_map]
        self.proc = subprocess.Popen(cmd, env=env, cwd=bins[0])

    def kill_game(self, *_):
        self.stop = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if _:
            os._exit(0)

    # ---- console line stream
    def emit(self, kind, payload=None):
        with self.lock:
            self.event_seq += 1
            self.events.append({"seq": self.event_seq, "kind": kind, "t": time.time(), "payload": payload or {}})

    def on_line(self, text):
        m = SETPOS_RE.search(text)
        if m:
            self.pos = tuple(float(v) for v in m.groups())
            self.pos_t = time.time()
        elif "OnGunFire" in text:
            self.emit("shot")
        elif "OnPlayerDamage" in text:
            self.emit("damage")

    def pose_loop(self):
        while not self.stop:
            try:
                self.con.send("getpos")
            except OSError:
                pass
            time.sleep(0.04)

    def bot_loop(self):
        """Keep each bot parked at its home spot: respawned bots reappear at map spawns."""
        while not self.stop:
            time.sleep(0.25)
            with self.lock:
                bots = list(self.bots)
            if not bots:
                continue
            cmds = ["setpos_player %d %.1f %.1f %.1f" % ((b["id"],) + tuple(b["home"])) for b in bots]
            try:
                self.con.send("; ".join(cmds))
            except OSError:
                pass

    def gsi_player(self):
        return self.gsi.data.get("player") or {}

    def gsi_kills(self):
        return int((self.gsi_player().get("match_stats") or {}).get("kills", 0))

    def kill_watch_loop(self):
        while not self.stop:
            time.sleep(0.03)
            k = self.gsi_kills()
            if k > self.last_kills:
                self.attribute_kills(k - self.last_kills)
            self.last_kills = k

    def attribute_kills(self, n):
        """Mark the bot(s) nearest the crosshair as dead for the respawn delay."""
        with self.lock:
            pos = self.pos
            cands = [b for b in self.bots if b["alive"]]
            victims = []
            if pos and cands:
                eye = (pos[0], pos[1], EYE_Z)
                def err(b):
                    p, y = aim_angles(eye, (b["home"][0], b["home"][1], b["home"][2] + 50))
                    return abs(wrap(y - pos[4])) + abs(p - pos[3])
                victims = sorted(cands, key=err)[:n]
            for b in victims:
                b["alive"] = False
                b["dead_until"] = time.time() + self.respawn_s
            self.emit("kill", {"count": n})

    def con_run(self, line, wait=0.3):
        return self.con.run(line, wait)

    # ---- lifecycle
    def wait_ready(self, timeout):
        end = time.time() + timeout
        while time.time() < end and not self.stop:
            if self.proc.poll() is not None:
                raise RuntimeError("game exited")
            if self.con.sock is None:
                self.con.connect(5)
            elif self.gsi.data.get("map", {}).get("name") and self.gsi_player().get("state"):
                return True
            time.sleep(1)
        return False

    def serve(self):
        signal.signal(signal.SIGTERM, self.kill_game)
        signal.signal(signal.SIGINT, self.kill_game)
        self.start_game()
        if not self.wait_ready(self.a.boot_timeout):
            print("game never became ready", file=sys.stderr)
            self.kill_game()
            return 1
        print("game ready; console + GSI live", flush=True)
        self.con_run("sv_cheats 1; mp_warmup_end; bot_stop 1; bot_dont_shoot 1; bot_quota 0", 0.5)
        for fn in (self.pose_loop, self.bot_loop, self.kill_watch_loop):
            threading.Thread(target=fn, daemon=True).start()
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", self.a.port))
        srv.listen(1)
        srv.settimeout(2)
        while not self.stop:
            if self.proc.poll() is not None:
                return 0
            try:
                c, _ = srv.accept()
            except socket.timeout:
                continue
            try:
                self.handle(c)
            except Exception as e:  # keep serving
                print("client error", e, file=sys.stderr, flush=True)
            finally:
                c.close()
        self.kill_game()
        return 0

    def handle(self, c):
        f = c.makefile("rwb")
        for line in f:
            try:
                req = json.loads(line)
                rep = self.dispatch(req)
            except Exception as e:
                rep = {"error": f"{type(e).__name__}: {e}"}
            f.write((json.dumps(rep) + "\n").encode())
            f.flush()

    # ---- protocol
    def dispatch(self, req):
        cmd = req.get("cmd")
        if cmd == "hello":
            return {"protocol": 3, "game": "cs2", "game_version": str(self.gsi.data.get("provider", {}).get("version", "")),
                    "bridge_version": "0.1.0",
                    "capabilities": {"reset": "console", "events_lossless": False, "deterministic": False,
                                     "ready": False, "frame_times": False, "timescale": True}}
        if cmd == "reset":
            return self.reset(req.get("seed"), req.get("options") or {})
        if cmd == "act":
            self.seq_applied = req.get("seq")
            return {"seq": req.get("seq")}
        if cmd == "observe":
            return self.observe()
        if cmd == "console":  # debugging aid
            return {"lines": self.con_run(req["line"], float(req.get("wait", 0.5)))}
        if cmd == "close":
            self.seq_applied = None
            return {"ok": True}
        return {"error": f"unknown cmd {cmd}"}

    def bot_controllers(self):
        out = []
        for l in self.con_run("ent_find cs_player_controller", 0.8):
            m = re.search(r"cs_player_controller.*entindex (\d+)", l)
            if m and int(m.group(1)) != 1:
                out.append(int(m.group(1)))
        return sorted(out)

    def reset(self, seed, o):
        unknown = set(o) - KNOWN_OPTIONS
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        for k in ("map", "bots", "player", "loadout"):
            if k not in o:
                raise ValueError(f"reset option '{k}' is required")
        with self.lock:
            self.bots = []
            self.events = []
        self.seq_applied = None
        # map
        if self.gsi.data.get("map", {}).get("name") != o["map"]:
            self.gsi.data = {}
            self.con_run(f"map {o['map']}", 0.5)
            if not self.wait_ready(self.a.boot_timeout):
                raise RuntimeError(f"map {o['map']} did not load")
            self.con_run("sv_cheats 1; mp_warmup_end; bot_stop 1; bot_dont_shoot 1; bot_quota 0", 0.5)
        self.map_name = self.gsi.data["map"]["name"]
        # rules and cvars (task-supplied)
        for k, v in (o["cvars"] if "cvars" in o else {}).items():
            if not re.fullmatch(r"[A-Za-z0-9_]+", k) or not re.fullmatch(r"[-A-Za-z0-9_.]+", str(v)):
                raise ValueError(f"bad cvar {k}={v}")
            self.con.send(f"{k} {v}")
        self.con_run(f"host_timescale {float(o.get('speed', 1.0))}", 0.1)
        # loadout
        lo = o["loadout"]
        self.con.send(f"sv_infinite_ammo {int(lo.get('infinite_ammo', 0))}")
        self.con.send(f"use {lo['weapon']}")
        # player
        pl = o["player"]
        px, py, pz = pl["pos"]
        self.con.send("respawn_player" if int(self.gsi_player().get("state", {}).get("health", 100)) <= 0 else "echo")
        self.con_run(f"setpos_exact {px} {py} {pz}; setang {pl['angles'][0]} {pl['angles'][1]} 0", 0.4)
        # bots
        b = o["bots"]
        self.respawn_s = float(b["respawn_delay_s"])
        self.con_run("bot_quota 0; bot_kick all; bot_stop 1; bot_dont_shoot 1; mp_limitteams 30; mp_autoteambalance 0", 1.0)
        self.con_run(f"bot_join_team {b['team']}", 0.1)
        # The engine refuses to seat bots on the team opposite an empty one: seat a helper first.
        helper = "ct" if b["team"].upper() == "T" else "t"
        self.con_run(f"bot_add_{helper}", 1.0)
        for _ in range(b["count"]):
            self.con.send(f"bot_add_{b['team'].lower()}")
            time.sleep(0.15)
        self.con_run(f"bot_kick {helper}", 1.0)
        end, ids = time.time() + 20, []
        while time.time() < end:
            ids = self.bot_controllers()
            if len(ids) >= b["count"]:
                break
            time.sleep(0.5)
        if len(ids) < b["count"]:
            raise RuntimeError(f"only {len(ids)}/{b['count']} bots spawned")
        pos = b["positions"]
        if len(pos) != b["count"]:
            raise ValueError("bots.positions must have bots.count entries")
        with self.lock:
            self.bots = [{"id": i, "home": tuple(p), "alive": True, "dead_until": 0.0} for i, p in zip(ids, pos)]
        time.sleep(1.0)  # bot_loop places them; let spawn protection and animation settle
        self.last_kills = self.kills0 = self.gsi_kills()
        self.epoch += 1
        self.t0 = time.time()
        fp = hashlib.sha1(json.dumps([o["map"], pos, pl, lo, b], sort_keys=True).encode()).hexdigest()[:12]
        rep = self.observe()
        return {"epoch": self.epoch, "tick": 0, "fingerprint": fp, "state": rep["state"], "info": {
            "built": {k: o[k] for k in o if k != "speed"} | ({"speed": o["speed"]} if "speed" in o else {}),
            "privileged": rep["info"]["privileged"]}}

    def observe(self):
        now = time.time()
        p = self.pos or (0, 0, EYE_Z, 0, 0)
        gp = self.gsi_player()
        st = gp.get("state") or {}
        active = next((w for w in (gp.get("weapons") or {}).values() if w.get("state") == "active"), {})
        with self.lock:
            for b in self.bots:
                if not b["alive"] and now >= b["dead_until"]:
                    b["alive"] = True
            bots = [dict(b) for b in self.bots]
            evs, self.events = self.events, []
        eye = (p[0], p[1], EYE_Z)
        priv_bots = []
        for b in bots:
            tgt = (b["home"][0], b["home"][1], b["home"][2] + 58.0)
            pitch, yaw = aim_angles(eye, tgt)
            priv_bots.append({"id": b["id"], "pos": list(b["home"]), "alive": b["alive"],
                              "dist": math.dist(eye[:2], tgt[:2]),
                              "d_yaw": wrap(yaw - p[4]), "d_pitch": pitch - p[3]})
        state = {
            "x": p[0], "y": p[1], "z": p[2] - 64.0 if self.pos else 0.0, "pitch": p[3], "yaw": wrap(p[4]),
            "health": float(st.get("health", 0)), "alive": 1 if st.get("health", 0) > 0 else 0,
            "ammo_clip": float(active.get("ammo_clip", 0)),
            "kills": self.gsi_kills() - self.kills0,
            "bots_present": len(bots), "bots_alive": sum(1 for b in bots if b["alive"]),
            "map_loaded": 1 if self.gsi.data.get("map", {}).get("name") == self.map_name and self.map_name else 0,
            "time_s": now - self.t0,
        }
        events = [{"seq": e["seq"], "kind": e["kind"], "age_ms": (now - e["t"]) * 1000.0, "payload": e["payload"]}
                  for e in evs]
        return {"epoch": self.epoch, "seq": self.seq_applied, "tick": int((now - self.t0) * 64), "state": state,
                "events": events, "ready": True,
                "info": {"privileged": {"eye": list(eye), "angles": [p[3], wrap(p[4])], "bots": priv_bots}}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7777)
    p.add_argument("--game-dir", required=True)
    p.add_argument("--netcon", type=int, default=2121)
    p.add_argument("--gsi", type=int, default=3111)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--boot-map", default="aim_botz")
    p.add_argument("--boot-timeout", type=int, default=170)
    a = p.parse_args()
    a.port = int(os.environ.get("VIDYAGYM_BRIDGE_PORT", a.port))
    sys.exit(Bridge(a).serve())


if __name__ == "__main__":
    main()
