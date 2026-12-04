#!/usr/bin/env python3
"""Reusable game-wide VidyaGym bridge for Counter-Strike 2 (offline `-insecure` listen server).

Launches cs2, drives Source 2's built-in developer console over loopback (`-netconport`), reads
kills from the server's own log stream (`logaddress_add_http`) and speaks VidyaGym bridge protocol
v3. It holds no task data: map, player pose, bot slots, loadout and rules arrive in reset options.
Input is injected by VidyaGym on the host (input.mode: host); `act` only acknowledges `seq`.
"""
import argparse, hashlib, json, math, os, re, socket, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
EYE_HEIGHT = 64.0      # standing eye height above the pawn origin
CHEST_HEIGHT = 46.0    # aim point on a standing player model, above its origin
HEAD_HEIGHT = 62.0
KNOWN_OPTIONS = {"map", "player", "bots", "loadout", "infinite_ammo", "no_recoil", "speed"}


class Console:
    """Line-oriented client for the -netconport developer console."""

    def __init__(self, port):
        self.port, self.sock = port, None
        self.lines, self.lock, self.cmd_lock = [], threading.Lock(), threading.RLock()
        self.logf = open(os.path.join(HERE, "console.log"), "w")

    def connect(self, timeout=240):
        end = time.time() + timeout
        while time.time() < end:
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=2)
                self.sock.settimeout(None)
                threading.Thread(target=self._reader, daemon=True).start()
                return True
            except OSError:
                time.sleep(1.0)
        return False

    def _reader(self):
        buf = b""
        while True:
            try:
                d = self.sock.recv(1 << 16)
            except OSError:
                return
            if not d:
                return
            buf += d
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                s = line.decode("utf-8", "replace").rstrip("\r")
                with self.lock:
                    self.lines.append(s)
                    if len(self.lines) > 30000:
                        del self.lines[:15000]
                if "SteamNetworking" not in s and "entindex" not in s and not s.startswith("vg_end"):
                    self.logf.write(s + "\n")

    def run(self, cmd, timeout=3.0):
        """Send a command, return the console lines produced before our end marker."""
        with self.cmd_lock:
            with self.lock:
                m = len(self.lines)
            tag = "vg_end_%d" % (time.time() * 1000 % 1e9)
            self.sock.sendall((cmd + "\n").encode())
            self.sock.sendall(("echo " + tag + "\n").encode())
            end = time.time() + timeout
            while time.time() < end:
                with self.lock:
                    out = self.lines[m:]
                if any(tag in l for l in out):
                    return [l for l in out if tag not in l]
                time.sleep(0.01)
            with self.lock:
                return self.lines[m:]


class LogHandler(BaseHTTPRequestHandler):
    bridge = None

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(n).decode("utf-8", "replace") if n else ""
        for l in body.splitlines():
            self.bridge.on_log_line(l)
        self.send_response(200); self.end_headers()

    def log_message(self, *a):
        pass


KILL_RE = re.compile(r'"(?P<k>.*?)<\d+><(?P<ks>[^>]*)><(?P<kt>[^>]*)>" \[(?P<kx>-?[\d.]+) (?P<ky>-?[\d.]+) (?P<kz>-?[\d.]+)\] '
                     r'killed "(?P<v>.*?)<\d+><(?P<vs>[^>]*)><(?P<vt>[^>]*)>" \[(?P<vx>-?[\d.]+) (?P<vy>-?[\d.]+) (?P<vz>-?[\d.]+)\]'
                     r' with "(?P<w>[^"]*)"(?P<hs> \(headshot\))?')


class Bridge:
    def __init__(self, a):
        self.a = a
        self.con = Console(a.netport)
        self.epoch, self.seq = 0, None
        self.proc = None
        self.map = None
        self.lock = threading.RLock()
        self.pose = None            # latest getpos: dict x y z pitch yaw
        self.pose_t = 0.0
        self.player_pawn = None
        self.slots = []             # [{x,y,z}]
        self.assign = {}            # pawn index -> slot index
        self.seen = set()           # pawn indices already placed once (dead pawns linger after a kill)
        self.free_t = {}            # slot index -> time slot freed
        self.kills = 0
        self.deaths = 0
        self.events, self.ev_seq = [], 0
        self.t0 = time.time()
        self.speed = 1.0
        self.tracking = False
        self.tick = 0
        self.hits = 0

    # ---------------- game launch ----------------
    def launch_game(self):
        gd = self.a.game_dir
        bindir = os.path.join(gd, "game", "bin", "linuxsteamrt64")
        env = dict(os.environ)
        libs = [bindir, os.path.join(gd, "game", "csgo", "bin", "linuxsteamrt64")]
        old = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = ":".join(libs + ([old] if old else []))
        cmd = [os.path.join(bindir, "cs2"), "-insecure", "-novid", "-windowed", "-noborder",
               "-w", str(self.a.width), "-h", str(self.a.height), "-netconport", str(self.a.netport),
               "+sv_lan", "1", "+map", self.a.map]
        self.proc = subprocess.Popen(cmd, env=env, cwd=bindir)
        self.map = self.a.map

    # ---------------- console helpers ----------------
    def cmds(self, *lines):
        for l in lines:
            self.con.run(l, timeout=2.0)

    def getpos(self, timeout=1.5):
        for l in self.con.run("getpos", timeout=timeout):
            m = re.search(r"setpos\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+);\s*setang\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", l)
            if m:
                v = [float(x) for x in m.groups()]
                return {"x": v[0], "y": v[1], "z": v[2], "pitch": v[3], "yaw": v[4]}
        return None

    def pawns(self):
        out = []
        for l in self.con.run("ent_find player", timeout=4.0):
            m = re.match(r"\s*'player' : '' \(entindex (\d+)\)", l)
            if m:
                out.append(int(m.group(1)))
        return sorted(out)

    def find_player_pawn(self, pawns):
        """Find the pawn the local player controls by moving candidates and watching getpos."""
        saved = self.getpos() or self.pose
        z = saved["z"] if saved else 64.0
        found = None
        for idx in pawns:
            self.con.run("ent_setpos %d 4321 1234 %.2f" % (idx, z), timeout=1.5)
            end = time.time() + 1.0
            while time.time() < end:
                p = self.getpos()
                if p and abs(p["x"] - 4321) < 2 and abs(p["y"] - 1234) < 2:
                    found = idx
                    break
                time.sleep(0.05)
            if found:
                break
        if found and saved:
            self.con.run("setpos %.2f %.2f %.2f" % (saved["x"], saved["y"], saved["z"]), timeout=1.5)
            self.con.run("setang %.2f %.2f 0" % (saved["pitch"], saved["yaw"]), timeout=1.5)
        return found

    # ---------------- logs / events ----------------
    def on_log_line(self, line):
        m = KILL_RE.search(line)
        if not m:
            return
        g = m.groupdict()
        killer_is_bot = "BOT" in g["ks"]
        victim_is_bot = "BOT" in g["vs"]
        with self.lock:
            vpos = (float(g["vx"]), float(g["vy"]), float(g["vz"]))
            if victim_is_bot and not killer_is_bot:
                self.kills += 1
                kind = "kill"
            elif not victim_is_bot:
                self.deaths += 1
                kind = "death"
            else:
                kind = "bot_kill"
            # free the slot nearest the victim so a respawn can be re-placed
            if victim_is_bot and self.slots:
                best, bd = None, 80.0
                for i, s in enumerate(self.slots):
                    d = math.hypot(s["x"] - vpos[0], s["y"] - vpos[1])
                    if d < bd and i not in self.free_t:
                        best, bd = i, d
                if best is not None:
                    self.free_t[best] = time.time()
                    for k, v in list(self.assign.items()):
                        if v == best:
                            del self.assign[k]
            self.ev_seq += 1
            self.events.append({"seq": self.ev_seq, "kind": kind, "t": time.time(),
                                "payload": {"victim": g["v"], "weapon": g["w"], "headshot": bool(g["hs"]),
                                            "victim_pos": list(vpos)}})

    # ---------------- background tracker ----------------
    def tracker(self):
        last_ents = 0.0
        while True:
            try:
                p = self.getpos(timeout=1.0)
                if p:
                    with self.lock:
                        self.pose, self.pose_t = p, time.time()
                        self.tick += 1
                if self.tracking:
                    with self.lock:
                        need = len(self.assign) < len(self.slots)
                    # list entities only while a slot is empty (cheap), plus a slow sanity pass
                    if (need and time.time() - last_ents > 0.35) or time.time() - last_ents > 3.0:
                        last_ents = time.time()
                        self.place_bots()
            except Exception:
                pass
            time.sleep(0.02)

    def place_bots(self):
        pawns = self.pawns()
        if self.player_pawn not in pawns:
            self.player_pawn = self.find_player_pawn(pawns)
        if self.player_pawn is None:
            return  # never treat an unidentified pawn as a bot: it may be the player
        bots = [p for p in pawns if p != self.player_pawn]
        with self.lock:
            for k in list(self.assign):
                if k not in bots:
                    self.free_t.setdefault(self.assign.pop(k), time.time())
            used = set(self.assign.values())
            now = time.time()
            for p in bots:
                if p in self.assign:
                    continue
                free = [i for i in range(len(self.slots)) if i not in used]
                if not free:
                    break
                # a pawn we already placed once is the corpse of a killed bot, unless its slot has stayed
                # empty for a while (the engine reused the index for the respawned bot)
                stale = all(now - self.free_t.get(i, now) > 3.0 for i in free)
                if p in self.seen and not stale:
                    continue
                i = free[0]
                s = self.slots[i]
                self.con.run("ent_setpos %d %.2f %.2f %.2f" % (p, s["x"], s["y"], s["z"]), timeout=1.5)
                self.assign[p] = i
                self.seen.add(p)
                used.add(i)
                self.free_t.pop(i, None)

    # ---------------- protocol ----------------
    def hello(self):
        return {"protocol": 3, "game": "cs2", "game_version": "offline-insecure", "bridge_version": "0.1.0",
                "capabilities": {"reset": "construct", "events_lossless": False, "deterministic": False,
                                 "ready": False, "frame_times": False, "timescale": True}}

    def handle(self, req):
        c = req.get("cmd")
        if c == "hello":
            return self.hello()
        if c == "act":
            self.seq = req.get("seq")
            return {"seq": self.seq}
        if c == "observe":
            return self.observe()
        if c == "reset":
            return self.reset(req.get("seed"), req.get("options") or {})
        if c == "console":  # debugging passthrough
            return {"lines": self.con.run(req["line"], timeout=float(req.get("timeout", 3)))}
        if c == "close":
            return {"ok": True}
        return {"error": "unknown cmd %r" % c}

    def bots_privileged(self, pose):
        out = []
        if not pose:
            return out
        ex, ey, ez = pose["x"], pose["y"], pose["z"] + EYE_HEIGHT
        with self.lock:
            alive = set(self.assign.values())
            for i in sorted(alive):
                s = self.slots[i]
                dx, dy = s["x"] - ex, s["y"] - ey
                hd = math.hypot(dx, dy)
                tz = s["z"] + CHEST_HEIGHT
                yaw_t = math.degrees(math.atan2(dy, dx))
                pitch_t = math.degrees(math.atan2(ez - tz, hd))   # + is down (Source convention)
                dyaw = (yaw_t - pose["yaw"] + 180.0) % 360.0 - 180.0
                dpitch = pitch_t - pose["pitch"]
                out.append({"slot": i, "x": s["x"], "y": s["y"], "z": s["z"], "dist": round(hd, 1),
                            "yaw_to": round(yaw_t, 2), "pitch_to": round(pitch_t, 2),
                            "d_yaw": round(dyaw, 2), "d_pitch": round(dpitch, 2)})
        return out

    def elapsed(self):
        return (time.time() - self.t0) * self.speed

    def state(self):
        p = self.pose or {"x": 0.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0}
        with self.lock:
            return {"x": p["x"], "y": p["y"], "z": p["z"], "yaw": p["yaw"], "pitch": p["pitch"],
                    "kills": self.kills, "deaths": self.deaths, "bots_alive": len(self.assign),
                    "elapsed_s": round(self.elapsed(), 3)}

    def observe(self):
        now = time.time()
        with self.lock:
            evs = [{"seq": e["seq"], "kind": e["kind"], "age_ms": round((now - e["t"]) * 1000, 1),
                    "payload": e["payload"]} for e in self.events]
            self.events = []
        return {"epoch": self.epoch, "seq": self.seq, "tick": self.tick, "state": self.state(), "events": evs,
                "info": {"privileged": {"bots": self.bots_privileged(self.pose),
                                        "eye_height": EYE_HEIGHT}}}

    def wait_ready(self, timeout):
        end = time.time() + timeout
        while time.time() < end:
            p = self.getpos(timeout=1.0)
            if p and (abs(p["z"]) > 1 or abs(p["x"]) > 1):
                if self.pawns():
                    self.pose, self.pose_t = p, time.time()
                    return True
            time.sleep(0.5)
        return False

    def reset(self, seed, options):
        unknown = set(options) - KNOWN_OPTIONS
        if unknown:
            return {"error": "unknown reset options: %s" % sorted(unknown)}
        self.tracking = False
        self.speed = float(options.get("speed", 1.0))
        if self.speed <= 0:
            return {"error": "speed must be positive"}
        mp = options.get("map")
        if mp and mp != self.map:
            self.con.run("map %s" % mp, timeout=5)
            self.map = mp
            self.player_pawn = None
            time.sleep(5)
            if not self.wait_ready(120):
                return {"error": "map %s did not load" % mp}
        pl = options.get("player")
        bots = options.get("bots") or []
        c = self.cmds
        c("sv_cheats 1", "bot_stop 1", "bot_dont_shoot 1", "mp_respawn_on_death_t 1", "mp_respawn_on_death_ct 1",
          "mp_ignore_round_win_conditions 1", "mp_freezetime 0", "mp_buytime 0",
          "sv_infinite_ammo %d" % (1 if options.get("infinite_ammo", True) else 0),
          "weapon_recoil_scale %s" % (0 if options.get("no_recoil", True) else 2.0),
          "host_timescale %s" % self.speed,
          "log on", "mp_logdetail 3",
          'logaddress_add_http "http://127.0.0.1:%d/"' % (self.a.netport + 1))
        self.con.run("bot_quota %d" % len(bots), timeout=2)
        self.con.run("bot_quota_mode normal", timeout=2)
        # fresh spawn state: kill everyone then let the quota refill
        self.slots = [{"x": float(b["x"]), "y": float(b["y"]), "z": float(b["z"])} for b in bots]
        with self.lock:
            self.assign, self.free_t, self.seen = {}, {}, set()
            self.kills = self.deaths = 0
            self.events, self.ev_seq = [], 0
        lo = options.get("loadout")
        if lo:
            self.con.run("give %s" % lo, timeout=2)
            self.con.run("use %s" % lo, timeout=2)
        self.tracking = True
        # block until every slot holds a placed, alive bot
        end = time.time() + max(5, self.a.reset_wait)
        while time.time() < end and len(self.assign) < len(self.slots):
            time.sleep(0.2)
        if pl:
            for _ in range(5):
                self.con.run("setpos %.2f %.2f %.2f" % (pl["x"], pl["y"], pl["z"]), timeout=2)
                self.con.run("setang %.2f %.2f 0" % (pl.get("pitch", 0.0), pl["yaw"]), timeout=2)
                time.sleep(0.3)
                q = self.getpos()
                if q and abs(q["x"] - pl["x"]) < 3 and abs(q["y"] - pl["y"]) < 3:
                    break
            else:
                return {"error": "player pose not applied"}
        self.epoch += 1
        self.seq = None
        self.t0 = time.time()
        with self.lock:
            self.events, self.ev_seq = [], 0
            self.kills = self.deaths = 0
        if len(self.assign) < len(self.slots):
            return {"error": "only %d/%d bots placed" % (len(self.assign), len(self.slots))}
        p = self.getpos() or self.pose
        self.pose, self.pose_t = p, time.time()
        fp = hashlib.sha1(json.dumps([pl, bots, lo], sort_keys=True).encode()).hexdigest()[:12]
        return {"epoch": self.epoch, "tick": self.tick, "fingerprint": fp, "state": self.state(),
                "info": {"built": {k: v for k, v in options.items()}, "privileged": {"bots": self.bots_privileged(p)}}}


def serve(b, port):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port)); srv.listen(4)
    while True:
        conn, _ = srv.accept()
        f = conn.makefile("rwb")
        try:
            for line in f:
                try:
                    rep = b.handle(json.loads(line))
                except Exception as e:  # noqa
                    import traceback; traceback.print_exc()
                    rep = {"error": "%s: %s" % (type(e).__name__, e)}
                f.write((json.dumps(rep) + "\n").encode()); f.flush()
        except OSError:
            pass
        finally:
            conn.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=int(os.environ.get("VIDYAGYM_BRIDGE_PORT", 7777)))
    p.add_argument("--game-dir", required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--map", default="aim_botz")
    p.add_argument("--netport", type=int, default=2121)
    p.add_argument("--reset-wait", type=float, default=40.0)
    a = p.parse_args()
    b = Bridge(a)
    LogHandler.bridge = b
    threading.Thread(target=HTTPServer(("127.0.0.1", a.netport + 1), LogHandler).serve_forever, daemon=True).start()
    b.launch_game()
    if not b.con.connect():
        print("netcon never came up", file=sys.stderr); b.proc.kill(); sys.exit(1)
    if not b.wait_ready(240):
        print("map never became playable", file=sys.stderr); b.proc.kill(); sys.exit(1)
    threading.Thread(target=b.tracker, daemon=True).start()
    serve(b, a.port)   # bind the bridge port only once the world is live


if __name__ == "__main__":
    main()
