#!/usr/bin/env python3
"""Game-wide VidyaGym bridge for Counter-Strike 2 (offline -insecure listen server).

Official, non-injecting route: the Source 2 developer console over `-netconport` (world setup)
and Game State Integration (state + kills). No task constants live here: everything arrives via
`reset` options. Input is delivered by VidyaGym's host driver (`input.mode: host`), so `act`
only acks `seq`.
"""
import argparse, json, math, os, random, re, signal, socket, subprocess, sys, threading, time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NETCON_PORT = 2121
GSI_PORT = 7878
KNOWN_OPTIONS = {"map", "player", "bots", "weapon", "infinite_ammo", "invulnerable", "speed"}


POSE_RE = re.compile(r"setpos ([-\d.]+) ([-\d.]+) ([-\d.]+);setang ([-\d.]+) ([-\d.]+)")
EYE_HEIGHT = 64.03125  # getpos reports the eye position; standing eye height above the floor


class Console:
    def __init__(self, port):
        self.pose, self.pose_t = None, 0.0
        self.port, self.sock, self.lines, self.n, self.lock = port, None, deque(maxlen=4000), 0, threading.Lock()

    def connect(self, timeout):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            time.sleep(0.3)
        end = time.time() + timeout
        while time.time() < end:
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=2)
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
                for ln in done:
                    r = POSE_RE.search(ln.decode(errors="replace"))
                    if r:
                        self.pose, self.pose_t = [float(g) for g in r.groups()], time.time()
                    self.lines.append((self.n, ln.decode(errors="replace")))
                    self.n += 1

    def mark(self):
        with self.lock:
            return self.n

    def since(self, mark):
        with self.lock:
            return [t for i, t in self.lines if i >= mark]

    def send(self, *cmds):
        for c in cmds:
            self.sock.sendall((c + "\n").encode())
            time.sleep(0.03)


class GSI:
    def __init__(self):
        self.data, self.t, self.count = {}, 0.0, 0
        self.lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                try:
                    d = json.loads(body)
                except ValueError:
                    d = None
                if d is not None:
                    with outer.lock:
                        outer.data, outer.t, outer.count = d, time.time(), outer.count + 1
                self.send_response(200); self.end_headers()

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", GSI_PORT), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def snap(self):
        with self.lock:
            return self.data, self.t


def vec(s):
    try:
        return [float(x) for x in str(s).split(",")]
    except ValueError:
        return [0.0, 0.0, 0.0]


class Bridge:
    def __init__(self, args):
        self.args, self.con, self.gsi, self.proc = args, Console(NETCON_PORT), GSI(), None
        self.epoch, self.seq, self.eseq = 0, None, 0
        self.opts, self.bots, self.rng, self.floor = {}, [], random.Random(0), 0.0
        self.events, self.kills0, self.deaths0, self.last = [], 0, 0, {}
        self.t0, self.speed, self.last_health, self.kill_count = time.time(), 1.0, 100, 0
        self.lock = threading.Lock()
        self.stop_maint = threading.Event()

    # ---- game process -------------------------------------------------------------------
    def start_game(self):
        gd = self.args.game_dir
        cmd = [os.path.join(gd, "game/bin/linuxsteamrt64/cs2"), "-insecure", "-novid", "-windowed",
               "-w", str(self.args.width), "-h", str(self.args.height), "-netconport", str(NETCON_PORT),
               "+game_type", "0", "+game_mode", "1", "+map", "aim_botz"]
        self.proc = subprocess.Popen(cmd, cwd=gd, start_new_session=True)

    def kill_game(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(15)
            except Exception:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:
                    pass

    def wait_ready(self, timeout=240):
        if not self.con.connect(timeout):
            raise RuntimeError("netcon never came up")
        threading.Thread(target=self.poll_pose, daemon=True).start()
        end = time.time() + timeout
        while time.time() < end:
            d, t = self.gsi.snap()
            if d.get("map", {}).get("name", "").endswith("aim_botz") and d.get("player", {}).get("state", {}).get("health", 0) > 0 \
                    and time.time() - t < 3 and self.con.pose and time.time() - self.con.pose_t < 2:
                return
            time.sleep(1)
        raise RuntimeError("map aim_botz never became playable (no GSI with alive player)")

    # ---- world setup --------------------------------------------------------------------
    def place(self, idx, p):
        self.con.send(f"setpos_player {idx} {p[0]:.1f} {p[1]:.1f} {p[2]:.1f} 64")

    def poll_pose(self):
        while True:
            time.sleep(0.04)
            try:
                self.con.sock.sendall(b"getpos\n")
            except Exception:
                time.sleep(0.5)

    def maintain(self):
        while not self.stop_maint.is_set():
            time.sleep(0.5)
            try:
                with self.lock:
                    for b in self.bots:
                        self.place(b["index"], b["pos"])
            except Exception:
                pass

    def bot_count_reported(self):
        m = self.con.mark()
        self.con.send("status")
        time.sleep(1.2)
        for ln in self.con.since(m):
            r = re.search(r"(\d+) humans?, (\d+) bots", ln)
            if r:
                return int(r.group(2))
        return None

    def reset(self, seed, options):
        unknown = set(options) - KNOWN_OPTIONS
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        self.stop_maint.set()
        time.sleep(0.6)
        if not self.con.connect(20):
            raise RuntimeError("netcon reconnect failed")
        self.opts, self.rng = options, random.Random(seed)
        self.speed = float(options.get("speed", 1.0))
        d, t = self.gsi.snap()
        if not d.get("map", {}).get("name", "").endswith(options.get("map", "aim_botz")):
            raise RuntimeError(f"wrong map: {d.get('map', {}).get('name')}")
        bots = options["bots"]
        c = self.con
        c.send("sv_cheats 1", "mp_limitteams 0", "mp_autoteambalance 0", "mp_warmup_end", "bot_quota 0",
               "bot_quota_mode normal", "bot_kick", "bot_stop 1", "bot_dont_shoot 1", "bot_difficulty 0",
               "mp_respawn_on_death_t 1", "mp_respawn_on_death_ct 1", "mp_ignore_round_win_conditions 1",
               "mp_roundtime 60", "mp_freezetime 0", "mp_respawn_immunity_time 0",
               "mp_free_armor 0",
               f"sv_infinite_ammo {({'off': 0, 'clip': 1, 'reserve': 2})[options.get('infinite_ammo', 'reserve')]}",
               "host_timescale 1")
        time.sleep(1.0)
        m = c.mark()
        def controllers():
            mk = c.mark()
            c.send("ent_find cs_player_controller")
            time.sleep(1.0)
            return sorted({int(r.group(1)) for ln in c.since(mk) for r in [re.search(r"cs_player_controller.*entindex (\d+)", ln)] if r})

        for _ in range(int(bots["count"])):  # the map may add a bot of its own per add: use all of them
            for team in ("bot_add_ct", "bot_add_t"):  # whichever team the human is not on has room
                m2 = c.mark()
                c.send(team)
                time.sleep(0.6)
                if not any("Could not add bot" in ln for ln in c.since(m2)):
                    break
            if len(controllers()) - 1 >= int(bots["count"]):
                break
        c.send("mp_restartgame 1")
        time.sleep(3.5)
        idxs = [i for i in controllers() if i != 1]  # entindex 1 is the human's controller
        if len(idxs) < int(bots["count"]):
            raise RuntimeError(f"only {len(idxs)} of {bots['count']} bots joined; console tail: {c.since(m)[-4:]}")
        p = options["player"]
        c.send(f"setpos_player 1 {p['pos'][0]} {p['pos'][1]} {p['pos'][2]} 200", f"setang {p['pitch']} {p['yaw']} 0")
        time.sleep(1.0)
        floor = self.floor = self.state()["z"]  # GSI reports the player origin (feet), so this is the floor height
        spots = [[s_[0], s_[1], s_[2] + floor] for s_ in bots["spots"]]
        free = [list(map(float, q)) for q in ([x_[0], x_[1], x_[2] + floor] for x_ in bots["pool"]) if list(map(float, q)) not in spots]
        self.rng.shuffle(free)
        while len(spots) < len(idxs):
            spots.append(free.pop())
        with self.lock:
            self.bots = [{"index": u, "pos": spots[i], "dead_until": 0.0} for i, u in enumerate(idxs)]
            for b in self.bots:
                self.place(b["index"], b["pos"])
        if options.get("weapon"):
            c.send("strip", f"give {options['weapon']}")
        if options.get("invulnerable", True):
            c.send("god")
        c.send(f"setpos_player 1 {p['pos'][0]} {p['pos'][1]} {p['pos'][2]} 200",
               f"setang {p['pitch']} {p['yaw']} 0", f"host_timescale {self.speed}")
        time.sleep(0.8)
        d, t = self.gsi.snap()
        pl = d.get("player", {})
        self.kills0 = pl.get("match_stats", {}).get("kills", 0)
        self.deaths0 = pl.get("match_stats", {}).get("deaths", 0)
        self.last = {"kills": self.kills0, "deaths": self.deaths0}
        self.kill_count, self.events, self.eseq, self.seq = 0, [], 0, None
        self.t0 = time.time()
        self.epoch += 1
        self.stop_maint.clear()
        threading.Thread(target=self.maintain, daemon=True).start()
        n = self.bot_count_reported()
        st = self.state()
        st["bots_reported"] = n if n is not None else len(self.bots)
        return {"epoch": self.epoch, "tick": self.gsi.count, "fingerprint": self.fingerprint(),
                "state": st, "info": {"built": options, "privileged": self.privileged()}}

    def fingerprint(self):
        return str(abs(hash(json.dumps(self.opts, sort_keys=True) + str([b["pos"] for b in self.bots]))) % 10**12)

    # ---- observation --------------------------------------------------------------------
    def state(self):
        d, t = self.gsi.snap()
        pl = d.get("player", {})
        pose = self.con.pose or [0.0, 0.0, EYE_HEIGHT, 0.0, 0.0]
        pos, pitch, yaw = [pose[0], pose[1], pose[2] - EYE_HEIGHT], pose[3], pose[4]  # feet z, Source angles
        pose_age = (time.time() - self.con.pose_t) * 1000.0 if self.con.pose else 1e6
        ms, stt = pl.get("match_stats", {}), pl.get("state", {})
        ammo = 0
        for w in (pl.get("weapons") or {}).values():
            if w.get("state") == "active":
                ammo = w.get("ammo_clip", 0)
        return {"x": pos[0], "y": pos[1], "z": pos[2], "yaw": yaw, "pitch": pitch,
                "health": float(stt.get("health", 0)), "ammo": float(ammo),
                "kills": float(ms.get("kills", 0) - self.kills0), "deaths": float(ms.get("deaths", 0) - self.deaths0),
                "elapsed": (time.time() - self.t0) * self.speed, "bots": float(len(self.bots)),
                "map_loaded": 1.0 if d.get("map", {}).get("name", "").endswith("aim_botz") else 0.0,
                "gsi_age_ms": max((time.time() - t) * 1000.0, pose_age)}

    def privileged(self):
        now = time.time()
        return {"bots": [{"pos": b["pos"], "alive_est": now >= b["dead_until"]} for b in self.bots],
                "floor_z": self.floor, "pool": self.opts.get("bots", {}).get("pool", [])}

    def observe(self):
        st = self.state()
        ev = []
        with self.lock:
            k, de, h = st["kills"], st["deaths"], st["health"]
            for _ in range(int(k - self.last.get("k", 0))):
                self.eseq += 1
                self.kill_count += 1
                self.mark_dead()
                ev.append({"seq": self.eseq, "kind": "kill", "age_ms": 30.0, "payload": {"total": self.kill_count}})
            for _ in range(int(de - self.last.get("d", 0))):
                self.eseq += 1
                ev.append({"seq": self.eseq, "kind": "death", "age_ms": 30.0})
            if h < self.last.get("h", 100):
                self.eseq += 1
                ev.append({"seq": self.eseq, "kind": "damage", "age_ms": 30.0, "payload": {"amount": self.last.get("h", 100) - h}})
            self.last.update(k=k, d=de, h=h)
        return {"epoch": self.epoch, "seq": self.seq, "tick": self.gsi.count, "state": st, "events": ev,
                "ready": True, "info": {"privileged": self.privileged()}}

    def mark_dead(self):
        """A kill happened: the bot nearest the crosshair is the one that died; respawn pool relocation."""
        st = self.state()
        best, bd = None, 1e9
        for b in self.bots:
            if time.time() < b["dead_until"]:
                continue
            dx, dy = b["pos"][0] - st["x"], b["pos"][1] - st["y"]
            ang = math.degrees(math.atan2(dy, dx))
            diff = abs((ang - st["yaw"] + 180) % 360 - 180)
            if diff < bd:
                best, bd = b, diff
        if best is not None:
            bots = self.opts["bots"]
            best["dead_until"] = time.time() + float(bots.get("respawn_delay_s", 1.0))
            if bots.get("relocate_on_kill", True) and bots.get("pool"):
                taken = [tuple(o["pos"]) for o in self.bots]
                free = [p for p in bots["pool"] if tuple(p) not in taken] or bots["pool"]
                best["pos"] = list(map(float, self.rng.choice(free)))

    # ---- protocol -----------------------------------------------------------------------
    def handle(self, m):
        cmd = m.get("cmd")
        if cmd == "hello":
            return {"protocol": 3, "game": "cs2", "game_version": "1.42", "bridge_version": "0.1.0",
                    "capabilities": {"reset": "console-construct", "events_lossless": False, "deterministic": False,
                                     "ready": False, "frame_times": False, "timescale": True}}
        if cmd == "reset":
            return self.reset(m.get("seed") or 0, m.get("options") or {})
        if cmd == "act":
            self.seq = m["seq"]
            return {"seq": m["seq"]}
        if cmd == "observe":
            return self.observe()
        if cmd == "dump":
            return {"gsi": self.gsi.snap()[0]}
        if cmd == "close":
            self.stop_maint.set()
            return {}
        return {"error": f"unknown cmd {cmd}"}

    def serve(self, port):
        self.start_game()
        self.wait_ready()
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", int(os.environ.get("VIDYAGYM_BRIDGE_PORT", port))))
        srv.listen(4)
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self.client, args=(conn,), daemon=True).start()

    def client(self, conn):
        f = conn.makefile("rwb")
        for line in f:
            try:
                reply = self.handle(json.loads(line))
            except Exception as e:  # reported to VidyaGym as an error reply
                reply = {"error": f"{type(e).__name__}: {e}"}
            f.write((json.dumps(reply) + "\n").encode())
            f.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()
    b = Bridge(a)
    signal.signal(signal.SIGTERM, lambda *_: (b.kill_game(), sys.exit(0)))
    try:
        b.serve(a.port)
    finally:
        b.kill_game()
