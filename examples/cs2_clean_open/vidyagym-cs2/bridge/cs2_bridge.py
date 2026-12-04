"""Game-wide CS2 bridge: launches CS2 (-insecure local listen server), talks to its loopback
developer console (-netconport) and speaks the VidyaGym bridge protocol. No task constants."""
import json, os, re, socket, subprocess, sys, threading, time

NETCON = 2121
class Con:
    def __init__(self, port):
        self.port, self.sock, self.buf, self.lock = port, None, [], threading.Lock()
        self.log = []  # (t, line)
    def connect(self, timeout=150):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), 2)
                self.sock.settimeout(None)
                threading.Thread(target=self._rd, daemon=True).start()
                return True
            except OSError:
                time.sleep(1)
        return False
    def _rd(self):
        pend = b""
        while True:
            try: d = self.sock.recv(65536)
            except OSError: return
            if not d: return
            pend += d
            *lines, pend = pend.split(b"\n")
            with self.lock:
                for l in lines:
                    self.log.append((time.time(), l.decode("utf8", "replace").rstrip("\r")))
                del self.log[:-5000]
    def send(self, cmd):
        self.sock.sendall((cmd + "\n").encode())
    def since(self, t):
        with self.lock: return [l for (x, l) in self.log if x >= t]
    def run(self, cmd, wait=0.4):
        t = time.time(); self.send(cmd); time.sleep(wait); return self.since(t)


KILL = re.compile(r'"(?P<a>.*?)<(?P<aid>\d+)><(?P<aguid>[^>]*)><(?P<ateam>[^>]*)>"(?: \[[^\]]*\])? killed "(?P<v>.*?)<(?P<vid>\d+)><(?P<vguid>[^>]*)><(?P<vteam>[^>]*)>"(?: \[(?P<vpos>[^\]]*)\])?')
POS = re.compile(r'setpos (\S+) (\S+) (\S+);setang (\S+) (\S+) (\S+)')

GSI_PORT = 7790
GSI = {"data": {}, "t": 0.0}
def start_gsi():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try: GSI["data"] = json.loads(self.rfile.read(n)); GSI["t"] = time.time()
            except Exception: pass
            self.send_response(200); self.end_headers()
        def log_message(self, *a): pass
    srv = HTTPServer(("127.0.0.1", GSI_PORT), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

class World:
    """Generic CS2 world-builder / telemetry. Task data arrives only through reset options."""
    def __init__(self, con):
        self.con, self.epoch, self.seq, self.applied = con, 0, -1, None
        self.events, self.evseq, self.lock = [], 0, threading.Lock()
        self.bots = {}      # userid -> {"pos":[x,y,z], "alive":bool, "name":str}
        self.player = {"pos": [0, 0, 0], "ang": [0, 0, 0]}
        self.kills = self.deaths = 0
        self.pool, self.respawn_delay, self.pending = [], 1.0, []
        self.rng = __import__("random").Random(0)
        self.logmark, self.human_id, self.ready = 0.0, None, False
        self.frames, self.t_last_obs = 0, time.time()
        self.gsi_kills = self.gsi_deaths = None; self.health = 100
        threading.Thread(target=self.loop, daemon=True).start()

    def event(self, kind, payload=None):
        with self.lock:
            self.evseq += 1
            self.events.append({"seq": self.evseq, "kind": kind, "at": time.time(), "payload": payload or {}})

    def cmd(self, c): self.con.send(c)

    def poll_pos(self):
        out = self.con.run("getpos", 0.08)
        for l in out:
            m = POS.search(l)
            if m:
                v = [float(x) for x in m.groups()]
                self.player = {"pos": v[:3], "ang": v[3:]}
                return True
        return False

    def loop(self):
        mark = time.time()
        while True:
            try:
                if self.con.sock is None: time.sleep(0.2); continue
                self.con.send("getpos")
                time.sleep(0.05)
                for l in self.con.since(mark):
                    m = POS.search(l)
                    if m:
                        v = [float(x) for x in m.groups()]
                        self.player = {"pos": v[:3], "ang": v[3:]}
                mark = time.time() - 0.01
                self.poll_gsi()
                self.hold_bots()
                now = time.time()
                for item in list(self.pending):
                    if now >= item[0]:
                        self.pending.remove(item); self.respawn(item[1])
            except Exception as e:
                print("loop err", e, flush=True); time.sleep(0.5)

    def poll_gsi(self):
        p = (GSI["data"] or {}).get("player") or {}
        ms, st = p.get("match_stats") or {}, p.get("state") or {}
        self.health = st.get("health", 100)
        if not ms or time.time() - GSI["t"] > 3: return
        k, d = int(ms.get("kills", 0)), int(ms.get("deaths", 0))
        if self.gsi_kills is None: self.gsi_kills, self.gsi_deaths = k, d; return
        for _ in range(max(0, k - self.gsi_kills)): self.on_kill()
        if d > self.gsi_deaths: self.deaths += d - self.gsi_deaths; self.event("death", {})
        self.gsi_kills, self.gsi_deaths = k, d

    def aim_error(self, pos):
        """Angle (deg) between the player's view ray and the direction to pos (bot chest)."""
        px, py, pz = self.player["pos"]; pitch, yaw = self.player["ang"][0], self.player["ang"][1]
        import math
        dx, dy, dz = pos[0] - px, pos[1] - py, pos[2] + 40 - (pz + 64)
        ty = math.degrees(math.atan2(dy, dx)); tp = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        return abs((ty - yaw + 180) % 360 - 180) + abs(tp - pitch)

    def on_kill(self):
        alive = [u for u, b in self.bots.items() if b["alive"]]
        if not alive: return
        uid = min(alive, key=lambda u: self.aim_error(self.bots[u]["pos"]))
        self.bots[uid]["alive"] = False
        self.kills += 1
        self.event("kill", {"userid": uid})
        self.pending.append((time.time() + self.respawn_delay, uid))

    def hold_bots(self):
        now = time.time()
        if now - getattr(self, "_held", 0) < 0.5: return
        self._held = now
        for uid, b in self.bots.items():
            if b["alive"]: self.cmd(f"setpos_player {uid} {b['pos'][0]} {b['pos'][1]} {b['pos'][2]}")

    def place(self, uid, pos):
        self.cmd(f"setpos_player {uid} {pos[0]} {pos[1]} {pos[2]}")
        self.bots[uid]["pos"] = list(pos)

    def respawn(self, uid):
        if uid not in self.bots: return
        pos = self.rng.choice(self.pool) if self.pool else self.bots[uid]["pos"]
        self.cmd(f"bot_kick {self.bots[uid]['name']}") if False else None
        self.bots[uid]["alive"] = True
        self.place(uid, pos)
        self.event("bot_respawn", {"userid": uid})

    def wait_for(self, pred, timeout, what):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if pred(): return
            time.sleep(0.2)
        raise RuntimeError("timeout waiting for " + what)

    def reset(self, seed, opts):
        known = {"map", "player_spawn", "player_angles", "bots", "respawn_points", "respawn_delay_s",
                 "weapon", "speed", "bot_health"}
        bad = set(opts) - known
        if bad: raise ValueError(f"unknown options {sorted(bad)}")
        c = self.con
        self.rng = __import__("random").Random(seed or 0)
        self.pending.clear(); self.bots.clear()
        with self.lock: self.events.clear(); self.evseq = 0
        self.kills = self.deaths = 0; self.gsi_kills = self.gsi_deaths = None; self.seq = -1; self.applied = None
        self.pool = [list(p) for p in opts["respawn_points"]]
        self.respawn_delay = float(opts["respawn_delay_s"])
        c.send("sv_cheats 1")
        c.send("mp_warmup_end;mp_limitteams 0;mp_autoteambalance 0;bot_join_after_player 0;bot_quota_mode normal;"
               "bot_quota 0;bot_kick;mp_humanteam CT;bot_stop 1;bot_dont_shoot 1;bot_chatter off;bot_allow_rogues 0;"
               "sensitivity 1;m_yaw 0.022;m_pitch 0.022;m_rawinput 1;mp_teammates_are_enemies 1;mp_respawn_on_death_t 1;mp_respawn_on_death_ct 1;"
               "mp_respawn_immunity_time 0;sv_infinite_ammo 1;mp_roundtime 60;mp_round_restart_delay 0;"
               "mp_freezetime 0;mp_buytime 0;mp_ignore_round_win_conditions 1;ammo_grenade_limit_total 0;"
               f"host_timescale {float(opts.get('speed', 1.0))};sv_showimpacts 0")
        time.sleep(0.5)
        mark = time.time()
        c.send("mp_restartgame 1"); time.sleep(2.0)
        c.send("jointeam 3 1"); time.sleep(1.0)
        # add bots on the T side, then collect their userids from the log
        n = len(opts["bots"])
        c.send("bot_kick all;bot_quota 0"); time.sleep(1.0)
        mark = time.time()
        c.send("bot_difficulty 0")
        joined = {}
        for attempt in range(12):
            for l in c.since(mark):
                m = re.search(r'"(?P<n>.*?)<(?P<id>\d+)><BOT><', l)
                if m: joined[int(m["id"])] = m["n"].strip()
            if len(joined) >= n: break
            c.send("bot_add_ct"); time.sleep(1.0)
        for uid in sorted(joined)[n:]:
            c.send(f'bot_kick "{joined[uid]}"'); del joined[uid]
        for uid, name in joined.items():
            self.bots[uid] = {"name": name, "pos": [0, 0, 0], "alive": True}
        if len(self.bots) != n:
            seen = [l for l in c.since(mark) if "BOT" in l or "bot" in l.lower()][-8:]
            raise RuntimeError(f"expected {n} bots, got {len(self.bots)}; log tail: {seen}")
        time.sleep(1.0)
        c.send("mp_respawn_on_death_t 1")
        time.sleep(0.5)
        px, py, pz = opts["player_spawn"]
        for attempt in range(25):   # setpos does not clear velocity/held keys: retry until settled
            c.send("-forward;-back;-moveleft;-moveright;-jump;-attack")
            if attempt in (4, 12): c.send("jointeam 3 1")
            c.send(f"setpos {px} {py} {pz}")
            c.send("setang {} {} 0".format(*opts["player_angles"]))
            time.sleep(0.35)
            q = self.player["pos"]
            if abs(q[0] - px) < 2.5 and abs(q[1] - py) < 2.5 and abs(q[2] - pz) < 4.0:
                time.sleep(0.15)
                q2 = self.player["pos"]
                if abs(q2[0] - q[0]) < 0.5 and abs(q2[1] - q[1]) < 0.5: break
        else:
            raise RuntimeError(f"player did not settle at spawn: {self.player}")
        c.send("strip;give weapon_knife;give weapon_" + opts.get("weapon", "ak47") + ";use weapon_" + opts.get("weapon", "ak47"))
        for uid, pos in zip(sorted(self.bots), opts["bots"]):
            self.place(uid, pos)
        time.sleep(0.5)
        self.epoch += 1
        self.t_reset = time.time()

    def state(self):
        return {"x": self.player["pos"][0], "y": self.player["pos"][1], "z": self.player["pos"][2],
                "pitch": self.player["ang"][0], "yaw": self.player["ang"][1],
                "kills": self.kills, "deaths": self.deaths,
                "health": self.health, "bots_alive": sum(1 for b in self.bots.values() if b["alive"]),
                "n_bots": len(self.bots)}

    def privileged(self):
        return {"bots": [{"userid": u, "pos": b["pos"], "alive": b["alive"]} for u, b in self.bots.items()]}

def main():
    port = int(os.environ.get("VIDYAGYM_BRIDGE_PORT", sys.argv[1]))
    game_dir = sys.argv[2]
    env = dict(os.environ)
    b = os.path.join(game_dir, "game", "bin", "linuxsteamrt64")
    env["LD_LIBRARY_PATH"] = b + ":" + os.path.join(game_dir, "game", "csgo", "bin", "linuxsteamrt64") + ":" + env.get("LD_LIBRARY_PATH", "")
    cmd = [os.path.join(b, "cs2"), "-insecure", "-windowed", "-w", "1280", "-h", "720", "-novid",
           "-netconport", str(NETCON), "+map", "aim_botz", "+sv_cheats", "1"]
    logf = open("cs2_game.log", "ab")
    game = subprocess.Popen(cmd, env=env, cwd=os.path.join(game_dir, "game"), stdout=logf, stderr=logf)
    con = Con(NETCON)
    if not con.connect(): raise SystemExit("netcon never came up")
    # wait for the map: getpos answers with a position once the player is in the world
    t0 = time.time()
    while time.time() - t0 < 150:
        if any(POS.search(l) for l in con.run("getpos", 0.5)): break
        time.sleep(1)
    time.sleep(3)
    start_gsi()
    w = World(con)
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port)); srv.listen(1)
    print("bridge listening", flush=True)
    while True:
        c, _ = srv.accept(); f = c.makefile("rwb")
        for line in f:
            try:
                req = json.loads(line); k = req["cmd"]
                if k == "con":
                    rep = {"out": con.run(req["line"], req.get("wait", 0.5))}
                elif k == "hello":
                    rep = {"protocol": 3, "game": "cs2", "game_version": "2", "bridge_version": "0.1.0",
                           "capabilities": {"reset": "construct", "events_lossless": True, "deterministic": False,
                                            "timescale": True}}
                elif k == "reset":
                    w.reset(req.get("seed"), req.get("options", {}))
                    st = w.state()
                    print("reset state", st, flush=True)
                    rep = {"epoch": w.epoch, "tick": 0, "fingerprint": __import__("hashlib").sha1(json.dumps(req.get("options"), sort_keys=True).encode()).hexdigest()[:12],
                           "state": st, "info": {"built": req.get("options", {}), "privileged": w.privileged()}}
                elif k == "act":
                    w.seq = req["seq"]; w.applied = w.seq; rep = {"seq": req["seq"]}
                elif k == "observe":
                    with w.lock:
                        evs = w.events; w.events = []
                    now = time.time()
                    rep = {"epoch": w.epoch, "seq": w.applied, "tick": 0, "state": w.state(),
                           "events": [{"seq": e["seq"], "kind": e["kind"], "age_ms": (now - e["at"]) * 1000, "payload": e["payload"]} for e in evs],
                           "ready": True, "info": {"privileged": w.privileged()}}
                elif k == "close":
                    rep = {}
                else:
                    rep = {"error": "unknown cmd " + str(k)}
            except Exception as e:
                import traceback; traceback.print_exc()
                rep = {"error": repr(e)}
            f.write((json.dumps(rep) + "\n").encode()); f.flush()
main()
