#!/usr/bin/env python3
"""VidyaGym bridge for Counter-Strike 2 (offline listen server, -insecure).

Reusable game-wide helper: it launches CS2, drives it through Source 2's built-in developer
console (-netconport) and reads state from Game State Integration (GSI) JSON plus `getpos`.
It holds no task data: everything arrives in `reset` options. Frames and input are VidyaGym's.
"""
import argparse, atexit, hashlib, http.server, json, os, re, signal, socket, subprocess
import sys, threading, time

PROTOCOL = 3
KNOWN_OPTIONS = {"workshop_id", "map", "cvars", "commands", "weapon", "spawn", "restart_round",
                 "min_bots", "speed"}
POS_RE = re.compile(r"setpos\s+(\S+)\s+(\S+)\s+(\S+);setang\s+(\S+)\s+(\S+)\s+(\S+)")
BOTS_RE = re.compile(r"players\s*:\s*(\d+)\s+humans?,\s*(\d+)\s+bots?")


def log(*a):
    print("[cs2-bridge]", *a, flush=True)


class Game:
    def __init__(self, args):
        self.args = args
        self.proc = None
        self.con = None
        self.con_lock = threading.Lock()
        self.lines = []
        self.gsi = {}
        self.gsi_t = 0.0
        self.pos = None
        self.pos_t = 0.0
        self.bots = None
        self.bots_t = 0.0
        self.lock = threading.Lock()
        self.echo_tokens = set()

    # ---- launch -------------------------------------------------------------------------
    def write_gsi_cfg(self):
        cfg = os.path.join(self.args.game_dir, "game", "csgo", "cfg",
                           "gamestate_integration_vidyagym.cfg")
        body = ('"VidyaGym"\n{\n "uri" "http://127.0.0.1:%d"\n "timeout" "1.0"\n "buffer" "0.0"\n'
                ' "throttle" "0.05"\n "heartbeat" "0.2"\n "data"\n {\n  "provider" "1"\n'
                '  "map" "1"\n  "round" "1"\n  "player_id" "1"\n  "player_state" "1"\n'
                '  "player_weapons" "1"\n  "player_match_stats" "1"\n }\n}\n' % self.args.gsi_port)
        with open(cfg, "w") as f:
            f.write(body)

    def start(self):
        self.write_gsi_cfg()
        gsi_srv = http.server.ThreadingHTTPServer(("127.0.0.1", self.args.gsi_port), self._handler())
        threading.Thread(target=gsi_srv.serve_forever, daemon=True).start()
        exe = os.path.join(self.args.game_dir, "game", "bin", "linuxsteamrt64", "cs2")
        cmd = [exe, "-insecure", "-novid", "-windowed", "-w", str(self.args.width), "-h",
               str(self.args.height), "-nojoy", "-console", "-netconport", str(self.args.con_port),
               "-condebug"] + self.args.game_args
        log("launch", " ".join(cmd))
        self.proc = subprocess.Popen(cmd, cwd=os.path.dirname(exe), stdout=sys.stdout,
                                     stderr=sys.stderr, start_new_session=True)
        atexit.register(self.stop)
        deadline = time.time() + self.args.boot_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit("cs2 exited during boot: %s" % self.proc.returncode)
            try:
                self.con = socket.create_connection(("127.0.0.1", self.args.con_port), timeout=2)
                break
            except OSError:
                time.sleep(1)
        else:
            raise SystemExit("netcon never opened")
        self.con.settimeout(None)
        threading.Thread(target=self._read_con, daemon=True).start()
        # the console must answer before we call the game ready
        tok = "vg_ready_%d" % os.getpid()
        while time.time() < deadline:
            self.send("echo " + tok)
            time.sleep(1)
            if any(tok in l and "echo" not in l for l in self.lines[-200:]):
                break
        else:
            raise SystemExit("console never answered")
        threading.Thread(target=self._tail_log, daemon=True).start()
        threading.Thread(target=self._poll, daemon=True).start()
        log("console ready")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(8)
            except Exception:
                pass
            if self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                except Exception:
                    pass

    # ---- console ------------------------------------------------------------------------
    def send(self, cmd):
        with self.con_lock:
            self.con.sendall((cmd + "\n").encode())

    def _read_con(self):
        buf = b""
        while True:
            try:
                d = self.con.recv(65536)
            except OSError:
                return
            if not d:
                return
            buf += d
            *done, buf = buf.split(b"\n")
            for raw in done:
                line = raw.decode("utf-8", "replace").strip()
                self.lines.append(line)
                if len(self.lines) > 2000:
                    del self.lines[:1000]
                m = POS_RE.search(line)
                if m:
                    try:
                        v = [float(x) for x in m.groups()]
                        with self.lock:
                            self.pos, self.pos_t = v, time.time()
                    except ValueError:
                        pass
                m = BOTS_RE.search(line)
                if m:
                    with self.lock:
                        self.bots, self.bots_t = int(m.group(2)), time.time()

    def _tail_log(self):
        """`status` output only reaches console.log (-condebug), so parse the bot count there."""
        path = os.path.join(self.args.game_dir, "game", "csgo", "console.log")
        while not os.path.exists(path):
            time.sleep(0.5)
        with open(path, "r", errors="replace") as f:
            f.seek(0, os.SEEK_END)
            while self.proc.poll() is None:
                line = f.readline()
                if not line:
                    time.sleep(0.05)
                    continue
                m = BOTS_RE.search(line)
                if m:
                    with self.lock:
                        self.bots, self.bots_t = int(m.group(2)), time.time()

    def _poll(self):
        n = 0
        while self.proc.poll() is None:
            try:
                self.send("getpos")
                if n % 20 == 0:
                    self.send("status")
            except OSError:
                return
            n += 1
            time.sleep(0.2)

    # ---- GSI ----------------------------------------------------------------------------
    def _handler(self):
        game = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                try:
                    data = json.loads(self.rfile.read(n) or b"{}")
                    with game.lock:
                        game.gsi, game.gsi_t = data, time.time()
                except ValueError:
                    pass
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        return H

    def snap(self):
        with self.lock:
            return dict(gsi=self.gsi, gsi_t=self.gsi_t, pos=self.pos, pos_t=self.pos_t,
                        bots=self.bots, bots_t=self.bots_t)


class Bridge:
    def __init__(self, game):
        self.g = game
        self.epoch = 0
        self.seq = None
        self.event_seq = 0
        self.t0 = time.time()
        self.speed = 1.0
        self.last = {}
        self.pending = []

    # ---- state --------------------------------------------------------------------------
    def read_state(self):
        s = self.g.snap()
        gsi = s["gsi"] or {}
        pl = gsi.get("player") or {}
        st = pl.get("state") or {}
        ms = pl.get("match_stats") or {}
        weapons = pl.get("weapons") or {}
        active = {}
        for w in weapons.values():
            if w.get("state") == "active":
                active = w
        pos = s["pos"] or [0.0] * 6
        mp = gsi.get("map") or {}
        return {
            "x": pos[0], "y": pos[1], "z": pos[2], "pitch": pos[3], "yaw": pos[4],
            "health": float(st.get("health", 0)), "armor": float(st.get("armor", 0)),
            "ammo_clip": float(active.get("ammo_clip", 0)),
            "ammo_reserve": float(active.get("ammo_reserve", 0)),
            "kills": int(ms.get("kills", 0)), "deaths": int(ms.get("deaths", 0)),
            "round_kills": int(st.get("round_kills", 0)),
            "damage_dealt": float(st.get("round_totaldmg", 0)),
            "bots": int(s["bots"] or 0),
            "alive": 1 if (pl.get("steamid") and st.get("health", 0) > 0) else 0,
            "elapsed_s": (time.time() - self.t0) * self.speed,
        }, {"map": mp.get("name", ""), "weapon": active.get("name", ""),
            "phase": (gsi.get("round") or {}).get("phase", ""), "gsi_age": time.time() - s["gsi_t"],
            "pos_age": time.time() - s["pos_t"]}

    def emit(self, kind, payload=None, age_ms=0.0):
        self.event_seq += 1
        self.pending.append({"seq": self.event_seq, "kind": kind, "age_ms": age_ms,
                             "payload": payload or {}})

    def diff_events(self, st):
        prev = self.last
        if prev:
            for _ in range(max(0, st["kills"] - prev["kills"])):
                self.emit("kill")
            for _ in range(max(0, st["deaths"] - prev["deaths"])):
                self.emit("death")
            if st["damage_dealt"] > prev["damage_dealt"]:
                self.emit("damage", {"amount": st["damage_dealt"] - prev["damage_dealt"]})
            if st["health"] < prev["health"]:
                self.emit("hurt", {"amount": prev["health"] - st["health"]})
        self.last = st

    # ---- commands -----------------------------------------------------------------------
    def hello(self, _):
        return {"protocol": PROTOCOL, "game": "cs2", "game_version": "source2",
                "bridge_version": "0.1.0",
                "capabilities": {"reset": "reload_map_and_restart_round", "events_lossless": False,
                                 "deterministic": False, "ready": False, "frame_times": False,
                                 "timescale": True}}

    def wait_for(self, pred, timeout, what):
        end = time.time() + timeout
        while time.time() < end:
            if self.g.proc.poll() is not None:
                raise RuntimeError("cs2 exited")
            r = pred()
            if r:
                return r
            time.sleep(0.2)
        raise RuntimeError("timeout waiting for " + what)

    def reset(self, req):
        o = dict(req.get("options") or {})
        unknown = set(o) - KNOWN_OPTIONS
        if unknown:
            raise RuntimeError("unknown options: %s" % sorted(unknown))
        g = self.g
        speed = float(o.get("speed", 1.0))
        g.send("host_timescale 1")
        want_map = o.get("map")
        wid = o.get("workshop_id")
        if want_map:
            def on_map():
                return want_map in (self.read_state()[1]["map"] or "")
            if not on_map():
                g.send("map_workshop %s %s" % (wid, want_map) if wid else "map %s" % want_map)
                self.wait_for(on_map, 90, "map " + want_map)
                time.sleep(3)
        for k, v in (o.get("cvars") or {}).items():
            g.send("%s %s" % (k, v))
        for c in o.get("commands") or []:
            g.send(c)
        if o.get("restart_round"):
            g.send("mp_restartgame 1")
            time.sleep(2.5)
        self.wait_for(lambda: self.read_state()[0]["alive"] and self.read_state()[0]["health"] > 0,
                      40, "player alive")
        w = o.get("weapon")
        if w:
            def has_active():
                return self.read_state()[1]["weapon"] == w
            for attempt in range(4):
                if has_active():
                    break
                g.send("sv_cheats 1")
                g.send("give " + w)
                time.sleep(1.0)
                g.send("use " + w)
                try:
                    self.wait_for(has_active, 4, "weapon " + w)
                except RuntimeError as e:
                    if "exited" in str(e) or attempt == 3:
                        raise
                    g.send("slot1")
        sp = o.get("spawn")
        if sp:
            x, y, z = sp["pos"]
            g.send("setpos %s %s %s" % (x, y, z))
            g.send("setang %s %s 0" % tuple(sp["ang"]))
        mb = int(o.get("min_bots", 0))
        self.wait_for(lambda: (g.snap()["bots"] or 0) >= mb, 40, "bots >= %d" % mb)
        time.sleep(0.8)
        g.send("host_timescale %s" % speed)
        self.speed = speed
        self.epoch += 1
        self.seq = None
        self.event_seq = 0
        self.pending = []
        self.t0 = time.time()
        self.last = {}
        # fresh position sample
        t = time.time()
        self.wait_for(lambda: g.snap()["pos_t"] > t, 5, "getpos")
        st, meta = self.read_state()
        self.last = st
        fp = hashlib.sha1(json.dumps(o, sort_keys=True).encode()).hexdigest()[:12]
        return {"epoch": self.epoch, "tick": 0, "fingerprint": fp, "state": st,
                "info": {"built": o, "meta": meta}}

    def act(self, req):
        self.seq = req["seq"]
        return {"seq": self.seq}

    def observe(self, _):
        st, meta = self.read_state()
        self.diff_events(st)
        ev, self.pending = self.pending, []
        return {"epoch": self.epoch, "seq": self.seq, "tick": 0, "state": st, "events": ev,
                "info": meta}

    def close(self, _):
        return {"ok": True}

    def handle(self, req):
        fn = getattr(self, req.get("cmd", ""), None)
        if req.get("cmd") not in ("hello", "reset", "act", "observe", "close") or not fn:
            return {"error": "unknown cmd %r" % req.get("cmd")}
        try:
            return fn(req)
        except Exception as e:  # reported to VidyaGym as an episode error
            log("error", repr(e))
            return {"error": str(e)}


def serve(bridge, port):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0" if os.environ.get("VIDYAGYM_BRIDGE_HOST") else "127.0.0.1", port))
    srv.listen(4)
    log("bridge listening on", port)
    while True:
        c, _ = srv.accept()
        threading.Thread(target=client, args=(bridge, c), daemon=True).start()


def client(bridge, c):
    f = c.makefile("rwb")
    for line in f:
        try:
            resp = bridge.handle(json.loads(line))
        except ValueError:
            resp = {"error": "bad json"}
        f.write((json.dumps(resp) + "\n").encode())
        f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("VIDYAGYM_BRIDGE_PORT", 7777)))
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--boot-timeout", type=int, default=150)
    ap.add_argument("game_args", nargs="*")
    a = ap.parse_args()
    a.con_port = a.port + 1000
    a.gsi_port = a.port + 2000
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    game = Game(a)
    game.start()
    serve(Bridge(game), a.port)


if __name__ == "__main__":
    main()
