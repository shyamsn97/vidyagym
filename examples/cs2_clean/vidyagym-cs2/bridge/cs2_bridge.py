#!/usr/bin/env python3
"""VidyaGym bridge for Counter-Strike 2 (helper process, stdlib only).

Starts CS2 on a local `-insecure` listen server (no injection, no VAC-secured servers), drives it
through the built-in `-netconport` developer console, and reads state through official Game State
Integration (GSI) posts. Frames and OS input are owned by VidyaGym (`input.mode: host`); `act`
only acknowledges `seq`. No task constants live here: everything arrives via `reset` options.
"""
import argparse, json, os, re, socket, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GSI_PORT = 31337
LOCK = threading.RLock()
G = {"gsi": None, "gsi_t": 0.0, "events": [], "ev_seq": 0, "prev": None, "console_log": [], "t0": time.time()}
CON = {"sock": None}
CLEAN = {"LD_PRELOAD"}


def now():
    return time.time()


def log(*a):
    print("[cs2-bridge]", *a, file=sys.stderr, flush=True)


# ---------------- GSI ----------------
def vec(s):
    try:
        return [float(v) for v in str(s).split(",")]
    except Exception:
        return [0.0, 0.0, 0.0]


def add_event(kind, payload=None, t=None):
    with LOCK:
        G["ev_seq"] += 1
        G["events"].append({"seq": G["ev_seq"], "kind": kind, "t": t or now(), "payload": payload or {}})


def on_gsi(d):
    with LOCK:
        prev = G["gsi"]
        G["gsi"], G["gsi_t"] = d, now()
        p = d.get("player") or {}
        if prev is not None and (prev.get("player") or {}).get("steamid") == p.get("steamid"):
            pp = prev["player"]
            ms, pms = p.get("match_stats") or {}, pp.get("match_stats") or {}
            st, pst = p.get("state") or {}, pp.get("state") or {}
            dk = int(ms.get("kills", 0)) - int(pms.get("kills", 0))
            if dk > 0:
                for _ in range(dk):
                    add_event("kill", {"headshot_kills": int(st.get("round_killhs", 0))})
            hs = int(st.get("round_killhs", 0)) - int(pst.get("round_killhs", 0))
            if hs > 0:
                add_event("headshot", {})
            dd = int(ms.get("deaths", 0)) - int(pms.get("deaths", 0))
            if dd > 0:
                add_event("death", {})
            dh = int(pst.get("health", 100)) - int(st.get("health", 100))
            if dh > 0:
                add_event("damage_taken", {"amount": dh})
            w, pw = active_weapon(p), active_weapon(pp)
            if w and pw and w.get("name") == pw.get("name") and int(w.get("ammo_clip", 0)) < int(pw.get("ammo_clip", 0)):
                add_event("shot", {})


def active_weapon(p):
    for w in (p.get("weapons") or {}).values():
        if w.get("state") in ("active", "reloading"):
            return w
    return None


class GSIHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            on_gsi(json.loads(self.rfile.read(n) or b"{}"))
        except Exception as e:  # keep serving
            log("gsi error", e)
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):
        pass


# ---------------- console (-netconport) ----------------
POS = {"x": 0.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "t": 0.0}
GETPOS = re.compile(r"setpos\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+);\s*setang\s+(-?[\d.]+)\s+(-?[\d.]+)")



def con_connect(port, timeout):
    end = now() + timeout
    while now() < end:
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=2)
            s.settimeout(None)
            CON["sock"] = s
            threading.Thread(target=con_reader, args=(s,), daemon=True).start()
            return True
        except OSError:
            time.sleep(1.0)
    return False


def con_reader(s):
    buf = b""
    while True:
        try:
            b = s.recv(65536)
        except OSError:
            return
        if not b:
            return
        buf += b
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            txt = line.decode("utf-8", "replace")
            m = GETPOS.search(txt)
            if m:
                POS.update(x=float(m[1]), y=float(m[2]), z=float(m[3]), pitch=float(m[4]), yaw=float(m[5]), t=now())
                continue
            with LOCK:
                G["console_log"].append(txt)
                del G["console_log"][:-400]


def pos_poller():
    """Poll the player's pose with the console `getpos` (GSI omits it for the local player)."""
    seen = 0
    while True:
        try:
            if CON["sock"] is not None and G["gsi"] is not None:
                con("getpos")
            time.sleep(0.04)
        except Exception:
            time.sleep(0.5)


def con(cmd):
    s = CON["sock"]
    if s is None:
        raise RuntimeError("console not connected")
    s.sendall((cmd.strip() + "\n").encode())


# ---------------- state ----------------
def snapshot_state():
    with LOCK:
        d = G["gsi"] or {}
        p = d.get("player") or {}
        st, ms = p.get("state") or {}, p.get("match_stats") or {}
        w = active_weapon(p) or {}
        pos, fwd = vec(p.get("position", "0,0,0")), vec(p.get("forward", "1,0,0"))
        import math
        pos = [POS["x"], POS["y"], POS["z"]]
        yaw, pitch = POS["yaw"], POS["pitch"]
        return {
            "x": pos[0], "y": pos[1], "z": pos[2], "yaw": yaw, "pitch": pitch,
            "health": float(st.get("health", 0)), "armor": float(st.get("armor", 0)),
            "kills": int(ms.get("kills", 0)), "deaths": int(ms.get("deaths", 0)),
            "headshots": int(st.get("round_killhs", 0)),
            "ammo_clip": int(w.get("ammo_clip", 0)), "ammo_reserve": int(w.get("ammo_reserve", 0)),
            "has_weapon": int(bool(w)),
            "alive": int(float(st.get("health", 0)) > 0),
            "map_loaded": int(bool((d.get("map") or {}).get("name", ""))),
            "playing": int(p.get("activity") == "playing"),
            "bots": int(G.get("bots_ct", 0)),

        }


class Bridge:
    def __init__(self, args):
        self.args = args
        self.epoch = 0
        self.seq = None
        self.speed_applied = 1.0
        self.built = {}

    # --- commands ---
    def hello(self, req):
        return {"protocol": 3, "game": "cs2", "game_version": "linux-native", "bridge_version": "0.1.0",
                "capabilities": {"reset": "console-construct", "events_lossless": True,
                                 "deterministic": False, "ready": False, "frame_times": False,
                                 "timescale": True}}

    def wait_gsi_playing(self, timeout, map_name=None, min_t=0.0):
        end = now() + timeout
        while now() < end:
            with LOCK:
                d, t = G["gsi"] or {}, G["gsi_t"]
            p = d.get("player") or {}
            m = (d.get("map") or {}).get("name", "")
            if t > min_t and p.get("activity") == "playing" and float((p.get("state") or {}).get("health", 0)) > 0 \
                    and (map_name is None or m.endswith(map_name)):
                return True
            time.sleep(0.2)
        return False

    def reset(self, req):
        o = dict(req.get("options") or {})
        known = {"map", "cvars", "commands", "num_bots", "bot_difficulty", "bots_stationary", "bot_team",
                 "respawn_bots", "weapon", "player_pos", "player_angles", "episode_seconds", "speed"}
        unknown = set(o) - known
        if unknown:
            return {"error": f"unknown reset options: {sorted(unknown)}"}
        speed = float(o.get("speed", 1.0))
        mapname = o["map"]
        t_req = now()
        with LOCK:
            G["events"].clear(); G["prev"] = None
            cur = (G["gsi"] or {}).get("map", {}).get("name", "")
            playing = ((G["gsi"] or {}).get("player") or {}).get("activity") == "playing" and now() - G["gsi_t"] < 3
        con("host_timescale 1")
        if not (playing and cur.endswith(mapname)):
            con("sv_cheats 1")
            con(f"map {mapname}")
            time.sleep(3)
            if not self.wait_gsi_playing(self.args.map_timeout, mapname, t_req):
                return {"error": f"map {mapname} did not become playable"}
        cvars = {"sv_cheats": 1, "mp_warmup_end": "", "mp_freezetime": 0, "mp_buytime": 0,
                 "mp_roundtime": 60, "mp_round_restart_delay": 0, "mp_ignore_round_win_conditions": 1,
                 "mp_respawn_on_death_t": 1 if o.get("respawn_bots", True) else 0,
                 "mp_respawn_on_death_ct": 1 if o.get("respawn_bots", True) else 0,
                 "mp_respawn_immunity_time": 0, "mp_autokick": 0, "bot_quota_mode": "normal",
                 "mp_maxmoney": 0, "mp_startmoney": 0, "sv_infinite_ammo": 2, "mp_t_default_primary": "",
                 "ammo_grenade_limit_total": 0}
        rt = o.get("episode_seconds")
        if rt:
            cvars["mp_roundtime"] = max(1, int(rt // 60) + 1)
        cvars.update(o.get("cvars") or {})
        for k, v in cvars.items():
            con(f"{k} {v}".strip())
        # bots
        n = int(o.get("num_bots", 0))
        team = o.get("bot_team", "t")
        con("bot_kick all")
        con(f"bot_difficulty {int(o.get('bot_difficulty', 0))}")
        con(f"bot_stop {1 if o.get('bots_stationary', True) else 0}")
        con(f"bot_quota {n}")
        for _ in range(n):
            con(f"bot_add_{team}")
        for c in o.get("commands") or []:
            con(c)
        con("mp_restartgame 1")
        time.sleep(1.5)
        # loadout
        wpn = o.get("weapon")
        with LOCK:
            cur_w = (active_weapon((G["gsi"] or {}).get("player") or {}) or {}).get("name")
        if wpn and cur_w != wpn:
            con("give " + wpn)
            con("use " + wpn)
        pos, ang = o.get("player_pos"), o.get("player_angles")
        if pos:
            con("setpos %f %f %f" % tuple(pos))
        if ang:
            con("setang %f %f 0" % (ang[0], ang[1]))
        con(f"host_timescale {speed}")
        self.speed_applied = speed
        if not self.wait_gsi_playing(30, mapname, t_req):
            return {"error": "player not playable after reset"}
        time.sleep(2.0)  # weapon draw animation / bots settling
        t_pose = now()
        end = now() + 5
        while POS["t"] < t_pose and now() < end:
            time.sleep(0.05)
        with LOCK:
            G["console_log"].clear()
        con("bot_quota")
        time.sleep(0.4)
        with LOCK:
            txt = " ".join(G["console_log"])
        m = re.search(r"bot_quota\s*=?\s*[\"']?(\d+)", txt)
        G["bots_ct"] = int(m[1]) if m else 0
        with LOCK:
            G["events"].clear()
        self.epoch += 1
        self.seq = None
        self.built = {k: o[k] for k in o if k != "speed"}
        self.built["speed"] = speed
        st = snapshot_state()
        fp = "%s:%s:%s" % (mapname, n, json.dumps(pos))
        return {"epoch": self.epoch, "tick": 0, "fingerprint": fp, "state": st, "info": {"built": self.built}}

    def act(self, req):
        self.seq = req.get("seq")
        return {"seq": self.seq}

    def observe(self, req):
        t = now()
        with LOCK:
            evs = [{"seq": e["seq"], "kind": e["kind"], "age_ms": max(0.0, (t - e["t"]) * 1000), "payload": e["payload"]}
                   for e in G["events"]]
            G["events"].clear()
        return {"epoch": self.epoch, "seq": self.seq, "tick": int((t - G["t0"]) * 64), "state": snapshot_state(),
                "events": evs, "info": {}}

    def close(self, req):
        return {"ok": True}

    def handle(self, line):
        try:
            req = json.loads(line)
            fn = getattr(self, req.get("cmd", ""), None)
            if req.get("cmd") == "debug_console":
                con(req["line"]); time.sleep(0.5)
                with LOCK:
                    return {"log": G["console_log"][-int(req.get("n",30)):]}
            if fn is None or req.get("cmd") not in ("hello", "reset", "act", "observe", "close"):
                return {"error": "unknown cmd"}
            return fn(req)
        except Exception as e:
            log("handler error", repr(e))
            return {"error": repr(e)}


def serve(bridge, port):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(4)
    log("bridge listening", port)
    while True:
        c, _ = srv.accept()
        threading.Thread(target=client, args=(bridge, c), daemon=True).start()


def client(bridge, c):
    f = c.makefile("rwb")
    try:
        for line in f:
            f.write((json.dumps(bridge.handle(line)) + "\n").encode())
            f.flush()
    except OSError:
        pass
    finally:
        c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--con-port", type=int, default=2121)
    ap.add_argument("--map-timeout", type=int, default=90)
    args = ap.parse_args()
    port = int(os.environ.get("VIDYAGYM_BRIDGE_PORT", args.port))
    gsi = ThreadingHTTPServer(("127.0.0.1", GSI_PORT), GSIHandler)
    threading.Thread(target=gsi.serve_forever, daemon=True).start()
    exe = os.path.join(os.path.expanduser(args.game_dir), "game/bin/linuxsteamrt64/cs2")
    env = dict(os.environ)
    libs = [os.path.join(os.path.dirname(exe)), os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(exe))), "csgo/bin/linuxsteamrt64")]
    env["LD_LIBRARY_PATH"] = ":".join(libs + [env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else libs)
    cmd = [exe, "-insecure", "-novid", "-windowed", "-w", str(args.width), "-h", str(args.height),
           "-netconport", str(args.con_port), "-nojoy", "-console", "+sv_lan 1"]
    cmd = [exe, "-insecure", "-novid", "-windowed", "-w", str(args.width), "-h", str(args.height),
           "-netconport", str(args.con_port), "-nojoy", "+sv_lan", "1"]
    log("starting", cmd)
    proc = subprocess.Popen(cmd, env=env, cwd=os.path.dirname(exe))
    if not con_connect(args.con_port, 150):
        log("console never came up")
        proc.terminate()
        sys.exit(2)
    threading.Thread(target=pos_poller, daemon=True).start()
    time.sleep(5)  # let the menu finish loading
    con("echo vidyagym-bridge-online")
    serve(Bridge(args), port)


if __name__ == "__main__":
    main()
