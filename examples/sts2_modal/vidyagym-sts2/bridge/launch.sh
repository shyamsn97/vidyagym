#!/usr/bin/env bash
# Launch wrapper: (1) grant the in-game "mods enabled" consent in the (snapshot-restored) settings
# file, (2) make audio init fail fast on headless hosts (FMOD blocks forever on a missing Pulse server),
# (3) exec the game. Usage: launch.sh <game_dir> [game args]
set -euo pipefail
GAME_DIR="$1"; shift
DATA="${XDG_DATA_HOME:-$HOME/.local/share}/SlayTheSpire2"
python3 - "$DATA" "$HOME/.local/share/Steam/userdata" <<'PY'
import glob, json, os, sys
data, userdata = sys.argv[1:3]
dirs = glob.glob(os.path.join(data, "steam", "*"))
if not dirs:
    dirs = [os.path.join(data, "steam", u) for u in (os.listdir(userdata) if os.path.isdir(userdata) else [])]
dirs += [os.path.join(data, "default", "1")]
for d in dirs:
    p = os.path.join(d, "settings.save")
    cfg = {}
    if os.path.exists(p):
        try: cfg = json.load(open(p))
        except Exception: cfg = {}
    ms = cfg.get("mod_settings") or {}
    ms["mods_enabled"] = True
    cfg["mod_settings"] = ms
    cfg.setdefault("schema_version", 8)
    os.makedirs(d, exist_ok=True)
    json.dump(cfg, open(p, "w"), indent=2)
PY
unset LD_LIBRARY_PATH LD_PRELOAD
export PULSE_SERVER=unix:/nonexistent
exec "$GAME_DIR/SlayTheSpire2" "$@"
