
## CS2 aim_botz build notes
- Route: offline `-insecure` listen server on the user's Linux install (native-steam), map `aim_botz` (workshop addon already
  present in game/csgo_addons). No injection, no game files changed. A Python helper (`bridge/cs2_bridge.py`) is the launch
  command: it spawns cs2 with `-netconport`, drives the built-in console (`getpos`, `setpos`, `ent_setpos`, `ent_find player`,
  cvars), reads kills from the server log stream (`logaddress_add_http` -> local HTTP listener), and serves bridge protocol v3.
  The bridge TCP port is bound only after the map is playable.
- Not available: `script` command, GSI cfg (would touch install), entity positions from console. Bots are therefore placed by
  the bridge (`ent_setpos <pawn index>`) on slots sent by `tasks.py`, so their positions are known (privileged telemetry).
- Traps found: (1) `getpos` lags server moves by a few frames -> poll when identifying the player pawn; never treat an
  unidentified pawn as a bot. (2) Dead bot pawns linger in `ent_find player`; never re-place a pawn index already placed
  unless the slot stays empty >3 s. (3) `sv_infinite_ammo 2` still needs reloads; use 1. (4) `mp_warmup_end` respawns the
  player and overwrites setpos; apply the player pose last and verify. (5) cl_showents (1000+ lines) starves the console;
  use `ent_find player` and only while a slot is empty.
- Controls: yaw action + = turn right (bearing decreases); pitch + = look down. Observation lags the camera by one decision.
  `input.mouse_counts_per_deg: 39.2` gives a 1:1 degrees gain (measured 10 deg cmd -> 10.0 deg).
- Timing: `timing calibrate` suggests step_hz 4 (act p95 ~20 ms, observe p95 ~41 ms, capture dominates). Episode = 240 steps = 60 s.
- Results (live, seed 1): teacher return 19.67 (19 kills / 240 steps) vs random 0.007; `bridge check` BRIDGE OK; start frame
  shows 5 bots in open concrete ground, no walls/ledges between.
- Active controls limited to mouse_left, yaw, pitch (movement not needed; keeps spawn pose fixed).
## VidyaGym issues
- none blocking. `timing calibrate --write` writes a host override that wins over the manifest step_hz (re-calibrating after
  editing the manifest still reports 4).
