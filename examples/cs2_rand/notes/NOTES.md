# CS2 aim_botz aim-training notes

## Route (hands-off decisions)
- Local `-insecure` listen server, map `aim_botz` (shipped as game/csgo/maps/aim_botz.vpk; the workshop
  `+host_workshop_map` route does NOT load offline, `+map aim_botz` does). No anti-cheat touched, offline only.
- In-engine bridge = CS2 VScript (JS, `cs_script/point_script`). The aim_botz addon already ships VScript
  point_script entities; `vidyagym install` replaces the unrelated `b_sky_changer.vjs_c` with a container
  (`bridge/pack_vjs.py`: header + one DATA block of JS text) holding `bridge/vscripts/cs2_bridge.js`.
  Restored by VidyaGym after the run.
- Console channel: `-netconport 2121` is a PLAIN-TEXT console (not VConsole framing). Output of
  `Console.Log` appears on it; commands are limited to ~250 chars -> big payloads sent as `vg chunk k n cmd piece`.
  Only ONE client should connect (launcher.py holds it): never probe it by hand while the game runs.
- Host side `bridge/launcher.py` starts cs2, listens on the bridge port only after the script reports a live player.
- Actions: STANDARD_ACTION_SPACE, input.mode host, active_controls w a s d mouse_left yaw pitch,
  `mouse_counts_per_deg: 45.45` (sensitivity 1, m_yaw 0.022 forced by reset cvars) — measured +10deg cmd -> ~9.6deg.
- Reset: tasks.py sends `rules.cvars`, `player` (pos/yaw/loadout), `bots` (count + sector region);
  the script samples bot spots (seeded RNG) with TraceLine LOS + ground checks; every (re)spawn re-samples
  via `OnPlayerReset`; think loop pins bots to their spot. Positions are exact ground truth in `info["privileged"]`.

## Measurements / traps
- Window 1280x720 -> calibrated step_hz 2; 640x360 -> step_hz 5 (used). Observation lags a mouse command by one step.
- A HELD mouse_left stops producing shots; pulse it (teacher fires on alternate steps).
- Region 180..520u / +-50deg around the spawn facing -x (yaw 180); the arena is small so samples cluster 190..320u.
- Without explicit loadout the player sometimes holds an AWP -> loadout is a reset option (AK-47 + knife).
- Teacher: 14 kills/30s on seed 1; random ~0.1 return; noop exactly 0.

## VidyaGym issues
- none

- Reset: map config can spawn extra bots (saw 10 vs quota 5); launcher now kicks and refills with bot_add_t/ct to exactly `count`.
