# CS2 aimbotz notes

## Route (hands-off choices)
- Offline `-insecure +sv_lan 1` listen server on the workshop map `aim_botz` (maps/aim_botz.vpk). No client injection, no mods.
- `launch` runs `bridge/cs2_bridge.py` (stdlib Python, host side) which starts `cs2` with `-netconport` and binds the
  VidyaGym port only after the console and GSI both answer (map loaded, player state present).
- Observe: GSI (`gamestate_integration_vidyagym.cfg` written by the launcher into game/csgo/cfg, restored by VidyaGym) for
  health/ammo/match kills; console `getpos` polled at 25 Hz for the exact view pose. Events: `kill` (GSI kills delta),
  `shot`/`damage` (the map's own OnGunFire/OnPlayerDamage console lines).
- Reset: console `map`, `host_timescale`, cvars, `setpos_exact`/`setang`, `bot_add_*`, then `setpos_player <controller entindex>`
  re-applied every 250 ms so respawned bots go back to their spots. Actions: standard keyboard + yaw/pitch, host input.

## Verified facts / traps
- `bot_add_t` fails with "Team is full" while the T team is empty and the human is CT: seat a CT helper bot first, add T bots, kick the CT helper.
- `mp_limitteams 0` also triggers "Team is full"; use 30.
- `setpos_player` takes the cs_player_controller entindex (userid + 1), not the userid. `ent_find cs_player_controller` lists them; entindex 1 is the human.
- `getpos` prints eye height 64.03 and the floor is z=0; bots parked at z=0.
- Mouse: sensitivity 1 + m_yaw 0.022 is forced by reset cvars; measured 39.3 counts/deg (yaw/pitch). yaw cmd +x => game yaw -x. The pose
  observation lags the mouse by one step; the teacher compensates.
- timing calibrate suggested 4 Hz (observe p95 41 ms, act 19 ms); step_hz=4, max_steps=240 (60 s).
- Teacher (privileged bot angles): 15 kills in ~160 steps, return ~20.8; random 30 steps ~0.02; do-nothing 0.
- Bot liveness is inferred (kill attributed to bot nearest crosshair, dead for `respawn_delay_s`); GSI has no per-bot data for a playing client.

## VidyaGym issues
(none)
