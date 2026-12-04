# CS2 aim_botz notes

## Route
- Native Linux CS2, `-insecure` local listen server, `+map aim_botz` (stock addon map shipped in the install).
- Host-side Python bridge (`bridge/cs2_bridge.py`) is the launch command: it starts CS2 with `-netconport`,
  talks to Source 2's built-in loopback console, and binds the VidyaGym port only after `status` shows
  Server Running + Client Connected and `getpos` answers (getpos returns zeros while loading).
- reset: `setpos`/`setang` for the player, `setpos_player <slot>` for bots, cvars from the task, `host_timescale`.
- observe: `getpos` (eye pos + angles); kills from the map's stock stats script console lines `OnPlayerKill`
  (stock `b_abc_stats`), attributed to the target nearest the crosshair; bots re-placed at fresh random spots.
- Slot map (verified by screenshot): slot 1 = human player (moving it teleports the player!), bots = slots 2..11.
- Layout (verified by screenshot): a low board panel ~250-300 units ahead of map origin obstructs legs; start at
  x=450 facing +x, bots 250-550 units ahead within +-30 deg: open floor, full bodies visible.
- Timing: capture dominates; `timing calibrate` suggested step_hz 4 (set in vidyagym.yaml).

## Smoke results (warm instance)
- teacher: 10-11 kills/episode; do-nothing: 0; random: 0-6 (noisy; random holds fire while sweeping).

## Caveats
- Kill identity is aim-nearest heuristic (console exposes no victim slot); a mis-attribution only moves a different
  bot, never changes kill counts.
- Netcon `status` output is mostly empty here, so bot health/slot telemetry is not read back; positions in
  `info["privileged"]` are the placed targets (bots are frozen with bot_stop).

## Found in the install (NOT mine, NOT used)
- `game/csgo_addons/aim_botz/scripts/vscripts/b_sky_changer.vjs_c` (mtime Dec 4 05:58, before this session) has been
  replaced with a "VidyaGym CS2 in-engine bridge" script that spams `VGS {json}` lines on the console. I did not
  write, use, edit or remove it (the package must not depend on or alter the install). Its console spam is filtered
  in the bridge. Someone should check where it came from; the package works without it.

## VidyaGym issues
- None blocking. `vidyagym host logs cs2` needs the `<id>-<port>` instance name.
