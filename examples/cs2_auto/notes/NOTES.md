
## CS2 aim build
- Route: Python bridge helper (`vidyagym-cs2/bridge/cs2_bridge.py`) launches cs2 `-insecure -condebug -netconport`;
  console (netcon) for commands + `getpos`; GSI (cfg written at launch, restored by VidyaGym) for health/kills/damage;
  bot count parsed from `console.log` (`status` body only appears there, not on netcon).
- Map: workshop 3070244462 via `map_workshop 3070244462 aim_botz` (NOT `host_workshop_map`, which left an empty spawngroup).
  Map sets sv_cheats/bot_quota itself; player spawns at (0,0,64) facing the far-ledge bots.
- Timing: calibrate suggests step_hz 4 (capture-bound); manifest + task aligned to 4 Hz.
- Gates: bridge check BRIDGE OK, calibrate --write OK, 30-step random run OK, start frame checked.
- Limitation: bots are on the far ledge (~35 m), not repositionable via console; bot_dont_shoot/bot_stop are best-effort.

- Repair: reset weapon switch timed out on cold boot; now retries sv_cheats 1 + give/use up to 4x. bridge check BRIDGE OK.
