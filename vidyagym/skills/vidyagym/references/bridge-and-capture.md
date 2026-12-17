# Local Inspection, Bridge Protocol v3, Real Frame Capture & Multi-POV Reference

## 0. Local Inspection & Decompilation Cheatsheet (Scope Before Bridging)

When inspecting a locally owned install to build a clean `bridge/` and honest `tasks.py`, always dump outputs into gitignored `.game_data/` (never inside `vidyagym-<id>/`), and never bypass DRM, anti-cheat, or online services.

| Engine / Runtime | Tier | Local Inspection Tool & Target | Primary Bridge Route |
|---|---|---|---|
| **Unity (Mono)** | `decompile` | `ilspycmd -p Assembly-CSharp.dll -o .game_data/decompiled/` | BepInEx 5 + Harmony C# mod |
| **XNA / MonoGame (.NET)** | `decompile` | `ilspycmd -p <Game>.dll/.exe -o .game_data/decompiled/` | Harmony / MonoMod / SMAPI |
| **JVM / Java** | `decompile` | `cfr` or `jadx` on game `.jar` → `.game_data/decompiled/` | Fabric / Forge / JVM agent |
| **LÖVE / Lua** | `decompile` | `unzip <game.love\|exe> -d .game_data/decompiled/` | Lovely / Lua function hooks |
| **Godot** | `decompile` | `gdre_tools` / `.pck` unpacker → `.game_data/decompiled/` | Autoload script / GDExtension |
| **Unity (IL2CPP)** | `schema` | `Il2CppDumper` / `Cpp2IL` on `GameAssembly` + `global-metadata.dat` | BepInEx 6 (IL2CPP) / MelonLoader |
| **Source 2 / Source 1** | `schema` | `Source2Viewer-CLI` (`.vpk`/`.vdata`) + ConVar/netprop dumps | Dedicated server + CounterStrikeSharp / Metamod |
| **Unreal Engine** | `schema` | UE4SS `Dump CXX Headers` / UObject Inspector → `.game_data/ue4ss/` | UE4SS Lua / C++ mod |
| **Opaque Native** | `opaque` | Inspect local configs/logs/official APIs (skip decompilation) | Official API/mod hook or host input + `WindowCapture` |

**What to extract during the 2–5 min scan (log findings in `NOTES.md`):**
1. **Reset, seed & timescale lever:** exact scene/round reload call, menu/lobby auto-skip, seed hook, and the engine's game-speed lever (`Time.timeScale`, `host_timescale`, `Engine.time_scale`, `GlobalTimeDilation`) for the post-teacher speedup pass.
2. **Low-level controls & camera:** player input/aim structs (never bot-AI macro delegation) and first-person spectator switching for `N > 1`.
3. **Telemetry & events:** authoritative HP, positions, damage/kill/objective callbacks, and true win/loss conditions.
4. **Hidden traps:** AFK kickouts, automatic bot takeover of player seats, spawn/grace invulnerability timers, voluntary quit/surrender shortcuts, built-in opponent AI cheats, and **Steam Offline Mode auth tickets**:
   - **Never switch Steam out of Offline Mode or mutate `~/.local/share/Steam/config/loginusers.vdf`.** VidyaGym intentionally runs Steam offline so multiple instances and cloud sandboxes can run concurrently on one account without session collisions.
   - Some multiplayer-capable Steamworks games (e.g. Unity `Facepunch.Steamworks` / `Steamworks.NET`, Unreal `OnlineSubsystemSteam`) still call `GetAuthSessionTicket()` when starting a local singleplayer host. Offline Steam legitimately returns a `null`/empty ticket; if the game dereferences `ticket.Data` without a null check, add a targeted singleplayer-only null guard in the bridge (returning an empty `byte[]` for a non-listening local singleplayer host while preserving native identity/entitlements) rather than signing Steam online.

---

## 1. Bridge Protocol v3 (JSON-Lines Over TCP `127.0.0.1:$VIDYAGYM_BRIDGE_PORT`)

Run `vidyagym bridge spec` for the exact requests and replies. Use `protocol: 3` and
`seq` on the wire (`action_seq` is the Python name). No request IDs. Return one JSON
line per request. Increment `epoch` on reset; wait for a playable start before replying.

For lockstep claim `capabilities.lockstep`, freeze at reset, honor the **requested**
`act.ticks` (never hardcode it), present the final frame and freeze before acknowledging.
Report native `tick` and `info.sim_t` on reset and observe. Check with
`vidyagym bridge check <id> --steps 10 --json`. An idle observe must not advance time.

---

## 2. Real Frame Capture (`vidyagym-capture`)

VidyaGym captures and scales RGB; do not send pixels over the bridge. Keep the window
near the target resolution while preserving readable HUD detail. Check `capture_backend`
and `observe_p99_ms` in the bridge report before investigating capture performance.

---

## 3. Capturing N Distinct First-Person POVs (e.g., 10 POVs in CS2 5v5)

Because each env step advances a discrete window (`lockstep` or held tick), you do **not** need 10 GPU game processes:
1. Run the simulation with all `N` agents controlled through the bridge (e.g., dedicated server + CounterStrikeSharp + BotController controlling all 10 bots).
2. Connect **one** real rendered graphical client as a first-person spectator (`spec_mode 4` / in-eye observer).
3. At the end of each step (while the server tick is paused/held):
   - Loop over `capture_agents` (default: all `N` agents; configurable via `options={"capture_agents": ("ct_0",)}` for high-FPS single-POV world-model collection).
   - Switch spectator observer target to `aid` (first-person in-eye mode).
   - Wait until the renderer presents the switched POV (verify via GSI/HUD target or frame digest change, typically 1–2 frames).
   - Grab `(H, W, 3) uint8` RGB via `WindowCapture` and store in `obs[aid]["pixels"]`.
4. Verify live that for all alive agents at the same tick, `obs[a]["pixels"]` and `obs[b]["pixels"]` have distinct hashes and non-zero mean L1 difference (`vidyagym forensics` checks this automatically in `multi_pov.all_povs_distinct`).

---

## 4. Throughput Profiling & Pushing Stage-2 Timescale Toward `10×–20×+`

- **Implement `timescale: true` in the initial bridge (Stage 2)** and push real wall-clock throughput as high as `1× ↔ S×` parity holds (**target `>= 10×`, stretch `20×+`**; never hard-cap `options["speed"]` at `8.0` — accept up to `32.0` and let measured parity & hardware plateau decide):
  - **Lever 1 — Single-frame tick batching (avoid multi-frame step overhead):**
    - **Unity:** follow the [lockstep playbook](engines/unity.md). Check how `Time.timeScale` affects the game's actual ticks and input handling before changing clock or rendering settings.
    - **Source 2 / Source 1:** `host_timescale <speed>`, `fps_max 0`, `engine_no_focus_sleep 0`.
    - **Godot / Unreal:** `Engine.time_scale = speed` + `Engine.max_physics_steps_per_frame = max(8, ceil(speed * 8))` + VSync off / `GlobalTimeDilation = speed` + `t.MaxFPS 0`.
  - **Lever 2 — Render once per decision (skip wasted intermediate frames):**
    - Test skipping intermediate renders only when gameplay and camera updates remain correct. Verify that each final frame matches the completed action and preserves the native HUD and visual quality.
  - **Lever 3 — Keep capture fast (`WindowCapture`):**
    - `vidyagym-capture` uses Tier-0 `/dev/shm` WSI direct readback on Modal (`~0.1–0.3 ms`), Tier-1 persistent X11 MIT-SHM on Linux/Proton (`~0.5–1.5 ms`), and cached native handles on macOS/Windows. Size the game window close to target training resolution (e.g. `512×288` or `640×360` with readable HUD) to cut GPU rasterization cost too.
  - **Lever 4 — Horizontal scaling (`parallel=N`):**
    - When a single process hits a CPU physics ceiling (e.g. `8×–10×`), clean per-instance port/prefix isolation lets `parallel=2..4` on one GPU multiply throughput to `20×–32×` game-hours per GPU-hour.
  - Report authoritative game simulation time `sim_t` (e.g. `Time.time` / `Time.fixedTime`) and advancing `tick` in `observe` replies so `timing.timescale` verifies strict two-sided `1× ↔ S×` parity.
  - Always restore `speed = 1.0` cleanly on `reset(..., options={"speed": 1.0})`.
- **Profile early** right after the bridge works and log in `NOTES.md`:
  - `reset_ms` (target: `< 2,000 ms`, ideally `< 500 ms`)
  - per-step breakdown: `t_physics_ms`, `t_render_ms`, `t_capture_ms`
  - `step_hz` at `1×`, `parity_max_speed`, `max_verified_speed`, effective wall speedup, and `game_hours_per_wall_hour`.
