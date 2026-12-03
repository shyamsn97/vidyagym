---
name: vidyagym-inspect-game-and-select-route
description: Inspect an owned game installation and choose the least invasive integration route that can carry the VidyaGym bridge protocol. Use at the start of a new game integration, before writing bridge code.
---

# Inspect a game and select a route

## Inventory (read only)

Find out, with evidence:

- the game binary's platform (this is the manifest `platform`), version, and install location;
- engine/runtime (Unity, Unreal, Godot, JVM, .NET/XNA, Source, native, emulator, ...);
- existing mod loaders, scripting, console, replay, or debug surfaces, and which versions are
  current and maintained for this game version;
- what must be switched on before a mod loads (a "load mods?" consent, an enable-mods setting,
  a mod list file) and where that is stored; set it for VidyaGym's launches only
  (`vidyagym-build-learning-environment`, Rules);
- how the game is normally launched, and whether a development launch exists;
- anti-cheat, online-only, or DRM constraints.

Start with `vidyagym games scan "<Game>"` (`--json` for everything, or `vidyagym games search
"<Game>"` when checking multiple installs/profiles): install path, store and app id, the
platform of the executables read from file headers and the executable to launch, engine and
version, anti-cheat, installed mod loaders and folders, settings folders, the launch methods
that work on this host, and ranked modding routes with the playbook to read. It runs on the
host, also from the sandbox. `vidyagym platform --json` adds the host OS, architecture and
launchers. Do not infer the platform from folder names; `vidyagym platform --game <id> --subpath
<dir>` scans one folder of the install.

## Starting the game

Never run the game's binary, Steam, `wine`, or a Wine prefix yourself, and never kill game
processes by hand. `vidyagym host methods <id>` lists the launch methods for this game on this
host, whether each works and why not, and the recommended one:

- `native-steam`, `proton-steam`: VidyaGym runs `launch` itself with the right
  Steam client running and `SteamAppId` set, so the game finds Steam as if Steam had started it.
  Logs, stop and the settings snapshot all work. The default for Steam games.
- `native`, `proton`: run `launch` without Steam (games that don't need it).
- `steam`: the Steam client starts the game and VidyaGym adopts its process. No extra environment
  and no game log. Use it only when the game refuses every other way.

`vidyagym host launch <id> [--via <method>] [-- <game args>]` starts the game and leaves it
running; `vidyagym host status`, `host logs <instance> --lines 40` and `host stop --all` (or
`host stop <instance>`) follow it.
Run one brief **live windowed launch + capture smoke test** (max 60–90s total) during exploration
so launch flags and window capture are verified before moving on to writing the full bridge. Extra
game arguments (rendering driver, skip intro, dev flags) go after `--` while you experiment; move
the ones you keep into `launch`. Never write multi-minute `sleep` loops (>30s in one command), and
never `grep -v` away `dlopen`/`error`/`failed` or truncate log lines with `cut` when inspecting a
launch failure — always read the last 40 lines verbatim so you distinguish fatal symbol/library
errors from non-fatal `dlopen` warnings (such as `librenderdoc.so` or `libavcodec.so.58`, for which
you must NOT download system `.deb`/apt packages). If log lines stop growing for 20–30s and CPU is
`<5%` with a blank window, treat the launch as hung immediately and stop it with
`vidyagym host stop --all`. If the recommended method fails, read the log and make at most one
materially different launch attempt (a different method or command), then record the one that
works in `launch_via`. Never repeat an identical failed launch.
`STOP_FAILED` and `REBOOT_REQUIRED` permit no retry in this build run; stop and report the
required repair or reboot. Windows games
require a Windows host or a Linux host with Proton; macOS hosts do not support them.

Launches run on the user's real profile: VidyaGym snapshots the install, Steam userdata and
`settings_dirs` before each launch and restores them after. Make sure every folder the game
writes settings or saves to is in `settings_dirs` before the first launch, and don't point
`HOME` or the game's data folder somewhere else to dodge this.

In the sandbox, look further into the host install with `vidyagym host ls <id> <path>`;
scaffold first so the package is declared. Use web research for current loader versions and
APIs. VidyaGym ships engine notes and field reports: `vidyagym skills path --vendor` (start
with `skills/mod-any-game/references/engines/`). Treat them as leads, not proof.

## Rank routes

Prefer, in order:

1. official API, scripting, or source access;
2. a maintained community mod loader (BepInEx/MelonLoader, Fabric/NeoForge, Lovely/SMODS,
   Source/Metamod/VScript, UE4SS, Godot/GDScript, etc.);
3. an emulator's scripting/memory API;
4. a native offline hook;
5. pixels plus synthetic input / console-log sidecars (last resort only; declare `realtime`).

Choose the cleanest **reusable, multi-task in-engine route** for **`reset` (world setup) and
`observe` (ground-truth `state` + `events`)**: a TCP server in or beside the game process that can
construct the start state from `reset_options` and read canonical state/events. Avoid brittle
one-off log-scraping or console-typing sidecars whenever a real in-engine hook, native console, or
telemetry API is viable.

- **Frames are never part of the route:** VidyaGym captures the game window on the host.
- **Standard keyboard + `yaw`/`pitch` input is built into VidyaGym (`input.mode: host`):** for
  real-time/3D/action games, you do **not** need an in-engine input hook or custom `xdotool`
  sidecar just to move, shoot, or turn the camera — VidyaGym's host input driver injects real OS
  keyboard + relative mouse deltas automatically. Only route `act` through the bridge
  (`input.mode: bridge`) for turn-based/card/UI games (`legal_actions`) or headless/lockstep sims.

### Tiered reverse engineering & training speed check

- Follow the matching `universal-modder` engine playbook under
  `$(vidyagym skills path --vendor)/skills/mod-any-game/references/engines/` and
  `skills/mod-any-game/references/reverse-engineering.md`.
- Start cheap and escalate only when needed:
  1. Engine metadata, scripts, symbols, and exported classes (`ilspycmd`, `Cpp2IL`, `vineflower`,
     `nm`/`readelf`/`strings`).
  2. Targeted decompilation of gameplay, input, state, and reset classes.
  3. Native disassembly / binary analysis only if managed/script surfaces are insufficient.
- Check whether the engine exposes a clean **opt-in training speed mechanism** (`Time.timeScale`,
  skip animations, server tickrate/host_timescale, or headless lockstep) so future RL training can
  opt into 50x+ throughput while keeping default `1x` real-time evaluation faithful.

## Output

Write to `notes/explore.md`: the chosen route and exact versions, whether the game is real-time
(`until: period`, and a `step_hz` it can sustain) or turn-based (`until: ready`, and how the
bridge tells the game accepts input), how reset will work, the launch command, and known risks, plus the next-ranked route to fall back on. Then continue
with the chosen route; this is not a stopping point. Only with `$VIDYAGYM_INTERACTIVE` set do
you present the route and wait for a go-ahead.

Stop with `unsupported` only if there is no offline route the user is allowed to modify.
