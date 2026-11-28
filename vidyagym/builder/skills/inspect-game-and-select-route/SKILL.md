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
running; `vidyagym host status`, `host logs <instance>` and `host stop <instance>` follow it.
Extra game arguments (rendering driver, skip intro, dev flags) go after `--` while you
experiment; move the ones you keep into `launch`. If the recommended method fails, read the
log and make at most one materially different launch attempt (a different method or command),
then record the one that works in `launch_via`. Never repeat an identical failed launch.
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
2. a maintained community mod loader;
3. an emulator's scripting/memory API;
4. a native offline hook;
5. pixels plus synthetic input (last resort; declare `realtime`).

Choose the least invasive route that can implement the protocol: a TCP server in the game
process, a per-step action hook, a way to read `state`, and a way to construct the start state
for `reset`. Frames are never part of the route: VidyaGym captures the game window.

## Output

Write to `.vidyagym/NOTES.md`: the chosen route and exact versions, whether the game is real-time
(`until: period`, and a `step_hz` it can sustain) or turn-based (`until: ready`, and how the
bridge tells the game accepts input), how reset will work, the launch command, and known risks, plus the next-ranked route to fall back on. Then continue
with the chosen route; this is not a stopping point. Only with `$VIDYAGYM_INTERACTIVE` set do
you present the route and wait for a go-ahead.

Stop with `unsupported` only if there is no offline route the user is allowed to modify.
