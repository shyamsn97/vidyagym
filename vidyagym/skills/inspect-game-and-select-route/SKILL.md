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
- how the game is normally launched, and whether a development launch exists;
- anti-cheat, online-only, or DRM constraints.

Start with `vidyagym platform --json` (host OS, architecture, launchers) and
`vidyagym platform --game <id> --json` (platform of the game's executables, read from file headers,
plus engine hints such as Unity, Unreal, or Godot). Use `--subpath` to scan one folder of the
install. Do not infer the platform from folder names.

In the sandbox, look at the host install through `vidyagym host game-dirs <id>` and
`vidyagym host ls <id> <path>`; scaffold first so the package is declared. Use web research for
current loader versions and APIs. VidyaGym ships engine notes and field reports:
`vidyagym skills path --vendor` (start with `skills/mod-any-game/references/engines/`). Treat
them as leads, not proof.

## Rank routes

Prefer, in order:

1. official API, scripting, or source access;
2. a maintained community mod loader;
3. an emulator's scripting/memory API;
4. a native offline hook;
5. pixels plus synthetic input (last resort; declare `realtime`).

Choose the least invasive route that can implement the protocol: a TCP server in the game
process, a per-step action hook, a framebuffer readback for `pixels`, and a way to construct the
start state for `reset`.

## Output

Write to `.vidyagym/NOTES.md`: the chosen route and exact versions, how the bridge will advance
time (exact ticks, pause and poll, or realtime), how reset will work, how pixels are captured, the
launch command, and known risks. Then continue; this is not a stopping point.

Stop with `unsupported` only if there is no offline route the user is allowed to modify.
