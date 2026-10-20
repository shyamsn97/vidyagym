---
name: vidyagym-inspect-game-and-select-route
description: Inspect an owned game installation and select the safest integration route that can satisfy a VidyaGym task. Use at the beginning of every new game integration, before writing adapter or mod code.
---

# Inspect a game and select a route

## Inventory first

Read only. Record:

- platform, store/title ID, game version, executable and critical hashes;
- engine/runtime, architecture, renderer, input backend;
- installed loaders and mod directories;
- anti-cheat, launcher, online-only, and ownership constraints;
- saves/config/logs and an isolated lab-profile strategy;
- existing pause/tick, scripting, reflection, replay, emulator, or source surfaces.

Use VidyaGym's vendored scanner as a starting point, not as proof. Research current official docs and
maintained community projects, recording commit/tag, license, supported game version, and required files.

## Rank routes

Prefer, in order:

1. official game API, editor, scripting, or source integration;
2. maintained community mod loader;
3. emulator frame/memory API;
4. source port, recompilation, or clean reimplementation anchored to the original;
5. native offline hook;
6. pixels plus physical input.

Score semantic access, action fidelity, clock control, reset quality, determinism, throughput, maintenance
risk, safety, and effort. Choose the least invasive route that meets the intended task—not the route with
the highest theoretical capability.

## Output

Write an inventory and route proposal with:

- chosen route and concrete APIs;
- capability target per subsystem;
- first vertical-slice experiment;
- reset strategy;
- fallback and upgrade paths;
- known safety or distribution constraints;
- assumptions that still need experiments.

Stop if there is no verified offline route. Never treat absence of a local anti-cheat file as proof that
instrumentation is safe.
