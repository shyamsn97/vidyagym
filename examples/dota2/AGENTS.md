<!-- vidyagym:begin -->
## VidyaGym builder workspace

This workspace is used to build VidyaGym learning environments: registered Gymnasium
environments for games the user owns, usable through `vidyagym.make("<game>/<task>")`.

When you run inside the builder sandbox (`$VIDYAGYM_IN_SANDBOX` is set):

- You are in a Linux Docker container. `/workspace` is the only host directory you can see;
  everything you build goes there.
- Games run on the host machine, never in this container. Run `vidyagym platform --json` to
  learn the host OS and available launchers, and `vidyagym platform --game <id> --json` to
  detect what platform a game's binaries are for. Do not guess either.
- Find and inspect games with `vidyagym games list` and `vidyagym games scan "<Game>"`, and
  scaffold with `vidyagym new <id> --game "<Game>"`.
- Reach games only through `vidyagym host ...` (packages, methods, game-dirs, ls, launch, stop,
  status, logs, install-mod), `vidyagym install`, `vidyagym run`, `vidyagym bridge check`,
  `vidyagym qualify`, and `vidyagym.make()`. They go through the host service, which only acts
  on packages declared by a `vidyagym.yaml` in `/workspace`. Never start the game, Steam or Wine
  yourself: `vidyagym host launch <id> [--via <method>] [-- <game args>]` does it.
- Bridge ports on the host are reachable as `host.docker.internal` (`VIDYAGYM_BRIDGE_HOST` is
  set), so `vidyagym.make`, `bridge check`, and `qualify` work from here.
- Run builds, installs, and `qualify` in the foreground and read their result before moving on;
  raise your shell tool's timeout rather than backgrounding them. Finish only when
  `vidyagym package check` prints `OK`: after a headless run the sandbox checks every package and
  reports the ones that aren't done.
- **Never edit VidyaGym itself.** Only edit files inside the workspace / package directory. If
  you hit a bug in VidyaGym, record it under `## VidyaGym issues` in `.vidyagym/NOTES.md` and
  report it; VidyaGym checks its own files after every build and fails runs that modify it.
- **Circuit breaker:** if the same failure repeats 3 times, stop retrying the same thing. Write
  down what you know in `.vidyagym/NOTES.md`, then change approach or stop and report it.

## Mode: hands-off

Nobody is watching this run and nobody can answer a question. Never ask the user anything and
never end with a question or a menu of options. Make every choice yourself (route, loader,
versions, observation, actions, task, reward), write it and your reasoning in
`.vidyagym/NOTES.md`, and keep building. If a launch fails, inspect its log and use at most one
materially different launch method; never repeat an identical attempt, and never retry after
`STOP_FAILED` or `REBOOT_REQUIRED`. Long build and test loops against a cleanly launched game
are the job, not a reason to stop. The only other things that end a run
early are an `unsupported` verdict (online-only play, anti-cheat you would have to touch, or a
protection you would have to bypass) and `ACTION NEEDED` lines from `vidyagym runtime setup`,
which only the user can do (install or log into Steam).

## Skills

Read the relevant skill file before each stage and follow it to completion. Start with
`.agents/skills/build-learning-environment/SKILL.md` for a new game, or
`.agents/skills/extend-environment/SKILL.md` when the user wants a new or changed environment
for a game that already has a `vidyagym-<id>/` package here.

- `.agents/skills/author-adapter-plugin/SKILL.md`: Write the Python side of a VidyaGym environment package (plugin.py spaces and the vidyagym.adapters entry point). Use once a bridge answers, to make vidyagym.make("<id>/<task>") work.
- `.agents/skills/build-game-bridge/SKILL.md`: Build the game-side bridge (mod, plugin, script, or helper) that speaks the VidyaGym bridge protocol. Use after choosing a route, to implement hello/reset/act/observe/close with state and events (VidyaGym captures the frames).
- `.agents/skills/build-learning-environment/SKILL.md`: Turn a game the user owns into a registered Gymnasium environment usable via vidyagym.make(). Use when the user asks to make, build, or create a learning/RL/Gym environment for a game, including vague requests like "I have Minecraft on my Mac, make a parkour environment." For a variant of a game that already has a package, use vidyagym-extend-environment instead. Orchestrates scaffold, game-side bridge, install, live bridge checks, tasks, qualification, and packaging.
- `.agents/skills/construct-and-verify-reset/SKILL.md`: Implement and verify the bridge's reset so every episode starts from the task's start state. Use when building reset for a VidyaGym task (constructing worlds/levels, teleporting, clearing inventory).
- `.agents/skills/design-task-and-reward/SKILL.md`: Design a VidyaGym task (start state, progress, success, failure, reward, horizon) in tasks.py. Use once the bridge exposes the signals and reset the task needs.
- `.agents/skills/discover-game-signals/SKILL.md`: Find and validate the game values and events a VidyaGym task needs (positions, health, progress, success/failure). Use when the bridge must expose state or events not yet available.
- `.agents/skills/extend-environment/SKILL.md`: Make a new VidyaGym environment from an existing package by copying it and changing whatever the new environment needs (task, rules, actions, observations, bridge). Use when the user asks for a new task, variant, or rule change in a game that already has a vidyagym-<id>/ package (e.g. "in Minecraft, make the agent cross the course using only a mace").
- `.agents/skills/inspect-game-and-select-route/SKILL.md`: Inspect an owned game installation and choose the least invasive integration route that can carry the VidyaGym bridge protocol. Use at the start of a new game integration, before writing bridge code.
- `.agents/skills/package-environment-bundle/SKILL.md`: Finish a VidyaGym environment package so another person or agent can install it from INSTALLATION.md. Use after qualification passes, as the last step of a build.
- `.agents/skills/qualify-environment/SKILL.md`: Qualify a VidyaGym environment against the live game and record evidence: protocol and API checks, do-nothing and random play, and recorded runs of you playing the task. Use after the bridge, plugin, and task work, before packaging or calling it done.
- `.agents/skills/game-automation/SKILL.md`: Launch, see and drive a real game so an agent can test its own mods. Covers launching via Steam or the exe, windowed mode at a fixed size, screenshots of the game window (GPU-safe capture), clicking and typing into menus, holding keys, relative mouse, crash-reporter cleanup, killing by PID, reading logs, scripted test scenes, and an in-game JSON bridge that lets an agent observe and act. Windows-first (also from WSL), with notes for Linux and macOS. Use when a mod must be verified in game, when navigating menus automatically, or when building a repeatable test or demo scene.
- `.agents/skills/game-recon/SKILL.md`: Figure out how a specific installed game can be modded, before writing any mod code. Covers where it's installed, the engine and version, managed vs native code, anti-cheat, loaders already present, save and config folders, and the community's modding route. Also whether this machine can run it (a Windows game on macOS or Linux, x64 on ARM). Use when the user asks "can I mod <game>?", "what engine is <game>", "how do people mod <game>", or at the start of any modding task. Produces MODDING_PLAN.md.
- `.agents/skills/game-research-websearch/SKILL.md`: Research a game, engine or modding technique on the open web with archive-aware, rate-limit-safe searches — Wayback Machine/archive.today for dead forums (XeNTaX, Zenhax, old threads), GitHub code/repo search, Nexus/Steam Workshop/Thunderstore APIs, Reddit JSON, YouTube transcripts, plus archive snapshots as evidence. Use when starting work on a game ("how did people mod X before?"), when a documented tool/link is dead, when forum threads are login-gated (semi-auto handoff to the human), and before writing a field note so claims carry source URLs.
- `.agents/skills/mashup-mods/SKILL.md`: Build cross-game mashups and total conversions, the "Minecraft inside Elden Ring" or "skateboarding in MW2" kind. Covers passthrough mods (two games running at once and exchanging state, rendering and collision), porting one game's content or mechanics into another, embedding a decompiled game as a library, and clean reimplementations that read the user's own game files. Use when the user wants to combine two games, bring an enemy, mechanic or world from one game into another, or rebuild a game's runtime, or reimplement the guest's rules headless inside a real host.
- `.agents/skills/reverse-engineering/SKILL.md`: Read how a game actually works so a mod can hook it. Decompile .NET/Mono (ILSpy), IL2CPP (Cpp2IL, Il2CppDumper), Java (Vineflower) and native code (Ghidra, IDA, via MCP servers); dump data and asset formats; reverse-engineer a binary file format and prove it with a round trip; read live memory (Cheat Engine, Frida, x64dbg); find render passes (RenderDoc). Use when a mod needs game internals, e.g. "how does the boss AI work", "find the damage function", "what format is this .sld/.pak/.dat", "where is the player position in memory".
<!-- vidyagym:end -->
