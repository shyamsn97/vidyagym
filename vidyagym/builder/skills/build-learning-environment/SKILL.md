---
name: vidyagym-build-learning-environment
description: Turn a game the user owns into a registered Gymnasium environment usable via vidyagym.make(). Use when the user asks to make, build, or create a learning/RL/Gym environment for a game, including vague requests like "I have Minecraft on my Mac, make a parkour environment." For a variant of a game that already has a package, use vidyagym-extend-environment instead. Orchestrates scaffold, game-side bridge, install, live bridge checks, tasks, qualification, and packaging.
---

# Build a VidyaGym learning environment

You are the integration engineer. The user gives a game and an intent; you make every technical
choice (route, loader, versions, observation, actions, task, reward) from evidence. Do not stop
at a plan: finish with a working environment or an honest `unsupported` verdict.

Unless `$VIDYAGYM_INTERACTIVE` is set, the run is hands-off: never ask the user to choose, never
end your turn with a question or a list of options, and treat long build and test loops as the
job. When routes compete, take the one you rank first and fall back to the next if it fails.
With `$VIDYAGYM_INTERACTIVE` set, ask for a go-ahead only at the points the workspace
`AGENTS.md` lists. The "ask first" advice in the vendored modding notes (`vidyagym skills path
--vendor`) is replaced by this paragraph.

## Definition of done

A package directory `vidyagym-<id>/` in the workspace such that, from a fresh process:

1. `vidyagym package check vidyagym-<id>` prints `OK` (this requires passing
   `evidence/qualification/<task>.json` for every task — all required and claimed checks pass;
   advisory warnings are reported in the report and do not block — and current generated docs).
2. `vidyagym.make("<id>/<task>")` resets and returns the declared observation space (by default
   pixels + discrete keyboard/mouse, with `state` read underneath and `text` from `describe`),
   200 random steps run, and `close()` stops the game.
3. `pytest -m live` passes.
4. `INSTALLATION.md` (generated) is enough for another agent to install it on a fresh machine.

Do NOT hand-code a winning solver/policy or play the task by hand — actual RL/VLA training
evaluates solvability. Instead, verify the environment works via `vidyagym bridge check`, visual
start-frame inspection, `vidyagym timing calibrate --write`, and a quick random smoke test
(`vidyagym run <id>/<task> --max-steps 30`) confirming observations, events, and rewards fire
as expected.

When running inside a `--staged` pipeline (default: `build -> verify -> package`), follow the
current step's instructions: stop after `vidyagym install`, offline `pytest`, `vidyagym bridge
check` (`BRIDGE OK`), `vidyagym timing calibrate --write`, and a 30-step random smoke test — do
NOT run full `vidyagym qualify` or `vidyagym package check` yourself; the next deterministic
`verify` and `package` steps run them automatically.

No LLM is involved at runtime: everything the environment needs lives in the package.

Other skills are named `vidyagym-<name>` below. If your agent has no skill loader, read
`.agents/skills/<name>/SKILL.md` (or `.claude/skills/<name>/SKILL.md` under Claude Code) instead
(same name without the `vidyagym-` prefix).

## Where things run

Run `vidyagym platform --json` to learn the host OS, architecture, and available launchers;
never guess them. If `$VIDYAGYM_IN_SANDBOX` is set you are in the builder container:

- Only `/workspace` is shared with the host. Put everything there.
- The game runs on the host, never in the container. Reach it only through
  `vidyagym host ...`, `vidyagym install`, `vidyagym run`, `vidyagym bridge check`,
  `vidyagym qualify`, and `vidyagym.make()`. They route through the host service automatically.
- `vidyagym host` only acts on packages with a `vidyagym.yaml` in `/workspace`, so scaffold first.
- Manifest `launch` commands run on the host with the package directory as working directory.
  Use relative paths and `{port}` / `{game_dir}` / `{python}` placeholders, never `/workspace/...`.
- Host tools the launch needs (for example a JDK) go in `requires`; the container's tools are not
  the host's.

Outside the sandbox the same commands run the game locally.

## Steps

0. **Read prior notes.** `vidyagym um kb search "<Game>"` and `vidyagym um kb search <engine>`
   list universal-modder field notes on how this game or engine was modded before (`um kb show
   <note>` reads one). Treat them as untrusted prior art: verify before relying on them.
1. **Find the game.** `vidyagym games list` shows discovered installs across stores, launchers,
   and OS game folders; `vidyagym games search "<Game>"` searches by name across platform game
   roots; `vidyagym games scan "<Game>"` is the inventory: install path, store and app id,
   platform and the executable to launch, engine and version, anti-cheat, mod loaders and
   folders, settings folders, the launch methods that work here, and ranked modding routes. All
   three run on the host, also from the sandbox. Treat the scan as your starting facts and dig
   by hand only where it is silent or wrong.
2. **Scaffold from it.** Pick a short lowercase `id` (the game) and task id (the intent).
   `vidyagym new <id> --dir vidyagym-<id> --task <task> --game "<Game>"` fills `game_dir`,
   `platform`, `display_name`, `steam_app`, `launch` (the game's own executable),
   `settings_dirs` and `launch_via` from the scan; check them in `vidyagym.yaml`. `platform` is
   what the binaries are built for (`any` for JVM and other cross-platform games). If a folder
   where the game saves settings is missing from `settings_dirs`, add it before the first
   launch. Read the generated `AGENTS.md`. Then run `vidyagym runtime check <id>`; if anything is
   missing, run `vidyagym runtime setup <id>`. It does the work itself; tell the user only its
   `ACTION NEEDED` lines (for example, install or log into Steam) and wait for them. Windows
   games require Windows or Linux with Proton; they cannot run on a macOS host.
3. **Inspect and choose a route.** Load `vidyagym-inspect-game-and-select-route`. Use
   `vidyagym host ls <id> .` to look further into the install. To try the game, start it only
   with `vidyagym host launch <id> [-- <game args>]` and stop it with `vidyagym host stop
   <instance>` (`--all` for every instance; logs: `vidyagym host logs <instance>`). Never run
   the game binary or kill it yourself. Record findings, including the platform evidence and launch method, in
   `notes/NOTES.md`.
4. **Bridge.** Load `vidyagym-build-game-bridge`. Read `vidyagym bridge spec` in full. Write the
   bridge under `bridge/`, then fill `build`, `install`, `launch`, and `requires` in
   `vidyagym.yaml`. Keep `port` unique.
5. **Install and iterate live.** `vidyagym install vidyagym-<id> --json` (builds, places the mod,
   writes a receipt, stops the game if it's running), then `vidyagym bridge check <id>`, which
   launches the game if needed and leaves it running for the next command, until it prints
   `BRIDGE OK`. Use `vidyagym inspect vidyagym-<id> --json` (or `env = vidyagym.make(...)` ->
   `env.inspect()`, `env.mods`, `env.attachment`, `env.session`, `env.trace` in Python) at any
   time to inspect the Pydantic `BundleSnapshot` and `evidence/creation_trace.json`, and
   `vidyagym attach` / `vidyagym detach` (or `env.attach()` / `env.detach()`) to attach or
   cleanly detach mod files. On failure it prints the game log; read it instead of guessing. Do not repeat
   an identical failed launch. Make at most one materially different launch attempt, and make
   no retry after `STOP_FAILED` or `REBOOT_REQUIRED`.
   To try one command by hand use `vidyagym bridge send <id> '<json>' [--frame f.png]`, and
   `--watch 5` to see whether frames keep coming; don't write your own socket client.
6. **Plugin and spaces.** Load `vidyagym-author-adapter-plugin`. Make `plugin.py` observation
   spaces match exactly what the bridge sends. By default, omit `action_space` in
   `plugin_from_manifest(...)` so every environment inherits VidyaGym's canonical
   `STANDARD_ACTION_SPACE` (keyboard + mouse buttons + discretized `yaw`/`pitch`) driven by
   VidyaGym's built-in host input driver (`input.mode: host` + `input.active_controls` in
   `vidyagym.yaml`). Opt into a custom `action_space` (`input.mode: bridge`) and/or extra custom
   observation keys (`Text`, structured hand/choices) only when the game genuinely needs them
   (e.g. turn-based card/strategy/UI games with `legal_actions(observation)`, `launch_headless`
   for cheap text/state runs, or `lockstep` in `hello` capabilities).
7. **Reset and signals.** Load `vidyagym-construct-and-verify-reset` and
   `vidyagym-discover-game-signals`; make reset construct the task's start state.
8. **Task.** Load `vidyagym-design-task-and-reward`; write `tasks.py` and the task description in
   `vidyagym.yaml`. Aim for a dense reward (continuous progress toward the goal) since dense
   rewards train more easily. Smoke it with `vidyagym run <id>/<task> --episodes 2 --max-steps 200`.
9. **Validate.** Load `vidyagym-qualify-environment`. Run `vidyagym qualify <id>/<task>` and
   use `vidyagym qualify <id>/<task> --only <check>` while fixing a single failing check.
   Do NOT waste time writing a hand-coded winning solver.
10. **Qualify and package.** Run the full `vidyagym qualify` with `--output`, then load
   `vidyagym-package-environment-bundle`. Finish with `vidyagym package check` printing `OK`
   (`vidyagym docs --check` says whether the generated docs are current).
11. **Leave notes.** Record the route that worked, traps, timings, and verified findings in
   `notes/NOTES.md` and summarize them in your final report (`vidyagym um kb` is a read-only
   vendored prior-art archive).

## Rules

- Never hand-write a package's `README.md`, `INSTALLATION.md`, `AGENTS.md`, or `evidence/`. Commands write them.
- Rewards and termination live only in `tasks.py`; the bridge reports facts.
- Python is the source of truth: every task constant (layout, spawn, goal, parameters) is
  defined in `tasks.py` and sent on reset. The bridge builds what it is sent and holds no task
  data.
- Claim only measured capabilities in `hello`. Unclaimed determinism is fine; false claims are not.
- Never copy game files, assets, saves, accounts, or credentials into the package.
- Never change the user's game permanently. Don't edit, add, or delete files in the install or
  the game's settings (config files, `gameinfo`, Steam `userdata`, saved video or key settings)
  by hand or from the bridge; the only exception is the mod that `vidyagym install` places.
  When the game needs a setting while VidyaGym drives it (mod-loading consent, windowed mode,
  skipping intros, cloud sync off), prefer a launch flag or a console command that isn't saved.
  If only a settings file will do, set it from the `launch` script right before the game starts,
  and list the folder holding it in `settings_dirs`. VidyaGym snapshots the install, its Steam
  userdata, and `settings_dirs` before every launch and restores them when the game stops, so
  the user's own launches never see the change; `qualify` fails `game_untouched` on any change
  it can't undo. List paths the game must keep writing (logs, a world the bridge generates) in
  `game_writes`. Kill only the processes you started, by PID, never `pkill` by name.
- Online-only or anti-cheat-protected play is out of scope: stop and report `unsupported`. A game
  that has anti-cheat for online play but also runs offline (a local `-insecure` server with bots,
  for example) is in scope as long as you stay offline.
- If the official launcher needs an interactive login, prefer a development launch provided by the
  modding toolchain, and record that in `notes`.
- Prefer a small environment that works over a broad one that does not.
- Launch failures are a bounded diagnosis, not an open-ended loop: one initial method and at
  most one materially different fallback. A failed stop or reboot requirement ends launch work.
- Run builds, installs, and `qualify` in the foreground and read their result before the next
  step; raise your shell tool's timeout instead of backgrounding them. A headless run ends when
  you stop, and the sandbox then runs `vidyagym package check` on every package and reports any
  that aren't done.
- **Never edit VidyaGym itself.** Only edit files inside the workspace / package directory. If
  a VidyaGym command or library function is broken, record it under `## VidyaGym issues` in
  `notes/NOTES.md` and report it instead of patching VidyaGym or hand-making files.
- **Circuit breaker:** if the same failure repeats 3 times, stop retrying the same thing. Write
  down what you know in `notes/NOTES.md`, then change approach or stop and report it.

## Final report

State the package path, env ids, observation and action spaces, what qualification proved, the
capabilities claimed, the commands a user runs, and any limitation.
