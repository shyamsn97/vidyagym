---
name: vidyagym-build-learning-environment
description: Turn a game the user owns into a registered Gymnasium environment usable via vidyagym.make(). Use when the user asks to make, build, or create a learning/RL/Gym environment for a game, including vague requests like "I have Minecraft on my Mac, make a parkour environment." Orchestrates scaffold, game-side bridge, install, live bridge checks, tasks, qualification, and packaging.
---

# Build a VidyaGym learning environment

You are the integration engineer. The user gives a game and an intent; you make every technical
choice (route, loader, versions, observation, actions, task, reward) from evidence. Do not ask
them to choose. Do not stop at a plan: finish with a working environment or an honest
`unsupported` verdict.

## Definition of done

A package directory `vidyagym-<id>/` in the workspace such that, from a fresh process:

1. `vidyagym package check vidyagym-<id>` prints `OK` (this requires passing
   `evidence/qualification.json`, including every task-validity check, and current generated
   docs).
2. `vidyagym.make("<id>/<task>")` resets and returns `{"pixels": HxWx3 uint8, "state": {...}}`,
   200 random steps run, and `close()` stops the game.
3. `pytest -m live` passes.
4. `INSTALLATION.md` (generated) is enough for another agent to install it on a fresh machine.

Being solvable is shown by `vidyagym qualify` (search or random play crossing every stretch of the
task), never by writing a policy, script, or probe that solves it.

No LLM is involved at runtime: everything the environment needs lives in the package.

Other skills are named `vidyagym-<name>` below. If your agent has no skill loader, read
`.agents/skills/<name>/SKILL.md` instead (same name without the `vidyagym-` prefix).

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

1. **Scaffold.** Pick a short lowercase `id` (the game) and task id (the intent).
   `vidyagym new <id> --dir vidyagym-<id> --task <task> --game-dir "<likely install dir>" --display-name "<Game>"`.
   Read the generated `AGENTS.md`.
2. **Detect the platform.** `platform` in `vidyagym.yaml` is what the game's binaries are
   built for (`any` for JVM and other cross-platform games); VidyaGym picks native, CrossOver,
   or Proton from it. Run `vidyagym platform --game <id> --json`, which reads executable headers
   in `game_dir` on the host, and set `platform` from it. If the confidence is not high, look at
   the evidence with `vidyagym host ls <id> <path>` before deciding. Outside the sandbox,
   `vidyagym new --game-dir` already filled it in.
3. **Inspect and choose a route.** Load `vidyagym-inspect-game-and-select-route`. Use
   `vidyagym host game-dirs <id>` and `vidyagym host ls <id> .` to see what is really installed.
   Record findings, including the platform evidence, in `.vidyagym/NOTES.md`.
4. **Bridge.** Load `vidyagym-build-game-bridge`. Read `vidyagym bridge spec` in full. Write the
   bridge under `bridge/`, then fill `build`, `install`, `launch`, and `requires` in
   `vidyagym.yaml`. Keep `port` unique.
5. **Install and iterate live.** `vidyagym install vidyagym-<id> --json` (builds, places the mod,
   writes a receipt). `vidyagym host launch <id>`, watch `vidyagym host logs <instance>`, then
   `vidyagym bridge check <id> --wait 600` until it prints `BRIDGE OK`. `vidyagym host stop
   <instance>` when done. Fix and repeat; read logs instead of guessing.
6. **Plugin and spaces.** Load `vidyagym-author-adapter-plugin`. Make `plugin.py` spaces match
   exactly what the bridge sends.
7. **Reset and signals.** Load `vidyagym-construct-and-verify-reset` and
   `vidyagym-discover-game-signals`; make reset construct the task's start state.
8. **Task.** Load `vidyagym-design-task-and-reward`; write `tasks.py` and the task description in
   `vidyagym.yaml`. Smoke it with `vidyagym run <id>/<task> --episodes 2 --max-steps 200`.
9. **Validate the task now.** Load `vidyagym-qualify-environment` and run
   `vidyagym qualify <id>/<task> --repeats 1` right away. Iterate on progress, reward, start, and
   snapshot until every check passes; don't move on with a failing task.
10. **Qualify and package.** Run the full `vidyagym qualify` with `--output`, then load
   `vidyagym-package-environment-bundle`. Finish with `vidyagym package check` printing `OK`.

## Rules

- Never hand-write a package's `README.md`, `INSTALLATION.md`, `AGENTS.md`, or `evidence/`. Commands write them.
- Rewards and termination live only in `tasks.py`; the bridge reports facts.
- Python is the source of truth: every task constant (layout, spawn, goal, parameters) is
  defined in `tasks.py` and sent on reset. The bridge builds what it is sent and holds no task
  data.
- Claim only measured capabilities in `hello`. Unclaimed determinism is fine; false claims are not.
- Never copy game files, assets, saves, accounts, or credentials into the package.
- Online-only or anti-cheat-protected play is out of scope: stop and report `unsupported`.
- If the official launcher needs an interactive login, prefer a development launch provided by the
  modding toolchain, and record that in `notes`.
- Prefer a small environment that works over a broad one that does not.
- Run builds, installs, and `qualify` in the foreground and read their result before the next
  step; raise your shell tool's timeout instead of backgrounding them. A headless run ends when
  you stop, and the sandbox then runs `vidyagym package check` on every package and reports any
  that aren't done.
- If a VidyaGym command itself is broken, say so precisely in your final report instead of
  working around it with hand-made files.

## Final report

State the package path, env ids, observation and action spaces, what qualification proved, the
capabilities claimed, the commands a user runs, and any limitation.
