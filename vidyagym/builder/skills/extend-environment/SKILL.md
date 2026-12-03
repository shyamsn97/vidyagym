---
name: vidyagym-extend-environment
description: Add a new task, scenario, or variant to a game that already has a vidyagym-<id>/ package (e.g. "add a new Dust 2 retake task in CS2" or "in Minecraft, make the agent cross the course using only a mace"). Prefers adding a new Task in-place on the existing reusable game-wide bridge; forks a separate package only when the engine mod or control surface is incompatible.
---

# Extend an environment

Before copying anything, check whether the existing package's `bridge/` already exposes (or can
cleanly expose via `reset_options`) the state, events, and controls the new task needs.

## Option A (Preferred): Add a new task in-place on the compatible bridge

When the new task runs on the same game and compatible bridge:

1. **Verify the existing package is healthy:**
   ```bash
   vidyagym package check vidyagym-<id>
   ```
   Read `vidyagym.yaml`, `src/vidyagym_<id>/plugin.py`, `src/vidyagym_<id>/tasks.py`, and
   `bridge/` (plus any workspace `notes/`) to see the existing `reset_options` world-builder
   primitives and `observe.state` / `observe.events` fields.
2. **Add the new task in Python:**
   - Add a new `Task` class in `src/vidyagym_<id>/tasks.py` (`id`, `max_steps`, `reset_options`,
     `begin`, `start_matches`, `describe`, `evaluate`, and `legal_actions` if turn-based).
   - Register it in `TASKS` in `tasks.py` (or `plugin.py`) and add `<new-task>: <one-line description>`
     under `tasks:` in `vidyagym.yaml`.
   - Keep existing tasks untouched so already-qualified tasks stay green.
3. **Extend `bridge/` only if a general primitive is missing:**
   - If the new task needs a new world-builder parameter in `reset_options` (e.g. a new map,
     spawn rule, loadout, or bot config) or a core game state field, add it to `bridge/` in a
     backwards-compatible, task-agnostic way (never break existing tasks' `reset_options`).
4. **Install, smoke-test, qualify, and package:**
   ```bash
   vidyagym install vidyagym-<id> --json
   vidyagym bridge check <id>
   vidyagym run <id>/<new-task> --max-steps 30
   vidyagym qualify <id>/<new-task> --output vidyagym-<id>/evidence/qualification/<new-task>.json
   cd vidyagym-<id> && pytest
   vidyagym docs .
   vidyagym package check .
   ```

## Option B (Fallback): Fork a separate package (`vidyagym new --from`)

Use a fork **only** when the new environment requires an incompatible engine mod, a different
game binary/loader, or a radically different control/action space that cannot cleanly coexist in
one `plugin.py`:

```bash
vidyagym package check vidyagym-minecraft           # the source should print OK
vidyagym new minecraft-mace --from vidyagym-minecraft
#   /workspace/vidyagym-minecraft-mace
#   still named after the source (rename so both can be installed):
#     bridge/launch.py:19
#     vidyagym.yaml:16
```

This copies the source without build outputs or evidence to `vidyagym-<new-id>/`, renames the id,
Python module, entry point, and port, and regenerates docs.

1. **Rename game-side names:** update every place listed under `"still named after the source"`
   so both packages can coexist cleanly (artifact name, install destination, private save/instance
   folders, mod/plugin id).
2. **Adapt the copy:** update `tasks.py`, `ACTION_SPACE` / `NOOP_ACTION` in `plugin.py`, and
   `bridge/`. Remove unused controls rather than leaving dead axes (since `action_effect` verifies
   every control key).
3. **Install, smoke-test, qualify, and package:**
   ```bash
   vidyagym install vidyagym-<new-id> --json
   vidyagym bridge check <new-id>
   vidyagym run <new-id>/<task> --max-steps 30
   vidyagym qualify <new-id>/<task> --output vidyagym-<new-id>/evidence/qualification/<task>.json
   cd vidyagym-<new-id> && pytest
   vidyagym docs .
   vidyagym package check .
   ```

Never edit the source package during a fork, and never hand-edit `evidence/`.
