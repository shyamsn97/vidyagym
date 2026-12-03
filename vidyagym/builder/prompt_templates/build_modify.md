MODIFY / EXTEND EXISTING ENVIRONMENT — Goal: {goal}

An existing VidyaGym environment package is already present in this workspace:
{existing_summary}

Work directly on top of this existing package — **do NOT redo static game recon (`vidyagym games list`/`scan`), do NOT re-scaffold with `vidyagym new`, and do NOT rebuild `bridge/` from scratch:**

1. **Inspect what already exists first:** read `{existing_dir}/vidyagym.yaml`, `{existing_dir}/src/vidyagym_{module_id}/tasks.py`, `{existing_dir}/src/vidyagym_{module_id}/plugin.py`, and `{existing_dir}/bridge/` (plus any workspace `notes/` and `policies/`).
2. **Reuse the existing bridge cleanly:**
   - If the goal modifies an existing task, update that `Task` in `tasks.py` (its `reset_options`, `start_matches`, `describe`, `evaluate`) and update offline unit tests in `{existing_dir}/tests/`.
   - If the goal asks for a new task/scenario on the same game, add a new `Task` class in `tasks.py` + register it in `TASKS` and `vidyagym.yaml` under `tasks:`, keeping existing tasks intact.
   - Extend `bridge/` **only** if a missing generic `reset_options` world-builder primitive or core state/event field is genuinely needed, and keep it 100% backwards-compatible with existing tasks (zero task-specific constants hardcoded in `bridge/`). Prefer VidyaGym's built-in `STANDARD_ACTION_SPACE` + `input.mode: host` over custom bridge input hacks for real-time/3D/action games.
3. **Architecture & reliability invariants:**
{invariants}
4. **Live verification on ONE warm game instance:**
   - Run `vidyagym install {existing_dir}` (pure `tasks.py`/`plugin.py` edits automatically keep a warm game running without restarting it!) and offline `pytest -q -m 'not live'` inside `{existing_dir}`.
   - Run `vidyagym bridge check {package_id}` until it prints `BRIDGE OK`.
   - **Visual check for layout/spawn/visual changes:** inspect the real rendered start frame with `vidyagym bridge send {package_id} '{{"cmd":"observe"}}' --frame /tmp/vg_check_start.png` (and view the PNG) to verify spawns, camera orientation, entities, and line-of-sight actually match the requested goal before moving on.
   - Do **NOT** delete `evidence/runs/` or `evidence/qualification/` — VidyaGym's `RunStore` automatically uses your new current-code recordings while preserving historical files intact.
{solve_block}
5. **Finish cleanly:** stop the game (`vidyagym host stop --all`). Do NOT run `vidyagym qualify` or `vidyagym package check` yourself — the pipeline automatically qualifies all modified/added tasks and packages right after you exit.
