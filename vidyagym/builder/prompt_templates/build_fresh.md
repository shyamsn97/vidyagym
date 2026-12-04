BUILD ENVIRONMENT — Goal: {goal}

Work through this end-to-end checklist in this single session, then stop the game cleanly for external cold-boot qualification:
1. **Fast static recon:** run `vidyagym games list` and `vidyagym games scan <game>` to find the native binary, engine, and modding routes. Read the matching `universal-modder` engine playbook under `$(vidyagym skills path --vendor)/skills/mod-any-game/references/engines/` and run `vidyagym um kb search <game-or-engine>`. Pick the cleanest reusable in-engine/native IPC route for **`reset` (world setup) and `observe` (state + events)** (avoid brittle console-typing / `console.log` scraping hacks whenever an in-engine hook, native console, or telemetry API is available). For **actions**, prefer VidyaGym's built-in `STANDARD_ACTION_SPACE` + `input.mode: host` (real OS keyboard + `yaw`/`pitch` mouse) by default unless the game is turn-based/UI-driven (custom `ACTION_SPACE` + `legal_actions` + `input.mode: bridge`) or lockstep/headless.
2. **Author the package early** (`vidyagym.yaml`, `plugin.py`, `tasks.py`, `teacher.py`, reusable game-wide `bridge/`, and offline tests calling `reset_options`, `start_matches`, `describe`, and `evaluate` on mock transitions). Timebox live probing to 3–5 minutes max before authoring.
3. **Architecture & reliability invariants:**
{invariants}

**Shared Review Contract (an independent reviewer will grade your package strictly against these 6 rules before cold-boot `verify`):**
{contract}

4. **Live bring-up & calibration (ONE warm game instance):**
   - Run `vidyagym install <pkg>` and offline `pytest -q -m 'not live'`.
   - **Visual start-frame check EARLY (right after your first live `reset()` — do NOT probe blind for 10+ minutes):** capture and `Read` the real rendered frame via `mkdir -p ../.vidyagym && vidyagym bridge send <id> '{{"cmd":"observe"}}' --frame ../.vidyagym/start_frame.png`. Re-capture and `Read` after every spawn/camera/entity adjustment until the screenshot clearly shows the requested scene (open arena, targets visible in front of the player, no walls/ledges/menus).
   - Run `vidyagym bridge check <id>` until it prints `BRIDGE OK` (enforces `start_matches`, `action_seq` freshness, event step time bounds, and `step_hz` pacing — and leaves the game warm).
   - Run `vidyagym timing calibrate <id>/<task> --write` on that same warm instance; align `vidyagym.yaml`'s `timing.step_hz` and `max_steps` with the calibrated rate (and re-run `vidyagym install <pkg>` if you edited `tasks.py`).
   - Run a short smoke test verifying `src/<pkg>/teacher.py` (using privileged `info["privileged"]` telemetry through the real action space) achieves strong, reliable positive task reward (`teacher_return >> random_return`) — iterate on the teacher until it actually dominates the task, not just barely beats random.
{solve_block}
5. **Stop immediately when green:** Once `vidyagym bridge check` prints `BRIDGE OK`, `.vidyagym/start_frame.png` looks right, `timing calibrate --write` succeeds, and `teacher.py` beats random, run `vidyagym host stop --all` and exit. The pipeline will automatically run cold-boot `verify` (boot, controls, timing & `timescale` speedup, `do_nothing == 0`, `teacher > random`, `game_untouched`) and `package`.

Reference qualified packages for architectural comparison:
{prototypes}
