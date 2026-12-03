STAGE: REPAIR ({stage_label}) — Goal: {goal}

{scope} failed with the following deterministic diagnostics:
{diagnosis}

Fix the root cause cleanly:
- For any launch, reset, protocol, timing, control, or validity failure: fix the root cause in `bridge/`/`plugin.py`/`tasks.py`, reinstall (`vidyagym install <pkg>`), run offline tests (`pytest -q -m 'not live'`), inspect a live payload/frame sample if relevant, and run `vidyagym bridge check <id>` until it prints `BRIDGE OK` (**Never hand back a blind, unverified edit**; keep `reset_timeout_s` tight).
- Do NOT delete `evidence/runs/` files — `RunStore` automatically uses new current-code recordings.
- **Do NOT run `vidyagym qualify` inside repair** — the pipeline re-runs verification automatically as soon as you exit. Stop the game (`vidyagym host stop --all`) when ready.
