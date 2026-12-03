STAGE: EXPLORE — Goal: {goal}

{existing_hint}Do exploration ONLY (do not build the full package or run qualification yet):
1. Static recon FIRST: run `vidyagym games list` and `vidyagym games scan <game>` to find the native binary, engine, and modding routes; consult the matching `universal-modder` engine playbook under `$(vidyagym skills path --vendor)/skills/mod-any-game/references/engines/` and run `vidyagym um kb search <game-or-engine>`; pick the cleanest reusable in-engine modding route and identify core state/events/controls plus any opt-in training speed knob.
2. IMMEDIATELY write your static recon findings to `notes/explore.md` (never inside `vidyagym-<id>/`) BEFORE launching the game so findings are preserved even if launch fails.
3. Run ONE brief **live windowed launch + capture smoke test** (max 60–90s total; windowed mode, never fullscreen or `-noborder`) via `vidyagym host launch` to verify launch flags, display capture, and real stepping capability (turn-based `ready` vs real-time live loop — never guess `step_hz`).
4. Anti-stall & log rules (CRITICAL):
   - NEVER write multi-minute `sleep` loops (never sleep >30s in a single command; at most 2 short checks).
   - NEVER `grep -v` away `dlopen`/`error`/`failed` or truncate log tails — always read `vidyagym host logs <instance> --lines 40` verbatim (never download `.deb`/apt packages for non-fatal `dlopen` warnings).
   - Deadlock heuristic: if log line count does not grow for 20–30s and CPU is `<5%` with a blank window, stop immediately with `vidyagym host stop --all`.
5. Append the verified launch command/env and capture result to `notes/explore.md`, stop the game (`vidyagym host stop --all`), and finish with a concise, grounded summary.

Reference qualified packages for architectural comparison:
{prototypes}
