---
name: vidyagym-qualify-environment
description: Qualify a VidyaGym environment against the live game and record evidence: protocol and API checks, do-nothing and random play, and recorded runs of you playing the task. Use after the bridge, plugin, and task work, before packaging or calling it done.
---

# Qualify an environment

Qualification is executable; never write its results by hand.

```bash
vidyagym bridge check <id>     # protocol checks; launches the game if it isn't running
vidyagym qualify <id>/<task> --only schedule   # fast loop on one check while iterating
vidyagym qualify <id>/<task> --output vidyagym-<id>/evidence/qualification/<task>.json
cd vidyagym-<id> && pytest && pytest -m live
```

Keep the game running: every command reuses it, and only reinstalling the mod restarts it.
`qualify` takes a minute or two; run it in the foreground and read the result before doing
anything else. It prints a `[qualify]` line per check. Before qualifying on a new machine, run
`vidyagym timing calibrate <id>/<task>`: if the declared `step_hz` doesn't fit, lower it in
`vidyagym.yaml` (or `--write` it for this host only) rather than letting steps run late.

## Smoke-testing & optional agent runs

Do NOT hand-code a winning solver or hand-play the task during environment construction —
`agent_runs` is purely advisory (`WARN`) and never blocks qualification or packaging. Actual
RL/VLA training or external agents evaluate solvability via `vidyagym play <id>/<task>`.

## Check tiers

Checks are split into three tiers plus non-gating measurements:

- **Required** (must pass for `package check` to print `OK`):
  `reset` (cold launch unless `-o attach=true`, plus `task.start_matches(state)` when defined),
  `gymnasium_api` (includes distinct observation/info buffer check), `close_idempotent`,
  `action_effect` (every control axis in a `Dict` action space responds vs `noop_action`),
  `random_signal` (finite rewards, episodes end, reward varies, and positive reward occurs —
  negative costs/penalties alone fail), `frames_change` (when pixels are provided), `schedule`
  (with `until: period`), and `game_untouched` (mandatory on cold launch).
- **Claimed** (run only when the adapter/plugin declares the capability, and then must pass):
  `reset_fingerprint` (`seeded_reset` or `deterministic`), `deterministic_trace`,
  `reset_observation`, `frame_rate`, `frame_age`, `latency`, `lockstep`,
  `fps_dependent_physics`, `parallel`, and plugin `qualification_checks`.
- **Advisory** (reported as `WARN`, never blocks unless `--require-solvable` is passed):
  `spec_drives_world`, `frames_follow_state`, `text_follows_state`, `dense_reward`,
  `agent_runs`, `decisions_matter`.
- **Measurements** (numbers only, no pass/fail):
  do-nothing return, random wins, random mean return, positive reward steps, reward term hits,
  agent best return, observe p99 ms, steps/s, seeded resets.

## When a required or claimed check fails

Fix the place the detail names, then rerun with `--only <check>` before running the full
qualification once at the end.

1. `schedule` or `frame_rate`: lower `step_hz` (`vidyagym timing calibrate`), or cap the game's
   frame rate with `timing: {fps_cap: N}`.
2. `random_signal`: fix NaN/Inf rewards, set `max_steps` so episodes end, or add a shaping term
   so the reward varies under random play.
3. `frames_change`: window capture shows a black, frozen, or wrong window.
4. `game_untouched`: the game wrote into protected directories; add runtime-only paths to
   `game_writes` or keep settings in `settings_dirs`.
5. Capability claims in `hello`: lower them to what was actually measured.

Never delete a failing test, edit `evidence/` by hand, or edit VidyaGym library files.
