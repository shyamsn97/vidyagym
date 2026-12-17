# Qualification and recorded evidence

## Attached diagnostics

On startup or reset failure, follow the `diagnostics` path in the error. The bundle
under `$VIDYAGYM_DEV_DIR/diagnostics/` (default `notes/dev/diagnostics/`) reports
the failed phase, last completed operation, elapsed time, safe reset fields and any
available log tail. `last_frame.png` is cached and can predate the reset. No frame
means none was available, not that the game rendered black.

To inspect a live episode, use `vidyagym session start <id>/<task> -o attach=true`,
`session step '<action JSON>' --repeat 2`, `session status --json`, `session reset`
and `session end`. Status reads the last observation without stepping. It includes
action definitions, named state when available, events, progress, last/repeat/episode
reward terms and explicit `debug.privileged` when supplied. Do not feed debug data
to a pixel policy. End the session before another tool takes control.

Use `vidyagym bridge check <id> --steps 10 --json` for protocol, reset and action sequencing.
Inspect `measurements`: capture backend, RGB size and changed steps, observe p99, and simulation
seconds per step where available. Identical pixels alone do not prove a stale frame. Lockstep
checks exact tick deltas, render counter progress when reported, and zero idle ticks. Only
`period` defaults to a 3 × `step_hz` FPS floor. Reuse the host it leaves running, exercise
default and override resets, then run:

```bash
export VIDYAGYM_DEV_DIR="${VIDYAGYM_DEV_DIR:-notes/dev}"
vidyagym qualify <id>/<task> --only timescale --no-validity --require-timescale -o attach=true --output "$VIDYAGYM_DEV_DIR/performance.json"
vidyagym qualify <id>/<task> --only reset,gymnasium_api,frames_change,frames_follow_state,text_follows_state,action_effect,schedule,frame_rate,frame_age,lockstep --no-validity -o attach=true --output "$VIDYAGYM_DEV_DIR/structural.json"
```

Run structural checks separately; `--only action_effect` retests controls.
Do not combine them: a failed earlier stage can skip the speed probe. In `measurements`,
`wall_speedup` compares steps/s against measured 1×, while `sim_per_wall` is game seconds
per wall second when reported. `recommended_speed` favors the lowest passing setting within
5% of peak measured throughput. Read `baseline_cost_ms` and each rung's `cost_ms` (p50/p99).
RPC and capture/resize are parts of observe; native simulation, render and state costs are
optional and can overlap host timings. Do not add them together. A failed probe means
develop at 1× and diagnose the failure, not that the package qualifies.

Compare `parity_baseline` and `parity_ladder`: `baseline_gain` compares measured
game-time rates. Check steps, clock deltas, distinct frames and `actions_match`.
A live teacher can choose different actions at different speeds. The largest
`endpoint_differences` help explain a displacement failure, not its cause.

For conditional controls, set up the same valid context for no-op and action in the package:
move before sprinting, approach before interacting, equip a ready item before use. Measure a native
speed change, objective transition or cooldown. Input echo is insufficient. If setup is unreachable,
report the missing precondition as **not demonstrated**; a required control still blocks delivery.

## Checkpoint

Save the best tested revision and results outside the package. A copy of `teacher.py` suffices only
when no other source changes. For a timed build, publish the **whole matching package** atomically
after each improvement. From the workspace root, substitute the real package name:

```bash
tar -cf "$VIDYAGYM_BEST_PACKAGE.tmp" --exclude=__pycache__ \
  --exclude='*/evidence/qualification' --exclude='*/evidence/forensics' \
  --exclude='*/bridge/bin' --exclude='*/bridge/build' vidyagym-<id> &&
  mv "$VIDYAGYM_BEST_PACKAGE.tmp" "$VIDYAGYM_BEST_PACKAGE"
```

Use this archive when `VIDYAGYM_BEST_PACKAGE` is set. Never publish a work in progress. Restore
into a clean directory, not over experimental files. Leave time to stop the host and begin verification
before the watchdog (allow at least 10 seconds for shutdown in addition to the measured handoff).

## Cold verification

Stop attached instances with `vidyagym host stop <id> --all`. Run **one** foreground command:

```bash
vidyagym verify ./vidyagym-<id> --require-solvable --require-media --require-timescale
```

*(Omit `--require-timescale` only when the engine has a documented hard wall-clock lock.)*
If `VIDYAGYM_VERIFY_REPORT` is set, append `--output "$VIDYAGYM_VERIFY_REPORT"` (and `2>&1 | tee "$VIDYAGYM_VERIFY_LOG"` when `VIDYAGYM_VERIFY_LOG` is set) so the report is written atomically and progress logs are preserved.
Always run `vidyagym verify` in the foreground and wait for it to finish — never background it, precreate, remove, or substitute the report. Read the JSON on completion. An interrupted or unsuccessful command is not a pass.

- `verify` does a clean build, live qualification, game-file restoration and package checks.
  Review each `evidence/qualification/<task>.json`, including checks, effective options and attempts.
  Require success on the named profile, honest rewards/termination and all claimed capabilities.
- When `capabilities.timescale` is `true` (or `--require-timescale` is passed), `verify` runs two checks:
  1. `timing.timescale`: climbs `(2×, 4×, 8×, 12×, 16×, 20×, 32×)` on the same seed + active actions, verifying real wall speedup, **two-sided** `Δtick/step` (`[0.95, 1.05]` for lockstep, `[0.80, 1.25]` otherwise), `Δsim_t/step` (`[0.80, 1.25]`), non-clock state displacement (`[0.60, 1.50]`), fresh coherent RGB, and clean reset back to `1×`. Records `parity_max_speed` and `parity_effective_speedup`.
  2. `validity.timescale_solvable`: runs closed-loop teacher solvability (up to 3 seeds, stopping on first win) at the parity-verified accelerated speed and climbs the parity ladder to measure `max_verified_speed`, `timescale_effective_speedup`, and `game_hours_per_wall_hour` in `measurements`.
- `--require-media` requires fresh artifacts from a scored episode. Match the selected attempt's
  seed, options, outcome and recorded step range. Label partial footage. Preserve every score even
  if capture fails; missing required media blocks delivery independently of the gameplay result.
- Do not rerun the teacher for a clip or repeat `package check`. Standalone `vidyagym forensics`
  and optional speed sweeps are separate experiments. For teacherless packages use `vidyagym play --record`
  for a trace with integrity, provenance and replay checks; it cannot replace required media.

## Visual audit

Open the referenced artifacts under `evidence/forensics/` (per-task subdirectories for multiple tasks).
Inspect `teacher_motion_strip.png` for consecutive movements and `teacher_contact_sheet.png` for
progression. Review `teacher.mp4` or extract frames around turns, combat and the outcome. Look for
smooth tracking, purposeful navigation and natural timing; flag snapping, oscillation, wall running,
blank/frozen frames or missing HUD. For multiple agents inspect `teacher_pov_grid.png` and
`teacher_multiview.mp4` for genuinely distinct simultaneous perspectives.

Use `teacher_forensics.json` aim and POV statistics as clues, not a substitute for visual inspection.
Record pass, failure or pending review in workspace notes. A requested visual standard is a delivery
gate. Repair only a concrete defect and repeat verification for changed source; editing notes alone
does not warrant another run. Report measured `reset_ms`, `step_hz`, `capture_ms` and any requested
versus achieved speed separately. Never lower a threshold to pass.
