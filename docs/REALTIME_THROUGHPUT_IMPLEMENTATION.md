# Enforcing real-time throughput in VidyaGym

**Status: proposed.** The new option, report fields and checkpoint rules below are not
implemented. This extends the [timescale parity plan](TIMESCALE_PARITY_AND_MAX_SPEEDUP.md).

**Decision:** VidyaGym owns the workload, clock, comparison, verdict and checkpoint.
The agent owns the bridge and experiments. Engine-specific optimizations are hypotheses,
not requirements. A build can miss a target; it must never claim it met one without evidence.

## 1. The problem to reproduce

The stopped RoR2 Opus build (`ror2-opus-1215-2204`, `build.roJt6RxB/forensics_stage_v3`)
used 5 decisions per game second and 12 native ticks per decision. Its `performance.json`
reported:

- Requested **1×**: 0.832 game seconds per wall second.
- Requested **4×**: 1.385 game seconds per wall second, or 1.666× the baseline.
- Requested **8×**: 1.378 game seconds per wall second. No gain in this sample.

Each probe ran 12 decisions (2.4 game seconds). Tick and simulation-time ratios matched,
but the probe did not establish that the teacher issued identical inputs. The separate
4× teacher trial ran 310 decisions: 62.0 game seconds in 48.36 wall seconds, **1.28× real time**.
These numbers answer different questions.

In this bridge, `DoAct` waits two Unity updates for input, advances ticks, then waits
only if the action finished before `ticks × fixed_dt / speed`. At 4× the budget is
50 ms; at 8× it is 25 ms. `AdvanceTicks` alone took about 68–69 ms at both settings.
It measures elapsed time across Unity frames, not isolated physics CPU time. Observation
also waits for a main-thread update. Raising the speed parameter cannot remove that work.
This explains the observed plateau, not a hardware limit.

## 2. Public contract

Add **one optional value**, `min_realtime: float | None = None`, to `qualify` and `verify`.
Expose it as `--min-realtime X` on those existing commands. Accept finite positive
numbers only. Do not add a benchmark command, an engine selector or per-game defaults.

```bash
# Proposed: measure the running host independently of controls and teacher solvability.
vidyagym qualify ror2/stage --only timescale --no-validity -o attach=true \
  --min-realtime 4 --output "$VIDYAGYM_DEV_DIR/performance.json"

# Proposed: rerun the test from the cold package, alongside the existing delivery gates.
vidyagym verify ./vidyagym-ror2 --require-timescale --min-realtime 4 \
  --require-solvable --require-media --output "$VIDYAGYM_VERIFY_REPORT"
```

- `--require-timescale` keeps its existing meaning: acceleration with parity, plus
  accelerated teacher solvability when validity runs. It does **not** guarantee 2× real time.
- `--min-realtime 4` requires at least four measured game seconds per wall second on
  **one rendered environment**, at the specified task, profile and cadence. A naturally
  fast 1× setting can satisfy it. It does not by itself require a teacher or a speed lever.
- With both options, both requirements must pass. Without a target, keep the existing
  short probe and acceptance rules. Reject `--only` selections that omit `timescale`
  when a target is supplied.
- A target applies to every selected task, using its effective verification options.
  A configured or shortened task cannot establish a result for a different default profile.
- The target is for the environment stepping loop. A teacher win, sustained teacher
  throughput, reset-inclusive throughput and aggregate throughput across workers are
  separate claims. Never label a replay result as any of them.

The first release enforces absolute targets for rendered **lockstep** environments
with a verifiable simulation clock. Keep `period` and `ready` diagnostics available;
return `unproven` for an explicit absolute target until their observation alignment
and clock semantics are supported. Do not silently skip a required target.

## 3. Measure the same work

Extend `TimingChecks.timescale()` and `_run_speed_probe()` in
[`timing.py`](../vidyagym/gym/qualification/timing.py). Keep the existing ladder.
Separate **discovery** (cheap, selects candidates) from **confirmation** (decides the target).
Use the same replay function for both. The controlled path below runs when a target is set;
the existing short probe alone is never sufficient evidence for a target.

### Freeze the workload before comparing speeds

1. Pin task, scene/reset options, seed, active agents, controls, action encoding,
   decision rate, ticks per decision, observation mode, POVs and delivered RGB shape.
   Record the host, GPU, game build, bridge revision, capture backend, window size and
   launch arguments. Do not run another client against the game during measurement.
2. On a disposable 1× reset, collect an active action sequence once. Use the package
   teacher if available, otherwise a seeded legal-action sampler. Freeze the actual
   encoded actions sent to `env.step`, including agent keys. Copy mutable buffers.
   Store canonical wire actions and their SHA-256 in the development directory.
3. Reset again for the **timed 1× replay**. All settings, including 1×, replay the same
   sequence from the same start. No teacher calls, sampling, fallback actions or
   padding in a timed replay. Reject mismatched initial fingerprints where available;
   otherwise compare declared native start facts. A seed alone is not proof of a match.
4. Reuse the frozen workload across candidate revisions. If the action schema or
   workload changes, start a new comparison and remeasure the incumbent. Cold verification
   creates its own workload; it never trusts development results as evidence.

### Time and validate each replay

- Start with four identical warm-up actions after reset. Inspect their correctness but
  exclude them from throughput. Use 12 measured decisions for discovery and 60 for
  confirmation. These are proposed constants, not new user-facing knobs. Generate
  enough actions for the full run; discovery uses a prefix.
- Use a monotonic host clock immediately before the first measured `env.step` and
  after the final matching observation is materialized. Include action dispatch,
  game work, waiting, observation RPC, capture, resize and normal Python step overhead.
  Prepare inputs before timing; defer expensive analysis and disk writes. Do not
  encode video during the fixed-input test. Record reset and warm-up costs separately.
- Read `sim_t` and `tick` at the warm-up boundary and after **every** measured step.
  Require finite, increasing native game time and exactly `ticks_per_step` new ticks
  each time. Check that tick count, native fixed timestep and elapsed game time agree
  within clock precision. Never manufacture game seconds from requested speed,
  configured `step_hz`, host sleep, or a counter incremented on receipt of an action.
- Require the full action count and digest, valid rewards, matching action sequence
  and epoch, coherent RGB for every required POV, and advancing native state.
  Keep existing two-sided displacement and frame-freshness checks; compare motion
  over short windows as well as endpoints. Check native events or task progress where
  meaningful. A static scene needs independent frame freshness evidence, not fabricated
  pixel changes. A missing clock, empty workload or inconclusive progress is not a pass.
- An early terminal, truncation, timeout or missing frame invalidates the comparison.
  Do not compare shorter runs or retry only slow samples. Use another predeclared
  workload for short tasks, or report insufficient evidence. Always restore 1× in
  `finally`; a failed restore invalidates the recommendation.

The clock must originate in the game. A game clock derived from a native tick counter
is useful but not an independent second signal. Record that provenance and cross-check
gameplay. This test detects specified regressions; it cannot prove arbitrary bridge
telemetry truthful or every future trajectory equivalent.

## 4. Decide the result

Compute from raw totals, before rounding:

```text
realtime       = (sim_end_s - sim_start_s) / elapsed_wall_s
steps_per_s    = measured_decisions / elapsed_wall_s
baseline_gain  = realtime_at_setting / realtime_at_1x
budget_ms      = 1000 / (step_hz * min_realtime)    # fixed cadence, diagnostic only
```

At 5 Hz, a 4× target requires 20 decisions/s on average. Do not infer a pass from
median step latency, a requested multiplier, or a slow baseline. Keep the existing
`wall_speedup` (steps/s ratio) distinct from `sim_per_wall` (absolute real time).

1. **Discover.** Try 1× and supported settings in `PARITY_SPEED_LADDER`. If the
   bridge has no speed lever, test 1× only. Keep parity, relative acceleration and
   target status separate. A plateau is a search stopping rule, not a parity failure
   or proof of a global maximum. A failed 2× acceleration check must not erase the
   measured 1× result. Among comparable settings prefer the lowest within 5% of the
   best measured rate **that meets the requested floor**, if any.
2. **Confirm.** For an explicit target, run three paired 1×/candidate replays of
   60 measured steps each. Alternate order to reduce warm-up bias. If the selected
   setting is 1×, run it once per pair. Require all runs to pass parity and all three
   candidate rates to meet the floor. Report the minimum, median and individual rates.
   A cheaper discovery sample cannot confer a pass. A failed confirmation may trigger
   a new optimization experiment, not selective removal of runs.
3. **Bound the cost.** Estimate remaining time from measured reset and step costs.
   Respect the build cutoff and verification reserve. If a full confirmation cannot
   finish, report `unproven` with counts and reason. Reserve enough time for fresh
   cold confirmation too. Never reduce the sample size silently.
4. **Report.** `met` means all required evidence passed. `missed` means valid
   confirmation measured below target. `unproven` means missing or invalid evidence.
   Both `missed` and `unproven` fail a required target. `not_requested` makes no claim.
   Keep the fastest usable diagnostic setting visible even on a miss; do not call it
   verified. No verified recommendation survives a parity or restore failure.

For the stopped run, the human-readable discovery line should have been:

```text
Requested 4× | measured 1.385× real time | 1.666× baseline | 6.93 steps/s
Parity passed on 12 steps | 4× target not demonstrated | confirmation absent
```

## 5. Wire the verdict into the existing workflow

- **CLI and API:** thread `min_realtime` through `vidyagym/cli/run.py`, `vidyagym/run.py`,
  `run_qualification`, `Qualification` and `TimingChecks`. Do not forward it as an
  adapter reset option. Keep it out of the game profile and record it as a requirement.
- **Checks:** make the requested target a required verdict in the existing `timescale`
  check, including `--only timescale`. Preserve component results before raising `Fail`.
  A skipped or blocked check must not turn a required target into success. `verify`
  must recompute it on the cold host and propagate failure through each task and top-level `ok`.
- **Evidence:** extend `QualificationReport.measurements` with `throughput` containing
  `version`, `target`, `status`, `reason`, `workload_sha256`, `clock_source`,
  `selected_speed`, `discovery`, `confirmation` and `restore_ok`. Each sample records
  seed, action digest, requested speed, step count, tick and sim-time deltas, wall
  seconds, rate, parity details and existing `cost_ms` summaries. Bind reports to
  `QualificationIdentity`, the workload and the host. Keep old fields readable.
  Old reports cannot satisfy a new requirement.
- **Display:** in `vidyagym/checks.py`, lead with absolute real time and the floor.
  Label the multiplier as *requested* and speedup as *relative to baseline*. Print
  missing evidence explicitly. Show p50/p99 for `act`, `observe`, `observe_rpc`,
  `capture_resize` and `decision`; retain optional native timings. They overlap.
- **Teacher:** keep `validity.py` responsible for closed-loop solvability. Report
  actual per-episode `Δsim_t / wall_s` when available, as development `forensics`
  already does. Label `steps/s ÷ step_hz` as an estimate, never gate on it. Continue
  recording losses. In `forensics.py`, invalidate cached recommendations on a changed
  bridge, game, cadence, capture profile or host; never consume stale or failed evidence.
- **Build:** forward an optional `VIDYAGYM_MIN_REALTIME` through `vidyagym/deploy/remote.py`
  to `examples/deploy/build-env.sh` and the automatic benchmark in `vidyagym/cli/run.py`.
  Pass it to attached preflight and both normal and fallback verification. Before
  accepting a report, check that every expected task recorded the requested floor
  and `met`, not just `ok: true`. Missing or weaker requirements must fail the build.
  Update both copies of the VidyaGym skill. No global 4× default.

## 6. Optimize without losing a working package

Run the speed diagnostic as soon as reset and stepping work, independently of control
checks. The agent can record a baseline even when the target is missed. Before spending
the remaining budget on teacher tuning, confirm the target or record the blocker and
best measured rate. A missed target does not waive controls, solvability or media.

VidyaGym should retain one performance checkpoint under the build directory, separate
from the existing teacher-selected `best.tar`. Have the attached `qualify` path in
`vidyagym/run.py` evaluate promotion only in a build workspace with a requested target.
Match the independent structural and performance reports by source, installed artifacts,
task, host and profile, regardless of which finishes first. After a comparable candidate passes
parity and structural checks, archive its matching source, manifest and report with
checksums. Publish atomically. Prefer target attainment, then higher confirmed median
throughput; keep the incumbent on ties or gains below 5% unless the candidate newly
meets the target. Never promote a broken control, stale frame or weaker task.
Start teacher tuning from the selected package. Recheck performance after any change
to the bridge, launch settings or observation path. Cold verification remains authoritative.

### Engine playbooks belong in the skill

Use [Unity](../.agents/skills/vidyagym/references/engines/unity.md) as the first
playbook. Once inspection identifies the engine, the agent reads the relevant
reference before designing the step loop and revisits it if the speed ladder stalls.
The reference ships with the skill; it needs no `--engine` option, engine registry
or runtime detection. The benchmark and acceptance criteria stay the same.

Write each entry as **measured symptom → one experiment → correctness checks**.
Record the game, engine version, hardware, workload and before/after rates in
`NOTES.md`. Keep unisolated changes labeled as hypotheses. Add references for
other engines only when there is a concrete experiment to reuse. Never promote a
game's launch arguments to global defaults.

The playbook can improve the agent's first implementation; only the measured gate
can enforce a performance target. The playbook is available now, the gate is proposed.

### First experiment: RoR2 on one L4

Use the recovered Opus package as the baseline and the archived `stage_out_1215_lean`
bridge as a reference. Its notes report **4.58× real time** at requested 12× on a
24-step fixed-input test. That is a lead, not an apples-to-apples result.

Keep the scene, seed, difficulty, equipment, 12 ticks, 5 Hz, HUD, observation shape
and input sequence fixed. Rebuild and restart cleanly for launch changes. Test one
change at a time against the retained incumbent:

1. Serve the completed post-render state snapshot without waiting for another Unity
   `Update`. Verify action sequence, tick, frame correspondence and exactly-once events.
2. Instrument the two frozen input updates. Remove a wait only if movement, look,
   button edges and conditional controls still take effect on the intended tick.
3. Test `-job-worker-count 1`, then `-force-gfx-direct` independently. Record actual
   launch arguments. Try the combination only after measuring each.
4. Test a smaller render window as a separately labeled profile. Do not compare a
   lower-quality observation as an equivalent win. Recheck HUD readability and motion.

Measure queue wait, input handling, fixed-update work, render/present and deliberate
pacing separately in the bridge. Do not label a coroutine's entire elapsed time as
physics. Re-run the winning configuration on another seed and a full recorded teacher
episode to expose later-game load. Report those results separately from the gate.

## 7. Implementation order and acceptance tests

1. **Replay and metrics** — `tests/test_forensics.py`, `tests/test_timing.py`.
   Use a fake monotonic clock and a stateful teacher. Assert the teacher runs only
   during action collection; every timed rung receives identical per-agent actions.
   Reject dropped ticks compensated later, missing clocks, stale POVs, early exits,
   changed start state, fake speedups and failed restoration.
2. **Target and reporting** — test the CLI, runner and cold `verify`. With 60 steps
   and 12 simulated seconds, 3.000 wall seconds passes 4×; 3.001 fails even if printed
   as 4.00. A fast median with one below-target repeat fails. A 4× request delivering
   1.38× fails a 4× target. Missing confirmation fails. Existing no-target callers
   keep their behavior. A teacher win cannot override a miss, or vice versa.
3. **Harness and retention** — `tests/deploy/test_build_env.py`. Cover both harnesses,
   fallback verification, missing or mismatched targets, expired budgets, stale
   recommendations, interrupted archive publication and slower or invalid candidates.
   Confirm that development videos never satisfy cold media requirements.
4. **Live validation** — run the controlled RoR2 experiment only after offline tests
   pass and GPU time is authorized. Deliver the workload, per-run timings, retained
   package, videos and cold verdict. A reproducible miss with an identified bottleneck
   is an honest experiment result, not a successful performance qualification.
