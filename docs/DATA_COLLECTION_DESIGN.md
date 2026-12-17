# VidyaGym: agent-driven teacher and dataset collection

**Collection workflow.** A coding agent writes and tests ordinary Python policies
for a verified environment. VidyaGym runs them, records what actually happened
and measures what each policy adds. The output is a reproducible dataset and
collection script for [world models](WORLD_MODEL_DESIGN.md) and policy training.
See the [dataset implementation plan](DATASET_IMPLEMENTATION.md) for the
shared recording API, training views, worker lifecycle and Hugging Face export.

**Keep environment verification at 1×.** Make faster collection optional and
prove it preserves the data before relying on it. Ten hours means **ten hours
of accepted gameplay**, not ten hours of MP4 timestamps or GPU rental.

## 1. The user interface

Use the same coding-agent workflow as environment building: state the goal,
constraints and budget. The user should not need to invent a teacher roster.

> Use `$vidyagym-collect` on `ror2/stage`. Collect 10 hours of diverse gameplay
> for an action-conditioned world model. Include matched action branches,
> recovery and failures. Spend at most $20. Report coverage, quality and cost.

Two skills share teacher-development guidance:

- **`$vidyagym` (existing):** deliver a verified real-game environment and a
  competent default teacher. Optimize native task success at 1×.
- **[`$vidyagym-collect`](../.agents/skills/vidyagym-collect/SKILL.md):** produce the requested dataset. For world
  models, optimize coverage of *consequences of actions in context*. For behavior
  cloning, prioritize competent demonstrations. Keep the two selections distinct.

Training is a separate consumer, not a prerequisite. Return model failures
on development cases as requests for more data when those results exist.

The coding agent works **between batches**, not on every frame. Its job is to
read the game package, propose behaviors, write scripts, inspect recordings and
change the mix. The inner loop is cheap Python. Keep game-specific strategies
out of the collector. Do not change task rules, scoring or the verified default
teacher to make a collection target easier.

## 2. One policy interface

The default `teacher` is already discovered from the task package's `teacher.py`
by [the loader](../vidyagym/gym/policies/loader.py). The conventional entry point
is `make_teacher(env)`. Return a callable or an object with `act(obs, info)` and
optional `reset(obs, info)`. No subclass is required. A multiplayer policy returns
simultaneous actions keyed by agent ID. It may delegate to separate players or
coordinate a team, subject to the declared observation permissions.

**Works now**, given an installed, runnable environment:

```python
import vidyagym as vg

dataset = vg.collect(
    "ror2/stage",
    out="data/ror2-pilot",
    episodes=12,
    fps=8,
    policies={"teacher": 0.5, "noisy_teacher": 0.25, "random": 0.25},
)
```

The [collector](../vidyagym/data/collect.py) allocates whole episodes by
weight, not seconds. [Policy resolution](../vidyagym/data/policies.py) also
supports custom `policy_objects`, factory specs and checkpoints. Pass the mix
explicitly: omitting both `policy` and `policies` in Python selects random play.

**For agent-led collection**, prefer one policy per `collect()` call. Develop
candidates in the collection workspace. Keep factories in `teachers/`
beside a runnable `collect.py`. Reuse the package teacher where useful;
no subclass, registry or configuration language is required.

```python
# Pilot a candidate before spending the remaining budget.
pilot = vg.collect(
    "ror2/stage", policy="teachers/recovery.py:make_teacher",
    out="data/ror2/recovery-pilot", episodes=5, seed=2100, split="train",
    fps=8, action_repeat=1,
)
```

Retain weighted mixes for convenience. Freeze source and settings per batch.
Use 1× unless an accelerated profile has passed the checks below.
Budget limits override the requested volume. Return a usable partial dataset
and an honest shortfall if the target is infeasible.

## 3. The collection loop

1. **Inspect and preflight.** Read the manifest, task, teacher, schema, reset
   options and verification evidence. Fix development, validation and locked
   test seed groups before collecting. Qualify real input effects, camera
   ownership and timing at 1×. Stop on a broken environment.
2. **Collect a baseline.** Run short default-teacher and control-probe episodes.
   Measure reset, inference, stepping, capture, encoding, storage and invalid
   time separately. Estimate cost and completion time before scaling.
3. **Find gaps.** Ask which situations are absent, which actions always occur
   together, and which outcomes are never observed. Inspect representative
   clips as well as counters. An agent that always turns while moving forward
   provides little evidence of what either action does alone.
4. **Write candidates.** Reuse the default teacher to reach useful states, then
   change one choice. Try alternate routes, camera sweeps, waiting, interaction,
   mistakes and recovery. For a card UI, vary hover, release location, cancel
   and turn order. These are examples, not mandatory policy classes.
5. **Pilot against the incumbent.** Use comparable starts and equal budgets.
   Measure the *additional* valid transitions, new contexts and outcomes per
   dollar. Keep useful specialists even if they rarely win. Reject broken
   capture, not legitimate losses. Save rejected trials and reasons.
6. **Reallocate and repeat.** Increase the share of productive policies, retain
   a competence baseline and reserve some exploration. Account in accepted
   seconds or decisions, not just episodes. Stop at the target, a hard limit
   or a declared coverage plateau. Report remaining gaps.

### Matched branches: the highest-value control test

Reach one decision point, then collect idle, left, right and forward from that
point. Use a supported snapshot or replay the same prefix after reset. Verify
the pre-action state, camera and observable scene agree within recorded
tolerances. **The same seed alone does not establish the same start.** If replay
drifts, label the samples as unmatched. Keep useful independent trajectories.

For multiplayer, keep the other players' inputs fixed for the comparison
interval and vary one player's action. Record the whole joint action and all
requested synchronized views. Never count extra cameras as extra game hours.
Group the parent, branches, cameras and overlapping windows into one split.
Count a reused prefix once toward unique gameplay; report total recorded time
separately.

## 4. What the agent measures

Use `describe=` at recording time and `dataset.descriptors(index)` in an
agent-authored analysis script. Return machine-readable metrics and example
episode/tick references. Compare each batch to the accumulated dataset using
the same metric definitions. See the [live RoR2 example](../examples/ror2/collect_pilot.py).

- **Validity:** monotonic time and ticks, input-to-effect delay, missing
  transitions, unexpected frozen frames, stale or duplicated POVs, reset leaks,
  final observation and termination versus truncation. Static menus are not
  automatically broken; test expected changes after known inputs.
- **Coverage:** counts of controls, combinations and ordered sequences; state
  ranges, spatial regions, task phases, rare events, returns and outcomes.
  Use available schema fields and visibility masks. For pixel-only data use
  visual similarity and sampled clips, not invented state labels.
- **Conditional coverage:** count distinct effective actions and resulting
  transitions from comparable contexts. Track matched branch groups, duplicates
  and policy contribution. High input entropy, camera jitter and repetitive
  idle footage are not evidence of useful coverage.
- **Economics:** accepted time, unique transitions, bytes, wall time and cost
  by teacher and worker. For turn-based games prefer meaningful decisions and
  interaction coverage over hours spent waiting.

Once training exists, compare equal-cost dataset additions using the same
training budget and fixed development challenges. For example, if the model
fails on jumps, collect matched jump/no-jump examples and check motion error
on unseen development starts. Optimize improvement per dollar. Never use the
locked final evaluation cases to pick scripts or tune the mix.

## 5. Deferred: faster collection on one GPU

**Decision: train the [small RoR2 predictor](WORLD_MODEL_DESIGN.md#first-experiment)
on existing recordings first.** Use one game at 1× for any missing examples.
Revisit collection speed only when a measured data gap and the cost of filling
it justify the work. Neither a worker pool nor engine speedup is a prerequisite.

### One GPU is not one game instance

A worker owns one independent match, not one camera. Multiple game processes
can share a GPU if the game and launcher permit it and there is enough VRAM,
CPU and rendering capacity. Each process duplicates assets and engine overhead.
Two players in one match are still **one** worker. Concurrent RoR2 matches on
one GPU have not been demonstrated.

The [local host](../vidyagym/runtime/host/local.py) keys capture and input by
game and port. The RoR2 bridge accepts `VIDYAGYM_BRIDGE_PORT` and runs in the
background. Separate ports alone are insufficient: the
[launcher](../vidyagym/runtime/launch/game.py) defaults to `allow_multiple=False`,
Steam client launches reject an already running copy, and the
[Proton prefix](../vidyagym/runtime/launch/launchers.py) defaults to one per
game, not per worker. Respect single-instance restrictions. Where supported,
isolate each worker's writable files, prefix, saves, input, capture, bridge and
shutdown. Verify that resetting or stopping one does not disturb another.

### How to choose a profile later

Start with one worker at 1×. On the same GPU, try two and then four at 1× only
while useful throughput rises. If acceleration passes the tests below, compare
one at 2× and two at 2×. Use the same game-time cadence, resolution, views and
policy mix. Record peak VRAM, CPU load, dropped frames and reset overhead.
Prefer the simplest passing profile with the best **accepted game hours per
GPU-hour**. Four workers sharing one GPU for one hour cost one GPU-hour, not
four. Only consider additional GPUs after measuring the single-GPU limit.

**Measure with recording enabled.** The relevant rate is
accepted game seconds divided by elapsed wall seconds, including resets,
encoding, rejected clips and retries. For independent workers measured under
the intended concurrent load:

```text
aggregate rate = sum(accepted game seconds per wall second per worker)
remaining wall hours ≈ remaining accepted game hours / aggregate rate
estimated compute cost ≈ wall hours × total hourly price of active hosts
```

For ten hours, one ideal 1× instance needs ten hours. Four independent 1×
instances need 2 h 30 min ideally, or **3 h 7 min 30 s** at 80% useful time.
Two workers each sustaining 2× with the same usable fraction take just as long.
These are planning examples, not RoR2 benchmarks. Add startup and finalization
time and storage costs. Four rented hosts can reduce latency without reducing
total compute cost.

### Independent optimizations

1. **Remove overhead.** Keep a warm host, shorten verified resets, measure
   capture stalls and overlap encoding/writes where safe. Use bounded queues;
   do not silently drop frames. For turn-based tasks, step on readiness when
   supported rather than recording long waits.
2. **Parallelize independent episodes at 1×.** Benchmark one, then two workers
   before scaling. Isolate game instances, input, displays, save data and output
   shards. Give each worker disjoint episode IDs and seed groups. Never let
   independent collectors append concurrently to the same dataset manifest.
   Merge validated shards once. More workers can hurt if rendering saturates.
3. **Offer accelerated simulation as a separate collection capability.** Prefer
   advancing a fixed number of native ticks per observation without wall-clock
   sleeps. Otherwise test supported engine timescales. Never require acceleration
   for a valid environment. Leave normal play, verification and final transfer
   tests at 1×. A new bridge capability is separate environment work.

### What counts as genuine speedup

The same game-time interval must contain the same opportunities to act and
observe. At 8 decisions and 8 captures per game second, a true 4× worker must
deliver **32 decisions and 32 fresh captures per wall second** while playing.
Running physics four times faster but still sampling eight times per wall
second changes the task to 2 Hz. Frame skipping, larger action repeats and
retiming an MP4 are not equivalent to acceleration.

Store both `sim_t_s` (authoritative engine time or verified fixed-rate ticks)
and `wall_t_s` (monotonic host time), plus control application and capture
ticks. Compute training `dt`, teacher timers and action durations in game
time; compute cost and throughput in wall time. Keep requested and achieved
speed separate. If the simulation clock cannot be established, stay at 1×.

**Current gap:** [RecordVideo](../vidyagym/data/recorder.py) stamps `t_s` from
`time.monotonic()`; [episode_dt](../vidyagym/data/windows.py) differences those
timestamps for training. Do not mix accelerated runs into that path until the
clock source is explicit in both writer and reader. The tested RoR2 G2 bridge
declares `timescale: false`; it has no qualified accelerated profile.

### Admission test for each faster profile

- Establish repeated 1× baselines with recording on. Use the existing
  [timescale check](../vidyagym/gym/qualification/timing.py) and
  [forensics sweep](../vidyagym/gym/qualification/forensics.py) as initial
  probes, not certification. Start with 2× before trying higher speeds.
- Compare matched input traces at equal **game times** on multiple seeds, then
  run closed-loop teachers. Predeclare tolerances from 1× variation. Check
  motion, control latency, timers, events, rewards, terminal outcomes, frame
  cadence, view synchronization and reset back to 1×. Include a sustained run
  with the actual resolution, worker count, POVs and encoder.
- Accept only if behavior stays within tolerance and useful throughput improves.
  Save the profile with game/bridge revision, hardware, capture settings and
  evidence. Recheck after changes. Quarantine suspect shards and fall back to
  the last passing profile on drift. Do not lower the quality bar to hit quota.

## 6. Deliverables and implementation order

Each run should leave the runnable collection script, exact teacher sources and hashes,
trial log, resumable shard manifest, accepted dataset, rejection log, coverage
report, representative clips and cost summary. Per episode, save the policy
tag and revision, agent assignments, environment and schema versions, seeds,
reset options, split, parent/branch point, timing profile and quality flags.
Keep any privileged teacher inputs separate from policy-visible observations.

Build in this order:

1. **Single-worker pilot:** reuse `collect` and `policy_objects`; add analysis,
   provenance and grouped splits. Prove two policies produce distinct native
   effects and that rerunning the script preserves split membership.
2. **Collection skill:** add the agent instructions and share teacher guidance
   with build. Demonstrate that a new candidate closes a measured coverage gap
   without editing the library or changing the verified default teacher.
3. **Scale:** add resumable independent shards, budget enforcement and measured
   parallel throughput. Add dual clocks and per-game acceleration qualification
   before admitting any accelerated data.
4. **Close the loop:** use development failures from training to guide the next
   collection round. Evaluate the final result on untouched real 1× cases.
