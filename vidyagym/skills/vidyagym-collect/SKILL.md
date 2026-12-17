---
name: vidyagym-collect
description: >-
  Collects diverse real-game trajectories from a verified VidyaGym environment.
  Use for teacher demonstrations, coverage analysis, policy imitation data,
  interventions, or action-conditioned world-model datasets.
---

# Collect a VidyaGym dataset

Deliver usable recordings, rerunnable Python, teacher sources, a coverage
report and the actual cost. Work between bounded batches. The game loop runs
ordinary Python, not a coding agent per tick.

## Establish the contract

- Identify the requested game/task, data purpose, accepted volume, host and
  spend/time limits. Resolve material uncertainty before renting resources.
  Never publish a dataset without explicit authorization.
- Install the verified package on the current GPU host with
  `vidyagym install ./vidyagym-<id>` (never nest deployments; without a local
  GPU/display, use `vidyagym deploy up`, `run`, `sync` and `down` as in build).
- Read the package, teacher, native observations, privileged info, action
  schema, timing and qualification evidence (`max_verified_speed`). Use the
  [build workflow](../vidyagym/SKILL.md) if the environment needs repair.
  Use `speed=max_verified_speed` when `capabilities.timescale` passed
  verification (otherwise `1.0`). Check valid controls, freshness, resets and
  actual game-hours per wall-hour with recording enabled.
- Record `VIDYAGYM_DEADLINE_EPOCH` when set and leave time to merge, validate
  and stop the host before the deadline. Reserve disjoint seed families before
  rollout. Group branches and views. Never tune on validation or final
  evaluation starts.

## Measure a baseline

Start **one** warm game host (`vidyagym host launch <id>`, then pass
`env_options={"attach": True}` to `vg.collect` or reuse one `with vg.make(...)`
instance) so batches do not pay repeated cold launches.

Write `collect.py`, `analyze.py` and any `teachers/` beside each other in
the collection workspace, outside the verified package. Save data separately
under `runs/` and publish the merged snapshot to `dataset/` (or the requested
output path). For example, on an installed RoR2 game host:

```python
import vidyagym as vg

ds = vg.collect("ror2/stage", policy="teacher", episodes=3,
                split="train", seed=3100, fps=8, action_repeat=1,
                env_options={"attach": True}, out="runs/ror2/baseline")
ds.validate().raise_for_errors()
print(ds.summary())
```

Choose a few **game-specific** coverage dimensions using the exposed state,
actions and events. For each, define an opportunity, observable effect and
quality check. Use `describe=describe` to compute small scalar descriptors
from `step.obs`, `step.info`, `step.action`, `step.next_obs` and `step.next_info`
before flattening. Read `ds.descriptors(index)` without decoding a video.
No visual encoder required. Compare event counts and rates, not just key
frequencies. Inspect representative clips, losses, outliers and duplicates.

## Fill gaps

1. Follow [shared teacher development](../vidyagym/references/teacher-development.md).
   Reuse the default, compose behaviors or implement independent factories.
   Try different supported starts, routes and decision strategies. Change
   one thing per comparison. Do not prescribe a fixed number of teachers.
2. Run `vg.collect(..., policy="teachers/recovery.py:make_teacher", ...)`
   in a fresh root. For custom interventions use `with vg.record(env, out=...)`
   and log who controlled each interval. Keep the submitted controls intact.
3. Compare marginal coverage on comparable development starts, native
   outcomes, motion quality and useful decisions per dollar. Keep a candidate
   only if it addresses a measured gap. Reallocate the next batch based on
   evidence. On a plateau change strategies or report the shortfall.
4. For BC prioritize competent, observable decisions, not arbitrary variation.
   Exclude injected errors; review recoveries separately. For dynamics keep
   valid novel actions and failures. Never mistake student requests for
   teacher corrections. Keep privileged fields out of the actor.

## Scale and return

- Specify one target per batch: `episodes`, `decisions` or `hours` (true
  game-simulation hours from `t_s`; `wall_t_s` and `achieved_speed` are logged
  separately for cost accounting). Pass `speed=<verified_speed>` to `vg.collect`
  when `max_verified_speed > 1.0`. Set bounded caps and enforce the overall
  deadline externally. Account for reset, encoding, rejected footage, retries
  and handoff. Do not count duplicate prefixes or multiple POVs as new gameplay.
- Use `resume=True` from the first call for restartable shards. Parallel
  calls require an importable policy and distinct `worker_options` for
  independently qualified game slots. Never share writable saves, displays,
  ports, manifests or input. More workers do not provision GPUs.
- `vg.Dataset.merge(batches, out=..., reviews=...)` creates a new snapshot.
  Annotate reviewed `[start, stop)` decisions with stable episode ID, label,
  source and review revision. Never infer expert quality from `policy_tag`.
  Validate the result and report accepted volume, gaps, rejected runs,
  sample references, total cost and script revisions in `REPORT.md`. Stop any
  attached game host (`vidyagym host stop <id> --all`) and any hosts you
  provisioned. Example review:

```python
review = dict(episode_id=ds.episodes[0]["episode_id"], start=0, stop=16,
              label="expert", source="teacher", review_revision="review-v1")
# Only after reviewing those exact decisions:
snapshot = vg.Dataset.merge([ds], out="runs/ror2/approved", reviews=[review])
snapshot.validate().raise_for_errors()
```
