# VidyaGym datasets: collect once, train two ways

**Implementation and acceptance criteria · 2026-12-14 · first integration: `ror2/stage`**

One recording should answer both “what did the teacher request when it saw
this frame?” and “what happened next?” Store the episode once. Build two
different training views over it. A dataset downloaded from Hugging Face
should work exactly like a local one, without installing the game, importing
the teacher, or converting to a model-specific format.

**Decision:** extend [`VidyaDataset`](../vidyagym/data/dataset.py). Export
`vg.Dataset` as an alias of the same class. Do not create a second dataset
hierarchy, policy registry, collection DSL, or agent runtime. A dataset is a
collection of episodes, not a PyTorch minibatch and not a trainer.

## 1. The public API

With an installed environment and a runnable game host:

```python
import vidyagym as vg

ds = vg.collect(
    "ror2/stage", out="data/ror2/pilot", policy="teacher",
    episodes=4, seed=1100, split="train", fps=8, action_repeat=1,
)
print(ds.summary())
episode = next(ds.iter_episodes(load_video=True))
assert episode.n_obs == episode.n_transitions + 1
```

`vg.Dataset` and `vg.VidyaDataset` name the same reader. Always specify the
policy: the legacy Python default is random. The new single-policy path
defaults to `train`. Existing `policies={...}` mixes still work.

**Try it offline.** Run `python -m examples.ror2.shared_dataset --out runs/ror2/vla_demo`
with the local G2 recordings, training dependencies and FFmpeg. The example
materializes one immutable episode with `select([9], out=...)` (stored index,
not row position), and saves both checkpoints and `metrics.json`. On 184
decisions the small RGB CNN's training loss went from 11.20 to 10.53 over
12 epochs. A 64×128 TAESD latent predictor went from 0.781 to 0.289 mean
MSE (first vs last ten of 100 updates). These are pipeline checks on
`labels="recorded"`, **not** expert approval, a VLA score or gameplay evaluation.

For a separate **frozen SmolVLM2-256M** head fit, add `--vla-device mps`
(or `cuda`/`cpu`) with the VLA dependencies installed. On the same G2
episode the local centered, single-frame head matched all 184 button sets
and 46 changes after 600 updates. Mean absolute yaw/pitch errors were
0.151°/0.071°. Shuffling features reduced exact matches to 61/184; constant
features produced 24/184. This measures memorization, not generalization.
On this Mac feature extraction took 29.11 s in batches of four for 23 s
of gameplay, so this is not evidence for live 8 Hz control. `read_clip(ds, ...)`
requires a contiguous, fully reviewed train episode unless explicitly opting
into `labels="recorded"`.

**Different-seed probe:** `--vla-device mps --probe-episode 10` trains on
seed 110 and scores seed 111 without updates. The adapter matched 23/184
button sets and 6/32 changes, with yaw/pitch MAE 6.26°/2.06°. Repeating the
previous recorded request matched 151/184 and 0/32 changes. This is another
unreviewed development recording (tagged `idle`), not a held-out expert or
live benchmark. Episode 8, tagged `teacher`, failed the control audit because
`alt` was non-neutral. Episode 9 had zero `e`, `shift` or `q` requests.
Collect and review actual interaction opportunities before scaling BC.

**Try it live.** `python -m examples.ror2.collect_pilot --out runs/ror2/vla_live`
uses a warm game for one baseline and one controlled deviation, then validates
and merges them. Review `coverage.json` before spending on a larger batch.
The first Modal L4 attempt found the owned game and installed the adapter,
but timed out after 400 seconds with no committed episodes. No live coverage
gain is established. The pilot now prints stage markers and periodic stack
traces so a subsequent launch can isolate the stall.

**Larger jobs.** The collection agent writes ordinary Python. One call runs
one policy for a bounded batch. The examples below assume agent-authored
`teachers/recovery.py` and `analyze.py`. Each output should be a new root.

```python
from pathlib import Path
import vidyagym as vg

root = Path("runs/ror2/collection_01")
common = dict(fps=8, frame="640x360", action_repeat=1, split="train")

baseline = vg.collect(
    "ror2/stage", policy="teacher", episodes=12, seed=1100,
    out=root / "baseline", **common,
)
# After inspecting baseline coverage, the agent develops and pilots a variant.
recovery = vg.collect(
    "ror2/stage", policy="teachers/recovery.py:make_teacher",
    hours=0.5, resume=True, seed=2100, out=root / "recovery", **common,
)
validation = vg.collect(
    "ror2/stage", policy="teacher", episodes=8, seed=6100, split="val",
    fps=8, frame="640x360", action_repeat=1, out=root / "validation",
)

# Agent-authored analysis, not a VidyaGym model or a built-in success rule.
from analyze import review_demonstrations

batches = [baseline, recovery, validation]
reviews = review_demonstrations(batches)
ds = vg.Dataset.merge(batches, out=root / "dataset", reviews=reviews)
ds.validate().raise_for_errors()
print(ds.summary())
```

The seed ranges illustrate the intent, not a reservation mechanism. Preassign
nonoverlapping seed pools before scheduling variable-length jobs. Keep final
evaluation seeds outside this dataset. For two qualified, isolated game slots,
pass `workers=2, worker_options=[slot_a, slot_b]` with distinct adapter
option dictionaries. Use an importable policy, a pickleable descriptor and
a guarded `if __name__ == "__main__":` entry point. This does not provision GPUs.
Start with `resume=True` to keep a restartable plan even for a single slot.
Repeat the identical call to resume. Do not change the game or dependencies
under a live plan. Use a fresh root for a changed experiment.

`reviews` is optional. The collection script supplies records keyed by stable
episode ID with half-open decision intervals, e.g. `{"episode_id": "…",
"start": 20, "stop": 64, "label": "expert", "source": "teacher",
"review_revision": "…"}`. The writer checks bounds, validity, provenance
and conflicting labels, then stores annotations without copying frames.
Freeze the review criteria on development data before applying them to
validation. Without reviews, dynamics training can still proceed; asking
for expert samples with none available must produce an actionable error.

```python
# Same snapshot, no second export. No window construction in application code.
from vidyagym.train import VidyaPolicy
from vidyagym.train.wm import ImageCodec

policy = VidyaPolicy.from_dataset(ds, device="cpu")
policy.fit(ds, epochs=5)  # reviewed expert intervals only
codec = ImageCodec.from_pretrained((64, 128), revision="614f76814bbe30edbe2e627ace1c2234c81a2c0e")
wm = vg.world_model("predictor", ds, codec, dim=64, heads=4, layers=2, context=8)
wm.fit(ds, cache=root / "latents", steps=100)
```

Only custom training loops need the lower-level views:

```python
from vidyagym.train.dataset import PolicySamples
from vidyagym.train.wm import TransitionWindows

ds = vg.Dataset(root / "dataset")
bc = PolicySamples(ds, split="train", agent="agent_0", history=4,
                   labels="expert", inputs=("pixels",))
wm = TransitionWindows(ds, cache=latent_cache, config=wm_config,
                       split="train", length=16)
```

`PolicySamples` is new. `TransitionWindows` already exists; `latent_cache`
and `wm_config` come from the chosen image codec and world model. The codec
must include the reset observation. Neither view owns the original files.
Not every episode or decision is appropriate for both views.

## 2. Object boundaries

Use composition. Create an object when it owns state, a lifetime or an
invariant. Keep `collect()` and `record()` as small entry points.

- **`PolicyAdapter`** ([policies.py](../vidyagym/data/policies.py)) normalizes
  an existing policy to `reset(obs, info)` and `act(obs, info)`. Share this
  adapter with rollout consumers; don't require game authors to inherit it.
  Resolve `teacher` via [package discovery](../vidyagym/gym/policies/loader.py)
  and custom factories via `module:factory` or `file.py:factory`. Normalize
  supported call signatures once, not by retrying a policy after an internal
  `TypeError`. A worker constructs its own instance against its own environment.
- **`Rollout`** ([rollout.py](../vidyagym/gym/rollout.py)) drives one episode.
  Extend it to forward reset options and share the policy lifecycle with
  collection. Keep repeat/delta splitting in the action-selection adapter.
  Verification retains its scored-episode observer and its own acceptance
  rules. Recording must not cause a second teacher playthrough.
- **`RecordVideo`** ([recorder.py](../vidyagym/data/recorder.py)) is the
  Gym wrapper behind `vg.record()`. It sees the exact observations,
  actions and results at the step boundary. It owns **one active episode**,
  delegating encoding to the existing `VideoEpisodeRecorder`. No policy
  selection, scheduling or training logic.
- **`DatasetWriter`** (new, `data/writer.py`) is the single writer for a
  root. It validates episode files, commits their metadata and finalizes
  train-only statistics. Both the wrapper and merge path use it. Move writing
  out of `Dataset` gradually; preserve existing `finalize()` as a compatibility
  entry point for writable, unfiltered v2 roots.
- **`Dataset`** ([dataset.py](../vidyagym/data/dataset.py)) is the read
  interface. It owns a manifest and lazy episode lookup, not a running game,
  worker pool or model. `len(ds)` counts episodes. Reading metadata, summaries
  or statistics must never mutate a snapshot. Keep `EpisodeData` as the
  typed, NumPy-backed result of reading one episode.
- **`PolicySamples`**, **`TransitionWindows`** and **`JointWindows`** own
  sampling, masking and model-facing shapes in their respective training
  paths. They compose a dataset. No `PolicyDataset` and `WorldModelDataset`
  storage subclasses. Keep Torch, Transformers and Hub clients out of the
  base import path.

The two small entry points should reduce to the same wrapper and writer.
`collect()` drives `Rollout` over the wrapper. A custom loop can drive the
wrapper directly. Do not also attach a second dataset observer.

```python
# Here the caller owns the game and can reuse it.
env = vg.make("ror2/stage", fps=8)
try:
    with vg.record(env, out="data/custom", fps=8) as rec:
        rec.begin_episode(policy="hybrid", split="train", start_family="run-3100")
        obs, info = rec.reset(seed=3100)
        controller.reset(obs, info)
        for _ in range(960):
            action = controller.act(obs, info)
            obs, reward, terminated, truncated, info = rec.step(action)
            if terminated or truncated:  # scalar endings in this example
                break
    ds = rec.dataset
finally:
    env.close()
```

For keyed endings use the match-wide `__all__` flag. Closing a recording
context finalizes its writer, not a caller-owned game. `collect(env_id, ...)`
owns and closes the game it creates. This is dataset recording, distinct from
`vg.make(..., record=True)` for integrity/replay traces. Keep `TraceDataset`
working; don't change trace semantics to implement dataset collection.

## 3. Two skills, one teacher contract

The [build skill](../.agents/skills/vidyagym/SKILL.md) ships a competent
default `make_teacher(env)` with the verified game package. Both skills use
[the same teacher development guide](../.agents/skills/vidyagym/references/teacher-development.md):
preserve a baseline, change one behavior, test comparable development starts,
inspect recordings, retain source and results together. Encourage reusable
game-specific helpers when useful. Do not require a behavior tree, a directory
of variants, or a training dataset to pass build.

The [collection skill](../.agents/skills/vidyagym-collect/SKILL.md) references that
guidance and adds the [diversity and quality loop](DATA_COLLECTION_DESIGN.md#3-the-collection-loop).
It starts from a verified package. It may import the teacher, compose it,
override one decision, or write a completely different factory. Never patch
the verified default just to change the training distribution.

```text
collections/ror2/                 # Generated by the agent, outside the game package
  collect.py                       # Rerunnable bounded calls, split/seed plan and budgets
  teachers/recovery.py             # Only if baseline analysis warrants a new policy
  analyze.py                       # Named descriptors, gaps and comparison against baseline
  REPORT.md                        # Measured coverage, failures, cost and remaining gaps
runs/ror2/collection_01/           # Local outputs, separate from source and publishable data
  baseline/  recovery/  validation/  dataset/
```

The agent works **between batches**, not at frame rate. It chooses a target,
measures baseline coverage, proposes one change, pilots it, and either scales
it or records why it failed. Compare *additional* useful events per accepted
minute at comparable quality. The quota is not a number of teacher scripts.
Keep a runnable script and immutable copies/hashes of each tested revision.
No agent session, model API or YAML interpreter is needed to rerun a batch.

For RoR2, start with the verified teacher at 8 Hz, repeat 1. Measure distinct
starts, activation opportunities and actual activations, recovery after
getting stuck, and visits to later phases. A large count of `E` requests
does not prove interaction coverage. If the gap is missing opportunities,
vary **starts or routes**; if the teacher misses visible opportunities,
change **decisions**. A configured activation win is not a default stage clear.

### Native descriptors without a VLA

Allow an optional `describe=` callable on both recording paths. Give it a
read-only transition with named pre/post observations, **both** info objects,
the submitted action, reward and endings, before flattening. Return a small
mapping of finite JSON scalars or null. The agent owns the vocabulary.

```python
# Proposed collections/ror2/analyze.py, using the G2 teacher's observation contract.
def describe(step):
    before = step.obs["agent_0"]["state"]
    after = step.next_obs["agent_0"]["state"]
    nav = step.info.get("reset", step.info)["privileged"]
    return {
        "phase": int(before["phase"]),
        "interact_available": bool(nav["interact"]),
        "requested_interact": bool(step.action["agent_0"]["e"]),
        "activation_observed": int(before["phase"]) == 0 and int(after["phase"]) >= 1,
    }
```

Record these as an optional sidecar keyed by episode and transition `t`,
with descriptor source hash and schema. Missing data is not zero. Reject
misaligned rows; surface callback errors and exclude incomplete metrics from
coverage claims. Keep callbacks cheap and offline aggregation in `analyze.py`.
Do not infer that the request at `t` caused an observed event at `t+1` in a
pipelined game. Never feed descriptors, post-step state or teacher-only
fields to the pixel policy. The existing flattened `privileged` array is not
a reliable dictionary of dynamic entities. Visual embeddings are optional.

## 4. One episode contract

Keep the current v2 layout for the first release. Add optional, versioned
manifest fields and sidecars, not a duplicate recording format.

```text
dataset/
  meta/info.json                     # Schema, environment, controls, agents, views, clocks
  meta/episodes.jsonl                # One row per committed episode; relative file paths
  meta/stats.npz                     # Training split only, optional for inference-only exports
  data/ep_000042.npz                 # Or existing Parquet representation
  videos/ep_000042_agent_0.mp4       # One per recorded view, when present
  annotations/ep_000042.jsonl        # Optional descriptors; reviews live on the manifest row
  meta/checksums.json                # Payload digests for immutable snapshots
```

For `T` outgoing transitions, store `T+1` observations and **no dummy final
action**. Observation zero is the first stored boundary; mark any skipped
reset prefix. Preserve `obs[t]`, request `a[t]`, reward, validity, termination,
truncation and `obs[t+1]`. Preserve the final observation even at a collection
cap. Trim Parquet padding at the reader boundary. Look up actions by name
and units, not column position. Keep agent, view and time axes distinct.

- **Identity:** keep integer `episode_idx` for current readers and cache
  filenames. Add stable `episode_id` across merges plus `match_id`,
  `start_family` and optional `branch_family`. Include task/build/bridge
  fingerprints, policy tag, source digest, resolved options, seed, split,
  capture settings, clock source and end reason. Avoid machine-local paths.
- **Labels:** validity means a usable transition, not a demonstration of
  expertise. Record reviewed imitation eligibility separately at episode
  or interval granularity, default unknown. Record controller identity and
  label source per interval if the script intervenes. For DAgger, a teacher
  correction and the student's submitted action are distinct; never replace
  the world-model action with an unexecuted correction. Require explicit
  annotations before using such rows for imitation.
- **Timing:** v2 `t_s` is a monotonic wall-clock proxy. Label it as such.
  Preserve requested versus confirmed applied controls separately when
  available. With `action_repeat > 1` today's collector divides relative
  deltas and repeats held keys; these are substeps, not independent teacher
  decisions. Initially reject those recordings for decision BC unless
  decision boundaries and original requests were saved. No inferred
  acknowledgements, simulation time or speedup.
- **Endings:** distinguish native terminal, environment time limit, external
  cap and interruption. A cap is a censored segment, not a death or a win.
  Keep valid losses for dynamics. Quarantine corrupt recordings. Never
  invent rewards, successful outcomes or missing video.

**Compatibility:** older capped episodes could inherit the next policy and
split on reset. The recorder now freezes the active context on reset and
`begin_episode` stages the next one. Existing mixed runs with uncertain tags
remain unreviewed. Exceptions discard the active episode, not previous commits.

## 5. Training views and leakage rules

For `[t, t+L)`, dynamics gets `L+1` observations and `L` controls. Imitation
at `t` gets only the approved observation history ending at `t`, with the
teacher request as target. Neither view crosses a reset, invalid interval
or split. Compute valid spans **before** shuffling, stacking or caching.

- **Policy:** add `PolicySamples` to [train/dataset.py](../vidyagym/train/dataset.py).
  Index reviewed decisions by `(episode_id, t, agent_id)`; decode lazily
  with bounded per-worker caching. Use the shared [action codec](../vidyagym/data/codec.py).
  Return explicit input and target fields, not the entire `EpisodeData`.
  Default to the agent's RGB only. Left-pad history with the first eligible
  observation in the span. Reset history after gaps. Reuse the same extraction
  path for offline BC and the [VLA pilot](VIDYAVLA_IMPLEMENTATION.md);
  keep the pilot's explicit single-episode audit as a regression fixture.
  Do not treat an alias like `teacher` as proof of label quality.
- **World model:** reuse [TransitionWindows](../vidyagym/train/wm/pipeline.py)
  and [window utilities](../vidyagym/data/windows.py). Require valid aligned
  transitions, not expert status. Include failures, exploratory controls and
  interventions when their actual request stream is known. Supply `dt`,
  ending masks and available outcomes. State is opt-in; never substitute
  privileged data just because its width matches an observation field.
  Require an explicit input source for state-conditioned paths.
- **Joint data:** keep one match with synchronized views, joint actions
  and one split. Follow [WorldSchema](../vidyagym/data/world_schema.py)
  and [JointWindows](../vidyagym/data/joint.py) for dense v3. Do not run
  legacy v2 `read_episode`/`finalize` on v3 or merge incompatible schemas.
  Until supported, fail explicitly. Preserve v1 read compatibility; never
  synthesize its missing final transition.

Use the same group assignment for **all** consumers. Freeze split membership
by start family before launch; keep branches, repeated starts, all POVs and
overlapping windows together. Run `validate_splits` across every shard and
the merged manifest. Never tune teachers on locked test cases or silently
import build/verification footage as training data. Training statistics and
feature centering use training rows only. A validation-only root has no
train statistics; do not fall back to validation data or write via `.stats`.

Derived features and latents live **outside** the snapshot. Key them by
episode identity, input digest, view order, preprocessing, model/codec
revision and indexing convention. Policy features may omit the last frame;
dynamics latents may not. Invalidate stale integer-indexed caches on merge.

## 6. Batches, parallelism and recovery

Current limits: the library counts submitted decisions and measured wall
intervals during play. A quota can cap the last episode. It does **not**
deduplicate gameplay, decide quality, enforce a dollar limit, or certify
the simulation clock. The agent handles these across batches. Shards reserve
seeds, not UUIDs; UUIDs persist once committed. Snapshot checksums cover
finalized merges, not in-flight shards. The following are the design goals:

1. **Normalize one call.** Add `policy=` alongside `policies=` and
   `policy_objects=` without changing legacy defaults. Reject ambiguous
   combinations. Add CLI `--policy` separate from `--mix` so `file.py:factory`
   isn't parsed as a weight. Add an explicit `split=` mode without a second
   random split. Preserve legacy `val_frac` outside that mode.
2. **Bound the job.** Accept exactly one explicit target: `episodes`,
   `decisions` or `hours`. Preserve existing episode defaults when omitted.
   Count valid accepted decisions or unique elapsed intervals at qualified
   1×, not video duration, repeated prefixes, extra views or worker uptime.
   Report wall time, rejected volume, observed overshoot and any shortfall.
   Finish in-flight episodes at a soft target; hard spend/deadline limits
   take priority and include startup, retries, encoding and shutdown.
3. **Assign independent work.** Start with one warm game. In `data/workers.py`
   assign deterministic episode IDs, split families and seeds before dispatch.
   Each worker owns a game and private output shard. Never append to a shared
   JSONL file from multiple workers. No live environment objects across
   processes. Parallel policies use importable factories. One worker per
   isolated game, not per POV. Respect launcher restrictions; see the
   [concurrency checks](DATA_COLLECTION_DESIGN.md#one-gpu-is-not-one-game-instance).
4. **Commit and resume.** Write to temporary files, close encoders, verify
   lengths, hashes and clocks, then commit a completion record atomically.
   Rebuild the manifest from committed records after interruption. Resume
   only a matching plan, including policy and descriptor revisions. Retry
   missing assignments, skip identical completed IDs, reject conflicting
   digests. A changed teacher starts a new batch. Never treat partial files
   as a completed episode.
5. **Merge once.** Validate schema, environment revision, action semantics,
   clock/cadence, media shape and view ownership. Reject incompatible input
   rather than coercing it. Preserve stable IDs, assign deterministic local
   indices, rewrite relative paths, and link or copy immutable payloads
   without transcoding. Recompute training statistics incrementally, then
   publish the new root atomically. Merging must not modify its inputs.

Keep scheduling separate from provisioning. The agent or existing deploy
tooling supplies hosts and a total budget across batches. A plain local
`collect` call must not rent machines. Benchmark accepted throughput with
recording enabled before increasing concurrency.

## 7. Hugging Face is transport, not another schema

Keep the existing method names. Use an optional `huggingface_hub` dependency
and a **dataset** repository, distinct from `vidyagym wm push` for model
adapters. Upload only when explicitly requested.

```python
# Only after reviewing redistribution rights and approving the upload:
url = ds.push_to_hub("my-org/ror2-trajectories", private=True)

# Pin the dataset commit from the upload receipt, not a moving branch.
copy = vg.Dataset.from_hub("my-org/ror2-trajectories", revision=url.rsplit("/", 1)[-1])
copy.validate().raise_for_errors()
```

- Export a validated, self-contained snapshot from a file allowlist, never
  a recursive upload of an experiment root. Reject split-filtered handles
  unless an explicit materialized subset has been created. A filtered reader
  still points at the full root today. Check destination visibility; requesting
  private must not silently update an existing public repo.
- Default new exports to private with explicit public opt-in. Exclude game
  binaries, credentials, saves, logs, teacher code, checkpoints and caches.
  Review rights to distribute recorded gameplay. Review privileged fields
  and descriptors separately; remove disallowed **columns inside** NPZ or
  Parquet as well as sidecars. Rebuild statistics, metadata and digests after
  redaction. Retain approved imitation masks or declare the view unavailable.
- Include a dataset card describing game/build, capture profile, units,
  provenance, splits, included labels, omissions, quality limits and usage
  rights. Preserve the manifest layout. This promises a VidyaGym round trip
  through the Hub, not automatic `datasets.load_dataset()` or Viewer support.
- Return a commit-pinned URL and log the commit SHA. `from_hub` forwards
  `revision` to `snapshot_download`, resolves the commit and verifies
  manifest paths and file digests before use. No remote Python execution.
  Keep the downloaded snapshot read-only. Verify parity against the
  **exported** snapshot, not fields intentionally removed from the local run.

## 8. Implementation slices and acceptance gates

1. **Episode integrity first.** Fix capped metadata and filtered statistics.
   Test `T+1:T`, context ownership, failure cleanup, short video, swapped
   action names, scalar and keyed endings. Keep `vg.VidyaDataset` working.
2. **Minimal public API.** Add the alias, `policy=`, explicit splits,
   `vg.record()` and writer. With a fake environment run the same seed and
   policy through both paths. Assert identical controls, rewards, boundaries,
   split and outcome, with no extra resets. No GPU, Torch or Hub required.
3. **Two readers, one fixture.** Record four transitions with five distinct
   frames, exactly two expert labels and a terminal on the last step. Expect
   two BC examples and **three** length-two dynamics windows. Changing
   privileged fields or future pixels must not change earlier pixel-policy
   inputs. Repeat with a gap, a truncation and a split conflict.
4. **Agent pilot.** Add shared teacher guidance and the collection skill.
   On RoR2 use one baseline and one agent-authored variant. Show a measured
   increase in a native behavior at acceptable quality, or report failure.
   Train the frozen heads and one small dynamics smoke batch from the same
   dataset. Recheck unseen starts separately; overfit is not gameplay.
5. **Scale and share.** Test two independent fake workers, crash/resume,
   duplicate-ID rejection, deterministic merge and budget accounting. Mock
   Hub upload/download with pinned revisions, filtering, redaction and
   corruption tests. A real private round trip and concurrent game benchmark
   are explicit opt-in checks, not unit tests.

The first milestone is complete when a new teacher can be tried without a
library edit, its accepted episodes feed both readers without re-recording,
and a pinned export reproduces the approved samples without the game.
