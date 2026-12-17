# One match, many players: VidyaGym world model implementation spec

**Status: local prototype implemented.** The [joint model](../vidyagym/train/wm/joint.py)
and [window reader](../vidyagym/data/joint.py) run on CPU. The full spec below is
the target, not a list of shipped capabilities. See [local runs](#local-runs)
for the tested subset and [image pipeline](WORLD_MODEL_DESIGN.md#image-training-path)
for earlier baselines.

**Decision:** Learn one transition from the actions of everyone in the match.
Predict shared events once, derive or predict each player's reward, and produce
only the observations the caller needs. A camera is not a player. Turning off
a camera must not change who wins, who owns an object or how time advances.

Start with a small causal Transformer in ordinary PyTorch. No new video
pretraining, diffusion sampler, proprietary kernel, CUDA dependency or paid job
is required for the first experiment. This is a design to **test**, not a
claim that multiplayer RoR2 or real-time inference already works.

**First deliverable:** two players contest one object in a cheap local fixture.
Keep RoR2 **RGB + actions + elapsed time only** as a separate single-player
control test. State, rewards and endings may be labels without being inputs.
Do not join unrelated single-player clips to fabricate a multiplayer match.

## Local runs

From the repository root with the WM dependencies installed:

```bash
source .venv/bin/activate
RUN=examples/ror2/train_joint_1213
DATA=examples/ror2/train_drift_1212/dataset_g2/dataset_g2
python -m examples.joint_pickup --agents 2 --steps 800 --max-seconds 100 --out "$RUN/pickup2" --outcome-mode pickup
python -m examples.joint_pickup --agents 4 --steps 800 --max-seconds 100 --out "$RUN/pickup4" --outcome-mode learned
OMP_NUM_THREADS=3 vidyagym wm fit --architecture joint --data "$DATA" \
  --codec-checkpoint examples/ror2/train_scale_1212/n16/checkpoint \
  --cache "$RUN/cache" --out "$RUN/rgb" --device cpu --seed 11 \
  --steps 1200 --max-seconds 180 --seq-len 16 --batch-size 4 --rollout-steps 4
python -m examples.ror2.evaluate_joint --data "$DATA" --run "$RUN/rgb" --cache "$RUN/cache"
```

Use a fresh `RUN` for a new fit. The recordings, offline codec source and
generated checkpoints are local artifacts. Only frozen TAESD weights come
from `--codec-checkpoint`; omit it to download the pinned codec. A warm cache
avoids re-encoding. Time limits cover optimizer steps, not imports, cache
construction, validation or video output. The original cache was encoded on
Apple MPS; both the optimizer and evaluation ran on CPU.

The [pickup benchmark](../examples/joint_pickup.py) trains two independent
width-64 models. The predictor learns movement and a single winner from
relative positions, priority, controls and shared features. The reducer
enforces one winner; zero duplicates alone says nothing about correctness.

- Two players, rewards and endings computed from the **predicted** event:
  96.99% winner/none over 896 held-out branches, 95.98% on attempts,
  98.76% on 242 changed pairs. Zero duplicates or inventory mismatches.
- Four players, learned reward and ending heads: 93.55% over 3,568 branches,
  93.12% on attempts, 95.19% on 624 changed pairs. Zero duplicates or
  inventory mismatches. Reward MAE 0.0308 vs zero 0.1931 and train mean
  0.3113. End precision 94.96%, recall 97.86%. **Missed the 95% winner
  target**; only 78.44% correct on unreachable attempts. These are one-step
  fixture results, not unseen-roster transfer or real multiplayer evidence.

The RGB path uses two width-96 causal layers with four shared hubs, four
attention heads, 16 ticks of context, and a two-block residual image head
at 96×192. The four-step training suffix feeds predictions back into the
model; its objective and the parallel one-step objective have equal weight.
With vision enabled, reward and end losses have coefficient 0.05 each.
`rgb/metrics.json` covers the first clip of each validation episode.
`rgb/held_out.json` scores all complete non-overlapping 16-step clips and
stores controls, durations and per-step errors. `rgb/held_out.mp4` shows the
first clip per episode: recording, frozen reconstruction, then free rollout.
The frames at step zero are seeds. Playback is 8 fps; G2 `t_s` is wall time,
not a qualified simulation rate.

**RoR2 G2 result (2026-12-13).** Single player, episodes 0–11 train and
12–15 validation. No state or privileged inputs. The fit reached 869 of
1,200 updates in 180.17 s with 897,825 trainable parameters. Reload
reproduced the first-clip scores; all 134 frozen codec tensors matched the
source exactly. Across 44 non-overlapping clips (704 transitions, mean
2.04 s/clip), latent MSE was 0.3788 vs 0.5569 for persistence, lower on all
44 clips. Reward MAE was 0.0262 vs 0.0461 for zero and 0.0314 for the
training mean. Zero true endings: termination unverified.

**The latent score hides a motion failure.** In the four exported examples,
mean absolute frame-to-frame grayscale change over steps 9–16 was 1.76/255
for the model, 15.77 for the recording and 16.01 for the codec reconstruction
(decoded H.264, labels cropped out and downscaled to native resolution).
At step 16 the mean absolute horizontal neighbor difference was 0.69 vs 3.01
for the codec. Predictions lose detail and motion. Replaying controls shifted
cyclically by four steps barely changed MSE (0.3789); zero controls gave
0.3889. Fixed 8 Hz gave 0.3791. These comparisons use the same recorded
targets, **not** alternate futures. Matched turns, true endings, action
alignment and separate motion scoring are still needed.

### Modal scale comparison

The [Modal entrypoint](../examples/ror2/train_joint_modal.py) starts one paid
L4, with 480 seconds for fitting and a 600-second function timeout. Use a fresh
output directory. Reuse `DATA` and `RUN` above. Only the training split's
cached latents, controls, durations, masks and outcome labels are uploaded
alongside the Python package. Evaluation and video generation run locally.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 python -m examples.ror2.train_joint_modal \
  --data "$DATA" --codec-checkpoint "$RUN/rgb/checkpoint" \
  --cache "$RUN/cache" --out "$RUN/modal_30m"
python -m examples.ror2.evaluate_joint --data "$DATA" --cache "$RUN/cache" \
  --run "$RUN/modal_30m" --compare-run "$RUN/rgb"
```

The [completed run](https://modal.com/apps/jesterlabs/main/ap-KSA6hBwGLGaWXKuqVnx9tc)
used 31,726,593 trainable parameters (width 512, three layers, eight heads),
excluding the frozen codec. It matched the 897,825-parameter run's 869
updates, batch size 4, learning rate 0.0003, split, resolution and four-step
unroll. Fit time was 160.7 seconds excluding setup and evaluation. This is
one run per size, with different hardware and no guarantee of identical
batch order. The video shows recorded RGB, codec, small model, large model.

On the same 44 validation clips the larger checkpoint reduced latent MSE
from 0.3788 to 0.3674 (32 clips improved), but increased reward MAE from
0.0262 to 0.0343. Idle controls gave 0.3680 MSE, nearly the same as replay.
In the four exported clips, step-16 horizontal detail rose from 0.72 to
1.69, while late frame-to-frame change fell from 1.76 to 1.04 vs 15.77
recorded, using the grayscale measures above. Scaling alone did not resolve
the motion failure at this update budget.

**Boundaries:** fixed homogeneous slots, synchronized views, dense public
observation fields, per-tick controls and one seed boundary. Dense v3 uses
`write_joint_episode` and externally synchronized grids; `wm fit` accepts
v2 recordings. Use the Python factory for state-only data. The special
pickup reducer is only for the one-item fixture. No general typed field
heads, dynamic births, private-state rendering, asynchronous camera alignment,
ordered sub-events, validated transfer, or diffusion refiner. The preview
wrapper requires one camera per agent for visual models; `step` also accepts
arbitrary fixed camera ownership and `requested_views`. No policy qualification
is issued. The dense/isolated ablations and matched live branches remain to run.

## Contents

1. [Scope and evidence](#1-scope-and-evidence)
2. [Public interface and configuration](#2-public-interface-and-configuration)
3. [Recording, time and storage](#3-recording-time-and-storage)
4. [Schema and training tensors](#4-schema-and-training-tensors)
5. [Transition network](#5-transition-network)
6. [Events, rewards and episode boundaries](#6-events-rewards-and-episode-boundaries)
7. [Training algorithm](#7-training-algorithm)
8. [Interactive rollout and policy transfer](#8-interactive-rollout-and-policy-transfer)
9. [Scaling and resource limits](#9-scaling-and-resource-limits)
10. [Tests and release criteria](#10-tests-and-release-criteria)
11. [Implementation order and migration](#11-implementation-order-and-migration)
12. [Research decisions](#12-research-decisions)

## 1. Scope and evidence

One framework, initially **one checkpoint per game, task, schema and supported
observation contract**. A smaller roster within a supported range uses masks,
not new weights. An unseen game, action meaning or state type requires an
explicit adapter and validation. Sharing model code is not zero-shot transfer.

| Path today | Reuse | Missing for `joint` |
|---|---|---|
| [Recorder](../vidyagym/data/recorder.py) and [dataset](../vidyagym/data/dataset.py) | T+1 observations, T actions, per-agent rewards, separate episode flags | Independent view IDs, per-agent lifecycle, timing provenance, field and reward masks. The wrapper currently uses one action codec and can substitute zero for an absent reward. |
| [Image pipeline](../vidyagym/train/wm/pipeline.py) | Memory-mapped reset-inclusive latents, optimization loop, held-out rollout | `TransitionWindows` assumes one agent/view and selects index zero. The factory requires an image codec. |
| [Predictor](../vidyagym/train/wm/predictor.py) and [WDDQ adaptation](../vidyagym/train/wm/wddq.py) | Single-view controls, frozen TAESD, deterministic and generative comparisons | Neither is a joint simulator. WDDQ here is a one-frame adaptation, not the authors' checkpoint. |
| [FlowStateDynamics](../vidyagym/train/wm/state_wm.py) | Dense-state comparison, attention over joint actions | Fixed-width state and fixed agent count. Do not interpret one `done` argument as both a reset mask and a termination target. |
| [Gym wrapper](../vidyagym/train/wm/env.py) and [DecisionEnv](../vidyagym/train/transfer.py) | Keyed actions, decision repeats, timeout and policy checks | Explicit view ownership, per-row reset, visibility and validation tied to the exact checkpoint. |

The local G2 smoke run used 100 updates at 64×128. On the first 16 transitions
of each of episodes 12–15, latent MSE was **1.502 vs 0.557** for repeating the
seed. Reward MAE was **0.148 vs 0.047** for predicting zero. No true endings
were available. Source: `examples/ror2/train_wddq_smoke/verified/metrics.json`
(local artifact, not a release dependency). These are failed baselines, not
evidence for a larger network. G2 is development data, not an untouched test set.

## 2. Public interface and configuration

**Current Python API for dense state data.** Keep `vidyagym.world_model` lazy. Preserve
existing positional `(architecture, dataset, codec)` callers. Add a backend
registry with a config class, schema validator, window builder, model builder
and evaluation adapter. Models own their objective and sampler; the trainer
owns scheduling, batching, logging, checkpointing and budgets.

```python
import vidyagym as vg
from torch.utils.data import DataLoader
from vidyagym.train.wm import WorldModelTrainer

ds = vg.VidyaDataset("data/public_state")
model = vg.world_model("joint", ds, codec=None, dim=128, layers=2)
train, val = model.windows(ds, splits=("train", "val"), length=16)
trainer = WorldModelTrainer(model, device="cpu", lr=3e-4)
trainer.fit(train, steps=200, batch_size=8, max_seconds=300)
report, _ = trainer.evaluate(next(iter(DataLoader(val, batch_size=8))))
model.save_pretrained("runs/public_state/checkpoint")
seed = {"init_state": val[0]["state"][0]}
if model.config.entity_dim:
    seed["entities"] = val[0]["entities"][0]
env = model.as_env([seed], preview=True)  # debugging, not policy training
```

Proposed YAML settings for the **first state-only fixture** (not a CLI input):

```yaml
backend: joint
schema: pickup/v1
mode: state
clock: {source: simulation, step_ms: 125, decision_ticks: 1}
capacity: {agents: 4, entities: 1, views: 0, events_per_agent_tick: 4}
network: {width: 128, layers: 2, heads: 4, hubs: 4, context: 16}
vision: {codec: none, refiner: none}
outcomes: {reward: computed, termination: computed, rules: pickup/v1}
training: {seed: 11, optimizer: adamw, lr: 0.0003, clip_grad: 1.0}
budget: {device: cpu, steps: 200, max_seconds: 300, allow_remote: false}
```

The schema, not this file, defines fields and rules. Reject unknown options,
unsupported modes, rates outside the checkpoint's trained range, incompatible
controls, missing required seed fields and capacity overflow **before**
downloading weights or allocating a training device. Never silently select a
different backend. `model.train()` retains its PyTorch meaning.

Modes specify the **rollout input**, not the contents of a dataset:

- `state`: observed structured state at reset; no codec or image work.
- `rgb`: view prefix, joint controls and clock. No structured state or
  privileged fields required. A real RGB actor still needs its frames decoded.
- `hybrid`: seed both. After initialization use predicted state and predicted
  visual memory. A missing field needs a known mask and training coverage.
  Auxiliary state supervision alone does not make a checkpoint hybrid.
- `preview`: a permission on the wrapper, not an input modality. Incomplete
  outcome models can be inspected but cannot train a policy.

For RoR2 use `mode: rgb`, `agents: 1`, `views: 1`, `entities: 0`, frozen
TAESD, one image per step and learned outcomes. Disable all state input and
state auxiliary losses. Changing future state arrays must be a no-op.

## 3. Recording, time and storage

### One causal transition

At boundary `t`, expose only observations captured by that boundary. Resolve
each eligible player's controls against the **same** pre-step state. Advance
once over `[time[t], time[t+1])`. Record the resulting reward, true termination,
timeout and final observation. Never advance once per player or once per view.

Preserve the v2 convention:

```text
obs[0] -- joint_action[0], dt[0] --> obs[1], reward[0], terminated[0], truncated[0]
...
obs[T-1] -- joint_action[T-1] --> obs[T], reward[T-1], terminated[T-1], truncated[T-1]
```

The recorder currently sets `t_s` from `time.monotonic()` after `env.step`.
That is elapsed **wall time**, not guaranteed simulation time. A tick can
also be a fallback step counter. A video container's FPS is not a clock.

### Proposed v3 layout

Keep `meta/info.json`, `meta/episodes.jsonl` and per-episode MP4s. Add:

```text
meta/schema.json             resolved types, action units, roles, visibility, task rules ID
meta/splits.json             match/start groups, branch families and immutable split hash
data/ep_<id>.npz             dense observation and transition columns
events/ep_<id>.parquet       ordered control edges, lifecycle and task-event labels
entities/ep_<id>.parquet     sparse rows keyed by tick, entity type, instance and generation
views/ep_<id>.parquet        view ID, owner, frame index, capture tick/time and validity
videos/ep_<id>_<view>.mp4    one independent stream per actual camera
```

Sparse tables are absent when the schema has no such fields. Use typed numeric
arrays, not pickle. Write temporary shards, verify lengths and checksums, then
atomically publish the episode manifest last. Store string identifiers in a
per-episode dictionary; dense tensors use integer references. Do not assign
semantic meaning to position in a Python dictionary.

- **Observation clocks:** `sim_tick`, `sim_time_ns`, `wall_time_ns`, plus
  per-view capture time and clock domain. **Control clocks:** decision ID,
  requested time, applied tick/time when known, sub-event ordinal and source
  (`applied`, `requested`, `unknown`). Preserve actual vs inferred provenance.
- Use measured simulation deltas when available. Next choice: verified tick
  difference × simulation period. Wall deltas are an explicit degraded mode
  for recordings verified at 1×, never silently mixed with simulation seconds.
  Treat G2 timing as a wall-clock proxy until that check passes.
  Unknown timing supports diagnostics only, not rate qualification.
- Train on the actual duration supplied to the transition. At live inference,
  the caller supplies the intended simulation duration **before** stepping.
  Also score fixed-schedule rollouts, not only replay with recorded durations.
  Reject zero/negative deltas, backwards ticks and out-of-range intervals.
  Turn-based games use an explicit event step, not fabricated FPS.
- Map a view to its latest **past** frame within the schema's freshness bound.
  Record age and freshness. A stale frame may supply context, not a fresh
  reconstruction target. A missing frame is not a black frame. A camera from
  the future is never the nearest allowed sample.
- Example: at 60 simulation ticks/s and 15 decisions/s, a four-tick hold
  persists for four ticks. A total `+8°` delta is applied once or as four
  `+2°` deltas **only according to the adapter contract**. A tap fires once.
  Preserve the release edge. Stop at the first ending even mid-decision.
  If the dataset only records the aggregate decision, train at that boundary;
  never invent four tick-level labels.

Version the existing [action codec](../vidyagym/data/codec.py) per role. Store
the requested controls before clipping and the applied controls when observable.
For simultaneous events preserve `(applied_time, ordinal)` per player. Record
whether each control is a hold, edge, relative delta, absolute coordinate,
categorical choice or continuous axis. Mask inactive mouse modes. Transform
absolute cursor coordinates with the image crop and resize. Reconcile held
state at reset. A missing eligible action is an error, not a no-op.

### Reading old data and splitting

Use a read-only v2 adapter; do not rewrite historical episodes. Require T+1 for
full supervision. Only infer view ownership when mapping is unambiguous.
Retain global endings, leave unrecorded individual endings unknown, and do not
infer action application times, private visibility or entity IDs. If absent
rewards may have been filled with zeros, require a verified label source before
qualification. Reject ambiguous v1 data from this training path.

Assign splits **before** caching windows. Group by game build, map, initial
snapshot/seed family and match ID; take connected components across shared
matches, starts and branches so no view or alternative continuation leaks.
Fit statistics on train only. Cache frozen latents as mmap `.npy` per view,
including reset frames. Key on source content digest, frame index mapping,
preprocessing, codec revision/weights, shape and dtype. Cache hits never
substitute for validating the episode schema.

## 4. Schema and training tensors

Each field declares `name`, `scope`, `type`, `units`, `shape`, `visibility`,
`input_source`, `target_source`, normalization, legal range and missingness.
Game code supplies semantics; space inspection supplies shape and dtype only.
Example, not a setting in the current game manifest:

```yaml
id: pickup/v1
roles:
  runner:
    actions:
      move: {type: categorical, values: [stay, north, east, south, west]}
      take: {type: bool, semantics: edge}
    fields:
      xy: {type: vector, size: 2, units: cell, visibility: public}
      priority_rank: {type: integer, range: [0, 3], visibility: public, source: seed}
      inventory: {type: integer, range: [0, 1], visibility: owner}
entities:
  item:
    key: [instance_id, generation]
    fields:
      xy: {type: vector, size: 2, units: cell, visibility: public}
      owner: {type: agent_ref, nullable: true, visibility: simulator}
events:
  claim: {scope: item, type: exclusive_agent_or_none}
```

`B` matches, `L` transitions, `O=L+1` observations, `A` roster slots, `E`
entity slots, `V` tracked cameras, `J` ordered events per player per tick,
`S` image patches, `C` codec channels, `D` network width. Capacities are
batch-local maxima within checkpoint limits. Omit unused modalities.

```text
float32  dt_s                                  [B,L]
bool     valid, terminated, truncated, end_known [B,L]
int64    agent_id, agent_generation, role_id     [B,O,A]
bool     present                                [B,O,A]
bool     eligible, action_known, agent_ended     [B,L,A]
int64    disc                                   [B,L,A,K]
float32  cont                                   [B,L,A,Q]
bool     disc_active, cont_active               same shapes as their values
mixed    event_{kind,field,value,offset,valid}  [B,L,A,J] each
float32  reward                                 [B,L,A]
bool     reward_known, agent_end_known           [B,L,A]
int64    entity_id, entity_generation, type_id   [B,O,E]
bool     entity_exists, existence_known          [B,O,E]
mixed    fields.<name>.value                    [B,O,R,F]  R = 1, A or E
bool     fields.<name>.known, .labeled          [B,O,R,F]
bool     fields.<name>.visible                  [B,O,A,R]  or sparse equivalent
int64    claim_target                           [B,L,E]    0=none, 1..A=winner
bool     claim_known                            [B,L,E]
int64    view_id, owner_slot, frame_index        [B,O,V]
bool     view_known, view_fresh                  [B,O,V]
float32  view_age_s                             [B,O,V]
fp16     z                                      [B,O,V,S,C]
```

`K,Q` are the role-padded discrete and continuous widths. The first release
requires a fixed roster per episode; variable batch rosters are masked. Later,
reuse a slot only after incrementing its generation and clearing all old
history. Stable IDs route data, not learned global embeddings. Entity order
may change; match endpoints by `(type, id, generation)`. Predict survival and
birth separately. For dynamic births, reserve per-type proposals, match
unassigned targets by minimum type-compatible attribute cost, and allocate
new episode-local IDs on commit. Until implemented, reject births instead of
dropping them. Overflow fails with the required capacity and episode ID.

Never conflate `exists`, `known`, `labeled` and `visible`. Mask values before
projection (`where`, not `NaN * 0`), mask keys and queries in attention, zero
padded outputs after residuals, and exclude padding from every reduction. Use
a null token when no valid keys exist. Do not use
[`extract_global_state`](../vidyagym/data/windows.py) to pad or truncate typed
fields. Batch compatible schemas together; do not pool unrelated units.

## 5. Transition network

### 5.1 Encode the current boundary

Use shared weights by type and role, never one network per player.

1. **Fields:** continuous values use clipped train-only z-scores; bounded
   counts use `log1p` or categorical bins; angles use sine/cosine; booleans
   and categories use embeddings. Encode agent references by gathering the
   referenced record, not embedding a slot index. Add field/type, known and
   age features. Concatenate fields in schema order and project each record
   through `Linear → SiLU → Linear` to `D`.
2. **Controls:** sum the named discrete embeddings and project signed
   `log1p(abs(x)/unit)` continuous deltas, mode, masks and held state. Feed
   ordered sub-events to a shared small GRU initialized from that summary;
   masked events leave it unchanged. Carry the held controls, not the GRU,
   across boundaries. Append `log(dt/reference_dt)` and elapsed-time features.
   Use an explicit inactive token for a player waiting their turn.
3. **Vision:** freeze [ImageCodec](../vidyagym/train/wm/codecs.py). For a
   256×512 image its 32-pixel grid gives `S=128, C=64`. Project patches to
   width 128, add row/column positions and camera pose when available.
   Four learned queries cross-attend to each view separately. Pool summaries
   by owner with a masked mean and concatenate with that player's features.
   Preserve the spatial grids for the view predictor. A spectator stream may
   be a supervised output but is not an actor input.
4. Construct `X[B,R,D]`, `R=1+A+E`: world/clock token, one fused record per
   player and one per entity. RGB-only uses a learned world token and visual
   player records, not dummy structured data. No future frame, future state,
   reward, future roster or terminal flag enters `X`.

### 5.2 Mix history and simultaneous actions

The first model uses pre-norm residual blocks, standard scaled dot-product
attention, bias-free projections, GELU feed-forwards with expansion 4 and
no dropout in the fixture. Initialize `H` learned shared queries per tick.
`H` is independent of the player count. Each block runs:

```python
# Conceptual, one layer. Every residual branch reads normalized inputs.
X = X + temporal_attention(X, cache, causal=True, context=W)
U = U + cross_attention(query=U, keys_values=X, key_mask=exists)
U = U + hub_ffn(U)
X = X + cross_attention(query=X, keys_values=U)
X = mask_rows(X + record_ffn(X), exists)
```

`U[B,H,D]` starts from the learned queries at layer zero and is passed up
through the layers of this tick. Cache **per-layer temporal keys and values**
for the last `W` positions, keyed by record identity. A world record persists
across the match. Time attention sees its own current position and past
positions only, restricted to the same episode and generation. Joint attention
can see every valid **current** action, never the next action. Use elapsed
simulation seconds for temporal features; keep a separate event index for
turn-based tasks. Batched teacher forcing and incremental execution must agree.

Use a full record-to-record attention ablation for small rosters. If it wins
at two players, report that; fixed hubs are a scaling hypothesis, not a law.
Do not concatenate every camera patch into the temporal sequence.

### 5.3 Predict the next world, then its views

Normalize final records to obtain `h_world`, `h_agent`, `h_entity`. One shared
head per field type produces:

- continuous deltas for retained objects; absolute values at initialization;
- wrapped angular differences via a normalized sine/cosine pair;
- logits for classes, flags and presence; masked pointer logits over active
  agents plus `none` for exclusive relationships;
- per-agent reward distributions and a global termination logit where learned.

The first backend is deterministic except for sampling declared discrete
events. In partially observed games this can average incompatible futures.
If matched data shows multiple futures for the same prefix, test a **single
shared stochastic variable per match step** before adding independent noise
to cameras. Report calibration and diversity, not only the best sample.

For `rgb` and `hybrid`, use a small shared residual view predictor:
`z_next[v] = z[v] + project(two_spatial_blocks(embed(z[v]), context[v]))`.
Each block uses within-view attention, cross-attention to allowed next-world
records, then an FFN. Context includes the camera, owner's controls and
predicted allowed consequences. In public RGB-only tasks without state heads,
the predicted world includes the updated world and player hidden records.
Use these records as view context so next-grid loss trains the joint transition.
Decode only requested grids. No target frame
or target event is fed to this predictor in autonomous rollout. A later
diffusion refiner may improve appearance **only**; never feed its sampled
pixels back into the authoritative transition or reward path.

**Privacy boundary:** a central simulator can process private inputs, but
masking a hidden token *after* joint mixing cannot remove leaked information.
For private tasks, construct fresh view context from a whitelist projection
of decoded public/owner state and visible events, not central hidden vectors,
opponent controls or other players' raw frames. Use only owner-local visual
history plus this projection. Gate unsupported RGB-only hidden-information
games out of policy transfer until a tested projection exists. Latent policies
may use only an encoder of observations also available in the live game.

## 6. Events, rewards and episode boundaries

### Worked transition: two players, one item

State at `t`: A and B are both eligible; item 7 is available. They both
attempt to take it. For each item compute
`score[i] = dot(Wq h_item, Wk h_agent[i]) / sqrt(D)` and one `none` logit.
Mask absent/ineligible agents. Select **one** result from the categorical
distribution, not two independent pickup booleans. Use a declared deterministic
tie rule or a keyed world random draw, never list order. At training time
supervise the recorded winner; at rollout time commit the predicted winner.

If A wins, the event is `claim(7,A)`. A deterministic reducer sets owner=A,
removes item 7 from the available set and increments only A's inventory.
The fixture's rules award `[+1, 0]` and end the match on a claim. If neither
wins, rewards are `[0, 0]` and the match continues. A sees its inventory;
B sees the vanished item if in view, not A's private inventory. The reducer
enforces conservation; it must not use the live game to decide the winner.
Other tasks declare their own rules, including team or negative rewards.

### Outcome sources

Declare the source **per reward component** and separately for termination:

- `computed`: pure versioned function of the old and predicted new state,
  **predicted** events, action and duration. Reject if required fields are absent.
- `learned`: apply the same token-wise head to each live player. Reuse
  [SymexpTwohot](../vidyagym/train/wm/reward.py): 255 bins over symlog
  `[-20,20]`, adjacent-bin target weights and cross entropy. Decode via
  `symexp(sum(probability * bin_center))`. Use an independent global BCE
  head for true match termination. Do not create a fixed `A × 255` projection.
- `hybrid`: sum disjoint named components. If only totals are labeled, learn
  `total − known_components` computed from labeled transitions during training,
  then add predicted components once at rollout. Never sum two total rewards.

Outcomes consume the same sampled events as the state reducer. When rules
fully define a field, do not also let a learned head overwrite it. Keep
per-agent elimination separate from match termination. An eliminated player
can receive a final reward and stop acting while the match continues.

`reset_after = terminated | truncated`; `end_target = terminated` only.
Train on the terminal transition, including its reward. A timeout ends the
sequence but is not a positive termination label. A cut recording with
unknown cause is censored, not a negative example. Halt a repeated action at
the first end, sum rewards through that tick and retain the final observation.
For value targets bootstrap a pure time limit from that final observation,
never the next episode's reset. Distinguish an imagination horizon cutoff
from an actual game end.

## 7. Training algorithm

1. Validate the manifest, split groups, time provenance, action ranges, frame
   counts and event identities. Report discarded windows and reasons. Do not
   let a corrupted agent become an idle player.
2. Index `[start,start+L)` with observations through `start+L`. No invalid
   transition or reset inside a window. An ending at the last transition is
   allowed. Keep short endings via right padding and a loss mask. A burn-in
   prefix reconstructs held controls and history; do not score burn-in.
3. Train one-step predictions first. Then sample short unrolls of 2, 4 and 8
   steps from a real prefix. Feed back predicted world fields, events and grids,
   with only the scheduled actions and durations from the recording. Keep
   post-prefix targets in the loss function only. Detach sampled categorical
   choices; supervise their logits directly. Backpropagate continuous paths
   within each short unroll, then detach memory between windows.
4. Use separate per-head reductions. For error tensor `e` and mask `m`,
   average over feature dimensions first, then `sum(where(m,e,0))/sum(m)`.
   Omit a head with zero labels and log its count. Normalize per match before
   averaging matches so a four-view recording does not quadruple its reward loss.
   If no head is supervised, reject the batch.

```text
state       = mean of per-field Huber, angular (1−cos), BCE or categorical CE
event       = cross entropy over exclusive outcomes + labeled lifecycle BCE
visual      = normalized next-grid MSE on fresh labeled views
reward      = masked two-hot CE per eligible reward recipient, including final rewards
termination = masked BCE once per match transition, plus separate labeled agent ends
one_step    = state + event + visual + reward + termination  # enabled terms only
total       = one_step initially; then 0.5 * one_step + 0.5 * mean(unroll losses)
```

Defaults are starting hypotheses. Log each component, head gradients and
label counts. Delta loss needs matching known endpoints of the same identity.
For positive weighting or terminal oversampling, retain the sampling prior,
calibrate probabilities on natural validation data and freeze the decision
threshold before testing. Do not report a successful end detector on all-negative
data. Keep one-step validation separate from free-running predictions.

Use AdamW, learning rate `3e-4`, weight decay `0.01`, global grad norm clip
`1.0`, FP32 on CPU. Freeze codec parameters and keep it in eval mode. Reject
non-finite losses or gradients. Optional BF16 autocast requires a parity check;
keep losses, time features and sampling probabilities FP32. No mixed precision
or distributed dependency in the reference path.

## 8. Interactive rollout and policy transfer

Extend [core.py](../vidyagym/train/wm/core.py) without changing old checkpoint
semantics. Add typed `JointBatch`, `JointAction`, `JointMemory`, `JointStep`.
Keep `BaseWorldModel.training_step`, `init_memory` and `step` through an adapter
for homogeneous actions. The canonical joint path accepts identity, masks,
ordered events and **explicit** `dt_s`, not just two flat action tensors.

```python
def step_joint(mem, controls, dt_s, *, requested_views, sample_key):
    u = validate_and_align(controls, mem.roster, mem.held, dt_s)
    x = encode_current(mem, u, dt_s)
    hidden, kv = dynamics(x, mem.kv, mem.clock)
    events = resolve_once(hidden, mem.world, sample_key)
    world = reduce_predictions(mem.world, hidden, events)
    outcomes = predict_outcomes(mem.world, world, hidden, events, u, dt_s)
    contexts = project_allowed(world, events, u, mem.view_owners)
    grids = update_tracked_views(mem.grids, contexts)
    nxt = commit(mem, world, grids, kv, u.held, dt_s, sample_key)
    obs = expose_allowed(nxt, requested_views)
    return JointStep(obs, outcomes, events), nxt
```

- `JointMemory` owns per-match clock, IDs/generations, held controls, world
  record values and masks, temporal KV ring, tracked grids and random counters.
  Prefix initialization consumes `P` observations and `P−1` actions in order.
  The final prefix observation has not yet consumed its outgoing action.
- The input memory is immutable. Branching two actions from the same seed
  cannot overwrite either branch. Use functional updates first; optimize
  with copy-on-write only after equivalence tests. Partial reset replaces
  all fields of selected batch rows, including RNG, held inputs and cache.
- Derive draws from stable `(episode_seed, tick, event_type, entity_id)` keys.
  Render noise has a separate `view_id` namespace. Never consume a shared
  sequential RNG in camera order. Agent permutations must carry ID, generation,
  actions, memory and output indexing together.
- `tracked_views` own initialized history. `requested_views` controls output
  decoding only. Omitting a view cannot change committed memory. Starting a
  new view requires a valid prefix or a trained initializer. A state-only
  checkpoint does not silently gain visual output at runtime.
- `WorldModelEnv` translates to live spaces. One player gets the current
  singleton interface. Multiple players get keyed observations, rewards and
  end flags with `__all__` for episode flags. Never expose hidden event logs
  or simulator state to an actor through `info`. Diagnostics use a separate sink.
- Resolve every controlled input before stepping. Uncontrolled players use
  declared bots or a separately evaluated behavior model. Recorded future
  opponents are allowed only in labeled action-replay evaluation.

### Checkpoint and permission boundary

Save `config.json`, `model.safetensors`, resolved schema, train-only statistics,
action codec specs, codec identity, task/rules version, supported modalities,
clock range, capacities, split digest and code revision. Save optimizer,
scheduler, sampler cursor and RNG state separately for trusted local resume.
Use atomic checkpoints; never overwrite a valid run on a failed save.

For `joint`, replace a manually editable validation boolean with a versioned
evaluation report bound to weights, schema, task, outcome rules, policy inputs
and clock hashes. Invalidate it on any change or further fitting. A report is
evidence of measured behavior, not a security mechanism. Reject unsupported
seed shapes and mismatched field names, ordering, units or inventory rules.

Preview must expose missing outcomes as unavailable in diagnostics. The
policy-training path **must refuse** missing, unvalidated or stale outcomes.
Require a qualified rollout report before bounded policy experiments, then
require real-environment evidence before calling the checkpoint transferable.
Do not grant a preview environment permission to bypass `DecisionEnv`.

## 9. Scaling and resource limits

Start with the fixture preset. Increase capacity only after identifying a
measured bottleneck. Approximate block weights below count 3 attention modules
at `4D²` each and 2 FFNs at `8D²` each: `28 × layers × D²`. These are
**estimates for the transition blocks only**, not measured model sizes.

| Preset | Width / layers / heads | Hubs / history | Block weights | Purpose |
|---|---|---|---:|---|
| fixture | 128 / 2 / 4 | 4 / 16 | 0.92M | CPU correctness |
| small | 320 / 6 / 8 | 8 / 32 | 17.2M | First capacity study |
| medium | 512 / 8 / 8 | 8 / 32 | 58.7M | Only after small underfits |
| large | 960 / 12 / 15 | 16 / 64 | 309.7M | Configuration example, not an approved run |

With `R` records, `H` hubs and temporal window `W`, per-layer attention mixing
per streaming tick is `O(B × (R×W + 2×R×H) × D)`, plus projections and FFNs
`O(B × (R+H) × D²)`. Temporal KV bytes ≈
`2 × B × layers × R × W × D × bytes_per_element`. With fixed `H,W`, this
part grows linearly in records. Dense visibility masks, all-pairs interaction
heads, entity matching and view prediction can dominate. Profile them separately.
For many items use candidate neighborhoods only if the game exposes a valid
locality rule; never discard a valid long-distance interaction silently.

Image costs remain: one grid update per tracked view, one decoder call per
requested view, and within-view attention quadratic in patches. Benchmark
`A=1,2,4,8` and `V_requested=0,1,all` separately, after warm-up. Report
joint ticks/s, agent transitions/s, decoded frames/s, p50/p95 action-to-output
latency, peak device/host memory, and total collection/encoding/training time.
At 8 decisions/s, a real-time claim requires p95 under 125 ms **including**
all required decodes at the stated roster and hardware. Batch throughput
is not interactive latency.

Default local-only, finite step **and** time limits, stop at the first limit.
Require an explicit device, wall-time and spending ceiling plus a success
criterion before remote execution. No auto-escalation from CPU to a paid GPU.
Later scale data parallelism by sharding whole windows, never individual cameras
of a shared transition. All-reduce masked sums and counts, not worker means.

## 10. Tests and release criteria

**Proposed initial thresholds**, to freeze before looking at test results.
Failing a gate blocks the corresponding claim, not unrelated development.

### A. Deterministic protocol tests — required before fitting

- Round-trip v2 and v3 reset/terminal observations; retain final reward.
  Cover timeout, unknown cutoff, individual exit, all-player end and invalid gaps.
- Compare a single control to the declared repeat expansion, opposite deltas
  in one interval, a tap, held input, drag/release and an inactive turn.
- Shuffle record storage and camera requests; permute players and undo the
  permutation. Perturb padding, future labels and private fields with public
  consequences fixed. Require exact discrete results and FP32 agreement
  within `1e-5` for deterministic numeric outputs.
- Compare batched causal execution with streaming past cache wrap. Fork two
  branches, reset one batch row and compare the untouched row to a solo run.
  The same world must result when decoding zero, one or all tracked cameras.

### B. Cheap multiplayer fixture — the first implementation target

Use an offline 5×5 grid, two runners, one item. Each tick apply each legal
move clipped to the board; co-location is allowed. A player on the item after
movement may claim on a `take` edge. If several claim, lowest public priority
rank wins. Assign distinct ranks in the seed; **do not** use array order.
The fixture generates
ground truth. Only the predicted claim is passed to the model's reducer.
End on claim, otherwise truncate at tick 16. Render optional distinct local
RGB crops from the same world. This fixture is a test, not evidence of live
game performance.

Generate matched branches for neither, A only, B only and both. Include
out-of-reach attempts so learning the `take` bit alone cannot pass. Balance
priority and vary positions; keep every branch family together. Reserve at
least 100 unseen starts with valid branches. Compare no communication, shared
hubs and full record attention at equal update and wall-time budgets. Train
computed and learned outcomes in separate runs so rules cannot hide a bad head.

- Require **zero** duplicate claims, conservation failures and private-field
  leaks. Require ≥95% correct winner/none on held-out claim opportunities and
  ≥90% correct changed outcomes on paired branches where only B changes.
- For learned outcomes require reward MAE below both zero and train-mean
  baselines; true-end precision and recall ≥0.90. Report counts, false early
  stops, return error and error by horizon. Missing positives or negatives
  means **unverified**, not passed.
- Repeat with four players at matched task semantics. Report unseen-roster
  transfer separately from retraining. Do not claim four-player support from
  a tensor-shape test. If the time budget expires first, report incomplete.

### C. RoR2 image-only control

Use [matched-start collection](DATA_COLLECTION_DESIGN.md#matched-branches-the-highest-value-control-test).
Record idle, left, right and forward branches from verified identical starts,
separate episodes with genuine endings, and held-out seeds. Preserve yaw
units and measure the action-response lag rather than shifting labels until
scores improve. Inspect codec reconstruction before attributing blur to dynamics.

Evaluate at 1/4/8/16 steps and elapsed seconds. Require ≥90% correct horizontal
motion sign on predeclared nontrivial turns, lower paired motion error with
true actions than idle/shuffled/time-shifted controls, and lower latent MSE
than persistence on moving clips. Score each alternative against **its own**
recorded future. Report idle drift separately. Save labeled recorded/codec/
prediction videos, action traces, seeds and per-clip errors, including failures.
G2 alone cannot pass matched-intervention or terminal gates.

### D. RL usefulness

Before long imagination training, compare policy rankings and cumulative
returns on disjoint real starts. Check for high predicted rewards with no
corresponding task progress. Compare a real-only policy, behavior cloning,
and real + imagination under equal real interaction budgets, identical actor
inputs and controls. Report wall time separately. Use paired evaluation seeds
and bootstrap by match, not by correlated frames. Claim improvement only
with a positive lower 95% confidence bound for real return versus the strongest
baseline and no success-rate regression. Never promote from video metrics alone.

## 11. Implementation order and migration

Paths below are relative to `vidyagym/` unless prefixed `tests/`. New modules
are proposals. Land each stage independently; no rewrite of legacy weights.

1. **Schema and fixtures.** Add `data/world_schema.py` and
   `tests/train/fixtures/pickup.py`. Define field/action specs, role codecs,
   identity maps, clock provenance and split grouping. Add v2→joint read
   adapter and contract tests in `tests/train/test_joint_data.py`. Exit: A's
   data tests pass without importing a video model.
2. **Storage and windows.** Extend `data/recorder.py`, `dataset.py` and
   `windows.py` with opt-in v3 writing, view indexing and `JointWindows`.
   Reuse `train/wm/codecs.py` for reset-inclusive per-view shards. Exit:
   round-trip the fixture, including missing cameras and terminal rewards;
   load G2 read-only without state. Keep legacy readers and commands intact.
3. **State transition.** Add joint types and reset functions in `train/wm/core.py`,
   typed encoders in `conditioning.py`, and `joint.py` for temporal blocks,
   communication, typed heads and `step_joint`. Add `outcomes.py` for event
   reduction and rules; reuse `reward.py` transforms. Exit: A and two-player
   B, deterministic branches and train/reload parity, before rendering work.
4. **Trainer and CLI.** Generalize `train/wm/pipeline.py` behind backend
   capabilities; preserve `IMAGE_BACKENDS` compatibility. Extend `cli/wm.py`
   with `wm fit --architecture joint --config …`, bounded `wm evaluate-joint`
   and machine-readable reports. `wm train` stays Waypoint-specific. The
   fixture can use the core training loop directly before CLI support.
5. **Views.** Add `train/wm/views.py` for frozen features, view-local prediction
   and projection. Extend `env.py` to accept view IDs independent of agents.
   Test `tests/train/test_joint_views.py` on state, RGB and hybrid runs.
   Exit: four-player B and separate C results, not a combined score.
6. **Transfer.** Enforce report binding in `train/transfer.py`, `image.py`
   and the joint wrapper. Add `tests/train/test_joint_transfer.py` for
   stale evidence, invalid modes, privacy and time-limit bootstrapping.
   Exit: bounded D evaluation on a qualified live environment.

Each stage must keep the [image predictor](../tests/train/test_wm_predictor.py),
[WDDQ](../tests/train/test_wm_wddq.py), [episode](../tests/train/test_wm_episodes.py),
[Waypoint](../tests/train/test_wm_waypoint.py) and
[transfer](../tests/train/test_transfer.py) tests green. The first code
change should be the fixture and schema, not a new large training job.

## 12. Research decisions

This combination is a **VidyaGym proposal**, not a reproduction or a published
end-to-end result. The citations support individual choices:

- [MASS](https://arxiv.org/abs/2608.06257), §§7–9: separate typed world
  evolution from camera queries. The 5.66M compact Snake model and the
  1,024-entity stress test are not a real-time 1,024-camera benchmark.
- [MARIE](https://arxiv.org/abs/2406.15836), §3: aggregate joint actions and
  local evidence with shared weights. Its local imagined observations do not
  enforce our global event constraints.
- [MATWM](https://arxiv.org/abs/2506.18537v2), Tables 3 and 6: predict reward
  and continuation in latent space. Its ~13M sizing data is for SMAC, not
  RoR2 RGB. Predict teammate behavior only when controls are unknown.
- [Gamma-World](https://arxiv.org/abs/2605.28816), §§3–5: test fixed hub
  communication and exchangeable agent roles. Two-to-four-player results
  do not imply unrestricted player counts.
- [DONK](https://arxiv.org/abs/2612.17162), Table 4 and Appendix A.5:
  small residual state dynamics are worth testing. Simulate-then-render can
  still attribute actions incorrectly; measure causality as well as agreement.
- [Beyond Pixels](https://arxiv.org/abs/2612.07837), Appendix K: compare
  real policy return at fixed compute. Its small transition model is not
  the cost of a full renderer or proof of joint multiplayer control.
- [MIRA](https://arxiv.org/abs/2607.05352), §6.6: single-view pretraining
  can help subsequent **synchronized** multi-view training. It does not
  replace joint data. [WDDQ](https://arxiv.org/abs/2612.06312), §3.2:
  keep optional spatial refinement separate from causal prediction.
