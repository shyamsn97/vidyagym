# VidyaGym: game-specific world models

**Status:** The single-view [image training path](#image-training-path) is
implemented. Multiplayer and variable entity schemas below are design goals.
For the proposed `joint` backend, start with the
[multiplayer implementation spec](MULTIPLAYER_WORLD_MODEL_DESIGN.md). It
supersedes the illustrative API and size estimates below, not the measured
results or working commands.

For the proposed **MIRA video backend**, see the
[modular architecture, diagrams and encoder options](MIRA_WORLD_MODEL_DESIGN.md)
and [RoR2 example configuration](mira-ror2.example.yaml).

For the state-first experiment, see [shared state and optional video](SCWM_WORLD_MODEL_DESIGN.md).
It tests RoR2 steering in three stages: predicted pose, rendering from recorded
pose, then rendering from predicted pose.

Train a small simulator per game first. Keep the dataset, action semantics and rollout interface
common across games. [Waypoint + LoRA](WAYPOINT_WORLD_MODEL_DESIGN.md) remains a
comparison backend, not a dependency of this design.

See [agent-driven data collection](DATA_COLLECTION_DESIGN.md) for teacher
discovery, diverse policy scripts, matched branches, budgets and when faster
collection is valid. A teacher belongs to the environment or collection recipe,
not to a trained model.

**One match has one history.** At each tick, all players act on the same world.
Advance it once, compute outcomes once, then show each player their own view.
The number of cameras must never determine what happened.

Examples of the same interface:

- **RoR2:** predict movement and camera motion from keys and relative mouse input.
  Use recorded position and orientation when available. Render a third-person view.
- **Slay the Spire or computer use:** predict hover, selection and drag effects from
  absolute pointer events. A hand of cards can be a variable-length list; a
  screenshot-only recording need not have a hand annotation at all.
- **Two-player co-op:** if A picks up the only item, it disappears for both players.
  Only A's inventory changes. B should not see A's private inventory, and turning
  B's camera off must not bring the item back.

## Image training path

`vidyagym wm fit` trains from a v2 dataset with RGB and `train` / `val` splits.
Use the `wm` extra and install ffmpeg/ffprobe. The RoR2 smoke test uses the
recorded actions and elapsed time, but **no game state**:

```bash
vidyagym wm fit --architecture wddq --tiny --device cpu \
  --data examples/ror2/train_drift_1212/dataset_g2/dataset_g2 \
  --out runs/ror2-wddq --cache runs/ror2-cache \
  --steps 100 --seq-len 16 --batch-size 2
```

Use a fresh output directory for each run. The default codec is a pinned TAESD
download. For offline use, add `--codec-checkpoint PATH` pointing to a local
single-shard image checkpoint with embedded TAESD. Only its frozen codec is
loaded. `--tiny` uses 64×128 pixels; the normal preset uses 256×512. To compare
the existing deterministic baseline, switch to `--architecture predictor`.
The old `wm train` / `eval` / `rollout` commands are Waypoint-specific.

- `checkpoint/` is a self-contained Transformers checkpoint. `metrics.json`
  records training loss, window IDs, held-out latent MSE versus repeating the
  initial frame and, for WDDQ, reward MAE versus zero and terminal counts.
  The quick evaluation uses the first valid window of up to eight validation
  episodes. It feeds back predictions for the entire horizon. This is a smoke
  test, not policy validation.
- `comparison.mp4` shows recorded RGB on the left and generated RGB on the right
  for the first of those windows. Playback uses rounded measured FPS; model
  inputs use individual timestamp deltas, falling back to the configured period.
- `--condition-state` (WDDQ only) requires a fixed-width observed state per frame.
  Both networks condition on the **current** observation state. A head learns
  deltas in symlog space; only the initial state is supplied during rollout.
  Missing/mismatched state is rejected, never replaced with privileged data.
  Reward and true termination are supervised from the outgoing transition, not
  inputs. Timeouts break windows but are not positive termination labels.

### What `wddq` means here

This is a native **single-frame adaptation** of [WDDQ §3.2](https://arxiv.org/html/2612.06312v1),
not a reproduction of the [official Minecraft checkpoint](https://huggingface.co/PLAN-Lab/WDDQ).
The causal predictor uses spatial attention, a PyTorch gated delta recurrence,
action tokens, adaptive RMS normalization, and tube masking during training.
The spatial rectified flow sees a detached prediction and samples with Euler
steps. The two networks have separate conditioning weights. The outcome and
optional state heads read detached predictor features. Unlike the authors'
implementation this uses learned grid positions, a frozen one-frame TAESD codec,
and AdamW. No four-frame latent resampling, causal pixel diffusion decoder,
fused training kernels, or compatibility with the official weights is implied.
For the unmodified Minecraft demo, follow the [upstream CUDA instructions](https://github.com/PLAN-Lab/WDDQ).

### Python entry points

`vidyagym.world_model(architecture, dataset, codec, condition_state=False, **options)`
creates a backend. Register a single-view implementation in `IMAGE_BACKENDS`
with `from_dataset`, `training_step`, `init_memory` and `step` (including `dt`).
The shared `TransitionWindows` indexes memory-mapped full-observation shards
from `precompute_latents(..., include_reset=True)`. Each sample has `L+1`
latents, optional `L+1` states and `L` actions, durations and labels.
`WorldModelTrainer.fit` updates trainable parameters only; `evaluate` takes a
collated batch. For unlabeled visual pretraining set `predict_outcomes=False`
on the WDDQ factory. This does not turn arbitrary Diffusers pipelines into
interactive world models.

```python
from vidyagym.train.wm import WDDQWorldModel

model = WDDQWorldModel.from_pretrained("runs/ror2-wddq/checkpoint")
# rgb: uint8 HWC seed at model.config.frame_hw. Also supply init_state for hybrid models.
env = model.as_env([{"init_rgb": rgb}], preview=True)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

`preview=True` is for inspection. `as_env()` for RL and the `DecisionEnv`
transfer wrapper reject unvalidated WDDQ checkpoints. Training clears the
validation flag; it is not set automatically by a low training loss. G2
contains no true endings, so this dataset alone cannot qualify a checkpoint.

### Reproduce the isolated state test

Run `pytest -q -m slow tests/train/test_wm_wddq.py`. Two training examples
share a zero image latent and identical controls, but opposite initial states.
The test fits 100 updates and checks that the generated latent, reward and
termination separate the branches under identical sampling noise. It tests
whether state can disambiguate the outputs, not real-game generalization.
The regular tests also change all future observations after seeding to check
that rollouts do not read them.

## First experiment

**Can one GPU train a small model that follows actions and rolls out faster
than real time?** Start with one RoR2 player, one camera and the existing G2
recordings. No new collection infrastructure, multiplayer implementation,
state simulator or diffusion refiner is needed for this test.

1. **Cache once.** Check frame/action alignment and the observed camera delay.
   Encode each frame independently with a frozen image codec. Inspect the
   reconstruction before blaming the predictor for lost detail.
2. **Fit one clip.** Train a small causal predictor from scratch with next-latent
   MSE, ordered per-tick actions and elapsed time. Reuse episode 0, observations
   25–40 as context and 41–56 as targets. After reloading, feed predictions back
   for all 16 steps. Compare against repeating the last frame and show the
   recording, codec reconstruction and rollout with labels. This tests learning,
   not whether actions matter.
3. **Test control.** Fit on the training split and compare recorded, idle and
   shuffled controls from identical held-out prefixes. Score camera direction
   and displacement against recorded motion. If the dataset lacks matched
   starts, collect just those branches at 1× to check alternative outcomes.
   Do not score a different action against the original future as its target.
4. **Time both paths.** Report encoding time separately, training wall time to
   a fixed rollout error, peak VRAM, and batch-one ticks/s with and without RGB
   decoding. At 8 Hz, real-time playback needs one decoded step every 125 ms.
   Compare against Waypoint on the same hardware, clips and output resolution.

If it memorizes but ignores controls, investigate timing and action coverage
before scaling. If it follows controls but runs slowly, profile prediction and
decoding separately. A ten-hour dataset is not the starting requirement.

### Implemented RGB baseline

[VisualWorldModel](../vidyagym/train/wm/predictor.py) is the single-view,
binary-button + continuous-control baseline. The [G2 runner](../examples/ror2/train_predictor.py)
requires CUDA, the `train` and `wm` extras, ffmpeg, and existing v2 recordings:

```bash
python examples/ror2/train_predictor.py --data /path/to/dataset_g2 --out /path/to/new_run
```

The default runs two independent fits. `--mode clip` selects a checkpoint by
16-step rollout MSE on one training window. `--mode split` trains from scratch
on train episodes and evaluates the final checkpoint on validation episodes.
Each saves a self-contained `checkpoint/`, a curve, and labeled comparisons.
Load with `VisualWorldModel.from_pretrained(path)`. For a T-frame prefix pass
T−1 outgoing actions and durations to `init_memory`; then `step` once per tick.

On one L4 the 34.35M-parameter model memorized the clip in 76 s (26.89 dB
vs 26.90 dB codec reconstruction). The separate split fit took 264 s and
generated 67 decoded frames/s at batch one, but scored **14.64 dB vs 15.09 dB
for repeating the last observation** over 40 validation windows. Step-16
latent MSE rose from 0.282 with recorded history to 0.535 with generated
history. This is a fast baseline, not a validated simulator for RL.

### RoR2 rollout study

Run [the follow-up](../examples/ror2/predictor_study.py) from the repository
root with the G2 dataset and the `--out` directory from the baseline above:

```bash
python -m examples.ror2.predictor_study --data /path/to/dataset_g2 \
  --baseline /path/to/new_run --out /path/to/study \
  --runs baseline control feedback one four transport warp hard --seconds 540
```

Each run needs a fresh output subdirectory. `hard` reuses `transport/checkpoint`.
All scores below are pooled RGB PSNR against the recording over the same 40
validation windows (episodes 12–15, 16 real frames then 16 simulated frames).
The four video rows are the recording, one-step predictions refreshed with
real history, independent simulation with recorded actions, and independent
simulation with zero future controls. Only recorded actions have matching video.

- Replaying the old checkpoint in batches of eight scored 14.65 dB. Continuing
  it for 600 one-step updates (`control`) scored 14.82. With the same sampled
  starts and 200 updates each at horizons 2, 4 and 8 (`feedback`), it scored
  14.86. This reduced final latent MSE from 0.518 to 0.447 but did not beat
  the fixed frame (15.09 dB). Training averages prefix and rollout losses,
  backpropagating through generated latents and attention caches.
- `one` and `four` trained from scratch for 1,200 updates on the first one
  and four episodes (12.98 and 14.48 dB). The original 12-episode model had
  3,000 updates; this is not an equal-compute scaling curve.
- `transport` trained from scratch on all 12 episodes for 1,200 updates,
  with horizons 1/2/4/8 for 480/240/240/240 updates. It scored **16.70 dB**,
  ending at 0.350 latent MSE, and generated 64.6 decoded frames/s on an L4.
  An optional motion prior shifts TAESD cells before blending with stationary
  content and adding a bounded learned correction. The G2 runner specifies
  a two-tick delay and approximate image motion of −2.8 px/degree yaw and
  +2.35 px/degree pitch at 512×256. These are recording-specific, not global
  defaults. They come from median training-image displacement per command
  above 3 degrees using phase correlation on the central crop.
- `warp` moved every cell with no learned correction (16.02 dB). It matched
  rough horizontal motion direction more often than `transport` (94% vs 81%
  over 424 moving transitions). `hard` used nearest sampling and binary masks
  at inference (16.79 dB) but tore edges. Neither rendering sustained scene
  detail over two seconds. An improved pixel score is not evidence of correct
  gameplay dynamics. These are repeated validation measurements, not a new
  locked test set. Scene familiarity is visual; G2 does not store map IDs.

### Does the action select a memorized future?

Use the original predictor without the motion prior. Starting with the
one-episode fit above, [overfit the full episode](../examples/ror2/overfit_episode.py)
and run the [paired experiment](../examples/ror2/branch_episode.py). Use new
output paths. Only `collect` needs the live `ror2/stage` environment.

```bash
python examples/ror2/overfit_episode.py --data dataset_g2 --checkpoint study/one/checkpoint --out full_ep0
python -m examples.ror2.branch_episode probe --checkpoint full_ep0/checkpoint --data dataset_g2 --out probe
python -m examples.ror2.branch_episode collect --out live11
python -m examples.ror2.branch_episode fit --pair live11/pair.npz --checkpoint full_ep0/checkpoint --out fork
```

`probe` starts four 184-step replays from the same picture. Only the original
inputs have ground truth (27.24 dB). Idle, reversed yaw/pitch and shuffled
control sequences all diverged immediately and lost detail. This establishes
sensitivity, not correctness.

`collect` runs two native resets on golemplains2 (seed 11, Drizzle), not a
save-state restore. After 40 common actions the measured player positions
and headings matched, and the pictures scored 43.26 dB against each other.
Both then held forward for 32 ticks. Only commands 40–47 differed: −9° or
+9° yaw per tick, producing actual turns of −72° and +72°.

`fit` uses the left recording as the shared training prefix through frame 40,
then each run's actual continuation. Starting from the episode-zero checkpoint,
2,400 updates took 586 s on an L4. After reload, replay each separately from
the same frame 0, with no path ID or further images. The first 40 generated
frames were pixel-identical. Over frames 41–72 the left prediction scored
28.83 dB against its own recording vs 19.19 against the other; the right
scored 28.22 vs 18.89. Both matched their own codec reconstructions above
50 dB on every post-fork frame. The video shows real paths above predicted
paths. This tests action-conditioned memorization of two trained paths only.

### Scaling full-episode memorization (4, 8, and 16 episodes)

Run [the scaling script](../examples/ror2/scale_memorization.py) on `dataset_g2`
(16 complete 184-step episodes, 23 s each at 8 fps) with the same 34.35M-parameter
`VisualWorldModel` (frozen TAESD codec, no motion prior, no diffusion). Each run
trains strictly from scratch on only the selected episodes: 1,000 one-step
teacher-forcing updates on random 16-frame clips (`batch_size=8`, ~198 s) followed
by ~1,000 full-timeline scheduled-sampling updates (`batch_size=2`, `T=184`,
`p_pred: 0 → 0.85`, ~605 s, peak ~12.1–12.2 GiB on one L4), then reloads the best
checkpoint and evaluates uninterrupted 184-frame rollouts from frame 0 on every
episode.

```bash
python -m examples.ror2.scale_memorization --data dataset_g2 --cache taesd_full_cache \
  --out scale/n4 --episodes 4 --warmup-steps 1000 --steps 1000 --batch-size 2 --lr 1.2e-4 --seconds 600 --encode-all
python -m examples.ror2.scale_memorization --data dataset_g2 --cache taesd_full_cache \
  --out scale/n8 --episodes 8 --warmup-steps 1000 --steps 1000 --batch-size 2 --lr 1.2e-4 --seconds 600
python -m examples.ror2.scale_memorization --data dataset_g2 --cache taesd_full_cache \
  --out scale/n16 --episodes 16 --warmup-steps 1000 --steps 1000 --batch-size 2 --lr 1.2e-4 --seconds 600
# Extended 2x-compute controls (+1,000 full-timeline steps at p_pred=0.85):
python -m examples.ror2.scale_memorization --data dataset_g2 --cache taesd_full_cache \
  --out scale/n4_2x --episodes 4 --resume scale/n4/checkpoint --p-start 0.85 --steps 1000 --batch-size 2 --lr 1.2e-4 --seconds 600
python -m examples.ror2.scale_memorization --data dataset_g2 --cache taesd_full_cache \
  --out scale/n16_2x --episodes 16 --resume scale/n16/checkpoint --p-start 0.85 --steps 1000 --batch-size 2 --lr 1.2e-4 --seconds 600
```

At equal compute (~800 s total, one L4), uninterrupted 184-frame quality degraded
monotonically as episode count grew and per-episode passes shrank: `N=4` (500
passes/ep) scored 22.26 dB vs codec (21.80 dB vs game, mean latent MSE 0.190);
`N=8` (243 passes/ep, including idle episodes 5–6) scored 20.43 dB vs codec
(18.70 dB on the 6 active episodes, MSE 0.233); `N=16` (119 passes/ep) dropped
to 16.33 dB vs codec (16.07 dB active, MSE 0.358), where rare biomes (episode 12
snow and episode 8 dark cliff) collapsed into the green dataset average by frames
92–184. Continuing `N=4` for another 603 s (`n4_2x`, 990 total passes/ep) cut MSE
in half to 0.091 and jumped to **26.57 dB vs codec** (24.99 dB vs game against a
27.61 dB codec ceiling; every episode above 25.1 dB with sharp terrain and enemies
through frame 184). Continuing `N=16` for another 607 s (`n16_2x`, 238 total
passes/ep, matching `N=8`'s pass budget) reduced MSE from 0.358 to 0.265
(18.44 dB vs codec; min episode up from 10.67 to 14.41 dB) and stopped biome
collapse on episodes 8 and 12, though backgrounds remained soft. Together, this
separates optimization budget from model capacity: 34.35M parameters can hold at
least 4 distinct complete trajectories cleanly, while scaling to 16 trajectories
needs proportionally more passes per episode and still loses fine texture as
passes-per-episode and shared capacity tighten.

## Minimal Python pipeline

Target API, not runnable as a whole today:

Open the same [trajectory dataset](DATASET_IMPLEMENTATION.md) used for
policy training. Collection is independent of model construction.

```python
import vidyagym as vg

dataset = vg.Dataset("data/ror2")
model = vg.WorldModel.from_dataset(dataset, size="small", refiner=False)
trainer = vg.WorldModelTrainer(model, dataset)
trainer.fit()
model.save_pretrained("models/ror2")

model = vg.WorldModel.from_pretrained("models/ror2")
sim = vg.WorldModelEnv(model, mode="hybrid")
```

Use composition. A new game with supported field types should require **no
new model subclass**. Keep three contracts, evolving the existing
[base classes](../vidyagym/train/wm/core.py) rather than building a parallel API:

- `BaseCodec`: `encode(pixels)` and `decode(latents)`.
- `BaseDynamics` (generalizes `BaseStateDynamics`): `loss(batch)` and
  `step(memory, joint_actions, dt)` for the shared transition.
- `BaseWorldModel`: `loss(batch)`, `init_memory(context)` and
  `step(memory, actions, *, dt, views)` returning `(WorldStep, WorldMemory)`.

`WorldMemory` is internal branchable state: shared history, input state,
view-keyed caches, clock and random streams. Stepping must not mutate the
input memory. `WorldStep` carries permitted observations and outcomes; the Gym
wrapper maps these to the live environment interface and enforces time limits.
Encoders, predictors, refiners and output heads are ordinary PyTorch modules.
Model size changes width and depth, not the interface or the meaning of an action.

## 1. What runs on each tick

There are three independently trainable parts. The first two predict what happens;
the last one improves appearance. Sizes below are starting budgets, not measured
requirements or performance claims.

1. **Shared dynamics (initially 15–30M parameters).** Read history, elapsed time,
   the joint action and available state. Predict the next shared world, per-agent
   rewards and episode termination. Use normalized changes for continuous state,
   wrapped differences for angles, and classification for discrete events such as
   spawning or switching turns. Prefer task rules for outcomes computable from
   predicted state. Keep a learned memory for information not in the state schema.
2. **Visual predictor (30–60M).** A causal network predicts the next spatial
   latent with MSE, using the view's visual history, camera, actions and permitted
   projections of the next world. Share weights across views. Start with a frozen
   **single-frame** image codec so one prediction can be decoded immediately.
   Check that codec round trips preserve small HUD elements and UI text first.
3. **Optional visual refiner (15–30M).** A spatial rectified-flow model conditions
   on the detached prediction and the same view-local controls. It can improve
   texture; it must not decide who picked up the item. Train it only after the
   predictor follows actions. Do not backpropagate its loss into the predictor.

This combines [Beyond Pixels](https://arxiv.org/abs/2612.07837)' separation of
state transitions and rendering with [WDDQ](https://arxiv.org/abs/2612.06312)'s
separate latent predictor and diffuser. Beyond Pixels' small transition models
still used a separate large renderer. WDDQ's low GPU-hour result used a dataset
of roughly 500 hours. Neither paper establishes a data budget for RoR2.

### Rollout contract

Conceptual pseudocode, not a new public API:

```python
memory = initialize(observed_prefix, schema, seed)
for actions_by_agent, dt in decisions:
    inputs = encode_ordered_actions(actions_by_agent, dt, memory.input_state)
    world, outcomes = advance_once(memory, inputs, dt)
    views = predict_view_latents(memory, world, inputs, tracked_view_ids)
    memory = commit(world, views, inputs)
    observations = expose_allowed_observations(memory, requested_view_ids)
    yield observations, outcomes
```

`initialize` reads only the observed prefix. `advance_once` never reads future
recordings. In RGB-only mode it advances shared **latent** memory from past
visual evidence and joint actions, not a dummy vector of zeros. That memory is
the common source of events for all views. The visual predictor and shared latent
memory can be trained together through next-latent loss.

**Tracked views** have initialized history. **Requested views** are the subset
decoded for output. Keep the committed predictor latents for all tracked views
even when skipping RGB decode. The optional refiner is output-only in the first
version. Adding a previously untracked camera requires a valid prefix or a
trained view initializer; never copy another player's frame. A true state-only
run skips the entire visual path and cannot resume it without initialization.

## 2. Variable state is a schema, not one universal vector

Two questions must stay separate: **what information exists in this recording?**
and **what information will be available when the model runs?**

Each game declares a versioned schema. Each field has a name, type, units,
scope (world, agent or entity), visibility and normalization rule. For example:

```yaml
# Illustrative model schema, not a vidyagym.yaml setting.
world:
  phase: {type: categorical, visibility: public}
agent:
  position: {type: vector, size: 3, units: m, visibility: simulator}
  health: {type: float, range: [0, 100], visibility: owner}
  yaw: {type: angle, period: 360, units: degrees, visibility: owner}
entity_sets:
  cards:
    identity: instance_id
    fields: {kind: categorical, cost: integer, selected: bool}
    visibility: owner
```

Infer structure and bounds from Gymnasium spaces (`Dict`, `Box`, `Discrete`,
`MultiBinary`, `MultiDiscrete`). The plugin supplies semantics that structure
alone cannot express, such as circularity, units, identity, missingness and
visibility. Save the resolved schema with the dataset and checkpoint. Never
guess semantics from the game name, genre or capture rate.

A shared type registry selects validation, normalization, input projection,
prediction loss and decoding for `float`, `integer`, `bool`, `categorical`,
`vector`, `angle`, `image` and `entity_set`. For example, 359° and 1° are 2°
apart; an integer count is not automatically a category ID. Structural inference
must allow explicit overrides. A genuinely new type gets one reusable handler.

Schema-derived projections turn named fields and entities into fixed-width
tokens. A checkpoint knows its schema; it does **not** silently accept arbitrary
unseen fields, units or games. Keep stable entity IDs across ticks, not list
indices. Batch variable counts with padding and masks. Set capacity per schema;
report overflow rather than silently truncating. Predict presence separately
from attributes so a disappeared entity is not a zero-position entity.

Keep separate masks for **exists**, **input known**, **target labeled** and
**visible to this player**. Zero health is a value; missing health is not. A
hidden entity may exist and have a training label without being visible to the
policy. Compute each loss only over valid labeled targets. A delta target needs
both endpoints for the same entity; train spawns on initial values instead.

### Supported configurations to train and test

- **State only:** advance explicit state without video. Useful for fast RL only
  if state and history suffice to predict outcomes and the policy can consume
  the corresponding live observations.
- **State + RGB:** initialize from allowed prefix state, predict subsequent state,
  and render from predictions. A simulator may own privileged state without
  exposing it to the player.
- **Partial or intermittent state:** encode known fields with their masks and
  time since observation. Use memory and past pixels for the rest. Train with
  field/group dropout and real missingness. If labels are training-only, use
  them as auxiliary targets, never required rollout inputs.
- **RGB only:** train without explicit state inputs or state losses. Require
  reward/terminal labels or trusted task rules before offering imagination RL.
  A video generator alone is not an RL environment.

Record supported modes in the checkpoint. Reject an unsupported combination
instead of filling unavailable inputs with zeros. **Recorded future state** is
permitted for supervised training and a separately labeled *oracle rendering*
diagnostic only. Report autonomous rollouts separately. Train the renderer on
predicted as well as recorded state to expose it to transition errors.

## 3. Actions: one interface, different meanings

Keep the [standard Gym input space](../vidyagym/gym/input_space.py). The world
model consumes the controls actually applied, not a game-specific teacher's goal.
Encode fields by name and units, not by assuming the first two floats are a mouse.

- **Keys and mouse buttons:** represent simultaneous holds and press/release
  edges. Carry held state across ticks and reset it at episode boundaries.
- **Relative mode (`cursor_mode=0`):** `yaw` and `pitch` are signed requested
  angle deltas in degrees, not absolute camera orientation. Encode direction and
  compressed magnitude. Actual camera motion is an outcome, not an input.
- **Absolute mode (`cursor_mode=1`):** `cursor_x`, `cursor_y` are normalized
  window coordinates in `[0,1]`. Transform them with the same crop, resize and
  padding as the image. Use 2D positional features and sample the previous
  visual grid at the pointer. Preserve the previous position and button state.
- **Both modes:** encode signed scroll, mode, control availability and elapsed
  time. Mask the inactive coordinates. A stationary cursor is not a command to
  move to the center. Allow switching modes mid-episode, e.g. opening a menu.

Preserve action order **within** a model window. A card drag is hover → press →
move while held → release. Changing the release location must change the target.
Likewise, left then right is not idle even if the total angle is zero. Use one
ordered token group per agent per tick. If several events occur between samples,
record timestamped sub-events or collect at higher frequency; a final button
snapshot cannot reconstruct a click. Text entry would need an explicit ordered
text/event extension, not a pair of mouse coordinates.

## 4. Time, data and multiplayer

Use the [v2 recorder](../vidyagym/data/recorder.py) convention: `T + 1`
observations and `T` outgoing transitions. `action[t]` acts on `obs[t]` and
leads to `obs[t+1]`, `reward[t]`, `terminated[t]` and `truncated[t]`. Retain
the final observation. A time limit is not a learned game termination.

Start with one transition per recorded control tick. A policy decision may span
several ticks; a codec may group several frames. These are **different clocks**.
Store actual timestamps, tick IDs, action application times when available and
the control-repeat rule. Hold keys across repeats, but do not replay the full
mouse delta or click each tick. Test isolated inputs against observed responses.
Correct capture offsets; model genuine delayed effects with action history.
Never advance a live prediction using an action the policy hasn't chosen yet.

For `N` agent slots and `V` camera streams, keep these axes independent:

- Joint actions: `[T, N, K]` discrete and `[T, N, C]` continuous. Per-agent
  rewards: `[T, N]`. Episode flags: `[T]`. RGB: `[T+1, V, H, W, 3]`.
- Proposed additions: agent presence, turn/eligibility and action-valid masks;
  view validity and ownership; per-field state masks and variable entity records.
  A player waiting their turn, a missing recording and a genuine no-op differ.
- Key agents, teams, entities and cameras by stable IDs. Map each view to its
  owner explicitly. Collect simultaneous actions before advancing any player.
  Uncontrolled players need a declared policy or modeled behavior; recorded
  future opponent actions are not available in autonomous simulation.
- Use shared world randomness and separate deterministic per-view streams keyed
  by episode, tick and view ID. Reordering or suppressing outputs cannot change
  outcomes or other views. Reset only finished batch rows. A player leaving is
  not a match reset; clear that slot's history before reusing it.
- Filter private information **before** view conditioning and policy exposure.
  A centralized simulator may know all hands; a player's renderer and policy
  must not receive opponents' private card tokens, input traces or spectator
  images. Test hidden-information changes with public consequences held fixed.

## 5. What we can reuse and what is missing

- [Dataset](../vidyagym/data/dataset.py) and [windowing](../vidyagym/data/windows.py)
  already distinguish agent and view axes. `extract_global_state` currently
  flattens or pads to a configured width. Add a schema-aware path and masks;
  do not infer entity identity or missing fields from that flattened vector.
- [ActionEncoder](../vidyagym/train/wm/conditioning.py) already supports ordered
  slots and agent tokens. Add named, mode-aware projections, cursor grounding
  and per-agent validity. Keep legacy checkpoint behavior separate.
- [FlowStateDynamics](../vidyagym/train/wm/state_wm.py) is the dense-state
  baseline. Extend it with masked entity inputs and typed output heads. Do not
  assume its current fixed-width state covers variable rosters or partial state.
- Reuse the [world-model interface](../vidyagym/train/wm/core.py) and
  [Gym wrapper](../vidyagym/train/wm/env.py). Add view-keyed memory and explicit
  observation filtering. [Waypoint](../vidyagym/train/wm/waypoint.py) currently
  uses agent 0 for visual generation; accepting joint actions in the wrapper is
  not evidence of multi-view simulation.

Save schema hashes, normalization statistics, supported modes, clock and control
units, codec revision, agent/view mapping rules and training split identity with
each checkpoint. Validate them on reload. Fit statistics on training data only.
Split by match and starting seed **before** windowing; keep all branches and
camera views of one start in the same split.

## 6. Build order and evidence required to scale

1. **Replay fixtures first.** Round-trip a camera impulse, a drag and a joint
   action. Check exact event order, time, terminal reward and reset boundaries.
   Changing padded values must not affect predictions or losses.
2. **Prove controllability.** Fit a small single-game predictor without a
   refiner. Overfit one clip, then collect matched starts with idle, left,
   right and forward branches. On held-out starts, require correct motion
   direction and lower motion error with true actions than with idle, shuffled
   or time-shifted actions. Repeat with the same UI start and two drop targets.
3. **Prove state handling.** Compare no state, masked state, predicted state and
   oracle rendering on the same clips. Report position/angle error, event and
   reward accuracy, termination calibration and visual drift by horizon. Changing
   future labels must not change autonomous predictions.
4. **Prove multiplayer.** Use a synchronized two-player pickup fixture. Swap
   agent order, request zero/one/both views and reset one batch row. Require one
   pickup, consistent visible consequences, unchanged rewards/world state across
   view selections, and no private observation changes for the other player.
5. **Scale the demonstrated bottleneck.** Collect diverse teacher branches
   before increasing model size. Improve dynamics for motion errors, the codec
   for unreadable reconstructions, and the refiner for blurry but correct
   predictions. Compare against persistence and Waypoint at matched horizons,
   data and compute. Measure simulated ticks/s, end-to-end latency, memory and
   throughput by view count. For RL, the final test is performance on disjoint
   real-game seeds with the same policy inputs and controls.

The first deliverable is **a small controllable model**, not a universal
checkpoint. Passing the RoR2 test does not establish UI control, partial-state
support or multiplayer consistency. Each needs its own evidence.
