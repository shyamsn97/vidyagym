# VidyaGym world model: shared state and optional video

**Status: [modular combined rollout](#run-the-modular-preflight) implemented.
The [two-turn test](#paired-steering-overfit) measures memorization, not RL
readiness.** The [state-only steering](#run-the-pose-pilot)
and [recorded-pose renderer](#run-the-renderer-pilot) results below are from
earlier, independent experiments. They are not scores for the combined model.

**First question:** starting from the same RoR2 scene, can changing only the
steering command make both the predicted player and the camera turn the right
way? Test the player first, then the camera, then both together. Do not fund a
larger video run until we know which part works.

Jump to [the steering fixture](#freeze-the-test-before-fitting),
[training pseudocode](#1-prepare-the-training-windows),
[one simulated tick](#4-advance-one-match-tick) or
[the paired evaluator](#5-evaluate-steering-without-leaking-the-answer).

## One step, one world

Two flow-matching transformers do different jobs. The **transition model**
predicts what changes. The **renderer** predicts what those changes look like
from each requested camera. Train them separately; use them together in one
environment step. Rendering zero, one or four views must not change the outcome.

![One transition updates the shared world and rewards. Each optional renderer reads that result and updates only its own history.](figures/scwm-step.png)

For example, if two players try to open one chest, resolve one purchase,
debit one buyer, update one chest and create one pickup. Both players' views
read that result. A map overlay can draw the same records directly. The
renderer should not decide ownership or roll for loot a second time.

### What the model remembers

- **Static context:** cache the stage layout and navigation data once per
  actual layout, when available. Keep randomized spawns separate. A scene name
  or seed alone is not a map.
- **Persistent state:** retain typed records with stable IDs for players,
  entities and objectives. Update changed fields; preserve an opened chest
  until an explicit reset or removal. Out of view does not mean deleted.
  Keep unknown fields distinct from zero. Evolve off-screen entities that
  can still affect play; only limit the renderer's selection by camera.
- **Short history:** start with 16 ticks at nominal 8 Hz for movement and
  appearance. Drop old frames, not world records. Clear history on reset.
  A returning camera may still lose visual details absent from state; test
  revisits before adding a visual memory system.

This bounds the video history, not the cost of arbitrarily many entities.
A wrong predicted event can persist, too. Log the event stream for replay.

## Run the modular preflight

The [RoR2 example](../examples/ror2/scwm_pilot.py) takes eight real G2 frames,
then predicts two steps twice, with identical state noise and controls. It
requires bitwise-identical state, reward and termination with and without RGB.
Only the codec has trained weights. This is an offline wiring check, **not a
video quality or steering test**. It does not launch Modal.

```sh
root=runs/ror2/mira_taesd_1214
.venv/bin/python -m examples.ror2.scwm_pilot --cache "$root/ep0.pt" \
  --decoder "$root/modal_a100/ep0/decoder/decoder.pt"
.venv/bin/python -m pytest -q tests/train/test_scwm.py
```

Use the [cache instructions](../examples/ror2/MIRA_OVERFIT.md).
Omit `--decoder` for the stock TAESD decoder. The [bundled MIRA code](../vidyagym/train/wm/backbones/mira)
comes from [b6d49c53](https://github.com/mira-wm/mira/tree/b6d49c53af1fab7bcefbc24679ef12d0d70c2b48)
under Apache-2.0. Neither the old RGB baseline nor the new model requires an
external MIRA install. State-only inference needs no video codec.

### Paired steering overfit

#### Recommended: resume only the renderer, then check readiness

Keep the trained state paths, codec and prompt fixed. `--stage diffusion`
loads the earlier **pre-SF** renderer, or another diffusion run, with a
fresh optimizer and unchanged latent normalization. The stock training loss
is unchanged. This continuation uses the configurable [diffusion-forcing
objective](../vidyagym/train/wm/renderer_training.py) with 15% clean frames,
20% pure noise and 65% independent uniform flow times. It perturbs the
shifted predecessor with zero-mean Gaussian noise of standard deviation
sampled uniformly from 0 to 0.25 normalized units per frame. The targets
stay clean. This noise schedule is an experiment, not upstream MIRA defaults.

```sh
root=runs/ror2/mira_taesd_1214
parent=runs/ror2/scwm_steering_1214
df=runs/ror2/scwm_df_new
export MODAL_IMAGE_BUILDER_VERSION=2025.06
# Paid A100, 5,200 renderer updates or 300 training seconds, whichever comes first.
.venv/bin/python -m examples.ror2.scwm_fork_modal --stage diffusion \
    --parent "$parent" --cache "$root/fork.pt" --out "$df"
# Local decode; replace mps with cpu on machines without Metal.
.venv/bin/python -m examples.ror2.evaluate_scwm_fork "$df" \
    --decoder "$root/modal_a100/fork/decoder/decoder.pt" --device mps
```

Keep the parent folder for comparison. `metrics.json` compares ten Euler steps
before and after, using exactly the same six predicted state paths, prompts,
noise seeds and 32 generated frames. `after_seed0.mp4` shows both autonomous
turns. `negative.mp4` and `positive.mp4` compare old and new against the
recording and show the new renderer with **real** poses in the last column.
`oracle` uses real pose, not real future images.

`gate.passed` applies **only to recorded-pose rendering**. It requires six
correct branch preferences, mean PSNR ≥30 dB **for each turn**, and mean
edge strength between 70% and 130% of the recording on each turn. Edge
strength is the mean absolute horizontal and vertical difference in the
central play area before MP4 encoding, averaged over three seeds and the
predicted four seconds. Noise can also raise this measure. These are local
memorization thresholds; inspect per-second detail and playback as well.

```sh
# Only after the gate passes. Paid A100, 40 cycles or 150 training seconds.
sf=runs/ror2/scwm_sf_new
.venv/bin/python -m examples.ror2.scwm_fork_modal --stage self-forcing \
    --parent "$df" --cache "$root/fork.pt" --out "$sf"
.venv/bin/python -m examples.ror2.evaluate_scwm_fork "$sf" \
    --decoder "$root/modal_a100/fork/decoder/decoder.pt" --device mps
```

The second stage checks the parent checkpoint and dataset before requesting
a GPU. It scores the same before/after pair both with ten Euler steps and
the four-step stochastic sampler used during post-training (`stochastic4/`).
Each new output directory contains its own weights, training log, and
predictions. No stage updates the decoder or the frozen pose predictor.

**Continuation result** ([Modal](https://modal.com/apps/jesterlabs/main/ap-U3mHSElGMBgKB78yQebB5d),
`runs/ror2/scwm_df_1214`): 5,200 additional updates in 257.6 training seconds.
Across the six frozen state paths, mean PSNR increased from 25.72 to 31.16 dB.
All six still preferred the correct branch. This is a training-set replay,
and the run changed both the number of updates and the noise schedule.

With recorded poses the −72° turn averaged 26.76 dB and 74% edge strength;
the +72° turn averaged 36.27 dB and 82%. The first missed the 30 dB cutoff,
so no DMD self-forcing job was launched. A read-only diagnostic on the saved
checkpoint separated data alignment from error accumulation: on the left turn
at frame 8, re-predicting from **real** previous frames gave **0.032** latent
RMSE vs. **0.605** (19× worse) when feeding the model's own **generated**
previous frames (while raw recording yaw/pixel onset matched on both branches).

#### Progressive rollout self-forcing (`--stage rollout-forcing`)

Because the DF checkpoint already rendered accurately from clean history but
amplified its own early rollout errors, we added progressive generated-history
self-forcing (`RolloutForcingConfig`, `rollout_force` in
`vidyagym/train/wm/renderer_training.py`, and `StateRenderer.past_prefix` in
`vidyagym/train/wm/state_renderer.py`). Starting from the verified DF parent,
it rolls out the model's own 10-step Euler history across progressive horizons
**4 → 8 → 16 → 32** frames and supervises every target frame against the real
latent using the **exact `u=1` inference KV cache** and generated shifted
predecessor (with a 0.25 clean-history anchor).

```sh
root=runs/ror2/mira_taesd_1214
df=runs/ror2/scwm_df_1214
rf=runs/ror2/scwm_rf_new
export MODAL_IMAGE_BUILDER_VERSION=2025.06
# Paid A100, progressive horizons 4 -> 8 -> 16 -> 32 (~320 training seconds).
.venv/bin/python -m examples.ror2.scwm_fork_modal --stage rollout-forcing \
    --parent "$df" --cache "$root/fork.pt" --out "$rf"
.venv/bin/python -m examples.ror2.evaluate_scwm_fork "$rf" \
    --decoder "$root/modal_a100/fork/decoder/decoder.pt" --device mps
```

**Rollout-forcing result** ([Modal](https://modal.com/apps/jesterlabs/main/ap-v7QKfa57stVY27gfhLZ8Ty),
`runs/ror2/scwm_rf_1214`): 300 updates across horizons `4 -> 8 -> 16 -> 32` in
325.6 training seconds. **Passed `gate.passed = true`** across both turns and
all three noise seeds with identical frozen state paths and 10 Euler steps:

- **Recorded poses (`oracle`):** left −72° jumped **26.76 → 31.47 dB** (+4.71 dB;
  first second 22.29 → 27.64 dB; edge ratio 73.8% → 78.5%); right +72° scored
  **32.18 dB** (edge ratio 80.3%); mean **31.83 dB**, margin **12.16 dB**, **6/6** matches.
- **Autonomous (`generated` poses + generated history):** left −72° scored
  **31.62 / 30.81 / 31.68 dB** (edge 77.0%); right +72° scored
  **31.74 / 32.19 / 32.09 dB** (previously collapsed seed 1 recovered **+8.49 dB**,
  from 23.70 → 32.19 dB; edge 63.7% → 78.2%); mean **31.69 dB**, margin
  **11.97 dB**, **6/6** matches, zero collapsed seeds.

This remains a 2-trajectory memorization fixture, not held-out generalization.
See [`runs/ror2/scwm_rf_1214/metrics.json`](../runs/ror2/scwm_rf_1214/metrics.json)
and the 5-second comparison videos in `runs/ror2/scwm_rf_1214/`.

#### Original end-to-end baseline

Use a fresh run directory. The **first command is paid**: one A100 function
with a 600-second timeout. It sends the two cached latent sequences, pose,
actions and masks, not raw RGB or the decoder. The second command decodes
locally with the existing fork-tuned TAESD decoder and scores both stages.

```sh
root=runs/ror2/mira_taesd_1214
run=runs/ror2/scwm_steering_new
MODAL_IMAGE_BUILDER_VERSION=2025.06 .venv/bin/python -m examples.ror2.scwm_fork_modal \
    --cache "$root/fork.pt" --out "$run"
.venv/bin/python -m examples.ror2.evaluate_scwm_fork "$run" \
    --decoder "$root/modal_a100/fork/decoder/decoder.pt"
```

[Training](../examples/ror2/scwm_fork.py) fits one shared set of weights on
both 40-frame clips. The state is relative xyz, wrapped relative yaw and pitch.
Inputs are W and yaw, with a nominal 125 ms timestep. No rewards or terminal
events were recorded, so outcome heads are disabled. The prompt is frames
33–40. Starting at transition 40 the only control difference is eight
commands of −9° vs +9°. Compare all 32 predicted frames at 8 Hz.

The dynamics fit uses teacher forcing, then three detached generated inputs.
The renderer uses recorded pose and clean shifted past for diffusion forcing,
then eight-frame distribution matching on generated history (five score
updates per generator update). `fit.json` records actual steps and caps.
`dynamics.safetensors` is shared; `base.safetensors` and `sf.safetensors`
are the before/after renderer checkpoints.

[Scoring](../examples/ror2/evaluate_scwm_fork.py) uses three matched seeds,
ten Euler steps, identical prompts and no branch ID. `generated` consumes
predicted poses; `oracle` is a separate diagnostic with recorded future
poses. Neither sees future video. A visual match means a higher PSNR to the
correct recording than to the opposite one, not a physically accurate turn.
`metrics.json` also reports actual vs predicted final yaw and position error.
`base_seed0.mp4` and `sf_seed0.mp4` show both directions; seeds 1 and 2 are
also exported. `negative.mp4` and `positive.mp4` isolate the effect of
recorded versus generated pose and self-forcing.

#### Result: the model memorized both directions, not the image detail

The [A100 run](https://modal.com/apps/jesterlabs/main/ap-itNaKkiR3XsLVdHrLp8KYD)
saved `runs/ror2/scwm_steering_1214/`. It completed 2,000 state updates, 160
state feedback updates, 3,458 renderer updates and 29 self-forcing cycles.
The renderer and self-forcing stages hit their time limits. Predictions were
decoded locally with `--device mps`.

- The six final headings had a mean absolute error of 1.50° against ±72°.
  Zeroing yaw while retaining forward motion produced identical trajectories
  within each matched pair, but drifted −21.6°, −15.1° and −13.6° across seeds.
  There was no straight-ahead training branch or recorded straight target.
- Before self-forcing, 6/6 autonomous videos were closer to their own branch,
  averaging 25.72 dB PSNR and a 4.67 dB margin over the other branch. With
  recorded poses the mean was 25.87 dB. The seed-0 terrain, character and HUD
  visibly lost detail over the rollout even with the correct overall direction.
- After self-forcing the count remained 6/6, but mean PSNR fell to 24.62 dB
  and the margin to 3.92 dB. Recorded poses scored 25.24 dB. Keep the base
  checkpoint for this fixture. This is one short post-training run with Euler
  evaluation, not a conclusion about self-forcing generally.

### What can be replaced

- [StateCentricWorldModel](../vidyagym/train/wm/scwm.py) owns the clock and
  orchestration. Pass `dynamics`, `outcomes`, `condition`, `renderer` and
  `decoder` independently. Set `JointConfig(outcome_mode="none", ...)` to
  omit outcomes. Without `views` the renderer and decoder are never called.
- [SharedStateFlow](../vidyagym/train/wm/shared_flow.py) uses the joint
  causal transformer with masked player and optional entity records, elapsed
  time and simultaneous controls. `delta_head` replaces the per-record
  normalized flow. `TransitionOutcomes` accepts separate `reward` (255
  two-hot logits per player) and `termination` (one logit per match) modules.
  They read the transition once. Unknown labels are masked; truncation is
  not a positive termination. The example uses 30.16M parameters including
  outcomes (width 512, four blocks, eight heads).
- [StateRenderer](../vidyagym/train/wm/state_renderer.py) defaults to the
  upstream MIRA DiT, 40.52M parameters including camera attention. This is an
  **adaptation**: one latent grid per tick, not paired frames. A camera owner
  queries all live records. The resulting vector replaces the action embedding
  in MIRA's adaptive layer norms. Swap `conditioner` or `backbone`, or replace
  the entire renderer. The old paired RGB model's weights are not compatible.
- Encoding stays outside the model. The example uses frozen TAESD grids
  `[18,64]` and a separately tuned decoder. A new encoder needs fresh caches,
  matching latent geometry and normalization, and a compatible decoder.
  `JointWindows`' built-in visual cache reader currently assumes TAESD.

### Training interfaces

These are individual updates, not an experiment schedule. Use separate
optimizers/checkpoints and fit statistics only on training examples.
`JointWindows` supplies `T+1` boundaries and `T` outgoing controls. Use full
clips for video. The example below uses one real 40-frame clip for a
memorization check; it says nothing about generalization.

```python
from pathlib import Path
import torch
from examples.ror2.scwm_pilot import DATA, build, load_example
from vidyagym.train.wm import RendererSelfForcing, SelfForcingConfig

cfg, batch = load_example(DATA, Path("runs/ror2/mira_taesd_1214/ep0.pt"))
wm = build(cfg, batch)  # no decoder needed to train
state_opt = torch.optim.AdamW(
    [*wm.dynamics.parameters(), *wm.outcomes.parameters()], lr=1e-4
)
video_opt = torch.optim.AdamW(wm.renderer.parameters(), lr=1e-4)

def update(opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1, error_if_nonfinite=True)
    opt.step()

# Stage 1: repeat with self_force=0, then replace a short input suffix
# with detached state predictions. No video gradients enter dynamics.
loss, metrics = wm.training_step(batch, self_force=0)
update(state_opt, loss)

# Stage 2: independent flow times and shifted clean past on recorded states.
z, conditions = wm.renderer_batch(batch)
update(video_opt, wm.renderer.loss(z, conditions))

# Stage 3: ONLY after validating and saving a trained stage-2 parent.
# Construct once; repeat train_step. The parent becomes the frozen reference.
sf = RendererSelfForcing(wm.renderer, SelfForcingConfig(horizon=8))
clip = {k: v[:, :16] for k, v in batch.items() if k in ("state", "present", "z")}
prompt, conditions = wm.renderer_batch(clip, prompt_length=8)
metrics = sf.train_step(prompt, conditions)
wm.renderer = sf.generator.eval()  # after post-training
```

Stage 3 uses a recorded **state** path in this example. Only the first eight
**image** latents are read. For generated conditioning, pass just `P` observed
states and latents, `P-1+H` controls and `state_noise` to `renderer_batch`.
The generator commits detached predicted frames. The frozen reference and
learned score see the same corrupted suffix and shifted generated history.
This is distribution matching, not regression against future RGB.

For inference, call `wm.rollout(prefix, controls, noise, views=[0], view_noise=...)`.
`noise` holds `state` and optional `entities` draws `[B,H,slots,fields]`.
Visual draws are `[B,H,V,S,C]` in configured view order, even when requesting
a subset. Supply `view_renoise` `[B,H,V,video_steps-1,S,C]` for stochastic
intermediate draws; otherwise sampling uses Euler steps. `H=1` advances one
tick. Reset or re-seed missing camera history explicitly.

**Limits:** fixed membership during rollout, continuous state deltas, no
exclusive event resolver or map memory. The two-player checks are synthetic;
G2 is single-player and has no positive terminal examples. Views share state
but do not attend to one another's pixels. Scores for cross-view agreement,
steering, reward accuracy and long-run drift are still needed.

## First experiment: RoR2 left versus right

### What we already have

- **G2:** `examples/ror2/train_drift_1212/dataset_g2/dataset_g2/`. Episodes
  0–11 give 2,208 training transitions; 12–15 are validation, already used
  during development. One player, 37 state values, actions, rewards and RGB.
  Although `meta/info.json` reports `privileged_dim: 0`, the episode shards
  contain variable-width privileged arrays. Their layout is unverified; the
  pilot uses none of them. At nominal 8 Hz this is about five minutes of data.
- **Matched turns:** `examples/ror2/train_fork_1212/live11/{pair.npz,match.json}`.
  Two native resets on `golemplains2`, seed 11, Drizzle. Position and heading
  matched at frame 40; images were close (43.26 dB), not identical. The pair
  contains RGB, position, look, forward and yaw, **not** all 37 fields or
  measured time intervals. These paths are local artifacts, not dependencies
  shipped with the library.
- **Why rerun this test:** the [old predictor memorized both paths](WORLD_MODEL_DESIGN.md#does-the-action-select-a-memorized-future).
  That is useful evidence for the wiring, not generalization. The [31.7M RGB
  model](MULTIPLAYER_WORLD_MODEL_DESIGN.md#modal-scale-comparison) got almost
  the same validation latent MSE with replayed and idle controls (0.3674 vs
  0.3680). Lower image loss alone does not establish steering.

### Freeze the test before fitting

Use the [existing fork protocol](../examples/ror2/branch_episode.py). Each
action at index `t` leads to observation `t+1`. Use the **same** recorded
prefix through frame 40 for both predictions, including the same state,
visual history and pending actions. Clone caches and reuse the same initial
noise per tick across branches. Run each branch independently, then swap
execution order. No branch ID, future timestamps or future observations.

![Actual RoR2 frames and heading changes measured from the two look vectors. Both trajectories start at zero relative yaw and end at minus and plus 72 degrees.](figures/scwm-steering.png)

Commands 40–47 differ; 48–71 are identical. Score frames 41–72. The measured
turns above are **game targets**, not model results. Report early response
and drift at 4, 8, 16 and 32 steps, not just the last frame. Notice that the
heading keeps changing after the shaded input interval ends. Compare time to
half-turn (36°) against each recording. A model that snaps immediately to 72°
can have zero final error and still be wrong.

For a fresh capture on a configured game host, use a new output directory:

```bash
python -m examples.ror2.branch_episode collect --seed 11 --scene golemplains2 --out runs/ror2/fork-dev-11
```

`collect` runs the game. The existing `fit` command trains the old visual
predictor on both branches; **do not use it as the new evaluation**.

### Run the pose pilot

From the repo root with the `wm` extra, Pillow and the local data above:

```bash
RUN=runs/ror2/pose_1213
python -m examples.ror2.train_pose --device mps --out "$RUN" --steps 1000 --seconds 180
python -m examples.ror2.evaluate_pose --run "$RUN" --flow-steps 10
```

Use a fresh directory for each fit. `--device cpu` also works. The cap covers
optimizer steps, not startup or evaluation. [Training](../examples/ror2/train_pose.py)
reads only G2 train, estimates yaw delay within episodes, fits delta statistics
and writes `fit.json` and `pose.pt`. [Evaluation](../examples/ror2/evaluate_pose.py)
reloads on CPU and writes `metrics.json`, `trajectories.npz` and `steering.png`.
The straight control has no recorded target. Reverse-order replay uses the
same per-tick noise. Validation is a separate replay of 20 non-overlapping
32-step futures from episodes 12–15; no counterfactual labels are implied.

[PoseFlow](../vidyagym/train/wm/pose_flow.py) is a pilot, not a port of
Kyutai's model. A nine-layer, width-512 causal transformer encodes previous
motion, pitch and queued controls. A separate per-tick MLP predicts flow
velocity, so denoising can reuse the clean context. Translation is expressed
relative to the previous heading, then rotated back into world coordinates.
No hard-coded yaw integration is used in the network. The delayed integrator
is a separate baseline. Only the state delay is measured in this run.

### Pose result: do not connect the models yet

The 2026-12-13 local MPS run used 30,516,229 parameters, 1,000 updates in
104.2 s of fit time and ten Euler steps at evaluation. The training-only
correlation of commanded yaw with heading change peaked at lag two (0.970).

- **Learned pose: 0/3 paired passes.** For targets −72°, +72° and straight,
  the model ended at −107° to −103°, +20° to +23°, and −36° to −33°.
  It responded to the controls but kept turning left after the commands ended.
  These are three noise draws on one development start, not three maps.
- **Diagnostic intervention: 3/3 paired passes.** With the same checkpoint,
  replace only the predicted yaw change with the command from two ticks ago
  before feeding the pose back. This uses no future observations. The result
  does not override the failed learned-pose gate. In particular, the test
  only requires each endpoint to be closer to its own branch; hybrid endpoint
  errors still ranged from 19.2 to 24.5 game units.
- **20 validation clips, 32 steps:** the network's mean absolute yaw error was
  30.11° versus 1.47° with delayed integration. Mean 3D endpoint error was
  29.17 units for no motion, 20.83 for constant velocity, 18.19 for learned
  pose and 16.95 for learned motion with integrated yaw.

Next compare forward displacement, speed and stopping against a delayed
heading plus forward-speed baseline. Require an absolute endpoint check as
well as own-vs-opposite before treating the hybrid as a usable simulator.
Do not infer visual quality, unseen-map transfer or multiplayer behavior
from this run.

### Run the renderer pilot

This diagnostic deliberately bypasses the inaccurate pose predictor. It asks
whether correct poses are sufficient for video generation. The renderer
gets 16 real prompt frames and then **only recorded poses and sampled
noise** for 32 steps. Neither actions nor subsequent real RGB frames are
network inputs. The frozen codec column reconstructs every real frame and
is a reference, not a prediction.

```bash
# Paid: one ephemeral A100, at most 240 optimizer seconds, no retries.
RUN=runs/ror2/renderer_modal_1213
MODAL_IMAGE_BUILDER_VERSION=2025.06 python -m examples.ror2.train_renderer \
  --device modal --out "$RUN" --batch 8 --steps 4000 --seconds 240
python -m examples.ror2.evaluate_renderer --run "$RUN" --flow-steps 10
```

Use a fresh output directory. For a local run use `--device mps` or `cpu`
and reduce the batch size. The default cache and TAESD checkpoint are under
`examples/ror2/train_joint_1213/`; override `--cache` and `--codec-checkpoint`
when using another location. Use the same codec checkpoint during evaluation.
The [Modal runner](../examples/ror2/renderer_modal.py) transfers the 12
training episodes as cached latents and poses, not videos, actions or
validation episodes. Training and checkpoint transfer are separate timings.
The 360-second function timeout is not a billing estimate.

The [renderer](../vidyagym/train/wm/renderer.py) uses ten width-512 blocks
with spatial attention, causal temporal attention and cross-attention to
position, orientation and camera-relative pose change. Each 192×96 frame is
18 tokens of 64 channels. The first frame is clean, the last pure noise and
interior frames have independently sampled noise levels. Each network call
predicts flow velocity. Only the final clean sample enters the rolling cache.

`turn_seed{0,1,2}.mp4` shows both turns using a shared prompt and identical
noise within each pair. `validation.mp4` shows episodes 12–15 (first 16
frames as prompt, next 32 generated). Each video starts with the last
prompt frame. `metrics.json` includes a frozen-pose control and per-clip
PSNR, horizontal detail and frame-to-frame change. Detail and change are
absolute differences on 0–255 grayscale over the final eight frames; high
scores can also come from noise. Inspect the videos before drawing conclusions.

`history.png` isolates error accumulation on the left turn. At ticks 1, 8,
16 and 32, compare the rollout to a separate one-step prediction with the
same noise and poses, but the preceding 16 **real** frames. This extra
diagnostic never supplies images to the rollout. At tick 1 the histories
are identical, so the outputs must agree up to rounding.

### Renderer result: the scene still drifts with recorded poses

The [Modal run](https://modal.com/apps/jesterlabs/main/ap-m95ofVJET1DkYmWLNM3VDk)
trained 53,196,352 parameters on 2,220 distinct training frames. The A100
processed 4,000 batches of 8 in 182.4 s (175.5 windows/s); the remote call
took 214.1 s including startup and transfer. Local MPS processed 1,500
batches of 2 in 290.8 s (10.3 windows/s). This is a **17× training throughput**
comparison for these configurations, not a hardware-only benchmark: the A100
used BF16 autocast and the Mac used FP32. Windows overlap and repeat.

At tick 32, mean absolute RGB error across the paired turns (seed 0,
0–255 scale) was **9.1 with real history vs 35.2 with generated history**.
Both started at 11.4. The left rollout loses the blue pod early and
invents bright regions where the hillside should be. On that clip the
renderer scored 15.3 dB vs 18.6 dB for repeating the last prompt and
25.2 dB for codec reconstruction. On the four G2 validation clips it beat
repetition on three, averaging 17.3 vs 16.4 dB. This is not reliable scene
tracking. The post-training experiment below tests feedback from generated
frames without requiring them to snap back to a recorded future.

**Camera score withheld.** Even the reconstruction of the real right turn
measured 75% direction agreement and 1.88× motion, outside the thresholds
below. `metrics.json` reports `calibrated: false` and `passed: null`.
The per-seed estimates are diagnostic only. Do not connect the models yet.

### Renderer post-training: distribution-matching Self Forcing

This is a conditional adaptation of [Self Forcing, Algorithm 1 and Eq. 3](https://arxiv.org/html/2506.08009)
and [Beyond Pixels, Tables 4 and 10](https://arxiv.org/html/2612.07837v1).
The latter distinguishes distribution matching from retaining recorded frame
targets after a generated history. The latter objective caused their video-only
model to collapse. Their SCWM results measure the whole system, not this
isolated RoR2 renderer.

```bash
# Local smoke test, not a quality run. Use fresh output paths.
PARENT=runs/ror2/renderer_modal_1213
RUN=runs/ror2/renderer_sf_smoke_1213
python -m examples.ror2.train_renderer --self-force-from "$PARENT/renderer.pt" \
  --device mps --out "$RUN" --batch 1 --steps 2 --seconds 160
python -m examples.ror2.evaluate_renderer --run "$RUN" --device mps
python -m examples.ror2.evaluate_renderer --run "$PARENT" --device mps \
  --sampler renoise --flow-steps 4 --output runs/ror2/renderer_parent_renoise_1213
```

The [trainer](../vidyagym/train/wm/self_forcing.py) freezes the reference
and copies it into a generator and a separate generated-data score model.
It preserves the parent’s normalization. It samples 16 real prefix latents
and the corresponding pose path plus eight future poses **within one training
episode**. There is no future RGB target, action input or pose-model update.

1. Sample one exit depth uniformly per minibatch. Generate the suffix a
   frame at a time. Predict the clean endpoint `x + (1−τ)v`, re-noise it
   at the next flow time with fresh noise, and keep gradients only at the
   selected exit of each frame. Commit the detached clean prediction once
   to both the predecessor skip and K/V cache. At evaluation use all steps.
2. For each score update, detach the generated clip and corrupt its suffix
   with independent Gaussian draws at one time per clip, `τ ∈ [0.02, 0.98]`.
   Train the score model on generated velocity targets `generated − noise`.
3. For the generator update, use a fresh rollout. Score the same noised
   suffix, prompt and poses with both models without gradients. The detached
   update direction is `(1−τ)(v_fake − v_parent)` divided by the per-clip
   mean absolute difference between generated and parent-denoised latents
   (floor `1e−5`). The squared surrogate supplies this gradient, **not** an
   estimate of video quality. Both denoisers are causal, so this approximates
   a joint clip score; it is not a pretrained bidirectional video teacher.

Defaults: `--horizon 8 --score-updates 5 --lr 2e-6 --score-lr 4e-7` follow
the paper. Four denoising steps, time bounds and normalization are local
choices. The parent has not been distilled. `--steps` counts generator
updates, not the five additional score updates per cycle. The seconds limit
is checked between updates. `--device modal` is opt-in and paid; the same
bounded A100 runner additionally transfers the parent weights. The saved
`renderer.pt` contains generator weights and metadata, not optimizer or score
state. Using it as another parent starts a new experiment, not a resume.

Match sampler, step count, prompts, poses and all noise draws when comparing
checkpoints. Older checkpoints default to ten-step Euler; the new ones store
their stochastic sampler configuration. Intermediate denoising noise is not
history re-noising: both samplers still commit clean frames. Evaluate on
held-out clips and matched turns before inferring any improvement. A low
surrogate can also mean two identical score networks.

### Run in this order

**0. Check alignment and cheap baselines.** Verify the sorted numeric field
layout against the capture schema before slicing G2. Use only position and
look for the first model so both datasets can seed it. Normalize the look
vector and derive heading as `atan2(look.x, look.z)`. Unwrap before measuring
turns. On training episodes, compare yaw commands to changes in heading and,
separately, horizontal image motion. An [earlier video study](../examples/ror2/predictor_study.py)
found a two-tick lag; do not assume state has the same lag. Keep pending
controls in the history rather than feeding future actions to compensate.
Freeze timing and normalization before scoring.

Compare against holding the initial pose, integrating commanded yaw with the
measured delay, and extrapolating recent velocity. Include a forward-only
zero-yaw control to catch spontaneous turns. If simple integration solves
yaw, keep it as a baseline and measure what learning adds on translation,
stopping and collisions.

**1. State only.** Fit on G2 training episodes, not the fork. Predict pose
changes from pose history and actions. Roll out 32 ticks without frames or
state corrections. Report signed turn, absolute wrapped heading error in
degrees and Euclidean position error in game units. Compare with the real
trajectory and the opposite branch. A failed state check blocks combined
rollouts, but not the independent recorded-pose diagnostic.

**2. Renderer only, with recorded pose.** Fit on aligned G2 pose and video.
Feed the held-out recorded pose trajectory to the renderer, but after the
prompt feed back only its own visual latents. Keep direct controls disabled
in this test. Swap the two pose trajectories while holding the visual prefix
and noise fixed. The camera should follow the supplied pose. This is an
intentional diagnostic using future state, **never** a simulator score.

**3. Connect the models.** Freeze the same renderer and replace the recorded
future poses with predictions from step 1. After frame 40 only controls and
the agreed step duration come from outside. Compare with step 2, the frozen
codec reconstruction, a repeated frame and the existing RGB-only baseline.
If step 2 passes but step 3 fails, inspect state drift, delay and sensitivity
to small pose errors before changing model size.

**4. Test optional state.** Only after the state-driven path works, train the
direct action path with state present on some clips and explicitly absent on
others. Compare state-only conditioning, actions only, and both. Swap or mask
one input at a time to detect a renderer that silently ignores state.

### Proposed pass criteria and evidence

These are initial engineering thresholds, not paper results. Fix them before
training. Use three predetermined sampling seeds (0, 1, 2), paired across
branches. Keep all samples, including failures.

- **Integrity:** identical prompts and controls reproduce the same prediction
  within numerical tolerance regardless of branch order. Changing only future
  labels must not affect the autonomous rollout. No divergence before the fork.
- **Pose:** both final turn signs correct, absolute turn error ≤10° per branch,
  and final position closer to its own endpoint than the other endpoint.
  The forward-only control should drift by ≤5° on this straight-turn fixture.
  Report error against the simple baselines even when these checks pass.
- **Camera:** estimate horizontal displacement by phase correlation on a fixed
  background crop above the avatar. Calibrate its sign on real footage, not the commanded yaw.
  On ticks with more than 3° of measured heading change, require ≥80% direction
  agreement and cumulative absolute displacement between 0.5× and 1.5× real
  motion per branch. Count missing estimates as misses. Check the real and
  codec clips first; if the measurement cannot distinguish them from the
  opposite turn, fix the measurement before judging the model.
- **Progression:** require both branches to pass on at least two of three
  paired samples. Seed 11 is a development check. Before scaling, freeze the
  checkpoint and repeat on ten new matched starts disjoint from training and
  development. Require at least nine passing pairs. Report rejected captures
  and reasons separately. This tests this maneuver, not arbitrary gameplay.

Save `comparison.mp4` with left/right columns and rows for real footage,
codec, recorded-pose render, predicted-pose render and RGB-only baseline.
Overlay tick, yaw command and actual/predicted heading. Save per-tick errors,
control sequences, prompts, sampler seeds, split IDs, checkpoint hashes,
wall time and costs in `metrics.json`. Report every start, not a highlight reel.

## Model and data contract

**Common interface, game-specific schemas.** A recording describes static
context, timestamped observations, player and camera IDs, actions over each
interval, events, per-player rewards, termination and truncation. A schema maps
named fields, units, types and validity masks to tokens and prediction heads.
Fit standardization on the training split only. Never expose teacher-only
information to a policy through its observation.

Use a fixed nominal step for the matched test. G2 timestamps are wall time,
not verified simulation time. For later mixed-rate training, record actual
simulation intervals and camera timestamps. Preserve button edges, integrate
rates over time and sum relative mouse deltas **once**. Condition on elapsed
simulation time, separate from diffusion noise level. Test equivalent physical
motions at multiple rates before claiming rate independence.

### Two training objectives

![Independent training paths: the state model learns normalized changes from controls, while the renderer learns video latents from recorded poses.](figures/scwm-training.png)

1. **Transition transformer (~30M target).** Encode history, typed entity
   tokens and per-player controls. Condition causal blocks on actions and
   time. Train on clean past states (teacher forcing). For continuous fields,
   standardize the **change** using per-field delta statistics, mix it with
   Gaussian noise and learn the flow from noise to change. Undo normalization
   before updating the state. Use categorical or binary losses for discrete
   events and mask unavailable labels. Start from the local
   [FlowStateDynamics](../vidyagym/train/wm/state_wm.py) as a comparison:
   its scaled clean-target prediction is not the paper's velocity objective.
2. **Renderer (~50–100M target).** Start at 192×96 with cached frozen TAESD
   latents to reuse local data. This substitutes for MIRA's DINOv3 codec.
   Train with independent noise levels per frame (diffusion forcing), spatial
   attention within frames, causal attention over recent frames and
   cross-attention to state tokens. Mark the camera owner. Generate the next
   latent, append it to the rolling window and decode only requested images.

Sizes exclude the codec and are hypotheses, not minimums. Count actual
trainable parameters. Start with ordinary PyTorch and independently bounded
state and renderer runs. Set a time and spend cap before
any paid run. Measure state-only and rendered latency separately. Defer
distillation, larger encoders and longer contexts until control works.

### What “optional” means

- **State + RGB:** seed both histories once. Predict subsequent state, then
  render from it. No future game state required.
- **State only:** skip the full video path for a policy that consumes state.
  The transition and reward must be identical with rendering on or off.
- **RGB only:** train a MIRA-style direct action input and a missing-state
  mask. This supports video prediction, not guaranteed hidden state. For
  structured output from RGB alone, train an estimator or evaluate Kyutai's
  dual-stream model (DSWM). Never silently seed unobserved entities as absent.

## Implementation pseudocode

This is a specification, not an existing API. **Start with pose only.** The
first test needs position and look, not a map or an inventory. In the examples,
`D` is the dynamics network, `V` the renderer and `codec` a frozen image
encoder/decoder. `dt` advances the game; `u` moves a sample from noise toward
data. Ten flow evaluations would still advance the game by just **one** tick.

### 1. Prepare the training windows

Use half-open slices on the time axis, omitting the batch dimension for
clarity. Each 16-transition window contains 17 observations.
Positions are in game units; yaw and pitch are radians internally. Input yaw
is a **relative angle per command**, not an angular velocity. The nominal
step is an explicit assumption for this pilot.

```python
def pose(position, look):
    x, y, z = unit_vector(look)                 # reject invalid directions
    return Pose(position, atan2(x, z), atan2(y, hypot(x, z)))

def difference(before, after):
    return concat(after.xyz - before.xyz,
                  wrap_pi(after.yaw - before.yaw),
                  after.pitch - before.pitch)

train, validation = G2.episodes(0, 12), G2.episodes(12, 16)
for ep in train + validation:
    assert len(ep.observations) == len(ep.actions) + 1
    ep.pose = [pose(s.position, s.look) for s in decode_named_state(ep)]
    ep.actions = convert_relative_angles_to_radians_once(ep.actions)
    ep.dt = constant(1 / 8, length=len(ep.actions))

# Fit statistics only on valid training transitions, before drawing windows.
stats = fit_per_field_mean_std(difference(p, q) for p, q in adjacent_poses(train))
stats.std = maximum(stats.std, 1e-6)
lag = measure_response_delays(train)           # report state and RGB separately

def window(ep, t):
    assert no_reset_inside(ep, t, t + 16)
    return Window(pose=ep.pose[t:t+17], actions=ep.actions[t:t+16],
                  dt=ep.dt[t:t+16], valid=ep.transition_mask[t:t+16],
                  rgb={view: frames[t:t+17] for view, frames in ep.views.items()})
```

Preserve action history in the prompt, including commands still taking effect.
Do not shift observations from the future into the input. If the measured RGB
delay is longer than the pose delay, the video network can attend to earlier
poses. If an alignment would require future poses, fix capture timing or
explicitly delay output; do not use a noncausal alignment.

### 2. Train the two flow models

For each target `x`, learn the velocity that moves a noise sample `e` toward
`x`. This is a velocity in **sample space**, not the player's speed. Noise
levels have shape `[batch, time]` and broadcast over features or latent pixels.
Use separate optimizers, checkpoints and validation for the two jobs.

```python
def flow_example(x):
    e = normal_like(x)
    u = uniform_per_item_and_tick(x)
    noisy = (1 - u) * e + u * x
    return noisy, u, x - e

def train_dynamics(w):
    delta = difference(w.pose[:-1], w.pose[1:])         # vectorized over ticks
    x = (delta - stats.mean) / stats.std
    noisy, u, target = flow_example(x)
    # At t read only clean poses through t, actions through t and noisy[t].
    # Never attend to another tick's noisy target or the next clean pose.
    context = D.causal_history(w.pose[:-1], w.actions, w.dt)
    velocity = D.flow(noisy, u, context)
    loss = masked_mean_squared_error(velocity, target, w.valid)
    optimize(D, loss)

def train_renderer(w, camera):
    z = stop_gradient(codec.encode(resize(w.rgb[camera], width=192, height=96)))
    noisy, u, target = flow_example(z)                  # independent u per frame
    tokens = V.pose_tokens(w.pose, camera)
    # Frame i reads noisy frames and pose tokens through i, never i+1.
    # The current recorded pose is allowed here; this is renderer training.
    velocity = V.flow(noisy, u, tokens, causal=True, actions=None)
    loss = masked_mean_squared_error(velocity[1:], target[1:], w.valid)
    optimize(V, loss)                                  # D and codec unchanged
```

For the later RGB-only experiment, supply action history aligned to each
target frame, sometimes replacing **all** pose tokens in a clip with an
explicit missing-state token. Train on those missing-state examples. Randomly
dropping just one field does not teach an entire rollout with no state.

### 3. Sample a change or a latent

Use a simple fixed-step Euler integrator as the reference. `K` is recorded
separately for each network. Denoising iterations must not append history,
resample events or advance the game clock.

```python
def sample_flow(velocity, noise, K):
    assert K > 0
    x = noise
    for i in range(K):
        x = x + velocity(x, u=i / K) / K
    return x

def advance_pose(p, normalized_delta):
    dxyz, dyaw, dpitch = unpack(stats.mean + stats.std * normalized_delta)
    return Pose(p.xyz + dxyz, wrap_pi(p.yaw + dyaw),
                clamp(p.pitch + dpitch, -pi/2, pi/2))

def render(history, view, next_state, noise):
    tokens = V.visible_tokens(next_state, view)          # pose only in the pilot
    # Past latents are clean (u=1); only the new latent changes during sampling.
    def velocity(z, u):
        return V.next_flow(history, z, u, tokens, actions=None)
    z_next = sample_flow(velocity, noise, K_video)
    history.append_and_trim((z_next, tokens), limit=16)
    return codec.decode(z_next)
```

### 4. Advance one match tick

`match` owns state, action history and the clock. Each camera has its own
visual history. Noise keys are deterministic functions of run seed, tick and
stream, never branch name, batch position or camera iteration order. The
pose pilot skips the optional full-game block and marks unavailable outcomes
as unknown, not zero.

```python
def step(match, actions, dt, views, seed):
    t, before = match.tick, match.state
    ctx = D.history_with_current_input(match.history, before, actions, dt)
    noise = keyed_noise(seed, t, "state")
    delta = sample_flow(lambda x, u: D.flow(x, u, ctx), noise, K_state)
    after = before.with_pose(advance_pose(before.pose, delta))
    events, outcomes = [], UNKNOWN

    if match.has_entity_model:                          # later, not the pose test
        proposals = D.event_heads(ctx, delta)
        events = resolve_once(proposals, before, key=(seed, t, "events"))
        after = apply_once(after, events)               # one owner per field
        known = task.reward_terms(before, actions, after, events, match.progress)
        reward = known.sum() + D.missing_reward(ctx, delta, events)
        outcomes = (reward, task.terminated(after, events), time_limit(t + 1))

    match.commit(after, actions, dt, events)            # exactly once, even if views=[]
    images = {}
    for view in unique(views):
        history = match.visual_history[view]
        images[view] = render(history, view, after, keyed_noise(seed, t, "rgb", view))
    return after, outcomes, images
```

The first pose run has one player. For multiplayer, predict all poses together
and use persistent player IDs. A purchase event owns gold and inventory
changes; do not also add a learned delta to those same fields. Train the
residual reward head on `logged_reward - known_terms_from_recording` and
mask missing labels. If termination is not derivable, train a separate
termination head on true outcomes, excluding timeouts. A resumed camera needs
a fresh visual prompt or a trained cold-start path, not stale frame history.

### 5. Evaluate steering without leaking the answer

Run `state` first, `recorded_pose` second and `combined` last. The diagnostic
gets its own input stream; the autonomous step has no argument for a future
recording. Reuse the same visual noise keys when comparing the two renders.

```python
def rollout(prefix, controls, seed, mode, diagnostic_poses=None):
    assert (diagnostic_poses is not None) == (mode == "recorded_pose")
    m = clone_with_independent_caches(prefix)
    result = Trajectory()
    for i, a in enumerate(controls):
        if mode == "recorded_pose":                    # only this path sees labels
            p = diagnostic_poses[i]
            rgb = render(m.visual_history[0], 0, World(pose=p),
                         keyed_noise(seed, 40 + i, "rgb", 0))
        else:
            views = [] if mode == "state" else [0]
            world, _, frames = step(m, a, 1/8, views, seed)
            p, rgb = world.pose, frames.get(0)
        result.append(pose=p, rgb=rgb)
    return result

pair = load_fork_as_poses_and_radian_actions("live11/pair.npz")
prefix = seed_history(pair.left.obs[:41], pair.left.actions[:40], tick=40)
state_runs = {}
gates = {}
for mode in ("state", "recorded_pose", "combined"):
    if mode == "combined" and not all(gates.values()):
        break
    if mode == "recorded_pose":
        train_and_freeze_renderer_on_G2_train_only()
    passed = 0
    for seed in (0, 1, 2):
        ok = {}
        for side in (LEFT, RIGHT):
            ref = pair[side]
            labels = ref.pose[41:73] if mode == "recorded_pose" else None
            run = rollout(prefix, ref.actions[40:72], seed, mode, labels)
            if mode == "state":
                state_runs[seed, side] = run.poses
                ok[side] = pose_check(run, ref, pair[other(side)])
            else:
                if mode == "combined":
                    assert_close(run.poses, state_runs[seed, side])
                ok[side] = camera_check(prefix.last_rgb, run, ref)
        if mode == "state":
            straight = rollout(prefix, forward_only(32), seed, "state")
            ok["straight"] = abs(turn_deg(prefix.pose, straight)) <= 5
        passed += int(all(ok.values()))
    gates[mode] = passed >= 2 if mode == "state" or camera_calibrated else None
    report(mode, gates[mode])
```

Compute both independent gates over the **entire** paired set before enabling
combined rollouts. For motion scoring, prepend the prompt's last frame to both
sequences so the first change is measured. Rerun with reversed branch order,
zero yaw and swapped diagnostic poses. Measure first crossing of 36° in the
correct direction; report “never reached” as a miss, not a zero delay.

## After steering

1. **Outcomes:** expand to the full G2 observation with matching prompts.
   Compute known reward terms from predicted changes and events. The RoR2
   stage task also uses privileged teleporter range. Verify its mapping in
   G2 or record it explicitly, or learn the residual reward, not the total
   plus the same terms twice. Compare reward MAE and return error with zero
   and training-mean baselines. Collect real successes and deaths before
   assessing termination precision/recall. A timeout is not a death.
2. **Persistence:** record a full stage snapshot and stable entity IDs with
   lifecycle events. The current bridge filters chests by affordability,
   distance and visibility; disappearance does not mean opened. Test opening
   a chest, leaving for longer than the history window and returning. Verify
   the state, price paid, pickup count and rendered view agree.
3. **Multiplayer:** collect synchronized controls and views from one match.
   Start with two players contesting one item. Swap player order, change only
   one player's action and disable one camera. Check ownership, inventory,
   rewards and both views. Use separate random streams for dynamics and each
   camera. Compare shared renderer weights per camera to MIRA's joint tiled
   views before claiming cross-view consistency or scaling to more players.

## What the papers establish

- [MIRA, §§4–6](https://arxiv.org/abs/2607.05352): joint video prediction
  from four ordered action streams, a 20-latent sliding window at 10 Hz and
  few-step distillation. Long stable video is not evidence of permanent
  object memory.
- [Beyond Pixels, §3 and Tables 2, 5–6](https://arxiv.org/abs/2612.07837):
  separate state transitions and rendering, or jointly denoised state and
  video in DSWM. The small-model result concerns **transition size**. The
  [released SCWM](https://huggingface.co/kyutai/SCWM) pairs a 197M transition
  with a 960M renderer before the codec. Its experiments used one viewpoint,
  not simultaneous control of every player. [Video examples](https://kyutai.org/beyondpixels/).

The combination of persistent records, optional action-conditioned rendering,
variable schemas, mixed rates and controllable multiplayer is our proposal.
Each needs its own test; passing the steering experiment proves none of them.

### Regenerate the figures

The architecture and training figures are editable SVGs. The steering figure
uses the local recording, not generated imagery. From the repository root
with `rsvg-convert`, NumPy, Pillow and Arial or DejaVu Sans available:

```bash
rsvg-convert --zoom=1.5 docs/figures/scwm-step.svg -o docs/figures/scwm-step.png
rsvg-convert --zoom=1.5 docs/figures/scwm-training.svg -o docs/figures/scwm-training.png
python docs/figures/render_steering.py
```
