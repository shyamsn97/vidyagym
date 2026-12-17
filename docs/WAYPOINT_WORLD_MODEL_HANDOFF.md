# VidyaGym world model: engineering handoff

**11 December 2026 · Scope: world modeling only.** Start here for the code
path, CLI contract and implementation order. The companion
[Waypoint design plan](WAYPOINT_WORLD_MODEL_PLAN.md) explains the model,
timing, conditioning experiments and evaluation rationale.

**First result to deliver:** on a held-out recording, use a short RGB prefix
and timestamped actions to generate two seconds of video with frozen
`Overworld/Waypoint-1.5-1B-360P`. Repeat from exactly the same prefix and
noise with one action changed. Show when, where and how much the motion
changes. No future RGB or state, no fine-tuning, one camera. If this fails,
debug the input timeline and pretrained implementation first.

**First change to make:** extend the existing deterministic recording test
through the training loaders and rollout evaluator. Fix their disagreement
about which action produces which observation. This needs no GPU or weights.

## 1. Decisions and ownership

- **VidyaGym owns the reusable system.** Keep `vidyagym collect` for recording,
  `VidyaDataset` for input, `vidyagym wm` for model operations, and
  `WaypointWorldModel` for the implementation. Do not build a parallel trainer
  or a second CLI for each game.
- **`dust2dream` owns CounterStrike-10K conversion.** Export data in the same
  versioned episode format. No Counter-Strike-specific field offsets, player
  counts or control mappings in generic model code.
- **One frozen video backbone and codec.** Use a named action mapping, then
  a small action residual, then rank-8 LoRA per game only if needed. State
  conditioning, learned state dynamics and outcomes are separate capabilities.
  Video with controls must work when no state or reward labels exist.
- **One world, selectable cameras.** Advance shared state once per interval
  using all agents' actions. Render requested views with shared weights and
  separate histories. Guidance can steer a rendering; it is not the simulator.
- **Out of scope:** policy training, live game automation, deployment,
  publishing weights, a new backbone, and mixed-game joint training. Earlier
  transfer experiments in the working tree are not prerequisites for this work.

## 2. What exists and what was verified

This describes the **local working tree**, not a clean checkout of `71d798f`.
At handoff, `vidyagym/cli/wm.py`, `vidyagym/data/`, `vidyagym/train/wm/`,
`tests/train/`, the RoR2 script and these docs were untracked, alongside
other local changes. A fresh clone of that commit is not sufficient. Preserve
and review the relevant files before moving work to another checkout. Do
not stage unrelated changes or generated run directories.

From the VidyaGym root, with the existing virtual environment:

```bash
.venv/bin/vidyagym collect --help
.venv/bin/vidyagym wm --help
.venv/bin/vidyagym wm train --help
OMP_NUM_THREADS=1 .venv/bin/python -B -m pytest -q \
  tests/train/test_wm_episodes.py tests/train/test_wm_waypoint.py --tb=short
```

**Baseline: 6 passed.** [Episode tests](../tests/train/test_wm_episodes.py)
cover an outgoing-action recording and media round trip.
[Waypoint tests](../tests/train/test_wm_waypoint.py) exercise a tiny model,
LoRA gradients and merging, zero-initialized adapters, state dynamics,
checkpoint reload and control mapping. They do **not** establish real
checkpoint parity, correct training alignment, 360p decoding, reliable
outcomes or multiplayer video consistency.

For a fresh environment use Python 3.11+ and the `wm` and `dev` extras in
[pyproject.toml](../pyproject.toml), for example `uv sync --extra wm --extra dev`
in a fresh checkout. Check FFmpeg, FFprobe, Pillow and the `taehv` import
separately. The inspected environment has Python 3.11.5, FFmpeg, FFprobe and
Pillow but **no `taehv`**. The `wm` extra does not declare it. Pin the
[codec implementation](https://github.com/madebyollin/taehv) and weights
before real video tests. No pretrained run, training job or upload was
performed for this handoff.

## 3. Follow the current code path

1. [CLI registration](../vidyagym/cli/app.py) registers `collect` at the
   root and [wm.py](../vidyagym/cli/wm.py) under `wm`. **Only `wm train`
   and `wm push` exist.** There is no standalone `wm eval` or `wm rollout`.
2. [collect.py](../vidyagym/data/collect.py) sets the capture rate, expands
   action repeats and calls [RecordVideo](../vidyagym/data/recorder.py).
   [ActionCodec](../vidyagym/data/codec.py) establishes channel order.
   The recorder writes one row per step and separate POV videos.
   [VidyaDataset](../vidyagym/data/dataset.py) reads `meta/episodes.jsonl`,
   `meta/info.json`, `meta/stats.npz`, step tables and videos.
3. `wm_train` reads dataset metadata, builds `waypoint_config`, loads
   `WaypointWorldModel`, constructs [WaypointTrainer](../vidyagym/train/wm/trainer.py)
   and calls `fit()`. It defaults to `taehv1_5`, rank 8, 600 state updates,
   200 LoRA-stage updates, eight latent chunks, batch 2, accumulation 2,
   learning rate `5e-5` and a 20-minute budget.
4. Stage A trains [FlowStateDynamics](../vidyagym/train/wm/state_wm.py)
   and the joint action encoder, including the [reward and termination
   head](../vidyagym/train/wm/reward.py). Stage B [caches latents](../vidyagym/train/wm/codecs.py),
   evaluates step zero, then trains LoRA and active adapters. Evaluation
   currently runs inside training. The budget checks occur inside loops;
   loading, caching and evaluation can still take substantial time.
5. [waypoint.py](../vidyagym/train/wm/waypoint.py) contains the DiT, adapters,
   training loss, prefix cache, sampler and checkpoint helpers. [core.py](../vidyagym/train/wm/core.py)
   defines `WorldMemory` and `WorldStep`. [env.py](../vidyagym/train/wm/env.py)
   wraps that API. Implement generation in the model, not in Typer or the wrapper.
6. [MetricsLogger](../vidyagym/train/wm/logging.py) writes `metrics.jsonl`,
   `videos/` and `images/`; W&B is optional. Training saves `checkpoint_step*`
   and/or `latest/` containing `config.json`, `adapter_model.safetensors`
   and `vidyagym_meta.json`. These are adapter bundles, not full base weights
   or optimizer-resume snapshots. `wm push` uploads the supplied folder.

Current syntax for a **training** run on an existing compatible recording:

```bash
vidyagym wm train --data dataset_60fps --out runs/waypoint_rgb \
  --base-model Overworld/Waypoint-1.5-1B-360P --codec taehv1_5 \
  --no-state --lora-r 8 --lora-steps 200 --seq-len 8 \
  --batch-size 2 --grad-accum 2 --lr 5e-5
```

Do not use that command as the frozen benchmark. `--lora-steps 0` skips
Stage B **including** step-zero visual evaluation. `--state-steps 0` skips
optimization without necessarily disabling the state network. `--no-state`
disables both conditioning and dynamics. `--codec state_only` alone does not
turn off Stage B. The [RoR2 example](../examples/ror2/wm.sh) is a useful
configuration reference, not a local test: it provisions cloud resources
and replaces output directories.

## 4. Proposed CLI contract — not implemented yet

Keep the current command group. Add only `eval` and `rollout`. Put resolution
of dataset metadata, checkpoint compatibility and option validation in a
shared Python function used by all three commands. Keep Typer thin. A
`--dry-run --json` should print the resolved inputs, trainable modules,
shapes and expected artifacts **before** downloading weights or starting jobs.

```bash
# Target syntax, not commands available in this checkout.
vidyagym wm eval --data dataset_60fps --split val --no-state \
  --base-model Overworld/Waypoint-1.5-1B-360P --horizon-seconds 2 \
  --seed 7 --out runs/frozen

vidyagym wm train --data dataset_60fps --out runs/rgb \
  --no-state --lora-r 8 --lora-steps 200

vidyagym wm train --data dataset_with_state --out runs/grounded \
  --state-conditioning --state-dynamics --reward-head state

vidyagym wm eval --data dataset_with_state --checkpoint runs/grounded/latest \
  --split val --state-source predicted --horizon-seconds 2 --seed 7 \
  --out runs/grounded_eval

vidyagym wm rollout --data dataset_with_state --checkpoint runs/grounded/latest \
  --episode 12 --start-frame 64 --context-chunks 4 --horizon-seconds 2 \
  --views agent_0 --state-source predicted --seed 7 --out runs/clip_12
```

- **`collect`** remains the capture interface. Store measured timestamps
  alongside requested FPS, frame geometry and channel semantics. Offline
  importers must produce the same dataset contract without invoking capture.
- **`wm train`** fits selected modules. Keep existing flags and document
  precedence. `--no-state` is shorthand for both state features off; reject
  contradictory flags. Resolve omitted options from validated capabilities,
  not the presence of a dummy state vector. With no usable telemetry, choose
  RGB-only. `--lora-r 0` should disable LoRA while allowing controller-only
  updates. Reject stages with no trainable parameters. State-only training
  must not construct or download the 1B renderer.
- **`wm eval`** runs a fixed split without updates. Accept either a frozen
  base or an adapter bundle with its pinned base. Emit per-episode measurements,
  aggregate metrics, paired controls and comparison clips. Use the *same*
  evaluator for trainer checkpoints. Never substitute training examples
  for a missing held-out split.
- **`wm rollout`** reproduces one identified interval. `--episode` means
  stored `episode_idx`, not a position in a filtered list. `--start-frame`
  is the first context frame. Default to recorded outgoing actions; support
  a validated replacement action trace for paired experiments. Return frame
  timestamps, optional state/outcomes and the exact inputs needed for replay.
- **`wm push`** stays explicit. Validate the bundle before upload; never
  publish recordings, latent caches, credentials or base weights with it.

**Option semantics:** `--state-conditioning` injects aligned state into the
renderer. `--state-dynamics` learns global transitions independently. At
evaluation, `--state-source none|supplied|predicted` selects the trajectory.
Supplied future state is an oracle diagnostic and must be labeled as such.
Predicted state requires a trained dynamics checkpoint and valid initial
state. `--reward-head none|state|video` selects a learned head; a deterministic
task rule is a separate scorer. Missing labels are not negative labels.
Reject an unavailable head, unsupported views or incompatible clocks rather
than silently substituting zeros, camera 0 or a random model.

## 5. Implementation queue and acceptance tests

### A. Fix time and metadata first — CPU

**Observed:** `RecordVideo.step` saves `x[t]` before the action, paired with
`a[t]`, `r[t]` and the resulting `done`. It does not append the final
observation. `StateSequenceDataset` passes these rows through unchanged.
`FlowStateDynamics.loss` pairs `state[:, :-1]` with `action_tokens[:, 1:]`
and `reward[:, 1:]`, while `evaluate_state_rollout` uses action `t` to reach
state `t+1`. The existing recording test stops before this disagreement.

1. Extend `_DeterministicPhysicsEnv` with alternating moves, an isolated
   impulse, a distinctive terminal reward and a separate timeout. Assert
   `x[t] + move[t] = x[t+1]` after decoding the control, **at the loss input
   and in evaluation**, not just on disk.
2. Use a versioned episode with `T+1` observations and `T` outgoing
   transitions, separate `terminated` and `truncated`, valid-target masks,
   absolute ticks and stable view IDs. Centralize window indices. Adapt legacy
   `T`-row recordings explicitly; never invent a final target or shift twice.
   Keep the terminal outcome even if its image is missing.
3. Apply those indices to `LatentChunkDataset` and `evaluate_waypoint_rollout`.
   Check a numbered-frame codec fixture, startup trim, reset skips, missing
   POVs and end padding. `read_episode` currently cuts every stream to the
   shortest length; this cannot correct different start times.
4. Resolve `agent_ids` from episode metadata and check order across episodes.
   `wm_train` currently reads dataset-level IDs and `privileged_dim` that
   standard collection does not populate. Distinguish per-agent `[T,N,D]`
   from global `[T,Dg]` telemetry. Do not infer real telemetry from the
   recorder's `[0.0]` fallback. Fit matching normalization on train only and
   export those exact statistics. Remove validation fallbacks in both the
   state loader and `WaypointTrainer`.
5. Pass resolved `(height,width)` to `waypoint_config`. Today, even a
   `--frame 640x360` recording can reach the `(256,512)` default. Separate
   capture size, model size and codec padding. Invalidate cached latents on
   changed episode contents, timestamps, view order, preprocessing or codec
   revision; the existing cache mostly checks tensor geometry.

**Done when:** the temporal fixtures pass at every boundary; shifted labels
fail; no split leakage; a two-agent fixture resolves two agents; an RGB-only
fixture resolves no state; the CLI reports `(360,640)` for that capture profile.

### B. Match the frozen reference — first GPU work

- Pin [Waypoint weights and configuration](https://huggingface.co/Overworld/Waypoint-1.5-1B-360P/tree/35acd20e649fe79c1c1002df456696408547202d)
  and the exact [TAEHV-1.5](https://huggingface.co/Overworld-Models/taehv1_5)
  revision/checksum. Verify code provenance and the Apache-2.0 and MIT
  notices separately. Do not copy the [GPL runtime](https://github.com/Overworldai/world_engine/blob/main/LICENSE)
  into this MIT project. Obtain a permitted reference trace for numerical checks.
- Round-trip a known clip. Verify patch order, scale, crop, temporal phase,
  first/last frames and streaming vs batched decoding. Verify weight coverage
  and disabled vs zero-initialized adapters on identical inputs.
- Resolve `training_step` Euler updates vs `step` re-noising using the reference.
  Share the sampler and `[1, .9, .75, .3, 0]` schedule. Record every noise
  draw; `fixed_eps` currently controls only the first. Match prefix control
  and state conditioning in `init_memory` to training. Compare per-step
  predictions, cache commits and several successive chunks.
- Implement `wm eval` and `wm rollout` over the same Python generator.
  Test CLI wiring with tiny models and local fixtures before GPU runs.

**Done when:** fixed-noise replay is reproducible, streaming and offline
outputs agree within recorded dtype tolerances, and the frozen paired-motion
experiment is inspectable. Without reference outputs report *internal
consistency*, not pretrained parity. Do not tune LoRA to hide a mismatch.

### C. Adapt one game, then add state and outcomes

Run frozen → controller residual only → controller plus rank-8 LoRA on
identical prefixes and noise. Verify the intended parameter names actually
change. Overfit one clip before running the small training recipe. Compare
correct, zero, shuffled and ±1-frame-shifted controls. Keep the smallest
adapter that improves motion accuracy without degrading stability.

Then compare **absent → supplied → shuffled → predicted** state. Train the
zero-init residual on normalized state before testing guidance. With state
dropout at 15%, compare `v_null + w * (v_state - v_null)` with `w=1` first,
then `0`, `1.5`, `3`. Keep noise, actions and camera identical. Match the
trained null path: zero input before a biased MLP differs from no residual.
Use separate caches if dropping whole histories. Add no second pass by default.

Train dynamics separately and measure the oracle-to-predicted gap. Report
state error by field and time against persistence. Compare state or video
reward predictions to known labels, including rare events, termination
calibration and missing-data masks. A video head must be evaluated on generated
latents as well as real ones. Do not report unobserved outcomes as zero reward.

### D. Prove multiplayer consistency on offline data

`LatentChunkDataset` and visual evaluation select camera 0; `step` slices
agent 0 and ignores `render_agents`. Replace these together. Start with
joint actions `[B,N,F,K/C]`, one shared state trajectory `[B,S,D]`, per-agent
reward `[B,N,S]`, global termination `[B,S]` and frames `[B,V,F,3,H,W]`.
Here `F=4` RGB frames, `S` is the number of state updates and `V` the
requested view count. Batch views through the same renderer. Cache history
and noise by stable camera identity, never by request position.

Test `V=0,1,2` with the same world seed. Shared state and outcomes must not
change with view selection. Reordering views must only reorder images. Test
missing camera history, partial resets and synchronized event timing.

For [CounterStrike-10K](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset)
start with `tiny` offline. In `dust2dream`, preserve whole-match splits,
round/player slots, the 255-field global schema, `frame0_tick`,
`frame_tick_stride` and every trim offset. Do not use independently trimmed
ego clips as synchronized world trajectories. Check dataset and game rights
before redistribution; the dataset release is CC BY-NC 4.0.

**Timing checks:** at 60 FPS, four frames span 66.7 ms. At 32 FPS and 64 Hz
source ticks, a prefix ending at tick 100 consumes outgoing action rows
100/102/104/106 and predicts images at 102/104/106/108. Use 32 Hz state
first, then test 16 Hz with state endpoints 104/108. Never call dynamics
four times for two updates. Sum relative deltas once; retain event timing
and held durations. Changing playback FPS does not change model time.

## 6. What the next engineer should leave behind

- A reproducible command, code revision plus local patch identity, dataset
  split and schema hashes, clock/geometry, control units, normalization,
  checkpoint and codec checksums, active modules, precision, seeds and noise
  trace. Save this resolved manifest beside the adapter and each evaluation.
- A local report at 0.5, 1, 2 and 4 seconds, listing valid clip counts,
  motion direction/gain/lag, perceptual error, boundary artifacts, drift,
  streaming latency, decoded FPS and peak memory. Aggregate by episode or
  match. Separate oracle runs from forecasts and throughput from simulated time.
- Paired clips: reference, codec reconstruction, frozen forecast, changed
  control and adapted forecast when available. Include failure cases.
- CLI tests for legacy flags, invalid combinations, missing splits, unsupported
  views, dry-run without downloads and machine-readable output. With `--json`,
  send progress to stderr; the current trainer prints progress to stdout.
- A reload test that rejects missing/incompatible adapter tensors, verifies
  the actual checkpoint exists after budget exhaustion and reproduces the
  same held-out branch. The current `from_adapter` can skip an absent weights
  file and loads adapter keys non-strictly.

**Stop after the first milestone and review the evidence.** If a changed
control produces no corresponding motion, report the failing stage and keep
the reproduction. Do not scale to additional games, views or longer runs
until the single-view baseline is credible.
