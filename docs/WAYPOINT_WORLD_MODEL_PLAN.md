# Waypoint in VidyaGym: world model implementation plan

For the current implementation, proposed `vidyagym wm` commands, test baseline
and ordered work queue, start with the [engineering handoff](WAYPOINT_WORLD_MODEL_HANDOFF.md).

**First milestone:** give the model a short real video prefix and a timestamped
sequence of controls. Generate the next two seconds without seeing more real
frames. Replay the same prefix with one control changed. The generated motion
should change in the right direction, at the right time, by roughly the right
amount. Start with **one camera, no state, frozen Waypoint**.

The deliverable is a reproducible world-model checkpoint, a streaming rollout
API, and a held-out evaluation with paired videos and quantitative results.
Everything below is a plan unless explicitly described as existing.

## 1. Architecture: one renderer, optionally one shared simulation

Keep [WaypointWorldModel](../vidyagym/train/wm/waypoint.py), the frozen
[TAEHV codec](../vidyagym/train/wm/codecs.py), and the existing
[WorldMemory / WorldStep](../vidyagym/train/wm/core.py) interface. Do not
introduce another video predictor. Keep game-specific conversions outside
the transformer. The same code should handle these three experiments:

- **Video + actions:** render the next latent from previous latents and local
  controls. `state_dim=0`, no state encoder or dynamics. Valid for a new game
  with only video and controls. Outcomes may be unavailable.
- **Video + actions + supplied state:** inject an aligned state trajectory
  through a small zero-initialized residual. No learned dynamics required.
  Recorded future state is an **oracle renderer test**, not a forecast.
- **Video + actions + predicted state:** run [FlowStateDynamics](../vidyagym/train/wm/state_wm.py)
  once on the **joint** actions, then render any requested cameras from that
  same trajectory. State-only execution skips rendering entirely. After
  initialization, no recorded state, events, or frames enter this forecast.

`N` agents and `V` rendered views are different quantities. Single-player is
`N=V=1`. In multiplayer, start with `N>1, V=1`, then `V=2`. Without shared
state, independently plausible videos are not evidence of a consistent world.

### Proposed boundary for one full chunk

- `init_memory(prefix, prefix_actions, prefix_state?, timestamps, view_ids)`
  warms the renderer and optional dynamics using history only.
- `step(memory, joint_actions, *, render_agents, supplied_state?, noise)`
  takes the next interval's controls, never the interval after it. It returns
  a `WorldStep` and new memory. Use explicit state source `none`, `supplied`
  or `predicted`; reject contradictory or missing inputs.
- Store joint actions as `[B, N, F, K]` and `[B, N, F, C]` for discrete and
  continuous channels on the RGB grid. `F=4` for this codec. Use timestamps
  to aggregate separately for dynamics. Return frames `[B, V, F, 3, H, W]`,
  optional global state `[B, S, D]`, reward `[B, N, S]` and termination
  `[B, S]` on the simulation clock. `S=F` initially. Include sample times,
  valid masks and view IDs. For video-only outcomes use an explicitly named
  output clock, not four copies of a chunk label.
- One global state memory per world; one latent, KV cache, decoder history
  and noise stream per active camera. Keep the public API functional so two
  branches from the same prefix cannot mutate each other.

## 2. Fix these before spending GPU time

### A. Align recorded transitions, training windows and evaluation

[RecordVideo.step](../vidyagym/data/recorder.py) saves the **previous**
observation together with the action just executed and its resulting reward
and done. Thus row `t` means `(x_t, a_t, r_t, end_t)` for the transition to
`x_{t+1}`. [StateSequenceDataset](../vidyagym/train/wm/trainer.py) currently
passes these arrays through. `FlowStateDynamics.loss` uses `action_tokens[:, 1:]`
and `reward[:, 1:]` to predict changes from `state[:, :-1]`. That selects the
next transition for this recorder. Video training and evaluation also slice
actions at the same indices as target frames; audit codec startup before shifting.

1. Make a canonical episode contain `T+1` observations and `T` outgoing
   transitions. Save the last observation, separate termination from truncation,
   and store source ticks, validity, agent IDs and per-view timestamps. Version
   old recordings explicitly. If the last observation is missing, mask the
   unmatched state/video target; do not substitute the next episode's reset.
2. Build **one** transition index in `vidyagym/data/` for state windows, latent
   windows and rollout evaluation. For an incoming-action loss, prepend one
   masked placeholder and shift outgoing actions, outcomes and masks exactly
   once. Alternatively change the loss to read outgoing transitions directly.
   Keep terminal transitions; mask only padding and reset crossings.
3. Use numbered frames, a one-tick impulse, a known state increment and a
   terminal reward. Assert exact input/target indices in every loader, through
   reset skipping, trimming and the first/last latent. Changing a later chunk's
   controls must not affect earlier outputs. Do not claim within-chunk causality
   when conditioning on a complete chunk.
4. Split by episode or match **before** windowing. Fit normalization only on
   train. Remove the state loader's fallback to arbitrary episodes for empty
   validation splits. Fail clearly when a split has no valid windows.

**Pass:** zero indexing errors on the fixture, no overlapping source episodes
across splits, and the correct action lag beats shifts of ±1 frame on controlled
motion clips. Investigate measured capture delay rather than assuming it is zero.

### B. Prove the frozen checkpoint and sampler are correct

Pin [Waypoint-1.5-1B-360P](https://huggingface.co/Overworld/Waypoint-1.5-1B-360P)
at `35acd20e649fe79c1c1002df456696408547202d` and the exact
[taehv1_5](https://huggingface.co/Overworld-Models/taehv1_5) weights by
revision and checksum. Use the checkpoint configuration, not the generic
`frame_hw` default or the `super` codec. Explicitly test 640×360 input,
padding, patch order, latent scaling, temporal startup/trim and crop back to
the requested image. A successful key load alone is insufficient.

There are three current train/rollout differences in `waypoint.py` and
`trainer.py` to resolve:

- `training_step` uses Euler updates; `step` re-noises the clean estimate
  with fresh noise between steps. `fixed_eps` only fixes the first draw.
  Determine the correct update from a pinned reference trace. Use one sampler
  in both paths with explicit noise for every draw and the native schedule
  `[1, .9, .75, .3, 0]`. Keep gradient truncation separate from sampling math.
- Training prefills the cache with controls and optional state; `init_memory`
  currently omits both. Use equivalent prefix conditioning, positions and
  cache eviction in training, replay and generation.
- Evaluation decodes the concatenated sequence; streaming decodes a latent pair.
  Compare them across chunk boundaries. Retain enough causal decoder history
  to eliminate drift; measure stream latency separately from batched decode.

**Pass:** compare fixed-input latent statistics, first denoiser output, each
sampler step, clean cache commit and decoded frames against independently
obtained reference outputs. Record dtype-specific tolerances and errors.
Require no missing base weights, zero-init adapters equivalent to disabled
adapters, deterministic replay with a supplied noise trace, and stable
multi-chunk output after save/reload. If no reference exists, report internal
consistency only; do not call it pretrained parity.

## 3. Set time explicitly

Store `source_hz`, `video_fps`, `state_hz`, `frames_per_latent`, frame
timestamps and units in the dataset and adapter manifest. Derive chunk
duration as `frames_per_latent / video_fps`. Playback FPS and generation
throughput are separate measurements.

- **First baseline:** 60 FPS, four frames per latent, 15 chunks/s of simulated
  time. Use the existing [RoR2 capture profile](../examples/ror2/wm.sh) as a
  starting point for permitted recordings. Repeating a command four times
  does not mean throwing away three recorded frames.
- **CounterStrike-10K:** 64 Hz source ticks, 32 FPS RGB, eight chunks/s.
  Start with 32 Hz state for direct alignment. Compare the existing 16 Hz
  state representation later: two state updates per four images require a
  timestamp-aware projection, not four dynamics calls. A 16 FPS video cache
  instead spans 250 ms per chunk; rebuild from source for 32 FPS experiments.
- **Timing fixture:** a prefix ending at tick 100 takes outgoing controls
  from frame rows 100, 102, 104, 106 and predicts RGB at 102, 104, 106, 108.
  At 16 Hz, state updates end at 104 and 108. Sum relative displacement once,
  preserve taps, and encode held inputs by duration. Never aggregate raw and
  already frame-aggregated actions together.

Train one rate per adapter initially. Later compare separate adapters with
one mixed-rate adapter conditioned on elapsed time. Evaluate equal durations
in seconds. Defer partial-latent streaming: reusing initial noise cannot
guarantee that a later input leaves previously emitted frames unchanged.

## 4. Fine-tune in controlled stages

Use identical splits, prefixes, actions and noise traces across runs. Save
the smallest adapter that improves the held-out experiment.

1. **Frozen baseline.** Map named channels from [ActionCodec](../vidyagym/data/codec.py)
   into the pretrained controller. Verify sign, gain, axes, no-op and units.
   Compare correct, zero and shuffled controls. Log unsupported channels.
2. **Controller only.** Train the existing zero-initialized action residual
   with the DiT and codec frozen. The current residual averages slot embeddings:
   if early vs late impulses are indistinguishable, try learned slot weights
   before adding a larger encoder.
3. **Per-game visual LoRA.** Start at rank 8, alpha 8 on attention projections
   and controller fusion. Use `seq_len=8`, batch 2, accumulation 2, learning
   rate `5e-5` and 200 updates as a smoke run, not a convergence target.
   First overfit one short clip. Then compare held-out motion, appearance
   and drift against controller-only. Try rank 16 only for demonstrated
   underfit. Keep base and codec frozen; verify exactly which tensors update.
4. **Optional state residual.** Normalize with train statistics, order state
   relative to the requested camera, add validity bits and inject through the
   existing zero-init projections. Train with aligned recorded state, then
   measure sensitivity to noisy and predicted state. Compare absent, correct,
   shuffled and edited state at identical noise. Try entity tokens only if
   the flat MLP fails on controlled single-entity edits.
5. **Optional classifier-free guidance.** Keep the action and camera fixed.
   Drop state on 15% of sequences, define an explicit null residual, and use
   `v = v_null + w * (v_state - v_null)` at each denoising step. Existing
   dropout zeros the input before a biased MLP; match that exact null for
   old checkpoints or retrain with an output gate. With whole-history
   dropout, maintain separate null and conditional caches. Start at `w=1`
   (one pass); test `0`, `1.5`, `3` against consistency, artifacts and cost.
   Guidance steers rendering; it cannot advance state or enforce shared physics.
6. **Autonomous dynamics.** Train `FlowStateDynamics` separately on the aligned
   joint transitions. Compare persistence and simple delta prediction first.
   Evaluate open-loop state error by field and elapsed time. Feed predicted
   trajectories into the frozen renderer and measure the gap to oracle state.
   If that gap dominates, improve dynamics before increasing LoRA capacity.

## 5. Outcomes and multiplayer

**Outcomes are optional but must be honest.** Expose one named source per
run: `none`, `rule`, `state_head` or `video_head`. The current model predicts
outcomes only through state dynamics. A video-only run should return `None`
plus an availability mask, never label missing outcomes as observed zeros.

- Prefer a deterministic transition rule where state suffices. Otherwise
  reuse [RewardDoneHead](../vidyagym/train/wm/reward.py) for per-agent two-hot
  reward and global binary termination. Keep agent inactivity and time limits
  distinct. Score the terminal transition once, then mask later samples.
- Without state, first freeze the renderer. Fit a small head on pooled clean
  history, actions and the resulting latent using labeled transitions. Evaluate
  separately on real and generated latents; never score a forecast with
  recorded future features. Compare reward MAE, event precision/recall and
  termination calibration against constant baselines. Skip the head if labels
  do not exist.
- `LatentChunkDataset`, `evaluate_waypoint_rollout` and `WaypointWorldModel.step`
  currently select camera 0. Replace that selection with synchronized
  `(episode, interval, view_id)` samples. Feed all players' actions to dynamics;
  gather the selected camera's local controls and ego-relative state for
  rendering. Batch views through **one shared DiT**, not one model per player.
- Seed cameras from synchronized prefixes. Reject missing history or perform
  an explicit warm start when enabling a new view. Separate world randomness
  from camera randomness, keyed by stable IDs. With identical inputs and
  noise, rendering zero, one or two views must leave state and outcomes
  unchanged. Reordering views should merely reorder outputs. Verify partial
  resets and cross-view event timing before scaling beyond two cameras.

## 6. CounterStrike-10K as the second dataset

Keep the [dataset](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset)
importer and Dust II schema in `dust2dream`; export the canonical episode
format to VidyaGym. Start offline with `tiny`, then one map from `10k`.
Use the [paper](https://arxiv.org/html/2612.01376) and release metadata to
verify each source's clock and label convention.

1. Split whole matches first. Join states, actions and events by match, round,
   absolute tick and player ID. Preserve the round-to-slot mapping and
   `10 × 21 + 45 = 255` global fields. Preserve raw ticks and field masks.
2. Join POV frames using `frame0_tick`, `frame_tick_stride` and every trim
   offset. Cache the absolute first tick per view. Do not join independently
   trimmed clips by local frame number or substitute ego-only data for global
   state. Use overlapping valid spans and keep the source's no-HUD treatment.
3. Run single-view action-only, then oracle-state, predicted-state and paired
   camera experiments in that order. Use synchronized camera metadata and
   annotations for measurement. Distinguish round-end events from recording
   boundaries. Report unique match duration separately from summed POV-hours.

## 7. What to ship and when to stop

For every run, save a manifest with dataset split and schema hashes, weight
revisions, adapter targets, normalization, timing, action units, state and
outcome sources, noise seeds, code version and precision. Save adapters,
dynamics and heads separately from base weights. Keep the independent
VidyaGym implementation; verify provenance and notices for Apache-2.0
Waypoint weights, MIT TAEHV and the separate [GPL runtime](https://github.com/Overworldai/world_engine/blob/main/LICENSE).
Review the dataset's CC BY-NC 4.0 terms separately before distribution.

**Ordered implementation and acceptance:**

1. `data/recorder.py`, `data/dataset.py`, `train/wm/trainer.py`: transition
   fixtures and split checks pass. No training job needed.
2. `train/wm/codecs.py`, `waypoint.py`: frozen reference trace, common
   sampler, deterministic cache/decoder tests. Stop on parity failures.
3. `trainer.py`: fixed held-out replay suite at 0.5, 1, 2 and 4 seconds.
   Save side-by-side reference, reconstruction, frozen and adapted clips.
   Report perceptual error, motion direction/gain/lag, temporal drift,
   chunks/s, decoded FPS, peak VRAM and p95 chunk latency. Require correct
   controls to beat shuffled controls on motion, not just pixel similarity.
4. `state_wm.py`, `reward.py`: independent state and outcome benchmarks,
   followed by oracle-vs-predicted rendering. Report paired differences by
   episode or match, not by treating neighboring frames as independent.
5. `core.py`, `waypoint.py`, `trainer.py`: paired-view invariance tests and a
   synchronized two-camera rollout. Only then test more views or mixed games.

**The first useful result is a trustworthy, action-responsive frozen
single-view rollout.** If that fails, debug time alignment, codec and sampler
before attributing the problem to missing state or insufficient fine-tuning.
