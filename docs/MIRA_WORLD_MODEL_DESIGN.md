# VidyaGym world model: modular MIRA

**Design proposal · RoR2 first.** Use a frozen vision encoder to describe the
screen, learn a compact video representation, then train an action-conditioned
simulator from scratch. The simulator predicts the next compressed observation
without having to draw it. A separate decoder draws the result.

**Decision:** select SigLIP 2 or DINOv3 with one config key when **building**
the codec. Keep encoder-specific details out of the dataset, dynamics, sampler
and environment. A different encoder normally requires training a new codec
and predictor. Loading a different pretrained encoder into an existing trained
simulator is a separate compatibility problem.

[Example YAML](mira-ror2.example.yaml) · [Encoder options](#encoder-options) ·
[Training pseudocode](#training-pseudocode) · [Clock and rollout](#clock-and-rollout) ·
[Tests](#what-counts-as-a-pass)

![The prompt is encoded once. One joint MIRA step predicts a latent grid, appends it to history, and optionally renders video and other outcomes.](figures/mira-modules.png)

## What exists and what changes

- **Existing experiment:** [single-clip MIRA](../examples/ror2/MIRA_OVERFIT.md)
  uses upstream MIRA dynamics, a frozen TAESD image encoder and two concatenated
  frames (128 channels). A separate clip-specific decoder memorized the RGB
  targets. Its perfect replay does **not** establish exact latent prediction,
  steering, or stable short-context generation.
- **Upstream reference:** MIRA uses a frozen DINOv3-L/16, learned compression,
  a 28-layer video decoder of width 1152, and 512×288 video at 20 Hz. It trains
  the codec before the simulator. Codec training uses DINO twice: to extract
  features and to measure feature consistency during reconstruction.
- **Proposed here:** keep that two-stage architecture, expose both uses of the
  vision model through one adapter, and reduce the decoder and predictor for
  the first test. Start at 192×96, 8 Hz, one player. Fit the normal video
  decoder, then **freeze it before training or scoring dynamics**. No per-clip
  correction network or decoder refit on rollout errors.

The [current backend registry](../vidyagym/train/wm/pipeline.py) handles
`wddq`, `predictor` and `joint`. The YAML below is a **proposed configuration
contract**, not a `vidyagym wm fit` command or a file accepted by upstream Hydra.

## Configuration

The top of [the complete YAML](mira-ror2.example.yaml) selects the model.
The rest defines the encoder registry, data mapping, training and evaluation.
This is the first experiment, not a claim about optimal hyperparameters.

```yaml
vision: siglip2_b16_naflex  # or dinov3_b16, dinov3_l16
video: {height: 96, width: 192, fps: 8, frames: 40, prompt: 8}
codec: {kind: raev2, channels: 32, spatial_stride: 2, temporal_stride: 2}
decoder: {kind: causal_vit, width: 512, layers: 8, heads: 8}
dynamics: {kind: mira_flow, width: 512, layers: 8, heads: 8, kv_heads: 2}
sampler: {kind: euler, steps: 10, schedule: linear, history: full}
views: {kind: single, players: 1}
state: {kind: none}
outcomes: {reward: false, termination: false}
```

### Encoder options

1. **Open baseline — `siglip2_b16_naflex`.** Use the vision tower from
   [Google SigLIP 2 Base/16 NaFlex](https://huggingface.co/google/siglip2-base-patch16-naflex)
   (Apache-2.0). Its 768-wide patch features preserve a rectangular layout.
   Supply the actual patch grid and padding mask; don't let a processor
   silently resize it to a square or return a pooled embedding. The proposed
   adapter must reproduce the processor's pixel scaling with differentiable
   tensor operations. NaFlex with MIRA's bottleneck is an experiment.
2. **Matched-width comparison — `dinov3_b16`.** Use
   [DINOv3 Base/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)
   (768 channels). This isolates the backbone choice at the same projection
   width. For both Base variants, start with zero-based blocks 5–11; these
   are proposed taps, not published defaults.
3. **Reference encoder — `dinov3_l16`.** Use
   [DINOv3 Large/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
   (1024 channels), blocks 11, 13, 15, 17, 19, 21, 23. This matches MIRA's
   feature extractor, not its full compute budget. Both DINOv3 variants
   require approved weights under Meta's license. The upstream loader expects
   Meta `.pth` files; use a compatible Transformers adapter for Hugging Face
   safetensors. Check patch features against the native loader before declaring
   parity. Never fall back to random weights or a different encoder.

**Fair comparison:** hold the clip, crop, loss weights, decoder size, optimizer
budget, seed set, sampler and metrics fixed. Train each codec independently.
Use pixel error, LPIPS and visual review across models, not each candidate's
own feature loss as a common leaderboard. Report time and peak memory separately.

### Other options and consequences

- `sampler.history: full` keeps all prior pairs. `rolling_4_pairs` keeps four
  recent pairs plus the configured register. `refreshed` is a diagnostic that
  restores real history before every prediction, never a free-running result.
- `codec.temporal_stride: 1` gives one frame per step. Set decoder temporal
  patch size and action pooling to 1, refit the codec and dynamics, and change
  the clock contract. Derive those sizes; don't expose conflicting switches.
- `views: {kind: tiled, players: 2}` or `4` enables joint views. Requires
  synchronized training data and a trained player mixer for that count.
- `state: {kind: masked_entities, schema: ror2_v1}` enables the proposed
  typed state adapter. `outcomes: {reward: true, termination: true}` enables
  the proposed supervised heads. Both require suitable labels. They are
  independent of encoder selection and off in the visual baseline.
- A different dynamics backend can implement the same outer `predict_next`
  contract. Its loss, sampler, cache format and weights are backend-specific.
  A generic diffusion network is not automatically causal or action-conditioned.

## Module boundaries

`B` is batch size, `P` players, `T` RGB observations, `K` latent steps and
`D` encoder width. Shapes below use height before width and channels last at
API boundaries. Permutations into PyTorch or upstream layouts stay in adapters.

1. **Game adapter** — `read_window(episode, clock, schema) → ClipBatch`.
   Return RGB `[B,P,T,96,192,3]`, observation timestamps, `T−1` outgoing
   actions with elapsed times, observation/transition masks, and any labeled
   state, rewards, true terminations and truncations. Preserve player IDs.
   The first test uses [G2 train episode 0 and its recorded controls](../examples/ror2/overfit_mira.py).
   Never join two episodes. Reject incomplete pairs in this first version.
2. **Vision adapter** — `patch_maps(rgb) → FeatureMaps`. Accept RGB in
   `[0,1]`. Own weight loading, transforms, spatial position handling, chosen
   blocks, normalization, non-image token removal and grid validation. Return
   seven normalized maps `[B,P,T,6,12,D]` and patch validity. Require dense
   6×12 maps for this preset. No text encoder. A frozen adapter still needs
   to propagate gradients to reconstructed images during codec training.
3. **Bottleneck** — `compress(maps) → z_raw`. Average the selected layers
   and add the last layer. Apply a learned 3D convolution over time, height
   and width, kernel = stride = `(2,2,2)`, with `D` input and 32 output
   channels. Fold players into the batch, never into time. The output
   `[B,P,20,3,6,32]` has 18 spatial tokens per pair per player. A **latent**
   is one such compressed grid, not an image or an object list.
4. **Video decoder** — `decode(z_raw, memory) → RGB, memory`. Spatially
   upsample by two with a transposed convolution. Apply a video ViT with
   spatial attention within each grid and causal attention across grids.
   Unpatch each token to a `2×16×16` RGB block. One pair generates two
   frames together. Causality is between pairs, not between their two frames.
   For the baseline decode the complete prefix and retain the latest pair;
   optimize with a separate decoder cache only after parity tests.
5. **Conditioner and dynamics** — `predict_next(history, controls, prior,
   noise) → z_next`. The action adapter owns button embeddings, camera units,
   pooling, optional state and player mixing. The dynamics module sees
   standardized grids and 512-wide conditioning, not a particular encoder
   or a game key name. The sampler owns the denoising loop.
6. **Step outputs** — `heads(previous, controls, predicted, prior) → outcomes`.
   Derive optional next state, per-player rewards and termination from the
   **same sampled transition** as the video. Drawing the next frame must not
   cause another world step. Skip rendering for state-only consumers, but
   retain enough latent history to render again.

## Inside MIRA

![All eight transformer blocks use spatial attention and feed-forward layers. Blocks 1, 5 and 8 attend across time. Ten integration steps make one latent prediction.](figures/mira-dynamics.png)

Start near the existing 40M scale: width 512, 8 layers, 8 query heads and
2 key/value heads. Report exact parameter counts at construction, separately
for frozen and trainable modules. Changing 128 latent channels to 32 changes the
projection weights and parameter count, even at the same transformer size.

- **Visual input:** sum separate linear projections of the noisy target and
  previous clean latent. At the start of a sequence use a learned start token.
  Use spatial and temporal rotary positions, one temporal register and one
  spatial register row, removed before the output projection.
- **Action input:** embed each button, apply a signed logarithm to relative
  camera deltas, learn pooling over the two controls, and combine the vectors.
  RoR2 uses commanded degrees per tick, not measured pose changes or mouse
  hardware counts. Store the units and scaling in the action schema.
- **Conditioning:** add a flow-time embedding to the action vector. Adaptive
  layer normalization conditions attention and feed-forward layers. Spatial
  attention is bidirectional within the current grid. Temporal attention is
  causal in zero-based blocks 0, 4 and 7. The head predicts a velocity grid
  with the same shape as the target. Flow time `τ` is not game time.

## Training pseudocode

These are interface sketches. Each stage writes its own manifest and checkpoint.
The one-clip fit is a capacity test, not a validation split.

### A. Train the codec from pixels

```python
vision = registry.load_verified(cfg.vision).eval().requires_grad_(False)
compressor = Conv3d(vision.width, 32, kernel_size=(2, 2, 2), stride=(2, 2, 2))
decoder = CausalVideoViT(cfg.decoder, patch_t=2, patch_hw=16)
for rgb in training_clips:                        # float RGB in [0, 1]
    with no_grad():
        target = vision.patch_maps(rgb)
    features = mean(target.layers) + target.layers[-1]
    z_raw = compress_per_view(compressor, features)
    recon = decoder.decode_clip(z_raw)            # return [0, 1] RGB
    pixel = l1(recon, rgb)
    perceptual = lpips(sample_same_frames(recon, rgb, fraction=0.25),
                       input_range=(0, 1))        # adapter scales to [-1, 1]
    j = sample_indices(T, fraction=0.25)
    # Frozen weights, but DO NOT detach the reconstructed-image path.
    pred_maps = vision.patch_maps(recon[:, :, j])
    feature = layer_mean_mse(unit(pred_maps), unit(target.at_frames(j)))
    loss = balance_against(pixel, [perceptual, feature], decoder.last_weight)
    update(loss, [compressor, decoder])
freeze(vision, compressor, decoder)
stats = fit_latent_stats(train_split_only)
publish_codec(vision, compressor, decoder, stats)
```

`balance_against` uses detached ratios of gradient norms at the decoder's
last layer, following MIRA. Use the selected encoder for **both** feature
paths. Otherwise a SigLIP run still needs DINO access. Cache real features
when transforms are fixed. Never cache the reconstructed branch during fitting.

### B. Train dynamics from scratch on frozen latents

```python
z = normalize(codec.encode(clip.rgb), codec.stats)
z = tile_views(z)                                # [B,K,3*P,6,32]
past = shift_right(z, learned_start_grid)
u = pool_aligned_actions(clip.actions)            # [B,K,512], learned first token
u += optional_prior_state(clip, pair_start_only=True)
eps = randn_like(z)
tau = uniform(shape=(B, K, 1, 1, 1))
x = (1 - tau) * eps + tau * z
velocity = dit(x, clean_past=past, condition=u, flow_time=tau)
loss = masked_mse(velocity, z - eps, clip.valid_pairs)
update(loss, [dit, action_encoder, learned_start_grid, enabled_adapters])
```

The local pilot uses two independently noised copies of the same sequence.
Disable action dropout and weight decay for this diagnostic. Start with the
upstream clean-past flow objective. No self-forcing or distillation in the
baseline. A later generated-history fine-tune must be scored against this
same frozen decoder, prompt and seed set.

## Clock and rollout

![Four real pairs seed sixteen predictions. The first predicted pair contains frames 8 and 9 and uses actions 7 and 8.](figures/mira-clock.png)

For `T=40` observations there are 39 transitions. `a[t]` moves observation
`t` to `t+1`. Pair `i` contains frames `2i, 2i+1` and, after the initial
pair, consumes actions `2i−1, 2i`. The first pair has a learned action token.
The last predicted pair consumes actions 37 and 38. The prompt is frames
0–7; its last observed transition is action 6. The camera control ablation
must start at action 7, not 8.

```python
history = prime(normalize(codec.encode(rgb[:8])), actions[:7])
prior = last_available_prompt_state_or_none()
for i in range(4, 20):
    controls = actions[2*i-1 : 2*i+1]            # time axis; offline replay
    c = condition(controls, prior)
    x = randn_like(history.last, generator=rollout_rng)
    for k in range(10):
        v = dit.velocity(x, history.read_only(), c, tau=k / 10)
        x = x + 0.1 * v
    result = heads(history.last, controls, x, prior)
    history.commit(x, c)                         # exactly once per pair
    prior = result.next_state
    if render:
        raw = unnormalize(untile_views(history.latents))
        result.rgb = decoder.decode_clip(raw).last_two_frames()
    yield result
    if result.terminated or result.truncated:
        break
```

**Offline vs live:** 8 Hz video with stride 2 means 4 predictions per second.
Recorded action 8 may depend on frame 8, which the player has not seen when
frame 7 is displayed. Never claim an 8 Hz reactive policy from that replay.
For live use, train with two ticks precommitted per step (for example repeat
a held action, respecting delta units), or use stride 1. Record real timestamps;
integrate changes in camera angle over each interval and preserve short button
events. Align variable-rate captures before batching. Mixed-clock training
would additionally need a duration embedding and validation at each rate.

## Swapping parts without silent corruption

The portable unit is a **matched bundle**: encoder and compressor metadata,
latent statistics, decoder, predictor, control schema and optional heads.
The model identifier alone is insufficient. Hash canonical metadata and
weight digests, not paths or timestamps.

```python
vision_id = hash(weights_sha256, preprocessing, patch_grid, taps, aggregation)
latent_id = hash(vision_id, compressor_sha256, layout, strides, clock, stats)
cache_key = hash(latent_id, dataset_version, split, episode, frame_range, views, crop)
assert predictor.latent_id == decoder.latent_id == cache.latent_id == latent_id
assert predictor.schema == (controls, units, clock, player_order, state_schema)
```

- **New vision encoder:** resolve the preset, refit compression and decoder,
  regenerate stats and latents, train a matching predictor. Reuse raw episodes,
  control labels, splits, evaluation code and the model architecture. Even
  DINOv3-B and SigLIP 2-B, both 768-wide, encode different features.
- **New decoder only:** train on the same frozen `z_raw`. The predictor and
  latent cache can stay. Version the decoder independently; rerun RGB and
  rollout tests. Do not quietly replace it during a dynamics comparison.
- **New sampling steps:** no weight change for the linear Euler baseline.
  Recheck speed and drift. A different cache policy requires parity and
  rollout tests; it is not guaranteed to work just because it loads.
- **Optional compatibility experiment:** freeze the old codec and predictor.
  Train a new encoder projection to match paired reference latents. Keep the
  candidate's own ID. Only permit explicit compatibility after held-out
  reconstruction, long rollout and action-swap tests. Never bypass an ID
  mismatch based on shape alone.

## State, outcomes and multiplayer

**State is optional, not a second oracle.** Starting with RGB and actions, add
a zero-initialized projection of masked prior state only when the data supports
it. Encode static maps once per actual layout. Maintain persistent entity IDs,
existence masks and typed fields. Predict changes to player pose, health and
chest status; feed predicted values into the next step. Missing labels are
not zeros. A map can draw these records directly alongside the RGB decoder.
The video and state heads share a transition, but agreement still needs testing.
This is an extension, not the separate state-first [SCWM pilot](SCWM_WORLD_MODEL_DESIGN.md).

**Outcomes.** Start with a readout over previous and next grids, pooled
controls and optional prior state. Reuse [the reward utilities](../vidyagym/train/wm/reward.py)
for 255-bin symlog two-hot reward targets. Supervise termination separately
with masked binary cross-entropy. For a joint two-tick decision, sum rewards
through the first terminal, mask any post-terminal tick, and never cross
reset. Preserve truncation as a time limit rather than teaching it as death.
If a partial terminal pair cannot be represented, exclude it from video loss
and handle it with an explicit valid-tick mask for outcome training or use
stride 1. No labels means no corresponding loss or validated outcome claim.
Keep the [preview-only restriction](../vidyagym/train/wm/image.py) until
held-out return error, event recall, false stops and missed terminations
meet task-specific thresholds fixed before training.

**Multiplayer.** Begin with fixed `P` synchronized, player-ordered POVs, one
codec applied independently, and one MIRA prediction per match. Stack the
grids vertically: two views give `6×6×32`, four give `12×6×32`. Add player
embeddings to action vectors, concatenate and project `P×512 → 512`. Split
before decoding. Warm-start compatible single-player weights; train the
new mixer and handle shape-dependent start grids explicitly. Pool the joint
transition once for shared entities; use player-specific readouts for rewards
and private state. Keep drawing optional; do not change the modeled player
set by hiding a rendered camera. Tiling increases spatial attention cost
roughly quadratically with player count. Arbitrary counts need a different,
mask-aware mixer and training data.

## What counts as a pass

Run in order. The first three tests use **one sequence**. The rest are
separate questions; one successful replay cannot answer them.

1. **Interfaces and causality.** Both adapters produce the declared grid and
   finite values. Vision weights have no gradients; the reconstruction
   branch has gradients to RGB. Reject conflicting cache IDs. Perturbing
   action 9 must not change frames 8–9. Reordering the batch cannot reveal
   the branch. Reset all caches before a new episode.
2. **Codec only.** Compare original and reconstructed frames, inspect small
   UI details and the worst frame. Save lossless RGB. If the decoder is
   blurry on real latents, stop before training dynamics.
3. **Closed loop.** Use the same frozen codec for every comparison. Report
   latent RMSE, replay vs decoded target, decoded target vs recording,
   replay vs recording, worst frame and final-second error. Score only frames
   8–39 for seeds 0, 1 and 2. “Pixel-perfect” means zero unequal RGB bytes
   for every generated frame and seed before MP4 encoding. A decoder match
   alone is not a raw-pixel match.
4. **Isolate drift.** Compare real-prefix refresh, full predicted history
   and rolling four-pair history with identical noise. If only rolling fails,
   check cache positions, register retention and training window mismatch.
   Report end-to-end latency per pair including decoding; 250 ms is the
   4 Hz budget, not a measured speed.
5. **Control and generalization.** Check the [paired RoR2 turns](../examples/ror2/branch_episode.py)
   with identical prompts and matched noise. Swap commands and require each
   output to follow its own branch, then test disjoint episodes and starts.
   Test state persistence, reward attribution and cross-view consistency
   separately before allowing RL.

## Implementation order and references

1. Add a vision registry plus shared feature-loss interface. Upstream has
   DINO-specific loading **and** a DINO-specific consistency loss; replace
   both bindings together without changing the upstream checkout.
2. Build a pair-aware codec and cache adapter beside the existing
   [one-observation interface](../vidyagym/train/wm/image.py). Validate
   dimensions and time alignment before any optimizer step.
3. Adapt the [current MIRA trainer](../examples/ror2/overfit_mira.py) and
   [rollout evaluator](../examples/ror2/evaluate_mira.py) to use a frozen
   codec bundle. Remove TAESD-specific pair packing on this path only.
4. Add the new backend to the shared pipeline after the single-clip checks.
   Keep the existing image and joint backends available as controls.

Source basis: [MIRA paper, especially Table 21](https://arxiv.org/html/2607.05352v1),
[upstream codec settings](https://github.com/mira-wm/mira/blob/b6d49c53af1fab7bcefbc24679ef12d0d70c2b48/configs/model/raev2_codec_tdown.yaml),
[codec implementation](https://github.com/mira-wm/mira/tree/b6d49c53af1fab7bcefbc24679ef12d0d70c2b48/src/mira/codec),
[dynamics and multiplayer](https://github.com/mira-wm/mira/tree/b6d49c53af1fab7bcefbc24679ef12d0d70c2b48/src/mira/world_model)
and the [RAE paper](https://arxiv.org/abs/2510.11690). The latter studies
SigLIP 2 image reconstruction, not this exact NaFlex video pipeline.

Editable diagrams: [modules](figures/mira-modules.svg), [transformer](figures/mira-dynamics.svg),
[clock](figures/mira-clock.svg). To regenerate the PNGs from the repository
root, run `rsvg-convert -w 1440 docs/figures/mira-modules.svg -o docs/figures/mira-modules.png`
and repeat for `mira-dynamics` and `mira-clock`.
