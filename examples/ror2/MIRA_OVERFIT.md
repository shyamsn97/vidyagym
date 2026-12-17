# RoR2: can a small MIRA memorize one clip?

This is a test of the single-player **base model**. It uses
[MIRA b6d49c53](https://github.com/mira-wm/mira/tree/b6d49c53af1fab7bcefbc24679ef12d0d70c2b48)
from [vendored source](../../vidyagym/train/wm/backbones/mira), with randomly initialized dynamics weights. No downloaded world
model, pose renderer, reward head, self-forcing, or multiplayer wrapper.

For the new **state-conditioned** steering run with distribution-matching
self-forcing, use the [SCWM fork experiment](../../docs/SCWM_WORLD_MODEL_DESIGN.md#paired-steering-overfit).

## Train on Modal: MIRA and a separately tuned TAESD decoder

Use the bundled Apache-2.0 code, local data and TAESD
checkpoint described below, and a configured Modal profile. Use fresh paths:

```sh
root=runs/ror2/mira_taesd_new
for source in ep0 fork; do
  .venv/bin/python -m examples.ror2.mira_clips --source "$source" --out "$root/$source.pt"
done
MODAL_IMAGE_BUILDER_VERSION=2025.06 .venv/bin/python -m examples.ror2.mira_modal \
    --cache-dir "$root" --out "$root/modal"
```

The first commands encode on CPU without gradients. The last command starts
one ephemeral A100 function (600 s limit). Each experiment trains independently:
1,200 decoder steps or 45 s, then 4,000 dynamics steps or 190 s, whichever
comes first. Check `fit.json` for the actual counts. Pass `--source ep0` or
`--source fork` to run just one. The upload includes the selected **training
RGB**, tokens, commands, TAESD weights and code, not the full game dataset.
The client saves each live checkpoint and evaluation artifact as it arrives.

### Component boundaries

- `mira_clips.cache_clips` accepts a frozen per-frame encoder with `variant`,
  `grid_hw`, `latent_channels` and `encode`. The cache is unnormalized
  `[batch, frames, grid_h * grid_w, channels]`. Changing the encoder or weights
  requires a distinct revision, new caches and compatible dynamics and decoder.
- `tune_frame_decoder.fit_decoder` takes a trainable frame module with the
  matching variant and grid. Input is cached tokens; output is RGB in `[0,1]`,
  `[batch, frames, 3, height, width]`. The default `ImageDecoder` copies only
  the pretrained TAESD decoder and updates all its weights with pixel MSE.
  No sampled MIRA predictions or actions enter this loss.
- `overfit_mira` only needs tokens and commands for dynamics. It infers
  channels and spatial stride, pairs frames and normalizes inside MIRA.
  The upstream flow loss independently noises each pair and also provides
  a shifted clean previous pair (`use_clean_past`). No decoder gradient
  enters the backbone. The 8 Hz timing, frame pairing and RoR2 control
  schema are still specific to this pilot.
- `evaluate_mira` uses only the first eight real frames as input. Both the
  original and tuned decoder receive the **same** predicted tokens.
  `full` keeps the generated history; `stream` keeps four latent pairs.
  `decoder_comparison.mp4` isolates rendering. `comparison.mp4` shows the
  control comparison. Scores exclude the prompt and use three noise seeds.

To swap back to the stock decoder on a saved fit without training, omit
`--decoder` from this command. Choose a new output path each time:

```sh
fit="$root/modal/fork"
.venv/bin/python -m examples.ror2.evaluate_mira \
    "$fit/dynamics" --cache "$root/fork.pt" --decoder "$fit/decoder/decoder.pt" \
    --full-history --out "$fit/recheck"
```

`ep0` compares recorded controls with idle. `fork` fits both real continuations
from `train_fork_1212/live11/pair.npz`. Frames 33–40 of the negative turn
are the common prompt. Transitions 40–47 command −9° or +9° per tick; the
remaining controls agree. Action dropout is off for this diagnostic. A turn
passes if its prediction matches its own recording more closely than the
opposite recording at identical noise. This is a memorization check, not a
held-out test, a measurement of yaw accuracy or a live control benchmark.

## Run locally

Use a VidyaGym training environment with PyTorch 2.8, einops, pydantic 2,
Pillow and ffmpeg. No separate MIRA checkout or `PYTHONPATH` is needed.
Game data and weights are not bundled. The default inputs are the G2 dataset at
`examples/ror2/train_drift_1212/dataset_g2/dataset_g2` and the frozen TAESD
weights in `examples/ror2/train_joint_1213/rgb/checkpoint`. Override both scripts
with `--data` and `--codec-checkpoint` if needed.

```sh
export PYTHONDONTWRITEBYTECODE=1
run=runs/ror2/mira_ep0_new
.venv/bin/python -m pytest -q tests/train/test_overfit_mira.py
.venv/bin/python -m examples.ror2.overfit_mira --device mps --out "$run" --steps 1617 --seconds 900
.venv/bin/python -m examples.ror2.evaluate_mira "$run" --device mps
.venv/bin/python -m examples.ror2.evaluate_mira "$run" --device mps --full-history

# Second stage: reuse live weights, restart the optimizer and EMA, decay LR.
fit="${run}_refine"
.venv/bin/python -m examples.ror2.overfit_mira --device mps --out "$fit" \
    --warm-start "$run" --lr 0.00006 --cosine --steps 2200 --seconds 900
.venv/bin/python -m examples.ror2.evaluate_mira "$fit" --device mps
.venv/bin/python -m examples.ror2.evaluate_mira "$fit" --device mps --full-history --refreshed
```

Use a fresh output directory. The trainer stops at the first limit; to reproduce
a step count from `fit.json`, set `--steps` to its final step and increase the
time limit. Use `--device cpu` for CPU. `--weights ema` evaluates the separately
saved moving average instead of the final update.

## What changed from MIRA

- Training uses G2 train episode 0, one player, frames 0–39 including reset,
  at 8 Hz and 192×96. The local image codec replaces the DINOv3 representation
  autoencoder. Concatenate adjacent frames' 3×6×64 features along channels,
  yielding 20×3×6×128 per clip. Pairing is reversible; TAESD compression is not.
  Normalization uses a single mean and standard deviation fitted on the training clip.
- `CachedMira` wires up the upstream diffusion transformer and action encoder
  without loading the upstream codec. Width 512, eight layers, eight query heads,
  two KV heads, temporal attention every fourth layer and at the end. Actions
  are 12 buttons and commanded yaw/pitch in degrees in the two mouse channels.
  For frame pair `(2i, 2i+1)`, use transitions `(2i-1, 2i)`; the first pair uses
  the learned initial token. This is offline control replay, not a live latency test.
- Fit two independently noised copies of the same clip each step using upstream
  `diffusion_loss` (flow matching with clean prior latents). The local loop uses
  AdamW at 1e-4, betas (0.9, 0.99), weight decay 0.1, gradient clipping at 1,
  up to 40 warmup steps, then constant LR, and upstream EMA at 0.9999.

## Read the result

Only frames 0–7 go into the rollout. From there, generate 16 pairs using
`denoise_streaming` with 10 linear integration steps per pair. Streaming keeps
the most recent four pairs in the cache. `--full-history` recomputes the cache
from the prompt and **generated** pairs; neither mode refreshes from the game.
The idle branch zeroes actions starting at transition 7, with matching noise.
`--refreshed` separately scores seed 0 with real history restored before
each prediction of two frames. This measures short-term error and never
contributes to either video.

Each evaluation directory has `comparison.mp4`, `generated.mp4`, `preview.png`
(seed 0), and `metrics.json` (seeds 0, 1, 2). PSNR in dB is computed on uncompressed
frames 8–39 only, higher is better. Look for a replay close to the codec
reconstruction and better than repeating frame 7. If zeroing inputs also
replays the clip, the model can ignore controls. Even a large gap cannot prove
steering from a single trajectory: that needs different recorded continuations
from the same start.

## Local result (MPS, 40,406,912 trainable parameters)

After 1,617 steps in `runs/ror2/mira_ep0_1214`, full-history replay scored
22.58 dB and lost the background near the end. Another 2,200 updates with
cosine decay in `runs/ror2/mira_ep0_refine_1214` brought full-history replay
to 24.66 dB, versus 24.62 dB for TAESD reconstruction and 17.12 dB for
holding the last prompt frame. These are means over three seeds for replay,
not held-out scores. Videos use seed 0.

The model memorized the clip, not the controls: switching them off still
scored 24.63 dB. Keeping only the rolling four-pair cache reduced replay to
21.59 dB overall and 18.60 dB in the final second. Inspect
`live_full_10/comparison.mp4` and `live_stream_10/comparison.mp4` in the
refined run. A useful next test is to train on matched starts with different
turns, then swap commands under identical prompts and noise.

## Exact one-clip RGB test

Keep the refined MIRA checkpoint and TAESD **encoder** frozen. Replace only
the decoder, with a shared network trained on the 40 frames of episode 0.
This is deliberately an overfit test. It measures whether those predictions
contain enough information to recover these specific training images, not
whether the dynamics predict exact latents or can control a new trajectory.

```sh
# Use the environment and $fit from above, or the existing refined run:
fit=runs/ror2/mira_ep0_refine_1214
dec=runs/ror2/mira_ep0_binary_new
.venv/bin/python -m examples.ror2.fit_mira_decoder --device mps --out "$dec" --harden 3500
.venv/bin/python -m examples.ror2.replay_mira_clip "$fit" "$dec" --device mps \
    --out "$dec/full" --seeds 0 1 2 47 91 137
.venv/bin/python -m examples.ror2.replay_mira_clip "$fit" "$dec" --device mps \
    --out "$dec/stream" --stream
```

Each 32×32 tile is predicted from its local 3×3 neighborhood of latent
tokens in a single frame. There are 720 training tiles. The 4,793,344-parameter
decoder has no time index, frame ID, action input, or stored target images
at inference. It has ample capacity to memorize this sequence in its weights.
First fit pixels with small random perturbations of the real encoded latents.
Optionally stabilize the signs of the 1,024 learned features under stronger
noise, then solve the final RGB linear layer by least squares. No generated
latents or rollout seeds are used to fit it. Omit `--harden` for the continuous
decoder baseline.

Results under `runs/ror2/mira_ep0_binary_1214`: with full history, all 32
generated frames matched the original 192×96 RGB bytes for all six seeds.
The original decoder on those same predicted latents yielded about 24.66 dB;
the continuous one-clip decoder yielded 47.01 dB on seeds 0–2. The predicted
latents still had RMSE 0.031–0.040, and the short rolling cache produced only
16, 16, and 15 exact frames. The result is specific to the full-history
replay and the fitted decoder.

Use `metrics.json` (`max_error_8bit`, `nonmatching_pixels`, `exact_frames`)
and `generated_strip.png` for exact comparisons. The strip is the first
seed's 32 generated frames stacked vertically without compression loss.
MP4s are for viewing only. PSNR is capped at 120 dB and computed before
rounding; exactness is assessed separately on rounded RGB bytes.
