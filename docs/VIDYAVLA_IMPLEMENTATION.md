# VidyaVLA: frozen SmolVLM2, trainable action heads

Implemented pilot · first target: `ror2/stage` · 2026-12-14

**First experiment: can two small heads memorize 64 recorded RoR2 decisions
from pixels alone?** Cache one frozen SmolVLM2 feature per frame, fit the heads,
then reload them and predict from the original RGB in chronological order.
Repeat on the whole episode. A pass proves the feature-to-action path can fit
the recording. It does **not** prove the policy can play, follow instructions,
or generalize to another spawn.

Only `ActionHeads.buttons` and `ActionHeads.look` may change. Keep the vision tower, multimodal
connector, token embeddings, language transformer and original language output
head intact and frozen. No LoRA, learned prompts, trainable temporal backbone,
value head, external demonstration data, simulator or RL in this milestone.
The original model must remain usable for language tasks with the heads detached.

## Result: passes memorization, not ready for play

[One Modal L4 run](https://modal.com/apps/jesterlabs/main/ap-nNpjhFEQPU20uMXVB2FVpI)
used only G2 episode 9. The 184 frozen FP32 vectors took 8.57 s to extract
in batches of eight, excluding model load and weight hashing. All were
distinct, but consecutive vectors had mean cosine similarity **0.9977**.
The base weight digest matched before and after extraction and at replay.

**Subtracting the training mean made a big difference on this clip.**
The reference head saw the raw vector. The `_centered` variant subtracts
one fixed 576-vector, averaged over the selected training decisions, before
the same LayerNorm. It is a saved buffer, not a learned parameter. No
statistics are computed from replay or unseen frames. Each fit starts from
scratch; times below are optimization plus periodic scoring, not feature extraction.

- Eight distinct button combinations: the reference got all eight but missed
  the camera gate after 500 updates (1.57°/0.27° MAE). Centered passed at 150.
- Tail 64: the reference passed at 2,800 updates, 64/64 exact and 21/21
  changes, 0.245°/0.199° yaw/pitch MAE.
- Full 184, one frame: the reference reached 183/184 and 45/46 changes,
  but still had 1.206°/0.692° MAE at 3,000 updates. **`full_centered`**
  passed at **350 updates (0.92 s)**, 184/184 and 46/46. Shuffled features
  scored 54/184; a constant vector scored 24/184. No false presses on the
  three unsupported controls. Only 299,022 trainable parameters.
- Full 184, four frames: the reference got all buttons but missed camera
  thresholds at 3,000 updates. Centered passed at 1,750 updates (4.56 s),
  184/184 and 46/46, 0.24998°/0.139° MAE with 1,183,758 parameters.
  Prefer one frame for the next baseline. These are first passing checkpoints
  on one seed, not a comparison of generalization or best attainable accuracy.

**Fresh-process replay** of `full_centered` from the recorded frames, with
no feature cache, matched all 184 cached button combinations and differed
by at most 0.00038° from cached look. Against the recording: 184/184 exact,
46/46 changes, MAE 0.196°/0.096°, p95 0.545°/0.231°. After ten warmups,
batch-one p50/p95/p99 was **76.2/78.9/81.5 ms**; median preprocessing,
backbone and head/decode times were 6.4, 68.5 and 1.4 ms. Zero of 184
exceeded 125 ms. This excludes video decoding, capture, rendering, action
transport and game response. It fits the offline 8 Hz inference budget on
an L4, not 20 Hz, and is not a Mac benchmark or a live gameplay test.

**Out-of-fit sanity check:** applying `tail` to `[0,120)` on CPU gave just
38/120 exact and 6/25 changes (5.88°/2.01° MAE). A separate centered CPU
tail fit passed 64/64 at 300 updates, yet got only **30/120**, 5/25 changes
and 6.14°/2.10° on that prefix. Repeat-last got 94/120, 0/25 changes and
2.76°/1.00°. This is a different interval of the same recording, not an
independent validation set. Both tail fits memorized their examples; neither
beat repeat-last overall outside them. Collect more verified runs before
judging backbone quality, adding LoRA or launching RL.

## 1. Start with a real, nontrivial clip

Use the local G2 recording also used by [the pose experiments](../examples/ror2/train_pose.py):

```text
examples/ror2/train_drift_1212/dataset_g2/dataset_g2
```

This is a local dataset, not a required part of a checkout. Accept `--data`;
fail with a useful error if absent. Never silently switch to a rendered
comparison video, a world-model latent cache, G1, or another episode.

The following are **data checks**, not learned model results:

- G2 has 16 v2 episodes, 12 train and 4 validation. It requests 8 Hz with
  `action_repeat=1`. The older `wm_g2_out/dataset_g1` is a different recording
  with repeat 4. Do not mix them.
- Train episode **9**, seed **110**, is tagged `teacher`. Decoding produced
  185 distinct RGB observations at 640×360, 184 valid requests, no `done`,
  and 8.003 measured steps/s. It is a partial trajectory, not a successful
  stage clear. The first stored timestamp is already ~2.04 s; index zero is
  the first **stored** observation, not necessarily game reset.
- Start with **`[120,184)`**: 64 requests, ~8 seconds, 14 distinct button
  combinations, 21 internal combination changes, both camera directions
  and both mouse buttons. The first 32 requests have only three combinations.
  For the second fit, start fresh on **`[0,184)`** (18 combinations, 46 changes).
- Episode 9 never presses `shift`, `e` or `q`. In particular, it cannot teach
  teleporter interaction. Report unsupported positives explicitly. Do not
  claim success on a button because predicting “up” was always correct.

### Do not trust the mix labels blindly

In this snapshot episode 0 says `idle` but holds `w` on 160/184 steps;
episode 1 says `teacher` but uses all 34 discrete channels, including
`cursor_mode` on 40 steps. Episode 9 uses only the expected controls and
its camera ranges match the teacher. That makes it suitable for the fit
test, **not** independently verified provenance.

There is a concrete metadata hazard: [collect](../vidyagym/data/collect.py)
sets the next `policy_tag` and `split` before calling `reset()`. On a
nonterminal length cap, [RecordVideo.reset](../vidyagym/data/recorder.py)
finishes the previous recording using the wrapper's current fields. The
episode can inherit the next tag or split. Do not assume every row is shifted,
rewrite the dataset, or infer a ground-truth policy from key frequencies.
Before scaling, check original run manifests or recollect teacher-only
trajectories with separate train/validation roots and disjoint seeds. Cover
the capped-episode case with a separate recorder regression test.

## 2. Small components with explicit boundaries

The [RoR2 example](../examples/ror2/overfit_vla.py) constructs the
[components](../vidyagym/train/vla/). Use plain callables,
small typed records and `nn.Module`s. No global registry, model-specific
trainer subclasses or changes to the default Gym action space.

```text
vidyagym/train/vla/
  data.py         EpisodeData → ordered RGB requests, validity and named targets
  smolvlm.py      frozen RGB + fixed task → one feature vector per observation
  cache.py        versioned feature storage; no labels in the encoder interface
  history.py      causal stack of vectors; offline windows and live ring buffer
  heads.py        ActionHeads with independent buttons and look modules
  actions.py      ActionSpec, select by name, normalize, restore full Gym action
  metrics.py      baselines, per-control metrics and fit gates
  fit.py          head-only optimization and checkpoint I/O
  policy.py       reset/act wrapper; same encoder, history, heads and decoder
examples/ror2/
  overfit_vla.py  RoR2 spec, run configuration, audit/cache/fit/replay commands
  vla_modal.py    bounded L4 job, selected episode upload and artifact return
tests/train/
  test_vla.py     synthetic episodes and fake encoder; no network or game
```

**Dependency rule:** only `smolvlm.py` imports Transformers, only the example
knows RoR2 names/paths, and only the runtime wrapper touches the live env.
`fit.py` takes tensors and heads; it must work with the base model unloaded.
Use lazy optional dependencies (PyTorch, Transformers with SmolVLM support,
Pillow, safetensors; ffmpeg/ffprobe for existing videos). Importing VidyaGym
or running ordinary BC must not load a VLM or download weights.

**Interfaces** (`B` batch, `D` feature width, `K` history, `J` buttons):

```text
encode(rgb: uint8[B,H,W,3])            → float32[B,D]     task fixed at init
windows(features[start:stop], K)       → float32[B,K,D]   oldest first
button_head(history)                   → logits[B,J]
look_head(history)                     → normalized_deltas[B,2]
targets(episode, names, indices)       → held[B,J], degrees[B,2]
heads.predict(history)                 → held[B,J], degrees[B,2]
spec.decode(held, degrees, space, noop) → agent action dict
```

`D` comes from the encoder, `J` and units from the spec. Swapping SmolVLM2
for a SigLIP feature extractor should require another `encode` implementation
and a new cache/fit, not a different trainer. A future pointer head consumes
spatial tokens via a separate contract; don't pretend a pooled vector is a
cursor heatmap. Implement only the two heads this task uses.

## 3. Build the supervised pairs correctly

Use [VidyaDataset](../vidyagym/data/dataset.py) rather than parsing file names.
Resolve by stored episode ID, not the position in a filtered split:

```python
from vidyagym.data import VidyaDataset

ds = VidyaDataset("examples/ror2/train_drift_1212/dataset_g2/dataset_g2", split="train")
ep = ds.read_episode(ds.episode_index_by_id(9), load_video=True)
assert ep.schema_version == 2 and ep.agent_ids == ["agent_0"]
assert ep.pixels.shape == (185, 1, 360, 640, 3)
assert ep.n_obs == ep.n_transitions + 1 == 185
assert ep.valid.all() and not ep.done.any()
```

In the implementation, validate and raise explicit errors, including on a
short video, missing/duplicate names, non-finite controls, nonmonotonic
`t_s`, wrong environment, repeat, split or view. Print the selected IDs,
policy tags, support per control, min/max angles and measured intervals.
Validate this pilot strictly; for future datasets, split at invalid spans and
resets **before** constructing any windows.

- At index `t`, input = `ep.pixels[t, 0]`, label = `ep.disc_action[t, 0]`
  and `ep.cont_action[t, 0]` projected by name. Store the interval as
  `[start, stop)`. Observation `T` has no target. Never shift labels to
  `t+1` to account for visible motion.
- The [recorder](../vidyagym/data/recorder.py) pairs a request with the
  observation used to choose it. In [period mode](../vidyagym/gym/env.py)
  the returned transition reflects an earlier applied input. Keep decision
  alignment for BC. Log application acknowledgements separately for future
  RL; don't infer them from `t_s` or credit an unexecuted terminal request.
- No game state, privileged route, teacher internals, previous teacher
  controls, reward, frame number, timestamp, episode ID or seed enters the
  actor. Time is for auditing only. Do not use the state-enabled default
  [VidyaPolicy](../vidyagym/train/policy.py) or the next-frame indexing of
  the world-model examples for this experiment.

### RoR2 action spec

Follow [the existing button order](../examples/ror2/train_pose.py) and
[canonical input semantics](../vidyagym/gym/input_space.py):

```text
held: w a s d space shift ctrl r e q mouse_left mouse_right
look: yaw pitch    # signed degrees per request, not radians, rates or mouse counts
```

Resolve against `ds.info["disc_names"]` and `ds.info["cont_names"]`. Keep
all 12 binary targets even if a control is constant. Reject unexpected
non-noop inactive channels in the pilot. Normalize look by `[14.0, 8.25]`,
the recorded teacher's per-step scales at 8 Hz, **not** the full Gym limits.
Use a linear prediction, don't clip labels, and multiply by the same scales
to score raw errors in degrees. These scales must be versioned with the head.

Decode by copying `env.noop_action["agent_0"]` (a property, not a method),
thresholding logits at zero, restoring look units and clipping only to the
runtime space bounds. For offline replay, construct the same neutral template
from the standard space, including `cursor_x=cursor_y=0.5` and `scroll=0`.
Use the correct scalar shapes/dtypes, preserve inactive defaults (including
`cursor_mode=0`) and return the keyed action. Check `env.action_space.contains`.
Use [ActionCodec](../vidyagym/data/codec.py) for round-trip tests. Do not
apply the stock discrete camera bins or repeat/split a request again.

## 4. Frozen feature path

Pin [SmolVLM2-256M-Video-Instruct][base] and its processor to
`9cda5c165b28c68a52e9bb542d2b89f0f6963709` (ungated, Apache-2.0).
Record the resolved model revision and library versions. Start with one
RGB image, not the processor's video sampler. Use a constant text prompt,
for example `Play Risk of Rain 2. Choose the next controls.` No per-frame
subgoal or teacher answer. A single constant prompt cannot test language
understanding.

1. Fit the full 16:9 frame inside 512×512 with deterministic letterboxing,
   centered, RGB padding 128. Disable image splitting/tiling and further
   resizing. Use the checkpoint's rescaling and normalization exactly once.
   Apply the same transform to live RGB. Verify one image, one tile and
   matching image placeholders; the [config][config] implies 64 image
   tokens at 512 with patch size 16 and shuffle factor 4.
2. Use the processor's chat template with image first, task second and a
   fixed assistant prefix. Keep prompt token IDs in the cache manifest.
   Run the frozen base (`SmolVLMForConditionalGeneration.model` with the
   current Transformers API) with `use_cache=False`. Never call `generate()`
   or materialize vocabulary logits. Read `last_hidden_state` at the last
   non-padding prompt token **after** the image, yielding `D=576`. Assert
   this shape against the pinned config. Do not select a padding token.
3. Put the backbone in `eval()`, call `requires_grad_(False)`, and extract
   under `torch.no_grad()`. Keep it outside the heads' `train()` tree.
   Cache ordinary detached CPU FP32 tensors. Start with a stable FP32
   reference; test lower precision separately. No random crops, dropout,
   quantization or feature augmentation in the fit test.
4. Encode each of the 184 decision images once, in bounded batches. Store
   `[184,576]` plus the matching indices (about 414 KiB of features).
   Key by ordered input RGB digest, dataset/episode/view, preprocessing,
   model/processor revision, prompt, extraction point, dtype and library
   versions. Keep a separate digest of labels/schema. Reject mismatched
   or partial caches. Do not cache anything downstream of trainable weights.

Start with `K=1`. For `K=4`, concatenate the last four frozen vectors; no
learned temporal module. Left-pad with the first in-window vector at the
start of a run or after reset. Build windows before shuffling. For the tail
fit, start history at 120, not 117. A streaming implementation encodes only
the new frame and retains the last `K-1` vectors. Test parity with offline
windows, including padding and reset.

## 5. Optimize heads only

Each head independently flattens `[K,D]` and applies non-affine LayerNorm,
`Linear(K*D,256)`, GELU, then `Linear(256,out)`. Outputs are 12 held-state
logits and two continuous deltas respectively. This is **299,022 trainable
parameters at K=1**. No shared trainable projector. Assert that the optimizer
parameter IDs are exactly the union of both heads' parameters, every backbone
gradient stays `None`, and the backbone's state digest is unchanged.

Reference recipe:

- Seed 42, AdamW, LR `1e-3`, zero weight decay, batch 32, clip gradient
  norm at 1. Shuffle decision indices within the selected training clip.
  For each run, initialize fresh heads and optimizer; bound the number
  of updates and log the first passing checkpoint.
- `loss = BCEWithLogits(buttons) + SmoothL1(look, beta=0.1)` with separate
  means and normalized look targets. Log both losses. Start unweighted.
  If rare presses are missed, compare capped positive weights computed
  on train only; never divide by zero on missing positives.
- Score **every** selected decision in order every 50 updates in eval mode.
  Show exact 12-button combination match, per-button positive support,
  precision/recall/F1, false positives on absent buttons, and exact match
  on rows where any button changed from the prior row within this clip.
  Report yaw and pitch MAE and p95 absolute errors separately in degrees.
  Do not select a checkpoint by average per-bit accuracy.

### Baselines and exit criteria

The repeat-last baseline copies the previous **recorded** request, with a
neutral first action at each clip start. It is a diagnostic, not an input
or a deployable teacher. Values below were computed from G2 episode 9:

- Tail 64: repeat-last matches 42/64 combinations (65.6%); yaw/pitch MAE
  2.54°/1.06°. Zero look gives 6.42°/1.64°.
- Full 184: repeat-last matches 137/184 (74.5%); MAE 2.68°/1.02°.
  Zero look gives 4.99°/1.43°.

**Fit and replay gates:**

1. One minibatch of eight varied rows: exact combinations on all eight and
   both MAEs below 0.25° within 500 updates. First verify that each head
   receives finite, nonzero gradients.
2. Tail 64, then all 184: within 3,000 updates per fit require ≥98% exact
   combinations, ≥95% exact on change rows, no false presses on absent
   controls, and **each** axis MAE ≤0.25°, p95 ≤0.75°. Report counts and
   misses even on a pass. Run `K=1` first; compare `K=4` on the same rows.
3. Reload the adapter in a fresh process and replay the recorded RGB through
   `reset/act`, bypassing the cache. Require identical binary decisions,
   look within 0.01° of cached predictions and the same gates. This is
   offline replay, **not** a rollout using predicted actions.
4. On that checkpoint, permute complete feature windows against fixed
   labels and separately substitute one constant feature for every frame.
   Neither should pass. If either does, inspect target leakage or metrics.
   Memorizing distinct frames still does not demonstrate useful perception.

If the tiny fit fails, first inspect the image/target overlay, action units,
feature variance, duplicate features with contradictory labels and gradient
ownership. Compare a wider head or a different **frozen** readout (e.g.
spatial tokens) one change at a time. Do not silently unfreeze SmolVLM2.

## 6. Running the pilot

Run from the repository root with the local G2 data and `ffmpeg`/`ffprobe`
on `PATH`. Use a fresh output directory. The example is separate from the
stable training CLI. The tested environment used Python 3.11, VidyaGym,
Torch 2.8.0, Pillow 12.3.0 and safetensors. For local **encoding and replay**
also install `torchvision==0.23.0 transformers==5.17.0 num2words`. Fitting
from a cache needs no Transformers, network or game. The Modal launcher
requires an authenticated Modal client (tested with 1.7.0).

```sh
MODAL_IMAGE_BUILDER_VERSION=2025.06 python -m examples.ror2.vla_modal \
  --out runs/ror2/vla_ep9_l4
```

This stages the pinned model at image build time, sends only the selected
episode's NPZ, MP4 and metadata as data, and runs offline in one L4 container
with a 600 s function timeout. `pilot` runs `tiny`, `tail`, `full` and `full4`,
retrying each missed gate with `--center` in a separate `_centered` directory.
The launcher then replays the full one-frame fit (centered if retried) in a
second process and returns the artifacts. A completed job does not itself
mean the gates passed: inspect `metrics.json` and `replay.json`.
The measured replay is `runs/ror2/vla_ep9_l4/full_centered/replay.mp4`.

For individual steps on one machine (use `cuda`, `mps` or `cpu`):

```sh
data=examples/ror2/train_drift_1212/dataset_g2/dataset_g2
out=runs/ror2/vla_ep9
python -m examples.ror2.overfit_vla audit --data "$data" --episode 9
python -m examples.ror2.overfit_vla cache --data "$data" --episode 9 --out "$out" --device mps
python -m examples.ror2.overfit_vla fit "$out" --start 120 --stop 184 --history 1 --steps 3000 --run tail
python -m examples.ror2.overfit_vla fit "$out" --start 0 --stop 184 --history 1 --steps 3000 --center --run full_centered
python -m examples.ror2.overfit_vla replay "$out/full_centered" --data "$data" --device mps
python -m pytest -q tests/train/test_vla.py
```

Use the same software stack for strict RGB replay. On this Mac and the
Linux container the same MP4 decoded to different RGB hashes, although the
target hashes matched. Replay rejects this mismatch. The downloaded feature
cache and adapters can still be scored locally. To reproduce the out-of-fit check:

```sh
python -m examples.ror2.overfit_vla fit runs/ror2/vla_ep9_l4 --start 120 --center --run tail_centered_cpu
python - <<'PY'
from pathlib import Path
from examples.ror2.overfit_vla import SPEC
from vidyagym.train.vla.cache import read_cache
from vidyagym.train.vla.fit import predict, restore
from vidyagym.train.vla.history import windows
from vidyagym.train.vla.metrics import baselines, score, summary

root = Path("runs/ror2/vla_ep9_l4")
manifest, x, h, d = read_cache(root, SPEC)
for name in ("tail", "tail_centered_cpu"):
    cfg, heads = restore(root / name, SPEC, "cpu")
    assert cfg["manifest"] == manifest and cfg["start"] == 120
    target = h[:120].numpy(), d[:120].numpy()
    pred = predict(heads, windows(x[:120], cfg["history"]))
    print(name, summary(score(SPEC, target, pred)))
print("repeat", summary(baselines(SPEC, *target)["repeat"]))
PY
```

### Verification checklist

1. **Data and codec first.** Implement audit, named projection and round-trip
   tests. Verify reordered columns, button combinations, signed look, inactive
   defaults, `T+1:T`, invalid spans and the no-future-frame rule using a
   synthetic fixture. Reproduce the recorded baselines before fitting.
2. **Heads without downloads.** Fake encoder, small synthetic overfit, causal
   history and artifact reload tests. Prove feature parity and ensure
   replacing state/rewards/metadata cannot change the model inputs.
3. **Real encoder and fit.** Opt-in local test with the pinned model and G2.
   Support `cpu`, `mps` and `cuda`; the head-only fit can run on CPU after
   feature extraction. Record extraction time separately from optimizer time.
4. **Replay and profile.** Each run saves `adapter.safetensors` (heads only),
   `config.json` (base/cache identity, task, history, ordered controls, scales,
   thresholds and version), `metrics.json` and per-row `predictions.jsonl`.
   Replay adds `replay.json` and an annotated RGB clip comparing predictions with labels. No base weights
   or teacher state in the deployable artifact. Refuse incompatible reloads.

For live feasibility, profile batch one on the target device after warm-up,
with accelerator synchronization, no feature cache and no artificial pauses.
Report p50/p95/p99 for preprocessing, backbone, heads/decoding and total
observation-to-request latency. The first target is native **8 Hz** (125 ms
period); 20 Hz is a later stretch goal. Separately measure capture-to-applied
input age, misses and rendering FPS under co-rendering. Require ≥99% on-time
handoffs at 1× before treating a configuration as real time. Offline MPS
timings on the Mac are not a live game-host result.

## 7. After the fit passes

Collect verified teacher runs through the actual interaction, including
recovery cases. Split by episode, seed and layout **before** making windows.
Measure held-out action errors, then run on paired unseen starts with no
teacher inputs. Score `activate` within 120 s first, `charge` and default
`stage_clear` separately. Compare the scripted teacher under the same
conditions. If the teacher relies on routes invisible in the pixels, study
memory and observability before increasing model size.

Only then consider a learned temporal adapter, per-game LoRA, teacher
corrections on student-visited states (DAgger), and eventually a stochastic
policy plus critic for PPO. The initial deterministic look regressor is not
a PPO action distribution. To test language transfer, use multiple goals
on matched visual states; the pilot's fixed prompt provides no such evidence.

**Evidence behind the design:** [SmolVLA §4, Table 8][smolvla] tested a
frozen 256M backbone with a learned action expert. [XS-VLA][xs] fine-tuned
the same backbone family for continuous robot actions. Neither establishes
that these simpler heads can play RoR2. [Laya Vision's game experiments][laya]
illustrate why frame accuracy and closed-loop play must be scored separately.

[base]: https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct
[config]: https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct/blob/9cda5c165b28c68a52e9bb542d2b89f0f6963709/config.json
[smolvla]: https://arxiv.org/html/2506.01844
[xs]: https://arxiv.org/html/2607.04171v5
[laya]: https://r33drichards.github.io/laya-vision/reference/results/game-training/
