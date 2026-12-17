# VidyaGym Training Overview: World Model (SCWM) & Live CUA Policy (VidyaVLA)

Last updated: 2026-12-15

VidyaGym trains **two separate, modular model tracks** on top of the **same verified dataset format (`vg.Dataset`)**:

1. **World Model (`SCWM`)** — predicts how the shared game world evolves (structured state + entities + rewards + termination) and optionally renders synchronized RGB from any player's camera (`vidyagym/train/wm/`).
2. **Real-Time CUA / Gameplay Policy (`VidyaVLA`)** — maps live pixels + task prompt directly to real-time keyboard/mouse controls using a frozen `SmolVLM2-256M` backbone and small trainable action heads (`vidyagym/train/vla/`).

Both tracks have passed their **first Risk of Rain 2 (RoR2) memorization / closed-loop mechanics milestones**. Neither has been trained on a large, diverse multi-episode dataset yet — scaling collection via `$vidyagym-collect` + verified timescale speedup is the shared next bottleneck for real generalization.

```text
                    Verified Game Environment ($vidyagym)
                                     │
                 Multi-teacher + intervention collection
                     ($vidyagym-collect, timescale Sx)
                                     │
                                     ▼
                         vg.Dataset (v2 episodes)
                RGB video + actions + state + rewards + dt
                        ┌────────────┴────────────┐
                        ▼                         ▼
         Track 1: World Model (SCWM)     Track 2: CUA Policy (VidyaVLA)
      ┌──────────────────────────────┐  ┌───────────────────────────────┐
      │ 1. SharedStateFlow (29.9M)   │  │ 1. Frozen SmolVLM2-256M       │
      │    actions + state -> Δstate │  │    512x512 RGB + task -> 576d │
      │ 2. StateRenderer (MIRA 40.5M)│  │ 2. Feature centering buffer   │
      │    state + past z -> next z  │  │ 3. ActionHeads (299K params)  │
      │ 3. TAESD Codec (192x96)      │  │    buttons (12) + look (2)    │
      │    z <-> RGB frames          │  │    ~76 ms/step on L4 (8 Hz)   │
      └──────────────────────────────┘  └───────────────────────────────┘
```

---

## Track 1: World Model Approach (`SCWM`)

### Core Architecture (Modular Lego Blocks)

Rather than forcing one monolithic pixel diffusion model to remember off-screen enemies, chests, health, and 10 players' positions, VidyaGym splits the world model into **four independently swappable modules** composed by `StateCentricWorldModel` (`vidyagym/train/wm/scwm.py`):

| Module | Implementation | Role | Swappable Boundary |
|---|---|---|---|
| **1. Shared State Dynamics** | `SharedStateFlow` (`vidyagym/train/wm/shared_flow.py`) | Causal flow-matching transformer (29.9M params in RoR2 pilot). Predicts next structured world state (`state`, `entities`) from multi-agent controls (`disc`, `cont`, `dt`). Permutation-equivariant across agents. | Pure state-in / state-out; runs with **zero cameras** for fast simulation or planning. |
| **2. Outcome Heads** | `TransitionOutcomes` (`vidyagym/train/wm/shared_flow.py`, `reward.py`) | Predicts per-agent rewards (symexp two-hot) and episode termination from `(before, after, hidden)`. Supports `outcome_mode="none"` when labels are absent. | Optional module; never touches pixels. |
| **3. Camera-Conditioned Renderer** | `StateRenderer` (`vidyagym/train/wm/state_renderer.py`) + vendored MIRA `DiffusionTransformer` (`vidyagym/train/wm/backbones/mira/`, Apache-2.0) | Causal latent flow-matching DiT (40.5M params in RoR2 pilot). Queries the shared world state from one camera owner's perspective (`CameraAttention`) and predicts the next latent frame. Read-only: rendering 0, 1, or N views produces **bit-identical** state transitions. | Any `LatentSampler` backbone; conditioning is just `view_conditions(records, owners)`. |
| **4. Visual Codec** | `ImageCodec` (`vidyagym/train/wm/codecs.py`, TAESD by default) | Encodes RGB frames to compact latent grids (`192×96 → 3×6×64 = 18` tokens/frame) and decodes latents back to RGB. Encoder stays frozen; decoder can be fine-tuned per game (`examples/ror2/tune_frame_decoder.py`). | Swappable for DINOv3 / SigLIP + custom decoder without changing the dynamics or renderer trainer. |

### The Training Recipe (Why Each Stage Exists)

Every component is trained with clean boundaries — dynamics first, then renderer, then decoder — never mixing future frames into inference:

1. **Stage A — Shared State Dynamics (`SharedStateFlow`):**
   - Train with flow-matching loss on `(state, entities, reward, termination)`.
   - Follow with short detached self-forcing windows (`self_force=3, steps=4`) so predicted state trajectories stay stable over multi-second rollouts.
2. **Stage B — Base Renderer with Diffusion Forcing (`DiffusionForcing` in `vidyagym/train/wm/renderer_training.py`):**
   - Train `StateRenderer` on precomputed codec latents conditioned on recorded poses/state.
   - Use per-frame random flow times `u` with endpoint mass (`clean_probability=0.15`, `noise_probability=0.20`, uniform `0.65`) and shifted-predecessor jitter (`history_jitter=0.25`).
   - *Why DF alone wasn't enough:* DF only ever shows the model noisy temporal KV caches and real (jittered) predecessors. On RoR2, the DF checkpoint rendered cleanly from **real** previous frames (`0.032` RMSE at frame 8), but amplified its own errors **19×** (`0.605` RMSE) when fed its own **generated** history — and causal DMD (`RendererSelfForcing`) degraded PSNR because using a broken causal parent as teacher cannot fix causal drift.
3. **Stage C — Progressive Rollout Self-Forcing (`RolloutForcingConfig` / `rollout_force` in `vidyagym/train/wm/renderer_training.py`):**
   - Starting from the DF checkpoint, generate the renderer's own autoregressive 10-step Euler rollouts over progressively longer horizons: **`H = 4 → 8 → 16 → 32`** frames.
   - Supervise every frame against the real target latent using the **exact `u=1` inference KV cache** (`StateRenderer.past_prefix`) and generated shifted predecessor, plus a `0.25` clean-history anchor.
   - Gradients flow through both the current-frame denoising pass **and** the `u=1` KV cache computation, teaching the renderer to write drift-resistant keys/values and snap back from its own errors.
4. **Stage D — Decoder Fine-Tuning (`examples/ror2/tune_frame_decoder.py`):**
   - Keep the TAESD encoder frozen so cached latents never drift; fine-tune only the TAESD decoder on game frames (~38 dB codec ceiling on RoR2).

### Verified World Model Results (RoR2 Paired ±72° Steering Fixture)

Fixture: two 5-second (40-frame @ 8 Hz) RoR2 recordings starting from the exact same initial pose and 8-frame prompt, then branching left (−72°) vs. right (+72°) for 32 predicted frames. Evaluated across 3 matched noise seeds `(0, 1, 2)` at 10 Euler steps with identical frozen state predictions (memorization check, **not** held-out generalization):

| Stage | Run Directory | Recorded-Pose PSNR (L / R) | Autonomous PSNR (Mean, L / R) | Collapsed Seeds | Gate (≥30 dB both turns, 70–130% edges) |
|---|---|---|---|---|---|
| 1. Baseline DF | `runs/ror2/scwm_steering_1214` | 28.04 / 23.71 dB | 25.72 dB | Multiple blurry | Fail |
| 2. Causal DMD SF (4-step) | `runs/ror2/scwm_steering_1214` | — | 24.62 dB *(regressed)* | Blurry | Fail |
| 3. Tuned DF (+5,200 steps) | `runs/ror2/scwm_df_1214` | **26.76** / 36.27 dB | 31.16 dB (R seed 1: **23.70 dB**) | 1 collapsed + L drift | Fail (L < 30 dB) |
| **4. Progressive Rollout Forcing (`4→8→16→32`, 300 steps)** | **`runs/ror2/scwm_rf_1214`** | **31.47 / 32.18 dB** (+4.71 dB on L) | **31.69 dB** (`30.81–32.19` across all 6) | **0 / 6** | **PASS** (edges 78.5% / 80.3%, 6/6 matches) |

- **State dynamics alone (`SharedStateFlow`):** 6/6 correct final turn signs, **1.50°** mean final yaw error (still drifts −14° to −22° on zero-yaw ablation because the 2-branch fixture contains no straight trajectories).
- **Videos:** `runs/ror2/scwm_rf_1214/{negative_renderer,positive_renderer,negative,positive,after_seed0}.mp4`.

### Reproducible Commands (World Model)

```sh
# Offline unit & parity tests (no GPU)
.venv/bin/pytest -q tests/train/test_scwm.py tests/train/test_scwm_fork.py tests/train/test_pose_renderer.py

# Modal A100 training: DF continuation -> Progressive Rollout Forcing -> local eval
root=runs/ror2/mira_taesd_1214
export MODAL_IMAGE_BUILDER_VERSION=2025.06

.venv/bin/python -m examples.ror2.scwm_fork_modal --stage rollout-forcing \
    --parent runs/ror2/scwm_df_1214 --cache "$root/fork.pt" --out runs/ror2/scwm_rf_new

.venv/bin/python -m examples.ror2.evaluate_scwm_fork runs/ror2/scwm_rf_new \
    --decoder "$root/modal_a100/fork/decoder/decoder.pt" --device mps
```

---

## Track 2: Real-Time CUA / Gameplay Policy (`VidyaVLA`)

### Why This Design (vs. Lumine 2, Dexter-1, NitroGen)

Before coding, we analyzed released PC/game CUA policies in [`docs/LUMINE2_POLICY_ANALYSIS.md`](LUMINE2_POLICY_ANALYSIS.md):

- **Lumine 2 (Qwen3.5-9B):** strong zero-shot general PC/game baseline (unifies gameplay + GUI with relative mouse + text prompt), but heavy to fine-tune/RL from scratch for our first pilot.
- **Dexter-1:** specialized cursor/GUI dragging model; lacks WASD/gameplay control loop without major retraining.
- **NitroGen:** gamepad-only action chunks with no language/goal conditioning.
- **Chosen Pilot — `VidyaVLA` (`SmolVLM2-256M` frozen + modular `ActionHeads`):** ungated Apache-2.0 256M VLM small enough to hit real-time 8 Hz locally on a single L4 GPU, keeps general visual/language weights 100% intact when heads are detached, and decouples binary buttons from continuous camera deltas.

### Core Architecture (`vidyagym/train/vla/`)

| Component | Module | Responsibility |
|---|---|---|
| **Data & Alignment** | `data.py` | Reads `vg.Dataset` episodes cleanly, validates monotonic `t_s`, valid masks, and exact decision alignment (`obs[t]` → `action[t]`, no future shift, no privileged state leakage). |
| **Frozen Backbone** | `smolvlm.py`, `cache.py` | Pinned `SmolVLM2-256M-Video-Instruct` (`9cda5c16...`). Letterboxes 16:9 RGB into 512×512 (no tiling), runs with a constant task prompt (`use_cache=False`, never `generate()`), extracts the final prompt token's 576-d `last_hidden_state`. Versioned feature cache for fast head iteration. |
| **Causal History** | `history.py` | Stacks the last `K` frozen feature vectors (`K=1` or `K=4`) identically in offline windows and live streaming ring buffer. |
| **Action Heads** | `heads.py`, `actions.py` | Two independent MLPs (`LayerNorm → Linear(K·576, 256) → GELU → Linear(256, out)`): **`buttons`** (12 RoR2 held keys, `BCEWithLogits`) and **`look`** (signed yaw/pitch degrees normalized by `[14.0, 8.25]`, `SmoothL1`). Only **299,022 trainable params** at `K=1`. |
| **Feature Centering** | `heads.py`, `fit.py` | Subtracts one fixed training-mean 576-d vector (saved buffer, not learned) before LayerNorm. Critical because consecutive frozen SmolVLM2 frame vectors have mean cosine similarity **0.9977**. |
| **Live Wrapper** | `policy.py` | `reset()` / `act(obs)` runtime wrapper sharing the exact encoder, history buffer, heads, and `ActionSpec.decode()` to full `STANDARD_ACTION_SPACE` dicts. |

### Verified CUA / VLA Results (`runs/ror2/vla_ep9_l4`)

Evaluated on one Modal L4 run ([`ap-nNpjhFEQPU20uMXVB2FVpI`](https://modal.com/apps/jesterlabs/main/ap-nNpjhFEQPU20uMXVB2FVpI)) using RoR2 G2 train Episode 9 (184 decisions at 8 Hz, 18 distinct button combinations, 46 button changes):

| Experiment | Trainable Params | Updates (Time) | Exact Button Match | Button Changes | Yaw / Pitch MAE | Gate Status |
|---|---|---|---|---|---|---|
| `tail` (`[120, 184)`, raw features) | 299K | 2,800 | 64 / 64 (100%) | 21 / 21 | 0.245° / 0.199° | Pass |
| `full` (`[0, 184)`, raw features) | 299K | 3,000 | 183 / 184 | 45 / 46 | 1.206° / 0.692° | Missed look gate |
| **`full_centered` (`K=1`, centered)** | **299K** | **350 (0.92 s)** | **184 / 184 (100%)** | **46 / 46** | **0.196° / 0.096°** | **PASS** (0 false presses on unused keys) |
| `full4_centered` (`K=4`, centered) | 1.18M | 1,750 (4.56 s) | 184 / 184 (100%) | 46 / 46 | 0.250° / 0.139° | Pass |
| Negative controls (shuffled / constant) | 299K | — | 54 / 184 & 24 / 184 | — | — | Confirmed no leakage |

- **Fresh-process live-style RGB replay (`runs/ror2/vla_ep9_l4/full_centered/replay.mp4`):** bypassed the feature cache and decoded raw frames sequentially through `reset/act`. Matched **184/184** cached button combos (≤0.00038° look diff) at **76.2 ms p50 / 78.9 ms p95 / 81.5 ms p99** on L4 (6.4 ms preprocess + 68.5 ms backbone + 1.4 ms heads) — **0 / 184 frames exceeded the 125 ms 8 Hz budget**.
- **Out-of-fit sanity check:** `tail_centered_cpu` (trained on `[120, 184)`) evaluated on `[0, 120)` got only **30/120** exact vs. **94/120** for repeat-last. Like the 2-branch WM fixture, this confirms the architecture can memorize and run at 8 Hz, **not** that it can play live yet.

### Reproducible Commands (CUA / VidyaVLA)

```sh
# Offline unit & parity tests (no model download or GPU)
.venv/bin/pytest -q tests/train/test_vla.py

# Full Modal L4 pilot (extract -> fit -> fresh-process RGB replay)
MODAL_IMAGE_BUILDER_VERSION=2025.06 .venv/bin/python -m examples.ror2.vla_modal \
    --out runs/ror2/vla_ep9_l4
```

---

## Status Summary & Shared Path to Real Learning

| Capability | World Model (`SCWM`) | CUA Policy (`VidyaVLA`) |
|---|---|---|
| Architecture & modular boundaries implemented | Yes (`vidyagym/train/wm/`) | Yes (`vidyagym/train/vla/`) |
| Unit / parity / anti-leakage tests passing | Yes (21 tests) | Yes (`tests/train/test_vla.py`) |
| Single-clip / paired memorization gate passed | Yes (`runs/ror2/scwm_rf_1214`, 31.7 dB, 0 collapses) | Yes (`runs/ror2/vla_ep9_l4`, 184/184 exact, 76 ms @ 8 Hz) |
| **Held-out multi-episode generalization** | **Not yet — blocked on rich dataset** | **Not yet — blocked on rich dataset** |
| **Full state/entities/rewards or closed-loop play** | **Next once dataset exists** | **Next once dataset exists (BC → DAgger → LoRA / RL)** |

### Shared Next Step: Scaled Diverse Data Collection

Both tracks plug into the exact same v2 `vg.Dataset` contract:

1. **Collect diverse, accelerated trajectories** via `$vidyagym-collect` (`docs/BUILD_AND_COLLECT_PIPELINE.md`, `docs/TIMESCALE_PARITY_AND_MAX_SPEEDUP.md`): mix multiple smooth privileged teachers, noisy teachers, random exploration, and targeted interventions (all keys, turning left/right/straight, combat, chests, teleporter) across separate train/val seeds.
2. **Scale World Model (`SCWM`):** replace the 2-branch `scwm_fork.py` loader with multi-episode `JointWindows`, enable full `state + entities + reward + termination`, and run DF → Progressive Rollout Forcing on held-out episodes (plus optional 4-step speed distillation once 10-step generalization works).
3. **Scale CUA Policy (`VidyaVLA`):** train multi-episode held-out BC on `K=1` centered heads first, evaluate closed-loop on unseen seeds against the scripted teacher, then layer in DAgger (teacher corrections on student states), temporal adapter / LoRA, and finally stochastic policy + critic for PPO (either live at `S×` timescale or inside the trained SCWM).

---

## Deep-Dive Documentation Index

- **World Model (SCWM) design, math & experiments:** [`docs/SCWM_WORLD_MODEL_DESIGN.md`](SCWM_WORLD_MODEL_DESIGN.md)
- **CUA / VidyaVLA implementation & pilot results:** [`docs/VIDYAVLA_IMPLEMENTATION.md`](VIDYAVLA_IMPLEMENTATION.md)
- **CUA policy landscape (Lumine 2 vs. Dexter-1 vs. NitroGen):** [`docs/LUMINE2_POLICY_ANALYSIS.md`](LUMINE2_POLICY_ANALYSIS.md)
- **Build & collection pipeline (`$vidyagym` + `$vidyagym-collect`):** [`docs/BUILD_AND_COLLECT_PIPELINE.md`](BUILD_AND_COLLECT_PIPELINE.md)
- **Timescale parity & capture speedup:** [`docs/TIMESCALE_PARITY_AND_MAX_SPEEDUP.md`](TIMESCALE_PARITY_AND_MAX_SPEEDUP.md)
- **Dataset v2 API & schema:** [`docs/DATASET_IMPLEMENTATION.md`](DATASET_IMPLEMENTATION.md)
