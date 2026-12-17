# VidyaGym Waypoint World Model Design

For the proposed game-specific models, variable state and multiplayer rollout
contract, see [VidyaGym: game-specific world models](WORLD_MODEL_DESIGN.md).
The four-frame timing and LoRA requirements below are specific to Waypoint.

**Single end-to-end spec** for collecting real-game data, training and publishing HuggingFace-compatible Waypoint world models, training RL policies in imagination (`WorldModelEnv`), and deploying those exact policies in the live game (`VidyaEnv`).

Supersedes the split draft notes in [WAYPOINT_WORLD_MODEL_PLAN.md](WAYPOINT_WORLD_MODEL_PLAN.md) and [WAYPOINT_WORLD_MODEL_HANDOFF.md](WAYPOINT_WORLD_MODEL_HANDOFF.md) as the authoritative engineering contract.

---

## 1. End-to-End Goal & Core Invariant

```
Live VidyaEnv (real game)
  │  vidyagym collect (60 FPS video, 15 Hz decisions)
  ▼
VidyaDataset v2 (T+1 obs, T outgoing transitions, real timestamps)
  │  vidyagym wm train (frozen Waypoint-1.5 + LoRA + optional state/reward)
  ▼
HuggingFace Adapter Bundle (~40–60 MB, PreTrainedModel, vidyagym wm push)
  │  WorldModelEnv (1:1 drop-in Gymnasium env)
  ▼
Imagination RL (VidyaPolicy trained in WorldModelEnv)
  │  vidyagym play <game>/<task> --policy policy.pt
  ▼
Live VidyaEnv (exact same policy, zero conversion) ──► optional Dyna loop
```

### The One Invariant

> **1 policy decision = 1 Waypoint latent chunk = 4 RGB frames (`640×360`).**

At Waypoint-1.5's native rate (**60 FPS**, `F = 4`), **1 chunk = 66.7 ms = 15 Hz decisions**. Every layer—data collection, world-model rollout, imagination RL, and live game execution—shares this exact decision cadence and control-unit contract.

---

## 2. Timing & Framerate Contract (Works for Any Game)

Waypoint-1.5 (`Overworld/Waypoint-1.5-1B-360P`) + `taehv1_5` natively consumes 4-frame chunks at 60 FPS (`66.7 ms/chunk`). Different games have different rendering speeds, so timing is solved at **three layers** instead of lying about FPS:

| Layer | How it works |
|---|---|
| **1. Live collection (`vidyagym collect`)** | Policy steps at **15 Hz** (not 60 synchronous bridge RPCs/s). Frames are captured at **60 FPS** via either (a) fast shared-memory capture (`VkLayer_vg_shm`, <2 ms/frame) when the game renders ≥60 FPS, or (b) engine fixed-timestep capture (`Time.captureFramerate = 60` in Unity, `host_framerate 60` in Source 2) when the GPU renders slower than 60 FPS. Every captured frame is exact `1/60 s` of 1× game physics. |
| **2. Live policy execution (`VidyaEnv`)** | Playing the real game only needs **1 observation per decision = 15 Hz** (`66.7 ms/step`), never 60 FPS capture. Even standard window capture fits easily inside 66.7 ms, and the live policy runs at the exact same 15 Hz clock as `WorldModelEnv`. |
| **3. Non-60 FPS offline datasets (e.g. CS-10K at 32 FPS)** | Both `Waypoint15DiT` and `FlowStateDynamics` include a tiny **zero-initialized `dt_chunk` embedding** (`SinusoidalMLP(log(dt_s)) → zero-init Linear`) added to the conditioning vector. At step 0 it outputs exact zero (preserving frozen 60 FPS Waypoint byte-for-byte); during adaptation it conditions on the dataset's exact `dt_s` (e.g. `4/32 = 125 ms`). |

### Hard Timing Rules
1. **Never fake FPS.** Every episode records per-frame `t_s` (wall or sim time) and `tick`. If `measured_fps` deviates from declared `video_fps` by >10% during real-time collection, `collect` flags/fails instead of writing a 25 FPS MP4 stamped as 60 FPS.
2. **Pin clocks in `config.json`.** Every checkpoint stores `video_fps`, `frames_per_latent`, `decision_hz`, `state_hz`, and control delta units (`deg / decision`).
3. **Enforce match on deployment.** `WorldModelEnv` runs at the checkpoint's `decision_hz` with `group = frames_per_latent` (1 step = 1 chunk). `vidyagym play` warns/rejects if the live `VidyaEnv`'s `step_hz` or action space disagrees with the trained policy's metadata.

---

## 3. Dataset Contract (`VidyaDataset` v2)

Owned by `vidyagym/data/` (`recorder.py`, `dataset.py`, `collect.py`, `codec.py`). Game-specific offline importers (e.g. `dust2dream` for CS-10K) export into this exact format.

### Canonical Episode Layout (`schema_version: 2`)
For an episode with `T` transitions, `N` agents, `V` rendered camera views:

- **Observations (length `T + 1`, indices `0..T`, including the final post-`done` observation):**
  - `pixels[v]`: `T + 1` frames per view `v ∈ view_ids` (`uint8`, `H×W×3` MP4)
  - `state`: `float32 [T + 1, N, D_s]` (present only when `has_state=true`)
  - `global_state`: `float32 [T + 1, D_g]` (optional privileged/server state)
  - `t_s`: `float64 [T + 1]` (elapsed seconds per observation)
  - `tick`: `int64 [T + 1]` (game engine tick/frame counter)
- **Outgoing transitions (length `T`, indices `0..T-1`):**
  - `disc_action`: `int64 [T, N, K]`
  - `cont_action`: `float32 [T, N, C]`
  - `reward`: `float32 [T, N]` (present only when `has_reward=true`)
  - `terminated`: `bool [T]` (true game terminal event: death, stage clear, round win)
  - `truncated`: `bool [T]` (time limit / capture cap — never conflated with termination)
  - `valid`: `bool [T]` (false only for padding or missing targets)

**Transition meaning (never ambiguous):**
> Taking `action[t]` at `obs[t]` produces `obs[t + 1]`, `reward[t]`, `terminated[t]`, `truncated[t]`.

### Single Window Indexer
One module (`vidyagym/data/windows.py`) computes every training and evaluation slice for:
- `StateSequenceDataset` (native state ticks)
- `LatentChunkDataset` (4-frame TAEHV chunks)
- `evaluate_state_rollout` and `evaluate_waypoint_rollout`

No model class may shift `[:, 1:]` vs `[:, :-1]` independently. Legacy v1 (`T`-row) datasets are adapted explicitly inside `VidyaDataset.read_episode()` by masking the missing final target—never by silently dropping or double-shifting transitions.

### Splits, Metadata & Cache Invalidation
- Split whole episodes/matches into `train` / `val` **before** windowing. Remove all silent `val → train` fallbacks; an empty split raises an error.
- Fit `state_mean` / `state_std` on `train` only.
- `meta/info.json` always stores `schema_version`, `env_id`, `agent_ids`, `view_ids`, `video_fps`, `decision_hz`, `state_hz`, `frame_hw`, `has_state`, `has_reward`, `disc_heads`, `disc_names`, `cont_dim`, `cont_names`. Never infer real state from a `[0.0]` fallback vector.
- Latent cache keys hash `(episode_idx, source_sha256, codec_id, codec_rev, frame_hw, view_ids)` so stale caches are never reused.

---

## 4. Model Architecture (`WaypointWorldModel`)

Owned by `vidyagym/train/wm/` (`core.py`, `waypoint.py`, `state_wm.py`, `reward.py`, `codecs.py`).

One HuggingFace `PreTrainedModel` (`BaseWorldModel`) built over **frozen `Overworld/Waypoint-1.5-1B-360P`** (Apache-2.0) and **frozen `taehv1_5`** (MIT), with four independently selectable capabilities:

```
                   joint_actions [B, N, F, ...]  +  dt_s
                      │                               │
         ┌────────────▼────────────┐                  │ (camera v's action)
         │ Optional: Stage A       │                  ▼
         │ FlowStateDynamics       │       _GameActionAdapter
         │ (~15M full weights)     │       (VK map + zero-init residual)
         │ • Causal trunk + dt emb │                  │
         │ • Δstate flow head      │                  ▼
         │ • RewardDoneHead (state)│       Frozen Waypoint-1.5 1B DiT
         │ • 4-head uncertainty    │       + LoRA (r=8, attn & cond only;
         └────────────┬────────────┘         dit_mlp frozen)
                      │                    + zero-init dt_chunk emb
           state [B, S, D]                 + optional _ZeroInitStateAdapter
         (none|supplied|predicted)           (every 3rd block, 15% dropout)
                      │                               │
                      └──────────────►◄───────────────┘
                                      │
                                      ▼
                             z_next [B, V, S_z, D_z]
                               │                 │
                               ▼                 ▼
                        Frozen TAEHV-1.5   Optional: RewardDoneHead (video)
                        → RGB frames       (small head on frozen clean
                          [B, V, F, 3,H,W]  latents + actions)
```

### Component Design Decisions

1. **Video Renderer (LoRA + zero-init residuals):**
   - Base 1B DiT stays frozen.
   - LoRA (`r=8`, optional `r=0` for adapter-only ablations) targets `q_proj, k_proj, v_proj, out_proj, fc1_c, fc1_x`; `dit_mlp` stays frozen to preserve 4-step DMD sharpness.
   - `_GameActionAdapter` maps standard keys/mouse into Waypoint's 259-dim control vector plus a zero-init residual for game-specific controls.
   - `_ZeroInitStateAdapter` injects normalized state into every 3rd block with 15% state dropout during training (so step 0 matches frozen Waypoint and CFG guidance `v_null + w*(v_state - v_null)` is well-defined).

2. **State Dynamics (`FlowStateDynamics` — full weights, ~15M):**
   - Trained in Stage A (~1–2 min). Full weights (no LoRA) since there is no pretrained state backbone.
   - Clean causal trunk over `(s_t, joint_actions_t, dt_t)` → `h_t`, predicting `Δs = s_{t+1} - s_t` via `x1`-prediction Rectified Flow + 4-head bootstrap epistemic uncertainty `u(s, a)` for MOPO/COPlanner RL pessimism.
   - All losses (flow MSE, reward CE, done BCE, uncertainty MSE) are masked by `valid_t` so episode-reset crossings and padded rows never corrupt gradients.

3. **Reward & Termination (`RewardDoneHead` — `--reward-head none|state|video`):**
   - Uses `SymexpTwohot` (255 buckets in symlog space) for multi-scale per-agent rewards (`+0.01` shaping to `+10.0` stage clears) + imbalance-weighted BCE for `terminated`.
   - **Rule (`rule`):** If the task's reward is a deterministic function of state, compute it directly from predicted state.
   - **State head (`state`):** Trained jointly on clean `FlowStateDynamics` trunk `h_t` (masked by `valid_t`).
   - **Video head (`video`):** For RGB-only games (`--no-state`), attaches `RewardDoneHead(temporal_chunk=F)` onto pooled clean DiT/latent features + actions with the DiT frozen first, so sparse reward gradients never blur video. Evaluated on **generated** latents, not just real latents.
   - Missing outcome labels return `None` + availability mask—never silent zeros.

4. **One Unified 4-Step Sampler & Prefix Path:**
   - Extract a single `_sample_chunk(...)` used by both `training_step()` and `step()` with the exact schedule `[1.0, 0.9, 0.75, 0.3, 0.0]` and explicit per-step noise tensor `[n_steps, B, C, H_l, W_l]`.
   - `init_memory()` accepts prefix actions and optional prefix state so prefix KV caching matches training identically.
   - Verify streaming causal TAEHV decode (retaining enough latent history) against batched decode across chunk boundaries.

5. **One World, Selectable Cameras (`N` agents, `V` views):**
   - `FlowStateDynamics` steps **once** per interval on all `N` agents' joint actions.
   - `Waypoint15DiT` batches any requested subset `render_agents` (`V = 0, 1, 2, ...`) through shared weights.
   - KV caches, TAEHV decoder history, and camera noise streams are keyed by stable `view_id` inside `WorldMemory`—never by list position or hardcoded camera 0.
   - Rendering `V = 0, 1, 2` views with the same world seed produces identical global state, rewards, and termination.

---

## 5. HuggingFace `PreTrainedModel` & Hub Packaging

`WaypointWorldModel` inherits from `transformers.PreTrainedModel` (`WaypointConfig(PretrainedConfig)`).

### Adapter Bundle Layout (~40–60 MB, excludes 2.5 GB base weights)
```text
checkpoint/
  config.json                 # WaypointConfig (clocks, frame_hw, action schema, active heads/adapters)
  adapter_model.safetensors   # LoRA + action_adapter + dt_adapter + state_adapter + state_dynamics + reward_head + state_mean/std
  vidyagym_meta.json          # pinned base_model@rev, taehv@rev+sha256, dataset schema hash, split/eval summary, code version
  README.md                   # model card (game, video_fps, decision_hz, metrics, Apache-2.0 / MIT notices)
```

### Strict Save / Load / Push Rules
- `WaypointWorldModel.from_adapter(repo_or_path, ...)` resolves **both local paths and HuggingFace Hub `repo_id`s** via `huggingface_hub`.
- `adapter_model.safetensors` is **required**; adapter keys are validated **strictly** (missing or unexpected adapter tensors raise an error instead of silently running random weights).
- `vidyagym wm push <dir> --repo-id <org/name>` validates the bundle before upload and refuses to push raw recordings, latent caches, credentials, or base weights.
- **License boundary:** Pin Apache-2.0 Waypoint weights (`Overworld/Waypoint-1.5-1B-360P@35acd20e649fe79c1c1002df456696408547202d`) and MIT TAEHV-1.5 checksums. Never copy GPL `world_engine` code into VidyaGym.

---

## 6. Imagination RL → Real Game Transfer (`WorldModelEnv` ↔ `VidyaEnv`)

Owned by `vidyagym/train/wm/env.py` and `vidyagym/train/{policy,bc,ppo}.py`.

1. **1:1 Gymnasium parity:**
   - `WorldModelEnv` always uses the same `{agent_id: obs}` / `{agent_id: action}` dict convention as `VidyaEnv` (including for `N = 1`, removing the single-agent unwrap mismatch).
   - `1 env.step() = 1 latent chunk` (`group = F = 4`, i.e. 15 Hz at 60 FPS), matching live `VidyaEnv`'s `step_hz`.
   - Continuous control deltas (e.g. `yaw`, `pitch` degrees per decision) use identical scaling in both environments.
2. **Three imagination modes over the same checkpoint:**
   - `mode="state"`: steps `FlowStateDynamics` only (~200–500 FPS batched RL) for fast state-based PPO/Dyna.
   - `mode="video"`: steps frozen/LoRA Waypoint + `video` reward head for pixel-only RL.
   - `mode="scwm"`: steps `FlowStateDynamics` + state-grounded Waypoint RGB for pixel+state RL.
3. **Anti-exploitation guardrails for imagination RL:**
   - Reset from real held-out prefix clips (`seed_clips`).
   - Short-horizon rollouts (`H = 16–64` chunks) so the policy never trains past the world model's accurate horizon.
   - MOPO epistemic uncertainty penalty `r_eff = r_hat - α * u(s, a)` from the 4-head bootstrap ensemble in `FlowStateDynamics`.
4. **Zero-shot deployment + Dyna loop:**
   - `VidyaPolicy` trained in `WorldModelEnv` saves a standard `policy.pt` (with `decision_hz`, `frame_hw`, and `action_space` metadata) and runs directly on the live game via `vidyagym play <game>/<task> --policy policy.pt`.
   - Real-game rollouts append to `VidyaDataset` (`vidyagym collect --out ...`), enabling iterative Dyna rounds (real failures → retrain WM → retrain policy in imagination).

---

## 7. CLI Contract (`vidyagym/cli/wm.py`)

Keep one thin CLI over shared Python resolution/validation (`resolve_wm_run(...)`):

```bash
# 1. Collect aligned v2 trajectories (real timestamps, honest FPS)
vidyagym collect ror2/stage --out data/ror2_60fps \
  --fps 60 --action-repeat 4 --frame 640x360 --episodes 30 \
  --mix teacher:0.5,noisy_teacher:0.3,random:0.2

# 2. Evaluate frozen pretrained Waypoint + counterfactual action test (no training)
vidyagym wm eval --data data/ror2_60fps --split val --no-state \
  --base-model Overworld/Waypoint-1.5-1B-360P --horizon-seconds 2 \
  --seed 7 --out runs/frozen_eval

# 3. Train video-only LoRA (+ optional video reward head)
vidyagym wm train --data data/ror2_60fps --out runs/ror2_rgb \
  --no-state --lora-r 8 --lora-steps 200 --reward-head none

# 4. Train full grounded world model (state dynamics + state reward + state-conditioned LoRA)
vidyagym wm train --data data/ror2_60fps --out runs/ror2_scwm \
  --state-conditioning --state-dynamics --reward-head state \
  --state-steps 600 --lora-r 8 --lora-steps 200

# 5. Evaluate checkpoint on held-out split (never oracle unless explicitly requested)
vidyagym wm eval --data data/ror2_60fps --checkpoint runs/ror2_scwm/latest \
  --split val --state-source predicted --horizon-seconds 2 --seed 7 \
  --out runs/ror2_scwm_eval

# 6. Reproduce or branch a single clip (supports replacement action trace for paired motion tests)
vidyagym wm rollout --data data/ror2_60fps --checkpoint runs/ror2_scwm/latest \
  --episode 12 --start-frame 64 --context-chunks 4 --horizon-seconds 2 \
  --views agent_0 --state-source predicted --seed 7 --out runs/clip_12

# 7. Validate and push lightweight HF adapter bundle
vidyagym wm push runs/ror2_scwm/latest --repo-id vidyagym/ror2-waypoint-lora

# 8. Train policy in imagination and deploy in the real game
vidyagym train ppo --wm vidyagym/ror2-waypoint-lora --data data/ror2_60fps \
  --mode scwm --out runs/ror2_imagined_policy
vidyagym play ror2/stage --policy runs/ror2_imagined_policy/policy.pt
```

All `wm` commands support `--dry-run --json` (prints resolved clocks, shapes, trainable modules, and artifacts without downloading weights) and send progress logs to `stderr` when `--json` is set. Contradictory flags (e.g. `--no-state` with `--state-dynamics`, or `--state-source predicted` without a dynamics checkpoint) fail immediately.

---

## 8. Implementation Order & Stop/Go Gates

Do not spend GPU time on a later gate until the current gate passes.

| Gate | Scope & Key Files | Concrete Pass Criteria | Compute |
|---|---|---|---|
| **G0: Data, Alignment & HF Packaging** | `data/recorder.py`, `data/dataset.py`, `data/windows.py`, `data/collect.py`, `train/wm/state_wm.py`, `train/wm/reward.py`, `train/wm/waypoint.py`, `cli/wm.py`, `tests/train/` | Deterministic physics fixture (`T+1` obs, impulse, terminal reward, timeout) passes exact index checks in recorder, state loader, latent loader, and eval; shifted labels fail; `trans_valid` masks reward/done loss; empty `val` raises; `dt_chunk` zero-init is exact no-op at init; strict HF `save_adapter`/`from_adapter` (local + Hub stub) rejects missing/bad keys; `--dry-run --json` works offline. | Local CPU |
| **G1: Frozen Parity & Counterfactual Control** | `train/wm/codecs.py`, `train/wm/waypoint.py`, `train/wm/trainer.py`, `cli/wm.py` (`wm eval`, `wm rollout`) | Pinned `Waypoint-1.5-1B-360P` + `taehv1_5` clean 640×360 round-trip; unified 4-step sampler + full noise trace gives exact deterministic replay; streaming vs batched TAEHV decode agrees; on a real 60 FPS RoR2 clip, branching from identical prefix + noise with a changed control moves the camera/player in the **right direction** and beats `±1 frame` shifted actions. | 1× L4 GPU |
| **G2: Visual Adaptation (Single Game)** | `train/wm/trainer.py`, `train/wm/waypoint.py` | On identical val prefixes + noise: `frozen → action residual → action residual + LoRA (r=8)` improves motion accuracy and perceptual error at 0.5 / 1 / 2 / 4 s without blur/drift. Save paired comparison MP4s + report. | 1× L4 GPU |
| **G3: State Dynamics + Reward/Done** | `train/wm/state_wm.py`, `train/wm/reward.py`, `train/wm/waypoint.py` | `FlowStateDynamics` beats persistence on held-out state RMSE; `RewardDoneHead` (`state` and `video` ablations) beats constant baselines on reward MAE, rare-event recall, and termination calibration using **generated** rollouts; oracle vs predicted state rendering gap reported. | 1× L4 GPU |
| **G4: HF Hub Round-Trip** | `cli/wm.py`, `train/wm/waypoint.py` | `wm push` validates & uploads ~40–60 MB adapter; `WaypointWorldModel.from_adapter("org/repo")` downloads cleanly on a fresh dir and reproduces identical held-out metrics & clips. | Local / L4 |
| **G5: Imagination RL → Live Game** | `train/wm/env.py`, `train/ppo.py`, `train/policy.py` | `WorldModelEnv` matches `VidyaEnv` spaces/keys/15 Hz clock; `VidyaPolicy` trained purely in `WorldModelEnv` (short horizon + uncertainty penalty) runs via `vidyagym play ror2/stage --policy ...` and beats random/baseline on **real held-out seeds**. | 1× L4 GPU |
| **G6: Multi-View & CS-10K** | `train/wm/core.py`, `train/wm/waypoint.py`, `dust2dream` | `V = 0, 1, 2` invariance tests pass (state & rewards unchanged by rendered view set; reordering views only reorders images); synchronized 2-camera CS-10K rollout at 32 FPS using `dt_chunk` conditioning. | CPU → L4 |

**Stop rule:** After **G1**, inspect the frozen paired-control videos before running any fine-tuning. If changing a control does not produce matching motion in the frozen model, fix the capture clock, control mapping, codec, or sampler—never try to paper over an alignment bug with LoRA.
