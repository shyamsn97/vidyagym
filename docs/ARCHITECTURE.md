# `dust2dream` Architecture: State-Centric Multi-Agent CS2 World Model on Dust II

> Combining **[CounterStrike-Dataset](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset)** (10-POV synchronized CS2 pro gameplay) with **[Kyutai Beyond Pixels](https://github.com/kyutai-labs/beyondpixels)** (SCWM / DSWM state-centric video world models) and a **Global Dust II Tactical Map Overlay** for observability, wall grounding, and multi-agent imagination RL.
>
> **Companion Math Guide:** See [`docs/world_model_algorithms.md`](world_model_algorithms.md) for a step-by-step math & intuition breakdown of Rectified Flow Matching, Teacher Forcing, Diffusion Forcing, Self-Forcing (Context & DMD), Checkpointed Self-Forcing, and Shortcut/PSD distillation.

---

## 1. Core Idea: Server vs. Client vs. Global Map Overlay

In a 5v5 tactical FPS like Counter-Strike 2, conflating what the **world model** knows with what an **agent** is allowed to see causes two opposite failures:

- If the world model only sees one player's partial POV, it cannot keep all 10 players globally consistent behind walls.
- If a policy sees the full world model state, it learns wallhacks and cannot transfer to real CS2.

`dust2dream` separates the system into **four explicit layers**, anchored by a shared **Static Dust II Map** and a **Global Map Overlay**:

```mermaid
flowchart TB
    subgraph STATIC["Static Map Layer (Read-Only, Never Predicted)"]
        MAP_IMG["Dust II Radar / Overview Image<br/>(world x,y → pixel u,v)"]
        MAP_GEO["Dust II Static Geometry<br/>(blocking walls, heightmap, sites A/B)"]
    end

    subgraph SERVER["World Model = CS2 Server (BeyondPixels)"]
        direction TB
        S_IN["Global Dynamic State S_t<br/>(Round/Bomb + 10 Players + Smokes/Fires)"]
        A_IN["10-Player Actions A_t<br/>(a_1 ... a_10: buttons, mouse Δ, weapon)"]
        PWM["SCWM Transition Model<br/>PhysicalWorldModel (Flow Matching ΔS)<br/>~50M–200M params"]
        S_OUT["Next Global State S_{t+1}"]
        S_IN --> PWM
        A_IN --> PWM
        MAP_GEO -. "optional local wall rays /<br/>collision clamp" .-> PWM
        PWM --> S_OUT
    end

    subgraph VIEWS["Visual Outputs (Synchronized to S_{t+1})"]
        REN["Shared Neural Renderer (or DSWM)<br/>Frozen DINOv3-L/16 + GAN Decoder<br/>(512×288 @ 16 FPS)"]
        POV["Any / All 10 First-Person POVs<br/>(ego-centric RoPE for player i)"]
        OVERLAY["Global Tactical Map Overlay<br/>(Top-down Dust II: 10 players, FOV cones,<br/>smokes, fires, bomb, kill tracers, DSWM uncertainty)"]
        S_OUT --> REN --> POV
        S_OUT --> OVERLAY
        MAP_IMG --> OVERLAY
    end

    subgraph CLIENTS["Multi-Agent Policies = 10 CS2 Clients (CTDE / MAPPO)"]
        OBS["Per-Agent Legal Mask Obs(S_t, i)<br/>Team Radar + Own HUD +<br/>LOS/Smoke-Masked Enemies + Audio Cues"]
        ACT["Decentralized Actors π_i(a_i | o_{≤t}^{(i)})<br/>(No wallhacks; BC prior + MAPPO)"]
        CRIT["Centralized Critic V_i(S_t)<br/>(Training time only; full global state)"]
        S_OUT --> OBS
        MAP_GEO --> OBS
        OBS --> ACT
        S_OUT --> CRIT
        ACT -. "next actions A_{t+1}" .-> A_IN
    end
```

### Why the Global Map Overlay Is Central (3 Roles)

The static Dust II map is **not** predicted frame-by-frame inside `S_t` (walls don't move). Instead, it powers three distinct subsystems:

1. **BeyondPixels-Style Side-by-Side Visualization & Diagnostics (Global Map Overlay)**
   - Just like [kyutai.org/beyondpixels](https://kyutai.org/beyondpixels/) renders **generated video (left) + live game-state view (right)**, `dust2dream` renders **first-person Dust II POV(s) alongside a live top-down Dust II tactical map** driven by `S_t`.
   - Lets you visually and quantitatively audit wall-clipping, player rotations, multi-POV consistency, smoke placement, and (for DSWM) spatial uncertainty clouds over hidden enemies.
2. **Read-Only Wall Grounding for the Transition Model**
   - In BeyondPixels' ViZDoom study (Appendix L.3), a pure coordinate transition model occasionally let players clip through walls.
   - Sampling read-only local wall-distance rays from `MAP_GEO` at each player's `(pos_x, pos_y, pos_z)` (or clamping against Dust II blocking polygons during rollouts) grounds the transition model in exact Dust II geometry without making it predict static walls.
3. **Per-Agent Legal Radar & Line-of-Sight Masking (`Obs(S_t, i)`)**
   - Projects the *same* global map + `S_t` into each player's legal CS2 client view: always showing teammates on radar, masking enemies behind walls or inside active smokes, and exposing only legal sound cues.

---

## 2. World Model Choice: BeyondPixels (SCWM / DSWM) vs. Dreamer

| Dimension | BeyondPixels SCWM (Recommended Default) | BeyondPixels DSWM | DreamerV3 / Multi-Agent Dreamer |
|---|---|---|---|
| **State representation** | Explicit structured global state `S_t` (~350–450 floats) | Joint explicit state `S_t` + DINOv3 video latents | Opaque learned RSSM latent `(h_t, z_t)` |
| **Dynamics cost** | Very cheap (~50M–200M flow-matching DiT on `ΔS`, no pixel decode) | Heavy (~1B+, must diffuse video to step state) | Small RSSM, but tied to pixel reconstruction |
| **Multi-POV consistency** | Native — 1 shared `S_t` rendered from any of the 10 POVs | Single-POV native (multi-POV needs 10× video compute) | Hard without shared global state |
| **Wall / visual grounding** | Good; strongest when paired with Dust II wall rays | Best visual/wall alignment (beat SCWM on ViZDoom gFID & ego RMSE) | Low-res CNN decoder (not suited for 720p CS2) |
| **Inverse rendering (video → radar)** | Needs separate encoder | Built-in (`video → state` + uncertainty clouds for off-screen enemies) | Not explicit |
| **Multi-agent RL in imagination** | **Ideal** — fast GPU batched stepping (25M steps in ~1.5 GPU-h in ViZDoom) + analytic rewards + CTDE/MAPPO | Too slow for RL at standard compute budgets | Designed for online pixel RL without ground-truth state |

**Design decision:**
- Use **SCWM** (10-player action-conditioned `PhysicalWorldModel` + shared `VideoNeuralRenderer` with GAN-finetuned decoder) as the primary backbone for both multi-POV video simulation and fast MAPPO/BC imagination training.
- Optionally train **DSWM** later on the exact same `StateSchema` if you want video-to-state inverse rendering (neural game-sense / uncertainty over unseen enemies) or peak single-POV visual fidelity.

---

## 3. Data Pipeline: `CounterStrike-Dataset` → `beyondpixels`

`CounterStrike-Dataset` stores **per-POV media** in WebDataset `.tar` shards (1280×720 @ 32 FPS, no HUD, viewmodel enabled) and **all-10-player match labels** at 64 Hz in Parquet files (`labels/map=de_dust2/match=<id>/{states,actions,events,cameras}.parquet` and `annotations/.../visibility.parquet`).

Because `beyondpixels`'s `ActionConfig` requires integer downsampling (`source_fps % target_fps == 0`), we align everything cleanly to **16 FPS** (2× video stride, 4× tick stride) and **512×288** (exact 16:9 downscale from 1280×720 — matching BeyondPixels' Rocket League codec resolution 1:1 so you can warm-start from `hf:codec`).

```mermaid
flowchart LR
    subgraph RAW["CounterStrike-Dataset (HF Hub)"]
        SHARD["WebDataset Shards<br/>10 POVs × .rgb.mp4<br/>(1280×720 @ 32 FPS)"]
        LBL["Match Parquet Labels (64 Hz)<br/>states.parquet<br/>actions.parquet<br/>events.parquet"]
        ANN["Annotations<br/>visibility.parquet<br/>(2D boxes, LOS, smoke flags)"]
    end

    subgraph PREP["Round Synchronizer & Packager (dust2dream)"]
        SYNC["Merge 10 Players by (round_idx, tick)<br/>Stride: 4 ticks → 16 Hz<br/>Deterministic slot order: 5 CT + 5 T"]
        UTIL["Reconstruct Active Utility State<br/>from events.parquet<br/>(bomb, smokes, infernos)"]
        VID["Resize & Subsample Video<br/>512×288 @ 16 FPS<br/>(every 2nd frame)"]
    end

    subgraph BP["BeyondPixels-Compatible Shards"]
        STATE_T["round.physics.npy / .jsonl<br/>Shape: (T, D_state)"]
        ACT_T["round.actions.npy<br/>Shape: (T, 10, D_action)"]
        LAT["Precomputed DINOv3-L/16 Latents<br/>Shape: (10, T/2, 16, 9, C) @ 8 Hz"]
        VIS_T["round.visibility.npy<br/>Shape: (T, 10, 10) LOS & smoke matrix"]
    end

    SHARD --> VID --> LAT
    LBL --> SYNC --> STATE_T
    LBL --> UTIL --> STATE_T
    LBL --> SYNC --> ACT_T
    ANN --> VIS_T
```

**Dataset progression:**
1. **`release="tiny"`** (Dust II only: 73 rounds, 730 clips, 12.48 POV-hours, 20.1 GB) — end-to-end pipeline verification, schema validation, overlay visualization, overfit sanity checks.
2. **`release="1k"` (Dust II slice)** (804 Dust II rounds, 153 POV-hours) — first real transition model + codec/renderer fine-tuning.
3. **`release="10k"`** (Dust II only: 497,500 clips, 9,824 POV-hours, 1,270 synchronized hours) — full-scale multi-agent world model & pro BC prior.

---

## 4. Schemas

### 4.1 Global Dynamic State Schema (`CS2_DUST2_SCHEMA`)

Follows `beyondpixels`'s `StateSchema` contract (`packages/data/src/data/physical_states.py`):
- Environment/global groups come **first**; the `player_group` (`players`) comes **last** (shared per-player token encoder).
- Continuous fields are normalized and predicted as deltas `Δs = s_{t+1} - s_t` with flow matching.
- Boolean flags (`flag_fields`) live in `{0, 1}` (BCE loss, exempt from mean/std normalization).
- Angles are stored as unit vectors `(cos(yaw), sin(yaw))` (`unit_fields`, renormalized on projection) to avoid `-180° / +180°` wrap discontinuities.
- Player slot ordering is canonicalized per round: **slots `0..4` = CT**, **slots `5..9` = T** (and when rendering POV `i` or running ego-only mode, ego is rotated into slot 0 or marked via an `is_ego` token flag).

#### Token Layout (Total = 21 Entity Tokens per Frame, `D_state = 342` floats)

| Group | Slots | Token Role | Fields per Slot | Dims / Slot | Total Dims | Source in `CounterStrike-Dataset` |
|---|---:|---|---|---:|---:|---|
| `round` | 1 | Global match & bomb state | `time_since_freeze_end`, `t_score`, `ct_score`, `ct_alive_frac`, `t_alive_frac`, `bomb_state` (3-class one-hot: carried / dropped / planted), `bomb_pos (x,y,z)`, `bomb_timer_remaining`, `bomb_being_defused` | 12 | 12 | `states.parquet` (`t_score`, `ct_score`, `has_bomb`) + `events.parquet` (`round_freeze_end`, `bomb_*`) |
| `smokes` | 6 | Active smoke clouds (sorted by remaining time) | `active` (flag), `pos (x,y,z)`, `time_remaining` (norm to 18s) | 5 | 30 | `events.parquet` (`smokegrenade_detonate`, `smokegrenade_expired`, `event_x/y/z`) |
| `infernos` | 4 | Active molotov/incendiary zones | `active` (flag), `pos (x,y,z)`, `time_remaining` (norm to 7s) | 5 | 20 | `events.parquet` (`inferno_startburn`, `inferno_expire`, `event_x/y/z`) |
| `players` | 10 | Shared player tokens (0–4 CT, 5–9 T) | See player field breakdown below | 28 | 280 | `states.parquet` (aligned across all 10 `player_id`s) |

#### Per-Player Token Fields (`28` floats × 10 slots = `280`)

| Category | Field | Type / Encoding | BeyondPixels Handling | Source Column |
|---|---|---|---|---|
| **Identity** | `team` | `{0: CT, 1: T}` | `flag_fields` (static per round) | `team_num` (`3→0, 2→1`) |
| **Identity** | `alive` | `{0, 1}` | `flag_fields` | `player_alive` |
| **Position** | `location.(x,y,z)` | `float32` (3) | `position_entities`, normalized + delta | `pos_x, pos_y, pos_z` |
| **Velocity** | `velocity.(x,y,z)` | `float32` (3) | continuous, normalized + delta | `vel_x, vel_y, vel_z` |
| **Aim** | `yaw.(cos,sin)` | unit 2-vec (2) | `unit_fields` (renormalized) | `cos(yaw), sin(yaw)` |
| **Aim** | `pitch` | `float32` (`[-89, 89] / 90`) | continuous, normalized + delta | `pitch` |
| **Stance** | `grounded` | `{0, 1}` | `flag_fields` | `grounded` |
| **Stance** | `duck_amount` | `float32` `[0, 1]` | continuous | `duck_amount` |
| **Vitals** | `health` | `float32` `[0, 100]` | continuous (`integer_fields` on clamp) | `health` |
| **Vitals** | `armor` | `float32` `[0, 100]` | continuous | `armor_value` |
| **Vitals** | `has_helmet` | `{0, 1}` | `flag_fields` | `has_helmet` |
| **Status** | `flash_duration` | `float32` (seconds left) | continuous | `flash_duration` |
| **Status** | `took_fire_damage` | `{0, 1}` | `flag_fields` | `took_fire_damage` |
| **Combat** | `round_kills` | `float32` `[0, 5]` | `integer_fields` | `kills` |
| **Weapon** | `weapon_class` | 5-bit one-hot (knife, pistol, smg/shotgun, rifle, sniper/awp) *(or learned embed of `active_weapon_id`)* | `flag_fields` | `active_weapon_id` mapped via `WEAPON_IDS` |
| **Weapon** | `ammo_clip_frac` | `float32` `[0, 1]` | continuous | `ammo_clip / max_clip(weapon)` |
| **Weapon** | `is_scoped` | `{0, 1}` | `flag_fields` | `is_scoped` |
| **Weapon** | `is_reloading` | `{0, 1}` | `flag_fields` | `is_reloading` |
| **Objective** | `has_bomb` | `{0, 1}` | `flag_fields` | `has_bomb` |
| **Objective** | `has_defuser` | `{0, 1}` | `flag_fields` | `has_defuser` |

> **Dust II `rope_extent`:** Fit per-axis half-extents `(half_x, half_y, half_z)` directly from the Dust II `states.parquet` min/max bounds (approx. `x ∈ [-2476, 2127]`, `y ∈ [-1262, 3239]`, `z ∈ [-150, 350]` in Source 2 units, centered at map midpoint) so RoPE spatial frequencies cover Dust II cleanly.

> **Why `weapon_class` (5-dim) + optional `weapon_id` embedding?** Raw CS2 `WEAPON_IDS` has ~60 IDs (many are cosmetic knife skins `500..526`). Collapsing cosmetic knife IDs to a single `knife` class and using either 5–8 weapon classes or a compact ~25-weapon vocabulary prevents sparse IDs from hurting flow matching.

---

### 4.2 Multi-Agent Action Schema (`CS2ActionTensors`)

Maps 1:1 onto BeyondPixels' `ActionTensors` (`packages/data/src/data/actions.py`), extended from `(B, T, ...)` to `(B, T, 10, ...)` for multi-agent conditioning:

| Field | Shape per Step | Dtype | Description | Source Column |
|---|---|---|---|---|
| `key_presses` | `(10, 12)` | `int32` `{0, 1}` | `forward, back, left, right, jump, duck, walk, fire, rightclick, reload, inspect, use` (OR-aggregated across the 4 ticks per 16 Hz frame) | `actions.parquet` 12-bit `buttons` |
| `mouse_movements` | `(10, 2)` | `float32` | `(sum_delta_pitch, sum_delta_yaw)` over the 4 ticks in degrees, wrapped to `[-180, 180]` | `delta_pitch`, `delta_yaw` |
| `weapon_slot_select` | `(10, 6)` | `int32` `{0, 1}` | One-hot switch event (`none / primary / secondary / knife / grenade / c4`) | `weapon_select` |

**Two conditioning modes using the exact same dataset:**
- **10-Player Shared Simulator Mode (Recommended):** All 10 players' actions `A_t[:, 0..9]` are fed into their matching player token in the transition DiT. Physics and player policies are cleanly decoupled.
- **Ego-Only Mode (BeyondPixels drop-in):** Mask out `A_t[:, 1..9] = 0` (or drop non-ego action inputs) during training/eval. The transition model hallucinates the other 9 players' behavior from pro demos.

---

### 4.3 Global Map Overlay & Static Geometry Contract

The static Dust II map asset lives outside `S_t` as a read-only module (`dust2dream/maps/dust2.py`):

```mermaid
classDiagram
    class Dust2Map {
        +ndarray radar_image  %% 1024x1024 top-down Dust II PNG
        +float pos_x          %% Valve overview top-left world X (-2476.0)
        +float pos_y          %% Valve overview top-left world Y (3239.0)
        +float scale          %% World units per radar pixel (4.4)
        +Tensor blocking_segments  %% (L, 4) 2D wall segments / Z-layered navmesh
        +Tensor height_grid        %% (H, W) walkable floor Z lookup
        +world_to_radar(xy) Tensor  %% u = (x - pos_x)/scale, v = (pos_y - y)/scale
        +rays(pos_xyz, yaw, n=24, max_d=1024) Tensor  %% wall-distance rays (cf. BeyondPixels MapGeometry)
        +los_matrix(players_xyz, smokes_xyz) Tensor   %% (B, 10, 10) bool clear LOS & not smoke-blocked
        +render_overlay(S_t, pov_idx=None, dswm_samples=None) Image
    }
```

**Coordinate transform (standard CS2 `de_dust2` overview projection):**
```text
u = (world_x - pos_x) / scale
v = (pos_y - world_y) / scale
```
*(Exact `pos_x`, `pos_y`, `scale` constants should be verified against `CounterStrike-Dataset`'s `de_dust2` coordinates on `release="tiny"` during Stage 0.)*

**What `render_overlay(S_t)` draws on top of the Dust II radar:**
- **Players (10):** CT (blue) / T (orange) circles with directional aim/FOV wedges, HP ring, dead `×` marker, active-fire muzzle flash ring, and highlighted ego player ring.
- **Utility & Bomb:** Semi-transparent gray circles for active `smokes` (radius ~144–160 units), amber/red circles for `infernos`, pulsing bomb icon (carried / dropped / planted on A or B with countdown).
- **Diagnostics (when comparing GT vs. World Model):** Ghosted ground-truth markers with error vectors, wall-clip highlights, and (for DSWM) 10-sample KDE scatter clouds for off-screen players.

---

### 4.4 Per-Agent Legal Observation Schema `Obs(S_t, i)` (For Multi-Agent RL / BC)

Derived deterministically on GPU from `(S_t, Dust2Map, i)` — guaranteeing **zero wallhacks** for decentralized actors while keeping rollouts pixel-free and fast:

```mermaid
flowchart LR
    S["Global State S_t<br/>(from SCWM Transition Model)"] --> F1["Own Ego HUD & Pose<br/>(hp, armor, ammo, vel, stance,<br/>weapon, flash, bomb/defuser)"]
    S --> F2["Team Radar Features<br/>• 4 teammates (always visible)<br/>• Enemies spotted by ANY teammate<br/>• Last-seen enemy memory + decay<br/>• Bomb pos (if T or spotted)"]
    S --> F3["First-Person FOV + LOS Enemies<br/>(only enemies inside camera frustum<br/>with clear wall + smoke LOS)"]
    S --> F4["Spatial Audio Cues<br/>(relative angle + dist of gunshots,<br/>running footsteps, plant/defuse beeps)"]
    GEO["Dust2Map.rays() & los()"] --> F2
    GEO --> F3
    GEO --> F5["Local Map Geometry<br/>(24 wall-distance rays OR<br/>ego-rotated 32×32 local radar crop)"]

    F1 --> OBS["Agent i Legal Obs o_t^(i)"]
    F2 --> OBS
    F3 --> OBS
    F4 --> OBS
    F5 --> OBS

    OBS --> ACTOR["Actor π_i(a_i | o_{≤t}^(i))<br/>(GRU / Causal Transformer)"]
    S --> CRITIC["Centralized Critic V_i(S_t)<br/>(MAPPO training only)"]
```

#### Verification Against Ground Truth
`CounterStrike-Dataset` ships `annotations/map=de_dust2/match=<id>/visibility.parquet` containing exact per-frame 2D visibility, LOS, and smoke flags rendered from the real Source 2 engine. During development, we validate `Dust2Map.los_matrix()` directly against `visibility.parquet` so our imagination-time radar and visibility masks match real CS2.

---

## 5. `beyondpixels` Internals & Component Reuse Map

`kyutai-labs/beyondpixels` is already engineered as a **schema-driven** PyTorch monorepo (`packages/`). Almost every core model component can be reused directly — only a small adapter layer is needed for 10-player CS2 actions (including continuous mouse deltas) and our `CS2_DUST2_V1` `StateSchema`.

### 5.1 What Can Be Reused Directly vs. What Needs Patching

| `beyondpixels` Component | File in `kyutai-labs/beyondpixels` | Reuse Status | Exact Adaptation Needed for `dust2dream` |
|---|---|---|---|
| **Frozen DINOv3-L/16 RAE Codec** (`RAEEncoder`, `VideoCodec`, `DinoModel`) | `packages/codec/src/codec/rae_codec.py`, `video_codec.py` | **100% Drop-In** | Warm-start from `hf:codec` (`512×288` matches Dust II 16:9!), fine-tune projector + decoder on Dust II (`sweeps/vizdoom/s0_codec_ft.py`), then run `scripts/finetune_decoder_gan.py`. |
| **State Schema & Normalization** (`StateSchema`, `PhysicalStateSpec`, `StateNormalizer`) | `packages/data/src/data/physical_states.py`, `packages/physical_world_model/src/physical_world_model/model.py` | **95% Drop-In** | Register `CS2_DUST2_V1` in `SCHEMAS` (same pattern as `VIZDOOM_V1`: `unit_fields={"yaw": ("c", "s")}`, `flag_fields`, `integer_fields`, `position_entities`, Dust II `rope_extent`). |
| **SCWM Transition Model** (`PhysicalWorldModel`, `MaskedSelfAttention`, `AdaLNZero`, `FrozenContext`, `forward_unrolled`) | `packages/physical_world_model/src/physical_world_model/model.py` | **90% Drop-In** | Backbone already supports arbitrary `n_players=10`, per-token `(B, T, P, K)` action AdaLN-Zero, GQA + QK-Norm + sigmoid gate, CUDA-graph rollouts, and Self-Forcing. **Patch needed (~20 lines in `prepare_batch`):** non-Rocket-League schemas currently route only ego `key_presses` to slot 0 (`_prepare_single_perspective`). Extend it to pack all 10 players' `(key_presses, mouse_movements, weapon_select)` into `(B, T, 10, action_dim)`. |
| **SCWM Neural Renderer** (`VideoNeuralRenderer`, `StateTokenizer`, `PositionRoPE3D`) | `packages/neural_renderer/src/neural_renderer/video_model.py` | **95% Drop-In** | Already takes `state_schema`, `n_players=10`, `maps=("de_dust2",)`, `state_position_rope=True`, `state_position_rope_ego_only=True`, `states_fps`, CFG dropout, and KV-cache re-noising. Only ensure whichever POV `i` is being rendered is placed in player slot 0 (or pass ego index to `StateTokenizer`). |
| **Dual-Stream World Model** (`DualStreamModel`) | `packages/dual_stream/src/dual_stream/model.py` | **90% Drop-In (Optional Phase 3+)** | Same `StateSchema` + mouse-delta action hook as above; enables `video → S_t` inverse rendering & spatial uncertainty clouds (`0.3` state cache re-noising). |
| **GPU Map Raycasts / LOS & Imagination RL Loop** (`MapGeometry`, `wm_env.py`, `train.py`) | `scripts/vizdoom_rl/common.py`, `wm_env.py`, `train.py` | **Blueprint / Adapt** | Replace Doom blocking lines with Dust II geometry + active smoke cylinders, upgrade single-agent PPO → multi-agent CTDE **MAPPO** with KL penalty to a pro BC prior. |

### 5.2 Exact Architectural Details Inside `beyondpixels`

1. **Codec (`RAEEncoder`):** Frozen `DINOv3 ViT-L/16` aggregating multi-layer features (`mean(layers[11, 13, ..., 23]) + layers[-1]`) → `Conv3d` strided bottleneck (`temporal_stride=2, stride=2` → `32×` spatial, `2×` temporal compression: `512×288 @ 16 FPS` → `16×9` latents @ `8 Hz`) + uniform latent noise regularizer (`noise_tau`) + from-scratch decoder + hinge GAN fine-tune against frozen `DINOv3-S`.
2. **Transition Model (`PhysicalWorldModel`):**
   - **Tokenization:** Splits `S_t` into `env_groups` (`round`, `smokes`, `infernos`, each with its own 2-layer SiLU MLP) + shared `car_in` MLP for all `P=10` player slots; broadcasts summed env features onto every player token (`x = car_in(players) + env_features[:, :, None]`).
   - **Conditioning:** Per-player past-aligned actions `a_{t-1}` (`action_encoder`) + sinusoidal flow time `τ` (`tau_encoder`) → per-token **AdaLN-Zero** (`shift, scale, gate`, zero-initialized).
   - **Layers:** `N` blocks of **GQA `MaskedSelfAttention` + QK-LayerNorm + sigmoid output gate + temporal RoPE** and **MLP**; shared linear head decodes each player token into `(env_dim + player_dim)` and averages env predictions across slots.
   - **Objective:** **Rectified Flow Matching** on normalized deltas `Δs = s_t - s_{t-1}` with **Teacher Forcing** (clean past `s_{1:t-1}` concatenated with noisy `δ^τ_t`, Muon optimizer) — followed by **Self-Forcing** (`forward_unrolled`, `k = 8..20`).
3. **Neural Renderer (`VideoNeuralRenderer`):**
   - Depth-16, width-1536 DiT over DINOv3 latents: **spatial self-attention every layer**, **causal sliding-window temporal self-attention every 4 layers**, and **entity cross-attention every layer** (`StateTokenizer` produces 1 token per entity + 1 learned `de_dust2` map token, with continuous 3D `PositionRoPE3D` on ego entity keys).
   - **Objective:** **Rectified Flow Matching + Diffusion Forcing** (independent `τ_t` per frame, `dropout_state_prob=0.1` for state CFG, `noise_level=0.2` cache re-noising).

### 5.3 Training Objectives by Modality (Why NOT Diffusion Forcing Everywhere)

| Module | Data Space | Best Base Objective | Long-Horizon / Speed Post-Training | Why |
|---|---|---|---|---|
| **State Transition Core** (`PhysicalWorldModel`) | Compact structured `S_t` (342 floats) | **Flow Matching + Teacher Forcing on `Δs`** | **Self-Forcing** (`k = 8..20` unroll) | Every float carries unique non-redundant physics info; BeyondPixels Table 2 showed Diffusion Forcing hurts state transitions (`11.21` vs `9.59` gFID). |
| **Pixel Renderer / DSWM** (`VideoNeuralRenderer`, `DualStreamModel`) | Redundant DINOv3 video latents | **Flow Matching + Diffusion Forcing** (per-frame `τ_t`) | **MIRA PSD / Shortcut** (1–4 steps) or **Solaris Checkpointed Self-Forcing + DMD** | Spatial redundancy tolerates noisy past context; Diffusion Forcing prevents autoregressive collapse, and PSD/CSF gives real-time streaming FPS. |

---

## 6. Modular Hub-and-Spoke Design (BeyondPixels + MIRA) & 2026 Research

### 6.1 Modular Hub-and-Spoke Architecture

**MIRA** ([arXiv:2607.05352](https://arxiv.org/abs/2607.05352)) is monolithic pixels-only; **BeyondPixels** builds on MIRA's exact DINOv3 RAE + DiT engine and splits dynamics from rendering. In `dust2dream`, making the **10-Player State Core** the hub turns every modality into an independent, hot-swappable spoke:

```mermaid
flowchart TB
    HUB["CORE HUB: 10-Player State Transition Model<br/>(BeyondPixels PhysicalWorldModel, ~50M–200M)<br/>S_t + A_t^(1..10) + Dust2 wall rays → S_{t+1}"]

    MAP["Spoke 1: Global Map / BEV Overlay<br/>(Deterministic Dust2 radar + smokes/bomb/FOV)<br/>Cost: ~0 ms"]
    PIX["Spoke 2: First-Person Pixel Renderer<br/>(MIRA DINOv3-L RAE + BeyondPixels Renderer<br/>+ MIRA PSD 4-step distillation)<br/>Renders any POV i (or 2–4 nearby tiled POVs)"]
    AUD["Spoke 3: Spatial Audio Generator<br/>(Uses CounterStrike-Dataset .audio.flac)<br/>S_t + A_t + pov_i → stereo footsteps/gunshots"]
    GEO["Spoke 4: Depth / Masks / 3D Poses<br/>(Optional heads on 0.1K / 1K subsets)<br/>Exact hitboxes & geometry"]
    AGT["Spoke 5: Multi-Agent Policies<br/>(Pro BC Prior / MAPPO / Human Player)<br/>Reads Obs(S_t, i) → outputs A_{t+1}"]
    INV["Spoke 6: Inverse Renderer (Optional)<br/>(DSWM / WorldWeaver MoT: Video → S_t)<br/>Grounds world model from raw CS2 video"]

    HUB --> MAP
    HUB --> PIX
    HUB --> AUD
    HUB --> GEO
    HUB --> AGT
    AGT -. "actions A_{t+1}" .-> HUB
    INV -. "real video → S_t" .-> HUB
```

### 6.2 Synthesis of 2026 Multi-Agent World Model Research

| Paper (2026) | Multi-Agent Mechanism | Key Takeaway for `dust2dream` |
|---|---|---|
| **MIRA** ([arXiv:2607.05352](https://arxiv.org/abs/2607.05352)) | 4-view spatially tiled DINOv3-L RAE + Flow Matching + Diffusion Forcing + PSD few-step distillation | Adopt **frozen DINOv3-L RAE** (`1.7×` less 5-min drift than from-scratch VAE), **PSD 4-step distillation**, and **single-view → multi-view warm-start**. |
| **CounterStrike-25K MIRA Baseline** ([arXiv:2612.01376](https://arxiv.org/abs/2612.01376)) | 10-player tiled MIRA (`44.8M`, 8 Hz) on `CounterStrike-1K` | **Warning:** Naive 10-view pixel tiling only reduced loss by `0.48%` (CI crossed 0) because players sit behind Dust II walls and `10×` spatial tokens blow up compute. Keep all 10 players in the **21-token state hub**, not a 10-view pixel grid. |
| **FlockWorld / FlockDiT** ([arXiv:2610.34564](https://arxiv.org/abs/2610.34564)) | 10-view (`2×5` tiled vs. embedded) action-conditioned DiT | Confirms Diffusion Forcing is the top win for multi-agent video rollouts, while naive `2×5` tiling degrades as view count `P` grows. |
| **Solaris** ([arXiv:2602.22208](https://arxiv.org/html/2602.22208)) | 2-player Minecraft: single-player → bidirectional teacher → causal → **Checkpointed Self-Forcing** | Adopt **Checkpointed Self-Forcing** if distilling long-horizon video rollouts — cuts sliding-window backprop memory from `O(L_t · L_s)` to `O(L_t)`. |
| **WorldWeaver (`W²`)** ([arXiv:2607.21594](https://arxiv.org/html/2607.21594)) | Learnable **World State Registers (WSR)** + **Mixture-of-Transformers (MoT)** + **BEV map supervision** | Blueprint for Phase 3+ if coupling video ↔ state: separate MoT weights prevent state and pixel objectives from fighting, and DINO-encoded BEV map supervision anchors global geometry. |
| **Odyssey Agora-2** ([agora-2.pdf](https://agora-2.odyssey.systems/agora-2.pdf), Sep 2026) | `4.46M` structured Simulation Model (`11×11` obstacle grid + discrete/combat heads) + World Server + per-player `1.18B` **K/V-prefix RAE Renderer** (20 entities @ 30 FPS) | **Four immediate wins for Dust II:** (1) K/V prefix conditioning inside spatial self-attention (`−45.8%` denoiser latency vs cross-attention), (2) **80% visual-history dropout** so renderer obeys state, (3) **entity-region weighted loss (\(\lambda_{\text{entity}}=2\))** using `CounterStrike-Dataset`'s `.masks.mkv`, and (4) high-`pos_weight` BCE combat/hit gates + visual history resets on death/round restart. |
| **MASS** ([arXiv:2608.06257](https://arxiv.org/abs/2608.06257)) & **MultiGen** ([arXiv:2603.06679](https://arxiv.org/abs/2603.06679)) | Authoritative typed Logic Engine (MASS, 1,024 players) / editable 2D minimap external memory (MultiGen, DOOM) | Validates decoupling authoritative global state + persistent 2D map from on-demand per-camera rendering. |

---

## 7. Full End-to-End Pipeline & Clean Base-Class Architecture

### 7.1 Full End-to-End Pipeline (Offline-First → Optional Online Co-Evolution)

```mermaid
flowchart TB
    subgraph S0["Stage 0: Data & Static Geometry (Offline — CounterStrike-10K)"]
        RAW["CounterStrike-Dataset (HF)<br/>10-POV RGB (no-HUD, 1280×720@32fps)<br/>states.parquet + actions.parquet + events.parquet (64 Hz)<br/>visibility.parquet + .masks.mkv"]
        SYNC["Sync 10 POVs → 16 Hz<br/>Global State S_t (10 players + bomb + smokes/fires)<br/>Joint Actions A_t^(0..9) + Legal Obs(S_t, i)"]
        MAP["Static Dust2Map<br/>de_dust2.png (1024×1024, origin=-2476,3239, scale=4.4)<br/>awpy 3D collision mesh / navmesh → wall rays & LOS<br/>Verified against visibility.parquet"]
        RAW --> SYNC
        MAP --> SYNC
    end

    subgraph S1["Stage 1: BeyondPixels SCWM Pretraining (Offline)"]
        SWM["State World Model (PhysicalWorldModel, ~50M)<br/>Input: S_{t-H..t}, A_t^(0..9), local wall rays<br/>Objective: Flow Matching on ΔS_t (Teacher Forcing)<br/>Post-train: Self-Forcing (k=8..20) + RWM-U uncertainty head"]
        CODEC["Frozen DINOv3-L/16 RAE Codec (hf:codec)<br/>512×288 @ 16 FPS → 16×9 @ 8 Hz latents<br/>GAN-finetuned decoder on Dust II"]
        REN["Neural Renderer (VideoNeuralRenderer)<br/>Input: S_t (ego-centered) + past latents z_{<t}^(i)<br/>Objective: Diffusion Forcing + .masks.mkv entity loss<br/>(Optional 4-step Shortcut / Agora-2 K/V prefix)"]
        SYNC --> SWM
        SYNC --> CODEC --> REN
    end

    subgraph S2["Stage 2: Multi-Agent BC Prior (Offline)"]
        BC["Pro BC Prior π_BC(a_i | Obs(S_t, i))<br/>Trained on CounterStrike-10K pro actions<br/>Mode 1: State-Only (Ego + Team Radar + Spotted Enemies)<br/>Mode 2 (Optional): POV RGB/DINO latent + Legal HUD/Radar"]
        SYNC --> BC
    end

    subgraph S3["Stage 3: Multi-Agent Imagination RL (Zero Online CS2 Needed)"]
        ENV["MultiAgentWorldEnv (Batched GPU Gym ParallelEnv)<br/>Wraps (StateWorldModel, CS2Dust2Adapter, optional Renderer)<br/>Keyframe-Initialized Short Rollouts (10–15s from real states)"]
        RL["CTDE MAPPO / Multi-Agent PMPO<br/>Actor π_θ sees legal Obs(S_t, i) ONLY (no wallhacks)<br/>Critic V(S_t) sees global S_t (train-time only)<br/>Guardrails: reverse-KL β·KL(π_θ || π_BC) − α_c·u(S_t, A_t)"]
        SWM --> ENV
        BC --> RL
        ENV <--> RL
    end

    subgraph S4["Stage 4 (Optional): Online Dyna / COPlanner Co-Evolution"]
        REAL["Live CS2 Server (Same ParallelEnv API)<br/>Run ~100–500 rounds with optimistic exploration (+α_o·u)<br/>Append real (S_t, A_t) to buffer (mixed 50/50 with 10K)"]
        RL -. "deploy policy" .-> REAL
        REAL -. "patch world model hallucinations" .-> SWM
    end
```

> **Golden Rule of World-Model RL:** Imagined rollouts train **only the policy & critic**, **never** the world model. Only real-environment data (offline `CounterStrike-10K`, plus optional Stage 4 real-server rollouts) trains the world model.

---

### 7.2 Exact Information Flow: Who Sees What at Tick \(t\)

| Component | Sees All 10 Players (\(S_t\))? | Sees POV Pixels? | Exact Inputs | Outputs |
|---|---|---|---|---|
| **State World Model (`StateWorldModel`)** | **Yes** (Omniscient Server) | No | \(S_{t-H..t}\) (10 players + round/bomb/smokes/fires), \(A_t^{(0..9)}\), local Dust II wall rays | Next global state \(S_{t+1}\) + uncertainty \(u(S_t, A_t)\) |
| **Neural Renderer (`NeuralRenderer`)** | **Yes** (\(S_t\), ego \(i\) in slot 0) | Past POV \(i\) latents \(z_{<t}^{(i)}\) | \(S_t\) + `PositionRoPE3D` on ego \(i\) + past DINOv3 RAE latents (KV-cache re-noised `0.2`) | Next POV \(i\) RGB (`288×512`, no HUD/radar) |
| **CTDE Critic \(V(S_t)\)** *(train only)* | **Yes** | No | Global state \(S_t\) | Team/agent value estimate |
| **Agent Actor \(\pi_\theta(a_i \mid o_i)\)** | **No** (Zero Wallhacks) | Optional (Mode 1: No; Mode 2: POV \(i\)) | Legal `Obs(S_t, i)`: Ego state + 4 teammates' radar state + **only LOS/teammate-spotted enemies** (others masked) + visible bomb/smokes + audio cues | Action \(a_t^{(i)}\) (`delta_pitch, delta_yaw, 12-bit buttons, weapon_select`) |

**Verified `CounterStrike-Dataset` fields (`states.parquet` & `actions.parquet`):**
- `states`: `pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, pitch, yaw, grounded, duck_amount, active_weapon_id, inventory_ids, is_scoped, zoom_level, is_reloading, ammo_clip, ammo_reserve, player_alive, health, armor_value, has_helmet, has_defuser, has_bomb, balance, flash_duration, took_fire_damage, team_num, t_score, ct_score, kills` (+ `last_place_name` in `states.parquet`).
- `actions`: `delta_pitch, delta_yaw, buttons (12-bit), weapon_select`.
- `events.parquet`: bomb pickup/plant/defuse/explode, smoke/inferno detonate/expire, kills, damage, hitgroup, round start/end with `(event_x, event_y, event_z)`.
- `visibility.parquet`: per-frame `line_of_sight`, `smoke_possible`, `visible`, `bbox` for every player pair.

---

### 7.3 Clean 5-Base-Class Codebase Design (`dust2dream/core/`)

Inspired by `torch_world`'s minimal readability and powered by BeyondPixels' SCWM primitives, the entire codebase is organized around **5 tiny, explicit base classes** (~30–60 lines each, typed tensor shapes, zero config magic):

1. **`WorldSchema` (`core/schema.py`)** — Declares `n_agents`, `agent_dim`, `env_dim`, `action_dim`, and `normalize()` / `denormalize()` (1:1 compatible with BeyondPixels `StateSchema`).
2. **`StateWorldModel(nn.Module)` (`core/world_model.py`)** — Implements `loss(states, actions, **cond)`, `step(state_ctx, actions, cache, **cond)`, and `rollout(state_ctx, actions, **cond)`.
3. **`VideoCodec` & `NeuralRenderer` (`core/renderer.py`)** — `VideoCodec` (`encode` / `decode` for frozen DINOv3-L RAE) and `NeuralRenderer` (`loss(z, states, entity_masks)` + `render_step(z_ctx, states, pov_idx, cache)`).
4. **`GameAdapter(ABC)` (`core/game.py`)** — Isolates 100% of game-specific rules: `observe(state) -> (B, N, D_obs)`, `reward_and_done(prev, state)`, `static_context(state)`, and `render_overlay(state)`. Swapping to Minecraft or Rocket League = one new `GameAdapter` subclass.
5. **`MultiAgentWorldEnv` (`core/env.py`)** — Batched GPU multi-agent Gym `ParallelEnv` wrapping `(StateWorldModel, GameAdapter, optional NeuralRenderer)` with `reset(seed_states)`, `step(actions)`, and on-demand `render(mode="overlay" | "pov" | "side_by_side", pov_idx=0)`.

### Concrete Repo Layout for `dust2dream`

```text
dust2dream/
├── docs/
│   ├── architecture.md               # System architecture & full pipeline (this doc)
│   └── world_model_algorithms.md     # Math & paper guide (FM, DF, SF, Agora-2, Dreamer 4, WoVR, COPlanner)
├── dust2dream/
│   ├── core/                         # Game-agnostic base classes (~50 lines each)
│   │   ├── schema.py                 # WorldSchema
│   │   ├── world_model.py            # StateWorldModel ABC
│   │   ├── renderer.py               # VideoCodec & NeuralRenderer ABCs
│   │   ├── game.py                   # GameAdapter ABC
│   │   └── env.py                    # MultiAgentWorldEnv (batched GPU Gym ParallelEnv)
│   ├── models/                       # Concrete PyTorch / BeyondPixels implementations
│   │   ├── flow.py                   # Rectified Flow Matching + Teacher / Diffusion / Self-Forcing
│   │   ├── state_dit.py              # BeyondPixels-style PhysicalWorldModel + uncertainty head
│   │   ├── codec.py                  # BeyondPixels DINOv3-L/16 RAE Codec (hf:codec)
│   │   └── video_dit.py              # BeyondPixels-style Diffusion-Forcing Neural Renderer
│   ├── games/
│   │   └── cs2_dust2/                # Everything CS2 Dust II isolated here
│   │       ├── schema.py             # CS2_DUST2_SCHEMA (10 players + bomb + smokes/fires)
│   │       ├── map.py                # Dust2Map: world↔radar, wall rays, LOS, Global Overlay
│   │       ├── adapter.py            # CS2Dust2Adapter(GameAdapter): legal Obs(S_t, i), rewards
│   │       └── dataset.py            # CounterStrike-Dataset → 16 Hz synchronized clips
│   └── rl/
│       ├── bc.py                     # Multi-agent pro Behavior Cloning prior π_BC
│       └── imagination.py            # CTDE MAPPO / Multi-Agent PMPO + reverse-KL + MOPO penalty
└── examples/
    └── explore.ipynb                 # Interactive CounterStrike-Tiny POV + 10-view + Dust II radar notebook
```

### Phased Implementation Roadmap

1. **Phase 0 — Data, `core/` Base Classes & Global Map Overlay:** Implement `dust2dream/core/` (5 base classes), `games/cs2_dust2/map.py` (`Dust2Map` + `awpy` collision mesh / wall rays verified against `visibility.parquet`), and 16 Hz synchronized clip loader on `CounterStrike-Tiny`.
2. **Phase 1 — SCWM State Transition Core (~50M):** Train `state_dit.py` (`PhysicalWorldModel`) with Flow Matching + Teacher Forcing on \(\Delta S_t\) → Self-Forcing (`k=8..20`) + lightweight RWM-U uncertainty heads; evaluate rollouts visually on the Global Dust II Map Overlay.
3. **Phase 2 — Video Grounding (Codec + Neural Renderer):** Warm-start `hf:codec` (DINOv3-L/16 RAE, `512×288`) + GAN decoder fine-tune on Dust II, then train `video_dit.py` (Diffusion Forcing + `.masks.mkv` entity-region loss + visual-history dropout).
4. **Phase 3 — Offline Multi-Agent Imagination RL:** Train pro BC prior \(\pi_{\text{BC}}\) on `CounterStrike-10K`, then train CTDE MAPPO / PMPO inside `MultiAgentWorldEnv` with keyframe-initialized rollouts (10–15s), reverse-KL to \(\pi_{\text{BC}}\), and uncertainty penalty.
5. **Phase 4 (Optional) — Online Dyna / COPlanner Loop:** Attach a live CS2 server (same `ParallelEnv` API), collect optimistic high-uncertainty rounds (`+α_o·u`), mix 50/50 with `CounterStrike-10K`, and co-evolve `StateWorldModel` + policies.
