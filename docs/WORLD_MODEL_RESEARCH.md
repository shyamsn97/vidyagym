# Interactive Game World Models: Deep Research & VidyaGym Design Blueprint

*Research synthesis covering 16+ frontier world-model papers (2024–Dec 2026) — including Kyutai's **Beyond Pixels** (`arXiv:2612.07837`), UIUC PLAN Lab's **WDDQ** (`arXiv:2612.06312`), **WorldCast** (`arXiv:2610.12412`), **MIRA** (`arXiv:2607.05352`), **StatePlay** (`arXiv:2607.26754`), **γ-World** (`arXiv:2605.28816`), **Solaris** (`arXiv:2602.22208`), **Dreamer 4** (`arXiv:2509.24527`), **Matrix-Game 2.0** (`arXiv:2508.13009`), **Self Forcing** (`arXiv:2506.08009`), **WorldMem** (`arXiv:2504.12369`), **MineWorld** (`arXiv:2504.08388`), **DIAMOND** (`arXiv:2405.12399`), **GameNGen** (`arXiv:2408.14837`), and **WHAM / Muse** (Nature 2025) — and a clean engineering blueprint for VidyaGym.*

---

## 1. Executive Summary: Why VidyaGym Is Uniquely Positioned

Across the 2025–2026 interactive world-model literature, **data plumbing and evaluation — not transformer architectures — are the single biggest bottleneck**:

- **MIRA** (`arXiv:2607.05352`) built a custom BakkesMod plugin + centralized VM orchestrator + 120 Hz memory reader for one game (Rocket League), and still inherited severe **single-bot policy bias** (`Nexto` rushing kickoff 85% of the time).
- **Solaris** (`arXiv:2602.22208`) had to engineer a bespoke multiplayer Minecraft capture harness (`solaris-engine`) just to collect synchronized multi-view video + action streams.
- **WorldCast** (`arXiv:2610.12412`) evaluated distributed multiplayer world models on **Counter-Strike 2** using static replay datasets (`OpenCS2`) plus offline depth maps rendered from external 3D map files — lacking closed-loop online interaction or diverse controllable policies.
- **Beyond Pixels** (`arXiv:2612.07837`) showed that pairing video with explicit structured game state yields **20× smaller dynamics models, 100–200× fewer FLOPs, better video quality, 10% paired-data efficiency, uncertainty estimation, and zero-shot RL-in-imagination transfer** — yet noted that recording paired `(video, state, actions)` normally requires painful per-game engine instrumentation.

**VidyaGym already solves this uniformly across engines (Source 2, Unity/Proton, LÖVE2D, etc.).** Every verified VidyaGym environment natively provides:
1. **Real rendered RGB frames** (`1-POV` or synchronized `N-POV`, e.g., 10 simultaneous first-person views in `cs2/dust2_5v5`) with human visual parity.
2. **Exact frame-aligned low-level actions** (keyboard, mouse/yaw-pitch, buttons, purchases) with zero frame-delay skew.
3. **Structured game state & privileged 3D telemetry** (`position`, `yaw/pitch`, `health`, `armor`, `money`, `weapon`, `round/score`, `contacts`, `events`) in exact lockstep with the engine tick.
4. **Closed-loop live engine access** for diverse multi-policy data collection (killing single-bot policy bias), counterfactual action probing, and **imagination-to-real RL transfer evaluation**.

---

## 2. Frontier Landscape (2024–Dec 2026)

| Paper / System | Date | Domain | Codec / Latent | Backbone & Paradigm | Stability & Speed | Explicit State / Multi-Agent | Compute / FPS |
|---|---|---|---|---|---|---|---|
| **DIAMOND** (`2405.12399`) | 2024 | Atari, CS:GO Dust II | Pixel space (`56×30` + upsampler) | 381M Diffusion UNet (EDM) | 3-step dynamics + 10-step upsampler | Single-player, pixels only | 12d on 1×4090 / 10 Hz |
| **GameNGen** (`2408.14837`) | 2024 | DOOM | SD 1.4 VAE (finetuned decoder) | UNet diffusion + noise-aug context | Context noise augmentation | Single-player, pixels only | TPU / 20 FPS |
| **WHAM / Muse** (Nature) | 2025 | Bleeding Edge (4v4) | VQGAN discrete tokens | 1.6B AR Transformer (frames + actions) | Next-token AR | Single ego control stream | 500k sessions / 10 Hz |
| **GameFactory** (`2501.08325`) | 2025 | Minecraft + open-domain | Pretrained video VAE | Video diffusion + domain adapter | Multi-phase style/action decoupling | Single-player, bias-free random plans | 70h GF-Minecraft |
| **MineWorld** (`2504.08388`) | Apr 2025 | Minecraft (`384×224`) | VQGAN image + action tokens | 300M–1.2B AR Transformer | Parallel diagonal decoding | Single-player, pixels only | ≥248 EFLOPs / 3–6 FPS |
| **WorldMem** (`2504.12369`) | Apr 2025 | Minecraft, 3D scenes | Video VAE | Causal DiT + Diffusion Forcing | **State-aware memory bank** (pose + timestamp) | Single-player + camera pose memory | Long-horizon 3D revisit |
| **Self Forcing** (`2506.08009`) | Jun 2025 | Video / World Models | Video VAE | Causal DiT + rolling KV cache | **Autoregressive self-rollout during training** + DMD | Bridges train–test exposure bias | Sub-second streaming |
| **Matrix-Game 2.0** (`2508.13009`) | Aug 2025 | Unreal, GTA5, Minecraft | 3D Video VAE | Causal DiT + frame-level KBM injection | **Self Forcing** few-step distillation + KV cache | Single-player (~1,200h data) | **25 FPS** streaming |
| **Dreamer 4** (`2509.24527`) | Sep 2025 | Minecraft (diamonds!) | MAE continuous tokenizer | Efficient Transformer (`x`-pred) | **Shortcut Forcing** (power-of-2 step bootstrap → 4 steps) | Offline imagination RL + task tokens | 256–1024 TPUv5p / RT |
| **Solaris** (`2602.22208`) | Feb 2026 | Minecraft (2-player) | Video VAE | Bidirectional → Causal → **Checkpointed Self Forcing** | $O(L_t)$ memory sliding-window Self Forcing | **2-player synchronized multi-view** (12.6M frames) | Staged 4-phase training |
| **ActionParty** (`2604.02330`) | Apr 2026 | Melting Pot (7 agents) | Video VAE | DiT + **persistent subject-state tokens** | Spatial biasing disentangles rendering vs subject updates | Up to **7 simultaneous agents** | Multi-subject binding |
| **MultiWorld** (`2604.18564`) | Apr 2026 | Games + multi-robot | Video VAE | Multi-Agent Condition + Global State Encoder | Parallel multi-view synthesis | Scalable N-agent / N-view | FVD 179 vs 245 |
| **γ-World** (`2605.28816`) | May 2026 | Multiplayer 3D games | Video VAE | **Simplex Rotary Agent Encoding** + **Sparse Hub Attention** | Causal block distillation + KV cache | $O(N)$ agents, permutation-symmetric, **2→4 zero-shot** | **24 FPS** |
| **MIRA** (`2607.05352`) | Jul 2026 | Rocket League (2v2) | **Frozen DINOv3-L RAE** (`32ch`, `192×`) | 5B Space-Time Flow DiT + tiled 4 views | Diffusion Forcing + **Progressive Self-Distillation (1–2 steps)** | **4 synchronized views**, action dropout | 10k h / **20 FPS** on B200 |
| **StatePlay** (`2607.26754`) | Jul 2026 | Action / RPG games | Visual + state branches | **Mixture-of-Transformers (MoT)** | Joint visual + mechanics state prediction | Explicit HP/cooldown/timer state | **+18.6%** mechanics fidelity |
| **WorldCast** (`2610.12412`) | Oct 2026 | **Counter-Strike 2** | Wan2.2-TI2V-5B VAE | Per-player Causal DiT + **State Model** (motion/place/depth) | 4-step DMD + Self Forcing + **shared scene memory** | **Distributed 1-GPU/player**, camera-aligned player state field | **16+ FPS** (2–16 players), 1h stable |
| **WDDQ** (`2612.06312`) | Dec 2026 | Minecraft (`640×360`) | **384× AE (`4×32×32`, 32ch) + causal pixel diffusion decoder** | **Separable**: 50% tube-masked Gated DeltaNet predictor + detached spatial rectified-flow diffuser | Zero-latency chunk resampling + NorMuon | Pixels only, **no pretrained encoder**, **from scratch** | **<40 GH200 hrs**, **8.81 FPS**, FVD **63.4** |
| **Beyond Pixels** (`2612.07837`) | Dec 2026 | Rocket League, ViZDoom | Frozen DINOv3-L RAE + GAN-finetuned decoder | **SCWM** (31M–200M state transition + renderer) & **DSWM** (dual-stream cross-attn, independent noise) | Teacher forcing on states (`Δs`), Self-Forcing fine-tune, 3D coord RoPE | **Explicit state + video**, 10% paired clips, LLM `RoLeSynth`, **RL in imagination** | 31M dynamics @ **60 FPS** (`8.5 ms`) |

---

## 3. Deep Dive 1 — WDDQ (`arXiv:2612.06312`, UIUC PLAN Lab, Dec 2026)

**Core thesis:** You do **not** need 100k GPU-hours, pretrained 10B video backbones, or privileged 3D geometry to train a sharp, highly controllable `640×360` interactive diffusion world model. WDDQ trains **both autoencoder and world model from scratch in <40 GH200 GPU-hours** (`<16h` AE + `<24h` WM, `18.4 EFLOPs` = `<8%` of MineWorld's FLOPs) and crushes MineWorld (`FVD 63.4` vs `104.9`, mouse L1 `0.261` vs `0.534`) and Open Oasis (`FVD 365.1`) at **8.81 FPS**.

### Key Architectural Innovations

1. **Ultra-Compressed Generative Autoencoder (`WDDQ-AE c32`, 384× compression):**
   - Compresses `4×` temporally and `32×` spatially (`(4, 360, 640, 3)` → `(12, 20, 32)` = **240 spatial tokens per 4-frame chunk**).
   - **Critical insight (fidelity vs. diffusability):** Their `c128` AE (`96×` compression) has better reconstruction (`rFID 1.197` vs `2.485`), **but** `c32` (`384×` compression) produces a vastly better world model (`FVD 63.4` vs `85.6`) because lower-dimensional latents are dramatically easier to model and diffuse accurately at small compute budgets.
   - **Causal HDiT-style pixel diffusion decoder:** Instead of a blurry MSE/GAN decoder, the decoder itself is a lightweight 8-step pixel-space diffusion model conditioned on `(noised latent z_t^τ, previous clean frame x_{t+i-1}, intra-chunk frame index i ∈ {0..3}, noise level σ)`. Conditioning on the previous clean frame eliminates inter-frame texture flicker.
   - **Latent regularization without post-hoc stats:** Unit RMS normalization along channels + shifted latent noise (`s = 0.1`) during decoding + EMA zero-mean penalty $\mathcal{L}_{\text{reg}} = [\langle \mu_z, z \rangle]_+$.

2. **Zero-Latency Temporal Compression via Fixed-Noise Chunk Resampling:**
   - Normally, `4×` temporal compression adds 3 frames of interactive input latency.
   - WDDQ eliminates this latency by **resampling the current chunk's latent $z_t$ on every new action** (right-padding future intra-chunk actions with null actions), **starting from the exact same Gaussian noise sample $\varepsilon$** across all 4 frames in the chunk. Only the final resampled latent (once all 4 actions arrive) is committed to the world model's context — preserving exact training/inference latent distribution parity with zero extra latency.

3. **Separable Causal Predictor + Spatial-Only Diffuser (Decoupling Causality from Denoising):**
   - **Why standard causal video DiTs waste compute:** Running 10 denoising steps through a deep spatiotemporal transformer recomputes expensive temporal reasoning 10× per frame.
   - **WDDQ splits the job cleanly:**
     - **Masked Causal Predictor (depth 28, TRecViT + Gated DeltaNet):** Alternates spatial attention + temporal linear-recurrent **Gated DeltaNet (GDN)** blocks (avoiding $O(T^2)$ full 3D attention over 128 latent frames = ~25s of context!). During training, **VideoMAE-style 50% tube masking** drops half the spatial tokens across the whole sequence (re-inserting mask tokens for the last 4 layers), slashing FLOPs and VRAM. Trained purely with next-latent **MSE** (`hat{z}_t = Predictor(z_{<t}, A_{<t})`).
     - **Spatial-Only Rectified-Flow Diffuser (depth 16, NO temporal layers):** Takes the **detached** predictor output $\hat{z}_t$, channel-concatenated with noised $z_t^\sigma$, and denoises a single latent frame in 10 Euler steps. Because only $\hat{z}_t$ (not hidden states downstream of mask tokens) crosses the boundary, **there is zero masking train–test gap**.
   - *Ablation note:* Backpropagating diffuser gradients into the predictor further lowers FVD (`63.4 → 54.2`) at a slight controllability cost (`0.812 → 0.807` Action F1) and prevents independent stage training.

4. **Action Conditioning & Optimizer Speedrun:**
   - Discrete keyboard/clicks → binary vector linear projection; continuous 2D mouse → **rotationally symmetric symlog magnitude + 256 golden-ratio angular Fourier features** (512-dim).
   - Actions enter via **both** AdaRMSNorm modulation and **16 appended action tokens** (240 latent + 16 action = 256 tokens/frame).
   - **NorMuon** (`lr=1e-3`, Matrix params) + **AdamW** (embeddings/scalars `1e-3`, in/out projections `1e-4`), constant + linear cooldown, `RMSNorm`, `ReLU²`, learnable per-head query scales.
   - **Data hygiene fixes (Appendix D):** Never round mouse deltas to ints; **keep null-action runs up to 3 steps** so idle inputs remain in-distribution; strip black episode-start frames; fix frame-delayed scroll/hotbar actions.

---

## 4. Deep Dive 2 — Kyutai Beyond Pixels (`arXiv:2612.07837`, Dec 2026) & StatePlay (`arXiv:2607.26754`)

**Core thesis:** Game dynamics live in a **tiny structured state space** (e.g., 117 floats for 2v2 Rocket League; ~30–100 features per agent in CS2/ViZDoom), whereas rendering pixels accounts for >95% of the compute. Grounding video world models in explicit game state unlocks orders-of-magnitude efficiency, inspectability, steerability, and imagination RL.

### The Three Architectures Compared (Rocket League 2v2 + ViZDoom FPS)

1. **VWM (Video World Model — pixels-only baseline, ~1.2B):** Flow-matching space-time DiT over MIRA's frozen DINOv3-L RAE latents. Suffers severe rollout drift below **~600M parameters**.
2. **SCWM (State-Centric World Model — modular):**
   - **State Transition Model ($w_T$, `13M–200M` params, Muon):** Predicts **normalized state deltas** ($s_{t+1} - s_t$) with **teacher forcing** (crucial ablation: Diffusion Forcing *hurts* state prediction `89.9 → 140.3 gFVD` because state tokens carry non-redundant information, unlike pixels!).
   - **Neural Renderer (~1B):** Renders frames from predicted states + recent context frames, using **continuous 3D coordinate RoPE** on key entity tokens (ego car + ball).
   - **Headline result:** A **31M** SCWM transition model matches a **1B** transition model on 30-second rollouts and beats a **618M** VWM (`gFID 9.59` vs `10.35`, `gFVD 89.9` vs `102.7`) using **105–218× fewer FLOPs** and running at **60 FPS (`8.5 ms`/step with CUDA graphs)**!
3. **DSWM (Dual-Stream World Model — joint end-to-end, ~1.2B):**
   - Two parallel streams — video (`width 1600`) and state (`width 512`, 7 entity tokens) — exchanging information via **mutual cross-attention in every block**.
   - **Key design choice (vs. StatePlay):** **Independent flow-matching noise levels** ($\tau_{\text{video}} \neq \tau_{\text{state}}$) per stream and per timestep (both noise levels embedded into every token). This unlocks **three modes from one model**:
     1. **Joint rollout:** Generate frames + states simultaneously (best overall model on **ViZDoom FPS**: `gFID 14.95` vs `15.60` SCWM vs `16.34` VWM, because first-person views tightly pin down ego state while state tracks off-screen entities!).
     2. **Neural renderer:** Teacher-force states → render video.
     3. **Streaming inverse renderer + uncertainty estimator:** Teacher-force video → sample 10 state rollouts. Samples cluster tightly on visible players and show **35× wider spread on occluded/off-screen players**, snapping back tight when they re-enter view!
   - **Semi-supervised superpower:** With states annotated on **only 10% of clips** (90% video-only), DSWM stays within **`0.4 gFID`** of 100%-paired training with identical state accuracy.

### Additional High-Leverage Findings from Beyond Pixels & StatePlay

- **GAN-finetuned frozen-encoder decoder halves gFID in 2 hours:** Keeping the frozen DINOv3-L encoder & world model completely untouched, fine-tuning only the RAE decoder with `L1 + LPIPS + hinge GAN (frozen DINOv3-S discriminator)` + Gaussian latent noise augmentation (`σ ≤ 0.5` so off-manifold rollout latents decode crisply!) cuts gFID in **half** (`9.62 → 4.70` RL, `15.60 → 7.38` ViZDoom) and cuts ViZDoom gFVD by **two-thirds** (`151.3 → 43.2`).
- **Self-Forcing on small SCWM transition models:** Fine-tuning a 93M–231M transition model on its own $k=20$ unrolled state predictions cuts state drift by **>2×** and brings action following to **99.2–100%**.
- **Measuring & Fixing Policy Bias with LLM State Simulators (`RoLeSynth` / `SynthZoo`):** Because state space is compact and legible, an LLM coding agent wrote a fast CPU rule-based simulator with diverse bot styles. Mixing real data (physics) + synthetic diverse state trajectories (behavior) eliminated single-bot kickoff bias (`85% → 3%`), cut worst-case cross-policy error by **5.8×**, and even taught the world model **brand-new actions (`MAGNET`, `HOVER`)** from state-only trajectories!
- **Training RL Agents in Imagination:** PPO trained entirely inside a `13M–52M` transition model transferred **zero-shot** to RocketSim and real ViZDoom (matching `983M` models for the same GPU-hours because fast small models perform far more rollouts!). Remaining bottleneck: sharp contact dynamics & rare events (ball hits, item pickups, frags).
- **StatePlay (`arXiv:2607.26754`) complement:** Uses a Mixture-of-Transformers (MoT) specifically targeting **HUD & rule mechanics** (HP reduction, cooldown meters, termination conditions), cutting normalized state L1 below `0.06` and boosting mechanics consistency by **+18.6%**.

---

## 5. Deep Dive 3 — Multiplayer & Multi-View World Models (WorldCast on CS2, MIRA, γ-World, Solaris)

Because VidyaGym already runs **10-agent simultaneous first-person CS2 Dust II**, multiplayer world modeling is a crown-jewel capability. Four 2026 architectures define the design space:

### A. WorldCast (`arXiv:2610.12412`, Oct 2026) — **Distributed Multiplayer on CS2**
The single most directly relevant paper for VidyaGym's CS2 environment:
- **Why naive joint multi-view generation breaks in FPS games:** Stacking 5–10 player views into one giant DiT scales quadratically in attention cost and still fails to place other players accurately (`0.056` player rendering rate for Solaris, `0.074` for frame concatenation on CS2!).
- **WorldCast's networked-game architecture (1 GPU per client, linear scaling 2–16 players @ 16+ FPS):**
  1. **Shared Player State → Camera-Aligned Player State Field ($\mathbf{F}_{n,f}^i$):** Each client projects other players' 3D world positions/facing/team/weapon/controls into its own camera frustum (gated by depth visibility), splats them with Gaussian kernels onto the DiT token grid, and injects them via a zero-initialized conv after block 2. **Result:** Player rendering rate jumps **>10×** (`0.056 → 0.817` bidirectional, **`0.897`** 4-step AR; **`0.830`** even with predicted positions!). Without camera alignment, it collapses back to `0.093`.
  2. **Shared Scene State (3D Memory Bank):** Clients publish latent blocks + camera poses + coarse predicted depth maps. Before generating the next block, a client back-projects its recent context, identifies uncovered pixels, and retrieves the single memory block from *any* client that best covers those missing pixels — prepended with **relative Plücker ray embeddings**. Keeps whole-round and 1-hour VBench rollouts visually consistent across clients!
  3. **Client State Model:** Lightweight causal transformer over generated latents + controls with three heads: **motion head** (frame-to-frame $\Delta p$), **place head** (map cell + offset), fused by a 50/50 complementary filter, plus a **coarse depth head**.
  4. **Foreground & Memory Loss Weighting:** Upweights flow-matching loss on pixels occupied by visible players (especially small distant players!) and memory-covered regions.

### B. MIRA (`arXiv:2607.05352`, Jul 2026) — **Representation Autoencoders + Tiled Multi-View**
- **Frozen DINOv3-L Multi-Layer RAE Codec:** Extracts intermediate + final DINOv3-L/16 features → single learned linear `2×2×2` patchifier bottleneck (`1024 → 32ch`, `32×32` spatial, `2×` temporal = `192×` compression) → factorized space-time ViT decoder trained with `L1 + LPIPS + DINO feature-consistency` using adaptive gradient-norm balancing (**no discriminator, no KL, deterministic latent**).
- **Tiled Views + Action Dropout:** Tiles all 4 player views along height so spatial attention naturally enforces cross-view consistency; **randomly drops individual players' action embeddings** during training so the world model doubles as an NPC policy for uncontrolled players!
- **Progressive Self-Distillation (PSD):** Shortcut/consistency objective (`v_θ(z_s, s, Δ)`) cuts inference to **1–2 steps** → **20 FPS** for a 5B model with multi-hour rollout stability.

### C. γ-World (`arXiv:2605.28816`, NVIDIA, May 2026) & Solaris (`arXiv:2602.22208`, NYU)
- **γ-World:** Replaces learned per-slot embeddings with parameter-free **Simplex Rotary Agent Encoding** (agents as regular simplex vertices in rotary space → permutation-symmetric, generalizes **2→4 players zero-shot!**) and replaces $O(N^2)$ cross-agent attention with $O(N)$ **Sparse Hub Attention** (learnable hub tokens mediate agent communication), running at **24 FPS**.
- **Solaris:** Proves the value of **staged single-player pretraining → multiplayer fine-tuning**, and introduces **Checkpointed Self Forcing** (recomputing only final sliding-window gradients to reduce Self-Forcing memory from $O(L_t \cdot L_s)$ to $O(L_t)$).

---

## 6. Cross-Cutting Engineering Lessons (What Actually Matters)

### 1. Codec Choice Is the #1 Architectural Lever
| Codec Family | Compression | Pros | Cons | Best Fit for VidyaGym |
|---|---|---|---|---|
| **MIRA / Beyond Pixels RAE** (Frozen DINOv3-L + linear `32ch` bottleneck + optional GAN decoder) | `192×` (`2×32×32`) | Zero encoder training cost; semantically rich latents resist rollout drift; 2h GAN decoder polish halves gFID | Requires DINOv3 weights; `2×` temporal compression | **Best default for state-grounded & multi-view world models** |
| **WDDQ-AE (`c32`)** (`4×32×32` + causal pixel diffusion decoder) | **`384×`** (`4×32×32`) | Trains completely from scratch in `<16h`; sharpest high-res details at tiny latent size; zero pretrained bias | 8-step decoder adds per-frame decode latency | **Best default for pure-pixel from-scratch world models** |
| **Dreamer 4 MAE Tokenizer** | Continuous patches | Fast decoding; battle-tested for imagination RL | Less sharp than diffusion/GAN decoders | Best when training pure latent RL policies |

### 2. Long-Horizon Rollout Stability & Real-Time Sampling
- **For pixel/latent streams:** Pair **Diffusion Forcing** (or **WDDQ separable masked prediction**) during pretraining with **Self Forcing** (or **Shortcut Forcing / PSD** to 2–4 steps) + **rolling KV cache** to eliminate exposure bias and hit `10–25 FPS`.
- **For explicit state streams (`Beyond Pixels`):** Use **relative deltas (`s_{t+1} - s_t`) + Teacher Forcing**, then apply a short **Self-Forcing rollout fine-tune** ($k=8..20$) — do **not** apply Diffusion Forcing to non-redundant state tokens.
- **For small-object fidelity (FPS enemies, projectiles, items):** Adopt **WorldCast's foreground loss weighting** ($\alpha_k > 1$ on small visible entities) — uniform MSE underweights a 6-pixel distant enemy on Dust II!

### 3. Data Diversity Beats Raw Hours
Every major 2026 paper (`MIRA`, `Beyond Pixels`, `GameFactory`, `WDDQ`) emphasizes the same trap: **training solely on one scripted/RL policy bakes that policy's habits into the world's physics**.
With VidyaGym, we can prevent policy bias **at collection time**:
- **Policy mixture per episode/round:**
  - `40%` strong scripted teacher (`teacher.py`) — covers combat, objectives, buying, abilities, late-game states.
  - `25%` ε-noisy / perturbed teacher (random action jitter, varied routes/loadouts/aim speeds) — breaks deterministic path/kickoff correlations.
  - `20%` diverse RL checkpoints (early, mid, late `vidyagym train` policies) + asymmetric matchups (`teacher vs idle`, `teacher vs random`, `teacher vs teacher`).
  - `15%` structured exploration & short null-action runs (WDDQ Appendix D: include 1–3 step idle runs so standing still is in-distribution; GameFactory: randomized movement/camera sweeps covering unused map geometry).
- **Exact recording hygiene:**
  - Record at **10–20 Hz** (`ticks_per_step = 4` or `8` in CS2 → 8–16 Hz so muzzle flashes, tracers, and smooth camera motion are captured cleanly!).
  - Store **unrounded floating-point mouse/aim actions** alongside discrete controls, full structured `state`, `privileged` 3D coordinates/poses, and `events`.
  - Strip dark/black reset transition frames before saving chunks.

### 4. Evaluation Beyond FVD/PSNR (Closed-Loop Advantage!)
Standard `PSNR/SSIM` penalize valid stochastic futures; standard `FVD` misses broken physics and ignored actions. VidyaGym should ship a **5-axis world-model benchmark**:
1. **Visual Quality & Horizon Drift:** `rFID / gFID`, `gFVD` at `1s / 5s / 15s / 30s`, `DINO drift`, and WDDQ's **`Revisit-LPIPS`** (measuring 3D memory when returning to previously seen locations).
2. **Action Controllability (`ARR` / IDM F1):** Train a lightweight Inverse Dynamics Model (IDM) on real VidyaGym trajectories and score generated rollouts on macro-`F1` per discrete control + `L1` error for continuous aim/mouse (MineWorld / WDDQ / MIRA protocol).
3. **Physical & Mechanics Fidelity:** State-prediction RMSE (`Beyond Pixels`), HUD/mechanics consistency (`StatePlay` — does HP drop on hit, ammo drop on fire, money drop on buy?), and entity rendering precision/recall (`WorldCast` `Rendered` / `Unmatched` rates).
4. **Cross-View Consistency (for N-POV like CS2 10-POV):** Simultaneous multi-view geometric agreement (`Mat. Pix`, `LoFTR Inliers`, `RotErr`) and synchronized event alignment (shots/deaths/explosions visible across views at the same tick).
5. **Closed-Loop Imagination-to-Real Transfer (VidyaGym's killer metric):** Train a PPO policy inside the world model and evaluate it **zero-shot inside the real VidyaGym game engine** (`vidyagym.make(...)`)!

---

## 7. Clean Implementation Blueprint for VidyaGym

> **Detailed Architecture Spec:** For the full, ready-to-implement **Dreamer 4 × Beyond Pixels × WDDQ** engineering design (exact `x`-prediction Shortcut Forcing equations, one-way agent-token attention mask, `symexp`-twohot MTP + PMPO imagination RL, DINOv3-L RAE tokenizer, `S0/S1/S2` single-GPU Modal budgets, module layout, and gated milestones M0–M4), see **[`DREAMER4_WORLD_MODEL.md`](./DREAMER4_WORLD_MODEL.md)**.

To keep the core library lean and avoid premature bloat, build this in **three small, clean, composable modules** (starting in `vidyagym/train/wm/` under an optional `vidyagym[wm]` extra):

### Step 1 — Standardized Trajectory Collector (`vidyagym collect` / `examples/world_model/collect.py`)
A clean, game-agnostic collector that works on **any** `vidyagym.make("<id>/<task>")` environment (1-POV or N-POV) and writes sharded **WebDataset / Zarr / safetensors + MP4** episodes:
- **Per-step aligned fields:**
  - `frames`: `(T, N, H, W, 3)` uint8 RGB (compressed lossless/high-CRF MP4 or chunked zarr)
  - `actions`: canonical dict/tensor (continuous floats + discrete ints, exact pre-step commands)
  - `state`: `(T, N, D_state)` structured observation vector (HP, ammo, money, score, alive, timers)
  - `privileged`: `(T, N, D_priv)` 3D positions `(x, y, z)`, view `(yaw, pitch)`, entity poses/visibility (optional, for SCWM/DSWM/WorldCast & physics evaluation)
  - `events`, `rewards`, `terminated`, `episode_meta` (game fingerprint, seed, policy tag, Hz)
- **Built-in policy mixer** (`--mix teacher:0.4,noisy_teacher:0.25,random:0.2,idle:0.15`) so datasets are immediately debiased.
- **Target starter dataset (fast to collect on 1–4 Modal L4s):**
  - **CS2 Dust II (`8–16 Hz`, `ticks_per_step=4..8`, archived at `640×360` MP4; trained at `512×288` S1 / `640×360` S2):** 50k–200k frames (single-POV at `~6–10 FPS` or 10-POV synchronized!) — ~2–6 GPU-hours on Modal L4!
  - **Risk of Rain 2 (`10–15 Hz`):** 50k–100k frames across diverse stages/survivors — ~2–4 GPU-hours!
  - **Balatro (turn-based):** State-action-frame transitions — ~30 minutes!

### Step 2 — Two Complementary Reference World Models (Choose One First, Keep Both Clean)

#### Option A (Recommended First — Highest Leverage & Fastest Iteration): **Beyond-Pixels SCWM + RAE Renderer**
*Directly exploits VidyaGym's unique `(pixels + structured state + privileged 3D)` superpower:*
1. **Stage 1 — Fast State Dynamics Model (`~15M–30M` params, Muon, `<1–2 GPU-hrs` on 1× H100/L4):**
   - Predicts normalized state deltas $\Delta s_t$ + reward/done from `(s_{≤t}, a_{≤t})` with Teacher Forcing + brief Self-Forcing fine-tune ($k=8..16$).
   - Immediately gives a **60+ FPS learned simulator** for **PPO-in-imagination → zero-shot transfer to real CS2 / RoR2**!
2. **Stage 2 — State-Grounded Neural Renderer (Frozen DINOv3-L RAE + Flow-Matching DiT with 3D Coordinate RoPE, `~12–24 GPU-hrs` on 1× H100/H200):**
   - Uses frozen DINOv3-L multi-layer features + learned linear `32ch` bottleneck (`MIRA` / `Beyond Pixels` codec) so we never burn compute training an image encoder from scratch.
   - Injects entity state tokens with continuous 3D coordinate RoPE (`ego + visible enemies/targets`) + WorldCast-style foreground loss weighting on small targets.
   - Optional 2-hour **GAN-finetuned decoder** polish to halve gFID.
   - *Natural extension:* Upgrade to **DSWM** (independent per-stream noise levels) so the same model also runs as a **streaming inverse renderer** & **10%-paired semi-supervised trainer**, or add **WorldCast's camera-aligned player state field** for **10-player CS2**!

#### Option B (Pure-Pixel Baseline — Zero Privileged State Needed): **WDDQ-Lite**
*Proves VidyaGym trains strong pixel-only world models from scratch on ANY game with zero state hooks:*
1. **Stage 1 — `WDDQ-AE c32` (`4×32×32`, 32ch + causal HDiT pixel diffusion decoder):** Scaled cleanly for `512×288` or `640×360` (`~6–14h` on 1× H100/GH200).
2. **Stage 2 — Separable World Model:** 50% tube-masked causal **Gated DeltaNet** next-latent predictor + detached spatial-only rectified-flow diffuser, trained with **NorMuon** + zero-latency chunk resampling (`~8–16h` on 1× H100/GH200).

### Step 3 — Closed-Loop World Model Eval Suite (`examples/world_model/eval.py`)
- Computes `gFID / gFVD` vs rollout horizon (`1s → 30s`), `Revisit-LPIPS`, **IDM Action Controllability (`F1` + mouse `L1`)**, **State/HUD Mechanics RMSE**, **interactive playable browser/CLI loop** (drive the world model live with WASD + mouse!), and **Imagination-to-Real RL transfer** back inside `vidyagym.make(...)`.

---

## 8. Recommended Rollout Order Before Release

1. **Build the clean `collect.py` trajectory exporter** + collect a sharp **8–16 Hz** mixed-policy dataset on **CS2 Dust II** (or **RoR2** — note CS2 Dust II has iconic comparability to DIAMOND & WorldCast, plus optional 10-POV!).
2. **Train Option A Stage 1 (`~25M` Beyond-Pixels state transition model)** first — takes **<2 hours** on 1 GPU, immediately validates data quality, action controllability, policy bias, and **imagination-to-real RL transfer**.
3. **Train either Option A Stage 2 (DINOv3-RAE Neural Renderer / DSWM)** or **Option B (WDDQ-Lite pixel world model)** on a single Modal H100/H200/B200 in **<24 hours** (~$50–$100), export side-by-side `Real VidyaGym Engine vs. World Model` interactive rollout videos, and publish the dataset + weights + eval table alongside the VidyaGym release!

---

## References

- **Beyond Pixels:** A. Liao, V. Volhejn, A. Royer (Kyutai), *Beyond Pixels: Grounding Video World Models with State-Centric Information*, `arXiv:2612.07837` (Dec 2026) — [blog](https://kyutai.org/beyondpixels/) · [code](https://github.com/kyutai-labs/beyondpixels)
- **WDDQ:** J. Xiong, Y. Shen, I. Lourentzou (UIUC PLAN Lab), *Training Expressive Video Diffusion World Models from Scratch in Under 50 GPU Hours*, `arXiv:2612.06312` (Dec 2026) — [code](https://github.com/Shandelier/WDDQ) · [weights](https://huggingface.co/PLAN-Lab/WDDQ)
- **WorldCast:** *WorldCast: Distributed Multiplayer World Models*, `arXiv:2610.12412` (Oct 2026)
- **MIRA:** A. Hu et al. (General Intuition, Kyutai, Epic Games), *Multiplayer Interactive World Models with Representation Autoencoders*, `arXiv:2607.05352` (Jul 2026) — [code](https://github.com/mira-wm/mira)
- **StatePlay:** Z. Lin et al., *StatePlay: State-Aware Game World Models for Mechanics-Consistent Generation*, `arXiv:2607.26754` (Jul 2026)
- **γ-World:** NVIDIA, *Gamma-World: Generative Multi-Agent World Modeling Beyond Two Players*, `arXiv:2605.28816` (May 2026)
- **MultiWorld:** *MultiWorld: Scalable Multi-Agent Multi-View Video World Models*, `arXiv:2604.18564` (Apr 2026)
- **ActionParty:** *ActionParty: Multi-Subject Action Binding in Generative Video Games*, `arXiv:2604.02330` (Apr 2026)
- **Solaris:** G. Savva et al. (NYU VisionX), *Solaris: Building a Multiplayer Video World Model in Minecraft*, `arXiv:2602.22208` (Feb 2026)
- **Dreamer 4:** D. Hafner, W. Yan, T. Lillicrap, *Training Agents Inside of Scalable World Models*, `arXiv:2509.24527` (Sep 2025)
- **Matrix-Game 2.0:** X. He et al. (SkyworkAI), *Matrix-Game 2.0: An Open-Source, Real-Time, and Streaming Interactive World Model*, `arXiv:2508.13009` (Aug 2025 / Sep 2026)
- **Yan:** Tencent, *Yan: Foundational Interactive Video Generation*, `arXiv:2508.08601` (Aug 2025)
- **Yume:** X. Mao et al., *Yume: An Interactive World Generation Model*, `arXiv:2507.17744` (Jul 2025)
- **Self Forcing:** X. Huang et al., *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*, `arXiv:2506.08009` (Jun 2025)
- **WorldMem:** *WorldMem: Long-term Consistent World Simulation with Memory*, `arXiv:2504.12369` (Apr 2025)
- **MineWorld:** *MineWorld: a Real-Time and Open-Source Interactive World Model on Minecraft*, `arXiv:2504.08388` (Apr 2025)
- **GameFactory:** J. Yu et al., *GameFactory: Creating New Games with Generative Interactive Videos*, `arXiv:2501.08325` (Jan 2025)
- **WHAM / Muse:** A. Kanervisto et al. (Microsoft Research), *World and Human Action Models towards Gameplay Ideation*, Nature (2025)
- **GameNGen:** D. Valevski et al. (Google), *Diffusion Models Are Real-Time Game Engines*, `arXiv:2408.14837` (Aug 2024)
- **DIAMOND:** E. Alonso et al., *Diffusion for World Modeling: Visual Details Matter in Atari*, NeurIPS / `arXiv:2405.12399` (May 2024)
