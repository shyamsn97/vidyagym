# Interactive Game World Model Architectures (2025–Dec 2026): Math, Comparison & Pseudocode

*A first-principles engineering guide comparing every major interactive world-model architecture — from the ~100-line **Diffusion Forcing** baseline to **WDDQ** (Gated DeltaNet + spatial-only diffuser), **Dreamer 4** (Shortcut Forcing + Imagination RL), **Beyond Pixels** (SCWM/DSWM), and the 2026 **Long-Context Memory** frontier (**Memory Forcing**, **ReWorld**, **Matrix-Game 3.0**, **FramePack**, **Self Forcing / Context Forcing**) — plus a concrete recommended hybrid for VidyaGym.*

---

## 1. Master Comparison Matrix

Every interactive world model has to solve **four coupled problems**:
1. **Visual compression:** How do raw `640×360` frames become compact latents \(z_t\)?
2. **Temporal dynamics & memory:** How does the model predict \(z_t\) from \((z_{<t}, a_{<t})\) over 10 seconds to 1 hour without forgetting rooms or running out of VRAM?
3. **Distribution matching & fast sampling:** How does it turn noisy/blurry predictions into crisp video in 1–10 steps without compounding rollout drift (*exposure bias*)?
4. **Control & RL utility:** How accurately does it follow keyboard/mouse inputs, and can you train RL agents inside it?

| Architecture | Paper (Date) | Temporal Memory | Denoising / Training Objective | Sampling Steps | Long-Horizon Memory | Train from Scratch? | Best Use Case |
|---|---|---|---|---|---|---|---|
| **1. Diffusion Forcing (DF)** | Chen et al. (`2407.01392`) | Sliding causal KV cache | Single Flow-Matching MSE with independent per-frame \(\tau_t \sim U[0,1]\) | 16–32 Euler | Short (~5–15s); drifts without history noise | Medium | Simplest baseline (~150 LOC) & Stage-1 pretraining for pretrained DiTs |
| **2. WDDQ** | UIUC PLAN Lab (`2612.06312`, Dec 2026) | **Gated DeltaNet** (linear RNN, \(O(1)\) RAM) | **Decoupled:** 50%-masked Predictor (plain MSE) \(\xrightarrow{\text{detach}}\) Spatial-only Flow Diffuser | 10 spatial-only steps + 8-step pixel AE | Medium-Long (~25–60s smooth state, no exact loop closure) | **Best** (`<40h` on 1× GH200 @ `640×360`) | Cleanest, fastest **from-scratch** sharp pixel world model |
| **3. Dreamer 4** *(current `vidyagym/train/wm`)* | Hafner et al. (`2509.24527`, Sep 2025) | 1-in-4 causal temporal GQA + rolling KV cache | **x-pred Shortcut Forcing** (flow + power-of-2 bootstrap) + MTP BC + **PMPO Imagination RL** | **4 Euler steps** (native, no separate distill) | Short (~12–64 chunks) | Yes (slow to get sharp pixels on small data) | **RL in imagination** (compact model + built-in actor/critic/reward) |
| **4. Beyond Pixels (SCWM / DSWM)** | Kyutai (`2612.07837`, Dec 2026) | Causal Transformer on **structured state** + neural renderer (or dual-stream) | **SCWM:** Teacher-forced \(\Delta s\) MSE + RAE renderer (3D Coord-RoPE)<br>**DSWM:** Dual-stream Flow Matching with \(\tau_{\text{vid}} \neq \tau_{\text{state}}\) | SCWM dynamics: **1 step** (60 FPS); Renderer: 4–16 steps | High for physics (30s+ state accuracy); renderer uses recent frames + state | SCWM state model: **<2h**! Renderer uses frozen DINOv3-L | Fast **physics + RL** (`100–200×` fewer FLOPs) & uncertainty/inverse rendering |
| **5. Memory Forcing** | `2610.11756` (Oct 2026) | **3-Bank KV Cache** (`[Sink \| Archive \| Working]`) + **Bank-aware RoPE** | Rolling Forcing + Self Forcing + DMD on `Wan2.2-5B` | **4 steps** | **60s+ mid-horizon recall** (zero pose needed!) | Fine-tunes pretrained `Wan2.1/2.2` | Pose-free long-horizon video streaming |
| **6. ReWorld / Matrix-Game 3.0** | `2608.23565` / `2604.08995` (2026) | **Pose-Indexed Landmark Bank** + Sink + Recent Window + **MRoPE / Plücker rays** | Causal DF + **Mixed Per-Head Windows + Chunk Drop** (ReWorld) or **Error Buffer** (MG 3.0) + 4-step DMD LoRA | **4 steps** (`40 FPS` @ 720p) | **Minutes to 1 hour** exact 3D room revisit! | Fine-tunes pretrained `Wan2.2-5B` | **Best interactive 3D game simulator** when camera pose `(x,y,z,yaw,pitch)` is known |
| **7. FramePack** | Zhang et al. (`2504.12626`, Apr 2025) | Exponentially compressed older frames (\(\phi(F_i) = L_f / \lambda^i\)) | Standard next-section video diffusion | 10–25 steps | Bounded token budget even as \(T \to \infty\) | Fine-tunes pretrained video DiT | Simple constant-VRAM drop-in history compression |

---

## 2. Shared Notation & Flow Matching Primer

Every modern visual world model (all 7 above) operates on **compressed latent frames** \(z_1, \dots, z_T \in \mathbb{R}^{S \times D_z}\) (e.g. from `Wan2.2` VAE or `WDDQ-AE`) and uses **Rectified Flow / Flow Matching** to map Gaussian noise \(\varepsilon \sim \mathcal{N}(0, I)\) to a clean latent \(z_1\):

$$\text{Linear interpolation (signal level } \tau \in [0, 1]\text{):} \qquad z^\tau = (1 - \tau)\,\varepsilon + \tau\,z_1$$

*(Note: some papers use noise level \(t = 1 - \tau \in [0, 1]\) where \(z_t = t\,\varepsilon + (1-t)\,z_1\). We stick to Dreamer 4's signal convention \(\tau=0\) = pure noise, \(\tau=1\) = clean data so every equation below is directly comparable.)*

The exact ground-truth velocity from noise \(\varepsilon\) to data \(z_1\) is:
$$v^* = \frac{dz^\tau}{d\tau} = z_1 - \varepsilon$$

Two equivalent parameterizations exist:
- **\(v\)-prediction** (DF, WDDQ, ReWorld, Matrix-Game 3.0): network predicts \(\hat{v}_\theta(z^\tau, \tau)\), loss is \(\|\hat{v}_\theta - (z_1 - \varepsilon)\|_2^2\).
- **\(x\)-prediction** (Dreamer 4): network predicts clean latent \(\hat{z}_1 = f_\theta(z^\tau, \tau)\), loss is \(w(\tau)\|\hat{z}_1 - z_1\|_2^2\), and the implied velocity is:
  $$\hat{v} = \frac{\hat{z}_1 - z^\tau}{1 - \tau}$$
  *Why \(x\)-prediction helps high-dim latents:* at \(\tau \approx 0\) (high noise), predicting a clean denoised manifold point \(\hat{z}_1\) prevents high-frequency error blowup compared to predicting unbounded noise/velocity.

---

## 3. Architecture 1 — Pure Diffusion Forcing (DF) Causal DiT

### Core Idea
Diffusion Forcing (Chen et al., `2407.01392`) is the **simplest possible causal video world model** (~150 lines of PyTorch). Instead of sharing one noise level \(\tau\) across the whole clip, **each frame \(t\) gets its own independent random signal level \(\tau_t \sim \text{Uniform}[0, 1]\)**:

- During training, the transformer sees past frames at *mixed* noise levels (some nearly clean \(\tau_{t'} \approx 0.95\), some noisy \(\tau_{t'} \approx 0.3\)) and denoises every frame \(t\) causally in parallel in one forward pass.
- At inference, past frames are held nearly clean (\(\tau_{\text{ctx}} = 0.90\text{–}1.0\)) in a KV cache, while the single new frame \(z_t\) is denoised from \(\tau=0 \to 1\) over \(K\) Euler steps (e.g. `K = 16`).

### Math
For a sequence of clean latents \(z_{1:T}\) and causally shifted actions \(a_{0:T-1}\):
$$\tau_t \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}[0, 1], \qquad z_t^{\tau_t} = (1 - \tau_t)\varepsilon_t + \tau_t z_t$$
$$\mathcal{L}_{\text{DF}}(\theta) = \mathbb{E}_{z, a, \varepsilon, \tau}\!\left[\frac{1}{T}\sum_{t=1}^{T} \left\| v_\theta\!\left(z_{\le t}^{\tau_{\le t}},\, \tau_{\le t},\, a_{<t}\right)_t - (z_t - \varepsilon_t) \right\|_2^2 \right]$$

### Pseudocode
```python
def train_step_diffusion_forcing(dit, z_clean, actions):
    # z_clean: (B, T, S, D_z), actions: (B, T, D_a) aligned so actions[:, t-1] -> z[:, t]
    B, T = z_clean.shape[:2]
    eps = torch.randn_like(z_clean)
    tau = torch.rand(B, T, device=z_clean.device)          # independent noise per frame!
    z_noisy = (1.0 - tau[:, :, None, None]) * eps + tau[:, :, None, None] * z_clean

    # Single causal forward pass across all T frames simultaneously
    v_pred = dit(z_noisy, tau=tau, actions=shift_right(actions))
    loss = F.mse_loss(v_pred, z_clean - eps)
    return loss

@torch.no_grad()
def sample_next_frame_df(dit, kv_cache, action_prev, k_steps=16, tau_ctx=0.95):
    z = torch.randn(B, 1, S, D_z, device=device)
    dt = 1.0 / k_steps
    for i in range(k_steps):
        tau = torch.full((B, 1), i * dt, device=device)
        v = dit(z, tau=tau, actions=action_prev, kv_cache=kv_cache, commit=False)
        z = z + dt * v
    # Commit lightly-noised frame to KV cache (noise aug reduces rollout drift)
    z_ctx = tau_ctx * z + (1.0 - tau_ctx) * torch.randn_like(z)
    dit(z_ctx, tau=torch.full((B, 1), tau_ctx), actions=action_prev, kv_cache=kv_cache, commit=True)
    return z
```

### Tradeoffs
- **Pros:** Dead simple (1 loss, 0 hyperparameters to blow up), supports variable rollout schedules, ideal Stage-1 recipe when fine-tuning a pretrained video DiT (`Wan2.2-5B` + LoRA).
- **Cons:** Slow at inference (`16–32` full spatiotemporal passes per frame) unless distilled; quadratic \(O(T^2)\) temporal attention forgets everything outside its sliding window; suffers exposure bias on long rollouts unless paired with Self Forcing or an Error Buffer.

---

## 4. Architecture 2 — WDDQ: Separable Masked Gated-DeltaNet Predictor + Spatial-Only Diffuser

**Paper:** *World Diffusion Done Quick* (UIUC PLAN Lab, `arXiv:2612.06312`, Dec 2026) · [project page](https://plan-lab.github.io/projects/wddq/)

### Core Idea
Why do standard video diffusion world models take 1,000+ GPU hours? Because they force one giant spatiotemporal transformer to do **two completely different jobs at the same time**: (1) remember temporal physics across 100+ frames, and (2) run 10–30 denoising passes to paint crisp spatial textures.

**WDDQ completely decouples them into two tiny, specialized networks with `detach()` in between:**
1. **Masked Causal Predictor \(P_\phi\) (runs ONCE per frame):** Alternates **Spatial Self-Attention** + **Temporal Gated DeltaNet** (a fast linear RNN with \(O(1)\) constant memory!). During training, drops **50% of spatial tokens** across the whole sequence (VideoMAE tube masking) and predicts the next latent \(\hat{z}_t\) using **plain MSE**.
2. **Spatial-Only Rectified Flow Diffuser \(D_\psi\) (NO temporal layers!):** Takes `concat(stop_grad(ẑ_t), z_t^σ)` and denoises a **single frame** in 10 ultra-fast spatial-only Euler steps. Because \(P_\phi\) received 50%-masked inputs during training, \(\hat{z}_t\) is deliberately imperfect — teaching \(D_\psi\) to fix blurry/drifted predictions at rollout time **without needing Self Forcing or Shortcut bootstrapping!**

### Exact Math

#### A. Temporal Memory: Gated DeltaNet (Linear RNN with Matrix State)
For each spatial patch index \(p \in \{1,\dots,S\}\), instead of storing an \(O(T)\) KV cache, Gated DeltaNet maintains a **fixed-size fast-weight memory matrix** \(M_t^{(p)} \in \mathbb{R}^{d_k \times d_v}\):

$$M_t = \alpha_t\, M_{t-1}\!\left(I - \beta_t\, k_t k_t^\top\right) + \beta_t\, v_t k_t^\top, \qquad o_t = M_t\, q_t$$

where \(\alpha_t \in (0, 1)\) is a learned decay gate (forgetting stale state), \(\beta_t \in (0, 2)\) is a learned write strength, and \((I - \beta_t k_t k_t^\top)\) is the **Householder / Delta-rule erasure** that selectively overwrites the old value associated with key \(k_t\) before writing \(v_t\)!
- **Training:** Chunkwise parallel matmuls (via `flash-linear-attention` / FlashGDN), scales linearly \(O(T)\) across **128-chunk (~25s) sequences** on 1 GPU.
- **Inference:** Exact \(O(1)\) memory per step (just carry `M_t`, zero growing KV cache!).

#### B. Decoupled Training Losses (Zero Train–Test Mask Gap!)
Let \(m \in \{0, 1\}^S\) be a tube mask dropping 50% of spatial patches across all \(T\) frames:
$$\hat{z}_{1:T} = P_\phi\!\left(\text{mask}(z_{0:T-1}, m),\, a_{0:T-1}\right)$$
$$\mathcal{L}_{\text{pred}}(\phi) = \frac{1}{T}\sum_{t=1}^{T} \left\| \hat{z}_t - z_t \right\|_2^2$$

Now **detach** \(\hat{z}_t\) and train the **spatial-only** rectified-flow diffuser \(D_\psi\) frame-by-frame:
$$\sigma_t \sim \text{LogitNormal}(0, 1), \qquad z_t^{\sigma_t} = (1 - \sigma_t)\,\varepsilon_t + \sigma_t\,z_t$$
$$\mathcal{L}_{\text{diff}}(\psi) = \frac{1}{T}\sum_{t=1}^{T} \left\| D_\psi\!\left(\text{concat}\!\left[z_t^{\sigma_t},\, \operatorname{sg}(\hat{z}_t)\right],\, \sigma_t,\, a_{t-1}\right) - (z_t - \varepsilon_t) \right\|_2^2$$

*Why `detach()` eliminates the masking train–test gap:* During training \(P_\phi\) drops 50% of tokens and re-inserts mask tokens only in the last 4 layers; at inference \(P_\phi\) runs unmasked (100% of tokens). Because only the final latent prediction \(\hat{z}_t\) (not intermediate hidden states) crosses into \(D_\psi\), unmasked \(\hat{z}_t\) at inference is strictly *cleaner* than masked \(\hat{z}_t\) during training!

#### C. Zero-Latency Chunk Resampling (Fixed Noise \(\varepsilon\))
With a `4×` temporal VAE, each latent \(z_t\) represents 4 video frames \((x_{4t}, x_{4t+1}, x_{4t+2}, x_{4t+3})\). Normally you'd wait 4 actions before predicting \(z_t\) (3 frames of lag!). WDDQ eliminates this lag cleanly:
- Sample **one fixed noise vector \(\varepsilon \sim \mathcal{N}(0, I)\)** at the start of the 4-frame chunk.
- As each single action \(a_{4t+i}\) arrives (\(i = 0, 1, 2, 3\)):
  1. Right-pad the future intra-chunk actions with `null_action`.
  2. Run `z_hat = Predictor(state_prev, padded_actions)` (WITHOUT mutating `state_prev` yet!).
  3. Denoise `z_tmp = SpatialDiffuser(eps, z_hat)` starting from the **exact same \(\varepsilon\)** → stable visual continuity across frames \(i=0,1,2,3\).
  4. Decode frame \(x_{4t+i}\) with the causal pixel diffusion decoder conditioned on `(z_tmp, x_{4t+i-1}, i)`.
- Only after \(i = 3\) (all 4 real actions arrived) do you commit `z_tmp` to advance the Gated DeltaNet recurrent state `M_t`!

### Pseudocode
```python
def train_step_wddq(predictor, diffuser, z_clean, actions):
    # z_clean: (B, T, S=240, D_z=32), actions: (B, T, 4, D_a)
    B, T, S, D = z_clean.shape

    # 1. Tube-mask 50% of spatial tokens identically across all T steps (halves FLOPs & VRAM!)
    keep_idx = torch.randperm(S, device=z_clean.device)[: S // 2]
    # Predictor: 24 blocks of [SpatialAttn(S/2) -> TemporalGatedDeltaNet(T)] + reinsert masks + 4 SpatialAttn
    z_hat = predictor(z_clean[:, :-1], actions[:, :-1], keep_idx=keep_idx)   # (B, T-1, S, D)
    loss_pred = F.mse_loss(z_hat, z_clean[:, 1:])

    # 2. Spatial-Only Rectified Flow Diffuser (ZERO temporal layers -> flatten B*(T-1)!)
    z_target = z_clean[:, 1:].reshape(-1, S, D)
    z_cond   = z_hat.detach().reshape(-1, S, D)                              # stop-gradient boundary!
    eps      = torch.randn_like(z_target)
    sigma    = torch.sigmoid(torch.randn(z_target.shape[0], 1, 1, device=z_clean.device))
    z_noisy  = (1.0 - sigma) * eps + sigma * z_target

    v_pred    = diffuser(torch.cat([z_noisy, z_cond], dim=-1), sigma=sigma, action=actions[:, :-1].reshape(-1, 4, -1))
    loss_diff = F.mse_loss(v_pred, z_target - eps)

    return loss_pred + loss_diff

@torch.no_grad()
def step_wddq_zero_latency(predictor, diffuser, ae_dec, gdn_state, prev_z, prev_rgb, chunk_actions_so_far, fixed_eps):
    # chunk_actions_so_far has length i+1 in {1, 2, 3, 4}; right-pad remaining slots with NULL
    i = len(chunk_actions_so_far) - 1
    padded_act = pad_with_null(chunk_actions_so_far, target_len=4)

    # Peek next latent WITHOUT committing gdn_state until i == 3
    z_hat, next_gdn_state = predictor.step(prev_z, padded_act, gdn_state)

    # 10 ultra-fast spatial-only Euler steps starting from the SAME fixed_eps
    z = fixed_eps.clone()
    for k in range(10):
        sig = k / 10.0
        v = diffuser(torch.cat([z, z_hat], dim=-1), sigma=sig, action=padded_act)
        z = z + 0.1 * v

    rgb = ae_dec.decode_frame(z, prev_rgb=prev_rgb, intra_idx=i)
    if i == 3:
        return rgb, next_gdn_state, z    # commit chunk to recurrent state!
    return rgb, gdn_state, prev_z        # keep old state until chunk finishes
```

### Tradeoffs
- **Pros:** **Simplest high-performance from-scratch architecture in 2026**; two totally decoupled plain MSE losses; `O(1)` memory Gated DeltaNet handles 25–60s natively; zero masking train–test gap; zero-latency temporal compression; runs `<40h` on 1 GPU to crisp `640×360`.
- **Cons:** Needs ultra-compressed latents (`32 ch` vs `Wan2.2`'s `192 ch` — either train `WDDQ-AE c32` in ~12h or add a learned linear `192→32` bottleneck); Gated DeltaNet's finite matrix state smoothly decays over time, so it cannot do *exact* 10-minute 3D room loop closure without an external pose-indexed landmark bank.

---

## 5. Architecture 3 — Dreamer 4: Unified x-Prediction Shortcut Forcing + Imagination RL

**Paper:** *Training Agents Inside of Scalable World Models* (Hafner et al., `arXiv:2509.24527`) · **Currently implemented in `vidyagym/train/wm/`**

### Core Idea
Dreamer 4 builds a **single unified axial transformer** that serves simultaneously as a **4-step world model** *and* an **RL policy/value/reward backbone**:
- **Shortcut Forcing** distills 64-step flow matching into `K = 4` Euler steps *during pretraining* (no separate distillation phase).
- **One-way Agent Mask:** Dedicated `agent` tokens attend to all world tokens (`latent + state + action + register`), while world tokens are masked from attending to `agent` tokens — preventing policy/value gradients from distorting physics.
- **Imagination RL (Phase 4):** Freezes the world model, rolls out `H = 16` latent steps at `K = 4` steps/frame inside GPU memory, computes TD(\(\lambda\)) returns via `SymexpTwohot`, and updates the policy with sign-only **PMPO** regularized toward the Phase-3 behavioral cloning prior.

### Exact Math

#### A. Shortcut Forcing (Eq. 6–8)
On 75% of each batch (\(d = d_{\min} = 1/K_{\max}\)), standard ramp-weighted **\(x\)-prediction flow matching**:
$$\mathcal{L}_{\text{flow}} = \mathbb{E}\!\left[ (0.9\,\tau + 0.1)\,\|\hat{z}_1(z^\tau, \tau, d_{\min}) - z_1\|_2^2 \right]$$

On 25% of each batch (\(d \in \{2/K_{\max}, \dots, 1\}\)), **two stop-gradient half-steps of size \(d/2\)** bootstrap a single big step of size \(d\):
$$b' = \frac{\hat{z}_1(z^\tau, \tau, d/2) - z^\tau}{1 - \tau}, \qquad z_{\text{mid}} = z^\tau + \tfrac{d}{2}\,b', \qquad b'' = \frac{\hat{z}_1(z_{\text{mid}}, \tau + d/2, d/2) - z_{\text{mid}}}{1 - (\tau + d/2)}$$
$$v_{\text{target}} = \operatorname{sg}\!\left(\frac{b' + b''}{2}\right), \qquad \mathcal{L}_{\text{boot}} = \mathbb{E}\!\left[ (0.9\,\tau + 0.1)\,(1 - \tau)^2 \left\| \frac{\hat{z}_1(z^\tau, \tau, d) - z^\tau}{1 - \tau} - v_{\text{target}} \right\|_2^2 \right]$$

*(Critical implementation bug guard we discovered in M0: normalize `flow` and `boot` with separate EMA RMS trackers **floored at `min_rms = 1.0`** and weighted by batch fraction `0.75 / 0.25`; an unfloored `rms_boot → 0` amplifies near-zero self-consistency residuals by `100×` and collapses \(\hat{z}_1 \to 0\)!)*

#### B. PMPO Imagination RL (Eq. 10–11)
Given imagined rewards \(\hat{r}_t\), continues \(\hat{c}_t\), and slow target critic \(V_{\bar{\psi}}(h_t)\):
$$R_t^\lambda = \hat{r}_t + \gamma\,\hat{c}_t\Big((1-\lambda)V_{\bar{\psi}}(h_{t+1}) + \lambda R_{t+1}^\lambda\Big), \qquad A_t = R_t^\lambda - V_{\bar{\psi}}(h_t)$$
$$\mathcal{L}_{\text{PMPO}}(\pi) = -\alpha\,\mathbb{E}_{A_t \ge 0}[\log \pi(a_t \mid h_t)] + (1-\alpha)\,\mathbb{E}_{A_t < 0}[\log \pi(a_t \mid h_t)] + \beta\,D_{\text{KL}}\!\left(\pi(\cdot\mid h_t)\,\|\,\pi_{\text{prior}}(\cdot\mid h_t)\right)$$

### Tradeoffs
- **Pros:** Native 4-step sampling; single unified architecture for dynamics + policy + critic + reward; rock-solid offline/online Imagination RL.
- **Cons:** Highest implementation complexity; short rolling KV cache (`12–64` chunks) with no long-horizon spatial memory; slow to produce crisp pixels when trained from scratch on small datasets.

---

## 6. Architecture 4 — Beyond Pixels: SCWM & DSWM (State-Centric + Dual-Stream)

**Paper:** *Beyond Pixels: Grounding Video World Models with State-Centric Information* (Kyutai, `arXiv:2612.07837`, Dec 2026) · [blog](https://kyutai.org/beyondpixels/)

### Core Idea
Game physics lives in a **tiny structured state space** (~20–120 floats), while rendering pixels consumes >95% of FLOPs. Beyond Pixels introduces two architectures:

1. **SCWM (State-Centric World Model — modular, `105–218×` fewer FLOPs):**
   - **State Transition Model \(w_T\) (13M–31M params):** Predicts normalized **state deltas** \(\Delta s_t = s_{t+1} - s_t\) via **Teacher Forcing** (crucial finding: *never* apply Diffusion Forcing to non-redundant state tokens — it worsened gFVD `89.9 → 140.3`!), followed by a short \(k=20\) Self-Forcing unroll fine-tune. Runs at **60 FPS (`8.5 ms`/step)** and lets you train RL in imagination orders of magnitude faster than pixel world models!
   - **Neural Renderer \(R_\theta\):** Renders frames from predicted states \(s_{\le t}\) + recent visual context, injecting entity 3D coordinates \((x, y, z)\) directly into attention keys via **3D Coordinate RoPE (Eq. 5)**:
     $$\tilde{k}_e = \operatorname{RoPE}_{3\text{D}}(k_e;\, x_e, y_e, z_e)$$
     *(Split head dim into 3 bands for \(x, y, z\) and rotate each band by continuous coordinate angle \(\omega_j \cdot \text{coord}\) — so attention scores naturally depend on relative 3D spatial distance!)*

2. **DSWM (Dual-Stream World Model — joint end-to-end):**
   - Two parallel Transformer streams — **Video** (`width 1600`) and **State** (`width 512`) — exchanging info via **mutual cross-attention in every block**, with **independent noise levels \(\tau_{\text{vid}} \neq \tau_{\text{state}}\)**!
   - One model runs in **3 modes** at inference:
     - **Joint rollout:** \((\tau_{\text{vid}}, \tau_{\text{state}}): (0, 0) \to (1, 1)\) — best quality on first-person FPS (ViZDoom).
     - **Neural renderer:** Clamp \(\tau_{\text{state}} = 1\) (given true/simulated states), denoise \(\tau_{\text{vid}}: 0 \to 1\).
     - **Inverse renderer & uncertainty estimator:** Clamp \(\tau_{\text{vid}} = 1\) (given real video), sample 10 rollouts of \(\tau_{\text{state}}: 0 \to 1\) → tight variance on visible enemies, **35× wider spread** on occluded/off-screen enemies!
   - **Bonus:** Works with only **10% state-labeled clips** (90% raw video) within `0.4 gFID` of 100%-paired data.

### Pseudocode (SCWM + DSWM)
```python
# --- SCWM: Fast 31M State Transition Model + Self-Forcing Unroll ---
def train_step_scwm_dynamics(state_tx, s_seq, a_seq, k_unroll=20):
    # Stage A: Teacher-forced delta prediction (NEVER diffusion-noise state!)
    s_in = s_seq[:, :-1] + 0.02 * torch.randn_like(s_seq[:, :-1])
    ds_pred = state_tx(s_in, a_seq[:, :-1])
    loss_tf = F.smooth_l1_loss(ds_pred, s_seq[:, 1:] - s_seq[:, :-1])

    # Stage B (fine-tune): Self-Forcing unroll on own predicted states (cuts drift >2x!)
    s_hat = s_seq[:, 0:1]
    preds = []
    for t in range(k_unroll):
        ds = state_tx(s_hat, a_seq[:, : t + 1])[:, -1:]
        s_next = s_hat[:, -1:] + ds
        preds.append(s_next)
        s_hat = torch.cat([s_hat, s_next], dim=1)
    loss_sf = F.smooth_l1_loss(torch.cat(preds, dim=1), s_seq[:, 1 : k_unroll + 1])
    return loss_tf + loss_sf

# --- DSWM: Independent Noise Levels (tau_vid != tau_state) ---
def train_step_dswm(dswm, z_vid, s_ent, actions, has_state_mask):
    tau_v = torch.rand(B, T, device=device)
    tau_s = torch.rand(B, T, device=device)                  # INDEPENDENT noise level!
    z_v_noisy = (1 - tau_v[..., None, None]) * eps_v + tau_v[..., None, None] * z_vid
    s_noisy   = (1 - tau_s[..., None, None]) * eps_s + tau_s[..., None, None] * s_ent
    # Unlabeled clips (90% video-only): set tau_s = 0 (pure noise) & mask state loss
    tau_s = torch.where(has_state_mask[:, None], tau_s, torch.zeros_like(tau_s))

    v_vid, v_state = dswm(z_v_noisy, s_noisy, tau_v=tau_v, tau_s=tau_s, actions=actions)
    loss_v = F.mse_loss(v_vid, z_vid - eps_v)
    loss_s = ((v_state - (s_ent - eps_s)).pow(2).mean(dim=(-3, -2, -1)) * has_state_mask).mean()
    return loss_v + loss_s
```

---

## 7. Architecture 5 — Long-Context Memory World Models (2026 Frontier)

Standard sliding-window KV caches fail on **both** long-horizon axes ([WBench-Long](https://arxiv.org/abs/2612.05396), Dec 2026):
1. **Exposure bias / drift** (generating from your own imperfect past).
2. **Spatial / mid-horizon forgetting** (evicting what was behind you 30 seconds ago so turning `180°` hallucinates a brand-new room).

Below are the **four best long-context mechanisms** from 2025–2026, with exact math and pseudocode.

---

### 7A. Memory Forcing — 3-Bank KV Cache + Bank-Aware RoPE (Pose-Free!)
**Paper:** *Memory Forcing: Attendable Mid-Horizon History for Streaming Video Generation* (`arXiv:2610.11756`, Oct 2026)

#### Core Idea
Instead of a single FIFO KV cache (which evicts mid-horizon events), partition a **fixed-size** KV cache into three functional banks:
$$\mathcal{C} = \big[\underbrace{\text{Sink}}_{N_s = 3} \;\big|\; \underbrace{\text{Archive}}_{N_a = 6} \;\big|\; \underbrace{\text{Working}}_{N_w = 12}\big]$$

- **Sink:** Opening chunks (fixed forever; anchors palette, lighting, identity).
- **Working:** Most recent chunks (FIFO; preserves smooth local motion).
- **Archive:** Mid-horizon events evicted from Working, admitted only if **sufficiently novel** (low cosine similarity to existing Archive keys so near-duplicates don't flood memory!).

#### Critical Trick: Bank-Aware Interpolated RoPE (Eq. 9)
If you store keys with their write-time absolute timestamp \(\tau^{\text{abs}} = 500\), RoPE drifts far outside its trained range `[0..33]` and breaks! Memory Forcing stores **un-rotated (raw) keys** in all three banks and **reassigns bounded temporal indices right before every attention call**:

$$\tau^{\text{itp}}(\text{Sink}) = 0, \qquad \tau^{\text{itp}}(\text{Archive}_a) = \frac{a - 1}{N_a - 1} \in [0, 1], \qquad \tau^{\text{itp}}(\text{Working}_w) = w \in \{1, \dots, N_w\}$$

The current chunk being generated gets \(N_w + 1, \dots\). Every temporal index stays inside the trained RoPE range **forever** (even at minute 60!), while keeping Sink (`0`), Archive (`(0, 1)` ordered!), and Working (`1..N_w`) cleanly distinguishable.

#### Pseudocode
```python
class ThreeBankKVCache:
    def __init__(self, n_sink=3, n_archive=6, n_working=12, sim_thresh=0.92):
        self.sink, self.archive, self.working = [], [], []     # store RAW (pre-RoPE) K, V!
        self.n_sink, self.n_archive, self.n_working = n_sink, n_archive, n_working
        self.sim_thresh = sim_thresh

    def write(self, raw_k, v):
        if len(self.sink) < self.n_sink:
            self.sink.append((raw_k, v))
            return
        self.working.append((raw_k, v))
        if len(self.working) > self.n_working:
            evicted_k, evicted_v = self.working.pop(0)
            # Similarity-gated admission into Archive (skip near-duplicates)
            if not self.archive or max(cosine_sim(evicted_k, ak) for ak, _ in self.archive) < self.sim_thresh:
                self.archive.append((evicted_k, evicted_v))
                if len(self.archive) > self.n_archive:
                    self.archive.pop(0)                        # FIFO drop oldest archive entry

    def get_rotated_kv(self, cur_raw_k, cur_v, apply_rope):
        # Bank-aware Interpolated RoPE (Eq. 9) — bounded forever!
        ks, vs, ts = [], [], []
        for k, v in self.sink:
            ks.append(k); vs.append(v); ts.append(0.0)
        na = len(self.archive)
        for idx, (k, v) in enumerate(self.archive):
            t_pos = (idx / (na - 1)) if na > 1 else 0.0
            ks.append(k); vs.append(v); ts.append(t_pos)
        for idx, (k, v) in enumerate(self.working, start=1):
            ks.append(k); vs.append(v); ts.append(float(idx))
        ks.append(cur_raw_k); vs.append(cur_v); ts.append(float(len(self.working) + 1))

        k_rot = torch.cat([apply_rope(k, t) for k, t in zip(ks, ts)], dim=-2)
        return k_rot, torch.cat(vs, dim=-2)
```

---

### 7B. ReWorld — Window-Split Control/Memory + MRoPE + Pose Landmark Bank
**Paper:** *ReWorld: An Interactive World Model with Long-Horizon Memory* (`arXiv:2608.23565`, Aug 2026)

#### The Core Discovery (Why Naive Action + Memory Training Fails!)
ReWorld proved a subtle interference effect: **control wants a short window** (next frame only depends on the last ~1s + current command), whereas **spatial memory wants a long window** (retrieving a landmark seen 45s ago). When you inject actions directly AND train all attention heads over a full window, **action injection crowds out memory retrieval** — action following improves while revisit fidelity *drops*!

#### ReWorld's 4 Co-Designed Solutions
1. **MRoPE (Pose-Indexed Attention in 1 Pass):** Each frame \(f\) carries its 6-DoF pose \(P_f = [R_f, t_f] \in \mathrm{SE}(3)\). A zero-initialized MLP maps `vec(R_f, t_f)` to a phase offset \(\delta_f\) added to standard RoPE on Q/K:
   $$\tilde{q}_f = \operatorname{RoPE}(q_f;\, t_f + \delta_f), \qquad \tilde{k}_f = \operatorname{RoPE}(k_f;\, t_f + \delta_f)$$
   Similar camera poses get pulled together in attention regardless of how far apart in time they occurred!
2. **Mixed Per-Head Windows + Random Head Routing (Training):** Split the \(H = 24\) heads in each layer into **18 local heads** (attend only to last 3 chunks = reactive control) and **6 global heads** (attend to full causal history = long-range memory). **Rotate which 6 heads are global at every optimizer step** from a pool of 12 random partitions so *every* head learns complete short-window control AND retrieval doesn't break when all heads share one bounded cache at inference!
3. **Chunk-Drop Training:** Randomly mask out a subset of past chunks during training so **sparse, non-contiguous retrieved caches** at inference are 100% in-distribution!
4. **Pose-Indexed Landmark Bank (Inference):** Fixed **12-chunk KV cache** = `[1 Sink] + [K Pose-Nearest Landmarks] + [Recent Window]`. An aging chunk enters the Landmark Bank only if the camera moved `> d_min` since the last landmark; when full, it evicts the most spatially redundant landmark.

#### Pseudocode
```python
class PoseLandmarkBank:
    def __init__(self, max_landmarks=64, min_travel_m=2.0, min_rot_deg=25.0):
        self.bank = []  # list of (pose_se3, kv_chunk)
        self.max_landmarks, self.min_travel_m, self.min_rot_deg = max_landmarks, min_travel_m, min_rot_deg

    def maybe_admit(self, pose, kv_chunk):
        if self.bank and min(pose_dist(pose, p) for p, _ in self.bank) < self.min_travel_m:
            return                                             # too close to an existing landmark
        self.bank.append((pose, kv_chunk))
        if len(self.bank) > self.max_landmarks:
            # Evict the member with smallest nearest-neighbor distance (most spatially redundant)
            nn_dists = [min(pose_dist(p, p2) for j, (p2, _) in enumerate(self.bank) if j != i)
                        for i, (p, _) in enumerate(self.bank)]
            self.bank.pop(int(np.argmin(nn_dists)))

    def retrieve(self, cur_pose, k=6):
        scored = sorted(self.bank, key=lambda item: pose_fov_distance(cur_pose, item[0]))
        return [kv for _, kv in scored[:k]]

def build_reworld_train_mask(n_chunks, n_heads=24, n_global=6, local_w=3, drop_prob=0.3, step=0):
    # Deterministic pool of 12 random head partitions rotated every step
    global_heads = HEAD_PARTITION_POOL[step % 12]
    mask = torch.zeros(n_heads, n_chunks, n_chunks, dtype=torch.bool)
    # Chunk-drop mask for distant history (matches sparse retrieved landmark caches!)
    drop = (torch.rand(n_chunks) < drop_prob)
    drop[0] = False                                            # never drop sink chunk
    for h in range(n_heads):
        for q in range(n_chunks):
            for k in range(q + 1):
                if q - k < local_w:
                    mask[h, q, k] = True                       # recent local window always visible
                elif h in global_heads and not drop[k]:
                    mask[h, q, k] = True                       # global heads see sparse full history
    return mask
```

---

### 7C. Matrix-Game 3.0 & AlayaWorld — Error-Buffer Self-Correction + Plücker Ray Memory
**Papers:** *Matrix-Game 3.0* (`arXiv:2604.08995`) · *AlayaWorld* (`arXiv:2607.18367`)

#### Core Idea: Dead-Simple Drift Prevention Without Self-Forcing Backprop-Through-Time!
Self Forcing requires unrolling the generator *during* training and backpropagating through the rollout (expensive & tricky). **Matrix-Game 3.0** and **AlayaWorld** introduce a shockingly simple alternative — a **Shared Latent Error Buffer \(\mathcal{E}\)** (following SVI):

1. On every training step, convert the model's predicted flow velocity \(\hat{v}\) into its implied clean prediction \(\hat{z}_1 = z^\tau + (1 - \tau)\hat{v}\).
2. Compute the real prediction residual and push it into a ring buffer \(\mathcal{E}\):
   $$\delta = \hat{z}_1 - z_1, \qquad \mathcal{E} \leftarrow \mathcal{E} \cup \{\operatorname{sg}(\delta)\}$$
3. On subsequent steps, sample a real error \(\delta \sim \text{Uniform}(\mathcal{E})\) and **corrupt both recent history AND retrieved memory latents** with actual model errors:
   $$\tilde{z}_{\text{ctx}} = z_{\text{ctx}} + \delta$$

Now the model practices denoising from **its own exact error distribution** in a single parallel teacher-forced forward pass — zero rollout backprop, massive reduction in multi-minute drift!

Combined with **Camera-Aware Memory Retrieval + Relative Plücker Ray Embeddings** \([d,\, o \times d] \in \mathbb{R}^6\) (expressing every retrieved memory patch's viewing ray in the *current* camera's coordinate frame) and a 4-step DMD LoRA, Matrix-Game 3.0 hits **40 FPS @ 720p** with minute-long revisit fidelity.

```python
class LatentErrorBuffer:
    def __init__(self, capacity=2048):
        self.buf = []
        self.capacity = capacity

    def push(self, z_pred_clean, z_gt):
        res = (z_pred_clean.detach() - z_gt.detach()).cpu()    # real model residual!
        for r in res:
            if len(self.buf) >= self.capacity:
                self.buf.pop(0)
            self.buf.append(r)

    def corrupt(self, z_ctx, prob=0.5):
        if not self.buf or torch.rand(()) > prob:
            return z_ctx
        idx = torch.randint(0, len(self.buf), (z_ctx.shape[0],))
        delta = torch.stack([self.buf[i] for i in idx]).to(z_ctx.device, z_ctx.dtype)
        return z_ctx + delta
```

---

### 7D. FramePack — Geometric Compression for \(T \to \infty\) Context
**Paper:** *FramePack* (`arXiv:2504.12626`, Apr 2025)

Assigns progressively larger 3D patchify kernels to older frames so frame age \(i\) gets token count \(\phi(F_i) = L_f / \lambda^i\) (\(\lambda = 2\)). By geometric series, the **entire infinite past** sums to a tiny fixed token budget:
$$L_{\text{total}} = L_f \sum_{i=0}^{T-1} \frac{1}{\lambda^i} \;\xrightarrow{T \to \infty}\; \frac{\lambda}{\lambda - 1}\,L_f = 2\,L_f$$
*(Most recent frame gets full resolution `L_f`; 1 frame back gets `L_f/2`; 2 back gets `L_f/4`; 10 back gets `L_f/1024` — trivial to implement with 4 strided `Conv3d` projection heads!)*

---

## 8. Recommended Next Architecture for VidyaGym: **WDDQ-Pose (Separable Gated-DeltaNet + Pose Landmark Bank + Spatial Diffuser)**

Notice why **VidyaGym** has an unfair advantage over every video-only paper above: every `VidyaDataset` episode **already records exact camera pose `(x, y, z, yaw, pitch)` + structured game state (`health, charge, kills, ...`) + exact unrounded actions**.

You can get the **best of WDDQ, Beyond Pixels, ReWorld, and Matrix-Game 3.0** in a **radically simpler ~400-line architecture** with **zero Shortcut bootstrap, zero Self-Forcing BPTT, and constant VRAM at 1-hour horizons**:

```mermaid
flowchart LR
  subgraph Memory["Dual-Timescale Memory (Constant O(1) Budget!)"]
    GDN["Gated DeltaNet State M_t<br/>Smooth short/mid-horizon physics"]
    BANK["Pose Landmark Bank (ReWorld / MG 3.0)<br/>Top-4 past latents nearest (x,y,z,yaw,pitch)<br/>+ 1 Sink chunk + Relative Pose emb"]
  end

  subgraph Stage1["1. Masked Causal Predictor (runs ONCE / chunk)"]
    IN["50%-masked prev latent z_{t-1}<br/>+ Error Buffer δ (MG 3.0)<br/>+ Actions a_{t-1} (WDDQ Fourier)<br/>+ Beyond-Pixels State tokens s_{t-1}"]
    IN --> P["Spatial Attn (attends to Sink + 4 Pose Landmarks)<br/>+ Temporal Gated DeltaNet"]
    BANK --> P
    GDN <--> P
    P --> ZHAT["Predicted mean latent ẑ_t<br/>(plain MSE)"]
    P --> DS["Predicted state delta Δs_t<br/>(Beyond Pixels Smooth L1)"]
  end

  ZHAT -->|"detach()"| D

  subgraph Stage2["2. Spatial-Only Flow Diffuser (NO temporal layers!)"]
    EPS["Fixed chunk noise ε"] --> D["Single-Frame Spatial DiT (8–10 Euler steps)<br/>plain Rectified Flow MSE"]
    D --> ZOUT["Crisp latent z_t"]
  end
```

### Why This Hybrid Beats Pure Dreamer 4 *and* Pure Diffusion Forcing for VidyaGym

| Problem | How **WDDQ-Pose** Solves It Simply |
|---|---|
| **Training complexity / collapse** | Just **3 plain, stable losses**: `MSE(ẑ_t, z_t)` + `SmoothL1(Δŝ_t, Δs_t)` + `FlowMSE(v_pred, z_t - ε)`. No Shortcut bootstrap, no RMS normalizer tuning, no Self-Forcing rollout backprop. |
| **Rollout speed & compute** | Predictor runs **once** per step with 50% tube masking (`2×` cheaper training). Diffuser is **spatial-only** (10 steps take a few milliseconds). Zero-latency fixed-\(\varepsilon\) chunk resampling removes `4×` VAE lag. |
| **Long-horizon 3D memory** | **Gated DeltaNet** gives \(O(1)\) continuous short/mid-term memory, while the **Pose Landmark Bank** (keyed by VidyaGym's exact `(x, y, z, yaw, pitch)` pose) injects the 4 closest previously visited viewpoints into spatial attention — giving **minute-to-hour 3D revisit consistency** at fixed VRAM! |
| **Exposure bias / drift** | **Two** free anti-drift mechanisms work together: WDDQ's 50%-masked predictor naturally trains the diffuser on imperfect \(\hat{z}_t\), and Matrix-Game 3.0's **Latent Error Buffer \(\mathcal{E}\)** injects real prediction residuals into past/retrieved latents. |
| **Imagination RL** | `Δŝ_t` + a tiny MLP reward head trained on Gated DeltaNet's hidden state gives Beyond Pixels' **60+ FPS SCWM state simulator** for fast RL, while the spatial diffuser renders pixels on demand! |

### Complete End-to-End Pseudocode for **WDDQ-Pose**

```python
class WDDQPoseWorldModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.action_enc = ActionEncoder(cfg)        # WDDQ 2D golden-ratio Fourier + discrete
        self.state_enc  = StateEntityEncoder(cfg)   # Beyond Pixels structured state tokens
        self.pose_enc   = RelativePoseMLP(cfg)      # encodes relative SE(3) pose of retrieved landmarks
        self.predictor  = MaskedGDNPredictor(cfg)   # SpatialAttn (w/ landmark cross-attn) + GatedDeltaNet
        self.ds_head    = nn.Linear(cfg.dim, cfg.state_dim)
        self.diffuser   = SpatialOnlyFlowDiT(cfg)   # NO temporal layers!
        self.err_buf    = LatentErrorBuffer(2048)   # Matrix-Game 3.0 residual buffer

    def training_loss(self, z_clean, states, poses, actions):
        # z_clean: (B, T, S, D_z), poses: (B, T, 6) = (x, y, z, yaw, pitch, roll)
        B, T, S, D = z_clean.shape

        # 1. Retrieve top-K earlier chunks within the clip by pose proximity (with 30% chunk-drop!)
        mem_z, mem_rel_pose = retrieve_past_by_pose(z_clean, poses, k=4, drop_prob=0.3)
        z_in  = self.err_buf.corrupt(z_clean[:, :-1], prob=0.5)
        mem_z = self.err_buf.corrupt(mem_z, prob=0.5)

        # 2. Masked Causal Predictor (50% spatial tube mask, runs ONCE across T steps)
        keep_idx = torch.randperm(S, device=z_clean.device)[: S // 2]
        z_hat, h_state = self.predictor(
            z_in,
            actions=actions[:, :-1],
            state_tokens=self.state_enc(states[:, :-1] + 0.02 * torch.randn_like(states[:, :-1])),
            mem_tokens=mem_z,
            mem_pose_emb=self.pose_enc(mem_rel_pose),
            keep_idx=keep_idx,
        )
        loss_pred  = F.mse_loss(z_hat, z_clean[:, 1:])
        loss_state = F.smooth_l1_loss(self.ds_head(h_state), states[:, 1:] - states[:, :-1])

        # 3. Spatial-Only Rectified Flow Diffuser (detached z_hat -> zero masking train-test gap!)
        z_tgt   = z_clean[:, 1:].reshape(-1, S, D)
        z_cond  = z_hat.detach().reshape(-1, S, D)
        eps     = torch.randn_like(z_tgt)
        sigma   = torch.sigmoid(torch.randn(z_tgt.shape[0], 1, 1, device=z_clean.device))
        z_noisy = (1.0 - sigma) * eps + sigma * z_tgt

        v_pred    = self.diffuser(torch.cat([z_noisy, z_cond], dim=-1), sigma=sigma, action=actions[:, :-1].reshape(-1, 4, -1))
        loss_diff = F.mse_loss(v_pred, z_tgt - eps)

        # 4. Push real implied x0 prediction residuals into Error Buffer for future steps
        with torch.no_grad():
            z_x0 = z_noisy + (1.0 - sigma) * v_pred
            self.err_buf.push(z_x0.view(B, T - 1, S, D), z_clean[:, 1:])

        return loss_pred + 0.5 * loss_state + loss_diff
```

### One Crucial Practical Note on the Visual Codec
If you build **WDDQ-Pose** on top of our existing `VidyaDataset`, you have **two clean codec choices**:
1. **Fastest path (zero AE training):** Keep frozen `Wan2.2-TI2V-5B` VAE (`192 ch` after `2×2` patchify) and add a tiny **learned linear `192 → 32` / `32 → 192` channel bottleneck** (or train a 1-hour MLP adapter on the 28+ RoR2 episodes) so the world model operates in WDDQ's sweet-spot `32`-channel space!
2. **Pretrained visual prior path (sharpest on small datasets <100 episodes):** Swap the from-scratch backbone for **pretrained `Wan2.2-TI2V-5B` DiT + LoRA** using the exact **ReWorld / Matrix-Game 3.0** recipe (Causal DF + Pose Landmark Bank + Error Buffer + 4-step DMD LoRA).

---

## 9. Decision Guide: Which One Should You Build Next?

- **Want sharp, playable `640×360` video from 30–100 episodes in <1 day on 1× H100?** → **Pretrained `Wan2.2-5B` + LoRA + Causal DF + Pose Landmark Bank + Error Buffer** *(ReWorld / Matrix-Game 3.0 style)*.
- **Want a clean, fast, from-scratch model (<150M params, zero pretrained DiT baggage) with 1-hour spatial memory?** → **WDDQ-Pose** *(Section 8: Masked Gated-DeltaNet Predictor + Pose Landmark Bank + Spatial-Only Diffuser)*.
- **Want pure RL-in-imagination speed (solving RoR2/CS2 tasks)?** → **Beyond Pixels SCWM** *(31M teacher-forced \(\Delta s\) + Self-Forcing unroll at 60 FPS)* or our existing **Dreamer 4 S0**.
