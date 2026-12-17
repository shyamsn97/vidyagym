# `FlowStateDynamics` Decoupled Context + `x1`-Prediction Rectified Flow Fix

**Files modified:** `vidyagym/train/wm/state_wm.py` (and aligned in standalone `dust2dream/wm/`)  
**Verified by:** `pytest tests/train/test_wm_wddq.py -v` (10/10 passed) and live 16 Hz 10-player CS2 Dust II Modal L40S runs (`dust2-state-smoke-500` vs. `dust2-state-smoke-500-v2`).

---

## 1. Motivation & Empirical Failure Observed

During our first real-data cloud smoke test of `FlowStateDynamics` (`small`, ~20M params, 500 steps on 12 real CS2 Dust II matches @ 16 Hz, Modal L40S), `loss_rew` (`5.64 → 0.26`) and `loss_done` (`0.028`) converged quickly, **but the state flow loss plateaued around `~0.93` and open-loop rollouts diverged immediately (`1-step pos_err = 2552 u`, `health_mae = 52.6 HP`)**.

Inspection of `vidyagym/train/wm/state_wm.py` revealed two coupled root causes in the original coupled velocity-prediction formulation.

---

## 2. Root Causes

### A. 100× Signal-to-Noise Mismatch in Unscaled `v`-Prediction on Small `Δs`
In normalized state space (e.g., CS2 `pos / 2000`), a running player moves `15.6 u/tick` at 16 Hz, giving `Δs_pos ≈ 0.0078` (`std(Δs) ≈ 0.02` overall). Original `FlowStateDynamics.loss()` interpolated unscaled `delta_gt` directly against unit Gaussian noise `eps ~ N(0, I)` and regressed velocity `v = delta_gt - eps`:

- Because `std(eps) = 1.0` is **50–125× larger** than `std(Δs)`, predicting `v ≈ -eps` (ignoring `Δs`) already achieves near-minimal velocity MSE.
- During Euler sampling (`delta = delta + dt * v`), any small residual velocity error leaves `O(1.0)` Gaussian noise on `Δs` — translating to `±2000` Source units of single-step jitter.

### B. Train/Test History Distribution Shift & Redundant 9× Trunk Passes per Tick
In the original coupled transformer (`_forward_vel`), `delta_noisy` and noise level `tau` were concatenated directly into the input of all 6 `_CausalStateBlock` layers:

- **Training:** Every past token `t' < t` in the causal attention window carried a random noisy `delta_noisy[:, t']` at a random `tau_{t'} ∈ (0, 1)`. Both `reward_head` and `uncertainty_heads` also read trunk features `h` corrupted by random `tau`.
- **Rollout (`step()`):** The rolling KV cache stored clean denoised transitions at `tau = 1.0` (train/test shift), AND the full 6-layer causal transformer had to run **`n_steps + 1 = 9` times per tick** (8 ODE steps + 1 final commit pass).

---

## 3. Architectural Changes in `vidyagym/train/wm/state_wm.py`

### 1. Decoupled Clean Causal Context Trunk (`_encode_context`)
- Replaced `in_proj(cat([s_prev, delta_noisy]))` with a clean state encoder `state_in(s_prev)` + action cross-attention (`_ActionTokenCrossAttn`) inside `_CausalStateBlock`.
- `_encode_context(s_prev, action_tokens, attn_mask=..., past_kvs=...)` processes **100% clean `(s_prev, a_tokens)`** in both training and rollout.
- During `step()`, the deep causal transformer runs **once per tick** and commits `(next_kvs, valid_all)` directly — ~8× faster inference and zero train/test history mismatch.
- `reward_head` and `uncertainty_heads` now read clean `h_clean` directly.

### 2. Per-Tick AdaLN-Zero `_FlowResBlock` Denoiser Head (`_predict_x1`)
- Added a lightweight 3-layer AdaLN-Zero residual MLP denoiser (`_FlowResBlock`, controlled by `flow_depth: int = 3`) conditioned on `h_clean + tau_mlp(tau)`.
- Zero-initialized `x1_head` for stable initial dynamics (`Δs ≈ 0` at step 0).

### 3. Scaled Residuals (`delta_scale`) + `x1`-Prediction Rectified Flow
- Added `delta_scale: float = 10.0` (configurable; `20.0` used for 16 Hz CS2) so target residuals `y_gt = delta_scale * (state[:, 1:] - s_prev)` sit at `O(0.2 – 1.0)`, matched to `eps ~ N(0, I)`.
- Switched from velocity prediction to **`x1`-prediction** (`y_pred = _predict_x1(x_tau, tau, h)` trained with MSE against `y_gt`), matching Dreamer 4 / BeyondPixels low-step flow matching.
- During Euler sampling (`step()`):
  - Intermediate steps `k < n_steps - 1` convert clean prediction to velocity via `vel = (y_hat - x) / max(1.0 - tau_val, 0.05)` and step `x = x + dt * vel`.
  - The final step lands directly on `x = y_hat`, leaving **zero leftover Gaussian noise** on tiny displacement channels while preserving multi-step stochasticity.
  - Applied `s_next = (s_prev + x / self.delta_scale)` and rescaled uncertainty `std` by `1 / self.delta_scale`.

### 4. Backward Compatibility Preserved
- Unchanged public `FlowStateDynamics` signature (new `delta_scale` and `flow_depth` args have defaults).
- Unchanged rolling KV cache structure `mem = (next_kvs, valid_all)` and `_segment_causal_mask`, so `WorldMemory.reset_where()` and batched RL resets work identically.
- Unchanged metric keys (`state_fm`, `state_reward_ce`, `state_done_bce`, `state_unc_mse`).

---

## 4. Empirical Impact (16 Hz 10-Player CS2 Dust II, Modal L40S, 500 Steps)

| Held-Out Val Metric | Before (`v`-pred, coupled trunk) | After (`x1`-pred, decoupled trunk + `delta_scale=20`) |
|---|---:|---:|
| `val/pos_err_1step_units` *(player radius = 16 u)* | `2552.1 u` | **`5.3 – 6.0 u`** |
| `val/pos_err_16step_units` *(1 s open-loop)* | `9745.9 u` | **`91.3 – 98.5 u`** |
| `val/pos_err_64step_units` *(4 s open-loop)* | `32496.8 u` | **`300.3 – 347.3 u`** |
| `val/health_mae_hp` | `52.57 HP` | **`1.94 HP`** |
| `val/alive_acc` | `50.7%` | **`100.0%`** |
| Total 500-step run wall time *(incl. 5 evals + MP4s)* | `119 s` | **`93 s`** |

---

## 5. Companion `NorMuon` & Non-Finite Stability Fix (`vidyagym/train/wm/wddq.py`)

Scaling from 500 to 5,000 steps on 60 CS2 matches also caught an optimizer scaling bug in `NorMuon`:
- **Bug:** Dividing orthogonalized updates `u` by `row_rms` already gives unit per-entry RMS (`1.0`). Multiplying by `muon_lr = lr * 10.0 = 3e-3` and `sqrt(m / n)` yielded per-entry updates 50–100× larger than AdamW (`~0.2 * lr`), exploding to NaN right after warmup (at step 300 even at `muon_lr = 1e-3`).
- **Fix:** Set `muon_lr_scale = 3.0` (`muon_lr ≈ 9e-4` at `lr = 3e-4`) and multiplied by Moonlight's `0.2×` RMS-matching factor (`scale = 0.2 * sqrt(max(m / n, 1.0))`), matching the exact setting that ran 5,000 NaN-free steps on CS2 Dust II (`train/loss: 4.88 → 0.159`, `val/pos_err_1step = 5.3 u`, `val/pos_err_1s = 70.4 u`, `val/pos_err_4s = 218.7 u`).
- **Safety guard in `WDDQTrainer.fit()`:** Added `torch.isfinite(loss)` and `torch.isfinite(grad_norm)` checks so an outlier batch skips `optimizer.step()` / `ema.update()` instead of corrupting model or EMA weights.

---

## 6. Companion Standalone Alignment in `dust2dream`

Without importing `vidyagym`, `dust2dream/wm/` was aligned 1:1 with `vidyagym/train/wm/`:
- `dust2dream/wm/state_wm.py` & `core.py`: matched `_CausalStateBlock`, `_ActionTokenCrossAttn`, `_segment_causal_mask`, rolling KV cache `(next_kvs, valid_all)`, and `_mask_state_mem` in `WorldMemory.reset_where()`.
- `dust2dream/wm/codecs.py`: matched `TAEHV_SPECS` (16× spatial compression for `taehv1_5*`/`taew2_2*`), `codec_latent_geometry()`, `TAEHVCodec.from_pretrained()`, reflect-pad/crop, and `frames_to_trim=3` prefix-latent handling.
- `dust2dream/wm/wddq.py` & `env.py`: excluded frozen codec from `nn.Module` children (`save_pretrained()` never serializes codec weights), matched `SIZE_PRESETS`, `wddq_config()`, `weighted_mse()`, row-wise RMS `NorMuon`, and `info["sub_step"]` / `info["committed"]`.
