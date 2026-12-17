# Timescale Parity & Maximum Speedup Implementation Plan

For the proposed fixed-input benchmark and enforceable game-seconds-per-wall-second target, see
[Real-time throughput implementation](REALTIME_THROUGHPUT_IMPLEMENTATION.md). A passing speed
setting in the parity ladder alone does not establish that real-time rate.

> **Goal:** Make every VidyaGym environment both **(1) provably faithful between `1×` and `S×` without requiring bit-determinism**, and **(2) nudged to push real wall-clock throughput as high as the engine and GPU allow (`10×–20×+` game-hours per wall-hour)** — while fixing the two verification bottlenecks observed in our live Risk of Rain 2 Modal L4 build.

---

## 1. Empirical Motivation (What We Measured on RoR2 / Modal L4)

In the Dec 14 clean Modal L4 build (`ror2-stage-ts-1214`), moving `timescale` into Stage 2 immediately unblocked full authentic 0-item Rainstorm stage clears (`1×` on `seed=37` and `8×` on `seed=7`), **and revealed two clear gaps**:

1. **Speedup plateaued at `~1.9×` wall speed even at requested `speed=8.0`:**
   - At `1×` (`6 Hz` decision rate, `10` Unity `FixedUpdate` ticks/step): `~3.9–4.2 steps/s` (`~240 ms/step`).
   - At `2×`: `5.2–6.3 steps/s` (`1.22×–1.52×` effective).
   - At `8×`: `7.46 steps/s` (`134 ms/step`, only `~1.9×` effective wall speedup!).
   - **Why it capped at `~7.5 steps/s`** (from `vidyagym-ror2/bridge/StageBridge.cs` + `verify.json`):
     - `native rendering = 31.5 fps` (`~32 ms` per rendered 3D frame at `800×450`).
     - `observe_p99_ms = 36.5 ms` (`~32 ms` per X11 `vidyagym_capture` readback).
     - `StageBridge.ApplyClock()` clamped `Time.maximumDeltaTime` and ran `3–4` rendered Unity frames per 10-tick step + `1` parked `WaitForEndOfFrame()`, burning `~100 ms` rendering intermediate frames Python never sees + `~32 ms` on X11 capture.
     - `StageOptions.cs` hard-capped `speed <= 8.0`.
2. **Cold `vidyagym verify` failed on a single slow `1×` coin flip:**
   - Because `1×` ran at `3.9 steps/s < 5.0`, `validity.py` set `t_eps = 1` and evaluated the teacher on **one single seed (`1500`) at `1×`**, then refused to run `timescale_solvable` when that single attempt died at step 635.
   - Separately, Stage-1 inspection tools (`mono-utils`, `dotnet-runtime-8.0`) were left installed during `verify`, triggering `package_check.system_deps`.

### What `20×` Real-Time Actually Requires (Step Budget at `6 Hz` = `166.7 ms` sim/step)

| Target effective speedup | Wall steps/s | Total wall budget / step | Game-hours / wall-hour (1 inst) |
|---|---:|---:|---:|
| `1×` | `6.0` | `166.7 ms` | `1.0` |
| `4×` | `24.0` | `41.7 ms` | `4.0` |
| `8×` | `48.0` | `20.8 ms` | `8.0` |
| `12×` | `72.0` | `13.9 ms` | `12.0` |
| **`20×`** | **`120.0`** | **`8.3 ms`** | **`20.0`** |

**Key takeaway:** With a `32 ms` X11 capture call per step, **no bridge can ever exceed `~31 steps/s` (`~5×` at `6 Hz`)**, even if physics took `0 ms`. Reaching `10×–20×` requires optimizing **all three terms** of `t_step = t_physics + t_render + t_capture` (plus optional `parallel=N` multi-instance horizontal scaling on the same GPU).

---

## 2. Design Part A: Universal Two-Sided `1× ↔ S×` Parity Probe (`timing.py`)

Real 3D games (Unity, Unreal, Source 2) are rarely bit-deterministic across 2,000 steps (`deterministic: false` is expected and fine). Instead of expecting full-episode replay determinism, we verify **`1× ↔ S×` parity over a short horizon (15–20 active steps on the same seed with the same recorded actions)**, where every real scaling bug manifests immediately.

### 2.1 What Bugs This Catches

| Failure mode at `S×` | Symptom | Guard in `timing.timescale` |
|---|---|---|
| **Fake speedup** (Python sleeps less, sim stays `1×`) | `Δtick/step` & `Δsim_t/step` drop to `1/S` | Lower bound on tick & `sim_t` ratio (`>= 0.80`) |
| **`maximumDeltaTime` silent clamping** | Asking for `16×` silently caps physics at `3×` | `Δsim_t/step` drops below `0.80×` OR wall `steps/s` plateaus (`< +10%`) |
| **Physics / aim overshooting (`Update` vs `FixedUpdate`)** | Mouse turn, movement speed, or jump height blows up at `S×` | **Upper bound** on state displacement ratio (`<= 1.50`) and tick/sim ratio (`<= 1.25`) |
| **Wall-clock cooldowns / timers** | Cooldowns advance `1/S` as fast per step | State-delta parity flags mismatched numeric changes |
| **Render / capture starvation** | GPU lags behind physics → frozen/duplicate/black frames | Unique-frame ratio (`>= 0.50` of `1×`), coherent non-blank RGB, pixel-motion ratio sanity check |

### 2.2 Speed Ladder & Stopping Rule

Replace the fixed single `2×` probe in `TimingChecks.timescale()` with an **ascending ladder**:

```python
PARITY_SPEED_LADDER: tuple[float, ...] = (2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 32.0)
```

Algorithm:
1. Run `1×` baseline (`seed=502`, `steps=15`, `max_wall_s=4.0`) using package teacher if available, else deterministic seeded `env.action_space.sample()` (so Stage-2 preflight actively moves the game before `teacher.py` exists). Record:
   - `actions` (replayed verbatim at each higher speed),
   - `wall_sps_1x`,
   - `tick_per_step_1x` (from `info["tick"]`),
   - `sim_dt_per_step_1x` (from `info["sim_t"]` / `info["game_time"]` / `info["sim_time"]` if present),
   - `state_disp_1x` (per-step L2 displacement on numeric state vector, **excluding** monotonic clock/tick keys like `tick`, `time`, `sim_t`, `step`, `frame` so timers don't mask physics drift),
   - `unique_frame_ratio_1x` and `mean_frame_l1_1x`.
2. For each `spd` in `PARITY_SPEED_LADDER`:
   - Reset `(seed=502, options={"speed": spd})` and replay the exact `actions`. If the bridge rejects `spd` with a clean `ValueError` / unsupported-speed error on `spd > 2.0`, stop climbing cleanly (record reason `"unsupported_speed"`).
   - Compute parity ratios relative to `1×`:
     - **Wall speedup:** `eff = wall_sps / wall_sps_1x`.
       - For `spd == 2.0`: **must** satisfy `eff >= 1.15` (or `mean_period <= 0.85 * expected_1x`). Otherwise **FAIL** `timing.timescale`.
       - For `spd > 2.0`: if `eff <= best_eff * 1.10`, record `"plateau"` and stop climbing (we found the hardware/bridge ceiling — not a failure!).
     - **Two-sided tick parity** (when `tick_per_step_1x >= 1.0`):
       - If `capabilities.lockstep`: require `0.95 <= tick_ratio <= 1.05`.
       - Else: require `0.80 <= tick_ratio <= 1.25`.
     - **Two-sided `sim_t` parity** (when `sim_dt_per_step_1x > 0`):
       - Require `0.80 <= sim_dt_ratio <= 1.25`.
     - **Two-sided state-displacement parity** (when `state_disp_1x > 1e-4` and no tick/sim_t or as secondary physics check):
       - Require `0.60 <= disp_ratio <= 1.50` (wide enough for non-deterministic AI/spawns over 15 steps, tight enough to catch `2×` physics bugs or `1/S` unscaled movement).
     - **Visual freshness & coherence:**
       - No NaNs/Infs, constant frame shape, no all-black/blank frames, `unique_frames >= max(2, int(0.5 * unique_frames_1x))` (when `unique_frames_1x >= 2`).
   - If `spd == 2.0` fails any parity invariant → **FAIL** `timing.timescale` with the exact failing ratio and actionable fix hint.
   - If `spd > 2.0` fails a parity invariant → record `"parity_diverged"` with diagnostics and **stop climbing** (keep `parity_max_speed = prev_spd`).
3. Always reset back to `options={"speed": 1.0}` in `finally` and verify `1×` reset succeeds.
4. Expose in `TimingChecks.measurements()` (and pass to `TaskValidity`):
   - `parity_max_speed`: highest `S` with passing `1× ↔ S×` parity and `>+10%` real wall speedup.
   - `parity_effective_speedup`: measured `wall_sps(parity_max_speed) / wall_sps(1×)`.
   - `parity_wall_sps`: measured `steps/s` at `parity_max_speed`.
   - `parity_ladder`: per-speed breakdown (`speed`, `wall_sps`, `eff`, `tick_ratio`, `sim_dt_ratio`, `disp_ratio`, `unique_ratio`, `status`).

### 2.3 Compatibility Across All Game Categories

| Game Category | `until` mode | How the probe behaves |
|---|---|---|
| **3D Real-Time + Lockstep** (RoR2, Unity/Godot/Unreal) | `"lockstep"` / `"period"` | Exact `[0.95, 1.05]` tick parity + `[0.80, 1.25]` `sim_t` + `[0.60, 1.50]` state disp + frame freshness. |
| **3D Real-Time Free-Running** (CS2 `host_timescale`, native shooters) | `"period"` | `[0.80, 1.25]` server tick / `sim_t` parity + `[0.60, 1.50]` state disp + frame freshness. |
| **Multi-Agent** (`agent_0..N` dict obs) | `"period"` / `"lockstep"` | Aggregates numeric state & pixels across agents cleanly; checks every POV stays non-blank/fresh. |
| **Turn-Based / Animation-Paced** (StS2, Balatro, tactics) | `"event"` | `Δtick/step` stays `1` turn/event, wall `steps/s` speeds up (faster animations), discrete state changes match `1×`. |
| **Non-Acceleratable** (online / wall-clock locked) | any | `capabilities.timescale=False` → `timing.timescale` skips (unless `--require-timescale`), normal `1×` verify runs. |

---

## 3. Design Part B: Accelerated Multi-Seed Teacher Solvability (`validity.py`)

### 3.1 Fix the Single-Attempt `1×` Bottleneck

Update `ValidityConfig` and `_collect()` in `vidyagym/gym/qualification/validity.py`:

1. **Multi-attempt stop-on-first-win (all games):**
   - Add `max_teacher_attempts: int = 3` to `ValidityConfig` (instead of clamping slow games to `t_eps = 1`).
   - Run seeds `config.seed + 500 + i` for `i in range(max_teacher_attempts)` and **break immediately as soon as `ep.success` is True** (so a reliable teacher still only runs **1 episode**; a 50% hard-mode teacher passes `1 - 0.5³ = 87.5%` of the time instead of `50%`).
   - Still enforce a clean wall-clock cap (`max_teacher_seconds`, default `480s`) so a broken infinite loop never hangs verification.
2. **Use verified `parity_max_speed` for teacher solvability when `timescale` is enabled:**
   - Pass `parity_summary` from `Qualification.timing_checks` into `TaskValidity` (when `timing.timescale` ran and passed).
   - **Case 1: `capabilities.timescale == False`:** Run teacher attempts at `speed=1.0` (up to `3` seeds, stop on first win). Record `teacher.mp4` on the winning (or best) attempt.
   - **Case 2: `capabilities.timescale == True` and `parity_max_speed >= 2.0`:**
     - **Do NOT waste 7–10 minutes on a single `1×` coin flip!** `timing.timescale` has already proven `1× ↔ S×` parity for ticks, `sim_t`, state dynamics, and fresh RGB.
     - Run closed-loop teacher solvability attempts at **`solvability_speed = min(parity_max_speed, 4.0)`** (up to `3` seeds, stop on first win, recording `teacher.mp4` at native simulation FPS via `t_s`).
     - *(If `capabilities.deterministic == True`, also verify open-loop action-tape replay of the winning episode at `1×` as an extra determinism check.)*
     - **Climb to `max_verified_speed`:** Starting from the winning seed, test higher speeds from the parity-verified ladder (e.g. `parity_max_speed` directly, or stepping through `(4, 8, 12, 16, 20, 32)` up to `parity_max_speed`):
       - Allow up to `2` attempts per higher rung (to tolerate mild 3D engine RNG variance on non-deterministic games) and stop on first win.
       - A rung `S` passes iff `ep.success and ep.error is None` and `wall_sps(S)` genuinely improves over `1×` (`eff >= 1.25` and `> best_speedup * 1.05` above `solvability_speed`).
     - Record in `evidence/qualification/<task>.json`:
       - `parity_max_speed` (highest speed with `1×` dynamics/visual parity),
       - `max_verified_speed` (highest speed with a verified closed-loop teacher win),
       - `timescale_effective_speedup` (`wall_sps(max_verified_speed) / wall_sps(1×)`),
       - `game_hours_per_wall_hour` (`(sim_s / wall_s)` on the winning accelerated episode — the exact economic metric for `vg.collect`!),
       - `timescale_sweep` (per-speed table).

### 3.2 `timescale_solvable` Check Verdict

- Passes iff `max_verified_speed >= 2.0` and `timescale_effective_speedup >= 1.25` (with a clear advisory hint if `timescale_effective_speedup < 4.0` pointing to the bottleneck — capture vs render vs physics — so agents are nudged to optimize further!).

---

## 4. Design Part C: Nudging Bridges Toward `10×–20×+` Speedup

Getting from `2×` to **`10×–20×+`** is an engineering problem with four well-defined levers. We should teach `$vidyagym` (`SKILL.md` + `references/bridge-and-capture.md`) to **measure the per-step breakdown** (`t_physics`, `t_render`, `t_capture`) during Stage 2 and systematically eliminate the top bottleneck before Stage 3!

### 4.1 The 4-Lever Speedup Playbook (Target: `>= 10×`, Stretch: `20×+`)

1. **Lever 1 — Remove Artificial Speed Caps & Batch Physics Ticks Into 1 Frame**
   - Accept `options["speed"]` up to at least **`32.0`** (never hard-code `speed <= 8.0`; let measured parity & plateau determine the ceiling).
   - **Unity:**
     - Raise `Time.maximumDeltaTime = Mathf.Max(nativeMaxDelta, dt_step)` (e.g. `0.5f`) so Unity does not silently clamp `Time.timeScale` above `3×–4×`.
     - For **lockstep** bridges, execute all `N` fixed physics ticks (`N = round(fixedHz / step_hz)`, e.g. `10` ticks for `6 Hz`) inside **one** frame via `Physics.simulationMode = SimulationMode.Script` + `Physics.Simulate(dt)` (or `Time.captureDeltaTime` / high `Time.timeScale` with `Time.maximumDeltaTime >= N * fixedDeltaTime`) instead of spreading 10 ticks across 4–6 rendered frames!
   - **Source 2 (CS2):** `host_timescale S`, `fps_max 0`, `engine_no_focus_sleep 0`, `mat_queue_mode 2`.
   - **Godot:** `Engine.time_scale = S`, `Engine.max_physics_steps_per_frame = max(8, ceil(S * 8))`, `DisplayServer.window_set_vsync_mode(VSYNC_DISABLED)`.
   - **Unreal:** `UGameplayStatics::SetGlobalTimeDilation(World, S)` (or custom tick stepping) + `t.MaxFPS 0` + `r.VSync 0`.

2. **Lever 2 — Render Only Once Per Decision Step (Skip Wasted Intermediate Frames)**
   - In a `6 Hz` lockstep environment, frames between tick `t` and tick `t+10` are **never observed by Python**.
   - **Unity (`UnityEngine.Rendering.OnDemandRendering`):** set `OnDemandRendering.renderFrameInterval = k` while advancing ticks `1..N-1`, and set `renderFrameInterval = 1` on the final tick `N` before `WaitForEndOfFrame()` — cutting GPU render cost by `3×–5×` with **zero change to the observed RGB image or HUD**!
   - Also allow a clean performance graphics preset (disable expensive post-FX like SSAO/motion blur/volumetric fog/4K shadow cascades while keeping authentic textures, lighting, models, and native HUD intact).

3. **Lever 3 — Universal Fast `WindowCapture` (macOS + Linux + Proton, Zero Per-Game Code)**
   - **Root cause found in `capture/src/lib.rs`:** `vidyagym_capture.capture(window_id)` was calling `xcap::Window::all()` on **every single frame** (re-opening the X11/OS connection and enumerating all windows), copying uncompressed RGBA via plain `xcb_get_image` (no MIT-SHM), copying the buffer 3× in Rust/Python/NumPy, and running pure-NumPy `np.add.reduceat` resize. That self-inflicted `~32 ms/frame` overhead hard-capped every `6 Hz` game to `≤ 31 steps/s` (`~5×`).
   - **Universal tiered architecture behind the same `WindowCapture.grab(shape)` API** (works out of the box on macOS, Linux native, Linux + Proton/DXVK, Modal, GCP, and Windows with **zero per-game bridge changes**):
     1. **Tier 0 — Modal WSI Direct `/dev/shm` (`~0.1–0.3 ms`, `3,000+ Hz`):** `vidyagym/deploy/bootstrap/wsi/vg_wsi_x11.c` already copies every Vulkan/DXVK `vkQueuePresentKHR` frame into CPU-readable `sc->staging_ptr`. Publish it directly to a double-buffered `/dev/shm/vidyagym-wsi-<win_id>.shm` (atomic `seq` + `width/height/t_ns/bgra`) and optionally skip redundant Xvfb blits (`VG_WSI_SKIP_X11_BLIT=1`). `WindowCapture.grab()` `mmap`-reads it with zero X11 round-trip.
     2. **Tier 1 — Linux/Proton Persistent X11 MIT-SHM (`~0.5–1.5 ms`, `600–2,000 Hz`):** In `capture/src/lib.rs` (`#[cfg(target_os = "linux")]`), keep one persistent `xcb` connection + reusable `xcb_shm_get_image` segment per `window_id` (no `Window::all()` per frame, no Unix-socket pixel copy), converting BGRA→RGB (and optional box-filter resize) directly in Rust. Works for *all* Linux/Proton/OpenGL/Vulkan/DXVK windows on Modal, GCP, and local Linux.
     3. **Tier 2 — macOS & Windows Cached Window Capture (`~2–5 ms`):** In `capture/src/lib.rs`, cache the `xcap::Window` handle per `window_id` (eliminating per-frame `Window::all()` enumeration on macOS too!) and perform RGBA→RGB + optional resize directly in Rust, automatically re-querying only if the window disappears/recreates.
   - **Window sizing synergy:** Sizing the game window near the training resolution (e.g. `512×288` or `640×360` when native HUD stays crisp) cuts both GPU rasterization and pixel-transfer cost by `2×–4×` on every platform.

4. **Lever 4 — Horizontal Parallelism (`parallel=N` on One GPU)**
   - Even if a single game process hits a single-threaded CPU physics wall at `8×–10×` (`~50–60 steps/s`), an NVIDIA L4 (`24 GB VRAM`, 8+ vCPUs) can host **2–4 isolated instances** simultaneously (`vidyagym.make(..., parallel=N)` / `vg.collect(..., workers=N)`).
   - `8× per instance × 3 instances = 24×` effective game-hours per GPU-hour!
   - Stage 2 should report both:
     - **Single-instance speedup:** `max_verified_speed` & `game_hours_per_wall_hour`, and
     - **Throughput breakdown:** `t_physics_ms`, `t_render_ms`, `t_capture_ms` in `NOTES.md`.

### 4.2 Stage-1 System Dependency Hygiene (Fixing `package_check.system_deps`)

In the RoR2 run, Codex installed `mono-utils` and `dotnet-runtime-8.0` via `apt` during Stage-1 assembly inspection and forgot to purge them before `vidyagym verify`. Add an explicit rule to `$vidyagym/SKILL.md`:
- Prefer portable/local inspection tools (or purge temporary inspection `apt` packages with `apt-get purge -y ... && apt-get autoremove -y` **before** Stage 4 `vidyagym verify`), so `apt-mark showmanual` only contains runtime/build deps declared under `apt:` in `vidyagym.yaml`.

---

## 5. File-by-File Implementation Checklist

| # | File | Concrete Changes |
|---|---|---|
| 0a | `capture/src/lib.rs` & `capture/Cargo.toml` | - **Universal fast `vidyagym_capture`:**<br>  - Linux (`#[cfg(target_os = "linux")]`): persistent `xcb` + MIT-SHM (`xcb_shm_get_image`) cached per `window_id` (zero per-frame `Window::all()`, zero socket pixel copy) with in-Rust BGRA→RGB + optional resize (`capture_rgb(window_id, out_h, out_w)`).<br>  - macOS & Windows: cache `xcap::Window` handle by `window_id` (no per-frame `Window::all()`) + in-Rust RGBA→RGB + optional resize; auto-invalidate on error. |
| 0b | `vidyagym/deploy/bootstrap/wsi/vg_wsi_x11.c` & `vidyagym/runtime/capture/core.py` | - Publish double-buffered `/dev/shm/vidyagym-wsi-<win_id>.shm` (`seq`, `width`, `height`, `t_ns`, `bgra`) inside `vg_QueuePresentKHR` (plus optional `VG_WSI_SKIP_X11_BLIT=1`).<br>- In `WindowCapture.grab()`, check `/dev/shm` WSI ring first (`~0.1–0.3 ms`, zero X11), then call `vidyagym_capture.capture_rgb(...)` (persistent X11 MIT-SHM on Linux/Proton, cached native handle on macOS/Windows). |
| 1 | `vidyagym/gym/qualification/timing.py` | - Add `PARITY_SPEED_LADDER = (2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 32.0)`.<br>- Extract `sim_t` (`sim_t` / `game_time` / `sim_time`) and non-clock numeric state vector in `_run_speed_probe`.<br>- Enforce two-sided parity bounds (`tick`: `[0.80, 1.25]` or `[0.95, 1.05]` for lockstep; `sim_t`: `[0.80, 1.25]`; `state_disp`: `[0.60, 1.50]`; unique frames & coherence).<br>- Climb ladder while `eff > best_eff * 1.10` and parity holds; store `parity_max_speed`, `parity_effective_speedup`, `parity_wall_sps`, `parity_ladder` in `self.measurements()`. |
| 2 | `vidyagym/gym/qualification/validity.py` | - Add `max_teacher_attempts: int = 3` and `max_teacher_seconds: float = 480.0` to `ValidityConfig`.<br>- Stop teacher loop early on first win (no more `t_eps = 1` coin-flip clamp on slow envs).<br>- Accept optional `parity_summary` from `TimingChecks`: when `capabilities.timescale` and `parity_max_speed >= 2.0`, run solvability at verified accelerated speed (`min(parity_max_speed, 4.0)`) and sweep upward across the parity-verified ladder `(4, 8, 12, 16, 20, 32)` (up to 2 attempts/rung, stop on first win) to measure `max_verified_speed`, `timescale_effective_speedup`, and `game_hours_per_wall_hour`.<br>- Keep `1×` replay verification when `capabilities.deterministic=True`, and `1×` multi-attempt solvability when `capabilities.timescale=False`. |
| 3 | `vidyagym/gym/qualification/runner.py` | - Wire `self.timing_checks.parity_summary` into `TaskValidity` (so `validity` reuses the already-verified `parity_max_speed` without re-probing).<br>- Surface `parity_max_speed`, `max_verified_speed`, `timescale_effective_speedup`, and `game_hours_per_wall_hour` in `QualificationReport.measurements`. |
| 4 | `vidyagym/cli/run.py` & `vidyagym/run.py` | - Print `parity_max_speed`, `max_verified_speed`, and `game_hours_per_wall_hour` in `vidyagym verify` summary output.<br>- Emit an actionable optimization hint when `timescale_effective_speedup < 4.0` (e.g., if `observe_p99_ms > 15 ms`, highlight X11 capture overhead). |
| 5 | `.agents/skills/vidyagym/` & `vidyagym/skills/vidyagym/` (keep 100% synced) | - `SKILL.md`: explicitly nudge Stage 2 to push `speed` as high as parity holds (target `>= 10×`, stretch `20×+`, don't cap at `8×`), profile `t_physics / t_render / t_capture`, and purge temporary Stage-1 inspection `apt` packages before `verify`.<br>- `references/bridge-and-capture.md`: add the 4-lever `10×–20×+` playbook (`Time.maximumDeltaTime` + single-frame lockstep tick batching, `OnDemandRendering.renderFrameInterval`, window sizing / `/dev/shm` GPU readback capture, and `parallel=N`).<br>- `references/qualify-and-forensics.md`: document the two-sided parity ladder + accelerated multi-seed solvability flow. |
| 6 | `examples/deploy/build-env.sh` & `examples/ror2/stage.sh` | - Update prompt to push real effective speedup as high as parity holds (`4×/8×/16×/20×` ladder, avoid artificial `speed <= 8` caps, skip wasted intermediate renders, keep capture fast). |
| 7 | `docs/BUILD_AND_COLLECT_PIPELINE.md` | - Link to `docs/TIMESCALE_PARITY_AND_MAX_SPEEDUP.md` and update throughput economics table for `10×–20×` single-instance + `parallel=N`. |
| 8 | `tests/test_forensics.py` | - Add unit tests covering the full matrix below. |

---

## 6. Verification & Test Matrix (`tests/test_forensics.py`)

1. **Fake speedup rejected (`timing.timescale`):** Bridge shrinks Python sleep without scaling sim (`Δtick/step` or `state_disp` drops to `0.5×`) → fails `timing.timescale`.
2. **Physics overshoot rejected (`timing.timescale`):** Bridge scales movement by `S²` at `4×` (`disp_ratio = 4.0 > 1.50`) → `2×` passes or fails appropriately, ladder stops before `4×` with `"parity_diverged"`.
3. **Hardware plateau stops cleanly (`timing.timescale`):** Bridge scales `1× → 2× → 4× → 8× → 16×`, plateaus at `16×` (same `wall_sps` as `8×`) → passes with `parity_max_speed = 8.0` (status `"plateau"` at `16×`).
4. **Lockstep strict tick parity:** `lockstep=True` requires `tick_ratio` in `[0.95, 1.05]`; rejects loose drift.
5. **Turn-based (`until="event"`) speedup:** `Δtick/step = 1` at all speeds, wall time drops `4×`, discrete state matches → passes with `parity_max_speed = 4.0`.
6. **Multi-attempt stop-on-first-win (`validity`):** Teacher loses on seed 0 and wins on seed 1 → passes `agent_runs` in 2 attempts (doesn't waste attempt 3), climbs to `max_verified_speed = 16.0` (or `20.0`).
7. **Non-timescale fallback (`capabilities.timescale=False`):** Skips `timescale` / `timescale_solvable`, runs multi-attempt `1×` teacher solvability cleanly.
8. **Live Modal L4 validation on RoR2:** Apply the 3 bridge optimizations (`Time.maximumDeltaTime`, `OnDemandRendering.renderFrameInterval` / single-frame lockstep, smaller render window or `/dev/shm` capture, lift `speed <= 8` cap) to `vidyagym-ror2`, re-run `vidyagym verify --require-solvable --require-media --require-timescale`, and confirm:
   - `verify.json` returns **`ok: true`**,
   - `parity_max_speed` & `max_verified_speed` reach **`8×–20×`** with genuine **`>= 6×–15×` effective wall speedup** (`game_hours_per_wall_hour`).

---

## 7. Phased Rollout Order

1. **Phase 0 (Universal Fast `WindowCapture` — ~1–2 hrs):** Upgrade `capture/src/lib.rs` (persistent X11 MIT-SHM on Linux/Proton, cached window handle on macOS/Windows, in-Rust RGB + resize) and `vg_wsi_x11.c` + `WindowCapture.grab()` (zero-X11 `/dev/shm` fast path on Modal). Immediately benefits every game on macOS, Linux, and Proton with zero per-game changes.
2. **Phase 1 (Core Qualification — ~1–2 hrs):** Implement Parts A & B (`timing.py`, `validity.py`, `runner.py`, `cli/run.py`, unit tests).
3. **Phase 2 (Skills & Launchers — ~30 min):** Update `$vidyagym` skills (both `.agents/skills` and `vidyagym/skills`), `build-env.sh`, `stage.sh`, and `BUILD_AND_COLLECT_PIPELINE.md`.
4. **Phase 3 (Live RoR2 Benchmark on Modal L4):** Verify the new capture + qualification stack and single-frame lockstep / `OnDemandRendering` bridge improvements on `vidyagym-ror2`, measuring the real jump in `capture_ms`, `steps/s`, and `game_hours_per_wall_hour`.
