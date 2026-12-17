# VidyaGym Build & Collection Pipeline

This document explains how **environment building (`$vidyagym`)** and **dataset collection (`$vidyagym-collect`)** work end-to-end, exactly which infrastructure they share, and how **verified timescale speedup** keeps RL training and bulk trajectory collection affordable.

---

## 1. Shared 5-Layer Cloud Execution Stack

Both `examples/<game>/<build>.sh` (e.g. `examples/ror2/stage.sh`) and `examples/<game>/collect.sh` (e.g. `examples/ror2/collect.sh`) run through the **exact same 5 layers**:

| Layer | Implementation | Responsibility |
|---|---|---|
| **1. GPU Provisioning** | `vidyagym deploy up -c examples/deploy/modal-codex.yaml -n <cluster>` (`vidyagym/deploy/providers/modal_provider.py`) | Provisions a GPU sandbox (Modal L4 + Xorg `:99` + Vulkan X11 SHM WSI + Wine64/Proton/DXVK + local editable `vidyagym` + Codex CLI). Mounts shared Steam cache (`/mnt/vidyagym`) and isolated workspace volume (`/root/vidyagym-workspaces`). |
| **2. Workspace Sync, Steam Auth & Deadlines** | `vidyagym deploy run <cluster> -w <OUT_DIR> --sync-workspace --with-steam-auth` (`vidyagym/deploy/remote.py`) | Syncs local `OUT_DIR` up to the remote workspace, stages transient Steam auth (deleted in `finally`), exports `VIDYAGYM_DEADLINE_EPOCH` and `VIDYAGYM_OPTIMIZE_UNTIL_EPOCH` (reserving 3 min for sync-down + 20 min for final build verify), wraps execution in `timeout`, and **always** syncs `OUT_DIR` back down even on error or timeout. |
| **3. Remote Agent Harness** | `examples/deploy/build-env.sh` *(build)* / `examples/deploy/collect-data.sh` *(collect)* | Logs into Codex, runs `vidyagym init .` (installs bundled `$vidyagym` and `$vidyagym-collect` skills), runs `codex exec` in its own process group under the deadline watchdog, stops the host, and runs final validation (`vidyagym verify` or `ds.validate()`). |
| **4. Warm Game Host Lifecycle** | `vidyagym install ./vidyagym-<id>`, `vidyagym host launch <id>`, `attach=True`, `vidyagym host stop <id> --all` (`vidyagym/runtime/host/local.py`, `vidyagym/runtime/bridge/connection.py`) | Installs the mod/bridge once and keeps **one** warm game process alive across iterative trials or collection batches. Attached clients (`attach=True` / default `attach="auto"`) send `{"cmd": "close"}` on `env.close()` without killing the game. |
| **5. Launch Guard** | `vidyagym/runtime/launch/guard.py` | Snapshots protected game/settings directories before launch and restores all runtime mutations on stop. Tracks read-only compiled asset bundles (Source 2 `.vpk`, Unreal `.uasset`, Unity `.bundle`/`.assets`, Wwise/FMOD `.bnk`/`.wem`) by `(size, mtime_ns)` in `snapshot.json` without copying hundreds of MB over FUSE before boot. |

---

> See also: [`docs/TIMESCALE_PARITY_AND_MAX_SPEEDUP.md`](TIMESCALE_PARITY_AND_MAX_SPEEDUP.md) for the universal `WindowCapture` MIT-SHM / WSI `/dev/shm` upgrade, two-sided `1× ↔ S×` parity ladder (`2×–32×`), and the 4-lever `10×–20×+` speedup playbook.

---

## 2. Environment Build Workflow (`$vidyagym`)

Every new environment goes through **4 ordered stages** — with `timescale` built in at **Stage 2** so teacher iteration is already `2×–4×` faster and speedup is never skipped under time pressure:

```text
Stage 1: Plan & Inspect
  └─ Scan game install, dump assemblies/schemas into .game_data/ (outside package),
     write design contract in NOTES.md (reset, controls, telemetry, rewards,
     teacher strategy, and engine timescale lever).

Stage 2: Build, Timescale & Structural Preflight
  └─ Scaffold vidyagym-<id>/, build bridge from source with `options["speed"]`
     (Unity `Time.timeScale` + VSync off, Source 2 `host_timescale`, Godot `Engine.time_scale`, etc.),
     `capabilities.timescale = true`, and `sim_t` / advancing `tick` (default `speed = 1.0`).
  └─ Install once, launch ONE warm host, and run structural + timescale preflight:
       `vidyagym qualify <id>/<task> --no-validity --require-timescale -o attach=true`
     Fix spaces, frames, timing, timescale, and native control effects before teacher trials.

Stage 3: Build & Tune Default Teacher (1x and Accelerated)
  └─ Develop one smooth, low-level default teacher in `teacher.py` (using `info["privileged"]`
     for perception/planning, never leaking it into student `obs`).
  └─ Use verified `speed > 1` (e.g. 2x–4x) for fast development iteration, then prove the
     chosen teacher wins cleanly at BOTH `1x` and `>= 2x` (sweeping 4x / 8x to measure
     `max_verified_speed`) across fixed dev and held-out seeds. Checkpoint best revision.

Stage 4: Final Cold Verification & Visual Audit
  └─ Stop the warm host: `vidyagym host stop <id> --all`
  └─ Run ONE foreground cold verification:
       `vidyagym verify ./vidyagym-<id> --require-solvable --require-media --require-timescale`
  └─ Audit `evidence/forensics/{teacher.mp4, teacher_motion_strip.png, teacher_contact_sheet.png}`
     and `evidence/qualification/<task>.json`.
```

### What `--require-timescale` Verifies

When an adapter claims `capabilities.timescale = true` (or `--require-timescale` is passed), qualification runs **two** checks:

1. **`timing.timescale`** (`vidyagym/gym/qualification/timing.py`):
   - Proves `speed=2.0` genuinely runs faster in wall-clock time (`effective_step_hz = step_hz * speed`).
   - Proves **real simulation progress** per decision (ticks or state displacement do not collapse to half — catching fake bridges that ignore `options["speed"]`).
   - Proves **fresh RGB captures** (not frozen duplicate frames) and clean return to `speed=1.0`.
2. **`validity.timescale_solvable`** (`vidyagym/gym/qualification/validity.py`):
   - Runs the **actual default teacher** at `2.0×`, then sweeps `4.0×` and `8.0×` while it keeps winning faster.
   - Fails if the teacher cannot beat the task faster at `2.0×`.
   - Records `max_verified_speed` and `timescale_effective_speedup` inside `evidence/qualification/<task>.json` under `measurements`.

---

## 3. Dataset Collection Workflow (`$vidyagym-collect`)

Collection reuses the verified package **read-only** and runs in two clean phases:

### Phase A — Interactive Teacher Design & Pilot (1 GPU, Codex in the loop)
1. Stage the verified `vidyagym-<id>/` into `$OUT_DIR` and launch `examples/<game>/collect.sh` (which calls `deploy up` → `deploy run --sync-workspace` → `examples/deploy/collect-data.sh`).
2. Inside the remote workspace:
   - `vidyagym install ./vidyagym-<id>`
   - Read `evidence/qualification/<task>.json` for `max_verified_speed`.
   - Start **one** warm host (`vidyagym host launch <id>`) and attach all batches (`env_options={"attach": True}`).
3. Develop diverse teacher factories in `teachers/`, define native scalar descriptors (`describe=`), pilot candidates against the default teacher on fixed dev starts, measure marginal coverage per dollar, and write a frozen deterministic `collect.py` + `REPORT.md`.
4. Stop the warm host (`vidyagym host stop <id> --all`) and publish the validated merged snapshot at `./dataset/`. `deploy run --sync-workspace` pulls everything back to local `$OUT_DIR`.

### Phase B — Headless Bulk Scale-Out (No LLM in the loop)
- Run the frozen `collect.py` at `speed=max_verified_speed`:
  ```python
  import vidyagym as vg

  ds = vg.collect(
      "ror2/stage",
      policy="teachers/kiting.py:make_teacher",
      out="runs/ror2/kiting",
      hours=10.0,            # accepted GAME-simulation hours (from t_s)
      fps=8,                 # native game decision & MP4 rate
      speed=4.0,             # verified engine speedup from evidence/qualification
      split="train",
      seed=5000,
      resume=True,
      env_options={"attach": True},
  )
  ```
- **Dual clocks (`vidyagym/data/recorder.py`):**
  - `t_s`: **game-simulation seconds** (authoritative bridge `sim_t` when exposed, else `wall_t_s * speed`). Used by `hours=`, `episode_dt()`, and world-model / policy training — so `1×` and `4×` episodes have identical `dt` and native-speed MP4s, and merge cleanly via `vg.Dataset.merge()`.
  - `wall_t_s`: **monotonic wall-clock seconds**. Used for `wall_duration_s`, `achieved_speed`, and `$/game-hour` accounting.

---

## 4. Exact Reuse Boundary (Build vs. Collect)

| Component | Build (`$vidyagym`) | Collect (`$vidyagym-collect`) |
|---|---|---|
| Modal / GCP GPU config (`examples/deploy/modal-codex.yaml`) | Shared | **100% reused** |
| Workspace sync, Steam auth & hard deadline (`vidyagym deploy run`) | Shared | **100% reused** |
| Workspace bootstrap (`vidyagym init .`) | Shared | **100% reused** |
| Package install (`vidyagym install ./vidyagym-<id>`) | Mutates package until verified | **100% reused (package kept immutable)** |
| Warm host (`vidyagym host launch` / `attach=True` / `host stop --all`) | Shared | **100% reused** |
| Launch guard (`vidyagym/runtime/launch/guard.py`) | Shared | **100% reused** |
| Teacher development methodology (`references/teacher-development.md`) | Shared | **100% reused** |
| Remote runner script | `examples/deploy/build-env.sh` | `examples/deploy/collect-data.sh` |
| Per-game launcher script | `examples/ror2/stage.sh` | `examples/ror2/collect.sh` |
| Final gate | `vidyagym verify --require-solvable --require-media --require-timescale` | `ds.validate().raise_for_errors()` |

---

## 5. Why Speedup Must Be Built In (Economics)

Parallel GPUs reduce wall-clock wait time, **not dollar cost** (`M` GPUs still burn the same GPU-hours). Only **engine speedup (`S×`)** and **multi-worker packing (`W×`)** reduce `$/game-hour`:

| Target (8 Hz = 28.8k decisions/hr) | 1× × 1 L4 | 4× × 1 L4 | 4× × 4 L4s |
|---|---:|---:|---:|
| **10 game-hours** *(single-task BC / VLA / WM pilot)* | ~12.5h (~$10) | **~3.1h (~$2.50)** | **~47m (~$2.50)** |
| **100 game-hours** *(strong single-game WM + specialist policy)* | ~5.2d (~$100) | **~31h (~$25)** | **~7.8h (~$25)** |
| **1,000 game-hours** *(multi-game / large-scale pretraining)* | ~52d (~$1,000) | **~13d (~$250)** | **~3.2d (~$250)** |

*(Assumes ~80% net efficiency after resets/encoding and ~$0.80/hr Modal L4.)*
