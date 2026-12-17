# VidyaGym Lean Architecture & Design

For the proposed build workflow, check ownership and recording of scored episodes, see [Verify the episode you show](VERIFICATION_DESIGN.md).

## 1. Core Thesis

VidyaGym is **not** an agent harness and **not** a one-off simulator script generator.
VidyaGym is a **standardized real-game Gymnasium platform** for building, verifying, and scaling real-pixel RL, VLM/System-1 policy, and world-model environments across PC/Steam games.

**Two guiding principles:**
1. **Keep the full platform** — everything that makes real-game environments standardized, reproducible, multi-agent/multi-POV, and trainable at scale (`gym/`, `wrappers/`, `policies/`, `fingerprints`, native Steam, `deploy/`, `train/`, `vidyagym-capture`).
2. **Zero source-code spelunking for agents** — ship one open-standard skill (`.agents/skills/vidyagym/SKILL.md`) backed by small, progressive-disclosure `references/*.md` files so Codex CLI, Claude Code, and Cursor never need to read internal `vidyagym` source files unless they genuinely hit an edge case.

---

## 2. Boundary: What VidyaGym Owns vs. What the User Owns

| Concern | Owner | Why |
|---|---|---|
| **Agent harness & local agent sandboxing** (Codex CLI, Claude Code, Cursor, OS/Docker isolation) | **User** | Frontier coding agents already provide their own loops, tools, and sandboxes. Maintaining custom agent wrappers + a Docker builder container + FastAPI `HostServer` RPC proxy adds complexity without value. |
| **Standardized real-game Gymnasium interface** (`VidyaEnv`, `STANDARD_ACTION_SPACE`, `DiscreteActions`, `FrameStack`, `ActionHistory`, `Record`, `traces`) | **VidyaGym** | Required for generalist multi-game policies and world models (uniform keyboard/mouse/mu-law look action space, real RGB frames, synchronized `(pixels, action, reward, done)` trajectories, timing/frame-age guarantees). |
| **Policies & RL adapters** (`gym/policies/` including `random`, `legal`, `jev`/`systemone`; `train/` SB3 + BC warm-start) | **VidyaGym** | Lets users run VLM/System-1 policies, scripted teachers, BC warm-start, and SB3 RL policies across any VidyaGym env without per-game glue. |
| **Real frame capture (`vidyagym-capture`) & N-POV multi-agent support** | **VidyaGym** | Fast native Rust capture (X11/Vulkan SHM, Win32, macOS) supporting both high-FPS single-POV and synchronized N-POV per-agent RGB frames (`obs[aid]["pixels"]` for all `N` agents via spectator sweep on a held tick, toggleable via `capture_agents`). |
| **Package integrity, fingerprints & transactional game attachment** (`vidyagym.yaml`, `fingerprints`, `install`/`attach`/`detach`, launch guard) | **VidyaGym** | Cryptographically ties qualification receipts and recorded world-model/RL datasets to exact `steam_app_id` / `steam_build_id` + source + bridge versions, and guarantees user Steam installs and saves are never corrupted. |
| **Native Steam discovery & DepotDownloader auth/fetch** (`games`, `steam login/fetch`) | **VidyaGym** | Finds installed games across platforms (`libraryfolders.vdf` / `appmanifest_*.acf`) and fetches owned depots via QR auth without storing passwords. |
| **Deterministic verification & visual forensics** (`qualify`, `forensics`) | **VidyaGym** | Proves real changing frames, multi-POV distinctness, `do_nothing == 0`, action sensitivity, timing/frame-age parity, teacher solvability, and records `teacher.mp4`, `teacher_multiview.mp4`, `teacher_pov_grid.png`, contact sheets, motion strips, and speedup sweeps. |
| **Cloud GPU game machines & rollout fleets** (`vidyagym deploy` — Modal, SkyPilot/GCP, GCP Windows, fleet) | **VidyaGym** | Headless cloud GPUs that actually render real Steam/Proton/Source 2 games (Xorg + Vulkan X11 SHM WSI + Proton/DXVK + Steam depots) are core to both env building and parallel world-model/RL data collection. VidyaGym provisions the ready GPU host; the user runs any agent or training script directly on it. |
| **Open-standard agent skill + modular `references/`** (`.agents/skills/vidyagym/`) | **VidyaGym** | Gives any coding agent the exact contracts, copy-pasteable templates, and CLI assertions up front so it spends 100% of its time on the game engine. |

---

## 3. Skill + Progressive-Disclosure `references/` Layout

Empirically, during our CS2 5v5 `gpt-6.2-astra` run, Astra booted native CS2 and captured **all 10 distinct 3D POVs from one held tick in 5m 25s**, then burned ~5 minutes reading 10 internal `vidyagym/` source files (`models.py`, `manifest.py`, `installed.py`, `adapter.py`, `connection.py`, `check.py`, `launch/`, `rollout.py`, `wrappers.py`, `traces/verify.py`) simply because our single `SKILL.md` didn't document the exact contracts.

We solve this cleanly with **progressive disclosure** (keep `SKILL.md` ~100 lines; load only the reference needed for the current task):

```text
.agents/skills/vidyagym/
├── SKILL.md                         # ~100 lines: invariants, workflow, commands, and reference index
├── agents/openai.yaml               # 10 lines: Codex / Cursor / Claude metadata
└── references/
    ├── package-and-plugin.md        # ~130 lines: exact vidyagym.yaml keys, minimal 1-agent & N-agent/N-POV plugin.py, tasks.py, teacher.py, schema fields
    ├── bridge-and-capture.md        # ~120 lines: Bridge v3 JSON wire format, vidyagym-capture API, 10-POV held-tick spectator sweep, capture_agents, host_timescale
    ├── qualify-and-forensics.md     # ~100 lines: exact assertions of bridge check, qualify (--world-model), forensics (pov_grid, multiview.mp4), package check
    └── policies-and-training.md     # ~80 lines: plugging in teacher.py, random/legal/jev/systemone policies, BC/SB3 training, and trajectory collection
```

---

## 4. What We Cut (Genuine Dead Weight Only)

Already removed on branch `lean`:
- **`vidyagym/builder/`** (~7,459 LOC, 26 Python files + 10 fragmented skills + 10 prompt templates + 3 workflow YAMLs + Docker builder sandbox + agent harnesses).

Remaining cleanup pass (zero product loss):

| Target | Size | Replacement / Reason |
|---|---:|---|
| **`vidyagym/vendor/universal_modder/`** + `vidyagym um` CLI | **462 files** (2,991 Python LOC + ~450 `.md` files) | Removes 75% of tracked files in the repo. Agents already have bash (`strings`, `dotnet`, `ilspycmd`, `nm`, `rg`). Replace the only live dependency (Steam library scanning) with ~80 lines of native stdlib Python parsing `libraryfolders.vdf` + `appmanifest_*.acf`. |
| **`vidyagym/runtime/host/server.py` + `remote.py`** + `vidyagym host serve` | **~750 LOC** | HTTP HostServer / RemoteHost only existed to bridge the deleted Docker builder sandbox back to the host. `LocalHost` handles everything directly. |
| **`vidyagym/package/docs.py`** + `vidyagym docs` CLI | **571 LOC** | Heavy auto-generator that writes 4 redundant markdown files (`README.md`, `INSTALLATION.md`, `EVIDENCE.md`, `AGENTS.md`) inside every game package and fails `package check` on doc drift. |
| **Stale `docs/`** (`docs/archive/*` + obsolete builder/pipeline docs) | **~18 files** | Most document deleted builder/sandbox internals. Keep only concise, accurate docs: short `README.md`, `docs/ARCHITECTURE.md`, `docs/BRIDGE_PROTOCOL.md`, `docs/LEAN_DESIGN.md`. |

*(Explicitly KEPT: `gym/`, `wrappers/`, `policies/` including `jev`/`systemone`, `traces/`, `qualification/`, `forensics`, `fingerprints`, `install`/`attach`/`detach`, `steam.py`, `deploy/` across Modal/SkyPilot/GCP/Windows/fleet, `train/`, `capture/`.)*

---

## 5. High-Leverage Fixes & World-Model Readiness Touchpoints

### Continuous Modification & Workflow Discipline (Adopted from `game-autoresearch`)
- **Modify / Extend an Existing Package:** General game-wide `bridge/` stays decoupled from task Python (`tasks.py`, `teacher.py`, `vidyagym.yaml`), so adding a new map/task, reward shaping, or `capture_agents` profile only edits Python and re-runs `vidyagym qualify` + `vidyagym forensics`.
- **Progressive-disclosure skill (`SKILL.md` + `references/*.md`):** Agents read short focused reference docs instead of spelunking internal `vidyagym` source files.
- **`NOTES.md` + git-ratchet discipline:** Log every hypothesis, engine quirk, throughput number, and verification receipt in workspace `NOTES.md` so multi-round runs stay coherent.
- **Profile throughput & speedup early:** Measure `reset_ms`, `step_hz`, `capture_ms` (1-POV vs N-POV), and `max_stable_speed` right after the bridge works — before long RL training or multi-worker world-model collection.
- **Strict 3-tier disjoint seeds (`train` / `val` / `test`):** Keep teacher tuning, qualification, training, and held-out world-model eval seeds strictly disjoint.
- **Clean-room IP hygiene (`.game_data/` / `notes/`):** Decompiled assemblies and extracted map dumps stay outside `vidyagym-<id>/` so packages remain BYOL-clean.

### Technical Touchpoints (Aligned with `docs/internal/WORLD_MODEL_ENGINE_DESIGN.md`)

1. **Multi-agent & Multi-POV `Record` + `traces/` (`gym/wrappers.py`, `gym/traces/`)**
   - Fix `Record` and `traces/verify.py` to natively handle dict rewards (`{aid: float}`) and per-agent RGB frames (`{aid: (H, W, 3)}`) so `vidyagym play`, `vidyagym trace`, and future `vidyagym collect` work seamlessly for `N = 1` and `N = 10`.
2. **Selectable POV Mode (`capture_agents`)**
   - Multi-agent envs can support `capture_agents="all" | ("ct_0",)` so the exact same env serves both synchronized 10-POV multi-view collection and high-FPS (15–30 Hz) single-POV world-model training.
3. **World-Model Qualification Readiness (`qualify --world-model`)**
   - Built directly on our existing `timing.py`, `meter.py`, `probe.py`, and `qualification/runner.py`: add explicit `wm_alignment` (`< 2%` frozen frames under motion + probe latency), `wm_visuals` (fixed aspect ratio, zero black/magenta frames across resets), and `wm_reset_diversity` (distinct starts across seeds).
4. **Tighter BYOL Packaging Hygiene (`package check --strict`)**
   - Reject vendored SDK trees, copied game DLLs, and decompiler dumps outside `notes/` so packages are safe for public Hugging Face distribution.
5. **Reconcile Legacy Single-Agent Tests**
   - Update the ~38 legacy single-agent tests in `tests/test_core.py` and `tests/test_qualification.py` to match multi-agent-by-default `VidyaEnv` so the entire test suite is 100% green.

---

## 6. Execution Order (When Approved)

1. **Cleanup dead weight:** delete `vidyagym/vendor/universal_modder/` (native VDF/ACF Steam discovery), delete `runtime/host/{server,remote}.py`, delete `package/docs.py`, prune stale `docs/`, and update `README.md`.
2. **Author `.agents/skills/vidyagym/references/*.md`** (`package-and-plugin.md`, `bridge-and-capture.md`, `qualify-and-forensics.md`, `policies-and-training.md`) and tighten `SKILL.md` to ~100 lines.
3. **Fix multi-agent `Record` + `traces/` + legacy tests** and verify `ruff`, `lint-imports`, and full `pytest` are 100% green.
4. **Re-run CS2 5v5 (10-POV) with `gpt-6.2-astra`** using the updated skill + references to confirm zero source-code spelunking and full 10-POV `teacher_pov_grid.png` + `teacher_multiview.mp4` output.
