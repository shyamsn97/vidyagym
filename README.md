# VidyaGym

Turn owned PC and Steam games into standardized, verified, real-pixel **Gymnasium** environments for RL policies, VLM/System-1 agents, and interactive world models.

VidyaGym drives the **actual rendered game engine** (native Linux, macOS, Windows, or Proton/DXVK) with fast native frame capture (`vidyagym-capture`), a uniform cross-game keyboard/mouse action space (`STANDARD_ACTION_SPACE`), multi-agent & N-POV support, cryptographic game/source fingerprints, single-command verification, pure-PyTorch BC + PPO training, and cloud GPU provisioning.

---

## Install

```bash
uv sync                       # core library + CLI
uv sync --extra train         # + PyTorch BC & PPO training (1-agent & N-agent)
uv sync --extra deploy        # + Modal & SkyPilot/GCP cloud GPU deployment
uv sync --extra jev           # + System-1 / VLM policy support
```

---

## Quick Start

```bash
# Initialize a workspace with $vidyagym and $vidyagym-collect
vidyagym init ./my-game-env && cd my-game-env

# Ask your coding agent (Codex CLI / Claude Code / Cursor):
# "Use $vidyagym to build a 5v5 CS2 Dust II environment."
```

Or use any built environment directly in Python:

```python
import vidyagym

env = vidyagym.make("cs2/dust2_5v5")
obs, info = env.reset(seed=42)

# Uniform multi-agent dict-keyed interface (1-agent is len(env.agents) == 1)
# obs["ct_0"]["pixels"] .. obs["t_4"]["pixels"] -> real (H, W, 3) uint8 RGB frames
action = env.sample_action()
obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

## Collect once, train two ways

On a host with the RoR2 package installed:

```python
import vidyagym as vg

ds = vg.collect("ror2/stage", policy="teacher", decisions=960, fps=8,
                action_repeat=1, split="train", out="runs/ror2/baseline")
ds.validate().raise_for_errors()
```

Use `$vidyagym-collect` to measure gaps, try individual teacher variants and
review demonstrations. `vg.record` supports custom intervention loops.
`vg.Dataset` feeds both policy and world-model training; expert imitation
requires reviewed decisions. See the [API and RoR2 examples](docs/DATASET_IMPLEMENTATION.md).

---

## Core CLI

```bash
vidyagym init [dir]                        # workspace + build and collection skills
vidyagym doctor                            # check display, capture, Steam/Proton readiness
vidyagym games scan "<game name>"          # inspect binary, engine, launch methods
vidyagym new <id> --game "<game name>"     # scaffold vidyagym-<id>/
vidyagym verify ./vidyagym-<id>            # install + qualify + forensics + multi-POV + BYOL check

# Play, train (pure PyTorch BC + PPO, 1-agent & N-agent), and evaluate at 1x
vidyagym play <id>/<task> --policy <pkg>.teacher:make_teacher --episodes 3
vidyagym train <id>/<task> --teacher auto --out runs/<id>
vidyagym train-eval <id>/<task> runs/<id>/policy.pt --seeds 9101

# Provision a cloud GPU host (Modal / SkyPilot GCP) + fetch owned Steam depots
vidyagym deploy up vidyagym/deploy/configs/modal-l4-dev.yaml
vidyagym deploy steam fetch <cluster> <steam_app_id>
vidyagym deploy run <cluster> --workspace . -- <command>
vidyagym deploy down <cluster> --yes
```

---

## Docs

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — package layers and import boundaries
- [`docs/BRIDGE_PROTOCOL.md`](docs/BRIDGE_PROTOCOL.md) — Bridge Protocol v3 specification
- [`docs/LEAN_DESIGN.md`](docs/LEAN_DESIGN.md) — lean platform & skill architecture
- [`docs/SAFETY_LEGAL_AND_DISTRIBUTION.md`](docs/SAFETY_LEGAL_AND_DISTRIBUTION.md) — BYOL hygiene, save guards, and legal boundaries
