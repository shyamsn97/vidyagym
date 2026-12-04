# `vidyagym.deploy`

Cloud and GPU infrastructure for VidyaGym: provisions, configures, verifies, bakes, and scales remote GPU machines (GCP NVIDIA L4 via SkyPilot Python SDK, Modal GPU Sandboxes, and GCE Windows fallbacks) with headless Xorg, `fluxbox`, dummy audio, `umu-launcher`, `GE-Proton`, `vidyagym`, and `vidyagym-capture`.

## Setup

```bash
# GCP (SkyPilot) + dev tools
uv sync --python 3.11 --extra gcp --extra dev

# Modal GPU Sandboxes (~8s warm NVIDIA L4 boot, zero SSH setup)
uv sync --python 3.11 --extra modal --extra dev
uv run modal token new

# Or both providers together
uv sync --python 3.11 --extra deploy --extra dev
```

## Quick Start

```bash
# Phase 0 — Verify cloud setup, launch GPU VM, and run full 7-check smoke suite
uv run vidyagym deploy doctor
uv run vidyagym deploy up --name dev --config vidyagym/deploy/configs/gcp-l4-dev.yaml
uv run vidyagym deploy smoke dev
uv run vidyagym deploy status
uv run vidyagym deploy ssh dev
uv run vidyagym deploy down dev --yes

# Phase 1 — Steam game acquisition & Remote Execution (Mode A tunnel / Mode B job)
uv run vidyagym deploy steam login
uv run vidyagym deploy steam fetch dev --app-id 2868840 --os linux --bucket my-private-steam-cache

# Mode A: Remote HostServer over loopback SSH tunnel (for local driver/agent)
uv run vidyagym deploy serve dev --workspace examples/sts2

# Mode B: Tracked SkyPilot job directly on the VM + automatic evidence/ sync back
uv run vidyagym deploy run dev --workspace examples/sts2 -- \
  vidyagym qualify sts2/boss_fight

# Phase 2 — Bake a private pre-provisioned GCE image (~60s boots)
uv run vidyagym deploy image build --config vidyagym/deploy/configs/gcp-l4-dev.yaml
uv run vidyagym deploy image list
uv run vidyagym deploy up --name fast-dev --baked

# Phase 3 — Multi-instance per GPU pool & Multi-VM managed spot fan-out
uv run vidyagym deploy fleet pool-up dev --instances 4 --base-port 7800 \
  --cmd 'vidyagym host serve --workspace ~/vidyagym-workspaces/sts2 --port {port} --approve auto'
uv run vidyagym deploy fleet pool-status dev
uv run vidyagym deploy fleet pool-stop dev

uv run vidyagym deploy fleet launch --name eval-batch --workers 4 --baked \
  --workspace examples/sts2 \
  --gcs-output gs://my-private-bucket/rollouts/eval-batch \
  --cmd 'vidyagym qualify sts2/boss_fight'
uv run vidyagym deploy fleet queue

# Modal GPU Sandboxes (fast ~8s warm L4 boot via userspace X11-SHM Vulkan WSI + 60 Hz Xorg dummy)
# Supports native Linux Vulkan/OpenGL games and 64-bit Windows Direct3D 11/12 games (DXVK + vkd3d-proton).
# (32-bit Windows games require GCP L4 because Modal gVisor does not execute x86-32 binaries.)
uv run vidyagym deploy up --config vidyagym/deploy/configs/modal-l4-dev.yaml --name modal-dev
uv run vidyagym deploy smoke modal-dev
uv run vidyagym deploy serve modal-dev --workspace examples/sts2
uv run vidyagym deploy run modal-dev -- vidyagym doctor --json
uv run vidyagym deploy down modal-dev --yes
```

> Backwards compatibility: `vg-infra` is also installed as an alias for `vidyagym deploy`.

## Examples

End-to-end Modal L4 build & training drivers live in [`examples/deploy/`](../../examples/deploy/):

- `examples/deploy/build_cs2_aim.py` — Build + qualify a Counter-Strike 2 aim environment on Modal L4
- `examples/deploy/train_cs2_aim.py` — Train a pixel-only PPO policy on CS2 with auto-timescale & HD video capture
- `examples/deploy/build_ror2.py` — Build a Risk of Rain 2 environment on Modal L4 (Windows 64-bit Unity + BepInEx + DXVK)
- `examples/deploy/build_sts2_boss.py` — Build a Slay the Spire 2 boss environment on Modal L4

## Development

```bash
uv run ruff check vidyagym/deploy tests/deploy
uv run pytest tests/deploy
```
