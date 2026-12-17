#!/usr/bin/env bash
# Build, verify, and smoke-train a challenging Team Fortress 2 Soldier rocket jump
# environment on Modal L4 using Codex (`gpt-6.2-astra`).
# Re-running the same script resumes automatically from OUT_DIR.
#
# Prerequisites:
#   vidyagym deploy steam login
#   export OPENAI_API_KEY=...
set -euo pipefail

CLUSTER="${CLUSTER:-tf2-rocket-jump-l4}"
OUT_DIR="${OUT_DIR:-./examples/tf2/rocket_jump_out}"

cleanup() { vidyagym deploy down "${CLUSTER}" --yes || true; }
trap cleanup EXIT

# 1. Provision GPU box from composable YAML (isolated per-cluster workspace volume + cached Steam library)
vidyagym deploy up -c examples/deploy/modal-codex.yaml -n "${CLUSTER}"

# 2. Sync workspace up, run Codex with $vidyagym, and always sync workspace back down (even on error)
vidyagym deploy run "${CLUSTER}" -w "${OUT_DIR}" --with-steam-auth -- bash -lc '
  printenv OPENAI_API_KEY | codex login --with-api-key >/dev/null 2>&1 || true
  vidyagym init .
  codex exec --model gpt-6.2-astra -c model_reasoning_effort=high --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check \
    "Use \$vidyagym to build a challenging Team Fortress 2 (TF2) Soldier rocket jump environment on a real, non-trivial multi-stage community rocket jump map (such as jump_quba, jump_beef, jump_academy2, jump_4starters, or another verified classic multi-stage TF2 jump .bsp fetched via checksum-pinned downloads: in vidyagym.yaml, never bundled in the package) featuring genuine rocket-jump mechanics: high vertical rocket jumps, long-gap air-strafes, wall jumps, and chained/pogo multi-rocket jumps across multiple stages/checkpoints. Drive the real rendered 64-bit Linux TF2 engine with authentic Soldier first-person RGB frames and HUD, real low-level Soldier controls (movement, smooth yaw/pitch aim, jump, crouch/duck, primary attack, reload — no teleportation or physics cheats), configurable reset_options (map, start_stage, target_stage, loadout such as stock rocket launcher / rocket jumper / gunboats, jump-server ammo/health regen toggle, and timescale speed), dense multi-term RL rewards (stage/checkpoint progress, 3D distance shaping toward the active jump landing zone/trigger, rocket-jump progress without rewarding idle standing, fall/reset penalty, stage clear & course completion bonuses, with do_nothing <= 0), a strong low-level scripted teacher that executes genuine crouch-jump + flick + rocket-fire + air-strafe + wall/chained jumps to clear the course decisively (using verify_options for fast cold-build verification under 25 MB while verifying a full multi-stage course run in NOTES.md), full vidyagym verify ./vidyagym-tf2 --require-solvable, visual inspection of forensics renders, and RGB smoke training + held-out 1x evaluation."
'
