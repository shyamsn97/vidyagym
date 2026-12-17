#!/usr/bin/env bash
# Collect 60 FPS Risk of Rain 2 episodes + train Waypoint-1.5 + 4-step Self-Forcing LoRA + SCWM
# on Modal L4 with live W&B curves and GT|Rollout MP4s + PNG strips.
#
# Usage:
#   bash examples/ror2/wm.sh
#   EPISODES=30 LORA_STEPS=400 bash examples/ror2/wm.sh
set -euo pipefail

VIDYAGYM="${VIDYAGYM:-$([ -x .venv/bin/vidyagym ] && echo .venv/bin/vidyagym || echo vidyagym)}"
CLUSTER="${CLUSTER:-ror2-wm-l4}"
PKG_DIR="${PKG_DIR:-./examples/ror2/stage_out/vidyagym-ror2}"
OUT_DIR="${OUT_DIR:-./examples/ror2/wm_out}"
EPISODES="${EPISODES:-16}"
FPS="${FPS:-60}"
ACTION_REPEAT="${ACTION_REPEAT:-4}"
MAX_STEPS="${MAX_STEPS:-240}"
RESET_SKIP="${RESET_SKIP:-30}"
STATE_STEPS="${STATE_STEPS:-500}"
LORA_STEPS="${LORA_STEPS:-200}"
LORA_LR="${LORA_LR:-5e-5}"
MAX_WALL_MIN="${MAX_WALL_MIN:-15}"
WANDB_PROJECT="${WANDB_PROJECT:-vidyagym-wm}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-ror2-60fps-sf-lora-l4}"

cleanup() { "${VIDYAGYM}" deploy down "${CLUSTER}" --yes || true; }
trap cleanup EXIT

mkdir -p "${OUT_DIR}"
if [ -d "${PKG_DIR}" ]; then
  rm -rf "${OUT_DIR}/vidyagym-ror2"
  cp -R "${PKG_DIR}" "${OUT_DIR}/vidyagym-ror2"
fi

"${VIDYAGYM}" deploy up -c examples/deploy/modal-wm.yaml -n "${CLUSTER}"

"${VIDYAGYM}" deploy run "${CLUSTER}" -w "${OUT_DIR}" --with-steam-auth -- bash -lc "
  set -euo pipefail
  export PATH=\"/root/vidyagym-venv/bin:\$PATH\"
  export WANDB_API_KEY=\"${WANDB_API_KEY:-}\"
  export HF_HOME=/workspace/.hf_cache

  uv pip install --python /root/vidyagym-venv/bin/python -e ./vidyagym-ror2 --no-deps
  vidyagym install ./vidyagym-ror2

  rm -rf dataset_60fps
  vidyagym collect ror2/stage \
    --out dataset_60fps \
    --episodes '${EPISODES}' \
    --fps '${FPS}' \
    --action-repeat '${ACTION_REPEAT}' \
    --max-steps '${MAX_STEPS}' \
    --reset-skip-frames '${RESET_SKIP}' \
    --frame 640x360 \
    --mix teacher:0.5,noisy_teacher:0.3,random:0.2 \
    --seed 3000 \
    --val-frac 0.125

  rm -rf runs/ror2_60fps_sf
  vidyagym wm train \
    --data dataset_60fps \
    --out runs/ror2_60fps_sf \
    --base-model Overworld/Waypoint-1.5-1B-360P \
    --codec taehv1_5 \
    --lora-r 8 \
    --state-steps '${STATE_STEPS}' \
    --lora-steps '${LORA_STEPS}' \
    --seq-len 8 \
    --batch-size 2 \
    --grad-accum 2 \
    --lr '${LORA_LR}' \
    --checkpoint-every 100 \
    --max-wall-minutes '${MAX_WALL_MIN}' \
    --wandb-project '${WANDB_PROJECT}' \
    --wandb-run-name '${WANDB_RUN_NAME}'
"
