#!/usr/bin/env bash
# Build and verify a configurable Risk of Rain 2 stage environment on Modal L4.
# Re-running the same script resumes automatically from OUT_DIR.
#
# Prerequisites:
#   vidyagym deploy steam login
#   export OPENAI_API_KEY=...
set -euo pipefail

VIDYAGYM="${VIDYAGYM:-$([ -x .venv/bin/vidyagym ] && echo .venv/bin/vidyagym || echo vidyagym)}"
CLUSTER="${CLUSTER:-ror2-stage-l4}"
OUT_DIR="${OUT_DIR:-./examples/ror2/stage_out}"
CONFIG="${CONFIG:-examples/deploy/modal-${VIDYAGYM_HARNESS:-codex}.yaml}"

cleanup() { "${VIDYAGYM}" deploy down "${CLUSTER}" --yes || true; }
trap cleanup EXIT

# 1. Provision GPU box from composable YAML (isolated per-cluster workspace volume + cached Steam library)
"${VIDYAGYM}" deploy up -c "${CONFIG}" -n "${CLUSTER}"

# deploy run syncs the package, notes and diagnostics before cleanup, even on failure.
"${VIDYAGYM}" deploy run "${CLUSTER}" -w "${OUT_DIR}" --sync-workspace --with-steam-auth -- \
  bash -lc "$(<examples/deploy/build-env.sh)" -- ror2 \
  'Build a Risk of Rain 2 environment whose default teacher reliably clears a full stage with authentic settings and smooth, human-like aim and movement. Support reset options for stage/scene, survivor, starting items and equipment, difficulty and teleporter objective. Report activation and configured runs separately. Maximize verified acceleration without changing simulation work (target 10x real time, stretch 20x+).'
