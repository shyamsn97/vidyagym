#!/usr/bin/env bash
# Build, verify, and smoke-train a Balatro Ante 1 (Small Blind -> Big Blind -> Boss Blind)
# environment on Modal L4.
# Re-running the same script resumes automatically from OUT_DIR.
#
# Prerequisites:
#   vidyagym deploy steam login
#   export OPENAI_API_KEY=...
set -euo pipefail

CLUSTER="${CLUSTER:-balatro-ante1-l4}"
OUT_DIR="${OUT_DIR:-./examples/balatro/ante1_out}"

cleanup() { vidyagym deploy down "${CLUSTER}" --yes || true; }
trap cleanup EXIT

# 1. Provision GPU box from composable YAML (isolated per-cluster workspace volume + cached Steam library)
vidyagym deploy up -c examples/deploy/modal-codex.yaml -n "${CLUSTER}"

# 2. Sync workspace up, run Codex with $vidyagym, and always sync workspace back down (even on error)
vidyagym deploy run "${CLUSTER}" -w "${OUT_DIR}" --with-steam-auth -- bash -lc '
  printenv OPENAI_API_KEY | codex login --with-api-key >/dev/null 2>&1 || true
  vidyagym init .
  codex exec --model gpt-6.2-astra -c model_reasoning_effort=high --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check \
    "Use \$vidyagym to build a Balatro environment where the agent plays through a full Ante 1 run (Small Blind, Big Blind, shop, and Boss Blind) with configurable deck, stake, and seed reset options, real rendered RGB frames, honest score/ante rewards, a strong low-level scripted teacher that clears Ante 1, cold-build verification via vidyagym verify --require-solvable, and RGB smoke training."
'
