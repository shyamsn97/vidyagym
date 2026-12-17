#!/usr/bin/env bash
# Build, verify, and smoke-train a 10-agent 5v5 CS2 Dust II environment on Modal L4.
# Re-running the same script resumes automatically from OUT_DIR.
#
# Prerequisites:
#   vidyagym deploy steam login
#   export OPENAI_API_KEY=...
set -euo pipefail

CLUSTER="${CLUSTER:-cs2-dust2-match-l4}"
OUT_DIR="${OUT_DIR:-./examples/cs2/dust2_5v5_match_out}"

cleanup() { vidyagym deploy down "${CLUSTER}" --yes || true; }
trap cleanup EXIT

# 1. Provision GPU box from composable YAML (`~/.local/share/Steam` & `~/vidyagym-workspaces`
#    persist on the Modal volume across runs)
vidyagym deploy up -c examples/deploy/modal-codex.yaml -n "${CLUSTER}"

# 2. Sync workspace up, run Codex with $vidyagym, and always sync workspace back down (even on error)
vidyagym deploy run "${CLUSTER}" -w "${OUT_DIR}" --with-steam-auth -- bash -lc '
  printenv OPENAI_API_KEY | codex login --with-api-key >/dev/null 2>&1 || true
  vidyagym init .
  codex exec --model gpt-6.2-astra -c model_reasoning_effort=high --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check \
    "Use \$vidyagym to build a full 5v5 CS2 Dust II competitive match (MR-12) environment where all 10 players are simultaneous RL agents."
'
