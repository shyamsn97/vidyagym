#!/usr/bin/env bash
# Collect diverse Risk of Rain 2 trajectories on Modal L4 using $vidyagym-collect.
# Mirrors examples/ror2/stage.sh: deploy up -> deploy run -w OUT_DIR --sync-workspace -> deploy down.
# Re-running the same script resumes automatically from OUT_DIR.
#
# Prerequisites:
#   vidyagym deploy steam login
#   export OPENAI_API_KEY=...
set -euo pipefail

VIDYAGYM="${VIDYAGYM:-$([ -x .venv/bin/vidyagym ] && echo .venv/bin/vidyagym || echo vidyagym)}"
CLUSTER="${CLUSTER:-ror2-collect-l4}"
PKG_DIR="${PKG_DIR:-./examples/ror2/stage_out_1211_1642/vidyagym-ror2}"
OUT_DIR="${OUT_DIR:-./examples/ror2/collect_out}"
REQUEST="${REQUEST:-Collect diverse 8 Hz RGB gameplay trajectories on ror2/stage (action_repeat=1) for both policy and world-model training. Start from a baseline with the default teacher, analyze coverage gaps with named native descriptors, author distinct teacher variants (e.g. alternate routes, strafing/kiting, obstacle recovery, combat/interaction variety, and supported reset overrides), pilot each against baseline, merge train and validation splits with disjoint seed families, and validate the final dataset.}"

cleanup() { "${VIDYAGYM}" deploy down "${CLUSTER}" --yes || true; }
trap cleanup EXIT

mkdir -p "${OUT_DIR}"
if [[ ! -d "${OUT_DIR}/vidyagym-ror2" && -d "${PKG_DIR}" ]]; then
  cp -R "${PKG_DIR}" "${OUT_DIR}/vidyagym-ror2"
fi

"${VIDYAGYM}" deploy up -c examples/deploy/modal-codex.yaml -n "${CLUSTER}"

"${VIDYAGYM}" deploy run "${CLUSTER}" -w "${OUT_DIR}" --sync-workspace --with-steam-auth -- \
  bash -lc "$(<examples/deploy/collect-data.sh)" -- ror2/stage "${REQUEST}"
