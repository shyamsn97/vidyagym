#!/usr/bin/env bash
# Remote Linux collection job. Mirrors examples/deploy/build-env.sh:
# deploy run owns the hard deadline and workspace sync, even on failure.
set -euo pipefail
env_id="${1:?environment id required (e.g. ror2/stage)}"
request="${2:?collection request required}"
id="${env_id%%/*}"
pkg="vidyagym-$id"
dataset_dir="${VIDYAGYM_DATASET_DIR:-dataset}"
harness="${VIDYAGYM_HARNESS:-codex}"

case "$harness" in
  codex)
    printf '%s\n' "${OPENAI_API_KEY:?}" | codex login --with-api-key
    ;;
  claude)
    if [[ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" && -z "${ANTHROPIC_API_KEY:-}" ]]; then
      echo "Set CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY for VIDYAGYM_HARNESS=claude" >&2
      exit 1
    fi
    export IS_SANDBOX=1
    ;;
  *)
    echo "Unsupported VIDYAGYM_HARNESS=$harness (expected codex or claude)" >&2
    exit 2
    ;;
esac

vidyagym init .
mkdir -p notes runs teachers

if [[ -d "./$pkg" ]]; then
  vidyagym install "./$pkg"
fi

stop_host() { vidyagym host stop "$id" --all >/dev/null 2>&1 || true; }

# Reserve 3 minutes before VIDYAGYM_DEADLINE_EPOCH for host stop + dataset validation.
seconds=""
if [[ -n "${VIDYAGYM_DEADLINE_EPOCH:-}" ]]; then
  seconds=$((VIDYAGYM_DEADLINE_EPOCH - $(date +%s) - 180))
  (( seconds > 60 )) || { echo "Insufficient time left before deadline" >&2; exit 124; }
fi

skill_intro="Use \$vidyagym-collect from the workspace root on $env_id (package ./$pkg)."
if [[ "$harness" == "claude" ]]; then
  skill_intro="Use the vidyagym-collect skill (.claude/skills/vidyagym-collect/SKILL.md) from the workspace root on $env_id (package ./$pkg)."
fi

prompt="$skill_intro $request
Keep one warm host running across batches, develop teacher variants in ./teachers/,
write rerunnable collection and analysis scripts in the workspace root, publish the
validated merged VidyaDataset at ./$dataset_dir, write coverage and cost summary to
./REPORT.md, and run \`vidyagym host stop $id --all\` before exiting."

set -m
if [[ "$harness" == "codex" ]]; then
  codex_model="${CODEX_MODEL:-gpt-6.2-astra}"
  codex_effort="${CODEX_REASONING_EFFORT:-high}"
  codex exec --model "$codex_model" -c "model_reasoning_effort=$codex_effort" \
    --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check \
    "$prompt" &
else
  claude_model="${CLAUDE_MODEL:-opus}"
  claude_args=(-p --model "$claude_model" --dangerously-skip-permissions --verbose --output-format stream-json)
  if [[ -n "${CLAUDE_EFFORT:-}" ]]; then
    claude_args+=(--effort "$CLAUDE_EFFORT")
  fi
  if [[ -n "${VIDYAGYM_MAX_BUDGET_USD:-}" ]]; then
    claude_args+=(--max-budget-usd "$VIDYAGYM_MAX_BUDGET_USD")
  fi
  claude "${claude_args[@]}" "$prompt" &
fi
pid=$!
set +m
trap 'kill -TERM -- "-$pid" 2>/dev/null || true; stop_host' EXIT

rc=0
if [[ -n "$seconds" ]]; then
  timeout "$seconds" tail --pid="$pid" -f /dev/null || rc=$?
  (( rc == 0 || rc == 124 )) || exit "$rc"
fi

if (( rc == 0 )) || ! kill -0 "$pid" 2>/dev/null; then
  wait "$pid" || rc=$?
else
  kill -TERM -- "-$pid" || true
  sleep 10
  kill -KILL -- "-$pid" 2>/dev/null || true
  wait "$pid" || true
fi

stop_host
trap - EXIT

if [[ -f "$dataset_dir/meta/episodes.jsonl" ]]; then
  python3 -c 'import sys, vidyagym as vg; ds = vg.Dataset(sys.argv[1]); ds.validate().raise_for_errors(); print(ds.summary())' "$dataset_dir"
fi
exit "$rc"
