#!/usr/bin/env bash
# Remote Linux job. deploy run owns the hard deadline and sync, even on failure.
set -euo pipefail
id="${1:?adapter id required}"
request="${2:?build request required}"
pkg="vidyagym-$id"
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
mkdir -p notes
run=$(mktemp -d "$PWD/notes/build.XXXXXXXX")
export VIDYAGYM_DEV_DIR="$run"
export VIDYAGYM_BEST_PACKAGE="$run/best.tar"
export VIDYAGYM_VERIFY_REPORT="$run/verify.json"
export VIDYAGYM_VERIFY_LOG="$run/verify.log"

cutoff=${VIDYAGYM_OPTIMIZE_UNTIL_EPOCH:-}
if [[ -z "$cutoff" && -n "${VIDYAGYM_DEADLINE_EPOCH:-}" ]]; then
  cutoff=$((VIDYAGYM_DEADLINE_EPOCH - 1200))
fi
if [[ -n "$cutoff" ]]; then
  seconds=$((cutoff - $(date +%s) - 10))
  (( seconds > 0 )) || { echo "No development time left" >&2; exit 124; }
fi

verify_flags=(--require-solvable --require-media)
if [[ "${VIDYAGYM_REQUIRE_TIMESCALE:-1}" != "0" ]]; then
  verify_flags+=(--require-timescale)
fi

verify_started() {
  [[ -e "$VIDYAGYM_VERIFY_REPORT" || -e "$VIDYAGYM_VERIFY_LOG" ]]
}

report_development() {
  local file
  echo "Development artifacts: $VIDYAGYM_DEV_DIR" >&2
  for file in performance.json trials.jsonl teacher_{first,best,final}.mp4; do
    if [[ ! -s "$VIDYAGYM_DEV_DIR/$file" ]]; then
      echo "Warning: missing default-profile development artifact: $file" >&2
    fi
  done
}

valid_report() {
  [[ -s "$VIDYAGYM_VERIFY_REPORT" ]] && python3 -c '
import json, sys
data = json.load(sys.stdin)
sys.exit(0 if isinstance(data, dict) and "ok" in data else 1)
' < "$VIDYAGYM_VERIFY_REPORT" 2>/dev/null
}

report_ok() {
  python3 -c 'import json, sys; sys.exit(0 if json.load(sys.stdin).get("ok") is True else 1)' < "$VIDYAGYM_VERIFY_REPORT"
}

run_fallback_verify() {
  [[ -s "$VIDYAGYM_BEST_PACKAGE" ]] || return 1
  rm -f "$VIDYAGYM_VERIFY_REPORT"
  rm -rf "${run:?}/$pkg"
  tar -xf "$VIDYAGYM_BEST_PACKAGE" -C "$run"
  [[ -s "$run/$pkg/vidyagym.yaml" ]] || exit 124
  vidyagym host stop "$id" --all || true
  if [[ -d "$pkg" ]]; then
    rm -rf "$run/unfinished"
    mv "$pkg" "$run/unfinished"
  fi
  mv "$run/$pkg" "$pkg"
  local verify_rc=0
  set +e
  vidyagym verify "./$pkg" "${verify_flags[@]}" --output "$VIDYAGYM_VERIFY_REPORT" 2>&1 | tee -a "$VIDYAGYM_VERIFY_LOG"
  verify_rc=${PIPESTATUS[0]}
  set -e
  if valid_report && report_ok; then
    echo "Checkpoint verified; visual review still pending ($run)" >&2
    exit 124
  fi
  if (( verify_rc != 0 )); then
    exit "$verify_rc"
  fi
  exit 1
}

skill_intro="Use \$vidyagym from the workspace root for ./$pkg."
if [[ "$harness" == "claude" ]]; then
  skill_intro="Use the vidyagym skill (.claude/skills/vidyagym/SKILL.md) from the workspace root for ./$pkg."
fi

prompt="$skill_intro $request
Keep development evidence in $VIDYAGYM_DEV_DIR and the best tested package at $VIDYAGYM_BEST_PACKAGE.
Start cold verification before the optimization cutoff${cutoff:+ (epoch $cutoff)}. Wait for this
foreground command to finish and visually review the scored footage:
vidyagym verify ./$pkg ${verify_flags[*]} --output \"$VIDYAGYM_VERIFY_REPORT\" 2>&1 | tee \"$VIDYAGYM_VERIFY_LOG\""

# Give the agent its own process group. Time the wait, not an in-flight cold verify:
# tee opens verify.log immediately while --output writes verify.json atomically on completion.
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
set +m  # Keep foreground recovery commands under deploy's process-group deadline.
trap 'kill -TERM -- "-$pid" 2>/dev/null || true' EXIT
rc=0
if [[ -n "$cutoff" ]]; then
  timeout "$seconds" tail --pid="$pid" -f /dev/null || rc=$?
  (( rc == 0 || rc == 124 )) || exit "$rc"
fi
if (( rc == 0 )) || verify_started || ! kill -0 "$pid" 2>/dev/null; then
  agent_rc=0
  wait "$pid" || agent_rc=$?
  trap - EXIT
  report_development
  if valid_report; then
    report_ok && exit 0 || exit 1
  fi
  if [[ -s "$VIDYAGYM_BEST_PACKAGE" ]]; then
    echo "Verification report missing or incomplete (agent_rc=$agent_rc); verifying checkpoint ($run)" >&2
    run_fallback_verify
  fi
  if (( agent_rc != 0 )); then
    exit "$agent_rc"
  fi
  echo "No completed verification report" >&2
  exit 1
fi

kill -TERM -- "-$pid" || true
sleep 10
kill -KILL -- "-$pid" 2>/dev/null || true
wait "$pid" || true
trap - EXIT
report_development
if valid_report; then
  report_ok && exit 0 || exit 1
fi
if [[ -s "$VIDYAGYM_BEST_PACKAGE" ]]; then
  run_fallback_verify
fi
echo "No tested checkpoint; incomplete" >&2
exit 124
