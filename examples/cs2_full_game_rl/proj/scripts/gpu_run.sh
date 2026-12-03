#!/usr/bin/env bash
# Portable detached GPU/CPU job runner with exclusive locking, structured logs,
# exit markers, and optional nvidia-smi thermal watchdog.
#
# Usage:
#   gpu_run.sh --gpu <id|cpu> --name <run_name> [--out-dir runs] \
#              [--max-temp 85] [--poll-sec 30] [--foreground] -- <cmd...>

set -euo pipefail

die() {
  echo "gpu_run.sh: error: $*" >&2
  exit 1
}

gpu=""
name=""
out_base="runs"
max_temp=85
poll_sec=30
foreground=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)        gpu="${2:-}"; shift 2 ;;
    --name)       name="${2:-}"; shift 2 ;;
    --out-dir)    out_base="${2:-}"; shift 2 ;;
    --max-temp)   max_temp="${2:-}"; shift 2 ;;
    --poll-sec)   poll_sec="${2:-}"; shift 2 ;;
    --foreground) foreground=1; shift ;;
    --)           shift; break ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *) die "unknown option: $1 (pass '--' before the command)" ;;
  esac
done

[[ -n "$gpu" ]]  || die "--gpu <id|cpu> is required"
[[ -n "$name" ]] || die "--name <run_name> is required"
[[ $# -ge 1 ]]   || die "missing command after '--'"
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$ ]] || die "invalid --name '$name'"
[[ "$gpu" == "cpu" || "$gpu" =~ ^[0-9]+$ ]] || die "--gpu must be 'cpu' or a non-negative integer"

stamp="$(date +%Y%m%d-%H%M%S)"
run_dir="${out_base}/${name}-${stamp}"
mkdir -p "$run_dir"
run_dir="$(cd "$run_dir" && pwd)"

lock_dir="/tmp/fullgame_lock_${gpu}"
lock_file="/tmp/fullgame_gpu_${gpu}.lock"

# Capture metadata before launching
git_sha="$(git rev-parse --short HEAD 2>/dev/null || echo "nogit")"
{
  echo "name=${name}"
  echo "gpu=${gpu}"
  echo "git_sha=${git_sha}"
  echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf "cmd="
  printf "%q " "$@"
  echo
} > "${run_dir}/cmd.txt"

runner_script="${run_dir}/_runner.sh"
cat > "$runner_script" <<'EOF'
#!/usr/bin/env bash
set -uo pipefail

run_dir="$1"
gpu="$2"
max_temp="$3"
poll_sec="$4"
lock_file="$5"
lock_dir="$6"
shift 6

has_flock=0
if command -v flock >/dev/null 2>&1; then
  has_flock=1
fi

acquire_lock() {
  if [[ "$has_flock" -eq 1 ]]; then
    exec 9>"$lock_file"
    if ! flock -n 9; then
      echo "gpu_run.sh: GPU/slot '${gpu}' is already locked (${lock_file}):" >&2
      cat "$lock_file" >&2 || true
      return 1
    fi
    printf "pid=%s name=%s dir=%s\n" "$$" "$(basename "$run_dir")" "$run_dir" > "$lock_file"
  else
    if ! mkdir "$lock_dir" 2>/dev/null; then
      echo "gpu_run.sh: GPU/slot '${gpu}' is already locked (${lock_dir}):" >&2
      cat "${lock_dir}/owner" >&2 || true
      return 1
    fi
    printf "pid=%s name=%s dir=%s\n" "$$" "$(basename "$run_dir")" "$run_dir" > "${lock_dir}/owner"
  fi
}

release_lock() {
  if [[ "$has_flock" -eq 0 ]]; then
    rm -rf "$lock_dir"
  fi
}

trap release_lock EXIT

if ! acquire_lock; then
  echo "126" > "${run_dir}/exit_code.tmp"
  mv "${run_dir}/exit_code.tmp" "${run_dir}/exit_code"
  exit 126
fi

if [[ "$gpu" != "cpu" ]]; then
  export CUDA_VISIBLE_DEVICES="$gpu"
fi

echo "timestamp,temp_c,util_pct,mem_used_mib" > "${run_dir}/telemetry.csv"

"$@" >> "${run_dir}/run.log" 2>&1 &
child_pid=$!
echo "$child_pid" > "${run_dir}/pid"

hot_strikes=0
if [[ "$gpu" != "cpu" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  while kill -0 "$child_pid" 2>/dev/null; do
    sleep "$poll_sec" &
    sleep_pid=$!
    wait "$sleep_pid" 2>/dev/null || true
    kill -0 "$child_pid" 2>/dev/null || break
    line="$(nvidia-smi --id="$gpu" --query-gpu=temperature.gpu,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
    if [[ -n "$line" ]]; then
      temp="$(echo "$line" | awk -F',' '{gsub(/ /,"",$1); print $1}')"
      util="$(echo "$line" | awk -F',' '{gsub(/ /,"",$2); print $2}')"
      mem="$(echo "$line" | awk -F',' '{gsub(/ /,"",$3); print $3}')"
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),${temp},${util},${mem}" >> "${run_dir}/telemetry.csv"
      if [[ "$temp" =~ ^[0-9]+$ ]] && [[ "$temp" -ge "$max_temp" ]]; then
        hot_strikes=$((hot_strikes + 1))
        if [[ "$hot_strikes" -ge 2 ]]; then
          echo "gpu_run.sh: thermal watchdog triggered (${temp}C >= ${max_temp}C); terminating PID ${child_pid}" >> "${run_dir}/run.log"
          kill -TERM "$child_pid" 2>/dev/null || true
          break
        fi
      else
        hot_strikes=0
      fi
    fi
  done
fi

wait "$child_pid"
rc=$?
echo "$rc" > "${run_dir}/exit_code.tmp"
mv "${run_dir}/exit_code.tmp" "${run_dir}/exit_code"
exit "$rc"
EOF
chmod +x "$runner_script"

if [[ "$foreground" -eq 1 ]]; then
  "$runner_script" "$run_dir" "$gpu" "$max_temp" "$poll_sec" "$lock_file" "$lock_dir" "$@"
  rc=$?
  echo "Finished '${name}' (rc=${rc}) in ${run_dir}"
  exit "$rc"
fi

if command -v setsid >/dev/null 2>&1; then
  setsid "$runner_script" "$run_dir" "$gpu" "$max_temp" "$poll_sec" "$lock_file" "$lock_dir" "$@" </dev/null >/dev/null 2>&1 &
else
  nohup "$runner_script" "$run_dir" "$gpu" "$max_temp" "$poll_sec" "$lock_file" "$lock_dir" "$@" </dev/null >/dev/null 2>&1 &
fi
launcher_pid=$!

# Brief wait so immediate lock collisions or PID writes surface cleanly
for _ in 1 2 3 4 5 6 7 8 9 10; do
  if [[ -f "${run_dir}/exit_code" || -f "${run_dir}/pid" ]]; then
    break
  fi
  sleep 0.1
done

if [[ -f "${run_dir}/exit_code" ]] && [[ "$(cat "${run_dir}/exit_code")" == "126" ]]; then
  die "GPU/slot '${gpu}' is already locked; check ${lock_file} or ${lock_dir}"
fi

pid="$(cat "${run_dir}/pid" 2>/dev/null || echo "$launcher_pid")"
echo "Launched detached job '${name}'"
echo "  gpu:      ${gpu}"
echo "  pid:      ${pid}"
echo "  run_dir:  ${run_dir}"
echo "  log:      ${run_dir}/run.log"
echo "  exitfile: ${run_dir}/exit_code"
