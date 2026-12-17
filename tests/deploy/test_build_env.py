"""Exercise the remote example launcher and verify CLI without a GPU or real agent."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "examples/deploy/build-env.sh"
STAGE = ROOT / "examples/ror2/stage.sh"

# Rendezvous over pipes so the mock cutoff lands at a precise point, including
# after verify starts (verify.log opened) or when an empty verify.json is left behind.
STUBS = r"""
date() { echo 1000; }
tee() {
  local append=0
  if [[ ${1:-} == -a ]]; then append=1; shift; fi
  local target=$1
  if (( append )); then : >> "$target"; else : > "$target"; fi
  cat >> "$target"
}
sleep() {
  [[ $1 == 10 ]] || return 2
  if [[ $mode == race ]]; then
    echo verify >> calls
    : > "$VIDYAGYM_VERIFY_LOG"
    : > "$VIDYAGYM_VERIFY_REPORT"
  fi
}
at_cutoff() {
  echo ready > ready
  read -r go < resume
}
timeout() {
  [[ $* == "90 tail --pid=$pid -f /dev/null" ]] || return 2
  if [[ $mode == cooperative ]]; then return 0; fi
  read -r ready < ready
  case $mode in
    slow_verify|review|interrupted) echo go > resume ;;
  esac
  return 124
}
codex() {
  if [[ $1 == login ]]; then
    read -r key
    [[ $key == stub && $2 == --with-api-key ]]
    return
  fi
  echo agent >> calls
  [[ $* == 'exec --model gpt-6.2-astra -c model_reasoning_effort=high --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check '* ]] || return 2
  [[ $VIDYAGYM_DEV_DIR == "${VIDYAGYM_BEST_PACKAGE%/*}" ]] || return 2
  [[ $* == *'$vidyagym'* && $* == *"Build demo"* ]] || return 2
  [[ $* == *"$VIDYAGYM_BEST_PACKAGE"* && $* == *"$VIDYAGYM_DEV_DIR"* ]] || return 2
  [[ -z $cutoff || $* == *"$cutoff"* ]] || return 2
  [[ $* == *"vidyagym verify ./vidyagym-demo --require-solvable --require-media --require-timescale --output \"$VIDYAGYM_VERIFY_REPORT\" 2>&1 | tee \"$VIDYAGYM_VERIFY_LOG\""* ]] || return 2
  if [[ $mode == error ]]; then return 17; fi
  if [[ $mode == skipped ]]; then return 0; fi
  if [[ $mode != missing ]]; then tar -cf "$VIDYAGYM_BEST_PACKAGE" "$pkg"; fi
  if [[ $mode == skipped_checkpoint ]]; then return 0; fi
  if [[ $mode == empty_report ]]; then
    : > "$VIDYAGYM_VERIFY_REPORT"
    : > "$VIDYAGYM_VERIFY_LOG"
    return 0
  fi
  if [[ $mode == forced || $mode == missing || $mode == failed_handoff || $mode == race ]]; then
    echo incompatible > "$pkg/bridge"
    echo unfinished > "$pkg/teacher.py"
    touch "$pkg/extra"
    at_cutoff
    return 3
  fi
  vidyagym host stop demo --all
  if [[ $mode == failed_report ]]; then
    vidyagym verify ./vidyagym-demo --require-solvable --require-media --require-timescale --output "$VIDYAGYM_VERIFY_REPORT" 2>&1 | tee "$VIDYAGYM_VERIFY_LOG" || true
  else
    vidyagym verify ./vidyagym-demo --require-solvable --require-media --require-timescale --output "$VIDYAGYM_VERIFY_REPORT" 2>&1 | tee "$VIDYAGYM_VERIFY_LOG"
  fi
  if [[ $mode == review ]]; then at_cutoff; fi
  echo audit >> calls
}
vidyagym() {
  echo "$1" >> calls
  if [[ $1 == init ]]; then
    mkdir -p "$pkg" notes/previous
    echo tested > "$pkg/vidyagym.yaml"
    echo tested > "$pkg/teacher.py"
    echo tested > "$pkg/bridge"
    echo '{"ok":true}' > notes/previous/verify.json
    tar -cf notes/previous/best.tar "$pkg"
  elif [[ $1 == host ]]; then
    [[ $* == "host stop demo --all" ]]
  elif [[ $1 == verify ]]; then
    [[ $* == "verify ./vidyagym-demo --require-solvable --require-media --require-timescale --output $VIDYAGYM_VERIFY_REPORT" ]] || return 2
    [[ $(<"$pkg/teacher.py") == tested && $(<"$pkg/bridge") == tested && ! -e "$pkg/extra" ]] || return 2
    if [[ $mode == interrupted ]]; then
      if [[ ! -e interrupted_once ]]; then
        touch interrupted_once
        at_cutoff
        return 137
      fi
    fi
    if [[ $mode == slow_verify ]]; then at_cutoff; fi
    if [[ $mode == failed_handoff ]]; then
      echo '{"ok":false,"error":"cold boot failed"}' > "$VIDYAGYM_VERIFY_REPORT"
      return 9
    fi
    if [[ $mode == failed_report ]]; then
      echo '{"ok":false}' > "$VIDYAGYM_VERIFY_REPORT"
      return 1
    else
      echo '{"ok":true}' > "$VIDYAGYM_VERIFY_REPORT"
    fi
  fi
}
"""


@pytest.mark.parametrize(
    "mode,cutoff,code,expected",
    [
        ("normal", "", 0, "init agent host verify audit"),
        ("cooperative", "1100", 0, "init agent host verify audit"),
        ("slow_verify", "1100", 0, "init agent host verify audit"),
        ("review", "1100", 0, "init agent host verify audit"),
        ("interrupted", "1100", 124, "init agent host verify host verify"),
        ("empty_report", "", 124, "init agent host verify"),
        ("skipped_checkpoint", "", 124, "init agent host verify"),
        ("race", "1100", 124, "init agent verify host verify"),
        ("forced", "1100", 124, "init agent host verify"),
        ("failed_handoff", "1100", 9, "init agent host verify"),
        ("missing", "1100", 124, "init agent"),
        ("expired", "999", 124, "init"),
        ("error", "", 17, "init agent"),
        ("skipped", "", 1, "init agent"),
        ("failed_report", "", 1, "init agent host verify audit"),
    ],
)
def test_build_handoff(tmp_path, mode, cutoff, code, expected):
    os.mkfifo(tmp_path / "ready")
    os.mkfifo(tmp_path / "resume")
    result = subprocess.run(
        ["bash", "-c", STUBS + LAUNCHER.read_text(), "--", "demo", "Build demo"],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "mode": mode,
            "OPENAI_API_KEY": "stub",
            "VIDYAGYM_OPTIMIZE_UNTIL_EPOCH": cutoff,
            "VIDYAGYM_DEADLINE_EPOCH": "2300" if cutoff else "",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert (tmp_path / "calls").read_text().split() == expected.split(), result.stderr
    assert result.returncode == code, result.stderr
    if mode in ("normal", "forced"):
        assert "missing default-profile development artifact: teacher_best.mp4" in result.stderr
    if mode in ("forced", "empty_report", "skipped_checkpoint", "race", "interrupted"):
        assert "visual review still pending" in result.stderr
        reports = list((tmp_path / "notes").glob("build.*/verify.json"))
        assert len(reports) == 1
        assert json.loads(reports[0].read_text()) == {"ok": True}


def test_stage_requests_sync_and_releases_cluster_on_failure(tmp_path):
    stub = r"""
    deploy_stub() {
      echo "$2" >> "$OUT_DIR/calls"
      case "$2" in
        up) [[ $* == *"-n local-test" ]] ;;
        run)
          [[ $3 == local-test && $4 == -w && $5 == "$OUT_DIR" &&
             $6 == --sync-workspace && $7 == --with-steam-auth && ${13} == ror2 ]] || return 2
          return 17 ;;
        down) [[ $3 == local-test && $4 == --yes ]] ;;
      esac
    }
    """
    result = subprocess.run(
        ["bash", "-c", stub + STAGE.read_text()],
        cwd=ROOT,
        env={"VIDYAGYM": "deploy_stub", "CLUSTER": "local-test", "OUT_DIR": str(tmp_path)},
    )
    assert result.returncode == 17
    assert (tmp_path / "calls").read_text().split() == ["up", "run", "down"]


def test_verify_cli_streams_progress_and_writes_output_atomically(tmp_path, monkeypatch):
    from vidyagym.cli.app import app

    def fake_verify(*args, on_progress=None, **kwargs):
        assert on_progress is not None
        on_progress("[verify] progress line")
        return {
            "ok": True,
            "id": "demo",
            "package": str(tmp_path),
            "tasks": ["stage"],
            "qualification": {
                "stage": {
                    "ok": True,
                    "profile": {},
                    "teacher_attempts": [],
                    "measurements": {
                        "parity_max_speed": 4.0,
                        "parity_ladder": [{"speed": 4.0, "sim_per_wall": 2.41,
                                           "baseline_gain": 2.49, "actions_match": False}],
                    },
                    "checks": [],
                }
            },
            "package_check": {"ok": True, "checks": []},
        }

    monkeypatch.setattr("vidyagym.run.verify", fake_verify)
    out = tmp_path / "sub" / "verify.json"
    runner = CliRunner()
    res = runner.invoke(app, ["verify", str(tmp_path), "--json", "--output", str(out)])
    assert res.exit_code == 0, res.output
    assert out.is_file()
    data = json.loads(out.read_text())
    assert data["ok"] is True
    assert data["id"] == "demo"
    # No leftover .tmp file
    assert not out.with_name(f".{out.name}.tmp").exists()
    human = runner.invoke(app, ["verify", str(tmp_path)])
    assert human.exit_code == 0, human.output
    assert "parity setting=4x, measured 2.41 game s/wall s, 2.49x vs measured 1x" in human.output
    assert "workload mismatch" in human.output


def test_verify_cli_writes_structured_error_json_on_exception(tmp_path, monkeypatch):
    from vidyagym.cli.app import app

    def boom(*args, on_progress=None, **kwargs):
        assert on_progress is not None
        on_progress("[verify] launching")
        raise RuntimeError("cold launch timed out")

    monkeypatch.setattr("vidyagym.run.verify", boom)
    out = tmp_path / "verify.json"
    runner = CliRunner()
    res = runner.invoke(app, ["verify", str(tmp_path), "--json", "--output", str(out)])
    assert res.exit_code == 1
    assert out.is_file()
    data = json.loads(out.read_text())
    assert data["ok"] is False
    assert data["error"] == "cold launch timed out"
    assert data["error_type"] == "RuntimeError"
    assert "RuntimeError: cold launch timed out" in data["traceback"]


def test_build_env_claude_harness_and_opt_in_budget(tmp_path):
    claude_stub = r"""
claude() {
  echo claude >> calls
  [[ $IS_SANDBOX == 1 ]] || return 2
  [[ $* == *"-p --model opus --dangerously-skip-permissions --verbose --output-format stream-json --effort high --max-budget-usd 12.5 "* ]] || return 2
  [[ $* == *".claude/skills/vidyagym/SKILL.md"* ]] || return 2
  vidyagym host stop demo --all
  vidyagym verify ./vidyagym-demo --require-solvable --require-media --require-timescale --output "$VIDYAGYM_VERIFY_REPORT" 2>&1 | tee "$VIDYAGYM_VERIFY_LOG"
}
"""
    result = subprocess.run(
        ["bash", "-c", STUBS + claude_stub + LAUNCHER.read_text(), "--", "demo", "Build demo"],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "mode": "normal",
            "VIDYAGYM_HARNESS": "claude",
            "CLAUDE_CODE_OAUTH_TOKEN": "stub-oauth",
            "CLAUDE_MODEL": "opus",
            "CLAUDE_EFFORT": "high",
            "VIDYAGYM_MAX_BUDGET_USD": "12.5",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "calls").read_text().split() == ["init", "claude", "host", "verify"]
