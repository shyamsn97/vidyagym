"""Focused unit tests for the refactored OO components (Phases 1–4):

- RunStore + TaskValidity.agent_runs (current-code evidence isolation)
- QualificationFreshness (multi-task identity freshness)
- WorkspaceInspector + PromptBuilder (native modify/extend mode)
- VerifyGate (multi-task selective qualification)
- AttemptFeedbackStore (bounded per-attempt feedback without accumulation)
- VisualCritic + render_contact_sheet + parse_critic_reply + AuditStep fresh_session
- BudgetLedger (rollover + repair share reservation)
- ProcessTable + LaunchSlotStore (pure dependency-injected launch slot control)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vidyagym.builder.budget import BudgetLedger
from vidyagym.builder.critic import (
    VisualCritic,
    parse_critic_reply,
    render_contact_sheet,
)
from vidyagym.builder.feedback import AttemptFeedbackStore, FEEDBACK_BEGIN
from vidyagym.builder.gates import VerifyGate
from vidyagym.builder.pipeline import PipelineState
from vidyagym.builder.prompts import PromptBuilder
from vidyagym.builder.steps import AgentRunResult, AuditStep, StepContext
from vidyagym.builder.workflow import RepairSpec, StepSpec, WorkflowSpec
from vidyagym.builder.workspace_state import WorkspaceInspector
from vidyagym.gym.evidence import RunStore
from vidyagym.gym.qualification.validity import TaskValidity, ValidityConfig, _Evidence
from vidyagym.checks import Fail
from vidyagym.package.freshness import QualificationFreshness
from vidyagym.package.package import Package
from vidyagym.runtime.launch.transactions import LaunchSlotStore
from vidyagym.runtime.process import ProcessTable
from vidyagym.schemas import (
    CheckResult,
    CheckStatus,
    QualificationReport,
)


def _write_minimal_package(
    workspace: Path,
    *,
    pkg_id: str = "demo",
    tasks: tuple[str, ...] = ("alpha",),
    with_bridge: bool = True,
) -> Path:
    pkg_dir = workspace / f"vidyagym-{pkg_id}"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    mod_name = pkg_id.replace("-", "_")
    task_lines = "\n".join(f"  {t}: {mod_name}.tasks:{t}" for t in tasks)
    (pkg_dir / "vidyagym.yaml").write_text(
        f"id: {pkg_id}\n"
        f"platform: linux\n"
        f"port: 7777\n"
        f"tasks:\n{task_lines}\n",
        encoding="utf-8",
    )
    mod_dir = pkg_dir / mod_name
    mod_dir.mkdir(exist_ok=True)
    (mod_dir / "__init__.py").write_text("", encoding="utf-8")
    (mod_dir / "tasks.py").write_text("VALUE = 1\n", encoding="utf-8")
    if with_bridge:
        (pkg_dir / "bridge").mkdir(exist_ok=True)
        (pkg_dir / "bridge" / "mod.cs").write_text("// bridge\n", encoding="utf-8")
    return pkg_dir


def _write_run_json(
    pkg_dir: Path,
    filename: str,
    *,
    environment: str,
    success: bool,
    code: str,
    rewards: list[float] | None = None,
) -> Path:
    runs_dir = pkg_dir / "evidence" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_path = runs_dir / filename
    payload = {
        "environment": environment,
        "code": code,
        "recorded_by": "vidyagym play",
        "success": success,
        "rewards": rewards if rewards is not None else [1.0, 2.0, 3.0],
        "actions": [0, 1, 2],
        "terminated": True,
        "truncated": False,
    }
    run_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return run_path


# 1. RunStore + TaskValidity.agent_runs ---------------------------------------


def test_run_store_isolates_current_code_runs_from_superseded_history(tmp_path: Path):
    pkg_dir = _write_minimal_package(tmp_path, pkg_id="hist", tasks=("climb",))
    store = RunStore(pkg_dir / "evidence" / "runs")

    old_run = _write_run_json(
        pkg_dir,
        "hist-climb-old.json",
        environment="hist/climb",
        success=False,
        code="old_sha_000",
    )
    store.append(old_run, environment="hist/climb", code="old_sha_000")
    # Even if an older-code recording is modified later, it must NOT poison current-code runs!
    old_run.write_text('{"corrupt": true}\n', encoding="utf-8")

    # Add a clean winning run for current code.
    new_run = _write_run_json(
        pkg_dir,
        "hist-climb-new.json",
        environment="hist/climb",
        success=True,
        code="cur_sha_111",
    )
    store.append(new_run, environment="hist/climb", code="cur_sha_111")

    selection = store.select_for_qualification(
        "hist/climb", current_code="cur_sha_111"
    )
    assert selection.using_older_fallback is False
    assert len(selection.active) == 1
    assert selection.active[0].file == "hist-climb-new.json"
    assert selection.active[0].is_valid_file is True
    assert selection.active[0].success is True
    assert len(selection.superseded) == 1

    # TaskValidity.agent_runs passes using the active current-code winning run.
    validity = TaskValidity(
        factory=lambda: None,  # type: ignore[arg-type,return-value]
        config=ValidityConfig(require_solvable=True),
        runs=selection.active_records(),
    )
    validity._evidence = _Evidence(
        noop=None,
        random=[],
        runs=selection.active_records(),
        replayed=[None],
        steps_per_s=10.0,
        verified=[SimpleNamespace(passed=True)],
    )
    detail = validity.agent_runs()
    assert detail["wins"] == 1
    assert detail["runs"] == 1


def test_run_store_reports_older_code_when_no_current_runs_exist(tmp_path: Path):
    pkg_dir = _write_minimal_package(tmp_path, pkg_id="stale", tasks=("climb",))
    store = RunStore(pkg_dir / "evidence" / "runs")
    old_run = _write_run_json(
        pkg_dir,
        "stale-climb-old.json",
        environment="stale/climb",
        success=True,
        code="old_sha_000",
    )
    store.append(old_run, environment="stale/climb", code="old_sha_000")

    selection = store.select_for_qualification(
        "stale/climb", current_code="new_sha_999"
    )
    assert selection.using_older_fallback is True
    assert len(selection.active) == 1
    assert selection.active[0].older_code is True

    # Even when verified is None/failed, older_code must be surfaced cleanly.
    validity = TaskValidity(
        factory=lambda: None,  # type: ignore[arg-type,return-value]
        config=ValidityConfig(require_solvable=True),
        runs=selection.active_records(),
    )
    validity._evidence = _Evidence(
        noop=None,
        random=[],
        runs=selection.active_records(),
        replayed=[None],
        steps_per_s=10.0,
        verified=[None],
    )
    with pytest.raises(Fail, match="older code"):
        validity.agent_runs()


# 2. QualificationFreshness ---------------------------------------------------


def test_qualification_freshness_evaluates_multi_task_states(tmp_path: Path):
    pkg_dir = _write_minimal_package(
        tmp_path, pkg_id="multi", tasks=("task_a", "task_b")
    )
    pkg = Package.load(pkg_dir)
    freshness = pkg.freshness()
    identity = freshness.current_identity()

    qual_dir = pkg_dir / "evidence" / "qualification"
    qual_dir.mkdir(parents=True, exist_ok=True)
    report_a = QualificationReport(
        adapter_id="multi",
        task="task_a",
        checks=(CheckResult(name="reset", status=CheckStatus.PASSED),),
        identity=identity,
    )
    (qual_dir / "task_a.json").write_text(
        report_a.model_dump_json(indent=2), encoding="utf-8"
    )

    statuses = freshness.evaluate_all()
    assert statuses["task_a"].is_fresh_pass is True
    assert statuses["task_b"].exists is False
    assert statuses["task_b"].is_fresh_pass is False
    assert freshness.stale_or_missing_tasks() == ["task_b"]

    # Mutate task source -> task_a becomes stale as well.
    (pkg_dir / "multi" / "tasks.py").write_text("VALUE = 2\n", encoding="utf-8")
    freshness_after = Package.load(pkg_dir).freshness()
    assert freshness_after.stale_or_missing_tasks() == ["task_a", "task_b"]
    assert any(
        "source_fingerprint" in r
        for r in freshness_after.evaluate_task("task_a").stale_reasons
    )


# 3. WorkspaceInspector + PromptBuilder (native modify/extend) ----------------


def test_prompt_builder_auto_selects_modify_mode_for_existing_package(tmp_path: Path):
    builder = PromptBuilder()

    # Empty workspace -> build_fresh.md
    empty_ws = tmp_path / "fresh_ws"
    empty_ws.mkdir()
    fresh_snap = WorkspaceInspector().inspect(empty_ws)
    assert fresh_snap.existing is None
    fresh_prompt = builder.for_build(
        "Build a platformer task", fresh_snap, include_explore=True, include_solve=True
    )
    assert "BUILD ENVIRONMENT" in fresh_prompt
    assert "MODIFY / EXTEND" not in fresh_prompt

    # Existing package workspace -> build_modify.md
    mod_ws = tmp_path / "mod_ws"
    pkg_dir = _write_minimal_package(
        mod_ws, pkg_id="celeste", tasks=("reach_top",), with_bridge=True
    )
    run_file = _write_run_json(
        pkg_dir,
        "celeste-reach_top-01.json",
        environment="celeste/reach_top",
        success=True,
        code="abc",
    )
    RunStore(pkg_dir / "evidence" / "runs").append(
        run_file, environment="celeste/reach_top", code="abc"
    )
    mod_snap = WorkspaceInspector().inspect(mod_ws)
    assert mod_snap.is_modify_or_extend is True
    assert mod_snap.existing is not None
    assert mod_snap.existing.id == "celeste"
    assert list(mod_snap.existing.tasks) == ["reach_top"]
    assert "bridge/mod.cs" in mod_snap.existing.bridge_files

    mod_prompt = builder.for_build(
        "Add a second dashless task", mod_snap, include_explore=True, include_solve=True
    )
    assert "MODIFY / EXTEND" in mod_prompt
    assert "vidyagym-celeste" in mod_prompt
    assert "reach_top" in mod_prompt
    assert "bridge" in mod_prompt.lower()
    assert "evidence/runs/" in mod_prompt


# 4. Multi-task VerifyGate ----------------------------------------------------


def test_verify_gate_qualifies_only_stale_or_missing_tasks_in_multitask_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pkg_dir = _write_minimal_package(
        tmp_path, pkg_id="duo", tasks=("already_ok", "needs_qual")
    )
    pkg = Package.load(pkg_dir)
    identity = QualificationFreshness(pkg).current_identity()

    qual_dir = pkg_dir / "evidence" / "qualification"
    qual_dir.mkdir(parents=True, exist_ok=True)
    report_ok = QualificationReport(
        adapter_id="duo",
        task="already_ok",
        checks=(CheckResult(name="reset", status=CheckStatus.PASSED),),
        identity=identity,
    )
    (qual_dir / "already_ok.json").write_text(
        report_ok.model_dump_json(indent=2), encoding="utf-8"
    )

    monkeypatch.setattr("vidyagym.runtime.host.host", lambda: object())
    monkeypatch.setattr(
        "vidyagym.runtime.host.doctor.stop_instances", lambda *_a, **_k: None
    )

    invoked_envs: list[str] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        env_arg = cmd[cmd.index("qualify") + 1]
        out_arg = Path(cmd[cmd.index("--output") + 1])
        invoked_envs.append(env_arg)
        task_name = env_arg.split("/", 1)[1]
        rep = QualificationReport(
            adapter_id="duo",
            task=task_name,
            checks=(CheckResult(name="reset", status=CheckStatus.PASSED),),
            identity=identity,
        )
        out_arg.parent.mkdir(parents=True, exist_ok=True)
        out_arg.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="QUALIFIED\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = VerifyGate(require_solvable=True, episodes=2, validity=True).evaluate(
        tmp_path
    )
    assert result.ok is True
    assert invoked_envs == ["duo/needs_qual"]


# 5. AttemptFeedbackStore -----------------------------------------------------


def test_attempt_feedback_store_writes_and_replaces_without_accumulating(tmp_path: Path):
    store = AttemptFeedbackStore(tmp_path, "run-42")
    p1 = store.write(
        1,
        step_id="verify",
        summary="task failed",
        diagnosis="reward flat",
        failed_checks=("reward_range",),
    )
    assert p1.name == "attempt-01-feedback.md"
    assert p1.is_file()

    base = "Repair the package."
    with_fb1 = store.attach_feedback(base, p1)
    assert FEEDBACK_BEGIN in with_fb1
    assert "reward flat" in with_fb1

    p2 = store.write(
        2,
        step_id="audit",
        summary="critic requested revision",
        diagnosis="",
        critic_findings=("spawn faces wall",),
    )
    with_fb2 = store.attach_feedback(with_fb1, p2)
    assert with_fb2.count(FEEDBACK_BEGIN) == 1
    assert "spawn faces wall" in with_fb2
    assert "reward flat" not in with_fb2
    assert store.strip_feedback(with_fb2) == base
    assert store.latest() == p2


# 6. VisualCritic + contact sheet + AuditStep fresh_session -------------------


def test_render_contact_sheet_and_critic_verdict_parsing(tmp_path: Path):
    pkg_dir = _write_minimal_package(tmp_path, pkg_id="vis", tasks=("jump",))
    runs_dir = pkg_dir / "evidence" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    frames = {
        f"f{i}": np.full((16, 24, 3), fill_value=i * 40, dtype=np.uint8)
        for i in range(6)
    }
    np.savez(runs_dir / "vis-jump-01.frames.npz", **frames)

    sheet = render_contact_sheet(
        pkg_dir, tmp_path / "sheet.png", environment="vis/jump", max_frames=4, cols=2
    )
    assert sheet is not None and sheet.is_file()
    raw = sheet.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 50

    approved, findings = parse_critic_reply(
        "Looks great!\nVERDICT: APPROVE\nAll visuals match."
    )
    assert approved is True
    assert findings == ()

    revised_ok, rev_findings = parse_critic_reply(
        "VERDICT: REVISE\n1. Spawn points into a wall\n2. Reward ticks while standing still\n"
    )
    assert revised_ok is False
    assert len(rev_findings) == 2
    assert "Spawn points into a wall" in rev_findings[0]


def test_audit_step_invokes_visual_critic_with_fresh_session(tmp_path: Path):
    pkg_dir = _write_minimal_package(tmp_path, pkg_id="aud", tasks=("run",))
    runs_dir = pkg_dir / "evidence" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        runs_dir / "aud-run-01.frames.npz",
        f0=np.zeros((16, 16, 3), dtype=np.uint8),
        f1=np.full((16, 16, 3), 255, dtype=np.uint8),
    )

    seen_calls: list[dict[str, Any]] = []

    def fake_invoke(
        prompt: str,
        _budget_share: float,
        _timeout_share: float,
        *,
        fresh_session: bool = False,
        **_kwargs: Any,
    ) -> AgentRunResult:
        seen_calls.append({"prompt": prompt, "fresh_session": fresh_session})
        return AgentRunResult(
            exit_code=0,
            elapsed_s=1.0,
            summary="VERDICT: REVISE\n1. Camera clipped inside floor",
            log_path=tmp_path / "audit.log",
        )

    state = PipelineState(
        run_id="run-audit",
        prompt="Run across the arena",
        harness="claude",
    )
    step_spec = StepSpec(
        id="audit",
        uses="audit",
        config={"strict": True, "allow_edits": False},
    )
    ctx = StepContext(
        workspace=tmp_path,
        state=state,
        step=step_spec,
        workflow=WorkflowSpec(name="test", steps=(step_spec,)),
        require_solvable=True,
        prototypes=[],
        log=lambda _msg: None,
        _invoke_fn=fake_invoke,
        _remaining_budget_fn=lambda: None,
        _remaining_timeout_fn=lambda: 60.0,
    )

    outcome = AuditStep().run(ctx)
    assert len(seen_calls) == 1
    assert seen_calls[0]["fresh_session"] is True
    assert outcome.ok is False
    assert "Camera clipped inside floor" in (outcome.diagnosis or "")
    assert "contact_sheet" in outcome.artifacts
    assert Path(outcome.artifacts["contact_sheet"]).is_file()


# 7. BudgetLedger -------------------------------------------------------------


def test_budget_ledger_rolls_over_unused_time_and_splits_repairs():
    steps = (
        StepSpec(id="build", uses="build", budget_share=0.5, timeout_share=0.5),
        StepSpec(
            id="verify",
            uses="verify_full",
            budget_share=0.2,
            timeout_share=0.2,
            repair=RepairSpec(max_attempts=2, budget_share=0.3, timeout_share=0.3),
        ),
    )
    ledger = BudgetLedger(timeout_s=1000.0, max_budget_usd=20.0)

    # Global USD budget rolls over; wall-clock timeout reserves proportional share per phase
    # so `build` cannot eat 100% of the deadline and starve `verify` / `package`.
    b0, t0 = ledger.allocate_for_invocation(steps, 0, [], spent_usd=0.0)
    assert b0 == 20.0
    assert t0 is not None and 490.0 <= t0 <= 510.0

    # After spending $2 in build, remaining $18 rolls over; 2 repair attempts split the repair share.
    b1, t1 = ledger.allocate_for_invocation(
        steps, 1, ["build"], spent_usd=2.0, in_repair=True, attempts_left=2
    )
    assert b1 == 18.0
    assert t1 is not None and 450.0 <= t1 <= 510.0
    assert VisualCritic is not None


# 8. ProcessTable + LaunchSlotStore -------------------------------------------


def test_process_table_excludes_ancestors_and_matches_game_dir(tmp_path: Path):
    game_dir = tmp_path / "MyGame"
    game_dir.mkdir()
    table = ProcessTable.from_rows(
        [
            (1, 0, "/sbin/init"),
            (100, 1, f"python {game_dir}/runner.py"),
            (200, 100, f"{game_dir}/game.bin --windowed"),
            (300, 1, f"{game_dir}/game.bin --orphan"),
        ]
    )
    assert table.ancestor_pids(200) == {200, 100}
    matches = table.matching_game_dir(
        game_dir, exclude=table.ancestor_pids(200), exclude_ancestors=False
    )
    assert matches == [300]


def test_launch_slot_store_clean_stop_with_injected_hooks(tmp_path: Path):
    alive = {5555: True}

    def fake_stop(pid: int, _adopted: bool, _timeout: float) -> bool:
        alive[pid] = False
        return True

    store = LaunchSlotStore(
        games_dir_fn=lambda: tmp_path,
        is_running=lambda pid: alive.get(pid, False),
        is_group_running=lambda _pgid: False,
        process_state=lambda _pid: "S",
        stop_tree=fake_stop,
    )
    pidfile = store.state_file("mygame", 7777, "pid")
    pidfile.write_text("5555\n", encoding="utf-8")

    result = store.stop_local("mygame", 7777, timeout=5)
    assert result["terminal_state"] == "CLEAN"
    assert result["stopped"] == 5555
    assert result["alive"] is False
    assert not pidfile.exists()


# 9. Single top-level run interface & single-path CLI build -------------------


def test_single_run_interface_and_unified_build_path(tmp_path: Path):
    from typer.testing import CliRunner

    import vidyagym
    from vidyagym import run as vg_run
    from vidyagym.cli.app import app

    for name in ("build", "qualify", "play", "make"):
        assert callable(getattr(vidyagym, name))
        assert getattr(vidyagym, name) is getattr(vg_run, name)

    runner = CliRunner()

    # Empty workspace: plain `vidyagym build` (no --staged needed!) uses the single pipeline -> create.
    fresh_ws = tmp_path / "fresh"
    fresh_ws.mkdir()
    res_create = runner.invoke(
        app,
        ["build", "build demo env", "--dir", str(fresh_ws), "--dry-run", "--json"],
    )
    assert res_create.exit_code == 0, res_create.stdout
    data_create = json.loads(res_create.stdout)
    assert data_create["action"] == "create"
    assert data_create["existing_package"] is None
    assert data_create["stages"] == ["build", "audit", "verify", "package"]
    assert data_create["audit"] is True

    # Opting out of audit via --no-audit drops audit cleanly from the active pipeline.
    res_no_audit = runner.invoke(
        app,
        [
            "build",
            "build demo env",
            "--dir",
            str(fresh_ws),
            "--no-audit",
            "--dry-run",
            "--json",
        ],
    )
    assert res_no_audit.exit_code == 0, res_no_audit.stdout
    data_no_audit = json.loads(res_no_audit.stdout)
    assert data_no_audit["audit"] is False
    assert data_no_audit["stages"] == ["build", "verify", "package"]

    # Existing package workspace: same `vidyagym build` auto-detects modify mode.
    mod_ws = tmp_path / "existing"
    _write_minimal_package(mod_ws, pkg_id="demo", tasks=("alpha",))
    res_mod = runner.invoke(
        app,
        ["build", "add beta task", "--dir", str(mod_ws), "--dry-run", "--json"],
    )
    assert res_mod.exit_code == 0, res_mod.stdout
    data_mod = json.loads(res_mod.stdout)
    assert data_mod["action"] == "modify"
    assert data_mod["existing_package"] == "demo"
    assert data_mod["stages"] == ["build", "audit", "verify", "package"]


def test_hydra_style_target_class_resolution_in_workflow_yaml(tmp_path: Path):
    from vidyagym.builder.steps import AuditStep, BuildStep, PackageStep, resolve_step_class
    from vidyagym.builder.workflow import load_workflow

    wf_file = tmp_path / "custom.yaml"
    wf_file.write_text(
        "name: hydra-style\n"
        "steps:\n"
        "  - id: build\n"
        "    _target_: vidyagym.builder.steps.BuildStep\n"
        "    budget_share: 0.7\n"
        "  - id: review\n"
        "    _target_: vidyagym.builder.steps:AuditStep\n"
        "    when: audit\n"
        "    budget_share: 0.3\n"
        "  - id: pkg\n"
        "    uses: package\n",
        encoding="utf-8",
    )
    wf = load_workflow(wf_file)
    assert wf.step_ids() == ["build", "review", "pkg"]
    assert resolve_step_class(wf.steps[0].uses) is BuildStep
    assert resolve_step_class(wf.steps[1].uses) is AuditStep
    assert resolve_step_class(wf.steps[2].uses) is PackageStep


# 10. ProgressLedger + Snapshot Rollback + Context-Budget Rollover ------------


def test_progress_ledger_staleness_and_last_green_rollback(tmp_path: Path):
    from vidyagym.builder.progress import ProgressLedger

    pkg = tmp_path / "vidyagym-demo"
    (pkg / "bridge").mkdir(parents=True)
    (pkg / "src" / "vidyagym_demo").mkdir(parents=True)
    (pkg / "vidyagym.yaml").write_text("id: demo\ntasks:\n  main: demo\n", encoding="utf-8")
    bridge_file = pkg / "bridge" / "bridge.py"
    bridge_file.write_text("GOOD = True\n", encoding="utf-8")

    ledger = ProgressLedger(tmp_path)
    ledger.record("bridge_check", ok=True, detail="demo", pkg_dir=pkg)
    ledger.record("timing_calibrated", ok=True, detail="demo/main", pkg_dir=pkg)
    ledger.record("smoke_run", ok=True, detail="demo/main", pkg_dir=pkg)

    snap = ledger.status(pkg)
    assert snap["ready_for_verify"] is True
    assert snap["gates"]["bridge_check"]["status"] == "passed"
    assert ledger.has_last_green()

    # Editing source after green automatically marks gates stale.
    bridge_file.write_text("BROKEN = 1/0\n", encoding="utf-8")
    stale_snap = ledger.status(pkg)
    assert stale_snap["ready_for_verify"] is False
    assert stale_snap["gates"]["bridge_check"]["status"] == "stale"

    # Rollback restores the last green source cleanly.
    restored, note = ledger.restore_last_green(pkg)
    assert restored is True
    assert "bridge_check" in note or "smoke_run" in note
    assert bridge_file.read_text(encoding="utf-8") == "GOOD = True\n"
    assert ledger.status(pkg)["ready_for_verify"] is True


def test_telemetry_extracts_peak_context_tokens_and_pipeline_rolls_over(
    tmp_path: Path, monkeypatch
):
    from vidyagym.builder.gates import GateResult
    from vidyagym.builder.pipeline import StagedBuildPipeline
    from vidyagym.builder.telemetry import AgentLogParser

    log_file = tmp_path / "run.jsonl"
    log_file.write_text(
        json.dumps(
            {
                "type": "assistant",
                "session_id": "sess-1",
                "message": {
                    "content": [{"type": "text", "text": "working"}],
                    "usage": {
                        "input_tokens": 2000,
                        "cache_creation_input_tokens": 5000,
                        "cache_read_input_tokens": 115000,
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tel = AgentLogParser.parse_file(log_file)
    assert tel.peak_context_tokens == 122_000
    assert tel.session_id == "sess-1"

    # Pipeline rolls over to a fresh session once session_context_tokens >= context_budget_tokens.
    monkeypatch.setattr("vidyagym.builder.pipeline._stop_all_host_instances", lambda: None)
    invocations: list[tuple[str, str | None, str]] = []
    verify_calls = 0

    def fake_invoke(
        self,
        stage,
        prompt,
        *,
        max_budget_usd=None,
        timeout_s=None,
        resume_session_id=None,
    ):
        invocations.append((stage, resume_session_id, prompt))
        runs_dir = tmp_path / ".vidyagym" / "build-runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        idx = len(invocations)
        (runs_dir / f"turn-{idx}.jsonl").write_text(
            json.dumps(
                {
                    "type": "assistant",
                    "session_id": f"sess-{idx}",
                    "message": {
                        "content": [{"type": "text", "text": f"done {stage}"}],
                        "usage": {"input_tokens": 500, "cache_read_input_tokens": 110_000},
                    },
                }
            )
            + "\n"
            + json.dumps({"type": "result", "session_id": f"sess-{idx}", "total_cost_usd": 0.1})
            + "\n",
            encoding="utf-8",
        )
        if stage == "build":
            pkg = tmp_path / "vidyagym-demo"
            pkg.mkdir(parents=True, exist_ok=True)
            (pkg / "vidyagym.yaml").write_text(
                "id: demo\nplatform: any\nport: 7777\ntasks:\n  main: demo\n", encoding="utf-8"
            )
        return 0

    def fake_verify(workspace, *, require_solvable=False, episodes=5, validity=True, on_progress=None):
        nonlocal verify_calls
        verify_calls += 1
        if verify_calls == 1:
            return GateResult(
                ok=False,
                detail="demo/main failed reset",
                route_to="build",
                failed_checks=("reset",),
                diagnosis="reset failed",
            )
        return GateResult(ok=True, detail="demo/main QUALIFIED")

    monkeypatch.setattr(StagedBuildPipeline, "_invoke_agent", fake_invoke)
    monkeypatch.setattr("vidyagym.builder.steps.gate_verify", fake_verify)
    monkeypatch.setattr(
        "vidyagym.builder.steps.gate_package",
        lambda ws: GateResult(ok=True, detail="vidyagym-demo: package check OK"),
    )

    pipe = StagedBuildPipeline(
        tmp_path,
        workflow="default",
        audit=False,
        max_repairs=2,
        context_budget_tokens=100_000,
        log=lambda m: None,
    )
    state = pipe.run("build demo")
    assert state.status == "passed"
    assert len(invocations) == 2
    # Turn 1 (build) hit 110.5k >= 100k -> turn 2 (verify repair) rolled over to a fresh session!
    assert invocations[1][1] is None
    assert "FRESH SESSION (context rollover)" in invocations[1][2]



