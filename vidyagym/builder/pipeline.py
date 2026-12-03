"""Checkpointed, verification-gated modular build pipeline.

Loads a declarative YAML workflow (`default.yaml`, `with_train.yaml`, `.vidyagym/workflow.yaml`,
or `--workflow <path>`) and orchestrates `PipelineStep`s with `BudgetLedger`,
`AttemptFeedbackStore`, deterministic gates, and JSON checkpointing.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from vidyagym.builder.budget import BudgetLedger
from vidyagym.builder.feedback import AttemptFeedbackStore
from vidyagym.builder.progress import package_source_sha256
from vidyagym.builder.steps import (
    AgentRunResult,
    AuditStep,
    BuildStep,
    GateResult,
    StepContext,
    StepResult,
    build_stage_prompt,
    classify_qualification_failures,
    discover_prototypes,
    discover_workspace_notes,
    extract_run_session_id,
    extract_run_telemetry,
    find_workspace_package,
    gate_build,
    gate_explore,
    gate_package,
    gate_verify,
    resolve_step_class,
)
from vidyagym.builder.workflow import (
    StepSpec,
    WorkflowSpec,
    dump_workflow_yaml,
    evaluate_condition,
    load_workflow,
    materialize_workflow,
)
from vidyagym.builder.workspace import WorkspaceBuilder, _stop_all_host_instances

StageName = str
STAGES: tuple[str, ...] = ("build", "verify", "package")


@dataclass(frozen=True)
class StageSpec:
    name: str
    uses_llm: bool
    budget_share: float
    timeout_share: float
    description: str


def _default_stage_specs() -> dict[str, StageSpec]:
    wf = load_workflow("default")
    return {
        s.id: StageSpec(
            name=s.id,
            uses_llm=s.uses_llm,
            budget_share=s.budget_share,
            timeout_share=s.timeout_share,
            description=s.description,
        )
        for s in wf.steps
    }


STAGE_SPECS: dict[str, StageSpec] = _default_stage_specs()


@dataclass
class PipelineState:
    run_id: str
    prompt: str
    harness: str
    workflow: str = "default"
    status: Literal["running", "paused", "passed", "failed"] = "running"
    completed_stages: list[str] = field(default_factory=list)
    current_stage: str | None = None
    repair_attempts: int = 0
    session_id: str | None = None
    session_context_tokens: int = 0
    package_dir: str | None = None
    environment: str | None = None
    explore_summary: str | None = None
    stage_details: dict[str, str] = field(default_factory=dict)
    stage_elapsed_s: dict[str, float] = field(default_factory=dict)
    stage_cost_usd: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> PipelineState:
        data = json.loads(path.read_text(encoding="utf-8"))
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


def latest_checkpoint(workspace: Path) -> Path | None:
    runs_dir = workspace / ".vidyagym" / "build-runs"
    if not runs_dir.is_dir():
        return None
    files = sorted(
        runs_dir.glob("*.pipeline.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return files[0] if files else None


def resolve_step_alias(step_id: str | None, workflow: WorkflowSpec) -> str | None:
    """Resolve legacy `--from-stage` / `--pause-after` step aliases cleanly."""
    if step_id is None:
        return None
    ids = workflow.step_ids()
    if step_id in ids:
        return step_id
    if step_id == "verify":
        if "verify_structural" in ids:
            return "verify_structural"
        if "verify_full" in ids:
            return "verify_full"
    if step_id in ("verify_structural", "verify_full") and "verify" in ids:
        return "verify"
    return step_id


class StagedBuildPipeline:
    """Runs a declarative workflow of `PipelineStep`s with deterministic gates and checkpoints."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        harness: str = "claude",
        sandbox: bool = False,
        max_budget_usd: float | None = None,
        timeout_s: float | None = None,
        require_solvable: bool = False,
        audit: bool = True,
        max_repairs: int = 3,
        context_budget_tokens: int = 100_000,
        workflow: str | Path | WorkflowSpec | None = None,
        log: Callable[[str], None] = print,
    ):
        self.workspace = Path(workspace).expanduser().resolve()
        self.harness = harness
        self.sandbox = sandbox
        self.max_budget_usd = max_budget_usd
        self.timeout_s = timeout_s
        self.require_solvable = require_solvable
        self.audit = audit
        self.max_repairs = max_repairs
        self.context_budget_tokens = context_budget_tokens
        self.workflow_spec: WorkflowSpec = load_workflow(workflow, workspace=self.workspace)
        self.log = log

    def _remaining_shares(
        self,
        steps: tuple[StepSpec, ...],
        current_idx: int,
        completed: list[str],
        *,
        attr: Literal["budget_share", "timeout_share"],
        in_repair: bool = False,
    ) -> float:
        return BudgetLedger(
            require_solvable=self.require_solvable,
            audit=self.audit,
        ).remaining_shares(
            steps, current_idx, completed, attr=attr, in_repair=in_repair
        )

    def _invoke_agent(
        self,
        stage: str,
        prompt: str,
        *,
        max_budget_usd: float | None = None,
        timeout_s: float | None = None,
        resume_session_id: str | None = None,
    ) -> int:
        from vidyagym.builder.harnesses import get_harness

        selected = get_harness(self.harness)
        builder = WorkspaceBuilder(self.workspace, harnesses=[selected])
        return builder.launch(
            selected.name,
            prompt=prompt,
            interactive=False,
            sandbox=self.sandbox,
            max_budget_usd=max_budget_usd,
            timeout_s=timeout_s,
            check_packages=False,
            resume_session_id=resume_session_id,
        )

    def run(
        self,
        prompt: str,
        *,
        from_stage: str | None = None,
        pause_after: str | None = None,
        resume: bool = False,
    ) -> PipelineState:
        started = time.monotonic()
        ledger = BudgetLedger(
            timeout_s=self.timeout_s,
            max_budget_usd=self.max_budget_usd,
            started_at=started,
            require_solvable=self.require_solvable,
            audit=self.audit,
        )
        workflow = self.workflow_spec
        step_ids = workflow.step_ids()

        resolved_from = resolve_step_alias(from_stage, workflow)
        resolved_pause = resolve_step_alias(pause_after, workflow)
        for label, value in (("from_stage", resolved_from), ("pause_after", resolved_pause)):
            if value is not None and value not in step_ids:
                raise ValueError(
                    f"{label} must be one of {', '.join(step_ids)}, got {value!r}"
                )

        ckpt_path: Path | None = None
        state: PipelineState | None = None
        if resume:
            ckpt_path = latest_checkpoint(self.workspace)
            if ckpt_path is None:
                raise FileNotFoundError(
                    f"no pipeline checkpoint found under {self.workspace / '.vidyagym' / 'build-runs'}"
                )
            state = PipelineState.load(ckpt_path)
            if prompt:
                state.prompt = prompt
            self.log(
                f"[pipeline] resuming run {state.run_id} (workflow={workflow.name}, completed={state.completed_stages})"
            )
        if state is None:
            run_id = uuid.uuid4().hex[:8]
            state = PipelineState(
                run_id=run_id,
                prompt=prompt,
                harness=self.harness,
                workflow=workflow.name,
            )
            ckpt_path = (
                self.workspace / ".vidyagym" / "build-runs" / f"{run_id}.pipeline.json"
            )
        assert ckpt_path is not None

        start_idx = step_ids.index(resolved_from) if resolved_from else 0
        if resolved_from:
            state.completed_stages = [
                s for s in state.completed_stages if s in step_ids and step_ids.index(s) < start_idx
            ]
        state.workflow = workflow.name
        state.status = "running"
        state.error = None
        state.save(ckpt_path)
        materialize_workflow(self.workspace, workflow, force=False)
        run_wf_snapshot = ckpt_path.with_name(f"{state.run_id}.workflow.yaml")
        if not run_wf_snapshot.exists():
            run_wf_snapshot.write_text(dump_workflow_yaml(workflow), encoding="utf-8")

        prototypes = discover_prototypes(self.workspace)
        feedback_store = AttemptFeedbackStore(self.workspace, state.run_id)
        try:
            for idx, step_spec in enumerate(workflow.steps):
                if idx < start_idx or step_spec.id in state.completed_stages:
                    continue
                if not evaluate_condition(
                    step_spec.when,
                    require_solvable=self.require_solvable,
                    audit=self.audit,
                ):
                    state.stage_details[step_spec.id] = (
                        f"skipped (condition {step_spec.when!r} is false)"
                    )
                    if step_spec.id not in state.completed_stages:
                        state.completed_stages.append(step_spec.id)
                    state.save(ckpt_path)
                    continue

                rem_timeout = ledger.remaining_timeout_s()
                if rem_timeout is not None and rem_timeout <= 0.0:
                    state.status = "failed"
                    state.error = f"global timeout exhausted before step {step_spec.id}"
                    state.save(ckpt_path)
                    self.log(f"[pipeline] {state.error}")
                    return state
                spent_now = sum(state.stage_cost_usd.values())
                rem_budget = ledger.remaining_budget_usd(spent_now)
                if step_spec.uses_llm and rem_budget is not None and rem_budget <= 0.0:
                    state.status = "failed"
                    state.error = (
                        f"global budget exhausted (${spent_now:.2f}/${self.max_budget_usd:.2f}) "
                        f"before step {step_spec.id}"
                    )
                    state.save(ckpt_path)
                    self.log(f"[pipeline] {state.error}")
                    return state

                state.current_stage = step_spec.id
                state.save(ckpt_path)
                self.log(
                    f"\n── STEP {idx + 1}/{len(workflow.steps)}: {step_spec.id} ({step_spec.uses}) ──"
                )
                step_started = time.monotonic()
                result = self._execute_step(
                    idx,
                    step_spec,
                    state,
                    prototypes,
                    ckpt_path,
                    ledger=ledger,
                    feedback_store=feedback_store,
                )
                step_elapsed = round(time.monotonic() - step_started, 2)
                state.stage_elapsed_s[step_spec.id] = round(
                    state.stage_elapsed_s.get(step_spec.id, 0.0) + step_elapsed, 2
                )
                state.stage_details[step_spec.id] = result.detail
                self.log(
                    f"[pipeline] STEP {step_spec.id} {'PASSED' if result.ok else 'FAILED'} "
                    f"({step_elapsed:.1f}s): {result.detail}"
                )
                if workflow.cleanup_between_steps:
                    _stop_all_host_instances()
                if not result.ok:
                    state.status = "failed"
                    state.error = result.detail
                    state.save(ckpt_path)
                    return state
                if step_spec.id not in state.completed_stages:
                    state.completed_stages.append(step_spec.id)
                pkg = find_workspace_package(self.workspace)
                if pkg is not None:
                    state.package_dir = str(pkg)
                state.save(ckpt_path)
                if resolved_pause == step_spec.id:
                    state.status = "paused"
                    state.save(ckpt_path)
                    self.log(
                        f"[pipeline] paused after {step_spec.id}; resume with "
                        f"`vidyagym build --dir {self.workspace} --resume`"
                    )
                    return state
            state.status = "passed"
            state.current_stage = None
            state.save(ckpt_path)
            elapsed = time.monotonic() - started
            total_cost = sum(state.stage_cost_usd.values())
            cost_suffix = f", cost=${total_cost:.2f}" if total_cost > 0 else ""
            self.log(
                f"\n[pipeline] BUILD SUCCEEDED ({elapsed:.1f}s{cost_suffix}, run_id={state.run_id})"
            )
            return state
        finally:
            _stop_all_host_instances()

    def _execute_step(
        self,
        idx: int,
        step_spec: StepSpec,
        state: PipelineState,
        prototypes: list[dict],
        ckpt_path: Path,
        *,
        ledger: BudgetLedger,
        feedback_store: AttemptFeedbackStore,
    ) -> StepResult:
        step_cls = resolve_step_class(step_spec.uses)
        step_impl = step_cls()

        def invoke_for_step(
            prompt: str,
            budget_share: float | None,
            timeout_share: float | None,
            *,
            in_repair: bool = False,
            fresh_session: bool = False,
            attempts_left: int = 1,
        ) -> AgentRunResult:
            spent = sum(state.stage_cost_usd.values())
            b_alloc, t_alloc = ledger.allocate_for_invocation(
                self.workflow_spec.steps,
                idx,
                state.completed_stages,
                budget_share=budget_share,
                timeout_share=timeout_share,
                spent_usd=spent,
                in_repair=in_repair,
                attempts_left=attempts_left,
            )
            started_wall = time.time() - 1.0
            t0 = time.monotonic()
            # Context-budget rollover (Recreate-AAA usage_policy pattern): if the active
            # session crossed `context_budget_tokens`, start a fresh session anchored on the
            # compact on-disk progress ledger so we stop re-sending 150k+ tokens every tool call.
            rolled_over = (
                not fresh_session
                and bool(state.session_id)
                and self.context_budget_tokens > 0
                and state.session_context_tokens >= self.context_budget_tokens
            )
            if rolled_over:
                from vidyagym.builder.progress import ProgressLedger

                self.log(
                    f"[pipeline] context budget reached ({state.session_context_tokens:,} >= "
                    f"{self.context_budget_tokens:,} tokens); rolling over to fresh session"
                )
                state.session_id = None
                state.session_context_tokens = 0
                progress_summary = ProgressLedger(self.workspace).format_compact()
                prompt = (
                    "FRESH SESSION (context rollover): the previous session crossed the token "
                    "budget and was closed cleanly. Existing workspace files are intact — do NOT "
                    "redo already-passing work.\n"
                    f"Current measured progress:\n{progress_summary}\n\n"
                    f"{prompt}"
                )
            resume_sid = None if (fresh_session or rolled_over) else state.session_id
            if resume_sid:
                self.log(f"[pipeline] resuming agent session {resume_sid[:8]}...")
                code = self._invoke_agent(
                    step_spec.id,
                    prompt,
                    max_budget_usd=b_alloc,
                    timeout_s=t_alloc,
                    resume_session_id=resume_sid,
                )
            else:
                code = self._invoke_agent(
                    step_spec.id,
                    prompt,
                    max_budget_usd=b_alloc,
                    timeout_s=t_alloc,
                )
            elapsed = time.monotonic() - t0
            _stop_all_host_instances()
            summary, cost_usd, log_path = extract_run_telemetry(
                self.workspace, after_mtime=started_wall
            )
            session_id = extract_run_session_id(log_path)
            if log_path is not None:
                from vidyagym.builder.telemetry import AgentLogParser

                peak_ctx = AgentLogParser.parse_file(log_path).peak_context_tokens
                if peak_ctx > 0 and not fresh_session:
                    state.session_context_tokens = max(state.session_context_tokens, peak_ctx)
            if not fresh_session and session_id:
                state.session_id = session_id
                state.save(ckpt_path)
            if cost_usd is not None:
                state.stage_cost_usd[step_spec.id] = round(
                    state.stage_cost_usd.get(step_spec.id, 0.0) + cost_usd, 4
                )
            return AgentRunResult(
                exit_code=code,
                elapsed_s=elapsed,
                cost_usd=cost_usd,
                summary=summary,
                log_path=log_path,
                session_id=session_id,
            )

        ctx = StepContext(
            workspace=self.workspace,
            state=state,
            step=step_spec,
            workflow=self.workflow_spec,
            require_solvable=self.require_solvable,
            prototypes=prototypes,
            log=self.log,
            _invoke_fn=invoke_for_step,
            _remaining_budget_fn=lambda: ledger.remaining_budget_usd(
                sum(state.stage_cost_usd.values())
            ),
            _remaining_timeout_fn=ledger.remaining_timeout_s,
        )

        result = step_impl.run(ctx)

        repair_cfg = step_spec.repair
        max_step_repairs = (
            min(repair_cfg.max_attempts, self.max_repairs)
            if repair_cfg and repair_cfg.max_attempts > 0
            else 0
        )
        step_repairs = 0
        min_repair_window_s = 90.0 if step_spec.uses.startswith("verify") else 60.0
        while not result.ok and result.repair_prompt and step_repairs < max_step_repairs:
            rem_timeout = ledger.remaining_timeout_s()
            if rem_timeout is not None and rem_timeout <= min_repair_window_s:
                self.log(
                    f"[pipeline] global timeout reached; skipping further repair for {step_spec.id}"
                )
                break
            spent_now = sum(state.stage_cost_usd.values())
            rem_budget = ledger.remaining_budget_usd(spent_now)
            if rem_budget is not None and rem_budget <= 0.0:
                self.log(
                    f"[pipeline] global budget exhausted (${spent_now:.2f}/${self.max_budget_usd:.2f}); "
                    f"skipping further repair for {step_spec.id}"
                )
                break
            step_repairs += 1
            attempts_left = max(1, max_step_repairs - step_repairs + 1)
            state.repair_attempts += 1
            state.save(ckpt_path)
            feedback_path = feedback_store.write(
                state.repair_attempts,
                step_id=step_spec.id,
                summary=result.detail,
                diagnosis=result.diagnosis or result.detail,
                failed_checks=result.failed_checks,
            )
            self.log(
                f"[pipeline] {step_spec.id} repair attempt {step_repairs}/{max_step_repairs} "
                f"(feedback={feedback_path.name}): {result.detail}"
            )
            repair_prompt = AttemptFeedbackStore.strip_feedback(result.repair_prompt)
            fp_before = package_source_sha256(ctx.find_package())
            repair_run = invoke_for_step(
                repair_prompt,
                repair_cfg.budget_share if repair_cfg else 0.15,
                repair_cfg.timeout_share if repair_cfg else 0.15,
                in_repair=True,
                attempts_left=attempts_left,
            )
            if repair_run.exit_code not in (0, 124):
                return StepResult(
                    ok=False,
                    detail=f"repair agent exited with code {repair_run.exit_code} after: {result.detail}",
                    diagnosis=result.diagnosis,
                    failed_checks=result.failed_checks,
                )
            fp_after = package_source_sha256(ctx.find_package())
            if fp_before and fp_after == fp_before and repair_run.exit_code == 124:
                self.log(
                    f"[pipeline] {step_spec.id} repair timed out with 0 package edits; "
                    f"skipping redundant re-check"
                )
                break
            if step_spec.uses == "build":
                gate = gate_build(
                    self.workspace,
                    check_bridge=BuildStep.should_check_bridge(ctx)
                    or repair_run.exit_code == 124,
                    on_progress=self.log,
                )
                if gate.ok:
                    result = StepResult(ok=True, detail=gate.detail)
                else:
                    result = StepResult(
                        ok=False,
                        detail=gate.detail,
                        diagnosis=gate.detail,
                        repair_prompt=build_stage_prompt(
                            "build_repair",
                            state.prompt,
                            workspace=self.workspace,
                            diagnosis=gate.detail,
                            resumed=bool(state.session_id),
                        ),
                    )
            elif isinstance(step_impl, AuditStep):
                # Fast inner loop: check offline package gate (~2s), then re-review (~25s).
                # Cold-boot `verify` runs ONCE after review approves.
                bgate = gate_build(self.workspace, check_bridge=False, on_progress=self.log)
                if not bgate.ok:
                    result = StepResult(
                        ok=False,
                        detail=f"post-review offline gate failed: {bgate.detail}",
                        diagnosis=bgate.detail,
                        repair_prompt=build_stage_prompt(
                            "build_repair",
                            state.prompt,
                            workspace=self.workspace,
                            diagnosis=bgate.detail,
                            resumed=bool(state.session_id),
                        ),
                    )
                else:
                    result = step_impl.run(ctx)
            else:
                result = step_impl.run(ctx)

        return result


__all__ = [
    "AgentRunResult",
    "BudgetLedger",
    "GateResult",
    "PipelineState",
    "STAGES",
    "STAGE_SPECS",
    "StageName",
    "StageSpec",
    "StagedBuildPipeline",
    "StepContext",
    "StepResult",
    "build_stage_prompt",
    "classify_qualification_failures",
    "discover_prototypes",
    "discover_workspace_notes",
    "extract_run_session_id",
    "extract_run_telemetry",
    "find_workspace_package",
    "gate_build",
    "gate_explore",
    "gate_package",
    "gate_verify",
    "latest_checkpoint",
    "load_workflow",
    "resolve_step_alias",
]
