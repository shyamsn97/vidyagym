"""Modular `PipelineStep` interface, thin built-in step classes, and step plugin resolver.

Delegates workspace inspection (`workspace_state.py`), prompt rendering (`prompts.py`),
deterministic verification (`gates.py`), log telemetry (`telemetry.py`), and visual critique
(`critic.py`) to their dedicated single-owner modules.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from vidyagym.builder.critic import VisualCritic, parse_critic_reply
from vidyagym.builder.gates import (
    GateResult,
    StructuralCache,
    classify_qualification_failures,
    gate_build,
    gate_explore,
    gate_package,
    gate_verify,
    has_verified_winning_run,
)
from vidyagym.builder.prompts import build_stage_prompt
from vidyagym.builder.telemetry import extract_run_session_id, extract_run_telemetry
from vidyagym.builder.workflow import StepSpec, WorkflowSpec
from vidyagym.builder.workspace_state import (
    discover_prototypes,
    discover_workspace_notes,
    find_workspace_package,
)

if TYPE_CHECKING:
    from vidyagym.builder.pipeline import PipelineState


def _structural_cache_path(workspace: Path, adapter_id: str, task_name: str) -> Path:
    return StructuralCache(workspace, adapter_id, task_name).path


@dataclass(frozen=True)
class AgentRunResult:
    """Telemetry returned by a single coding-agent harness invocation."""

    exit_code: int
    elapsed_s: float
    cost_usd: float | None = None
    summary: str | None = None
    log_path: Path | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class StepResult:
    """Outcome of running one `PipelineStep`."""

    ok: bool
    detail: str
    diagnosis: str | None = None
    failed_checks: tuple[str, ...] = ()
    repair_prompt: str | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepContext:
    """Shared execution context passed to every `PipelineStep.run()`."""

    workspace: Path
    state: PipelineState
    step: StepSpec
    workflow: WorkflowSpec
    require_solvable: bool
    prototypes: list[dict[str, Any]]
    log: Callable[[str], None]
    _invoke_fn: Callable[..., AgentRunResult]
    _remaining_budget_fn: Callable[[], float | None]
    _remaining_timeout_fn: Callable[[], float | None]

    @property
    def has_active_session(self) -> bool:
        """Whether the pipeline already has an agent session to resume."""
        return bool(getattr(self.state, "session_id", None))

    def invoke_agent(
        self,
        prompt: str,
        *,
        budget_share: float | None = None,
        timeout_share: float | None = None,
        fresh_session: bool = False,
    ) -> AgentRunResult:
        b = self.step.budget_share if budget_share is None else budget_share
        t = self.step.timeout_share if timeout_share is None else timeout_share
        if fresh_session:
            return self._invoke_fn(prompt, b, t, fresh_session=True)
        return self._invoke_fn(prompt, b, t)

    def remaining_budget_usd(self) -> float | None:
        return self._remaining_budget_fn()

    def remaining_timeout_s(self) -> float | None:
        return self._remaining_timeout_fn()

    def find_package(self) -> Path | None:
        return find_workspace_package(self.workspace)


class PipelineStep(ABC):
    """Base class for built-in and user-defined workflow steps."""

    type_name: ClassVar[str]

    @abstractmethod
    def run(self, ctx: StepContext) -> StepResult:
        """Execute this step and return a deterministic `StepResult`."""

    def on_timeout(self, ctx: StepContext, run: AgentRunResult) -> StepResult:
        """Hook called when an LLM invocation exits with timeout code `124`."""
        return StepResult(
            ok=False,
            detail=f"{ctx.step.id} agent timed out (exit 124 after {run.elapsed_s:.0f}s)",
            diagnosis=run.summary,
        )


def _env_name_for_workspace(workspace: Path) -> str | None:
    pkg_dir = find_workspace_package(workspace)
    if pkg_dir is None:
        return None
    from vidyagym.package.manifest import load_manifest

    try:
        manifest = load_manifest(pkg_dir)
    except Exception:
        return None
    if not manifest.tasks:
        return None
    return f"{manifest.id}/{next(iter(manifest.tasks))}"


class ExploreStep(PipelineStep):
    type_name: ClassVar[str] = "explore"

    def run(self, ctx: StepContext) -> StepResult:
        prompt = build_stage_prompt(
            "explore",
            ctx.state.prompt,
            workspace=ctx.workspace,
            prototypes=ctx.prototypes,
        )
        run = ctx.invoke_agent(prompt)
        if run.summary:
            ctx.state.explore_summary = run.summary
        if run.exit_code == 124:
            return self.on_timeout(ctx, run)
        if run.exit_code != 0:
            return StepResult(
                ok=False, detail=f"explore agent exited with code {run.exit_code}"
            )
        gate = gate_explore(
            ctx.workspace,
            explore_summary=ctx.state.explore_summary,
            require_findings=True,
        )
        return StepResult(ok=gate.ok, detail=gate.detail)

    def on_timeout(self, ctx: StepContext, run: AgentRunResult) -> StepResult:
        if run.summary:
            ctx.state.explore_summary = run.summary
        gate = gate_explore(
            ctx.workspace,
            explore_summary=ctx.state.explore_summary,
            require_findings=True,
        )
        if not gate.ok:
            return StepResult(
                ok=False,
                detail=(
                    f"explore timed out after {run.elapsed_s:.0f}s before writing any notes "
                    f"or summary ({gate.detail})"
                ),
            )
        return StepResult(
            ok=True,
            detail=f"{gate.detail} (timed out after {run.elapsed_s:.0f}s; continuing with partial findings)",
        )


class BuildStep(PipelineStep):
    type_name: ClassVar[str] = "build"

    @staticmethod
    def should_check_bridge(ctx: StepContext) -> bool:
        if "check_bridge" in ctx.step.config:
            return bool(ctx.step.config["check_bridge"])
        ids = ctx.workflow.step_ids()
        try:
            cur_idx = ids.index(ctx.step.id)
        except ValueError:
            cur_idx = -1
        for later in ctx.workflow.steps[cur_idx + 1 :]:
            if later.uses in ("verify_structural", "verify_full", "verify"):
                return False
        return True

    def _run_gate(self, ctx: StepContext) -> GateResult:
        return gate_build(
            ctx.workspace,
            check_bridge=self.should_check_bridge(ctx),
            on_progress=ctx.log,
        )

    def run(self, ctx: StepContext) -> StepResult:
        include_explore = bool(ctx.step.config.get("include_explore", False))
        include_solve = bool(ctx.step.config.get("include_solve", False))
        prompt = build_stage_prompt(
            "build",
            ctx.state.prompt,
            workspace=ctx.workspace,
            prototypes=ctx.prototypes,
            explore_summary=ctx.state.explore_summary,
            resumed=ctx.has_active_session,
            include_explore=include_explore,
            include_solve=include_solve,
            require_solvable=ctx.require_solvable,
        )
        run = ctx.invoke_agent(prompt)
        if run.exit_code == 124:
            return self.on_timeout(ctx, run)
        gate = self._run_gate(ctx)
        if gate.ok and not self.should_check_bridge(ctx):
            # Never let a build pass Step 1 if the agent exited without a passing
            # `bridge_check` on the current source (e.g. gave up mid-boot).
            pkg_dir = find_workspace_package(ctx.workspace)
            if pkg_dir is not None:
                from vidyagym.builder.progress import ProgressLedger
                from vidyagym.package.manifest import load_manifest

                try:
                    manifest = load_manifest(pkg_dir)
                except Exception:
                    manifest = None
                if manifest is not None and manifest.launch:
                    bc_status = (
                        ProgressLedger(ctx.workspace)
                        .status(pkg_dir)["gates"]["bridge_check"]["status"]
                    )
                    if bc_status != "passed":
                        ctx.log(
                            f"[build] no current passing `bridge_check` in progress ledger "
                            f"(status={bc_status}); running live `bridge check` gate..."
                        )
                        gate = gate_build(ctx.workspace, check_bridge=True, on_progress=ctx.log)
        if gate.ok and include_solve and ctx.require_solvable:
            pkg_dir = find_workspace_package(ctx.workspace)
            if pkg_dir is not None:
                from vidyagym.package.manifest import load_manifest

                try:
                    manifest = load_manifest(pkg_dir)
                except Exception:
                    manifest = None
                if manifest is not None and manifest.launch and not has_verified_winning_run(pkg_dir):
                    gate = GateResult(
                        ok=False,
                        detail=(
                            f"package {manifest.id} has no verified winning run in "
                            "evidence/runs/ yet; fix the task/baseline policy and record a "
                            "passing `vidyagym play` run before cold-boot qualification"
                        ),
                        route_to="build",
                    )
        if gate.ok:
            suffix = (
                f" (agent exited {run.exit_code} after passing build gate)"
                if run.exit_code != 0
                else ""
            )
            return StepResult(ok=True, detail=f"{gate.detail}{suffix}")
        prefix = (
            f"build agent exited with code {run.exit_code}: " if run.exit_code != 0 else ""
        )
        return StepResult(
            ok=False,
            detail=f"{prefix}{gate.detail}",
            diagnosis=gate.detail,
            repair_prompt=build_stage_prompt(
                "build_repair",
                ctx.state.prompt,
                workspace=ctx.workspace,
                diagnosis=gate.detail,
                resumed=ctx.has_active_session,
            ),
        )

    def on_timeout(self, ctx: StepContext, run: AgentRunResult) -> StepResult:
        # Never trust an offline-only gate on build timeout: enforce live `bridge check`
        # so broken/untested bridges enter `build_repair` instead of leaking to `verify`.
        gate = gate_build(ctx.workspace, check_bridge=True, on_progress=ctx.log)
        if gate.ok:
            return StepResult(
                ok=True,
                detail=f"{gate.detail} (build agent timed out at {run.elapsed_s:.0f}s, but gate already passes)",
            )
        # If the agent broke an already-working package during late over-iteration, roll back
        # to the last green `bridge_check`/`smoke_run` snapshot and re-verify!
        from vidyagym.builder.progress import ProgressLedger

        ledger = ProgressLedger(ctx.workspace)
        if ledger.has_last_green():
            restored, note = ledger.restore_last_green()
            if restored:
                ctx.log(f"[build] timeout gate failed; {note} — reinstalling & re-checking...")
                pkg_dir = find_workspace_package(ctx.workspace)
                if pkg_dir is not None:
                    try:
                        from vidyagym.package.install import install as install_package

                        install_package(pkg_dir)
                    except Exception as exc:
                        ctx.log(f"[build] reinstall after rollback failed: {exc}")
                gate2 = gate_build(ctx.workspace, check_bridge=True, on_progress=ctx.log)
                if gate2.ok:
                    return StepResult(
                        ok=True,
                        detail=(
                            f"{gate2.detail} (build agent timed out at {run.elapsed_s:.0f}s; "
                            f"{note} and recovered cleanly)"
                        ),
                    )
                gate = gate2
        return StepResult(
            ok=False,
            detail=f"build agent timed out ({run.elapsed_s:.0f}s) and gate failed: {gate.detail}",
            diagnosis=gate.detail,
            repair_prompt=build_stage_prompt(
                "build_repair",
                ctx.state.prompt,
                workspace=ctx.workspace,
                diagnosis=gate.detail,
                resumed=ctx.has_active_session,
            ),
        )


class VerifyStructuralStep(PipelineStep):
    type_name: ClassVar[str] = "verify_structural"

    def run(self, ctx: StepContext) -> StepResult:
        gate = gate_verify(
            ctx.workspace,
            validity=False,
            require_solvable=False,
            episodes=int(ctx.step.config.get("episodes", 5)),
            on_progress=ctx.log,
        )
        if gate.ok:
            return StepResult(ok=True, detail=gate.detail)
        diagnosis = gate.diagnosis or gate.detail
        return StepResult(
            ok=False,
            detail=gate.detail,
            diagnosis=diagnosis,
            failed_checks=gate.failed_checks,
            repair_prompt=build_stage_prompt(
                "verify_structural",
                ctx.state.prompt,
                workspace=ctx.workspace,
                diagnosis=diagnosis,
                environment=gate.target_env,
                resumed=ctx.has_active_session,
            ),
        )


class SolveStep(PipelineStep):
    type_name: ClassVar[str] = "solve"

    def run(self, ctx: StepContext) -> StepResult:
        pkg_dir = ctx.find_package()
        if has_verified_winning_run(pkg_dir):
            return StepResult(
                ok=True,
                detail="verified winning run already exists in evidence/runs/ (skipped solve agent)",
            )
        env_name = _env_name_for_workspace(ctx.workspace)
        prompt = build_stage_prompt(
            "solve",
            ctx.state.prompt,
            workspace=ctx.workspace,
            environment=env_name,
            resumed=ctx.has_active_session,
        )
        run = ctx.invoke_agent(prompt)
        if run.exit_code == 124:
            return self.on_timeout(ctx, run)
        if has_verified_winning_run(ctx.find_package()):
            return StepResult(
                ok=True,
                detail=f"verified winning run recorded for {env_name or 'environment'}",
            )
        if run.exit_code != 0:
            return StepResult(
                ok=False,
                detail=f"solve agent exited with code {run.exit_code} without recording a verified winning run",
            )
        return StepResult(
            ok=True,
            detail=f"solve step finished for {env_name or 'environment'} (verifying in verify_full)",
        )

    def on_timeout(self, ctx: StepContext, run: AgentRunResult) -> StepResult:
        if has_verified_winning_run(ctx.find_package()):
            return StepResult(
                ok=True,
                detail=f"solve agent timed out ({run.elapsed_s:.0f}s), but a verified winning run was recorded",
            )
        return StepResult(
            ok=False,
            detail=f"solve agent timed out ({run.elapsed_s:.0f}s) before recording a verified winning run",
            diagnosis=run.summary,
        )


class VerifyFullStep(PipelineStep):
    type_name: ClassVar[str] = "verify_full"

    def run(self, ctx: StepContext) -> StepResult:
        gate = gate_verify(
            ctx.workspace,
            validity=True,
            require_solvable=ctx.require_solvable,
            episodes=int(ctx.step.config.get("episodes", 5)),
            on_progress=ctx.log,
        )
        if gate.ok:
            return StepResult(ok=True, detail=gate.detail)
        diagnosis = gate.diagnosis or gate.detail
        return StepResult(
            ok=False,
            detail=gate.detail,
            diagnosis=diagnosis,
            failed_checks=gate.failed_checks,
            repair_prompt=build_stage_prompt(
                "verify",
                ctx.state.prompt,
                workspace=ctx.workspace,
                diagnosis=diagnosis,
                environment=gate.target_env,
                resumed=ctx.has_active_session,
            ),
        )


class VerifyLegacyStep(VerifyFullStep):
    type_name: ClassVar[str] = "verify"


class AuditStep(PipelineStep):
    """Fresh-context visual + semantic critic using rendered keyframe contact sheets."""

    type_name: ClassVar[str] = "audit"

    def run(self, ctx: StepContext) -> StepResult:
        from vidyagym.builder.gates import check_bridge_task_wiring

        pkg_dir = ctx.find_package()
        env_name = _env_name_for_workspace(ctx.workspace) or "<id>/<task>"
        if pkg_dir is not None:
            wiring_issues = check_bridge_task_wiring(pkg_dir)
            if wiring_issues:
                diag = "Static bridge/task wiring check failed:\n" + "\n".join(
                    f"- {item}" for item in wiring_issues
                )
                ctx.log(f"[audit] static wiring issues:\n{diag}")
                return StepResult(
                    ok=False,
                    detail=f"static bridge/task wiring failed ({len(wiring_issues)} issue(s))",
                    diagnosis=diag,
                    failed_checks=("bridge_wiring",),
                    repair_prompt=build_stage_prompt(
                        "build_repair",
                        ctx.state.prompt,
                        workspace=ctx.workspace,
                        diagnosis=(
                            f"{diag}\n\n"
                            "Fix these wiring defects in bridge/ and tasks.py, run `vidyagym install` "
                            "and offline `pytest -q -m 'not live'`, and stop the game cleanly. "
                            "Do NOT run `vidyagym qualify` — the pipeline runs cold-boot verify after review approves."
                        ),
                        environment=env_name if env_name != "<id>/<task>" else None,
                        resumed=ctx.has_active_session,
                    ),
                )
        sheet_path: Path | None = None
        if pkg_dir is not None:
            critic = VisualCritic()
            prompt, sheet_path = critic.build_prompt(
                ctx.state.prompt,
                package_dir=pkg_dir,
                environment=env_name,
                output_dir=ctx.workspace / ".vidyagym" / "build-runs" / ctx.state.run_id,
                allow_edits=bool(ctx.step.config.get("allow_edits", True)),
            )
        else:
            prompt = build_stage_prompt(
                "audit",
                ctx.state.prompt,
                workspace=ctx.workspace,
                environment=env_name,
            )
        # Independent reviewer ALWAYS runs in a fresh context without overwriting builder session.
        run = ctx.invoke_agent(prompt, fresh_session=True)
        if run.exit_code == 124:
            return self.on_timeout(ctx, run)
        if run.exit_code != 0:
            return StepResult(ok=False, detail=f"audit agent exited with code {run.exit_code}")
        approved, findings = parse_critic_reply(run.summary)
        gate = gate_build(ctx.workspace, check_bridge=False)
        artifacts = {"contact_sheet": str(sheet_path)} if sheet_path else {}
        if not gate.ok:
            return StepResult(ok=False, detail=f"audit broke package gate ({gate.detail})", artifacts=artifacts)
        if not approved and bool(ctx.step.config.get("strict", False)):
            diag = "\n".join(f"- {f}" for f in findings)
            ctx.log(f"[audit] REVISE findings:\n{diag}")
            return StepResult(
                ok=False,
                detail=f"independent review requested revisions ({len(findings)} finding(s))",
                diagnosis=diag,
                repair_prompt=build_stage_prompt(
                    "build_repair",
                    ctx.state.prompt,
                    workspace=ctx.workspace,
                    diagnosis=(
                        "Independent code & contract review found defects:\n"
                        f"{diag}\n\n"
                        "Fix these issues in bridge/ and tasks.py, run `vidyagym install` and "
                        "offline `pytest -q -m 'not live'`, and leave the game stopped. "
                        "Do NOT run `vidyagym qualify` — the pipeline runs cold-boot verify once review approves."
                    ),
                    environment=env_name if env_name != "<id>/<task>" else None,
                    resumed=ctx.has_active_session,
                ),
                artifacts=artifacts,
            )
        return StepResult(ok=True, detail=f"audit complete ({gate.detail})", artifacts=artifacts)

    def on_timeout(self, ctx: StepContext, run: AgentRunResult) -> StepResult:
        gate = gate_build(ctx.workspace, check_bridge=False)
        return StepResult(
            ok=gate.ok,
            detail=f"audit timed out ({run.elapsed_s:.0f}s); {gate.detail}",
        )


class PackageStep(PipelineStep):
    type_name: ClassVar[str] = "package"

    def run(self, ctx: StepContext) -> StepResult:
        gate = gate_package(ctx.workspace)
        return StepResult(ok=gate.ok, detail=gate.detail)


class TrainStep(PipelineStep):
    type_name: ClassVar[str] = "train"

    def run(self, ctx: StepContext) -> StepResult:
        import json

        env_name = _env_name_for_workspace(ctx.workspace)
        if env_name is None:
            return StepResult(ok=False, detail="no package directory found for train step")
        cfg = ctx.step.config
        out_dir = Path(str(cfg.get("out") or (ctx.workspace / ".vidyagym" / "train-smoke")))
        cmd = [
            sys.executable,
            "-m",
            "vidyagym.cli",
            "train",
            env_name,
            "--algo",
            str(cfg.get("algo", "auto")),
            "--steps",
            str(int(cfg.get("steps", cfg.get("total_timesteps", 2_000)))),
            "--obs-mode",
            str(cfg.get("obs_mode", "auto")),
            "--arch",
            str(cfg.get("arch", "auto")),
            "--num-envs",
            str(int(cfg.get("num_envs", cfg.get("n_envs", 1)))),
            "--eval-every",
            str(int(cfg.get("eval_every", 1_000))),
            "--eval-episodes",
            str(int(cfg.get("eval_episodes", 3))),
            "--baseline-episodes",
            str(int(cfg.get("baseline_episodes", 3))),
            "--out",
            str(out_dir),
        ]
        if cfg.get("device"):
            cmd += ["--device", str(cfg["device"])]
        if cfg.get("timescale") is not None:
            cmd += ["--timescale", str(cfg["timescale"])]
        if cfg.get("frame"):
            cmd += ["--frame", str(cfg["frame"])]
        if cfg.get("n_steps") is not None:
            cmd += ["--n-steps", str(int(cfg["n_steps"]))]
        if cfg.get("batch_size") is not None:
            cmd += ["--batch-size", str(int(cfg["batch_size"]))]
        proc = subprocess.run(cmd, cwd=str(ctx.workspace), capture_output=True, text=True)
        if proc.returncode != 0:
            tail = (proc.stderr + "\n" + proc.stdout).strip().splitlines()[-12:]
            return StepResult(
                ok=False,
                detail=f"vidyagym train failed (exit {proc.returncode}):\n" + "\n".join(tail),
            )
        status_path = out_dir / "status.json"
        if not status_path.is_file():
            return StepResult(ok=False, detail=f"vidyagym train produced no status.json at {out_dir}")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("state") != "completed":
            return StepResult(
                ok=False,
                detail=f"vidyagym train ended in state={status.get('state')}: {status.get('error')}",
            )
        best = status.get("best_eval_return")
        rand = status.get("random_mean_return")
        lift = status.get("lift_over_random")
        min_lift = cfg.get("min_lift_over_random")
        if min_lift is not None and (lift is None or float(lift) < float(min_lift)):
            return StepResult(
                ok=False,
                detail=(
                    f"train lift_over_random={lift} < min_lift_over_random={min_lift} "
                    f"(random={rand}, best_eval={best})"
                ),
            )
        if bool(cfg.get("require_positive_return", False)) and (best is None or float(best) <= 0.0):
            return StepResult(
                ok=False,
                detail=f"train best_eval_return={best} <= 0 (random={rand}); verify positive rewards fire",
            )
        return StepResult(
            ok=True,
            detail=(
                f"vidyagym train {status.get('algo')} on {env_name}: "
                f"random={rand} -> best_eval={best} (lift={lift}, fps={status.get('fps')})"
            ),
            artifacts={"train_status": str(status_path), "best_model": str(out_dir / "best_model.zip")},
        )


class ShellCommandStep(PipelineStep):
    type_name: ClassVar[str] = "shell"

    def run(self, ctx: StepContext) -> StepResult:
        raw_cmd = ctx.step.config.get("cmd")
        if not raw_cmd:
            return StepResult(
                ok=False, detail=f"shell step {ctx.step.id!r} missing required config.cmd"
            )
        pkg_dir = ctx.find_package()
        env_name = _env_name_for_workspace(ctx.workspace) or ""
        subst = {
            "workspace": str(ctx.workspace),
            "package_dir": str(pkg_dir) if pkg_dir is not None else "",
            "env": env_name,
        }
        if isinstance(raw_cmd, list):
            cmd: Any = [str(part).format(**subst) for part in raw_cmd]
            use_shell = False
        else:
            cmd = str(raw_cmd).format(**subst)
            use_shell = True
        cwd_raw = ctx.step.config.get("cwd")
        cwd = Path(str(cwd_raw).format(**subst)) if cwd_raw else ctx.workspace
        timeout_s = ctx.step.config.get("timeout_s")
        try:
            proc = subprocess.run(
                cmd,
                shell=use_shell,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=float(timeout_s) if timeout_s is not None else None,
            )
        except subprocess.TimeoutExpired:
            return StepResult(
                ok=False, detail=f"shell step {ctx.step.id!r} timed out after {timeout_s}s"
            )
        if proc.returncode == 0:
            summary = (proc.stdout.strip().splitlines()[-1:] or ["ok"])[0]
            return StepResult(ok=True, detail=f"{ctx.step.id}: {summary}")
        tail = (proc.stderr + "\n" + proc.stdout).strip().splitlines()[-10:]
        return StepResult(
            ok=False,
            detail=f"shell step {ctx.step.id!r} failed (exit {proc.returncode}):\n"
            + "\n".join(tail),
        )


BUILTIN_STEPS: dict[str, type[PipelineStep]] = {
    cls.type_name: cls
    for cls in (
        ExploreStep,
        BuildStep,
        VerifyStructuralStep,
        SolveStep,
        VerifyFullStep,
        VerifyLegacyStep,
        AuditStep,
        PackageStep,
        TrainStep,
        ShellCommandStep,
    )
}


def resolve_step_class(uses: str) -> type[PipelineStep]:
    """Resolve a step `uses` / `_target_` spec to a `PipelineStep` subclass.

    Supports:
      - Built-in short aliases (`build`, `verify_full`, `audit`, `package`, `shell`, ...)
      - Colon targets (`my_pkg.steps:CustomStep`)
      - Hydra-style dotted class targets (`my_pkg.steps.CustomStep`)
      - `vidyagym.pipeline_steps` entry points
    """
    if uses in BUILTIN_STEPS:
        return BUILTIN_STEPS[uses]

    if ":" in uses or "." in uses:
        if ":" in uses:
            mod_name, _, attr = uses.rpartition(":")
        else:
            mod_name, _, attr = uses.rpartition(".")
        module = importlib.import_module(mod_name)
        cls = getattr(module, attr, None)
        if not isinstance(cls, type) or not issubclass(cls, PipelineStep):
            raise TypeError(f"{uses!r} is not a PipelineStep subclass")
        return cls

    for ep in entry_points(group="vidyagym.pipeline_steps"):
        if ep.name == uses:
            loaded = ep.load()
            if not isinstance(loaded, type) or not issubclass(loaded, PipelineStep):
                raise TypeError(f"entry point {uses!r} did not load a PipelineStep subclass")
            return loaded

    raise ValueError(
        f"unknown pipeline step {uses!r}; built-ins: {', '.join(sorted(BUILTIN_STEPS))}, "
        "or pass 'module.path.ClassName' / 'module.path:ClassName'"
    )


__all__ = [
    "AgentRunResult",
    "AuditStep",
    "BUILTIN_STEPS",
    "BuildStep",
    "ExploreStep",
    "GateResult",
    "PackageStep",
    "PipelineStep",
    "ShellCommandStep",
    "SolveStep",
    "StepContext",
    "StepResult",
    "TrainStep",
    "VerifyFullStep",
    "VerifyLegacyStep",
    "VerifyStructuralStep",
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
    "has_verified_winning_run",
    "resolve_step_class",
]
