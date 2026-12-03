"""Deterministic verification gates and per-task structural caching for builder pipelines.

Reuses `RunStore` (evidence/runs/) and `QualificationFreshness` (evidence/qualification/)
directly so build, verify, and package check enforce the exact same invariants.
"""

from __future__ import annotations

import json
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vidyagym.builder.workspace_state import (
    WorkspaceInspector,
    discover_workspace_notes,
    find_workspace_package,
)
from vidyagym.gym.evidence import RECORDERS, RunStore
from vidyagym.gym.traces import verify as _trace_verify
from vidyagym.package.freshness import QualificationFreshness
from vidyagym.package.package import Package

VALIDITY_CHECK_NAMES: tuple[str, ...] = (
    "random_signal",
    "dense_reward",
    "agent_runs",
    "decisions_matter",
)


@dataclass(frozen=True)
class GateResult:
    ok: bool
    detail: str
    route_to: str | None = None
    failed_checks: tuple[str, ...] = ()
    diagnosis: str | None = None
    target_env: str | None = None


class Gate(ABC):
    """Base interface for deterministic stage exit gates."""

    @abstractmethod
    def evaluate(self, workspace: Path) -> GateResult: ...


def classify_qualification_failures(report: Any) -> tuple[str, str]:
    """Map failed qualification checks to the stage responsible and a targeted diagnosis."""
    failed = report.failed()
    names = [c.name for c in failed]
    lines = [f"- {c.name}: {c.detail or 'failed'}" for c in failed]
    if any(n in ("reset", "game_untouched") for n in names):
        category = "Cold-boot launch / reset readiness / file-guard defect"
    elif any(
        n in ("action_effect", "frames_change", "schedule", "gymnasium_api") for n in names
    ):
        category = "Bridge control responsiveness / capture / API defect"
    elif any(n in ("random_signal", "agent_runs") for n in names):
        category = "Reward signal / solvability defect"
    else:
        category = "Qualification defect"
    return "build", f"{category}:\n" + "\n".join(lines)


def _source_code_version(pkg_dir: Path) -> str | None:
    """Compute the same 16-char source hash as `vidyagym.package.version.code_version` from disk."""
    import hashlib

    src_root = pkg_dir / "src"
    if not src_root.is_dir():
        return None
    pkg_dirs = [p for p in sorted(src_root.iterdir()) if p.is_dir() and (p / "__init__.py").is_file()]
    if not pkg_dirs:
        return None
    root = pkg_dirs[0]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + path.read_bytes())
    return digest.hexdigest()[:16]


def _ensure_package_src_on_path(pkg_dir: Path) -> None:
    """Ensure a freshly editable-installed package's `src/` is importable in this process."""
    import importlib

    src_dir = pkg_dir / "src"
    if src_dir.is_dir():
        src_str = str(src_dir.resolve())
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
    importlib.invalidate_caches()


def has_verified_winning_run(pkg_dir: Path | None, *, task: str | None = None) -> bool:
    """Return True if `pkg_dir/evidence/runs/` already contains a valid winning trace.

    Uses `RunStore` when `index.jsonl` exists (respecting current-code-first selection),
    with a fallback for standalone `.json`/`.jsonl` traces in tests.
    """
    if pkg_dir is None:
        return False
    runs_dir = pkg_dir / "evidence" / "runs"
    if not runs_dir.is_dir():
        return False

    _ensure_package_src_on_path(pkg_dir)

    store = RunStore(runs_dir)
    if store.index_path.is_file():
        try:
            from vidyagym.gym.session import code_version
            from vidyagym.package.manifest import load_manifest

            manifest = load_manifest(pkg_dir)
            task_name = task or next(iter(manifest.tasks), None)
            if task_name:
                env_name = f"{manifest.id}/{task_name}"
                try:
                    code = code_version(env_name)
                except Exception:
                    code = _source_code_version(pkg_dir)
                selection = store.select_for_qualification(env_name, current_code=code)
                if not selection.active or selection.using_older_fallback:
                    return False
                if any(run.problem is not None for run in selection.active):
                    return False
                for run in selection.active:
                    if not run.recorded_by.startswith(RECORDERS) or not run.success:
                        continue
                    trace_target = runs_dir / run.file if run.file else run.trace
                    if not trace_target:
                        continue
                    try:
                        report = _trace_verify.verify_trace(trace_target, frames=False)
                    except Exception:
                        continue
                    if report.passed:
                        return True
                return False
        except Exception:
            pass

    for trace in sorted(runs_dir.glob("*.json")):
        try:
            rec = json.loads(trace.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(rec, dict) or rec.get("success") is not True:
            continue
        recorded_by = rec.get("recorded_by")
        if recorded_by is not None and not str(recorded_by).startswith(RECORDERS):
            continue
        try:
            if _trace_verify.verify_trace(trace, frames=False).passed:
                return True
        except Exception:
            continue

    for trace in sorted(runs_dir.glob("*.jsonl")):
        if trace.name == "index.jsonl":
            continue
        try:
            if not _trace_verify.verify_trace(trace, frames=False).passed:
                continue
            for line in trace.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict) and rec.get("success") is True:
                    return True
        except Exception:
            continue
    return False


class StructuralCache:
    """Per-task structural qualification cache enabling fast validity-only delta re-runs."""

    def __init__(self, workspace: Path, adapter_id: str, task_name: str) -> None:
        self.path = (
            workspace
            / ".vidyagym"
            / "build-runs"
            / f"structural-{adapter_id}-{task_name}.json"
        )

    def load_reusable(self, pkg: Package, freshness: QualificationFreshness) -> Any | None:
        if not self.path.is_file():
            return None
        from vidyagym.gym.qualification.runner import load_report

        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            cached = load_report(self.path)
        except Exception:
            return None
        if not cached.passed or not any(c.name == "reset" for c in cached.checks):
            return None
        if not freshness.structural_matches(raw):
            return None
        return cached

    def save_from_failed_full(self, report: Any) -> None:
        """If all structural checks passed inside a failed full qualify, cache them for delta reuse."""
        from vidyagym.checks import report_json
        from vidyagym.schemas import CheckStatus

        validity_set = set(VALIDITY_CHECK_NAMES)
        structural_checks = tuple(c for c in report.checks if c.name not in validity_set)
        if not structural_checks:
            return
        if not any(
            c.name == "reset" and c.status == CheckStatus.PASSED for c in structural_checks
        ):
            return
        if any(c.status == CheckStatus.FAILED for c in structural_checks):
            return
        cached = report.model_copy(update={"checks": structural_checks})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(report_json(cached), indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def merge_with_validity(
        structural_report: Any, validity_report: Any, output_path: Path
    ) -> Any:
        from vidyagym.checks import report_json

        fresh_names = {c.name for c in validity_report.checks}
        merged_checks = (
            *(c for c in structural_report.checks if c.name not in fresh_names),
            *validity_report.checks,
        )
        merged_measurements = {
            **(structural_report.measurements or {}),
            **(validity_report.measurements or {}),
        }
        merged = validity_report.model_copy(
            update={
                "adapter_id": validity_report.adapter_id or structural_report.adapter_id,
                "task": validity_report.task or structural_report.task,
                "checks": merged_checks,
                "capabilities": validity_report.capabilities
                or structural_report.capabilities,
                "timing_profile": validity_report.timing_profile
                or structural_report.timing_profile,
                "measurements": merged_measurements,
                "qualification_schema_version": max(
                    validity_report.qualification_schema_version,
                    structural_report.qualification_schema_version,
                ),
                "identity": validity_report.identity or structural_report.identity,
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report_json(merged), indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        return merged


class ExploreGate(Gate):
    def __init__(
        self,
        *,
        explore_summary: str | None = None,
        require_findings: bool = False,
    ) -> None:
        self.explore_summary = explore_summary
        self.require_findings = require_findings

    def evaluate(self, workspace: Path) -> GateResult:
        pkg_dir = find_workspace_package(workspace)
        notes = [
            p
            for p in discover_workspace_notes(workspace)
            if p.read_text(encoding="utf-8", errors="ignore").strip()
        ]
        has_summary = bool(self.explore_summary and self.explore_summary.strip())
        if self.require_findings and not notes and not has_summary:
            return GateResult(
                ok=False,
                detail="explore produced neither notes/*.md nor an explore_summary",
                route_to="explore",
            )
        parts: list[str] = ["explore complete"]
        if pkg_dir is not None:
            parts.append(f"package={pkg_dir.name}")
        if notes:
            rel_notes = ", ".join(str(p.relative_to(workspace)) for p in notes[:3])
            parts.append(f"notes={rel_notes}")
        return GateResult(ok=True, detail="; ".join(parts))


class BuildGate(Gate):
    def __init__(
        self,
        *,
        check_bridge: bool = True,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        self.check_bridge = check_bridge
        self.on_progress = on_progress

    def evaluate(self, workspace: Path) -> GateResult:
        from vidyagym.package.manifest import load_manifest

        pkg_dir = find_workspace_package(workspace)
        if pkg_dir is None:
            return GateResult(
                ok=False,
                detail="no package directory with vidyagym.yaml found in workspace",
                route_to="build",
            )
        try:
            manifest = load_manifest(pkg_dir)
        except Exception as exc:
            return GateResult(
                ok=False,
                detail=f"invalid vidyagym.yaml: {exc}",
                route_to="build",
            )
        tests_dir = pkg_dir / "tests"
        if tests_dir.is_dir():
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-m", "not live"],
                cwd=str(pkg_dir),
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-10:]
                return GateResult(
                    ok=False,
                    detail="offline package tests failed:\n" + "\n".join(tail),
                    route_to="build",
                )
        if self.check_bridge and manifest.launch:
            from vidyagym.runtime.host import host
            from vidyagym.runtime.host.doctor import stop_instances

            stop_instances(host(), manifest.id, all_=True)
            # Ensure any edited bridge/config artifacts are deployed before live check.
            subprocess.run(
                [sys.executable, "-m", "vidyagym.cli", "install", str(manifest.root), "--json"],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=120.0,
            )
            cmd = [sys.executable, "-m", "vidyagym.cli", "bridge", "check", manifest.id]
            timeout_s = (
                float(manifest.ready_timeout_s)
                + float(manifest.reset_timeout_s) * 2.0
                + 60.0
            )
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(workspace),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return GateResult(
                    ok=False,
                    detail=(
                        f"live `vidyagym bridge check {manifest.id}` timed out after "
                        f"{timeout_s:.0f}s (check ready_timeout_s/reset_timeout_s and bridge startup)"
                    ),
                    route_to="build",
                )
            finally:
                stop_instances(host(), manifest.id, all_=True)
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            if self.on_progress is not None and combined:
                for line in combined.splitlines()[-15:]:
                    if line.strip():
                        self.on_progress(f"[bridge check] {line}")
            if proc.returncode != 0:
                tail = combined.splitlines()[-20:]
                return GateResult(
                    ok=False,
                    detail=(
                        f"live `vidyagym bridge check {manifest.id}` failed (exit {proc.returncode}):\n"
                        + "\n".join(tail)
                    ),
                    route_to="build",
                )
            return GateResult(
                ok=True,
                detail=(
                    f"package {manifest.id} ({', '.join(manifest.tasks)}) valid, "
                    "offline tests pass, and bridge check OK"
                ),
            )
        return GateResult(
            ok=True,
            detail=f"package {manifest.id} ({', '.join(manifest.tasks)}) valid and offline tests pass",
        )


_BRIDGE_SOURCE_EXTS = {
    ".py", ".js", ".ts", ".cs", ".java", ".kt", ".lua", ".cpp", ".cc", ".c", ".h", ".hpp", ".rs", ".go"
}


def check_bridge_task_wiring(package_dir: Path) -> list[str]:
    """Static check that task reset_options() keys are actually wired into bridge/.

    Catches two common autonomous-builder defects in <10ms before booting the game:
      1. Keys returned by ``task.reset_options()`` that never appear anywhere in ``bridge/``.
      2. Local variables assigned inside Python bridge ``reset()`` (e.g. ``team = o.get("bot_team")``)
         that are never read anywhere in ``reset()``.
    """
    import ast

    issues: list[str] = []
    bridge_dir = package_dir / "bridge"
    if not bridge_dir.is_dir():
        return issues

    bridge_files = [
        p for p in sorted(bridge_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in _BRIDGE_SOURCE_EXTS
    ]
    if not bridge_files:
        return issues

    bridge_corpus = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in bridge_files
    )

    # 1. Check that literal keys returned by task reset_options() appear in bridge/ source.
    src_dir = package_dir / "src"
    if src_dir.is_dir():
        for py_file in sorted(src_dir.rglob("*.py")):
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            except (OSError, SyntaxError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == "reset_options":
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                            for key_node in sub.value.keys:
                                if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                                    key = key_node.value
                                    if key and key not in bridge_corpus:
                                        rel = py_file.relative_to(package_dir)
                                        issues.append(
                                            f"{rel}:{key_node.lineno}: reset_options() key {key!r} "
                                            f"is never referenced in bridge/"
                                        )

    # 2. Check for assigned-but-never-used local variables in Python bridge reset() methods.
    for py_file in bridge_files:
        if py_file.suffix.lower() != ".py":
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "reset":
                assigned: dict[str, int] = {}
                loaded: set[str] = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign):
                        for target in sub.targets:
                            if isinstance(target, ast.Name) and not target.id.startswith("_"):
                                assigned.setdefault(target.id, target.lineno)
                    elif isinstance(sub, ast.AnnAssign):
                        if isinstance(sub.target, ast.Name) and not sub.target.id.startswith("_"):
                            assigned.setdefault(sub.target.id, sub.target.lineno)
                    elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)
                rel = py_file.relative_to(package_dir)
                for var, lineno in sorted(assigned.items(), key=lambda kv: kv[1]):
                    if var not in loaded:
                        issues.append(
                            f"{rel}:{lineno}: variable {var!r} is assigned in reset() "
                            f"but never used (dead option or unwired logic)"
                        )

    return issues


class VerifyGate(Gate):
    """Multi-task aware qualification gate powered by `QualificationFreshness` & `StructuralCache`."""

    def __init__(
        self,
        *,
        require_solvable: bool = False,
        episodes: int = 5,
        validity: bool = True,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        self.require_solvable = require_solvable
        self.episodes = episodes
        self.validity = validity
        self.on_progress = on_progress

    def _select_tasks(self, pkg: Package, freshness: QualificationFreshness) -> list[str]:
        all_tasks = list(pkg.manifest.tasks)
        if not self.validity or len(all_tasks) <= 1:
            return all_tasks
        stale = freshness.stale_or_missing_tasks()
        return stale if stale else all_tasks

    def evaluate(self, workspace: Path) -> GateResult:
        from vidyagym.gym.qualification.runner import load_report
        from vidyagym.package.manifest import qualification_path
        from vidyagym.runtime.host import host
        from vidyagym.runtime.host.doctor import stop_instances

        pkg = WorkspaceInspector().find_package(workspace)
        if pkg is None:
            return GateResult(
                ok=False,
                detail="no package directory found for verification",
                route_to="build",
            )
        manifest = pkg.manifest
        wiring_issues = check_bridge_task_wiring(manifest.root)
        if wiring_issues:
            diag = "Static bridge/task wiring check failed:\n" + "\n".join(
                f"- {item}" for item in wiring_issues
            )
            return GateResult(
                ok=False,
                detail=f"static bridge/task wiring failed ({len(wiring_issues)} issue(s))",
                route_to="build",
                failed_checks=("bridge_wiring",),
                diagnosis=diag,
            )
        freshness = QualificationFreshness(pkg)
        tasks = self._select_tasks(pkg, freshness)
        verified_summaries: list[str] = []

        for task_name in tasks:
            environment = f"{manifest.id}/{task_name}"
            stop_instances(host(), manifest.id, all_=True)
            cache = StructuralCache(workspace, manifest.id, task_name)
            output = manifest.root / qualification_path(task_name)
            reused_structural: Any | None = None
            if not self.validity:
                output = cache.path
            else:
                reused_structural = cache.load_reusable(pkg, freshness)
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists():
                output.unlink()

            cmd = [
                sys.executable,
                "-m",
                "vidyagym.cli",
                "qualify",
                environment,
                "--output",
                str(output),
                "--episodes",
                str(self.episodes),
            ]
            if not self.validity:
                cmd.append("--no-validity")
            else:
                if self.require_solvable:
                    cmd.append("--require-solvable")
                if reused_structural is not None:
                    delta_checks = ",".join((*VALIDITY_CHECK_NAMES, "game_untouched"))
                    cmd += ["--only", delta_checks]
                    if self.on_progress is not None:
                        self.on_progress(
                            f"[verify] {environment}: package fingerprints unchanged since structural pass; "
                            f"running validity-only delta ({delta_checks})"
                        )

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(workspace),
                    capture_output=True,
                    text=True,
                )
                if self.on_progress is not None:
                    for line in (proc.stderr + "\n" + proc.stdout).splitlines():
                        if line.strip():
                            self.on_progress(line)
            finally:
                stop_instances(host(), manifest.id, all_=True)

            if not output.is_file():
                tail = (proc.stderr + "\n" + proc.stdout).strip().splitlines()[-15:]
                return GateResult(
                    ok=False,
                    detail=f"qualification crashed on {environment} (exit {proc.returncode})",
                    route_to="build",
                    diagnosis="\n".join(tail) or f"exit {proc.returncode}",
                    target_env=environment,
                )
            report = load_report(output)
            if reused_structural is not None:
                report = StructuralCache.merge_with_validity(
                    reused_structural, report, output
                )
            elif self.validity and not report.passed:
                cache.save_from_failed_full(report)

            if not report.passed:
                route_to, diagnosis = classify_qualification_failures(report)
                failed_names = tuple(c.name for c in report.failed())
                return GateResult(
                    ok=False,
                    detail=f"{environment} failed checks: {', '.join(failed_names)}",
                    route_to=route_to,
                    failed_checks=failed_names,
                    diagnosis=diagnosis,
                    target_env=environment,
                )
            label = "STRUCTURAL QUALIFIED" if not self.validity else "QUALIFIED"
            verified_summaries.append(f"{environment} {label} ({len(report.checks)} checks)")

        return GateResult(ok=True, detail="; ".join(verified_summaries))


class PackageGate(Gate):
    def evaluate(self, workspace: Path) -> GateResult:
        pkg_dir = find_workspace_package(workspace)
        if pkg_dir is None:
            return GateResult(ok=False, detail="no package directory found to package")
        docs_proc = subprocess.run(
            [sys.executable, "-m", "vidyagym.cli", "docs", str(pkg_dir)],
            cwd=str(workspace),
            capture_output=True,
            text=True,
        )
        if docs_proc.returncode != 0:
            tail = (docs_proc.stderr + "\n" + docs_proc.stdout).strip().splitlines()[-10:]
            return GateResult(
                ok=False, detail="vidyagym docs failed:\n" + "\n".join(tail)
            )
        chk_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "vidyagym.cli",
                "package",
                "check",
                str(pkg_dir),
                "--json",
            ],
            cwd=str(workspace),
            capture_output=True,
            text=True,
        )
        if chk_proc.returncode == 0:
            return GateResult(ok=True, detail=f"{pkg_dir.name}: package check OK")
        tail = (chk_proc.stdout + "\n" + chk_proc.stderr).strip().splitlines()[-15:]
        return GateResult(
            ok=False,
            detail="package check failed:\n" + "\n".join(tail),
        )


# Backwards-compatible functional entry points ---------------------------------


def gate_explore(
    workspace: Path,
    *,
    explore_summary: str | None = None,
    require_findings: bool = False,
) -> GateResult:
    return ExploreGate(
        explore_summary=explore_summary, require_findings=require_findings
    ).evaluate(workspace)


def gate_build(
    workspace: Path,
    *,
    check_bridge: bool = True,
    on_progress: Callable[[str], None] | None = None,
) -> GateResult:
    return BuildGate(check_bridge=check_bridge, on_progress=on_progress).evaluate(workspace)


def gate_verify(
    workspace: Path,
    *,
    require_solvable: bool = False,
    episodes: int = 5,
    validity: bool = True,
    on_progress: Callable[[str], None] | None = None,
) -> GateResult:
    return VerifyGate(
        require_solvable=require_solvable,
        episodes=episodes,
        validity=validity,
        on_progress=on_progress,
    ).evaluate(workspace)


def gate_package(workspace: Path) -> GateResult:
    return PackageGate().evaluate(workspace)


__all__ = [
    "BuildGate",
    "ExploreGate",
    "Gate",
    "GateResult",
    "PackageGate",
    "StructuralCache",
    "VALIDITY_CHECK_NAMES",
    "VerifyGate",
    "classify_qualification_failures",
    "gate_build",
    "gate_explore",
    "gate_package",
    "gate_verify",
    "has_verified_winning_run",
]
