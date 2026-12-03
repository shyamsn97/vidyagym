"""Declarative YAML workflow loader for modular VidyaGym build pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"


@dataclass(frozen=True)
class RepairSpec:
    """Bounded LLM repair loop configuration attached to a pipeline step."""

    max_attempts: int = 0
    budget_share: float = 0.0
    timeout_share: float = 0.0


@dataclass(frozen=True)
class StepSpec:
    """Declarative specification of one step in a workflow."""

    id: str
    uses: str
    uses_llm: bool = False
    budget_share: float = 0.0
    timeout_share: float = 0.0
    when: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    repair: RepairSpec | None = None
    description: str = ""


@dataclass(frozen=True)
class WorkflowSpec:
    """Ordered sequence of pipeline steps with optional host cleanup between steps."""

    name: str
    steps: tuple[StepSpec, ...]
    description: str = ""
    cleanup_between_steps: bool = True

    def step_ids(self) -> list[str]:
        return [step.id for step in self.steps]

    def get_step(self, step_id: str) -> StepSpec | None:
        for step in self.steps:
            if step.id == step_id:
                return step
        return None


def builtin_workflows() -> list[str]:
    """Names of built-in YAML workflow presets shipped with VidyaGym."""
    if not WORKFLOWS_DIR.is_dir():
        return []
    return sorted(p.stem.replace("_", "-") for p in WORKFLOWS_DIR.glob("*.yaml"))


def _parse_repair(raw: Any) -> RepairSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"step repair must be a mapping, got {type(raw).__name__}")
    return RepairSpec(
        max_attempts=int(raw.get("max_attempts", 0)),
        budget_share=float(raw.get("budget_share", 0.0)),
        timeout_share=float(raw.get("timeout_share", 0.0)),
    )


def _parse_step(raw: Any) -> StepSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"workflow step must be a mapping, got {type(raw).__name__}")
    step_id = str(raw.get("id") or "").strip()
    uses = str(raw.get("uses") or raw.get("_target_") or "").strip()
    if not step_id:
        raise ValueError("workflow step is missing required 'id'")
    if not uses:
        raise ValueError(f"workflow step {step_id!r} is missing required 'uses' (or '_target_')")
    budget_share = float(raw.get("budget_share", 0.0))
    timeout_share = float(raw.get("timeout_share", 0.0))
    repair = _parse_repair(raw.get("repair"))
    if "uses_llm" in raw:
        uses_llm = bool(raw["uses_llm"])
    else:
        uses_llm = budget_share > 0.0
    config = raw.get("config") or {}
    if not isinstance(config, dict):
        raise ValueError(f"workflow step {step_id!r} config must be a mapping")
    when = raw.get("when")
    return StepSpec(
        id=step_id,
        uses=uses,
        uses_llm=uses_llm,
        budget_share=budget_share,
        timeout_share=timeout_share,
        when=str(when).strip() if when is not None else None,
        config=dict(config),
        repair=repair,
        description=str(raw.get("description") or ""),
    )


def _resolve_workflow_path(
    ref: str | Path | None,
    *,
    workspace: Path | None = None,
    relative_to: Path | None = None,
) -> Path:
    if ref is None:
        if workspace is not None:
            ws_workflow = workspace / ".vidyagym" / "workflow.yaml"
            if ws_workflow.is_file():
                return ws_workflow
        return WORKFLOWS_DIR / "default.yaml"

    if isinstance(ref, Path):
        if ref.is_file():
            return ref
        if relative_to is not None and (relative_to / ref).is_file():
            return relative_to / ref
        raise FileNotFoundError(f"workflow file not found: {ref}")

    text = ref.strip()
    if not text:
        return _resolve_workflow_path(None, workspace=workspace, relative_to=relative_to)

    # Built-in preset name (supports both hyphen and underscore forms, e.g. with-train / with_train).
    builtin = WORKFLOWS_DIR / f"{text.replace('-', '_')}.yaml"
    if builtin.is_file():
        return builtin

    candidate = Path(text).expanduser()
    if candidate.is_file():
        return candidate
    if relative_to is not None and (relative_to / candidate).is_file():
        return relative_to / candidate
    if workspace is not None and (workspace / candidate).is_file():
        return workspace / candidate
    raise FileNotFoundError(
        f"workflow {ref!r} not found (built-ins: {', '.join(builtin_workflows())})"
    )


def load_workflow(
    ref: str | Path | WorkflowSpec | None = None,
    *,
    workspace: Path | None = None,
    _seen: frozenset[Path] = frozenset(),
) -> WorkflowSpec:
    """Load a workflow from a built-in preset name, YAML path, or workspace default."""
    if isinstance(ref, WorkflowSpec):
        return ref

    path = _resolve_workflow_path(ref, workspace=workspace).resolve()
    if path in _seen:
        raise ValueError(f"cyclic workflow extends detected at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"workflow file {path} must define a YAML mapping")

    steps: list[StepSpec] = []
    cleanup = True
    description = str(data.get("description") or "")

    extends = data.get("extends")
    if extends is not None:
        base_path = _resolve_workflow_path(
            str(extends), workspace=workspace, relative_to=path.parent
        )
        base = load_workflow(base_path, workspace=workspace, _seen=_seen | {path})
        steps = list(base.steps)
        cleanup = base.cleanup_between_steps
        if not description:
            description = base.description

    if "cleanup_between_steps" in data:
        cleanup = bool(data["cleanup_between_steps"])

    if "steps" in data and data["steps"] is not None:
        raw_steps = data["steps"]
        if not isinstance(raw_steps, list):
            raise ValueError(f"workflow {path}: 'steps' must be a list")
        parsed = [_parse_step(item) for item in raw_steps]
        if extends is None:
            steps = parsed
        else:
            # Override matching step IDs in place; append new ones.
            by_id = {s.id: i for i, s in enumerate(steps)}
            for step in parsed:
                if step.id in by_id:
                    steps[by_id[step.id]] = step
                else:
                    by_id[step.id] = len(steps)
                    steps.append(step)

    if "remove_steps" in data and data["remove_steps"] is not None:
        remove_ids = {str(x) for x in data["remove_steps"]}
        steps = [s for s in steps if s.id not in remove_ids]

    if "insert_after" in data and data["insert_after"] is not None:
        inserts = data["insert_after"]
        if not isinstance(inserts, dict):
            raise ValueError(f"workflow {path}: 'insert_after' must be a mapping")
        for anchor, raw_new in inserts.items():
            if not isinstance(raw_new, list):
                raise ValueError(
                    f"workflow {path}: insert_after[{anchor!r}] must be a list of steps"
                )
            new_steps = [_parse_step(item) for item in raw_new]
            idx = next((i for i, s in enumerate(steps) if s.id == anchor), None)
            if idx is None:
                raise ValueError(
                    f"workflow {path}: insert_after anchor {anchor!r} not found in steps "
                    f"{[s.id for s in steps]}"
                )
            steps[idx + 1 : idx + 1] = new_steps

    if not steps:
        raise ValueError(f"workflow {path} has no steps")

    seen_ids: set[str] = set()
    for step in steps:
        if step.id in seen_ids:
            raise ValueError(f"workflow {path} has duplicate step id {step.id!r}")
        seen_ids.add(step.id)

    name = str(data.get("name") or path.stem)
    return WorkflowSpec(
        name=name,
        steps=tuple(steps),
        description=description,
        cleanup_between_steps=cleanup,
    )


def workflow_to_dict(spec: WorkflowSpec) -> dict[str, Any]:
    """Serialize a resolved `WorkflowSpec` into a clean YAML-friendly dictionary."""
    steps_out: list[dict[str, Any]] = []
    for step in spec.steps:
        entry: dict[str, Any] = {
            "id": step.id,
            "uses": step.uses,
            "uses_llm": step.uses_llm,
        }
        if step.when:
            entry["when"] = step.when
        if step.budget_share > 0:
            entry["budget_share"] = step.budget_share
        if step.timeout_share > 0:
            entry["timeout_share"] = step.timeout_share
        if step.description:
            entry["description"] = step.description
        if step.config:
            entry["config"] = dict(step.config)
        if step.repair and step.repair.max_attempts > 0:
            entry["repair"] = {
                "max_attempts": step.repair.max_attempts,
                "budget_share": step.repair.budget_share,
                "timeout_share": step.repair.timeout_share,
            }
        steps_out.append(entry)
    out: dict[str, Any] = {"name": spec.name}
    if spec.description:
        out["description"] = spec.description
    out["cleanup_between_steps"] = spec.cleanup_between_steps
    out["steps"] = steps_out
    return out


def dump_workflow_yaml(spec: WorkflowSpec) -> str:
    """Render a resolved `WorkflowSpec` as readable YAML with an editable header."""
    header = (
        "# VidyaGym workspace build workflow snapshot.\n"
        "# Each step resolves to a PipelineStep class via short alias (`build`, `verify_full`, `audit`, `package`)\n"
        "# or Hydra-style class target (`_target_: pkg.mod.StepClass` / `uses: pkg.mod:StepClass`).\n"
        "# Run with: vidyagym build \"<prompt>\" --dir <workspace>\n"
    )
    body = yaml.safe_dump(workflow_to_dict(spec), sort_keys=False, default_flow_style=False)
    return header + body


def materialize_workflow(
    workspace: str | Path,
    ref: str | Path | WorkflowSpec | None = None,
    *,
    force: bool = False,
) -> Path:
    """Write `<workspace>/.vidyagym/workflow.yaml` unless it already exists (or `force=True`)."""
    root = Path(workspace).expanduser().resolve()
    target = root / ".vidyagym" / "workflow.yaml"
    if target.is_file() and not force:
        return target
    # When materializing with ref=None and force=True, resolve built-in default instead of reading target itself.
    spec = load_workflow(ref or "default", workspace=None if force else root)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dump_workflow_yaml(spec), encoding="utf-8")
    return target


def evaluate_condition(
    when: str | None,
    *,
    require_solvable: bool,
    audit: bool = True,
) -> bool:
    """Evaluate a simple step `when` guard expression."""
    if when is None or not when.strip():
        return True
    expr = when.strip()
    env = {"require_solvable": require_solvable, "audit": audit}
    if expr in env:
        return bool(env[expr])
    if expr.startswith("not "):
        key = expr[4:].strip()
        if key in env:
            return not bool(env[key])
    raise ValueError(f"unsupported step condition {when!r}")


__all__ = [
    "RepairSpec",
    "StepSpec",
    "WORKFLOWS_DIR",
    "WorkflowSpec",
    "builtin_workflows",
    "dump_workflow_yaml",
    "evaluate_condition",
    "load_workflow",
    "materialize_workflow",
    "workflow_to_dict",
]
