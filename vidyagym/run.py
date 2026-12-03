"""Single top-level Python interface for VidyaGym's four core operations:

    import vidyagym

    # 1. Build or modify an environment from a plain-English goal (one gated path)
    state = vidyagym.build("Build a CS2 dust2 long peek task", workspace="./my-env")

    # 2. Verify an environment package (structural + timing + validity + solvability)
    report = vidyagym.qualify("cs2/dust2_long")

    # 3. Play a policy and record verified runs into evidence/runs/
    paths = vidyagym.play("cs2/dust2_long", policy="policies/baseline.py:make_policy")

    # 4. Run as a standard Gymnasium environment
    env = vidyagym.make("cs2/dust2_long")
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vidyagym.gym.api import make


def build(
    prompt: str = "",
    workspace: str | os.PathLike[str] = ".",
    *,
    harness: str = "claude",
    workflow: str | Path | None = None,
    resume: bool = False,
    from_stage: str | None = None,
    pause_after: str | None = None,
    max_repairs: int = 3,
    require_solvable: bool = False,
    audit: bool = True,
    max_budget_usd: float | None = None,
    timeout_s: float | None = None,
    sandbox: bool = False,
    log: Callable[[str], None] | None = None,
) -> Any:
    """Build or modify an environment in `workspace` through the single gated pipeline.

    Runs `build -> verify -> audit -> package` (auto-detecting fresh build vs modify/extend
    when a `vidyagym-<id>/` package already exists in `workspace`), with checkpoints and
    bounded same-session repair. Pass `audit=False` to skip the fresh-context visual critic.
    """
    from vidyagym.builder.harnesses import get_harness
    from vidyagym.builder.pipeline import (
        StagedBuildPipeline,
        load_workflow,
        resolve_step_alias,
    )

    root = Path(workspace).expanduser().resolve()
    selected = get_harness(harness)
    wf_spec = load_workflow(workflow, workspace=root)
    step_ids = wf_spec.step_ids()
    resolved_from = resolve_step_alias(from_stage, wf_spec)
    resolved_pause = resolve_step_alias(pause_after, wf_spec)
    for name, value in (("from_stage", resolved_from), ("pause_after", resolved_pause)):
        if value is not None and value not in step_ids:
            raise ValueError(f"{name} must be one of {', '.join(step_ids)}, got {value!r}")
    if not resume and not prompt.strip():
        raise ValueError("pass a prompt, or pass resume=True to continue a previous build")

    pipeline = StagedBuildPipeline(
        root,
        harness=selected.name,
        sandbox=sandbox,
        max_budget_usd=max_budget_usd,
        timeout_s=timeout_s,
        require_solvable=require_solvable,
        audit=audit,
        max_repairs=max_repairs,
        workflow=wf_spec,
        log=log,
    )
    return pipeline.run(
        prompt,
        from_stage=resolved_from,
        pause_after=resolved_pause,
        resume=resume,
    )


def qualify(
    environment: str,
    *,
    output: str | os.PathLike[str] | None = None,
    steps: int = 10,
    episodes: int = 5,
    runs: str | os.PathLike[str] | None = None,
    validity: bool = True,
    require_solvable: bool = False,
    only: Sequence[str] | None = None,
    fault: str | None = None,
    options: Mapping[str, Any] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> Any:
    """Run deterministic structural, timing, validity, and solvability checks on `environment`."""
    from vidyagym.gym.api import split_env_id
    from vidyagym.gym.qualification.runner import run_qualification
    from vidyagym.package.bundle import EnvBundle, record_creation_step
    from vidyagym.package.fingerprints import artifact_fingerprints
    from vidyagym.package.package import PackageNotFound

    parsed_options = dict(options or {})
    output_path = Path(output) if output is not None else None
    runs_path = Path(runs) if runs is not None else None
    adapter_id, task_name = split_env_id(environment, None)
    found_bundle: EnvBundle | None = None
    try:
        found_bundle = EnvBundle.find(adapter_id)
    except PackageNotFound:
        if output_path is not None:
            for parent in output_path.expanduser().resolve().parents:
                if (parent / "vidyagym.yaml").is_file():
                    found_bundle = EnvBundle.load(parent)
                    break
    if found_bundle is not None and parsed_options.get("attach") is not True:
        from vidyagym.runtime.host import host
        from vidyagym.runtime.host.doctor import stop_instances

        stop_instances(host(), adapter_id, all_=True)

    identity = found_bundle.qualification_identity() if found_bundle is not None else None
    started = time.monotonic()
    report = run_qualification(
        environment,
        fault=fault,
        output=output_path,
        steps=steps,
        episodes=episodes,
        runs=runs_path,
        validity=validity,
        require_solvable=require_solvable,
        options=parsed_options,
        on_progress=on_progress,
        identity=identity,
        only=list(only) if only else None,
    )
    if found_bundle is not None:
        selected_task = task_name or report.task
        qual_rel: tuple[str, str] | None = None
        if output_path is not None and report.passed:
            resolved_out = output_path.expanduser().resolve()
            rel = (
                resolved_out.relative_to(found_bundle.root).as_posix()
                if resolved_out.is_relative_to(found_bundle.root)
                else str(resolved_out)
            )
            qual_rel = (selected_task, rel)
        record_creation_step(
            found_bundle.root,
            found_bundle.id,
            "qualify",
            f"qualification {'passed' if report.passed else 'failed'} for {selected_task}",
            ok=report.passed,
            duration_s=round(time.monotonic() - started, 3),
            artifacts=artifact_fingerprints(found_bundle.manifest),
            game_fp=found_bundle.game_fingerprint,
            qualification_report=qual_rel,
        )
    return report


def play(
    environment: str,
    *,
    policy: str | None = None,
    plan: str | os.PathLike[str] | None = None,
    seed: int = 0,
    episodes: int = 1,
    max_steps: int | None = None,
    record: str | os.PathLike[str] | None = None,
    options: Mapping[str, Any] | None = None,
    echo: Callable[[str], None] | None = None,
) -> list[str]:
    """Play `environment` with a policy or action plan and record verified runs."""
    from vidyagym.gym.session import play_environment

    return play_environment(
        environment,
        policy=policy,
        plan=Path(plan) if plan is not None else None,
        seed=seed,
        episodes=episodes,
        max_steps=max_steps,
        record=Path(record) if record is not None else None,
        options=dict(options or {}),
        echo=echo,
    )


__all__ = ["build", "make", "play", "qualify"]
