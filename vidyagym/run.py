"""Top-level Python interface for VidyaGym's three core operations:

    import vidyagym

    # 1. Verify an environment package (structural + timing + validity + solvability)
    report = vidyagym.qualify("cs2/dust2_5v5")

    # 2. Play a policy and record verified runs into evidence/runs/
    paths = vidyagym.play("cs2/dust2_5v5", policy="policies/baseline.py:make_policy")

    # 3. Run as a standard Gymnasium environment
    env = vidyagym.make("cs2/dust2_5v5")
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vidyagym.gym.api import make


def qualify(
    environment: str,
    *,
    output: str | os.PathLike[str] | None = None,
    steps: int = 10,
    episodes: int = 5,
    runs: str | os.PathLike[str] | None = None,
    validity: bool = True,
    require_solvable: bool = False,
    require_timescale: bool = False,
    only: Sequence[str] | None = None,
    fault: str | None = None,
    options: Mapping[str, Any] | None = None,
    on_progress: Callable[[str], None] | None = None,
    forensics_out: str | os.PathLike[str] | None = None,
    require_media: bool = False,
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
    forensics_path = Path(forensics_out) if forensics_out is not None else None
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
        require_timescale=require_timescale,
        options=parsed_options,
        on_progress=on_progress,
        identity=identity,
        only=list(only) if only else None,
        forensics_out=forensics_path,
        require_media=require_media,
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


def verify(
    directory: str | os.PathLike[str] = ".",
    *,
    task: str | None = None,
    install_pkg: bool = True,
    clean_build: bool = True,
    forensics: bool = True,
    require_media: bool = False,
    require_solvable: bool = False,
    require_timescale: bool = False,
    options: Mapping[str, Any] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Single-boot verification gate: cold install -> qualify + forensics -> package check."""
    from vidyagym.checks import report_json
    from vidyagym.package.check import check_package
    from vidyagym.package.install import install as do_install
    from vidyagym.package.manifest import load_manifest

    if require_media and not forensics:
        raise ValueError("require_media requires forensics")
    root = Path(directory).expanduser().resolve()
    manifest = load_manifest(root)
    install_result: dict[str, Any] | None = None
    if install_pkg:
        if on_progress is not None:
            mode = "cold clean-cache build" if clean_build else "warm install"
            on_progress(f"[verify] installing {manifest.id} from {root} ({mode})")
        install_result = do_install(root, clean_build=clean_build)

    tasks = [task] if task else sorted(manifest.tasks)
    merged_options: dict[str, Any] = dict(manifest.verify_options or {})
    for key, val in (options or {}).items():
        if isinstance(val, Mapping) and isinstance(merged_options.get(key), Mapping):
            merged_options[key] = {**merged_options[key], **val}
        else:
            merged_options[key] = val
    qual_reports: dict[str, Any] = {}
    all_qual_passed = True
    for task_id in tasks:
        env_id = f"{manifest.id}/{task_id}"
        qual_out = root / "evidence" / "qualification" / f"{task_id}.json"
        forensics_dir = (
            (
                root / "evidence" / "forensics"
                if len(manifest.tasks) == 1
                else root / "evidence" / "forensics" / task_id
            )
            if forensics
            else None
        )
        if on_progress is not None:
            on_progress(f"[verify] qualifying {env_id} (recording={forensics})")
        rep = qualify(
            env_id,
            output=qual_out,
            require_solvable=require_solvable,
            require_timescale=require_timescale,
            options=merged_options or None,
            on_progress=on_progress,
            forensics_out=forensics_dir,
            require_media=require_media,
        )
        qual_reports[task_id] = report_json(rep)
        if not rep.passed:
            all_qual_passed = False

    if on_progress is not None:
        on_progress(f"[verify] running package check on {root}")
    pkg_report = check_package(root, require_qualification=True)
    ok = bool(all_qual_passed and pkg_report.passed)
    return {
        "ok": ok,
        "package": str(root),
        "id": manifest.id,
        "tasks": tasks,
        "install": install_result,
        "qualification": qual_reports,
        "package_check": report_json(pkg_report),
    }


__all__ = ["make", "play", "qualify", "verify"]
