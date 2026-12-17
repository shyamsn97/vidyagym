"""Run, session, qualification, trace, and timing commands."""

from __future__ import annotations

import json
import os
import traceback
from pathlib import Path
from typing import Annotated, Any

import typer

from vidyagym.cli.common import JsonFlag, OptionList, emit, emit_lines, parse_options, print_report, run_guarded

session_app = typer.Typer(help="Play an environment one command at a time.", no_args_is_help=True)
trace_app = typer.Typer(help="Record, render, and verify rollout traces.", no_args_is_help=True)


def run_environment(
    environment: str, episodes: int = 1, max_steps: int = 100,
    speed: float | None = None, option: OptionList = None,
) -> None:
    """Run random actions as a smoke test."""
    from vidyagym.gym.api import run_episodes

    lines = list(run_episodes(
        environment, episodes=episodes, max_steps=max_steps,
        speed=speed, options=parse_options(option),
    ))
    emit_lines(lines)


def forensics(
    environment: str,
    out: Annotated[Path, typer.Option(
        "--out", envvar="VIDYAGYM_DEV_DIR", help="Development directory for this task and profile.",
    )] = Path("forensics"),
    policy: Annotated[str, typer.Option(help="teacher, noop, random or path.py:make_teacher.")] = "teacher",
    max_steps: Annotated[int | None, typer.Option(min=1, help="Default: task horizon, or 240 if unbounded.")] = None,
    speed: Annotated[float | None, typer.Option(help="Default: matching performance.json recommendation, otherwise 1x.")] = None,
    seed: int = 501,
    attach: bool = True,
    sweep_speedup: bool = False,
    option: OptionList = None,
    as_json: JsonFlag = False,
) -> None:
    """Record a development policy trial, keeping first/best/final clips and trials.jsonl."""
    from vidyagym.gym.qualification.forensics import development_output, record_teacher_artifacts

    options = parse_options(option)
    run_guarded(development_output, out, policy, errors=(ValueError,))
    performance = out / "performance.json"
    if (policy == "teacher" and os.getenv("VIDYAGYM_DEV_DIR") and attach
            and speed is None and not performance.exists()):
        # A build may reach its first teacher before preflight. Keep this diagnostic
        # independent of controls, and still collect a 1x trial when the probe fails.
        from vidyagym.gym.qualification.runner import run_qualification

        typer.echo("Benchmarking the attached host before the first development trial…", err=True)
        try:
            report = run_qualification(
                environment, options={**options, "attach": True}, only=["timescale"],
                validity=False, require_timescale=True, output=performance,
            )
            if not report.passed:
                typer.echo(f"Speed probe failed; using 1x. See {performance}", err=True)
        except Exception as exc:
            typer.echo(f"Speed probe unavailable; using 1x: {exc}", err=True)
            speed = 1.0
    result = run_guarded(
        record_teacher_artifacts,
        environment,
        out,
        policy=policy,
        max_steps=max_steps,
        speed=speed,
        seed=seed,
        attach=attach,
        sweep_speedup=sweep_speedup,
        options=options,
        errors=(RuntimeError, ValueError, FileNotFoundError),
    )
    trial = result["trial"]
    out = Path(result["out_dir"])
    lines = [
        f"environment: {environment}  policy: {policy}",
        f"seed: {seed}  requested: {trial['speed']:g}x  result: {trial['reason']}  "
        f"progress: {trial['progress']:.3g}  retained: {', '.join(trial['retained_at_run'])}",
        f"steps: {result['steps']}  totals: {result['forensics']['returns']}  partial: {result['partial']}",
        f"reward terms: {trial['reward_term_totals']}  first positive step: {trial['first_positive_step']}",
        "p50 ms: " + ", ".join(f"{k} {v['p50']:.2f}" for k, v in trial["cost_ms"].items()),
        f"trials: {out / 'trials.jsonl'}",
        *(f"  {k}: {out / v}" for k, v in result["paths"].items()),
    ]
    if trial["game_hours_per_wall_hour"] is not None:
        lines.append(f"simulated seconds / wall second: {trial['game_hours_per_wall_hour']:.2f}")
    emit(result, lines, as_json)


def save_frames(
    environment: str,
    out: Annotated[Path, typer.Option(help="Directory for PNG files.")] = Path("frames"),
    steps: int = 20, every: int = 5, seed: int = 0, scale: int = 4, option: OptionList = None,
) -> None:
    """Save reset and random-step observation frames."""
    from vidyagym.gym.api import save_episode_frames

    emit_lines(str(p) for p in save_episode_frames(
        environment, out, steps=steps, every=every, seed=seed, scale=scale, options=parse_options(option)
    ))


def _session_call(command: dict[str, Any], as_json: bool = False) -> dict[str, Any]:
    from vidyagym.gym.session import SessionError, format_reply, request

    reply = run_guarded(request, command, errors=(SessionError,))
    emit(reply, format_reply(reply), as_json)
    return reply


@session_app.command("start")
def session_start(
    environment: str, seed: int = 0, record: Path | None = None,
    wait: float = 900, option: OptionList = None, as_json: JsonFlag = False,
) -> None:
    """Start and reset an environment in a background process."""
    from vidyagym.gym.session import SessionError, open_session

    record_path = run_guarded(
        open_session, environment, seed=seed, record=record, wait=wait,
        options=parse_options(option), errors=(SessionError,),
    )
    if not as_json:
        typer.echo(f"session open: {environment} seed={seed}; recording to {record_path}")
    _session_call({"cmd": "observe"}, as_json)


@session_app.command("step")
def session_step(action: str, repeat: int = 1, as_json: JsonFlag = False) -> None:
    """Apply an action to the open session."""
    _session_call({"cmd": "step", "action": json.loads(action), "repeat": repeat}, as_json)


@session_app.command("reset")
def session_reset(seed: int | None = None, option: OptionList = None, as_json: JsonFlag = False) -> None:
    """Save this attempt and start another."""
    if not as_json:
        typer.echo("new attempt")
    reply = _session_call({"cmd": "reset", "seed": seed, "options": parse_options(option)}, as_json)
    if not as_json:
        notes = [*(["saved: " + reply["saved"]] if reply.get("saved") else []), *(["reloaded the package code and options"] if reply.get("rebuilt") else [])]
        emit_lines(notes)


@session_app.command("end")
def session_end() -> None:
    """Save and close the session."""
    typer.echo(_session_call({"cmd": "end"})["record"])


@session_app.command("status")
def session_status(as_json: JsonFlag = False) -> None:
    """Inspect the last observation without stepping. --json includes privileged debug context if supplied."""
    _session_call({"cmd": "observe", "debug": as_json}, as_json)


def _write_json_atomic(path: Path, data: Any) -> None:
    from vidyagym.cli.common import dump

    target = path.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(dump(data) + "\n", encoding="utf-8")
    tmp.replace(target)


def verify_package(
    directory: Annotated[Path, typer.Argument(help="Package directory (e.g. ./vidyagym-cs2).")] = Path("."),
    task: Annotated[str | None, typer.Option("--task", help="Verify only one task id.")] = None,
    install: Annotated[bool, typer.Option("--install/--no-install", help="Run `vidyagym install` first.")] = True,
    clean_build: Annotated[bool, typer.Option("--clean-build/--no-clean-build", help="Wipe build outputs & isolate HOME/XDG_CACHE_HOME during install so cold builds are proven.")] = True,
    forensics: Annotated[bool, typer.Option("--forensics/--no-forensics", help="Record the scored teacher episode.")] = True,
    require_media: Annotated[bool, typer.Option("--require-media", help="Fail if scored teacher video or visual evidence is incomplete.")] = False,
    require_solvable: Annotated[bool, typer.Option("--require-solvable", help="Require verified solvability.")] = False,
    require_timescale: Annotated[bool, typer.Option("--require-timescale", help="Require verified timescale speedup (>= 2x) with teacher solvability.")] = False,
    output: Annotated[Path | None, typer.Option("--output", "-O", help="Atomically write the JSON verification report to this path.")] = None,
    option: OptionList = None,
    as_json: JsonFlag = False,
) -> None:
    """Single-boot verification: cold install -> qualify + forensics -> package check."""
    from vidyagym.run import verify as run_verify

    if require_media and not forensics:
        raise typer.BadParameter("--require-media cannot be combined with --no-forensics")
    try:
        result = run_verify(
            directory,
            task=task,
            install_pkg=install,
            clean_build=clean_build,
            forensics=forensics,
            require_media=require_media,
            require_solvable=require_solvable,
            require_timescale=require_timescale,
            options=parse_options(option),
            on_progress=lambda line: typer.echo(line, err=True),
        )
    except Exception as exc:
        tb = traceback.format_exc()
        result = {
            "ok": False,
            "package": str(directory.expanduser().resolve()),
            "error": str(exc),
            "error_type": type(exc).__name__,
            "traceback": tb,
        }
        typer.echo(f"[verify] ERROR ({type(exc).__name__}): {exc}", err=True)
        typer.echo(tb, err=True)
        if output is not None:
            _write_json_atomic(output, result)
        if as_json:
            emit(result, [], True)
        raise typer.Exit(1) from exc

    if output is not None:
        _write_json_atomic(output, result)
    lines = [f"package: {result['id']} ({result['package']})"]
    for tid, q in (result.get("qualification") or {}).items():
        lines.append(f"  qualify {tid}: {'PASSED' if q.get('ok') else 'FAILED'}")
        lines.append(f"    profile: {json.dumps(q['profile'])}")
        for ep in q["teacher_attempts"]:
            lines.append(
                f"    teacher {ep['attempt']}: seed={ep['seed']} steps={ep['steps']} "
                f"return={ep['return']:.4g} success={ep['success']} complete={ep['complete']}"
            )
        meas = q.get("measurements") or {}
        if meas.get("parity_max_speed") or meas.get("max_verified_speed"):
            parts = []
            if meas.get("parity_max_speed"):
                setting = meas["parity_max_speed"]
                parts.append(f"parity setting={setting:g}x")
                probe = next(
                    (r for r in meas.get("parity_ladder", []) if r.get("speed") == setting),
                    meas.get("parity_baseline", {}) if setting == 1 else {},
                )
                rate = probe.get("sim_per_wall")
                parts.append(f"measured {rate:.3g} game s/wall s" if rate is not None else "measured n/a")
                if probe.get("baseline_gain") is not None:
                    parts.append(f"{probe['baseline_gain']:.3g}x vs measured 1x")
                if probe.get("actions_match") is False:
                    parts.append("workload mismatch")
            if meas.get("max_verified_speed"):
                parts.append(
                    f"max_verified={meas['max_verified_speed']:g}x "
                    f"(effective {meas.get('timescale_effective_speedup', 1.0):.2f}x)"
                )
            if meas.get("game_hours_per_wall_hour"):
                parts.append(f"{meas['game_hours_per_wall_hour']:.2f} game-h/wall-h")
            lines.append("    timescale: " + ", ".join(parts))
            if (
                meas.get("timescale_effective_speedup") is not None
                and float(meas["timescale_effective_speedup"]) < 4.0
                and meas.get("observe_p99_ms") is not None
                and float(meas["observe_p99_ms"]) > 15.0
            ):
                lines.append(
                    f"    hint: observe_p99_ms={meas['observe_p99_ms']:.1f}ms is limiting speedup; "
                    "rebuild vidyagym-capture (MIT-SHM / WSI /dev/shm) or lower window resolution"
                )
        if media := q.get("recording"):
            lines.append(f"    recording: attempt {media['attempt']} steps {media.get('step_range')} "
                         f"{media.get('paths', {})}")
        for chk in q.get("checks") or []:
            if chk.get("status") in ("failed", "warned"):
                lines.append(f"    {chk['status'].upper()} {chk.get('name')}: {chk.get('detail', '')}")
    pkg_chk = result.get("package_check") or {}
    lines.append(f"  package check: {'OK' if pkg_chk.get('ok') else 'NOT OK'}")
    for chk in pkg_chk.get("checks") or []:
        if chk.get("status") == "failed":
            lines.append(f"    FAIL {chk.get('name')}: {chk.get('detail', '')}")
    lines.append("VERIFIED" if result.get("ok") else "FAILED")
    emit(result, lines, as_json)
    raise typer.Exit(0 if result.get("ok") else 1)


def qualify(
    environment: Annotated[str | None, typer.Argument(help="adapter/task id.")] = None,
    show: Path | None = None, fault: str | None = None, output: Path | None = None,
    steps: int = 10, episodes: int = 5, runs: Path | None = None,
    validity: Annotated[bool, typer.Option("--validity/--no-validity")] = True,
    require_solvable: Annotated[
        bool,
        typer.Option(
            "--require-solvable",
            help="Fail qualification if `agent_runs` has no verified winning run out-earning random play.",
        ),
    ] = False,
    require_timescale: Annotated[
        bool,
        typer.Option(
            "--require-timescale",
            help="Require verified timescale speedup (>= 2x) with teacher solvability.",
        ),
    ] = False,
    only: Annotated[
        str | None,
        typer.Option("--only", help="Comma-separated check names to run (for fast iteration)."),
    ] = None,
    option: OptionList = None, as_json: JsonFlag = False,
) -> None:
    """Run staged protocol, Gymnasium, timing, and validity checks."""
    from vidyagym.gym.qualification.runner import load_report
    from vidyagym.run import qualify as run_qualify

    if show is not None:
        print_report(load_report(show), as_json, ("QUALIFIED", "FAILED"))
        return
    if environment is None:
        raise typer.BadParameter("pass an adapter/task id, or --show REPORT")
    selected = [name.strip() for name in only.split(",") if name.strip()] if only else None
    try:
        report = run_qualify(
            environment,
            fault=fault,
            output=output,
            steps=steps,
            episodes=episodes,
            runs=runs,
            validity=validity,
            require_solvable=require_solvable,
            require_timescale=require_timescale,
            options=parse_options(option),
            on_progress=lambda line: typer.echo(line, err=True),
            only=selected,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    print_report(report, as_json, ("QUALIFIED", "FAILED"))


def play(
    environment: str, policy: str | None = None, plan: Path | None = None,
    seed: int = 0, episodes: int = 1, max_steps: int | None = None,
    speed: float | None = None,
    record: Path | None = None, option: OptionList = None,
) -> None:
    """Play with a policy or fixed action plan and record attempts."""
    from vidyagym.gym.session import SessionError, play_environment

    try:
        paths = play_environment(
            environment, policy=policy, plan=plan, seed=seed, episodes=episodes,
            max_steps=max_steps, speed=speed, record=record,
            options=parse_options(option), echo=typer.echo,
        )
    except (ValueError, RuntimeError, SessionError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    emit_lines(paths)


def record(
    environment: str, out: Annotated[Path, typer.Option(help="JSONL trace file.")],
    steps: int = 50, episodes: int = 1, seed: int = 0,
    frames: bool = False, pixels: bool = False, option: OptionList = None,
) -> None:
    """Record random-action episodes as a timed trace."""
    from vidyagym.gym.traces.format import frames_path
    from vidyagym.gym.traces.io import record as record_trace

    path = record_trace(
        environment, out, steps=steps, seed=seed, episodes=episodes,
        frames=frames, pixels=pixels, **parse_options(option),
    )
    typer.echo(path)
    if pixels:
        typer.echo(frames_path(path))


@trace_app.command("show")
def trace_show(
    traces: list[Path], errors: bool = False, step: str | None = None,
    stats: bool = False, by: str = "action",
) -> None:
    """Summarize traces and session recordings."""
    from vidyagym.gym.traces.render import format_trace_show

    try:
        lines = format_trace_show(traces, errors=errors, step=step, stats_flag=stats, by=by)
    except (ValueError, IndexError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    emit_lines(lines)


@trace_app.command("render")
def trace_render(
    trace: Path, out: Annotated[Path, typer.Option()], episode: int | None = None,
    every: int = 1, limit: int | None = None, fps: float | None = None,
    scale: int | None = None, columns: int | None = None,
) -> None:
    """Render a recording's frames as an image or video."""
    from vidyagym.gym.traces.render import RenderError, render

    path, labels = run_guarded(
        render, trace, out, episode=episode, every=every, limit=limit,
        fps=fps, scale=scale, columns=columns, errors=(RenderError,),
    )
    typer.echo(path.resolve())
    typer.echo(f"{len(labels)} frames: {' '.join(labels)}")


@trace_app.command("verify")
def trace_verify(traces: list[Path], frames: bool = False, as_json: JsonFlag = False) -> None:
    """Verify saved rollouts offline."""
    from vidyagym.checks import report_json
    from vidyagym.gym.traces.verify import format_verify_reports, verify_trace

    reports = [verify_trace(path, frames=frames) for path in traces]
    emit([report_json(r) for r in reports], format_verify_reports(reports), as_json)
    raise typer.Exit(0 if all(r.passed for r in reports) else 1)
