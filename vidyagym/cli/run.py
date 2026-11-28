"""Run, session, qualification, trace, and timing commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from vidyagym.cli.common import JsonFlag, OptionList, emit, emit_lines, parse_options, print_report, run_guarded

session_app = typer.Typer(help="Play an environment one command at a time.", no_args_is_help=True)
trace_app = typer.Typer(help="Record, render, and verify rollout traces.", no_args_is_help=True)
timing_app = typer.Typer(help="Inspect and calibrate real-time stepping.", no_args_is_help=True)


def run_environment(
    environment: str, episodes: int = 1, max_steps: int = 100, option: OptionList = None
) -> None:
    """Run random actions as a smoke test."""
    from vidyagym.gym.api import run_episodes

    emit_lines(run_episodes(environment, episodes=episodes, max_steps=max_steps, options=parse_options(option)))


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
    """Show the open session."""
    _session_call({"cmd": "observe"}, as_json)


def qualify(
    environment: Annotated[str | None, typer.Argument(help="adapter/task id.")] = None,
    show: Path | None = None, fault: str | None = None, output: Path | None = None,
    steps: int = 10, episodes: int = 5, runs: Path | None = None,
    validity: Annotated[bool, typer.Option("--validity/--no-validity")] = True,
    only: Annotated[
        str | None,
        typer.Option("--only", help="Comma-separated check names to run (for fast iteration)."),
    ] = None,
    option: OptionList = None, as_json: JsonFlag = False,
) -> None:
    """Run staged protocol, Gymnasium, timing, and validity checks."""
    import time

    from vidyagym.gym.api import split_env_id
    from vidyagym.gym.qualification.runner import load_report, run_qualification
    from vidyagym.package.bundle import EnvBundle, record_creation_step
    from vidyagym.package.fingerprints import artifact_fingerprints
    from vidyagym.package.package import PackageNotFound

    if show is not None:
        print_report(load_report(show), as_json, ("QUALIFIED", "FAILED"))
        return
    if environment is None:
        raise typer.BadParameter("pass an adapter/task id, or --show REPORT")
    selected = [name.strip() for name in only.split(",") if name.strip()] if only else None
    adapter_id, task_name = split_env_id(environment, None)
    found_bundle: EnvBundle | None = None
    try:
        found_bundle = EnvBundle.find(adapter_id)
    except PackageNotFound:
        if output is not None:
            for parent in output.expanduser().resolve().parents:
                if (parent / "vidyagym.yaml").is_file():
                    found_bundle = EnvBundle.load(parent)
                    break
    identity = found_bundle.qualification_identity() if found_bundle is not None else None
    started = time.monotonic()
    try:
        report = run_qualification(
            environment, fault=fault, output=output, steps=steps, episodes=episodes, runs=runs,
            validity=validity, options=parse_options(option),
            on_progress=lambda line: typer.echo(line, err=True),
            identity=identity, only=selected,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if found_bundle is not None:
        selected_task = task_name or report.task
        qual_rel: tuple[str, str] | None = None
        if output is not None and report.passed:
            resolved_out = output.expanduser().resolve()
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
    print_report(report, as_json, ("QUALIFIED", "FAILED"))


def play(
    environment: str, policy: str | None = None, plan: Path | None = None,
    seed: int = 0, episodes: int = 1, max_steps: int | None = None,
    record: Path | None = None, option: OptionList = None,
) -> None:
    """Play with a policy or fixed action plan and record attempts."""
    from vidyagym.gym.session import SessionError, play_environment

    try:
        paths = play_environment(
            environment, policy=policy, plan=plan, seed=seed, episodes=episodes,
            max_steps=max_steps, record=record, options=parse_options(option), echo=typer.echo,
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


@timing_app.command("show")
def timing_show(environment: str, timing: str | None = None, as_json: JsonFlag = False) -> None:
    """Show resolved timing and its sources."""
    from vidyagym.gym.calibrate import show_timing
    from vidyagym.gym.timing import TimingError, host_file

    values, sources = run_guarded(show_timing, environment, timing, errors=(TimingError,), code=2)
    emit(
        {"timing": values, "sources": sources},
        [f"sources: {' -> '.join(sources)}  (host file: {host_file()})", yaml.safe_dump(values, sort_keys=False).rstrip()],
        as_json,
    )


@timing_app.command("calibrate")
def timing_calibrate(
    environment: str, seconds: float = 3.0, write: bool = False,
    option: OptionList = None, as_json: JsonFlag = False,
) -> None:
    """Measure bridge and frame timing on this machine."""
    from vidyagym.gym.calibrate import format_calibration, run_calibration

    result, ok = run_calibration(environment, seconds=seconds, write=write, options=parse_options(option))
    emit(result, format_calibration(result), as_json)
    if not ok:
        raise typer.Exit(1)
