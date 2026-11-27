"""VidyaGym command-line interface."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from vidyagym import make

app = typer.Typer(
    name="vidyagym",
    help="Build, install, qualify, and run learning environments for games you own.",
    no_args_is_help=True,
)
adapters_app = typer.Typer(
    help="Discover installed adapter plugins.", no_args_is_help=True
)
skills_app = typer.Typer(
    help="Inspect and install VidyaGym's agent skills.", no_args_is_help=True
)
bridge_app = typer.Typer(
    help="The bridge protocol between Python and a game mod.", no_args_is_help=True
)
host_app = typer.Typer(
    help="Launch and inspect games on the host (through `host serve` in the sandbox).",
    no_args_is_help=True,
)
package_app = typer.Typer(
    help="Check generated environment packages.", no_args_is_help=True
)
sandbox_app = typer.Typer(help="The Docker builder sandbox.", no_args_is_help=True)
games_app = typer.Typer(
    help="Find installed games and scan one (on the host in the sandbox).",
    no_args_is_help=True,
)
runtime_app = typer.Typer(
    help="What this host needs to run a game (CrossOver bottle, Windows Steam).",
    no_args_is_help=True,
)
session_app = typer.Typer(
    help="Play an environment one command at a time; runs are recorded for qualify.",
    no_args_is_help=True,
)
app.add_typer(adapters_app, name="adapters")
app.add_typer(session_app, name="session")
app.add_typer(skills_app, name="skills")
app.add_typer(bridge_app, name="bridge")
app.add_typer(host_app, name="host")
app.add_typer(package_app, name="package")
app.add_typer(sandbox_app, name="sandbox")
app.add_typer(runtime_app, name="runtime")
app.add_typer(games_app, name="games")

JsonFlag = Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")]


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, default=str)


def _print_report(report: Any, as_json: bool, verdict: tuple[str, str]) -> None:
    """Print a check report (or its JSON) with the passed/failed verdict; exit 1 on failure."""

    from vidyagym.checks import format_report, report_json

    if as_json:
        typer.echo(_dump(report_json(report)))
    else:
        for line in format_report(report):
            typer.echo(line)
        typer.echo(verdict[0] if report.passed else verdict[1])
    if not report.passed:
        raise typer.Exit(1)


def _parse_options(values: list[str] | None) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for item in values or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"expected key=value, got {item!r}")
        options[key] = yaml.safe_load(raw)
    return options


OptionList = Annotated[
    list[str] | None,
    typer.Option("--option", "-o", help="Adapter option key=value (repeatable)."),
]


# --------------------------------------------------------------------------- doctor


@app.command()
def doctor(
    adapter: Annotated[
        str | None, typer.Argument(help="Check one installed environment.")
    ] = None,
    as_json: JsonFlag = False,
) -> None:
    """Report host readiness, or check one installed environment without launching it."""

    if adapter:
        from vidyagym.package.install import doctor_package

        _print_report(doctor_package(adapter), as_json, ("OK", "NOT OK"))
        return

    from vidyagym.host import readiness

    result = readiness()
    if as_json:
        typer.echo(_dump(result))
    else:
        typer.echo(
            f"VidyaGym {result['vidyagym']} on {result['host_os']} (Python {result['python']})"
        )
        typer.echo(f"Adapters: {', '.join(result['adapters']) or '(none)'}")
        for name, info in result["launchers"].items():
            typer.echo(
                f"Launcher {name:9} {'yes' if info['available'] else 'no '}  {info['detail']}"
            )
        typer.echo(
            f"Docker            {'yes' if result['docker']['available'] else 'no '}  {result['docker']['detail']}"
        )
        if windows := result["windows_games"]:
            typer.echo(
                f"Windows games     {'yes' if windows['ready'] else 'no '}  {windows['detail']}"
            )
        typer.echo("PASS" if result["ok"] else "FAIL")
    if not result["ok"]:
        raise typer.Exit(1)


@app.command()
def schema(
    output: Annotated[
        Path | None, typer.Option(help="Write to a file instead of stdout.")
    ] = None,
) -> None:
    """Print the JSON Schema for vidyagym.yaml."""

    from vidyagym.package.manifest import json_schema

    text = _dump(json_schema()) + "\n"
    if output:
        output.write_text(text, encoding="utf-8")
    else:
        typer.echo(text, nl=False)


# --------------------------------------------------------------------------- adapters / skills


@adapters_app.command("list")
def adapters_list(as_json: JsonFlag = False) -> None:
    """List built-in and installed adapter plugins without launching games."""

    from vidyagym.registry import descriptors

    values = [d.model_dump(mode="json") for d in descriptors()]
    if as_json:
        typer.echo(_dump(values))
        return
    for d in descriptors():
        typer.echo(f"{d.id} {d.version}: {d.display_name} [{', '.join(d.tasks)}]")


@skills_app.command("list")
def skills_list() -> None:
    """List the skills shipped with this VidyaGym version."""

    from vidyagym.skill_resources import skill_names

    for name in skill_names():
        typer.echo(name)


@skills_app.command("path")
def skills_path(
    vendor: Annotated[
        bool,
        typer.Option(
            "--vendor", help="Print the curated universal-modder resource path."
        ),
    ] = False,
) -> None:
    """Print the packaged skill or vendored resource directory."""

    from vidyagym.skill_resources import skills_root, vendor_resources_root

    typer.echo(vendor_resources_root() if vendor else skills_root())


@skills_app.command("install")
def skills_install(
    project: Annotated[
        Path, typer.Option("--project", file_okay=False, resolve_path=True)
    ] = Path("."),
    force: Annotated[
        bool, typer.Option("--force", help="Update previously installed skills.")
    ] = False,
) -> None:
    """Install the skills as plain files into .agents/skills (any agent) and .claude/skills."""

    from vidyagym.skill_resources import install_skills

    try:
        installed = install_skills(project, force=force)
    except (ValueError, FileExistsError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    for path in installed:
        typer.echo(path)


# --------------------------------------------------------------------------- run / qualify / record


@app.command("run")
def run_environment(
    environment: Annotated[str, typer.Argument(help="adapter/task id.")],
    episodes: Annotated[int, typer.Option(min=1)] = 1,
    max_steps: Annotated[int, typer.Option(min=1)] = 100,
    option: OptionList = None,
) -> None:
    """Run random actions as a smoke test."""

    from vidyagym.rollout import Rollout

    env = make(environment, **_parse_options(option))
    rollout = Rollout(env)
    try:
        for seed in range(episodes):
            episode = rollout.run(seed=seed, cap=max_steps)
            typer.echo(
                f"episode={seed} steps={episode.steps} return={episode.ret:.6g} "
                f"terminated={episode.terminated} truncated={episode.truncated} "
                f"t={episode.info.get('t') or 0:.2f}s steps/s={episode.steps_per_s:.0f} "
                f"{episode.reason or ''}".rstrip()
            )
    finally:
        env.close()


@app.command("frames")
def save_frames(
    environment: Annotated[str, typer.Argument(help="adapter/task id.")],
    out: Annotated[Path, typer.Option(help="Directory for the PNG files.")] = Path(
        "frames"
    ),
    steps: Annotated[int, typer.Option(min=0, help="Random steps after reset.")] = 20,
    every: Annotated[int, typer.Option(min=1, help="Save every N-th step.")] = 5,
    seed: int = 0,
    scale: Annotated[int, typer.Option(min=1, help="Upscale factor.")] = 4,
    option: OptionList = None,
) -> None:
    """Save the observation frames (reset, then random steps) as PNGs to look at."""

    from vidyagym.rollout import Rollout
    from vidyagym.wrappers import SaveFrames

    env = SaveFrames(
        make(environment, **_parse_options(option)), out, every=every, scale=scale
    )
    try:
        Rollout(env).run(seed=seed, cap=steps)
    finally:
        env.close()
    for path in env.saved:
        typer.echo(path)


# --------------------------------------------------------------------------- session


def _session_call(command: dict[str, Any], as_json: bool = False) -> dict[str, Any]:
    from vidyagym.session import SessionError, request

    try:
        reply = request(command)
    except SessionError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    if as_json:
        typer.echo(_dump(reply))
    elif "text" in reply:
        end = (
            f"   END {reply['reason']} success={reply['success']}"
            if reply["done"]
            else ""
        )
        typer.echo(
            f"step {reply['step']}   reward {reply['reward']:+.4g}   "
            f"total {reply['total']:.4g}{end}"
        )
        typer.echo(f"text:  {reply['text']}")
        typer.echo(f"state: {json.dumps(reply['state'])}")
        typer.echo(f"frame: {reply['frame']}")
    return reply


@session_app.command("start")
def session_start(
    environment: Annotated[str, typer.Argument(help="adapter/task id.")],
    seed: int = 0,
    record: Annotated[
        Path | None,
        typer.Option(
            help="Recording path (default: evidence/runs/<id>-<task>-seed<N>.json)."
        ),
    ] = None,
    wait: Annotated[float, typer.Option(help="Seconds to wait for the game.")] = 900,
    option: OptionList = None,
    as_json: JsonFlag = False,
) -> None:
    """Make and reset the environment in a background process; prints the first observation."""

    from vidyagym.session import (
        SESSION_DIR,
        SessionError,
        next_record_path,
        runs_dir,
        start,
    )

    config = {
        "environment": environment,
        "seed": seed,
        "record": str(record or next_record_path(runs_dir(environment), environment, seed)),
        "options": _parse_options(option),
        "directory": str(SESSION_DIR),
    }
    try:
        start(config, wait=wait)
    except SessionError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(
        f"session open: {environment} seed={seed}; recording to {config['record']}"
    )
    _session_call({"cmd": "observe"}, as_json)


@session_app.command("step")
def session_step(
    action: Annotated[
        str,
        typer.Argument(
            help="Action as JSON, e.g. '{\"jump\": 1}' or 2; keys left out of a dict "
            "action take their do-nothing value."
        ),
    ],
    repeat: Annotated[int, typer.Option(min=1, help="Apply it this many steps.")] = 1,
    as_json: JsonFlag = False,
) -> None:
    """Apply an action (stops early if the episode ends) and print the observation."""

    _session_call(
        {"cmd": "step", "action": json.loads(action), "repeat": repeat}, as_json
    )


@session_app.command("reset")
def session_reset(
    seed: Annotated[
        int | None, typer.Option(help="Seed of the new attempt (default: same).")
    ] = None,
    option: OptionList = None,
    as_json: JsonFlag = False,
) -> None:
    """Save this attempt, win or lose, and start a new one in the same game.

    Picks up edited package code and any new --option without restarting the game.
    """

    if not as_json:
        typer.echo("new attempt")
    reply = _session_call(
        {"cmd": "reset", "seed": seed, "options": _parse_options(option)}, as_json
    )
    if not as_json:
        if reply.get("saved"):
            typer.echo(f"saved: {reply['saved']}")
        if reply.get("rebuilt"):
            typer.echo("reloaded the package code and options")


@session_app.command("end")
def session_end() -> None:
    """Write the recording and close the session; the game keeps running."""

    typer.echo(_session_call({"cmd": "end"})["record"])


@session_app.command("status")
def session_status(as_json: JsonFlag = False) -> None:
    """Show the open session's current observation, if any."""

    _session_call({"cmd": "observe"}, as_json)


@app.command("qualify")
def qualify(
    environment: Annotated[str | None, typer.Argument(help="adapter/task id.")] = None,
    show: Annotated[
        Path | None,
        typer.Option(help="Print a saved report (from --output) instead of qualifying."),
    ] = None,
    fault: Annotated[
        str | None, typer.Option(help="Inject a built-in dummy fault.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option(help="Write the JSON report here.")
    ] = None,
    steps: Annotated[int, typer.Option(min=1, help="Steps per reward check.")] = 10,
    episodes: Annotated[int, typer.Option(min=2, help="Random-play episodes.")] = 5,
    runs: Annotated[
        Path | None,
        typer.Option(
            help="Directory of agent runs from `vidyagym session` / `play` "
            "(default: the package's evidence/runs)."
        ),
    ] = None,
    option: OptionList = None,
    as_json: JsonFlag = False,
) -> None:
    """Staged checks: protocol, Gymnasium API, observations, rollouts, then task validity.

    Task validity: doing nothing earns nothing, random play sees a dense, varying reward without
    winning too easily, and recorded agent runs show the task can be won and that winning
    out-earns everything else.
    """

    from vidyagym.checks import report_json
    from vidyagym.qualification import ValidityConfig
    from vidyagym.qualification import qualify as qualify_adapter
    from vidyagym.schemas import QualificationReport

    if show is not None:
        saved = json.loads(show.read_text(encoding="utf-8"))
        saved.pop("ok", None)
        report = QualificationReport.model_validate(saved)
        if not as_json:
            typer.echo(f"{report.adapter_id}/{report.task} (vidyagym {report.vidyagym_version})")
        _print_report(report, as_json, ("QUALIFIED", "FAILED"))
        return
    if environment is None:
        raise typer.BadParameter("pass an adapter/task id, or --show REPORT")
    options = _parse_options(option)
    if fault:
        options["fault"] = fault
    config = ValidityConfig(episodes=episodes)
    logger = logging.getLogger("vidyagym.qualify")
    if not logger.handlers:
        progress = logging.Handler()
        progress.emit = lambda record: typer.echo(  # type: ignore[method-assign]
            f"[qualify] {record.getMessage()}", err=True
        )
        logger.addHandler(progress)
        logger.setLevel(logging.INFO)
    from vidyagym.session import runs_dir

    report = qualify_adapter(
        environment,
        options=options,
        steps=steps,
        validity=config,
        runs=runs or runs_dir(environment),
    )
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(_dump(report_json(report)) + "\n", encoding="utf-8")
    _print_report(report, as_json, ("QUALIFIED", "FAILED"))


@app.command("play")
def play(
    environment: Annotated[str, typer.Argument(help="adapter/task id.")],
    policy: Annotated[
        str | None,
        typer.Option(
            help="Choose each action with a policy: random, legal (random legal moves), jev, "
            "module:factory, or path/to/file.py:factory, where factory(env) returns "
            "act(observation)."
        ),
    ] = None,
    plan: Annotated[
        Path | None,
        typer.Option(
            help='Or a JSON list of {"action": ..., "repeat": N} segments, run in order.'
        ),
    ] = None,
    seed: int = 0,
    episodes: Annotated[
        int, typer.Option(min=1, help="Attempts with --policy, on seeds seed, seed+1, ...")
    ] = 1,
    max_steps: Annotated[
        int | None, typer.Option(min=1, help="Step cap per attempt with --policy.")
    ] = None,
    record: Annotated[
        Path | None,
        typer.Option(
            help="Recording path (default: the package's "
            "evidence/runs/<id>-<task>-seed<N>.json)."
        ),
    ] = None,
    option: OptionList = None,
) -> None:
    """Play with a policy or a fixed action plan and record every attempt for qualify.

    A policy re-records wins in seconds after a code change. Keep a package's own policy file
    outside src/, since recordings are tied to a hash of the package's Python.
    """

    import tempfile

    from vidyagym.policies import load_policy
    from vidyagym.session import Session, SessionError, load_plan, next_record_path, runs_dir

    if (policy is None) == (plan is None):
        raise typer.BadParameter("pass exactly one of --policy or --plan")
    segments = None
    if plan is not None:
        try:
            segments = load_plan(plan)
        except SessionError as exc:
            raise typer.BadParameter(str(exc)) from exc
    session = Session(
        environment,
        seed,
        str(record or next_record_path(runs_dir(environment), environment, seed)),
        _parse_options(option),
        tempfile.mkdtemp(prefix="vidyagym-play-"),
        label="play",
    )
    try:
        if segments is not None:
            paths = [session.play(segments, typer.echo)]
            typer.echo(f"success={session.episode.success} return={session.episode.ret:.4g}")
        else:
            try:
                act = load_policy(policy or "", session.env)
            except (ValueError, RuntimeError) as exc:
                raise typer.BadParameter(str(exc)) from exc
            paths = session.run_policy(
                act, episodes=episodes, max_steps=max_steps, echo=typer.echo
            )
    finally:
        session.env.close()
    for path in paths:
        typer.echo(path)


trace_app = typer.Typer(
    help="Timed, state-only rollout traces: record them and verify them offline.",
    no_args_is_help=True,
)
app.add_typer(trace_app, name="trace")


@app.command("record")
@trace_app.command("record")
def record(
    environment: Annotated[str, typer.Argument(help="adapter/task id.")],
    out: Annotated[
        Path, typer.Option(help="JSONL trace file, e.g. evidence/traces/random.jsonl.")
    ],
    steps: Annotated[int, typer.Option(min=1, help="Step cap per episode.")] = 50,
    episodes: Annotated[int, typer.Option(min=1)] = 1,
    seed: int = 0,
    frames: Annotated[
        bool, typer.Option(help="Keep each frame's hash, for `trace verify --frames`.")
    ] = False,
    pixels: Annotated[
        bool,
        typer.Option(help="Also save the frames next to the trace, for `trace render`."),
    ] = False,
    option: OptionList = None,
) -> None:
    """Record random-action episodes as a timed, state-only trace (header, resets, steps)."""

    from vidyagym.package.traces import frames_path
    from vidyagym.package.traces import record as record_trace

    path = record_trace(
        environment,
        out,
        steps=steps,
        seed=seed,
        episodes=episodes,
        frames=frames,
        pixels=pixels,
        **_parse_options(option),
    )
    typer.echo(path)
    if pixels:
        typer.echo(frames_path(path))


@trace_app.command("show")
def trace_show(
    traces: Annotated[
        list[Path], typer.Argument(help="JSONL traces or session recordings.")
    ],
    errors: Annotated[
        bool, typer.Option(help="List every failed step (adapter_error, step_timeout).")
    ] = False,
    step: Annotated[
        str | None,
        typer.Option(help="Print one line in full: EPISODE:STEP, e.g. 0:12 (0:0 is the reset)."),
    ] = None,
    stats: Annotated[
        bool, typer.Option(help="Per-value step counts and rewards, grouped by --by.")
    ] = False,
    by: Annotated[
        str,
        typer.Option(help="Dotted path to group by, e.g. action.kind or info.screen."),
    ] = "action",
) -> None:
    """Summarize traces: each one's header, then one line per episode (steps, return, end,
    errors); `--stats` pools the steps of every trace given."""

    from vidyagym.package import tracetools
    from vidyagym.package.traces import read_trace

    loaded = {path: read_trace(path) for path in traces}
    if step is not None:
        if len(loaded) != 1:
            raise typer.BadParameter("--step reads one trace")
        episode, _, number = step.partition(":")
        try:
            line = tracetools.step_line(loaded[traces[0]], int(episode), int(number or 0))
        except (ValueError, IndexError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(_dump(line))
        return
    for path, lines in loaded.items():
        if len(loaded) > 1:
            typer.echo(f"{path}:")
        for line in tracetools.summary(lines):
            typer.echo(line)
        if errors:
            found = tracetools.error_steps(lines)
            typer.echo(f"{len(found)} failed steps" + (":" if found else ""))
            for line in found:
                typer.echo(f"  {line}")
    if stats:
        pooled = [line for lines in loaded.values() for line in lines]
        for line in tracetools.stats(pooled, by):
            typer.echo(line)


@trace_app.command("render")
def trace_render(
    trace: Annotated[
        Path, typer.Argument(help="A trace recorded with --pixels, or a session recording.")
    ],
    out: Annotated[
        Path,
        typer.Option(
            help=".png: a contact sheet of sampled frames (one image to look at); "
            ".apng: an animation; .mp4/.gif: a video (needs ffmpeg)."
        ),
    ],
    episode: Annotated[int | None, typer.Option(help="Only this episode.")] = None,
    every: Annotated[int, typer.Option(min=1, help="Keep every Nth frame.")] = 1,
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Sample this many frames evenly (default 36 for .png)."),
    ] = None,
    fps: Annotated[float | None, typer.Option(help="Default: the trace's step_hz.")] = None,
    scale: Annotated[
        int | None, typer.Option(min=1, help="Upscale (default: frames at least 160 wide).")
    ] = None,
    columns: Annotated[int | None, typer.Option(min=1, help="Contact sheet columns.")] = None,
) -> None:
    """Turn a recording's frames into an image or video, to see what the agent saw."""

    from vidyagym.package.tracetools import RenderError, render

    try:
        path, labels = render(
            trace,
            out,
            episode=episode,
            every=every,
            limit=limit,
            fps=fps,
            scale=scale,
            columns=columns,
        )
    except RenderError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(path.resolve())
    typer.echo(f"{len(labels)} frames: {' '.join(labels)}")


@trace_app.command("verify")
def trace_verify(
    traces: Annotated[
        list[Path], typer.Argument(help="JSONL traces or session recordings (runs/*.json).")
    ],
    frames: Annotated[
        bool, typer.Option(help="Also check the frame changes whenever the state does.")
    ] = False,
    as_json: JsonFlag = False,
) -> None:
    """Check saved rollouts with no game running: complete, clock, limits, sequence, fresh,
    replay, start."""

    from vidyagym.checks import format_report, report_json
    from vidyagym.package.verify import verify_trace

    reports = [verify_trace(path, frames=frames) for path in traces]
    ok = all(report.passed for report in reports)
    if as_json:
        typer.echo(json.dumps([report_json(r) for r in reports], indent=2))
    else:
        for report in reports:
            sources = " -> ".join(report.timing_sources) or "unknown"
            typer.echo(
                f"{report.trace}: {report.environment} {report.episodes} episodes, "
                f"{report.steps} steps, timing {sources}"
            )
            for line in format_report(report):
                typer.echo(f"  {line}")
        typer.echo("TRACES OK" if ok else "TRACES FAILED")
    raise typer.Exit(0 if ok else 1)


# --------------------------------------------------------------------------- packages


@app.command("new")
def new_package(
    adapter_id: Annotated[str, typer.Argument(help="Adapter id, e.g. minecraft.")],
    directory: Annotated[
        Path | None, typer.Option("--dir", help="Defaults to ./vidyagym-<id>.")
    ] = None,
    platform_: Annotated[
        str | None,
        typer.Option(
            "--platform",
            help="windows | macos | linux | any (default: detected from --game-dir, else any)",
        ),
    ] = None,
    game: Annotated[
        str | None,
        typer.Option(
            help="Installed game (name, app id, or folder; see `vidyagym games list`): "
            "fills game_dir, platform, steam_app, launch, settings_dirs and launch_via."
        ),
    ] = None,
    game_dir: Annotated[
        str | None, typer.Option(help="Game install directory; written to game_dir.")
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(help="Bridge port (default: 7777, or the source's + 1)."),
    ] = None,
    task: Annotated[str, typer.Option(help="First task id.")] = "main",
    display_name: Annotated[
        str | None, typer.Option(help="Human name of the game.")
    ] = None,
    source: Annotated[
        Path | None,
        typer.Option("--from", help="Copy this package instead of scaffolding."),
    ] = None,
    force: bool = False,
) -> None:
    """Scaffold the standard environment package layout, or copy an existing package."""

    from vidyagym.package.scaffold import copy_package, scaffold

    if source is not None:
        try:
            root, remaining = copy_package(
                source, adapter_id, directory, port=port, display_name=display_name
            )
        except (FileExistsError, ValueError) as exc:
            typer.echo(f"ERROR: {exc}", err=True)
            raise typer.Exit(1) from exc
        typer.echo(root)
        if remaining:
            typer.echo(
                "still named after the source (rename so both can be installed):\n  "
                + "\n  ".join(remaining)
            )
        return
    try:
        written = scaffold(
            adapter_id,
            directory or Path(f"vidyagym-{adapter_id}"),
            platform=platform_,
            port=port or 7777,
            task=task,
            display_name=display_name,
            game_dir=game_dir,
            game=game,
            force=force,
            log=typer.echo,
        )
    except FileExistsError as exc:
        typer.echo(f"ERROR: {exc} (use --force)", err=True)
        raise typer.Exit(1) from exc
    except FileNotFoundError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    for path in written:
        typer.echo(path)


@app.command("docs")
def docs(
    directory: Annotated[Path, typer.Argument()] = Path("."),
    check: Annotated[
        bool, typer.Option(help="Write nothing; exit 1 if any generated doc is out of date.")
    ] = False,
) -> None:
    """Regenerate README.md, INSTALLATION.md, AGENTS.md, and EVIDENCE.md from the package."""

    from vidyagym.package.docs import stale_docs, write_docs

    if check:
        stale = stale_docs(directory)
        for path in stale:
            typer.echo(f"out of date: {path}")
        typer.echo("DOCS STALE (run `vidyagym docs`)" if stale else "DOCS OK")
        raise typer.Exit(1 if stale else 0)
    for path in write_docs(directory):
        typer.echo(path)


@package_app.command("check")
def package_check(
    directory: Annotated[Path, typer.Argument()] = Path("."),
    allow_unqualified: Annotated[
        bool, typer.Option(help="Do not require evidence/qualification.json.")
    ] = False,
    as_json: JsonFlag = False,
) -> None:
    """Validate manifest, layout, plugin, content, generated docs, and qualification."""

    from vidyagym.package.check import check_package

    report = check_package(directory, require_qualification=not allow_unqualified)
    _print_report(report, as_json, ("OK", "NOT OK"))


def _install_failure(exc: Any, as_json: bool) -> None:
    data = exc.to_json()
    if as_json:
        typer.echo(_dump(data))
    else:
        typer.echo(
            f"ERROR {data['code']}: {data['summary']}\n{data['detail']}\nFix: {data['fix']}",
            err=True,
        )
    raise typer.Exit(1)


@app.command("install")
def install(
    directory: Annotated[Path, typer.Argument(help="Environment package directory.")],
    game_dir: Annotated[
        Path | None, typer.Option(help="Game installation directory.")
    ] = None,
    pip: Annotated[bool, typer.Option(help="pip install -e the package.")] = True,
    build: Annotated[bool, typer.Option(help="Run the manifest build command.")] = True,
    verify: Annotated[
        bool, typer.Option(help="Launch the game and wait for the bridge hello.")
    ] = False,
    as_json: JsonFlag = False,
) -> None:
    """Install an environment package: Python package, bridge build, mod files, receipt."""

    from vidyagym.package.install import InstallError
    from vidyagym.package.install import install as do_install

    try:
        result = do_install(
            directory, game_dir=game_dir, pip=pip, build=build, verify=verify
        )
    except InstallError as exc:
        _install_failure(exc, as_json)
        return
    if as_json:
        typer.echo(_dump(result))
    else:
        typer.echo(f"installed {result['id']} from {result['source']}")
        for pid in result.get("stopped", []):
            typer.echo(f"  stopped the running game (pid {pid}): it had the old mod")
        for item in result["files"]:
            typer.echo(f"  placed {item['path']}")
        if result.get("verified"):
            typer.echo(f"  bridge answered: {result['verified']}")


@app.command("uninstall")
def uninstall(
    adapter_id: Annotated[str, typer.Argument()],
    pip: Annotated[bool, typer.Option(help="Also pip uninstall the package.")] = True,
    as_json: JsonFlag = False,
) -> None:
    """Remove exactly what `vidyagym install` added."""

    from vidyagym.package.install import InstallError
    from vidyagym.package.install import uninstall as do_uninstall

    try:
        result = do_uninstall(adapter_id, pip=pip)
    except InstallError as exc:
        _install_failure(exc, as_json)
        return
    typer.echo(
        _dump(result)
        if as_json
        else f"uninstalled {adapter_id}: removed {result['removed']}"
    )


# --------------------------------------------------------------------------- bridge


@bridge_app.command("spec")
def bridge_spec() -> None:
    """Print the bridge protocol specification."""

    typer.echo(
        (Path(__file__).parent / "bridge" / "PROTOCOL.md").read_text(encoding="utf-8")
    )


@bridge_app.command("check")
def bridge_check(
    adapter: Annotated[
        str | None,
        typer.Argument(help="Installed adapter id; supplies port and spaces."),
    ] = None,
    port: Annotated[
        int | None, typer.Option(help="Bridge port (default: manifest port).")
    ] = None,
    host: Annotated[
        str | None, typer.Option(help="Default: $VIDYAGYM_BRIDGE_HOST or 127.0.0.1.")
    ] = None,
    action: Annotated[
        str | None, typer.Option(help="JSON action to send every step.")
    ] = None,
    reset_options: Annotated[
        str | None, typer.Option(help="JSON reset options.")
    ] = None,
    steps: int = 20,
    as_json: JsonFlag = False,
) -> None:
    """Protocol checks against the bridge; launches the game if it isn't running and leaves it
    running for the next command."""

    from vidyagym.bridge import BridgeError, BridgeProtocolError, check_installed_bridge

    try:
        report = check_installed_bridge(
            adapter,
            port=port,
            host=host,
            action=json.loads(action) if action else None,
            reset_options=json.loads(reset_options) if reset_options else None,
            steps=steps,
            on_launch=lambda line: typer.echo(line, err=True),
        )
    except ValueError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(2) from exc
    except (BridgeError, BridgeProtocolError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    _print_report(report, as_json, ("BRIDGE OK", "BRIDGE FAILED"))


@bridge_app.command("send")
def bridge_send(
    adapter: Annotated[
        str | None, typer.Argument(help="Installed adapter id; supplies the port.")
    ] = None,
    message: Annotated[
        str | None,
        typer.Argument(help='JSON command, e.g. \'{"cmd": "observe"}\' (default: observe).'),
    ] = None,
    port: Annotated[
        int | None, typer.Option(help="Bridge port (default: manifest port).")
    ] = None,
    host: Annotated[
        str | None, typer.Option(help="Default: $VIDYAGYM_BRIDGE_HOST or 127.0.0.1.")
    ] = None,
    frame: Annotated[
        Path | None, typer.Option(help="Save the game window after the reply as this PNG.")
    ] = None,
    scale: Annotated[int, typer.Option(min=1, help="Upscale the saved frame.")] = 1,
    watch: Annotated[
        float | None,
        typer.Option(
            help="Instead, observe every --interval seconds for this many seconds and print "
            "tick, frames, ready, and whether the game window changed or froze."
        ),
    ] = None,
    interval: Annotated[float, typer.Option(min=0.05)] = 1.0,
    timeout: Annotated[float, typer.Option(help="Seconds to wait for a reply.")] = 30.0,
) -> None:
    """Send one command to a running bridge and print its reply; never launches the game.

    Sends `hello` first unless the command is `hello`. Only one client can hold a bridge, so
    end any session first.
    """

    from vidyagym.bridge import tools
    from vidyagym.bridge.client import BridgeError, BridgeProtocolError
    from vidyagym.host import HostError

    if message is None and adapter is not None and adapter.lstrip().startswith("{"):
        adapter, message = None, adapter
    try:
        request = json.loads(message) if message else {"cmd": "observe"}
    except ValueError as exc:
        raise typer.BadParameter(f"message is not JSON: {exc}") from exc
    if not isinstance(request, dict) or "cmd" not in request:
        raise typer.BadParameter('message must be a JSON object with "cmd"')
    try:
        manifest = tools.package_manifest(adapter) if adapter is not None else None
        if port is None:
            if manifest is None:
                raise typer.BadParameter("pass an adapter id or --port")
            port = manifest.port
        capture = tools.window_capture(manifest, port) if manifest is not None else None
        client = tools.connect(host, port, timeout)
    except (ValueError, BridgeError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    try:
        if request["cmd"] != "hello":
            client.hello()
        if watch is not None:
            for row in tools.watch(client, watch, interval, capture=capture):
                flag = (
                    "  UNCHANGED while the game kept rendering (a static scene, or a capture "
                    "that does not follow the game)"
                    if row["frozen"]
                    else "  changed" if row["changed"] else ""
                )
                typer.echo(
                    f"tick={row['tick']} frames={row['frames']} ready={row['ready']} "
                    f"seq={row['seq']} events={row['events']} frame={row['frame']}{flag}"
                )
            return
        if frame is not None and capture is None:
            raise typer.BadParameter("--frame captures the game window; pass the adapter id")
        reply, saved = tools.send(client, request, frame, scale, capture)
        typer.echo(_dump(reply))
        if saved is not None:
            typer.echo(f"frame: {saved.resolve()}")
    except (BridgeError, BridgeProtocolError, HostError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    finally:
        client.close()


@bridge_app.command("fake")
def bridge_fake(
    port: int = 7777,
    fault: Annotated[
        list[str] | None,
        typer.Option(
            help="stale_seq | no_pixels | hang_observe | slow_observe | frozen_frames | "
            "not_ready | ignore_course | fps_physics"
        ),
    ] = None,
    fps: Annotated[float, typer.Option(help="The fake game's frame rate.")] = 60.0,
    jitter: Annotated[
        float, typer.Option(help="Random frame-time variation, as a fraction (0.2 = ±20%).")
    ] = 0.0,
) -> None:
    """Serve the reference fake bridge (a real-time 1-D jump course) for experiments."""

    from vidyagym.bridge.fake import FakeBridgeServer

    try:
        server = FakeBridgeServer(
            port, faults=set(fault or []), exit_on_close=False, fps=fps, jitter=jitter
        ).start()
    except ValueError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"fake bridge listening on 127.0.0.1:{server.port} (Ctrl-C to stop)")
    try:
        server.wait()
    except KeyboardInterrupt:
        server.stop()


# --------------------------------------------------------------------------- runtime

RuntimeTarget = Annotated[
    str | None,
    typer.Argument(
        help="Package id or directory (default: Windows games with Steam in general)."
    ),
]


def _on_host(operation: Any, *args: Any, **kwargs: Any) -> Any:
    """Run a host operation; print host errors and exit."""

    from vidyagym.launch.game import LaunchError

    try:
        return operation(*args, **kwargs)
    except LaunchError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc


@runtime_app.command("check")
def runtime_check(target: RuntimeTarget = None, as_json: JsonFlag = False) -> None:
    """Report what this host still needs to run the game; changes nothing."""

    from vidyagym.host import host

    _print_report(_on_host(host().runtime_check, target), as_json, ("READY", "NOT READY"))


@runtime_app.command("setup")
def runtime_setup(target: RuntimeTarget = None, as_json: JsonFlag = False) -> None:
    """Do what `runtime check` reports missing: on macOS, create the CrossOver bottle,
    install Windows Steam, link your Steam libraries, and wait for you to log into Steam.
    """

    from vidyagym.host import host

    log = (lambda line: None) if as_json else typer.echo
    _print_report(
        _on_host(host().runtime_setup, target, log=log), as_json, ("READY", "NOT READY")
    )


# --------------------------------------------------------------------------- host service


@host_app.command("serve")
def host_serve(
    workspace: Annotated[
        Path, typer.Option(help="Directory containing environment packages.")
    ],
    port: int = 8765,
    bind: Annotated[str, typer.Option(help="Address to bind.")] = "127.0.0.1",
    token: Annotated[
        str | None, typer.Option(help="Bearer token (default: random).")
    ] = None,
    approve: Annotated[str, typer.Option(help="prompt | auto")] = "prompt",
) -> None:
    """Serve launch/stop/logs/install-mod for packages declared in the workspace."""

    from vidyagym.host import HostServer, auto_approve, prompt_approve

    server = HostServer(
        workspace,
        approve=auto_approve if approve == "auto" else prompt_approve,
        host=bind,
        port=port,
        token=token,
    )
    typer.echo(f"VIDYAGYM_HOST_URL={server.url}\nVIDYAGYM_HOST_TOKEN={server.token}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.stop()


def _host() -> Any:
    """The service's host inside the sandbox, this machine outside it."""

    from vidyagym.host import host

    return _on_host(host)


@host_app.command("packages")
def host_packages() -> None:
    """List packages the host can act on."""
    typer.echo(_dump(_on_host(_host().packages)))


@host_app.command("game-dirs")
def host_game_dirs(adapter: str) -> None:
    """Show which game_dir candidates exist on the host."""
    typer.echo(_dump(_on_host(_host().game_dirs, adapter)))


@host_app.command("ls")
def host_ls(adapter: str, path: Annotated[str, typer.Argument()] = ".") -> None:
    """List files inside the package's game directory on the host."""
    typer.echo(_dump(_on_host(_host().ls, adapter, path)))


@host_app.command("methods")
def host_methods(adapter: str, as_json: JsonFlag = False) -> None:
    """List the ways this package's game can be launched here, and the recommended one."""

    result = _on_host(_host().methods, adapter)
    if as_json:
        typer.echo(_dump(result))
        return
    for m in result["methods"]:
        mark = "yes" if m["available"] else "no "
        rec = "  (recommended)" if m["recommended"] else ""
        typer.echo(f"{m['method']:16} {mark}  {m['detail']}{rec}")
    typer.echo(f"launch_via in vidyagym.yaml: {result['launch_via']}")


@host_app.command("launch")
def host_launch(
    adapter: str,
    args: Annotated[
        list[str] | None,
        typer.Argument(help="Extra game arguments, after --.", show_default=False),
    ] = None,
    port: int | None = None,
    via: Annotated[
        str | None,
        typer.Option(help="Launch method (see `vidyagym host methods`); default launch_via."),
    ] = None,
    launcher: Annotated[
        str | None, typer.Option(help="native | crossover | proton: its best method.")
    ] = None,
    window: Annotated[
        str | None,
        typer.Option(help="Window size WIDTHxHEIGHT for {width}/{height}; default window."),
    ] = None,
) -> None:
    """Launch the package's game on the host and leave it running.

    Example: vidyagym host launch sts2 --via native-steam -- --rendering-driver opengl3
    """
    started = _on_host(
        _host().start,
        adapter,
        port=port,
        launcher=launcher,
        via=via,
        args=args or [],
        window=window,
    )
    typer.echo(_dump(started))


@host_app.command("stop")
def host_stop(
    instance: Annotated[
        str | None,
        typer.Argument(help="Instance <id>-<port>, or with --all a package id."),
    ] = None,
    all_: Annotated[
        bool,
        typer.Option("--all", help="Stop every launched instance (of the package, if given)."),
    ] = False,
) -> None:
    """Stop a launched game instance and undo what it changed."""

    remote = _host()
    if not all_:
        if instance is None:
            raise typer.BadParameter("pass an instance, or --all")
        typer.echo(_dump(_on_host(remote.stop, instance)))
        return
    names = [
        found["instance"]
        for found in _on_host(remote.instances)["instances"]
        if instance is None or found.get("package") == instance
    ]
    typer.echo(_dump([_on_host(remote.stop, name) for name in names]))


@host_app.command("status")
def host_status(instance: Annotated[str | None, typer.Argument()] = None) -> None:
    """Show one or all launched instances."""
    remote = _host()
    reply = _on_host(remote.status, instance) if instance else _on_host(remote.instances)
    typer.echo(_dump(reply))


@host_app.command("logs")
def host_logs(instance: str, lines: int = 80) -> None:
    """Tail a launched instance's log."""
    typer.echo(_on_host(_host().logs, instance, lines)["log"])


@host_app.command("install-mod")
def host_install_mod(
    adapter: str, game_dir: Annotated[str | None, typer.Option()] = None
) -> None:
    """Copy the package's built bridge artifact into the game directory on the host."""

    from vidyagym.package.install import InstallError

    try:
        typer.echo(_dump(_on_host(_host().install_mod, adapter, game_dir)))
    except InstallError as exc:
        typer.echo(f"ERROR: {_dump(exc.to_json())}", err=True)
        raise typer.Exit(1) from exc


# --------------------------------------------------------------------------- games


@games_app.command("list")
def games_list(as_json: JsonFlag = False) -> None:
    """Installed games (Steam, Epic, Xbox) with store, app id and install path."""

    games = _on_host(_host().games)["games"]
    if as_json:
        typer.echo(_dump(games))
        return
    if not games:
        typer.echo("no Steam, Epic or Xbox installs found")
    for g in games:
        typer.echo(
            f"{g['store']:6} {str(g.get('appid') or ''):>10}  {g['name']}  ->  {g['path']}"
        )


@games_app.command("scan")
def games_scan(
    game: Annotated[str, typer.Argument(help="Name (fuzzy), app id, or install folder.")],
    as_json: JsonFlag = False,
) -> None:
    """Everything about one installed game: path, platform, executable, engine, anti-cheat,
    loaders, settings folders, launch methods, and modding routes."""

    from vidyagym.games import format_scan

    report = _on_host(_host().scan, game)
    typer.echo(_dump(report) if as_json else format_scan(report))


# --------------------------------------------------------------------------- sandbox

InstallList = Annotated[
    list[str] | None,
    typer.Option(
        "--install",
        help='Extra image layer, e.g. "npm i -g @openai/codex" (repeatable, built once).',
    ),
]


@sandbox_app.command("image")
def sandbox_image(install: InstallList = None, rebuild: bool = False) -> None:
    """Build the builder image (and an --install layer); prints the tag."""

    from vidyagym.sandbox import SandboxError, ensure_image

    try:
        typer.echo(ensure_image(install or [], rebuild=rebuild, echo=typer.echo))
    except SandboxError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc


@sandbox_app.command("shell")
def sandbox_shell(
    workspace: Annotated[
        Path, typer.Option(help="Host directory mounted at /workspace.")
    ],
    command: Annotated[
        str | None,
        typer.Option(
            "--command",
            "-c",
            help="Run this headless (e.g. an agent's non-interactive mode) instead of bash.",
        ),
    ] = None,
    install: InstallList = None,
    env: Annotated[
        list[str] | None,
        typer.Option(
            "--env", help="Forward a host environment variable by name (repeatable)."
        ),
    ] = None,
    approve: Annotated[
        str | None,
        typer.Option(
            help="Host launch approval: auto (default) | prompt (only with --command)."
        ),
    ] = None,
    rebuild_image: bool = False,
    interactive: Annotated[
        bool,
        typer.Option(
            "--interactive",
            help="Let the agent ask before important steps (route, game-file changes, "
            "task design). Default: hands-off, it decides everything itself.",
        ),
    ] = False,
) -> None:
    """Open the builder sandbox for any coding agent, with the host service running.

    Writes the sandbox briefing to the workspace AGENTS.md and the skills to
    .agents/skills (and .claude/skills). Agent logins persist in a Docker volume.
    """

    from vidyagym.sandbox import SandboxError, run_sandbox

    try:
        code = run_sandbox(
            workspace,
            command=command,
            installs=install or [],
            env=env or [],
            approve=approve,
            rebuild=rebuild_image,
            ask_user=interactive,
            echo=typer.echo,
        )
    except SandboxError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    raise typer.Exit(code)


# --------------------------------------------------------------------------- platform


@app.command(
    "um",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    add_help_option=False,
)
def universal_modder(ctx: typer.Context) -> None:
    """The vendored universal-modder tools: `vidyagym um kb search <game or engine>` for field
    notes on how games were modded, `um kb new` to add one, `um scan`, `um backup`, ..."""

    from vidyagym.vendor.universal_modder.um.cli import main as um_main

    um_main(list(ctx.args) or ["--help"])


@app.command("platform")
def platform_command(
    game: Annotated[
        str | None,
        typer.Option(
            help="Package id: scan its game_dir (on the host in the sandbox)."
        ),
    ] = None,
    path: Annotated[
        Path | None, typer.Option(help="Scan this local file or directory.")
    ] = None,
    subpath: Annotated[
        str, typer.Option(help="With --game: scan this path inside game_dir.")
    ] = ".",
    as_json: JsonFlag = False,
) -> None:
    """Detect the host OS and launchers, or what platform a game's binaries are for."""

    from vidyagym.host import host
    from vidyagym.launch.detect import detect_game
    from vidyagym.launch.game import LaunchError

    try:
        if game:
            result = host().detect(game, subpath)
        elif path:
            result = detect_game(path)
        else:
            result = host().platform()
    except (LaunchError, FileNotFoundError, ValueError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    if as_json:
        typer.echo(_dump(result))
        return
    if "os" in result:
        typer.echo(f"Host: {result['os']} {result['os_version']} ({result['arch']})")
        for name, info in result["launchers"].items():
            mark = "yes" if info["available"] else "no "
            typer.echo(f"Launcher {name:9} {mark}  {info['detail']}")
        return
    typer.echo(
        f"Game platform: {result['platform'] or 'unknown'} "
        f"(confidence {result['confidence']}) in {result['path']}"
    )
    for item in result["evidence"][:8]:
        typer.echo(f"  {item['kind']:12} {item['size']:>12,}  {item['path']}")
    if result["engine_hints"]:
        typer.echo(f"Engine hints: {', '.join(result['engine_hints'])}")


# --------------------------------------------------------------------------- timing

timing_app = typer.Typer(
    help="Real-time stepping: resolved timing, calibration for this machine.",
    no_args_is_help=True,
)
app.add_typer(timing_app, name="timing")


@timing_app.command("show")
def timing_show(
    environment: Annotated[str, typer.Argument(help="adapter or adapter/task id.")],
    timing: Annotated[
        str | None,
        typer.Option(help="A profile name or a YAML mapping, as make(timing=...) takes it."),
    ] = None,
    as_json: JsonFlag = False,
) -> None:
    """The timing `make` would use here, and where each layer came from."""

    from vidyagym.registry import get_plugin
    from vidyagym.runtime.timing import TimingError, host_file, resolve_timing

    adapter_id = environment.split("/", 1)[0]
    try:
        requested = yaml.safe_load(timing) if timing else None
        resolved = resolve_timing(
            adapter_id, get_plugin(adapter_id).descriptor.timing, requested
        )
    except TimingError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(2) from exc
    values = resolved.timing.to_dict()
    if as_json:
        typer.echo(json.dumps({"timing": values, "sources": list(resolved.sources)}, indent=2))
        return
    typer.echo(f"sources: {' -> '.join(resolved.sources)}  (host file: {host_file()})")
    typer.echo(yaml.safe_dump(values, sort_keys=False).rstrip())


@timing_app.command("calibrate")
def timing_calibrate(
    environment: Annotated[str, typer.Argument(help="adapter/task id.")],
    seconds: Annotated[float, typer.Option(min=0.5, help="How long to measure.")] = 3.0,
    write: Annotated[
        bool, typer.Option(help="Save the suggested step_hz for this game on this host.")
    ] = False,
    option: OptionList = None,
    as_json: JsonFlag = False,
) -> None:
    """Measure bridge overhead, the game's frame rate and input latency on this machine, and
    check the declared step_hz fits (else suggest one). The game runs live throughout."""

    from vidyagym.runtime.calibrate import calibrate
    from vidyagym.runtime.timing import write_game_timing

    env = make(environment, **_parse_options(option))
    try:
        result = calibrate(env, seconds=seconds)
    finally:
        env.close()
    suggestion = result["suggestion"]
    adapter_id = environment.split("/", 1)[0]
    if write and suggestion["suggested_step_hz"] and not suggestion["fits"]:
        path = write_game_timing(adapter_id, {"step_hz": suggestion["suggested_step_hz"]})
        result["written"] = str(path)
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        raise typer.Exit(0 if suggestion["fits"] or result.get("written") else 1)
    measured = result["measured"]

    def ms(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1f} ms"

    fps = measured["fps"]
    typer.echo(f"timing sources: {' -> '.join(result['sources'])}")
    typer.echo(f"observe p95      {ms(measured['get_obs_p95_ms'])}  ({measured['observes']} polls)")
    typer.echo(f"act p95          {ms(measured['send_control_p95_ms'])}")
    typer.echo(
        "frame rate       "
        + (f"{fps:.1f} fps from {measured['fps_source']}" if fps else "unknown")
    )
    typer.echo(f"frame age p95    {ms(measured['frame_age_p95_ms'])}")
    typer.echo(
        f"input latency    {ms(measured['latency_ms'])}"
        + ("" if measured["latency_ms"] is not None else " (the plugin declares no probe_action)")
    )
    declared = suggestion["declared_step_hz"]
    if suggestion["fits"]:
        typer.echo(f"OK: step_hz {declared:g} fits (up to {suggestion['max_step_hz']:.0f} Hz here)")
        return
    for reason in suggestion["reasons"]:
        typer.echo(f"  {reason}")
    if suggestion["suggested_step_hz"] is None:
        typer.echo("TOO SLOW: no step_hz of 1 Hz or more fits this machine")
        raise typer.Exit(1)
    typer.echo(f"SUGGEST: step_hz {suggestion['suggested_step_hz']:g} (declared {declared:g})")
    if result.get("written"):
        typer.echo(f"saved for {adapter_id} in {result['written']}")
    else:
        typer.echo("rerun with --write to save it for this host")
        raise typer.Exit(1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
