"""VidyaGym command-line interface."""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from vidyagym import __version__, make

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
    help="Host launcher service (serve on the host; other commands are its client).",
    no_args_is_help=True,
)
package_app = typer.Typer(
    help="Check generated environment packages.", no_args_is_help=True
)
sandbox_app = typer.Typer(help="The Docker builder sandbox.", no_args_is_help=True)
app.add_typer(adapters_app, name="adapters")
app.add_typer(skills_app, name="skills")
app.add_typer(bridge_app, name="bridge")
app.add_typer(host_app, name="host")
app.add_typer(package_app, name="package")
app.add_typer(sandbox_app, name="sandbox")

JsonFlag = Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")]


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, default=str)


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


def _host_report() -> dict[str, Any]:
    from vidyagym.registry import descriptors

    host = _host_platform()
    docker_path = shutil.which("docker")
    docker_ok = False
    if docker_path:
        docker_ok = (
            subprocess.run([docker_path, "info"], capture_output=True).returncode == 0
        )
    return {
        "vidyagym": __version__,
        "python": platform.python_version(),
        "host_os": host["os"],
        "host_arch": host["arch"],
        "in_sandbox": _remote(),
        "platform": platform.platform(),
        "adapters": [d.id for d in descriptors()],
        "launchers": host["launchers"],
        "docker": {
            "available": docker_ok,
            "detail": (
                "running"
                if docker_ok
                else ("not running" if docker_path else "not installed")
            ),
        },
        "ok": sys.version_info >= (3, 11),
    }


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

        result = doctor_package(adapter)
        if as_json:
            typer.echo(_dump(result))
        else:
            for check in result.get("checks", []):
                status = "PASS" if check["ok"] else f"FAIL {check.get('code', '')}"
                typer.echo(f"{status:24} {check['check']}: {check['detail']}")
            if "code" in result:
                typer.echo(
                    f"FAIL {result['code']}: {result['detail']}\nFix: {result['fix']}"
                )
            typer.echo("OK" if result["ok"] else "NOT OK")
        raise typer.Exit(0 if result["ok"] else 1)

    result = _host_report()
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

    env = make(environment, **_parse_options(option))
    try:
        for episode in range(episodes):
            _, info = env.reset(seed=episode)
            total, steps = 0.0, 0
            terminated = truncated = False
            began = time.monotonic()
            while not (terminated or truncated) and steps < max_steps:
                _, reward, terminated, truncated, info = env.step(
                    env.action_space.sample()
                )
                total += reward
                steps += 1
            rate = steps / max(time.monotonic() - began, 1e-6)
            reason = info.get("terminal_reason") or info.get("truncation_reason") or ""
            typer.echo(
                f"episode={episode} steps={steps} return={total:.6g} terminated={terminated} "
                f"truncated={truncated} tick={info.get('tick')} steps/s={rate:.0f} "
                f"{reason}".rstrip()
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

    env = make(environment, **_parse_options(option))
    out.mkdir(parents=True, exist_ok=True)
    try:
        observation, _ = env.reset(seed=seed)
        saved = [_write_png(out / "step000.png", observation["pixels"], scale)]
        for step in range(1, steps + 1):
            observation, _, terminated, truncated, _ = env.step(
                env.action_space.sample()
            )
            if step % every == 0 or terminated or truncated:
                saved.append(
                    _write_png(
                        out / f"step{step:03d}.png", observation["pixels"], scale
                    )
                )
            if terminated or truncated:
                break
    finally:
        env.close()
    for path in saved:
        typer.echo(path)


def _write_png(path: Path, frame: Any, scale: int) -> Path:
    import struct
    import zlib

    import numpy as np

    image = np.repeat(np.repeat(np.asarray(frame, np.uint8), scale, 0), scale, 1)
    height, width, _ = image.shape
    rows = b"".join(b"\x00" + image[y].tobytes() for y in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    return path


@app.command("qualify")
def qualify(
    environment: Annotated[str, typer.Argument(help="adapter/task id.")],
    fault: Annotated[
        str | None, typer.Option(help="Inject a built-in dummy fault.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option(help="Write the JSON report here.")
    ] = None,
    steps: Annotated[int, typer.Option(min=1, help="Steps per reward check.")] = 10,
    episodes: Annotated[
        int, typer.Option(min=2, help="Random episodes from the real start.")
    ] = 10,
    stretches: Annotated[
        int, typer.Option(min=1, help="Split the task into this many stretches.")
    ] = 5,
    stretch_steps: Annotated[
        int | None,
        typer.Option(min=1, help="Step cap per stretch episode (default: max_steps)."),
    ] = None,
    search_steps: Annotated[
        int, typer.Option(min=1, help="Search budget per stretch, in steps.")
    ] = 3000,
    time_budget: Annotated[
        float,
        typer.Option(
            min=0,
            help="Seconds for task validity; search shrinks to fit (0: no limit).",
        ),
    ] = 360.0,
    repeats: Annotated[
        int, typer.Option(min=1, help="Validity checks must hold this many times.")
    ] = 2,
    witnesses: Annotated[
        Path,
        typer.Option(help="Directory of `vidyagym play --record` witness files."),
    ] = Path("evidence/witnesses"),
    option: OptionList = None,
    as_json: JsonFlag = False,
) -> None:
    """Staged checks: protocol, Gymnasium API, frames, rollouts, then task validity.

    Task validity proves the task is valid and solvable without solving it: doing nothing earns
    nothing, the reward is dense and tracks progress, success out-earns failure, and every
    stretch of the task is crossed by search, random play, or a recorded witness.
    """

    from vidyagym.qualification import ValidityConfig
    from vidyagym.qualification import qualify as qualify_adapter

    options = _parse_options(option)
    if fault:
        options["fault"] = fault
    config = ValidityConfig(
        episodes=episodes,
        stretches=stretches,
        stretch_steps=stretch_steps,
        search_steps=search_steps,
        repeats=repeats,
        time_budget_s=time_budget or None,
    )
    logger = logging.getLogger("vidyagym.qualify")
    if not logger.handlers:
        progress = logging.Handler()
        progress.emit = lambda record: typer.echo(  # type: ignore[method-assign]
            f"[qualify] {record.getMessage()}", err=True
        )
        logger.addHandler(progress)
        logger.setLevel(logging.INFO)
    recorded = [
        data
        for path in sorted(witnesses.glob("*.json"))
        if (data := json.loads(path.read_text(encoding="utf-8"))).get("environment")
        == environment
    ]
    report = qualify_adapter(
        environment, options=options, steps=steps, validity=config, witnesses=recorded
    )
    data = report.model_dump(mode="json")
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(_dump(data) + "\n", encoding="utf-8")
    if as_json:
        typer.echo(_dump(data))
    else:
        for check in report.checks:
            detail = f": {check.detail}" if check.detail else ""
            metrics = ", ".join(f"{k}={v:.3g}" for k, v in check.metrics.items())
            metrics = f" ({metrics})" if metrics else ""
            typer.echo(f"{check.status.value.upper():7} {check.name}{metrics}{detail}")
        typer.echo("QUALIFIED" if report.passed else "FAILED")
    if not report.passed:
        raise typer.Exit(1)


@app.command("play")
def play(
    environment: Annotated[str, typer.Argument(help="adapter/task id.")],
    plan: Annotated[
        Path,
        typer.Option(
            help='JSON list of {"action": ..., "repeat": N} segments, run in order.'
        ),
    ],
    start: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Start progress point.")
    ] = 0.0,
    seed: int = 0,
    record: Annotated[
        Path | None,
        typer.Option(
            help="Save the run as a witness, e.g. evidence/witnesses/s3.json."
        ),
    ] = None,
    option: OptionList = None,
) -> None:
    """Play a fixed action plan and report progress per segment.

    For witnessing a stretch of the task that search and random play could not cross. It is a
    budgeted check, not a place to develop a controller: a few attempts per stretch at most.
    """

    from vidyagym.bridge.codec import from_wire, to_wire

    segments = json.loads(plan.read_text(encoding="utf-8"))
    if not segments or any(int(s.get("repeat", 1)) < 1 for s in segments):
        raise typer.BadParameter(
            "plan needs at least one segment, each with repeat >= 1"
        )
    env = make(environment, **_parse_options(option))
    actions: list[Any] = []
    progress: list[float] = []
    rewards: list[float] = []
    success = False
    try:
        env.reset(seed=seed, options={"start": start} if start else None)
        done = False
        for index, segment in enumerate(segments):
            action = from_wire(segment["action"], env.action_space, "action")
            total = 0.0
            for _ in range(int(segment.get("repeat", 1))):
                _, reward, terminated, truncated, info = env.step(action)
                actions.append(to_wire(action))
                rewards.append(float(reward))
                progress.append(float(info.get("progress", 0.0)))
                total += reward
                if terminated or truncated:
                    done = True
                    success = bool(info.get("success"))
                    break
            kinds = sorted({e["kind"] for e in info.get("events", [])})
            typer.echo(
                f"segment={index} steps={len(actions)} progress={progress[-1]:.3f} "
                f"reward={total:.4g} events={kinds}"
                + (
                    f" END {info.get('terminal_reason') or info.get('truncation_reason')}"
                    if done
                    else ""
                )
            )
            if done:
                break
    finally:
        env.close()
    typer.echo(f"success={success} max_progress={max(progress, default=start):.3f}")
    if record:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(
            _dump(
                {
                    "environment": environment,
                    "seed": seed,
                    "start": start,
                    "actions": actions,
                    "progress": progress,
                    "rewards": rewards,
                    "success": success,
                    "recorded_by": f"vidyagym play {__version__}",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        typer.echo(record)


@app.command("record")
def record(
    environment: Annotated[str, typer.Argument(help="adapter/task id.")],
    out: Annotated[
        Path, typer.Option(help="JSONL trace file, e.g. evidence/traces/random.jsonl.")
    ],
    steps: Annotated[int, typer.Option(min=1)] = 50,
    seed: int = 0,
    option: OptionList = None,
) -> None:
    """Record a random-action, state-only trace for offline task tests."""

    from vidyagym.package.traces import record as record_trace

    path = record_trace(
        environment, out, steps=steps, seed=seed, **_parse_options(option)
    )
    typer.echo(path)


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
    game_dir: Annotated[
        str | None, typer.Option(help="Game install directory; written to game_dir.")
    ] = None,
    port: int = 7777,
    task: Annotated[str, typer.Option(help="First task id.")] = "main",
    display_name: Annotated[
        str | None, typer.Option(help="Human name of the game.")
    ] = None,
    force: bool = False,
) -> None:
    """Scaffold the standard environment package layout."""

    from vidyagym.package.scaffold import scaffold

    target = directory or Path(f"vidyagym-{adapter_id}")
    if platform_ is None:
        platform_ = "any"
        if game_dir and _remote():
            typer.echo(
                f"note: the game is on the host; run `vidyagym platform --game {adapter_id}` "
                "and set `platform` in vidyagym.yaml"
            )
        elif game_dir:
            from vidyagym.launch.detect import detect_game

            try:
                found = detect_game(game_dir)
            except FileNotFoundError as exc:
                typer.echo(f"ERROR: {exc}", err=True)
                raise typer.Exit(1) from exc
            if found["platform"]:
                platform_ = found["platform"]
            evidence = ", ".join(
                f"{e['path']} ({e['kind']})" for e in found["evidence"][:3]
            )
            typer.echo(
                f"detected platform {platform_} (confidence {found['confidence']}): "
                f"{evidence or 'no executables found'}"
            )
    try:
        written = scaffold(
            adapter_id,
            target,
            platform=platform_,
            port=port,
            task=task,
            display_name=display_name,
            game_dir=game_dir,
            force=force,
        )
    except FileExistsError as exc:
        typer.echo(f"ERROR: {exc} (use --force)", err=True)
        raise typer.Exit(1) from exc
    for path in written:
        typer.echo(path)


@app.command("docs")
def docs(directory: Annotated[Path, typer.Argument()] = Path(".")) -> None:
    """Regenerate README.md, INSTALLATION.md, and AGENTS.md from the package."""

    from vidyagym.package.docs import write_docs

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

    results = check_package(directory, require_qualification=not allow_unqualified)
    ok = all(r["ok"] for r in results)
    if as_json:
        typer.echo(_dump({"ok": ok, "checks": results}))
    else:
        for r in results:
            typer.echo(f"{'PASS' if r['ok'] else 'FAIL'} {r['check']}: {r['detail']}")
        typer.echo("OK" if ok else "NOT OK")
    if not ok:
        raise typer.Exit(1)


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

    from vidyagym.package.install import InstallError, install as do_install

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

    from vidyagym.package.install import InstallError, uninstall as do_uninstall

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
    wait: Annotated[
        float, typer.Option(help="Seconds to wait for the bridge to listen.")
    ] = 0.0,
    as_json: JsonFlag = False,
) -> None:
    """Protocol checks against an already-running bridge (never launches the game)."""

    from vidyagym.bridge import check_bridge
    from vidyagym.schemas import AdapterConfig

    observation_space = action_space = None
    options: dict[str, Any] = json.loads(reset_options) if reset_options else {}
    if adapter:
        from vidyagym.registry import get_plugin

        plugin = get_plugin(adapter)
        task_id = next(iter(plugin.descriptor.tasks))
        built = plugin.create_adapter(AdapterConfig(game=adapter, task=task_id))
        observation_space, action_space = built.observation_space, built.action_space
        port = port or getattr(getattr(built, "manifest", None), "port", None)
        if not reset_options:
            options = plugin.create_task(task_id).reset_options(0)
    if port is None:
        typer.echo("ERROR: pass an adapter id or --port", err=True)
        raise typer.Exit(2)
    report = check_bridge(
        host or os.environ.get("VIDYAGYM_BRIDGE_HOST", "127.0.0.1"),
        port,
        action_space=action_space,
        observation_space=observation_space,
        action=json.loads(action) if action else None,
        steps=steps,
        reset_options=options,
        name=adapter,
        wait=wait,
    )
    if as_json:
        typer.echo(_dump(report.model_dump(mode="json")))
    else:
        for check in report.checks:
            detail = f": {check.detail}" if check.detail else ""
            typer.echo(f"{check.status.value.upper():7} {check.name}{detail}")
        typer.echo("BRIDGE OK" if report.passed else "BRIDGE FAILED")
    if not report.passed:
        raise typer.Exit(1)


@bridge_app.command("fake")
def bridge_fake(
    port: int = 7777,
    fault: Annotated[
        list[str] | None, typer.Option(help="stale_seq | bad_ticks | no_pixels")
    ] = None,
) -> None:
    """Serve the reference fake bridge (a 1-D jump course) for experiments."""

    from vidyagym.bridge.fake import FakeBridgeServer

    server = FakeBridgeServer(
        port, faults=set(fault or []), exit_on_close=False
    ).start()
    typer.echo(f"fake bridge listening on 127.0.0.1:{server.port} (Ctrl-C to stop)")
    try:
        server.wait()
    except KeyboardInterrupt:
        server.stop()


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

    from vidyagym.host import HostServer, HostService, auto_approve, prompt_approve

    service = HostService(
        workspace, approve=auto_approve if approve == "auto" else prompt_approve
    )
    server = HostServer(service, host=bind, port=port, token=token)
    typer.echo(f"VIDYAGYM_HOST_URL={server.url}\nVIDYAGYM_HOST_TOKEN={server.token}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.stop()


def _host(method: str, path: str, body: dict | None = None) -> None:
    from vidyagym.launch import HostClient, LaunchError

    try:
        typer.echo(_dump(HostClient().call(method, path, body)))
    except LaunchError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc


@host_app.command("packages")
def host_packages() -> None:
    """List packages the host service can act on."""
    _host("GET", "/packages")


@host_app.command("game-dirs")
def host_game_dirs(adapter: str) -> None:
    """Show which game_dir candidates exist on the host."""
    _host("GET", f"/game-dirs/{adapter}")


@host_app.command("ls")
def host_ls(adapter: str, path: Annotated[str, typer.Argument()] = ".") -> None:
    """List files inside the package's game directory on the host."""
    from urllib.parse import quote

    _host("GET", f"/ls/{adapter}?path={quote(path)}")


@host_app.command("launch")
def host_launch(
    adapter: str,
    port: int | None = None,
    launcher: Annotated[
        str | None, typer.Option(help="native | crossover | proton")
    ] = None,
) -> None:
    """Launch the package's game on the host (runs its manifest launch command)."""
    _host("POST", "/launch", {"package": adapter, "port": port, "launcher": launcher})


@host_app.command("stop")
def host_stop(instance: str) -> None:
    """Stop a launched game instance."""
    _host("POST", "/stop", {"instance": instance})


@host_app.command("status")
def host_status(instance: Annotated[str | None, typer.Argument()] = None) -> None:
    """Show one or all launched instances."""
    _host("GET", f"/instances/{instance}" if instance else "/instances")


@host_app.command("logs")
def host_logs(instance: str, lines: int = 80) -> None:
    """Tail a launched instance's log."""
    _host("GET", f"/instances/{instance}/logs?lines={lines}")


@host_app.command("install-mod")
def host_install_mod(
    adapter: str, game_dir: Annotated[str | None, typer.Option()] = None
) -> None:
    """Copy the package's built bridge artifact into the game directory on the host."""
    _host("POST", "/install-mod", {"package": adapter, "game_dir": game_dir})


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
            echo=typer.echo,
        )
    except SandboxError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    raise typer.Exit(code)


# --------------------------------------------------------------------------- platform


def _remote() -> bool:
    return bool(os.environ.get("VIDYAGYM_HOST_URL"))


def _host_platform() -> dict[str, Any]:
    from vidyagym.launch import HostClient
    from vidyagym.launch.detect import host_info

    return HostClient().call("GET", "/platform") if _remote() else host_info()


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

    from urllib.parse import quote

    from vidyagym.launch import HostClient, LaunchError
    from vidyagym.launch.detect import detect_game

    try:
        if game:
            if _remote():
                result = HostClient().call(
                    "GET", f"/detect/{game}?path={quote(subpath)}"
                )
            else:
                result = _local_detect(game, subpath)
        elif path:
            result = detect_game(path)
        else:
            result = _host_platform()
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


def _local_detect(game: str, subpath: str) -> dict[str, Any]:
    """Outside the sandbox: find the package's game_dir via its receipt or a local manifest."""

    from vidyagym.launch.detect import detect_game
    from vidyagym.package.install import read_receipt
    from vidyagym.package.manifest import load_manifest

    receipt = read_receipt(game)
    if receipt and receipt.get("game_dir"):
        base = Path(receipt["game_dir"])
    else:
        candidates = [
            p for p in Path(".").glob("**/vidyagym.yaml") if ".git" not in p.parts
        ]
        manifests = [load_manifest(p) for p in candidates]
        found = [m for m in manifests if m.id == game]
        if not found:
            raise ValueError(f"no installed or local package {game!r}; use --path")
        base = found[0].find_game_dir()
        if base is None:
            raise ValueError(
                f"{game}: none of the game_dir candidates exist; use --path"
            )
    return detect_game(base / subpath)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
