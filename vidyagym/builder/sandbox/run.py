"""`vidyagym sandbox shell`: a builder container for any coding agent, next to the host service.

VidyaGym does not know or care which agent runs inside. It provides the container, the host
service, the skills as plain files, and a briefing in the workspace's AGENTS.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from vidyagym._version import __version__
from vidyagym.builder.harnesses import (
    BEGIN as BEGIN,
    END as END,
    AgentHarness,
    briefing as _harness_briefing,
)
from vidyagym.builder.workspace import WorkspaceBuilder, _stop_all_host_instances
from vidyagym.package.manifest import Manifest
from vidyagym.paths import home

IMAGE = f"vidyagym/builder:{__version__}"
HOME_VOLUME = "vidyagym-home"
SANDBOX_DIR = Path(__file__).resolve().parent


class SandboxError(RuntimeError):
    pass


# --------------------------------------------------------------------------- workspace


def briefing(interactive: bool = False) -> str:
    return _harness_briefing(interactive=interactive)


def prepare_workspace(
    workspace: str | Path,
    *,
    interactive: bool = False,
    harnesses: Sequence[AgentHarness] | None = None,
) -> list[Path]:
    """Install skills as plain files and write the AGENTS.md briefing; returns written paths."""

    return WorkspaceBuilder(workspace, harnesses=harnesses).prepare(interactive=interactive)


# --------------------------------------------------------------------------- image


def docker() -> str:
    path = shutil.which("docker")
    if path is None:
        raise SandboxError(
            "docker not found; install Docker Desktop (macOS/Windows) or Docker Engine"
        )
    result = subprocess.run([path, "info"], capture_output=True, text=True)
    if result.returncode != 0:
        raise SandboxError("Docker is installed but not running; start Docker Desktop")
    return path


def image_tag(installs: Sequence[str] = ()) -> str:
    """The base image, or a derived one named after a hash of the extra install commands."""

    if not installs:
        return IMAGE
    digest = hashlib.sha256("\n".join(installs).encode()).hexdigest()[:8]
    return f"{IMAGE}-{digest}"


def derived_dockerfile(installs: Sequence[str]) -> str:
    runs = "\n".join(f"RUN {command}" for command in installs)
    return f"FROM {IMAGE}\nUSER root\n{runs}\nUSER builder\n"


def _image_exists(docker_path: str, tag: str) -> bool:
    return (
        subprocess.run(
            [docker_path, "image", "inspect", tag], capture_output=True
        ).returncode
        == 0
    )


def ensure_image(
    installs: Sequence[str] = (),
    *,
    rebuild: bool = False,
    echo: Callable[[str], None] = print,
) -> str:
    """Build the base image and, for `installs`, a derived image once; returns the tag."""

    docker_path = docker()
    if rebuild or not _image_exists(docker_path, IMAGE):
        echo(f"building {IMAGE} (first run takes a few minutes)...")
        result = subprocess.run([docker_path, "build", "-t", IMAGE, str(SANDBOX_DIR)])
        if result.returncode != 0:
            raise SandboxError("docker build of the base image failed (output above)")
    tag = image_tag(installs)
    if installs and (rebuild or not _image_exists(docker_path, tag)):
        echo(f"building {tag} with: {'; '.join(installs)}")
        result = subprocess.run(
            [docker_path, "build", "-t", tag, "-"],
            input=derived_dockerfile(installs),
            text=True,
        )
        if result.returncode != 0:
            raise SandboxError(
                "docker build of the --install layer failed (output above)"
            )
    return tag


def _dependencies() -> list[str]:
    """VidyaGym's own requirements (without extras), from its installed metadata."""

    from importlib.metadata import requires

    return [r for r in requires("vidyagym") or [] if "extra ==" not in r]


def stage_source() -> Path:
    """Copy this VidyaGym into a mountable source tree, whether installed from a wheel or a checkout."""

    import vidyagym

    package = Path(vidyagym.__file__).resolve().parent
    target = home() / "builder-src"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(
        package,
        target / "vidyagym",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (target / "pyproject.toml").write_text(
        "\n".join(
            [
                "[project]",
                'name = "vidyagym"',
                f"version = {json.dumps(__version__)}",
                'requires-python = ">=3.11"',
                f"dependencies = {json.dumps(_dependencies())}",
                "[project.scripts]",
                'vidyagym = "vidyagym.cli:main"',
                "[build-system]",
                'requires = ["hatchling"]',
                'build-backend = "hatchling.build"',
                "[tool.hatch.build.targets.wheel]",
                'packages = ["vidyagym"]',
                "",
            ]
        ),
        encoding="utf-8",
    )
    return target


# --------------------------------------------------------------------------- run


def docker_command(
    *,
    docker_path: str,
    workspace: Path,
    source: Path,
    image: str,
    host_port: int,
    token: str,
    host_os: str,
    command: Sequence[str],
    env: Sequence[str] = (),
    tty: bool = False,
    ask_user: bool = False,
    build_run_id: str | None = None,
    build_journal: str | None = None,
) -> list[str]:
    """The `docker run` argument list. Pure: builds arguments, runs nothing."""

    args = [
        docker_path,
        "run",
        "--rm",
        "-i",
        *(["-t"] if tty else []),
        "--name",
        f"vidyagym-sandbox-{int(time.time())}",
        "--add-host",
        "host.docker.internal:host-gateway",
        "-v",
        f"{workspace}:/workspace",
        "-v",
        f"{source}:/opt/vidyagym-src:ro",
        "-v",
        f"{HOME_VOLUME}:/home/builder",
        "-w",
        "/workspace",
        "-e",
        f"VIDYAGYM_HOST_URL=http://host.docker.internal:{host_port}",
        "-e",
        f"VIDYAGYM_HOST_TOKEN={token}",
        "-e",
        "VIDYAGYM_BRIDGE_HOST=host.docker.internal",
        "-e",
        f"VIDYAGYM_HOST_OS={host_os}",
    ]
    if build_run_id:
        args += ["-e", f"VIDYAGYM_BUILD_RUN_ID={build_run_id}"]
    if build_journal:
        args += ["-e", f"VIDYAGYM_BUILD_RUN_JOURNAL={build_journal}"]
    if ask_user:
        args += ["-e", "VIDYAGYM_INTERACTIVE=1"]
    for name in env:
        args += ["-e", name]
    return args + [image, *command]


def package_status(manifests: Iterable[Manifest]) -> tuple[list[str], bool]:
    """`vidyagym package check` for each package: one line each, and whether all pass."""

    from vidyagym.package.check import check_package

    lines, done = [], True
    for manifest in manifests:
        failed = [c.name for c in check_package(manifest.root).failed()]
        done = done and not failed
        verdict = "OK" if not failed else "NOT OK (" + ", ".join(failed) + ")"
        lines.append(f"[vidyagym] package check {manifest.root}: {verdict}")
    return lines, done


def run_sandbox(
    workspace: str | Path,
    *,
    command: str | Sequence[str] | None = None,
    installs: Sequence[str] = (),
    env: Sequence[str] = (),
    approve: str | None = None,
    rebuild: bool = False,
    ask_user: bool = False,
    echo: Callable[[str], None] = print,
    build_run_id: str | None = None,
    build_journal: Path | None = None,
    check_packages: bool = True,
    harnesses: Sequence[AgentHarness] | None = None,
    timeout_s: float | None = None,
) -> int:
    """Open the sandbox: interactive bash, or run `command` headless. Returns its exit code.

    The agent works hands-off unless `ask_user`, which lets it ask before important steps.
    """

    from vidyagym.runtime.host import HostServer, auto_approve, prompt_approve
    from vidyagym.runtime.launch.launchers import host_os
    from vidyagym.builder.ownership import (
        BUILD_JOURNAL_ENV,
        BUILD_RUN_ENV,
        create_journal,
    )
    from vidyagym.package.install import finalize_build_run

    interactive = command is None
    if approve is None:
        approve = "auto"
    if approve == "prompt" and interactive:
        raise SandboxError(
            "--approve prompt needs the terminal, which an interactive sandbox uses; "
            "use it with --command, or review launches in .vidyagym/host.log"
        )
    root = Path(workspace).expanduser().resolve()
    if build_run_id is None or build_journal is None:
        build_run_id, build_journal = create_journal(root)
    host_build_env = {
        BUILD_RUN_ENV: build_run_id,
        BUILD_JOURNAL_ENV: str(build_journal),
    }
    old_build_env = {name: os.environ.get(name) for name in host_build_env}
    os.environ.update(host_build_env)
    prepare_workspace(root, interactive=ask_user, harnesses=harnesses)
    for name in env:
        if name not in os.environ:
            echo(f"warning: --env {name} is not set on the host; it will be empty")
    image = ensure_image(installs, rebuild=rebuild, echo=echo)

    log_dir = root / ".vidyagym"
    log_dir.mkdir(parents=True, exist_ok=True)
    host_log = (log_dir / "host.log").open("a", encoding="utf-8")

    def log(message: str) -> None:
        host_log.write(message + "\n")
        host_log.flush()
        if not interactive:
            echo(message)

    server = HostServer(
        root, approve=auto_approve if approve == "auto" else prompt_approve, log=log
    ).start()
    log(f"[vidyagym host] serving {root} on {server.url} (approve={approve})")
    docker_bin = docker()
    args = docker_command(
        docker_path=docker_bin,
        workspace=root,
        source=stage_source(),
        image=image,
        host_port=server.port,
        token=server.token,
        host_os=host_os().value,
        command=(
            ["bash"]
            if interactive
            else list(command)
            if not isinstance(command, str)
            else ["bash", "-lc", command]
        ),
        env=env,
        tty=interactive and sys.stdin.isatty(),
        ask_user=ask_user,
        build_run_id=build_run_id,
        build_journal=(
            "/workspace/" + build_journal.relative_to(root).as_posix()
            if root in build_journal.parents
            else str(build_journal)
        ),
    )
    container_name: str | None = None
    if "--name" in args:
        idx = args.index("--name")
        if idx + 1 < len(args):
            container_name = args[idx + 1]

    def _kill_container() -> None:
        if container_name and args and args[0] == docker_bin:
            try:
                subprocess.run(
                    [docker_bin, "kill", container_name],
                    capture_output=True,
                    timeout=10,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

    finalized = False
    try:
        if interactive:
            try:
                code = subprocess.run(args, timeout=timeout_s).returncode
            except subprocess.TimeoutExpired:
                _kill_container()
                _stop_all_host_instances()
                finalize_build_run(
                    False,
                    reason=f"budget_exhausted: timed out after {timeout_s:g}s",
                )
                finalized = True
                return 124
            if check_packages:
                lines, done = package_status(server.packages().values())
                for line in lines:
                    echo(line)
            else:
                done = True
            success = code == 0 and done
            finalize_build_run(
                success,
                reason=(
                    f"sandbox exited {code}"
                    if code
                    else "generated package checks failed"
                    if not done
                    else None
                ),
            )
            finalized = True
            return 0 if success else code or 1
        runs = log_dir / "runs"
        runs.mkdir(exist_ok=True)
        transcript = runs / f"{time.strftime('%Y%m%d-%H%M%S')}.log"
        echo(f"output: {transcript}")
        is_stream_json = (
            "stream-json" in command
            if isinstance(command, str)
            else "stream-json" in list(command or ())
        )
        raw_jsonl_path = (
            build_journal.with_suffix(".jsonl")
            if is_stream_json and build_journal is not None
            else None
        )
        if raw_jsonl_path is not None:
            raw_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        timed_out = threading.Event()
        with transcript.open("w", encoding="utf-8") as out:
            raw_out = (
                raw_jsonl_path.open("w", encoding="utf-8")
                if raw_jsonl_path is not None
                else None
            )
            try:
                process = subprocess.Popen(
                    args,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )

                def _on_timeout() -> None:
                    timed_out.set()
                    _kill_container()
                    try:
                        process.terminate()
                    except OSError:
                        pass
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        try:
                            process.kill()
                        except OSError:
                            pass

                timer = (
                    threading.Timer(timeout_s, _on_timeout)
                    if timeout_s is not None
                    else None
                )
                if timer is not None:
                    timer.daemon = True
                    timer.start()
                try:
                    assert process.stdout is not None
                    for line in process.stdout:
                        out.write(line)
                        out.flush()
                        if raw_out is not None:
                            raw_out.write(line)
                            raw_out.flush()
                        echo(line.rstrip("\n"))
                    code = process.wait()
                finally:
                    if timer is not None:
                        timer.cancel()
            finally:
                if raw_out is not None:
                    raw_out.close()

            if timed_out.is_set():
                _stop_all_host_instances()
                finalize_build_run(
                    False,
                    reason=f"budget_exhausted: timed out after {timeout_s:g}s",
                )
                finalized = True
                return 124
            if check_packages:
                lines, done = package_status(server.packages().values())
                for line in lines:
                    out.write(line + "\n")
                    echo(line)
            else:
                done = True
            success = code == 0 and done
            finalize_build_run(
                success,
                reason=(
                    f"agent exited {code}"
                    if code
                    else "generated package checks failed"
                    if not done
                    else None
                ),
            )
            finalized = True
            return 0 if success else code or 1
    finally:
        if not finalized:
            finalize_build_run(False, reason="sandbox cancelled or failed")
        server.stop()
        host_log.close()
        for name, value in old_build_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
