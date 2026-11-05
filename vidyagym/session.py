"""Play sessions: keep one environment open so an agent can play it one command at a time.

`vidyagym session start` spawns `python -m vidyagym.session serve <config>`, which makes the
environment, resets it, and answers JSON-line requests on a localhost port. Every step is
recorded by this process; `session reset` and `session end` write the recording that
`vidyagym qualify` reads, so every attempt is kept. A recording carries its timed trace, which
`vidyagym trace verify` checks. The game stays running after `end`.
"""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vidyagym.rollout import Episode, Rollout, write_png

SESSION_DIR = Path(".vidyagym/session")
RUN_LOG = "index.jsonl"


class SessionError(RuntimeError):
    pass


def load_plan(path: Path) -> list[dict[str, Any]]:
    """A `vidyagym play` plan: a JSON list of `{"action": ..., "repeat": N}` segments."""

    segments = json.loads(path.read_text(encoding="utf-8"))
    if not segments or any(int(s.get("repeat", 1)) < 1 for s in segments):
        raise SessionError("plan needs at least one segment, each with repeat >= 1")
    return segments


def next_record_path(directory: Path, environment: str, seed: int) -> Path:
    stem = f"{environment.replace('/', '-')}-seed{seed}"
    path, n = directory / f"{stem}.json", 2
    while path.exists():
        path, n = directory / f"{stem}-{n}.json", n + 1
    return path


class Session:
    """One open episode and its recording."""

    def __init__(
        self,
        environment: str,
        seed: int,
        record: str,
        options: dict[str, Any],
        directory: str,
        label: str = "session",
    ):
        from vidyagym import __version__, make

        self.environment = environment
        self.record = Path(record)
        self.directory = Path(directory)
        self.recorded_by = f"vidyagym {label} {__version__}"
        self.options = options
        self.code = code_version(environment)
        self.env = make(environment, **options)
        self.rollout = Rollout(self.env)
        self._begin(seed)

    def _rebuild(self, options: dict[str, Any]) -> bool:
        """Remake the environment with new options or changed package code; the game stays up."""

        from vidyagym import make

        code = code_version(self.environment)
        options = {**self.options, **options}
        if code == self.code and options == self.options:
            return False
        self._release()
        if code != self.code:
            _forget_package(self.environment)
        self.code, self.options = code_version(self.environment), options
        self.env = make(self.environment, **options)
        self.rollout = Rollout(self.env)
        return True

    def _release(self) -> None:
        adapter = getattr(self.env.unwrapped, "adapter", None)
        detach = getattr(adapter, "detach", None)
        if callable(detach):
            detach()
        self.env.close()

    def _begin(self, seed: int) -> None:
        from vidyagym.package.traces import TraceRecorder

        self.seed = seed
        self.trace = TraceRecorder(
            self.env,
            self.environment,
            task_kwargs=self.options.get("task_kwargs"),
            code=self.code,
            pixels=True,
        )
        self.rollout.recorders = [self.trace]
        self.rollout.reset(seed, policy="agent")

    @property
    def episode(self) -> Episode:
        return self.rollout.episode

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        command = request.get("cmd")
        if command == "observe":
            return self._reply(0.0)
        if command == "step":
            return self._step(request.get("action"), int(request.get("repeat", 1)))
        if command == "reset":
            saved = self._write() if self.episode.actions else None
            rebuilt = self._rebuild(request.get("options") or {})
            seed = request.get("seed")
            self._begin(self.seed if seed is None else int(seed))
            self.record = next_record_path(
                self.record.parent, self.environment, self.seed
            )
            return {
                **self._reply(0.0),
                "saved": str(saved) if saved else None,
                "rebuilt": rebuilt,
            }
        if command == "end":
            record = self._write()
            self._release()
            return {"record": str(record)}
        raise SessionError(f"unknown command {command!r}")

    def play(
        self,
        segments: list[dict[str, Any]],
        echo: Callable[[str], None] = print,
    ) -> Path:
        """Step each `{"action", "repeat"}` segment in order until the episode ends; returns the
        recording."""

        for index, segment in enumerate(segments):
            reply = self._step(segment["action"], int(segment.get("repeat", 1)))
            end = f" END {reply['reason']}" if reply["done"] else ""
            echo(f"segment={index} steps={reply['step']} reward={reply['reward']:.4g}{end}")
            if reply["done"]:
                break
        return Path(self.handle({"cmd": "end"})["record"])

    def run_policy(
        self,
        policy: Callable[[Any], Any],
        *,
        episodes: int = 1,
        max_steps: int | None = None,
        echo: Callable[[str], None] = print,
    ) -> list[Path]:
        """Play `episodes` attempts (seeds `seed`, `seed + 1`, ...), each action chosen by
        `policy(observation)`, until each ends or reaches `max_steps`; returns the recordings."""

        saved: list[Path] = []
        for n in range(episodes):
            if n:
                reply = self.handle({"cmd": "reset", "seed": self.seed + 1})
                if reply.get("saved"):
                    saved.append(Path(reply["saved"]))
            while not self.episode.done and (max_steps is None or self.episode.steps < max_steps):
                self.rollout.step(policy(self.rollout.observation))
            episode = self.episode
            echo(
                f"seed={self.seed} steps={episode.steps} return={episode.ret:.4g} "
                f"success={episode.success} reason={episode.reason}"
            )
        saved.append(Path(self.handle({"cmd": "end"})["record"]))
        return saved

    def _step(self, action: Any, repeat: int) -> dict[str, Any]:
        from vidyagym.bridge.codec import from_wire, to_wire

        if self.episode.done:
            raise SessionError(
                "the episode has ended; `vidyagym session reset` for another attempt, "
                "or `vidyagym session end`"
            )
        if repeat < 1:
            raise SessionError("repeat must be at least 1")
        noop = getattr(self.env.unwrapped, "noop_action", None)
        if isinstance(action, dict) and isinstance(noop, dict):
            action = {**to_wire(noop), **action}
        parsed = from_wire(action, self.env.action_space, "action")
        total = 0.0
        for _ in range(repeat):
            total += self.rollout.step(parsed)
            if self.episode.done:
                break
        return self._reply(total)

    def _reply(self, reward: float) -> dict[str, Any]:
        from vidyagym.bridge.codec import to_wire

        episode, observation = self.episode, self.rollout.observation
        frame = write_png(
            self.directory / f"step{episode.steps:04d}.png", observation["pixels"]
        )
        return {
            "step": episode.steps,
            "reward": reward,
            "total": episode.ret,
            "done": episode.done,
            "success": episode.success,
            "reason": episode.reason,
            "text": observation["text"],
            "state": to_wire(observation.get("state")),
            "frame": str(frame.resolve()),
        }

    def _write(self) -> Path:
        from vidyagym.bridge.codec import to_wire

        self.record.parent.mkdir(parents=True, exist_ok=True)
        self.record.write_text(
            json.dumps(
                {
                    "environment": self.environment,
                    "seed": self.seed,
                    "fingerprint": self.episode.fingerprint,
                    "actions": [to_wire(action) for action in self.episode.actions],
                    "rewards": self.episode.rewards,
                    "success": self.episode.success,
                    "terminal_reason": self.episode.reason,
                    "recorded_by": self.recorded_by,
                    "code": self.code,
                    "options": self.options,
                    "timing": self.trace.lines[0].get("timing") if self.trace.lines else None,
                    "trace": self.trace.lines,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self.trace.write_pixels(self.record)
        entry = {
            "file": self.record.name,
            "environment": self.environment,
            "code": self.code,
            "options": self.options,
            "sha256": hashlib.sha256(self.record.read_bytes()).hexdigest(),
        }
        with (self.record.parent / RUN_LOG).open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
        return self.record


def _task_module(environment: str) -> str:
    from vidyagym.registry import get_plugin

    adapter_id, _, task_id = environment.partition("/")
    plugin = get_plugin(adapter_id)
    task_id = task_id or next(iter(plugin.descriptor.tasks))
    return type(plugin.create_task(task_id)).__module__


def package_root(environment: str) -> Path:
    """The directory holding the `vidyagym.yaml` of the package that defines the environment's
    task; the current directory for environments outside a package (the built-in dummy)."""

    from vidyagym.package.manifest import MANIFEST_NAME

    path = Path(sys.modules[_task_module(environment)].__file__ or "").resolve()
    for parent in path.parents:
        if (parent / MANIFEST_NAME).is_file():
            return parent
    return Path.cwd()


def runs_dir(environment: str) -> Path:
    """Where agent runs of `environment` are recorded and where `qualify` reads them."""

    return package_root(environment) / "evidence" / "runs"


def code_version(environment: str) -> str:
    """Hash of every Python file in the package that defines the environment's task."""

    root = Path(sys.modules[_task_module(environment)].__file__ or "").parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + path.read_bytes())
    return digest.hexdigest()[:16]


def _forget_package(environment: str) -> None:
    """Drop the package's modules so the next make() imports the edited code."""

    top = _task_module(environment).split(".")[0]
    if top != "vidyagym":
        for name in [n for n in sys.modules if n == top or n.startswith(top + ".")]:
            del sys.modules[name]


def load_runs(
    directory: Path,
    environment: str,
    code: str | None = None,
    options: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Recordings of `environment` in the run log, and how many were skipped as outdated.

    A run made with other package code or other options (when `code`/`options` are given)
    proves nothing about this environment and is skipped; a missing or changed file is flagged.
    """

    logged: dict[str, dict[str, Any]] = {}
    path = directory / RUN_LOG
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry["environment"] == environment:
                logged[entry["file"]] = entry
    outdated = [
        name
        for name, entry in logged.items()
        if (code is not None and entry.get("code") != code)
        or (options is not None and entry.get("options", {}) != options)
    ]
    for name in outdated:
        del logged[name]
    runs = []
    for name, entry in logged.items():
        file = directory / name
        if not file.is_file():
            runs.append({"file": name, "problem": "is missing"})
        elif hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
            runs.append({"file": name, "problem": "was changed after it was recorded"})
        else:
            runs.append({**json.loads(file.read_text(encoding="utf-8")), "file": name})
    return runs, len(outdated)


def serve(config: dict[str, Any]) -> None:
    directory = Path(config["directory"])
    session = Session(**config)
    server = socket.create_server(("127.0.0.1", 0))
    (directory / "port").write_text(str(server.getsockname()[1]), encoding="utf-8")
    try:
        running = True
        while running:
            conn, _ = server.accept()
            with conn, conn.makefile("rwb") as stream:
                request = json.loads(stream.readline())
                try:
                    reply = {"ok": True, **session.handle(request)}
                    running = request.get("cmd") != "end"
                except Exception as exc:
                    reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                stream.write(json.dumps(reply).encode() + b"\n")
                stream.flush()
    finally:
        session.env.close()
        server.close()
        (directory / "port").unlink(missing_ok=True)


def start(config: dict[str, Any], *, wait: float = 900) -> None:
    """Run `serve(config)` in a background process; returns once it is listening."""

    directory = Path(config["directory"])
    port_file = directory / "port"
    if port_file.exists():
        raise SessionError("a session is open; run `vidyagym session end` first")
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("step*.png"):
        old.unlink()
    log = directory / "server.log"
    with log.open("w", encoding="utf-8") as out:
        process = subprocess.Popen(
            [sys.executable, "-m", "vidyagym.session", "serve", json.dumps(config)],
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + wait
    while not port_file.exists():
        if process.poll() is not None or time.monotonic() > deadline:
            process.kill()
            raise SessionError(
                log.read_text(encoding="utf-8")[-3000:] + "\nthe session did not start"
            )
        time.sleep(0.2)


def request(command: dict[str, Any], directory: Path = SESSION_DIR) -> dict[str, Any]:
    port_file = directory / "port"
    if not port_file.exists():
        raise SessionError("no open session; run `vidyagym session start <id>/<task>`")
    try:
        with (
            socket.create_connection(
                ("127.0.0.1", int(port_file.read_text())), timeout=600
            ) as conn,
            conn.makefile("rwb") as stream,
        ):
            stream.write(json.dumps(command).encode() + b"\n")
            stream.flush()
            reply = json.loads(stream.readline())
    except (OSError, ValueError) as exc:
        port_file.unlink(missing_ok=True)
        raise SessionError(
            f"the session process is gone ({exc}); start a new one"
        ) from exc
    if not reply.pop("ok"):
        raise SessionError(reply["error"])
    return reply


if __name__ == "__main__" and sys.argv[1:2] == ["serve"]:
    serve(json.loads(sys.argv[2]))
