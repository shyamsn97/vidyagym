"""Play sessions: keep one environment open so an agent can play it one command at a time.

`vidyagym session start` spawns `python -m vidyagym.session serve <config>`, which makes the
environment, resets it, and answers JSON-line requests on a localhost port. Every step is
recorded by this process; `session reset` and `session end` write the recording that
`vidyagym qualify` reads, so every attempt is kept. A recording carries its timed trace, which
`vidyagym trace verify` checks. The game stays running after `end`.
"""

from __future__ import annotations

import json
import importlib
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vidyagym.integrity import sha256_file
from vidyagym.gym.rollout import Episode, Rollout, write_png
from vidyagym.gym.wrappers import RUN_LOG, Record, next_record_path

SESSION_DIR = Path(".vidyagym/session")


def _version_module():
    return importlib.import_module("vidyagym.package.version")


def code_version(env_id: str) -> str:
    return _version_module().code_version(env_id)


def package_root(env_id: str) -> Path:
    return _version_module().package_root(env_id)


def _task_module(env_id: str):
    return _version_module().task_module(env_id)


class SessionError(RuntimeError):
    pass


def load_plan(path: Path) -> list[dict[str, Any]]:
    """A `vidyagym play` plan: a JSON list of `{"action": ..., "repeat": N}` segments,
    or an existing recording JSON (`evidence/runs/*.json`) with an `"actions"` list."""

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("actions"), list):
        segments = [{"action": action, "repeat": 1} for action in data["actions"]]
    elif isinstance(data, list):
        segments = data
    else:
        raise SessionError("plan must be a JSON list of segments or a recording with 'actions'")
    if not segments or any(int(s.get("repeat", 1)) < 1 for s in segments):
        raise SessionError("plan needs at least one segment, each with repeat >= 1")
    return segments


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
        from vidyagym._version import __version__

        self.environment = environment
        self.record = Path(record)
        self.directory = Path(directory)
        self.recorded_by = f"vidyagym {label} {__version__}"
        self.options = options
        self.code = code_version(environment)
        self.env = self._make()
        self.rollout = Rollout(self.env)
        self._begin(seed)

    def _make(self) -> Record:
        from vidyagym.gym.api import make

        return Record(
            make(self.environment, record=False, **self.options),
            self.record.parent,
            environment=self.environment,
            code=self.code,
            options=self.options,
            task_kwargs=self.options.get("task_kwargs"),
            pixels=True,
            recorded_by=self.recorded_by,
        )

    def _rebuild(self, options: dict[str, Any]) -> bool:
        """Remake the environment with new options or changed package code; the game stays up."""

        code = code_version(self.environment)
        options = {**self.options, **options}
        if code == self.code and options == self.options:
            return False
        self._release()
        if code != self.code:
            _forget_package(self.environment)
        self.code, self.options = code_version(self.environment), options
        self.env = self._make()
        self.rollout = Rollout(self.env)
        return True

    def _release(self) -> None:
        adapter = getattr(self.env.unwrapped, "adapter", None)
        detach = getattr(adapter, "detach", None)
        if callable(detach):
            detach()
        self.env.close()

    def _begin(self, seed: int) -> None:
        self.seed = seed
        self.env.path = self.record
        self._saved = len(self.env.saved)
        self.rollout.reset(seed, policy="agent")

    def _save(self) -> Path | None:
        """Save the episode (if `Record` has not already, at its end); returns its file."""

        self.env.save()
        return self.env.saved[-1] if len(self.env.saved) > self._saved else None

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
            saved = self._save()
            rebuilt = self._rebuild(request.get("options") or {})
            seed = request.get("seed")
            seed = self.seed if seed is None else int(seed)
            self.record = next_record_path(self.record.parent, self.environment, seed)
            self._begin(seed)
            return {
                **self._reply(0.0),
                "saved": str(saved) if saved else None,
                "rebuilt": rebuilt,
            }
        if command == "end":
            record = self._save()
            self._release()
            return {"record": str(record) if record else None}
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
        record = self.handle({"cmd": "end"})["record"]
        if record is None:
            raise SessionError("nothing was played, so nothing was recorded")
        return Path(record)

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
        record = self.handle({"cmd": "end"})["record"]
        if record:
            saved.append(Path(record))
        return saved

    def _step(self, action: Any, repeat: int) -> dict[str, Any]:
        from vidyagym.gym.codec import from_wire, to_wire

        if self.episode.done:
            raise SessionError(
                "the episode has ended; `vidyagym session reset` for another attempt, "
                "or `vidyagym session end`"
            )
        if repeat < 1:
            raise SessionError("repeat must be at least 1")
        # The wrapped env's no-op, in its own (possibly discretized) action space.
        try:
            noop = self.env.get_wrapper_attr("noop_action")
        except AttributeError:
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
        from vidyagym.gym.codec import to_wire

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


def runs_dir(environment: str) -> Path:
    """Where agent runs of `environment` are recorded and where `qualify` reads them."""

    return package_root(environment) / "evidence" / "runs"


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
        elif sha256_file(file) != entry["sha256"]:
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
            [sys.executable, "-m", "vidyagym.gym.session", "serve", json.dumps(config)],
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


def format_reply(reply: dict[str, Any]) -> list[str]:
    """Format an observe/step/reset session reply for human output."""
    if "text" not in reply:
        return []
    end = f"   END {reply['reason']} success={reply['success']}" if reply["done"] else ""
    return [
        f"step {reply['step']}   reward {reply['reward']:+.4g}   total {reply['total']:.4g}{end}",
        f"text:  {reply['text']}",
        f"state: {json.dumps(reply['state'])}",
        f"frame: {reply['frame']}",
    ]


def open_session(
    environment: str,
    *,
    seed: int = 0,
    record: Path | None = None,
    wait: float = 900,
    options: dict[str, Any] | None = None,
) -> str:
    """Start a background session and return its recording path."""
    record_path = str(record or next_record_path(runs_dir(environment), environment, seed))
    start(
        {
            "environment": environment,
            "seed": seed,
            "record": record_path,
            "options": options or {},
            "directory": str(SESSION_DIR),
        },
        wait=wait,
    )
    return record_path


def play_environment(
    environment: str,
    *,
    policy: str | None = None,
    plan: Path | None = None,
    seed: int = 0,
    episodes: int = 1,
    max_steps: int | None = None,
    record: Path | None = None,
    options: dict[str, Any] | None = None,
    echo: Callable[[str], None] = lambda _line: None,
) -> list[str]:
    """Play an environment with a policy or fixed action plan and return saved trace paths."""
    import tempfile
    from vidyagym.gym.policies import load_policy

    if (policy is None) == (plan is None):
        raise ValueError("pass exactly one of --policy or --plan")
    segments = load_plan(plan) if plan is not None else None
    session = Session(
        environment,
        seed,
        str(record or next_record_path(runs_dir(environment), environment, seed)),
        options or {},
        tempfile.mkdtemp(prefix="vidyagym-play-"),
        label="play",
    )
    try:
        if segments is not None:
            paths = [session.play(segments, echo)]
            echo(f"success={session.episode.success} return={session.episode.ret:.4g}")
            return paths
        act = load_policy(policy or "", session.env)
        return session.run_policy(act, episodes=episodes, max_steps=max_steps, echo=echo)
    finally:
        session.env.close()


if __name__ == "__main__" and sys.argv[1:2] == ["serve"]:
    serve(json.loads(sys.argv[2]))
