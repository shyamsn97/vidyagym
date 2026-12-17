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
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gymnasium import spaces

from vidyagym.gym.codec import from_wire, to_wire
from vidyagym.gym.rollout import Episode, Rollout, reward_terms, write_png
from vidyagym.gym.traces.format import agent_pixels, first_pixels
from vidyagym.gym.wrappers import Record, next_record_path

SESSION_DIR = Path(".vidyagym/session")


def _version_module():
    return importlib.import_module("vidyagym.package.package")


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


def _named_state(state: Any, names: Any) -> dict[str, Any] | None:
    """Never guess labels or silently truncate a vector with out-of-date metadata."""
    if isinstance(state, dict):
        return state
    if (
        isinstance(state, list) and isinstance(names, (tuple, list))
        and len(names) == len(state) and all(isinstance(n, str) and n for n in names)
        and len(set(names)) == len(names)
    ):
        return dict(zip(names, state))
    return None


def _action_space(space: Any) -> Any:
    """Keep the wire action's nesting, with Gym's range/shape descriptions at the leaves."""
    if isinstance(space, spaces.Dict):
        return {key: _action_space(sub) for key, sub in space.spaces.items()}
    if isinstance(space, spaces.Tuple):
        return [_action_space(sub) for sub in space.spaces]
    return str(space)


def _field(info: dict, key: str, agents: tuple[str, ...]) -> Any:
    """Read only the requested field, including adapter reset and agent-specific info."""
    common = info.get("__common__", {})
    by_agent = {}
    for source in (common, info, common.get("reset"), info.get("reset")):
        if not isinstance(source, dict):
            continue
        if key in source:
            return source[key]
        for aid in agents:
            entry = source.get(aid)
            if not isinstance(entry, dict):
                continue
            if key not in entry:
                entry = entry.get("reset")
            if isinstance(entry, dict) and key in entry:
                by_agent[aid] = entry[key]
    return by_agent or None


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
        speed: float | None = None,
    ):
        from vidyagym._version import __version__

        self.environment = environment
        self.record = Path(record)
        self.directory = Path(directory)
        self.recorded_by = f"vidyagym {label} {__version__}"
        self.options = options
        self.speed = speed
        self.code = code_version(environment)
        self.env = self._make()
        self.rollout = Rollout(self.env)
        self._begin(seed)

    def _make(self) -> Record:
        from vidyagym.gym.api import make

        return Record(
            make(self.environment, record=False, speed=self.speed, **self.options),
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
        self._repeat: dict[str, Any] | None = None
        raw = self.env.unwrapped
        self._agents = tuple(getattr(raw, "agents", ()) or ())
        self._names = _field(self.rollout.info, "state_names", self._agents)
        for source in (raw, getattr(raw, "adapter", None), getattr(raw, "task", None)):
            if self._names is None:
                self._names = getattr(source, "state_names", None)
        self._actions = {
            "space": _action_space(self.env.action_space),
            "noop": self._noop(),
            "active_controls": list(getattr(raw, "active_controls", ()) or ()),
        }
        action_map = getattr(self.env, "action_map", None)
        if getattr(action_map, "tables", None):
            self._actions["tables"] = action_map.tables

    def _noop(self) -> Any:
        # Use the wrapped env's no-op in its own (possibly discretized) action space.
        try:
            return to_wire(self.env.get_wrapper_attr("noop_action"))
        except AttributeError:
            return to_wire(getattr(self.env.unwrapped, "noop_action", None))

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
            return self._reply(0.0, debug=request.get("debug") is True)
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
        if self.episode.done:
            raise SessionError(
                "the episode has ended; `vidyagym session reset` for another attempt, "
                "or `vidyagym session end`"
            )
        if repeat < 1:
            raise SessionError("repeat must be at least 1")
        # Accept the original single-player CLI shorthand as well as agent-keyed actions.
        space = self.env.action_space
        if len(self._agents) == 1 and isinstance(space, spaces.Dict) and self._agents[0] in space.spaces:
            aid = self._agents[0]
            if not isinstance(action, dict) or (action and aid not in action):
                action = {aid: action}
        noop = self._noop()
        if isinstance(action, dict) and isinstance(noop, dict):
            action = {**noop, **action}
            for aid in self._agents:
                if isinstance(noop.get(aid), dict) and isinstance(action.get(aid), dict):
                    action[aid] = {**noop[aid], **action[aid]}
        parsed = from_wire(action, space, "action")
        episode = self.episode
        start = episode.steps
        terms, returns = Counter(), Counter()
        events = []
        total = 0.0
        for _ in range(repeat):
            total += self.rollout.step(parsed)
            terms.update(reward_terms(episode.info))
            returns.update(episode.last_agent_rewards)
            events.extend(to_wire(episode.info.get("events") or []))
            if episode.done:
                break
        self._repeat = {
            "steps": episode.steps - start,
            "reward": total,
            "reward_terms": dict(terms),
            "agent_returns": dict(returns),
            "events": events,
        }
        return self._reply(total)

    def _view(self) -> dict[str, Any]:
        """Project the cached observation only. Keep single-player replies flat."""
        observation = self.rollout.observation
        names = _field(self.rollout.info, "state_names", self._agents)
        if names is None:
            names = self._names
        if not isinstance(observation, dict):
            if isinstance(observation, str):
                observation = {"text": observation}
            elif first_pixels(observation) is not None:
                observation = {"pixels": observation}
            else:
                observation = {"state": observation}
        views = {aid: view for aid, view in observation.items() if isinstance(view, dict)}
        if not views or {"state", "text", "pixels"}.intersection(observation):
            views = {"": observation}
        states = {aid: to_wire(view.get("state")) for aid, view in views.items()}
        texts = {aid: view.get("text") for aid, view in views.items()}
        named = {
            aid: _named_state(state, names.get(aid) if isinstance(names, dict) else names)
            for aid, state in states.items()
        }
        if len(views) == 1:
            aid = next(iter(views))
            return {"state": states[aid], "text": texts[aid], "named_state": named[aid]}
        return {"state": states, "text": texts, "named_state": named}

    def _screenshots(self) -> dict[str, Any]:
        observation = self.rollout.observation
        stem = f"step{self.episode.steps:04d}"
        frames = {}
        for index, (aid, pixels) in enumerate(agent_pixels(observation).items()):
            suffix = f"-{index}" if index else ""
            path = write_png(self.directory / f"{stem}{suffix}.png", pixels)
            frames[aid] = str(path.resolve())
        if frames:
            return {"frame": next(iter(frames.values())), "frames": frames}
        pixels = first_pixels(observation)
        frame = write_png(self.directory / f"{stem}.png", pixels) if pixels is not None else None
        return {"frame": str(frame.resolve()) if frame else None}

    def _reply(self, reward: float, *, debug: bool = False) -> dict[str, Any]:
        """`reward` is for this request; status retains the last step and repeat separately."""
        episode, info = self.episode, self.rollout.info
        actions = dict(self._actions)
        for key in ("legal_actions", "action_mask"):
            value = _field(info, key, self._agents)
            if value is not None:
                actions[key] = value
        reply = {
            "step": episode.steps,
            "reward": reward,
            "last_reward": episode.rewards[-1] if episode.steps else None,
            "last_agent_rewards": episode.last_agent_rewards,
            "reward_terms": reward_terms(episode.info),
            "events": _field(info, "events", self._agents) or [],
            "progress": _field(info, "progress", self._agents),
            "repeat": self._repeat,
            "total": episode.ret,
            "reward_term_totals": episode.reward_term_totals,
            "agent_returns": episode.agent_returns,
            "done": episode.done,
            "success": episode.success,
            "reason": episode.reason,
            "actions": actions,
            **self._view(),
            **self._screenshots(),
        }
        if debug:
            privileged = _field(info, "privileged", self._agents)
            if privileged is not None:
                reply["debug"] = {"privileged": privileged}
        return to_wire(reply)


def runs_dir(environment: str) -> Path:
    """Where agent runs of `environment` are recorded and where `qualify` reads them."""

    return package_root(environment) / "evidence" / "runs"


def _forget_package(environment: str) -> None:
    """Drop the package's modules so the next make() imports the edited code."""

    top = _task_module(environment).__name__.split(".")[0]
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
    from vidyagym.gym.evidence import RunStore

    loaded, skipped = RunStore(directory).load(environment, code=code, options=options)
    return [run.to_record() for run in loaded], skipped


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


def _compact(value: Any, limit: int = 160) -> str:
    if isinstance(value, dict):
        value = {k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in value.items()}
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.splitlines())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def format_reply(reply: dict[str, Any]) -> list[str]:
    """Format an observe/step/reset session reply for human output."""
    if "text" not in reply:
        return []
    end = f"   END {reply['reason']} success={reply['success']}" if reply["done"] else ""
    repeat = reply.get("repeat")
    reward = f"reward {reply['reward']:+.4g}"
    if reply.get("last_reward") is not None:
        reward = f"last reward {reply['last_reward']:+.4g}"
    if repeat and repeat["steps"] > 1:
        reward += f"   repeat ×{repeat['steps']} {repeat['reward']:+.4g}"
    lines = [f"step {reply['step']}   {reward}   total {reply['total']:.4g}{end}"]
    if reply.get("progress") is not None:
        lines.append(f"progress: {_compact(reply['progress'])}")
    if reply["text"]:
        lines.append(f"text:  {_compact(reply['text'])}")
    if reply["state"] is not None:
        named = reply.get("named_state")
        if isinstance(reply["text"], dict) and named:
            named = {aid: labels or reply["state"][aid] for aid, labels in named.items()}
        lines.append(f"state: {_compact(named or reply['state'])}")
    if actions := reply.get("actions"):
        choices = actions.get("legal_actions", actions["active_controls"] or actions["space"])
        lines.append(f"actions: {_compact(choices)}")
    if events := (repeat or {}).get("events") or reply.get("events"):
        kinds = Counter(e.get("kind", "?") if isinstance(e, dict) else str(e) for e in events)
        summary = ", ".join(f"{kind} ×{n}" if n > 1 else kind for kind, n in kinds.items())
        lines.append(f"events: {_compact(summary)}")
    if reply.get("reward_term_totals"):
        lines.append(f"terms (last): {_compact(reply['reward_terms'])}")
        if repeat and repeat["steps"] > 1:
            lines.append(f"terms (repeat): {_compact(repeat['reward_terms'])}")
        lines.append(f"terms (episode): {_compact(reply['reward_term_totals'])}")
    if reply["frame"]:
        lines.append(f"frame: {reply['frame']}")
    return lines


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
    speed: float | None = None,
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
        speed=speed,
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
