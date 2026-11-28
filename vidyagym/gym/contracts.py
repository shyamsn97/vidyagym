"""The three interfaces a game integration implements."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import gymnasium as gym

from vidyagym.schemas import (
    AdapterConfig,
    AdapterDescriptor,
    BundleSnapshot,
    CreationTrace,
    DetachReport,
    GameSession,
    ModAttachment,
    ModFile,
    Observed,
    ResetResult,
    TaskResult,
    Transition,
)


@runtime_checkable
class GameAdapter(Protocol):
    """One isolated game session. The game runs live; the adapter never controls its clock.
    How it talks to the game is private.

    Optional members:
      - `noop_action`: the action that does nothing (held between episodes).
      - `probe_action` and `probe_region` (`(top, bottom, left, right)` of the frame): an
        action with an immediate visible effect there, for the latency probe; `probe_settle`
        (seconds) is how long that effect lasts.
      - `supports_fps_cap`: true if `timing.fps_cap` can be applied (bridges launch with it).
      - `snapshot() -> token` and `restore(token) -> ResetResult`, when
        `capabilities.snapshot` is claimed: save and return to a game state.
    """

    observation_space: gym.Space
    action_space: gym.Space

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> ResetResult:
        """Launch or connect if needed, then construct the requested start state while the
        game keeps running; return once it is reached."""
        ...

    def act(self, action: Any) -> int:
        """Apply `action` now and hold it until the next one; returns its sequence number
        (0 for the first action after a reset). Must not wait for the game to react."""
        ...

    def observe(
        self, *, ready_after: int | None = None, pixels: bool = True
    ) -> Observed:
        """The newest state, frame and events, without waiting for a new frame. With
        `ready_after`, wait until the game has applied that action and accepts input again
        (turn-based games). `pixels=False` may leave the frame out (polling)."""
        ...

    def close(self) -> None:
        """Release processes, sockets, and held input. Must be idempotent."""
        ...


@runtime_checkable
class Task(Protocol):
    """Start conditions, reward, and termination. Never touches the game directly.

    `evaluate` reports `success` (and optionally `progress` in [0, 1]); `describe` turns the
    game state into the text observation.

    A task may also define `legal_actions(observation) -> {id: (action, description)}`: every
    action a player could take right now, each with a one-line description. Random play in
    `qualify` then samples only legal actions, and policies such as `jev` choose among them.
    """

    id: str
    max_steps: int | None

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        """The full spec of the start state (layout, spawn, goal); the bridge builds it.

        The task owns all task data; the game side holds none.
        """
        ...

    def begin(self, initial: ResetResult) -> None:
        """Initialize episode-local state."""
        ...

    def describe(self, state: Any) -> str:
        """The text observation: what a player needs to know, in plain printable ASCII."""
        ...

    def evaluate(self, transition: Transition) -> TaskResult:
        """Compute reward and task termination from one transition. In real time
        (`until: period`) the transition shows the period in which the *previous* action was
        held; `transition.action` is that action."""
        ...


@runtime_checkable
class AdapterPlugin(Protocol):
    """Side-effect-free factory discovered through the `vidyagym.adapters` entry point.

    A plugin may also define `qualification_checks(options)`, returning extra
    `(name, check)` pairs that `vidyagym qualify` runs with the API checks.
    """

    descriptor: AdapterDescriptor

    def create_adapter(self, config: AdapterConfig) -> GameAdapter: ...

    def create_task(self, task_id: str, **kwargs: Any) -> Task: ...


@runtime_checkable
class BundleBinding(Protocol):
    """Package, mod-attachment, game-session, and provenance handle bound to a `VidyaEnv`."""

    @property
    def root(self) -> Path: ...

    @property
    def game_dir(self) -> Path | None: ...

    @property
    def mods(self) -> tuple[ModFile, ...]: ...

    @property
    def attachment(self) -> ModAttachment | None: ...

    @property
    def session(self) -> GameSession | None: ...

    @property
    def trace(self) -> CreationTrace | None: ...

    def snapshot(self) -> BundleSnapshot: ...

    def ensure_built_and_attached(self) -> tuple[ModAttachment | None, bool]: ...

    def attach(
        self,
        *,
        game_dir: str | Path | None = None,
        pip: bool = False,
        build: bool = False,
        verify: bool = False,
    ) -> ModAttachment: ...

    def detach(self, *, pip: bool = False) -> DetachReport: ...


class SimplePlugin:
    """An `AdapterPlugin` assembled from an adapter factory and task classes."""

    def __init__(
        self,
        descriptor: AdapterDescriptor,
        adapter: Callable[[AdapterConfig], GameAdapter],
        tasks: Mapping[str, Callable[..., Task]],
        *,
        bundle: BundleBinding | None = None,
    ):
        missing = set(descriptor.tasks) - set(tasks)
        extra = set(tasks) - set(descriptor.tasks)
        if missing or extra:
            raise ValueError(
                f"plugin {descriptor.id!r} task mismatch: "
                f"missing classes {sorted(missing)}, undeclared classes {sorted(extra)}"
            )
        self.descriptor = descriptor
        self._adapter = adapter
        self._tasks = dict(tasks)
        self.bundle = bundle

    def create_adapter(self, config: AdapterConfig) -> GameAdapter:
        return self._adapter(config)

    def create_task(self, task_id: str, **kwargs: Any) -> Task:
        """`kwargs` are task parameters, passed to the task class's constructor."""

        try:
            factory = self._tasks[task_id]
        except KeyError as exc:
            raise KeyError(
                f"adapter {self.descriptor.id!r} has no task {task_id!r}"
            ) from exc
        return factory(**kwargs)

    @classmethod
    def from_manifest(
        cls,
        manifest_path: Any,
        *,
        observation_space: gym.Space,
        action_space: gym.Space,
        tasks: Mapping[str, Callable[..., Task]],
        adapter: Callable[[AdapterConfig], GameAdapter] | None = None,
        noop_action: Any = None,
        probe_action: Any = None,
        probe_region: tuple[int, int, int, int] | None = None,
        probe_settle: float | None = None,
    ) -> "SimplePlugin":
        """Compatibility shim; new packages should call ``package.plugin_from_manifest``."""

        plugin_from_manifest = importlib.import_module(
            "vidyagym.package.plugin"
        ).plugin_from_manifest
        return plugin_from_manifest(
            manifest_path,
            observation_space=observation_space,
            action_space=action_space,
            tasks=tasks,
            adapter=adapter,
            noop_action=noop_action,
            probe_action=probe_action,
            probe_region=probe_region,
            probe_settle=probe_settle,
        )
