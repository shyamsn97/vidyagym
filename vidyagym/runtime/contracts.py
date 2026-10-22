"""The three interfaces a game integration implements."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

import gymnasium as gym

from vidyagym.schemas import (
    AdapterConfig,
    AdapterDescriptor,
    ResetResult,
    TaskResult,
    Transition,
)


@runtime_checkable
class GameAdapter(Protocol):
    """One isolated game session. How it talks to the game is private.

    Optional members used by qualification:
      - `noop_action`: the action that does nothing.
      - `snapshot() -> token` and `restore(token) -> ResetResult`, when
        `capabilities.snapshot` is claimed: save and return to an exact game state.
    """

    observation_space: gym.Space
    action_space: gym.Space

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> ResetResult:
        """Launch or connect if needed, then construct the requested start state."""
        ...

    def step(self, action: Any) -> Transition:
        """Apply exactly one action and return the state after it completed."""
        ...

    def close(self) -> None:
        """Release processes, sockets, and held input. Must be idempotent."""
        ...


@runtime_checkable
class Task(Protocol):
    """Start conditions, reward, and termination. Never touches the game directly.

    `evaluate` reports `success` (and optionally `progress` in [0, 1]); `describe` turns the
    game state into the text observation.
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
        """Compute reward and task termination from one transition."""
        ...


@runtime_checkable
class AdapterPlugin(Protocol):
    """Side-effect-free factory discovered through the `vidyagym.adapters` entry point."""

    descriptor: AdapterDescriptor

    def create_adapter(self, config: AdapterConfig) -> GameAdapter: ...

    def create_task(self, task_id: str, **kwargs: Any) -> Task: ...


class SimplePlugin:
    """An `AdapterPlugin` assembled from an adapter factory and task classes."""

    def __init__(
        self,
        descriptor: AdapterDescriptor,
        adapter: Callable[[AdapterConfig], GameAdapter],
        tasks: Mapping[str, Callable[..., Task]],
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
    ) -> "SimplePlugin":
        """Build a plugin whose id, tasks, and bridge settings come from `vidyagym.yaml`.

        Without `adapter`, the core `BridgeAdapter` speaks the bridge protocol to the game.
        `noop_action` is the action that does nothing, used by qualification.
        """

        from vidyagym.package.manifest import load_manifest

        manifest = load_manifest(manifest_path)
        if adapter is None:
            from vidyagym.bridge.adapter import BridgeAdapter

            def adapter(config: AdapterConfig) -> GameAdapter:
                return BridgeAdapter(
                    manifest,
                    observation_space=observation_space,
                    action_space=action_space,
                    config=config,
                    noop_action=noop_action,
                )

        return cls(manifest.descriptor(), adapter, tasks)
