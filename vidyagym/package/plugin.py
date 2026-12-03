"""Composition root joining package manifests, Gym plugins, and runtime operations."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym

from vidyagym.gym.contracts import GameAdapter, SimplePlugin, Task
from vidyagym.gym.env import with_frame
from vidyagym.gym.input_space import (
    STANDARD_ACTION_SPACE,
    STANDARD_NOOP_ACTION,
    InputConfig,
    is_standard_action_space,
)
from vidyagym.runtime.operations import GameOperations
from vidyagym.runtime.specs import (
    CaptureOptions,
    InputOptions,
    LaunchOptions,
    ReleaseInputOptions,
)
from vidyagym.schemas import AdapterConfig

from .bundle import EnvBundle
from .manifest import Manifest, load_manifest
from .package import Package


def _resolution(value: tuple[int, int] | None) -> str | None:
    return f"{value[0]}x{value[1]}" if value else None


class BoundGameOperations(GameOperations):
    """Host operations bound to one locally trusted manifest."""

    def __init__(self, manifest: Manifest):
        self.manifest = manifest

    def launch(self, options: LaunchOptions):
        host = importlib.import_module("vidyagym.runtime.host").host
        return host().launch(
            self.manifest,
            port=options.port,
            via=options.via,
            args=options.args,
            window=_resolution(options.window),
            fps_cap=options.fps_cap,
        )

    def capture(self, options: CaptureOptions):
        host = importlib.import_module("vidyagym.runtime.host").host
        return host().capture(
            self.manifest,
            port=options.port,
            shape=options.shape,
            window=_resolution(options.window),
        )

    def send_input(self, options: InputOptions):
        host = importlib.import_module("vidyagym.runtime.host").host
        return host().send_input(
            self.manifest,
            port=options.port,
            action=options.action,
            config=options.config,
            focus=options.focus,
        )

    def release_input(self, options: ReleaseInputOptions):
        host = importlib.import_module("vidyagym.runtime.host").host
        return host().release_input(
            self.manifest,
            port=options.port,
        )

    def is_running(self, port: int) -> bool:
        """Return True if an instance for this package+port is currently alive."""
        host = importlib.import_module("vidyagym.runtime.host").host
        try:
            info = host().status(f"{self.manifest.id}-{port}")
        except Exception:
            return False
        return bool(info.get("alive"))


def plugin_from_manifest(
    manifest_path: str | Path,
    *,
    observation_space: gym.Space,
    tasks: Mapping[str, Callable[..., Task]],
    action_space: gym.Space | None = None,
    adapter: Callable[[AdapterConfig], GameAdapter] | None = None,
    noop_action: Any = None,
    probe_action: Any = None,
    probe_region: tuple[int, int, int, int] | None = None,
    probe_settle: float | None = None,
) -> SimplePlugin:
    """Assemble a plugin from package schema, Gym contracts, and bound runtime operations.

    By default (`action_space=None`), every environment uses VidyaGym's canonical
    `STANDARD_ACTION_SPACE` (keyboard + mouse buttons + discretized `yaw`/`pitch`) driven by
    VidyaGym's built-in host input driver (`input.mode: host`). Pass an explicit `action_space`
    to opt into a custom action space (e.g. turn-based card/UI games or lockstep bridges), which
    defaults to `input.mode: bridge`.
    """

    manifest = load_manifest(manifest_path)
    using_default_space = action_space is None
    resolved_action_space = STANDARD_ACTION_SPACE if using_default_space else action_space
    resolved_noop = (
        dict(STANDARD_NOOP_ACTION)
        if (noop_action is None and is_standard_action_space(resolved_action_space))
        else noop_action
    )
    default_input_mode = (
        "host"
        if (using_default_space or is_standard_action_space(resolved_action_space))
        else "bridge"
    )
    resolved_input = InputConfig.from_dict(manifest.input, default_mode=default_input_mode)

    if adapter is None:
        from vidyagym.runtime.bridge.adapter import BridgeAdapter

        operations = BoundGameOperations(manifest)

        def adapter(config: AdapterConfig) -> GameAdapter:
            frame = config.options.get("frame") or manifest.frame
            return BridgeAdapter(
                manifest.bridge_spec(),
                operations,
                observation_space=with_frame(observation_space, frame),
                action_space=resolved_action_space,
                config=config,
                noop_action=resolved_noop,
                probe_action=probe_action,
                probe_region=probe_region,
                probe_settle=probe_settle,
                input_config=resolved_input,
            )

    plugin = SimplePlugin(
        manifest.descriptor(),
        adapter,
        tasks,
        bundle=EnvBundle(Package(manifest)),
    )
    plugin.manifest = manifest
    return plugin


__all__ = ["BoundGameOperations", "plugin_from_manifest"]
