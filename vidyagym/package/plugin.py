"""Composition root joining package manifests, Gym plugins, and runtime operations."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym

from vidyagym.gym.contracts import GameAdapter, SimplePlugin, Task
from vidyagym.gym.env import with_frame
from vidyagym.runtime.operations import GameOperations
from vidyagym.runtime.specs import CaptureOptions, LaunchOptions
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


def plugin_from_manifest(
    manifest_path: str | Path,
    *,
    observation_space: gym.Space,
    action_space: gym.Space,
    tasks: Mapping[str, Callable[..., Task]],
    adapter: Callable[[AdapterConfig], GameAdapter] | None = None,
    noop_action: Any = None,
    probe_action: Any = None,
    probe_region: tuple[int, int, int, int] | None = None,
    probe_settle: float | None = None,
) -> SimplePlugin:
    """Assemble a plugin from package schema, Gym contracts, and bound runtime operations."""

    manifest = load_manifest(manifest_path)
    if adapter is None:
        from vidyagym.runtime.bridge.adapter import BridgeAdapter

        operations = BoundGameOperations(manifest)

        def adapter(config: AdapterConfig) -> GameAdapter:
            frame = config.options.get("frame") or manifest.frame
            return BridgeAdapter(
                manifest.bridge_spec(),
                operations,
                observation_space=with_frame(observation_space, frame),
                action_space=action_space,
                config=config,
                noop_action=noop_action,
                probe_action=probe_action,
                probe_region=probe_region,
                probe_settle=probe_settle,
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
