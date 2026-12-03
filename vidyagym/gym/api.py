"""Stable public API."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import gymnasium as gym

from vidyagym.gym.actions import ActionConfig, resolve_actions
from vidyagym.gym.contracts import AdapterPlugin
from vidyagym.gym.env import ObsMode, VidyaEnv
from vidyagym.gym.registry import AdapterNotFound, get_plugin, resolve_task
from vidyagym.gym.timing import ResolvedTiming, Timing, TimingError, resolve_timing
from vidyagym.schemas import AdapterConfig


def split_env_id(game: str, task: str | None = None) -> tuple[str, str | None]:
    if "/" not in game:
        return game, task
    adapter_id, shorthand = game.split("/", 1)
    if task is not None and task != shorthand:
        raise ValueError(
            "task was provided both in game and as task= with different values"
        )
    return adapter_id, shorthand


def resolve_target(
    game: str | os.PathLike[str], task: str | None = None
) -> tuple[str, str | None, AdapterPlugin]:
    raw = os.fspath(game)
    candidate = Path(raw).expanduser()
    if (candidate / "vidyagym.yaml").is_file() or (
        candidate.is_file() and candidate.name == "vidyagym.yaml"
    ):
        pkg_mod = importlib.import_module("vidyagym.package.package")
        pkg = pkg_mod.Package.load(candidate)
        plugin = pkg.plugin()
        return plugin.descriptor.id, task, plugin
    if (
        isinstance(game, str)
        and "/" in raw
        and (candidate.parent / "vidyagym.yaml").is_file()
        and not candidate.exists()
    ):
        shorthand = candidate.name
        if task is not None and task != shorthand:
            raise ValueError(
                "task was provided both in game and as task= with different values"
            )
        pkg_mod = importlib.import_module("vidyagym.package.package")
        pkg = pkg_mod.Package.load(candidate.parent)
        plugin = pkg.plugin()
        return plugin.descriptor.id, shorthand, plugin

    adapter_id, resolved_task = split_env_id(str(raw), task)
    try:
        plugin = get_plugin(adapter_id)
    except AdapterNotFound as missing_err:
        pkg_mod = importlib.import_module("vidyagym.package.package")
        try:
            pkg = pkg_mod.Package.find(adapter_id)
        except pkg_mod.PackageNotFound:
            raise missing_err from None
        plugin = pkg.plugin()
    return adapter_id, resolved_task, plugin


def make(
    game: str | os.PathLike[str],
    *,
    task: str | None = None,
    obs_mode: ObsMode = "both",
    render_mode: str | None = None,
    timing: Timing | dict[str, Any] | str | None = None,
    speed: float | None = None,
    actions: ActionConfig | dict[str, Any] | bool | None = None,
    task_kwargs: dict[str, Any] | None = None,
    record: bool | str | os.PathLike[str] = True,
    record_pixels: bool = False,
    **options: Any,
) -> gym.Env:
    """Create an environment by id (`make("sts2/combat")`) or package folder (`make("./vidyagym-sts2", task="combat")`).

    Every returned environment exposes `.mods`, `.attachment`, `.session`, `.trace`,
    `.inspect()`, `.attach()`, and `.detach()` directly (forwarded to `env.unwrapped`).
    When backed by a package whose mod is not currently installed, `reset()` builds and
    attaches the mod for the lifetime of this `env` and `close()` automatically detaches it;
    calling `env.attach()` promotes the mod attachment to persist across `close()`.
    """

    adapter_id, task, plugin = resolve_target(game, task)
    descriptor = plugin.descriptor
    task = resolve_task(plugin, task)

    resolved = resolve_timing(adapter_id, descriptor.timing, timing)
    if speed is not None:
        resolved = ResolvedTiming(
            timing=resolved.timing.replace({"speed": speed}),
            sources=(*resolved.sources, "make:speed"),
        )
    effective_options = dict(options)
    if obs_mode in ("text", "state") and not record_pixels:
        effective_options.setdefault("capture_pixels", False)
        effective_options.setdefault("headless", True)
    config = AdapterConfig(
        game=adapter_id,
        task=task,
        render_mode=render_mode,
        timing=resolved.timing.to_dict(),
        options=effective_options,
    )
    adapter = plugin.create_adapter(config)
    if resolved.timing.fps_cap is not None and not getattr(adapter, "supports_fps_cap", False):
        adapter.close()
        raise TimingError(
            f"fps_cap={resolved.timing.fps_cap:g}: adapter {adapter_id!r} cannot cap the "
            "game's frame rate"
        )
    try:
        action_config = resolve_actions(descriptor.actions, actions)
        env = VidyaEnv(
            adapter,
            plugin.create_task(task, **(task_kwargs or {})),
            config,
            capabilities=descriptor.capabilities,
            timing=resolved.timing,
            timing_sources=resolved.sources,
            bundle=getattr(plugin, "bundle", None),
        )
        from vidyagym.gym.wrappers import presentation_wrappers

        env = presentation_wrappers(
            env,
            actions=action_config,
            action_buffer=resolved.timing.action_buffer,
            reset_action_buffer=resolved.timing.reset_action_buffer,
            frame_stack=resolved.timing.frame_stack,
            obs_mode=obs_mode,
        )
    except Exception:
        adapter.close()
        raise
    if record is False:
        return env
    from vidyagym.gym.wrappers import Record, history_dir

    environment = f"{adapter_id}/{task}"
    return Record(
        env,
        history_dir(environment) if record is True else record,
        environment=environment,
        options=options,
        task_kwargs=task_kwargs,
        pixels=record_pixels,
        recorded_by="vidyagym make",
    )


def run_episodes(
    environment: str,
    *,
    episodes: int = 1,
    max_steps: int = 100,
    speed: float | None = None,
    options: dict[str, Any] | None = None,
) -> list[str]:
    """Run random-action episodes and return one summary line per episode."""
    from vidyagym.gym.rollout import Rollout

    lines: list[str] = []
    env = make(environment, speed=speed, **(options or {}))
    try:
        for seed in range(episodes):
            episode = Rollout(env).run(seed=seed, cap=max_steps)
            lines.append(
                f"episode={seed} steps={episode.steps} return={episode.ret:.6g} "
                f"terminated={episode.terminated} truncated={episode.truncated} "
                f"t={episode.info.get('t') or 0:.2f}s steps/s={episode.steps_per_s:.0f} "
                f"{episode.reason or ''}".rstrip()
            )
    finally:
        env.close()
    return lines


def save_episode_frames(
    environment: str,
    out: str | os.PathLike[str],
    *,
    steps: int = 20,
    every: int = 5,
    seed: int = 0,
    scale: int = 4,
    options: dict[str, Any] | None = None,
) -> list[Any]:
    """Save reset and random-step observation frames and return written paths."""
    from vidyagym.gym.rollout import Rollout
    from vidyagym.gym.wrappers import SaveFrames

    env = SaveFrames(make(environment, **(options or {})), out, every=every, scale=scale)
    try:
        Rollout(env).run(seed=seed, cap=steps)
    finally:
        env.close()
    return list(env.saved)
