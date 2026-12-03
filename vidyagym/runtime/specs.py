"""Immutable runtime inputs projected from package manifests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vidyagym.schemas import Platform, Resolution


@dataclass(frozen=True)
class BridgeSpec:
    id: str
    port: int
    ready_timeout_s: float
    reset_timeout_s: float
    step_timeout_s: float
    frame: Resolution | None
    input: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LaunchSpec:
    id: str
    root: Path
    platform: Platform
    command: tuple[str, ...] | None
    window: Resolution
    port: int
    steam_app: int | None
    game_dirs: tuple[Path, ...]
    game_writes: tuple[str, ...]
    settings_dirs: tuple[Path, ...]
    fps_cap_args: tuple[str, ...] | None
    ready_timeout_s: float
    launch_via: str = "auto"


@dataclass(frozen=True)
class LaunchOptions:
    port: int | None = None
    via: str | None = None
    args: tuple[str, ...] = ()
    window: Resolution | None = None
    fps_cap: float | None = None


@dataclass(frozen=True)
class CaptureOptions:
    port: int
    shape: Resolution | None = None
    window: Resolution | None = None


@dataclass(frozen=True)
class InputOptions:
    port: int
    action: dict[str, Any]
    config: dict[str, Any] = field(default_factory=dict)
    focus: bool = False


@dataclass(frozen=True)
class ReleaseInputOptions:
    port: int


__all__ = [
    "BridgeSpec",
    "CaptureOptions",
    "InputOptions",
    "LaunchOptions",
    "LaunchSpec",
    "ReleaseInputOptions",
]
