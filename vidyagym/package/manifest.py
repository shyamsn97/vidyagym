"""`vidyagym.yaml`: the one config file in a generated environment package."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from vidyagym.schemas import RESOLUTION, AdapterDescriptor, Compatibility
from vidyagym.schemas import LaunchVia as LaunchVia
from vidyagym.schemas import Platform as Platform
from vidyagym.schemas import parse_resolution as parse_resolution
from vidyagym.runtime.specs import BridgeSpec, LaunchSpec

MANIFEST_NAME = "vidyagym.yaml"


def qualification_path(task: str) -> str:
    """Where a package keeps `vidyagym qualify --output` for one task, relative to its root."""

    return f"evidence/qualification/{task}.json"


class DownloadSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(description="HTTP(S) URL to fetch at install/build time.")
    sha256: str = Field(
        pattern=r"^[0-9a-fA-F]{64}$",
        description="Expected SHA-256 hex digest of the downloaded payload.",
    )
    to: str = Field(
        description="Destination path relative to the package root (file path or extraction dir).",
    )
    extract: bool = Field(
        default=False,
        description="Extract zip/tar archive into `to` (with path-traversal protection).",
    )
    strip_components: int = Field(
        default=0,
        ge=0,
        description="When extracting an archive, strip N leading path components.",
    )


class InstallStep(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_: str = Field(
        alias="from", description="Built artifact, relative to the package root."
    )
    to: str = Field(
        description="Destination directory, relative to the game directory."
    )
    platform: Platform | None = Field(
        default=None,
        description="Optional host platform filter (macos, linux, windows, or any).",
    )

    def applies_to(self, target: Platform) -> bool:
        return self.platform in (None, Platform.ANY, target)


class Manifest(BaseModel):
    """Every field is read by a specific VidyaGym command."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        pattern=r"^[a-z0-9][a-z0-9-]*$",
        description="Adapter id used by make('<id>/<task>').",
    )
    display_name: str | None = Field(
        default=None, description="Shown in generated docs."
    )
    platform: Platform = Field(
        description="What the game binary is; decides native or Proton launch."
    )
    requires: list[str] = Field(
        default_factory=list,
        description="Host tools checked by install/doctor, e.g. 'java>=21'.",
    )
    apt: list[str] = Field(
        default_factory=list,
        description="Optional Debian/Ubuntu apt packages required to build or run the bridge (auto-installed on Linux containers).",
    )
    brew: list[str] = Field(
        default_factory=list,
        description="Optional Homebrew formulae required on macOS.",
    )
    game_dir: list[str] = Field(
        default_factory=list,
        description="Candidate game install directories; '~' and $VARS are expanded.",
    )
    downloads: list[DownloadSpec] = Field(
        default_factory=list,
        description="Optional checksum-pinned external dependencies fetched by VidyaGym before build/install.",
    )
    build: list[str] | None = Field(
        default=None,
        description="Command that builds the bridge, run in the package root.",
    )
    install: list[InstallStep] | None = Field(
        default=None,
        description=(
            "Copy built artifacts into the game directory: one {from, to} step, or a list of "
            "them for mods that need several files."
        ),
    )
    launch: list[str] | None = Field(
        default=None,
        description=(
            "Command that starts the game with the bridge. Supports {game_dir}, {port}, "
            "{python}, {steam}, and {width} and {height} from window."
        ),
    )
    launch_headless: list[str] | None = Field(
        default=None,
        description=(
            "Optional command that starts the game without rendering (e.g. dedicated server or "
            "--headless); used by text/state runs when declared."
        ),
    )
    pixels: bool = Field(
        default=True,
        description=(
            "Whether the environment captures rendered frames. Set to false for headless-only "
            "environments so frame checks are skipped."
        ),
    )
    window: str = Field(
        default="1280x720",
        pattern=RESOLUTION,
        description=(
            "Game window size as WIDTHxHEIGHT; fills {width} and {height} in launch. "
            "Override it per launch with make(..., window='1920x1080') or "
            "`vidyagym host launch --window 1920x1080`."
        ),
    )
    frame: str | None = Field(
        default=None,
        pattern=RESOLUTION,
        description=(
            "Size of the pixels observation as WIDTHxHEIGHT, e.g. '320x180'; replaces the "
            "plugin's pixels shape. Override it per environment with "
            "make(..., frame='640x360'). VidyaGym captures the game window and scales it to "
            "this size; the bridge never sends frames."
        ),
    )
    launch_via: LaunchVia = Field(
        default="auto",
        description=(
            "How the launch command is started: a method from `vidyagym host methods <id>` "
            "(native, native-steam, steam, proton, proton-steam), "
            "or auto for the recommended one."
        ),
    )
    port: int = Field(ge=1, le=65535, description="TCP port the bridge listens on.")
    steam_app: int | None = Field(
        default=None,
        description=(
            "Steam app id of a Steam game (`vidyagym new --game` fills it in). It enables the "
            "*-steam launch methods, which start the right Steam client first and set "
            "SteamAppId, and the steam method, where Steam starts the game. `{steam}` in "
            "launch is the Steam executable."
        ),
    )
    compatibility: Compatibility = Field(
        default_factory=Compatibility,
        description=(
            "Verified game/source/artifact identities. Omitted in older manifests, which "
            "remain compatible but explicitly unverified."
        ),
    )
    game_writes: list[str] = Field(
        default_factory=list,
        description=(
            "Globs under the game directory the game may change at runtime and keep, e.g. "
            "'logs/*'. Everything else there, and in the game's Steam userdata and "
            "settings_dirs, is snapshotted before each launch and restored after it."
        ),
    )
    settings_dirs: list[str] = Field(
        default_factory=list,
        description=(
            "Extra folders where the game saves user settings outside the game directory "
            "(Steam userdata is found automatically); restored after each launch."
        ),
    )
    ready_timeout_s: float = Field(
        default=180,
        gt=0,
        le=600,
        description=(
            "How long to wait for cold game boot and the bridge listening after launch "
            "(max 600s; use this for slow cold boots, not reset_timeout_s)."
        ),
    )
    reset_timeout_s: float = Field(
        default=120,
        gt=0,
        le=300,
        description=(
            "Longest a single in-game reset may take once the bridge is listening "
            "(max 300s; keep tight, typically 30–120s, so a hung reset fails fast)."
        ),
    )
    step_timeout_s: float = Field(
        default=30,
        gt=0,
        le=120,
        description=(
            "Longest a bridge request may take (with timing until: ready, the wait for the "
            "game to accept input; max 120s); a slower one ends the episode."
        ),
    )
    timing: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Decision-clock settings the game needs, over VidyaGym's defaults (see "
            "docs/REAL_TIME_STEPPING.md): step_hz, speed (game-speed multiplier; 1.0 = "
            "faithful real time, requires capabilities.timescale when not 1.0), capture_at, "
            "max_overrun, until ('period' for real time, 'ready' for turn-based or animated "
            "games: a step returns once the game accepts input again, 'lockstep' for frozen "
            "tick stepping), ticks_per_step, action_buffer, frame_stack, wait_on_done, "
            "fps_cap, latency_ms, benchmark, smoothing, limits, on_violation. The host file "
            "~/.vidyagym/timing.yaml and make(..., timing=...) override it."
        ),
    )
    actions: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "How continuous actions are discretized, over VidyaGym's defaults: discretize "
            "(default true), bins (11), spacing (mu_law or uniform), mu (5.0), and axes: "
            "per-action-key overrides of bins, spacing, mu, low, high, or explicit values. "
            "make(..., actions=...) overrides it."
        ),
    )
    input: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "How actions reach the game: mode ('host' for VidyaGym's built-in OS keyboard + "
            "relative mouse yaw/pitch driver, default with STANDARD_ACTION_SPACE; 'bridge' "
            "to forward custom actions to the game bridge; 'hybrid' for both), "
            "active_controls (list of controls active in this game for qualification), "
            "mouse_counts_per_deg, invert_yaw, invert_pitch, focus_on_reset, center_cursor."
        ),
    )
    fps_cap_args: list[str] | None = Field(
        default=None,
        description=(
            "Launch arguments that cap the game's own frame rate, with {fps} for the cap, "
            "e.g. ['+fps_max', '{fps}']; used when timing.fps_cap is set. Without them "
            "VidyaGym uses DXVK's limiter under Proton, or MangoHud on Linux."
        ),
    )

    @field_validator("actions")
    @classmethod
    def _actions(cls, value: dict[str, Any]) -> dict[str, Any]:
        from vidyagym.gym.actions import ActionConfig, ActionConfigError

        try:
            ActionConfig.from_dict(value)
        except (ActionConfigError, TypeError) as exc:
            raise ValueError(str(exc)) from None
        return value

    @field_validator("input")
    @classmethod
    def _input(cls, value: dict[str, Any]) -> dict[str, Any]:
        from vidyagym.gym.input_space import InputConfig, InputConfigError

        try:
            InputConfig.from_dict(value)
        except (InputConfigError, TypeError) as exc:
            raise ValueError(str(exc)) from None
        return value

    @field_validator("install", mode="before")
    @classmethod
    def _install_steps(cls, value: Any) -> Any:
        return [value] if isinstance(value, dict) else value

    @field_validator("timing")
    @classmethod
    def _timing(cls, value: dict[str, Any]) -> dict[str, Any]:
        from vidyagym.gym.timing import Timing, TimingError

        try:
            Timing().replace(value)
        except TimingError as exc:
            raise ValueError(str(exc)) from None
        return value
    tasks: dict[str, str] = Field(
        min_length=1, description="Task id to one-line description."
    )
    verify_options: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional default make()/reset options merged into `vidyagym verify` so long-horizon "
            "environments (e.g. full multi-round matches) can verify quickly while keeping the "
            "full game as the default for `vidyagym.make()`."
        ),
    )
    notes: list[str] = Field(
        default_factory=list, description="Known limitations shown in generated docs."
    )
    troubleshooting: dict[str, str] = Field(
        default_factory=dict,
        description="Extra symptom -> fix entries rendered into INSTALLATION.md.",
    )

    @field_validator("tasks")
    @classmethod
    def _task_ids(cls, value: dict[str, str]) -> dict[str, str]:
        for task_id in value:
            if not task_id or not all(c.isalnum() or c in "-_" for c in task_id):
                raise ValueError(f"invalid task id {task_id!r}")
        return value

    _path: Path | None = None

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def root(self) -> Path:
        if self._path is None:
            raise RuntimeError("manifest was not loaded from a file")
        return self._path.parent

    def descriptor(self, version: str | None = None) -> AdapterDescriptor:
        return AdapterDescriptor(
            id=self.id,
            version=version or _distribution_version(self.id),
            display_name=self.display_name or self.id,
            tasks=self.tasks,
            timing=self.timing,
            actions=self.actions,
        )

    def game_dir_candidates(self) -> list[Path]:
        return [Path(os.path.expandvars(os.path.expanduser(p))) for p in self.game_dir]

    def find_game_dir(self) -> Path | None:
        for candidate in self.game_dir_candidates():
            if candidate.is_dir():
                return candidate
        if self.steam_app is not None:
            from vidyagym.runtime.launch.runtime import find_steam_game_dir

            return find_steam_game_dir(self.steam_app)
        return None

    def bridge_spec(self) -> BridgeSpec:
        """Project package data into the immutable bridge runtime contract."""

        return BridgeSpec(
            id=self.id,
            port=self.port,
            ready_timeout_s=self.ready_timeout_s,
            reset_timeout_s=self.reset_timeout_s,
            step_timeout_s=self.step_timeout_s,
            frame=parse_resolution(self.frame) if self.frame else None,
            input=dict(self.input),
        )

    def launch_spec(self) -> LaunchSpec:
        """Project package data into the immutable launch runtime contract."""

        return LaunchSpec(
            id=self.id,
            root=self.root if self.path is not None else Path.cwd(),
            platform=self.platform,
            command=tuple(self.launch) if self.launch else None,
            window=parse_resolution(self.window),
            port=self.port,
            steam_app=self.steam_app,
            game_dirs=tuple(self.game_dir_candidates()),
            game_writes=tuple(self.game_writes),
            settings_dirs=tuple(
                Path(os.path.expandvars(path)).expanduser() for path in self.settings_dirs
            ),
            fps_cap_args=tuple(self.fps_cap_args) if self.fps_cap_args else None,
            ready_timeout_s=self.ready_timeout_s,
            launch_via=self.launch_via,
        )


class ManifestError(ValueError):
    pass


def _distribution_version(adapter_id: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(f"vidyagym-{adapter_id}")
    except PackageNotFoundError:
        return "0.0.0"


def load_manifest(path: str | os.PathLike[str]) -> Manifest:
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / MANIFEST_NAME
    if not path.is_file():
        raise ManifestError(f"no {MANIFEST_NAME} at {path}")
    try:
        data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ManifestError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError(f"{path}: expected a mapping at the top level")
    try:
        manifest = Manifest.model_validate(data)
    except ValidationError as exc:
        raise ManifestError(f"{path}: {exc}") from exc
    manifest._path = path
    return manifest


def json_schema() -> dict[str, Any]:
    schema = Manifest.model_json_schema(by_alias=True)
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "vidyagym.yaml"
    return schema
