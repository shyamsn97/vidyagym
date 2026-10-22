"""`vidyagym.yaml`: the one config file in a generated environment package."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from vidyagym.schemas import AdapterDescriptor

MANIFEST_NAME = "vidyagym.yaml"


class Platform(StrEnum):
    ANY = "any"
    WINDOWS = "windows"
    MACOS = "macos"
    LINUX = "linux"


class InstallStep(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_: str = Field(
        alias="from", description="Built artifact, relative to the package root."
    )
    to: str = Field(
        description="Destination directory, relative to the game directory."
    )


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
        description="What the game binary is; decides native, CrossOver, or Proton launch."
    )
    requires: list[str] = Field(
        default_factory=list,
        description="Host tools checked by install/doctor, e.g. 'java>=21'.",
    )
    game_dir: list[str] = Field(
        default_factory=list,
        description="Candidate game install directories; '~' and $VARS are expanded.",
    )
    build: list[str] | None = Field(
        default=None,
        description="Command that builds the bridge, run in the package root.",
    )
    install: InstallStep | None = Field(
        default=None, description="Copy a built artifact into the game directory."
    )
    launch: list[str] | None = Field(
        default=None,
        description="Command that starts the game with the bridge. Supports {game_dir} and {port}.",
    )
    port: int = Field(ge=1, le=65535, description="TCP port the bridge listens on.")
    ready_timeout_s: float = Field(
        default=180, gt=0, description="How long to wait for the bridge after launch."
    )
    tasks: dict[str, str] = Field(
        min_length=1, description="Task id to one-line description."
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
        )

    def game_dir_candidates(self) -> list[Path]:
        return [Path(os.path.expandvars(os.path.expanduser(p))) for p in self.game_dir]

    def find_game_dir(self) -> Path | None:
        for candidate in self.game_dir_candidates():
            if candidate.is_dir():
                return candidate
        return None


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
