"""Typed configuration schemas and composable YAML loader for `vidyagym deploy`."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

DEFAULT_GCP_UBUNTU_2404_IMAGE = (
    "projects/ubuntu-os-cloud/global/images/ubuntu-2404-noble-amd64-v20261105"
)
DEFAULT_BAKED_IMAGE_FAMILY = "vidyagym-l4-ubuntu2404"
DEFAULT_GE_PROTON_VERSION = "GE-Proton11-14"
DEFAULT_UMU_VERSION = "1.4.4"
BUNDLED_CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _default_local_repo() -> Path:
    """Detect the local VidyaGym checkout root when running from source."""
    candidate = Path(__file__).resolve().parents[2]
    return candidate if (candidate / "pyproject.toml").is_file() else Path.cwd()


class AutostopConfig(BaseModel):
    """Automatic cluster teardown/stop policy to prevent runaway GPU spend."""

    idle_minutes: int = Field(default=30, ge=1)
    down: bool = Field(
        default=True,
        description="Terminate the VM on autostop rather than stop-only (avoids idle disk charges).",
    )


class VidyagymSource(BaseModel):
    """Where remote VMs install core `vidyagym` and `vidyagym-capture` from."""

    mode: Literal["local", "git", "pypi"] = "local"
    path: Path = Field(default_factory=_default_local_repo)
    git_url: str = "git+https://github.com/shyamsn97/vidyagym.git"
    spec: str = "vidyagym"
    extras: list[str] = Field(default_factory=lambda: ["train"])
    install_capture: bool = True

    @model_validator(mode="after")
    def _expand_path(self) -> VidyagymSource:
        self.path = self.path.expanduser()
        return self


class BootstrapConfig(BaseModel):
    """VM provisioning parameters for GPU drivers, headless Xorg, Proton, and VidyaGym."""

    nvidia_driver_version: str = "580"
    display_resolution: str = "1920x1080"
    ge_proton_version: str = DEFAULT_GE_PROTON_VERSION
    umu_version: str = DEFAULT_UMU_VERSION
    install_smoke_deps: bool = True
    vidyagym: VidyagymSource = Field(default_factory=VidyagymSource)

    @model_validator(mode="after")
    def _validate_resolution(self) -> BootstrapConfig:
        parts = self.display_resolution.lower().split("x")
        if len(parts) != 2 or not all(p.isdigit() and int(p) > 0 for p in parts):
            raise ValueError(
                f"display_resolution must be WIDTHxHEIGHT (e.g. 1280x720), got {self.display_resolution!r}"
            )
        return self


class SteamConfig(BaseModel):
    """Steam revocable-token auth & optional private GCS depot cache settings."""

    auth_dir: Path = Path("~/.vidyagym/steam")
    bin_dir: Path = Path("~/.vidyagym/bin")
    depot_downloader_version: str = "3.4.0"
    gcs_cache_bucket: str | None = None

    @model_validator(mode="after")
    def _expand_paths(self) -> SteamConfig:
        self.auth_dir = self.auth_dir.expanduser()
        self.bin_dir = self.bin_dir.expanduser()
        return self


class ClusterSpec(BaseModel):
    """Declarative specification for provisioning a cloud GPU host."""

    name: str = "dev"
    provider: Literal["skypilot", "modal"] = "skypilot"
    infra: str = "gcp"
    project: str | None = None
    accelerators: str = "L4:1"
    image_id: str = DEFAULT_GCP_UBUNTU_2404_IMAGE
    baked_image_family: str = DEFAULT_BAKED_IMAGE_FAMILY
    disk_size: int = Field(default=100, ge=30)
    use_spot: bool = False
    region: str | None = None
    zone: str | None = None
    retry_until_up: bool = False
    autostop: AutostopConfig = Field(default_factory=AutostopConfig)
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)

    # Declarative machine-setup layers applied on top of the cached base image:
    apt: list[str] = Field(default_factory=list)
    pip: list[str] = Field(default_factory=list)
    setup: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("setup", mode="before")
    @classmethod
    def _coerce_setup(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        return [str(v) for v in value if str(v).strip()]

    @field_validator("env", mode="before")
    @classmethod
    def _interpolate_env(cls, value: Any) -> dict[str, str]:
        if not value:
            return {}
        out: dict[str, str] = {}
        for k, v in dict(value).items():
            raw = str(v)
            expanded = _ENV_PATTERN.sub(
                lambda m: os.environ.get(m.group(1), m.group(2) or ""),
                raw,
            )
            if expanded:
                out[str(k)] = expanded
        return out

    @model_validator(mode="after")
    def _validate_gcp_image(self) -> ClusterSpec:
        cloud = self.infra.split("/", 1)[0].lower()
        if self.provider == "skypilot" and cloud == "gcp" and not self.image_id.startswith("projects/"):
            raise ValueError(
                "GCP image_id must be an explicit image path starting with 'projects/' "
                "(SkyPilot does not resolve GCP image family aliases). "
                f"Got {self.image_id!r}."
            )
        return self


class InfraConfig(BaseModel):
    """Top-level configuration wrapper."""

    cluster: ClusterSpec = Field(default_factory=ClusterSpec)
    steam: SteamConfig = Field(default_factory=SteamConfig)


_APPEND_LIST_KEYS = {"apt", "pip", "setup"}


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        elif k in _APPEND_LIST_KEYS:
            left = merged.get(k) or []
            if isinstance(left, str):
                left = [left]
            right = [v] if isinstance(v, str) else list(v or [])
            merged[k] = [*left, *right]
        else:
            merged[k] = v
    return merged


def _resolve_extends_path(parent_ref: str, current_file: Path) -> Path:
    p = Path(parent_ref).expanduser()
    if p.is_absolute() and p.is_file():
        return p
    rel = (current_file.parent / p).resolve()
    if rel.is_file():
        return rel
    bundled = (BUNDLED_CONFIGS_DIR / p).resolve()
    if bundled.is_file():
        return bundled
    raise FileNotFoundError(f"Extended config {parent_ref!r} not found (from {current_file})")


def _load_merged_yaml(config_path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = config_path.expanduser().resolve()
    visited = set(seen or ())
    if resolved in visited:
        raise ValueError(f"Circular `extends` reference involving {resolved}")
    visited.add(resolved)

    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {resolved}, got {type(raw).__name__}")
    data = dict(raw["cluster"] if "cluster" in raw and isinstance(raw["cluster"], dict) else raw)
    parent_ref = data.pop("extends", None)
    if parent_ref:
        parent_data = _load_merged_yaml(_resolve_extends_path(str(parent_ref), resolved), visited)
        return _deep_merge(parent_data, data)
    return data


def load_cluster_spec(
    path: Path | str,
    *,
    name_override: str | None = None,
    use_spot_override: bool | None = None,
) -> ClusterSpec:
    """Load a `ClusterSpec` from YAML, resolving optional `extends:` base configs."""
    data = _load_merged_yaml(Path(path))
    spec = ClusterSpec.model_validate(data)
    updates: dict[str, object] = {}
    if name_override is not None:
        updates["name"] = name_override
    if use_spot_override is not None:
        updates["use_spot"] = use_spot_override
    if updates:
        spec = spec.model_copy(update=updates)
    return spec
