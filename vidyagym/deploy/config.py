"""Typed configuration schemas for `vidyagym-infra`."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_GCP_UBUNTU_2404_IMAGE = (
    "projects/ubuntu-os-cloud/global/images/ubuntu-2404-noble-amd64-v20261105"
)
DEFAULT_BAKED_IMAGE_FAMILY = "vidyagym-l4-ubuntu2404"
DEFAULT_GE_PROTON_VERSION = "GE-Proton11-14"
DEFAULT_UMU_VERSION = "1.4.4"
DEFAULT_VIDYAGYM_LOCAL_PATH = Path("/Users/shyam/Code/vidyagym")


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
    path: Path = DEFAULT_VIDYAGYM_LOCAL_PATH
    git_url: str = "git+https://github.com/shyamsn97/vidyagym.git"
    spec: str = "vidyagym"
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
    """Steam revocable-token auth & optional private GCS depot cache settings.

    Shares `~/.vidyagym/steam` and `~/.vidyagym/bin` with core `vidyagym steam` so logging in
    once via `vidyagym steam login` works for both local and remote (`vg-infra`) workflows.
    """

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
    """Full specification for provisioning a cloud GPU VM."""

    name: str = "dev"
    provider: Literal["skypilot", "modal", "gcp-windows"] = "skypilot"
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


def load_cluster_spec(
    path: Path | str,
    *,
    name_override: str | None = None,
    use_spot_override: bool | None = None,
) -> ClusterSpec:
    """Load a `ClusterSpec` from a YAML config file."""

    config_path = Path(path).expanduser()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}, got {type(raw).__name__}")
    data = raw["cluster"] if "cluster" in raw and isinstance(raw["cluster"], dict) else raw
    spec = ClusterSpec.model_validate(data)
    updates: dict[str, object] = {}
    if name_override is not None:
        updates["name"] = name_override
    if use_spot_override is not None:
        updates["use_spot"] = use_spot_override
    if updates:
        spec = spec.model_copy(update=updates)
    return spec
