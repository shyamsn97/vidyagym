"""Stage bootstrap assets and render SkyPilot tasks/YAML from `ClusterSpec`."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from vidyagym.deploy.config import ClusterSpec

REMOTE_BOOTSTRAP_DIR = "~/.vidyagym-infra/bootstrap"
REMOTE_VIDYAGYM_SRC_DIR = "~/vidyagym-src"


def scripts_dir() -> Path:
    """Return the absolute path to the packaged bootstrap scripts directory."""

    return Path(__file__).resolve().parent / "scripts"


def bootstrap_envs(spec: ClusterSpec) -> dict[str, str]:
    """Environment variables passed into the remote bootstrap scripts."""

    b = spec.bootstrap
    v = b.vidyagym
    return {
        "NVIDIA_DRIVER_VERSION": b.nvidia_driver_version,
        "DISPLAY_RESOLUTION": b.display_resolution,
        "GE_PROTON_VERSION": b.ge_proton_version,
        "UMU_VERSION": b.umu_version,
        "INSTALL_SMOKE_DEPS": "1" if b.install_smoke_deps else "0",
        "VIDYAGYM_INSTALL_MODE": v.mode,
        "VIDYAGYM_GIT_URL": v.git_url,
        "VIDYAGYM_PIP_SPEC": v.spec,
        "VIDYAGYM_INSTALL_CAPTURE": "1" if v.install_capture else "0",
        **spec.env,
    }


def setup_command(
    bootstrap_dir: str = REMOTE_BOOTSTRAP_DIR,
    spec: ClusterSpec | None = None,
) -> str:
    """Ordered bootstrap command executed during `sky.launch` setup."""
    import shlex

    lines = [
        "set -euo pipefail",
        f"bash {bootstrap_dir}/system.sh",
        f"bash {bootstrap_dir}/proton.sh",
        f"bash {bootstrap_dir}/vidyagym.sh",
        f"bash {bootstrap_dir}/display.sh",
    ]
    if spec is not None:
        if spec.apt:
            pkgs = " ".join(shlex.quote(p) for p in spec.apt)
            lines.append(f"sudo apt-get update && sudo apt-get install -y {pkgs}")
        if spec.pip:
            pkgs = " ".join(shlex.quote(p) for p in spec.pip)
            lines.append(f"uv pip install --python ~/vidyagym-venv/bin/python {pkgs}")
        lines.extend(spec.setup)
    return "\n".join(lines)


def stage_local_vidyagym(src_root: Path, dst_root: Path) -> Path:
    """Copy only the core `vidyagym` package and `capture/` crate into `dst_root`.

    Avoids uploading `.venv/`, `.git/`, `examples/`, and macOS `capture/target/` artifacts.
    """

    src_root = src_root.expanduser().resolve()
    if not (src_root / "pyproject.toml").is_file():
        raise FileNotFoundError(
            f"vidyagym source not found at {src_root} (expected pyproject.toml)"
        )

    dst_root.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns(
        "__pycache__",
        "*.py[cod]",
        "*.so",
        "*.dylib",
        ".pytest_cache",
        ".ruff_cache",
        ".DS_Store",
    )

    for top_file in ("pyproject.toml", "README.md", "LICENSE"):
        candidate = src_root / top_file
        if candidate.is_file():
            shutil.copy2(candidate, dst_root / top_file)

    shutil.copytree(src_root / "vidyagym", dst_root / "vidyagym", ignore=ignore)

    capture_src = src_root / "capture"
    if (capture_src / "Cargo.toml").is_file():
        capture_dst = dst_root / "capture"
        capture_dst.mkdir(parents=True, exist_ok=True)
        for fname in ("Cargo.toml", "Cargo.lock", "pyproject.toml", "README.md", "LICENSE"):
            candidate = capture_src / fname
            if candidate.is_file():
                shutil.copy2(candidate, capture_dst / fname)
        if (capture_src / "src").is_dir():
            shutil.copytree(capture_src / "src", capture_dst / "src", ignore=ignore)

    return dst_root


@dataclass
class StagedBootstrap:
    """Temporary staged directories mapped into SkyPilot `file_mounts`."""

    file_mounts: dict[str, str]
    envs: dict[str, str]
    setup: str


@contextmanager
def stage_bootstrap(spec: ClusterSpec) -> Iterator[StagedBootstrap]:
    """Prepare local directories for SkyPilot `file_mounts` and clean up after launch."""

    with tempfile.TemporaryDirectory(prefix="vidyagym-infra-stage-") as tmp:
        tmp_path = Path(tmp)
        file_mounts: dict[str, str] = {
            REMOTE_BOOTSTRAP_DIR: str(scripts_dir()),
        }
        if spec.bootstrap.vidyagym.mode == "local":
            staged_vg = stage_local_vidyagym(
                spec.bootstrap.vidyagym.path,
                tmp_path / "vidyagym-src",
            )
            file_mounts[REMOTE_VIDYAGYM_SRC_DIR] = str(staged_vg)

        yield StagedBootstrap(
            file_mounts=file_mounts,
            envs=bootstrap_envs(spec),
            setup=setup_command(REMOTE_BOOTSTRAP_DIR, spec),
        )


def resources_dict(spec: ClusterSpec) -> dict[str, Any]:
    """Build a SkyPilot resources mapping from `ClusterSpec`."""

    res: dict[str, Any] = {
        "infra": spec.infra,
        "accelerators": spec.accelerators,
        "image_id": spec.image_id,
        "disk_size": spec.disk_size,
        "use_spot": spec.use_spot,
    }
    if spec.region:
        res["region"] = spec.region
    if spec.zone:
        res["zone"] = spec.zone
    return res


def render_task_dict(spec: ClusterSpec) -> dict[str, Any]:
    """Render a deterministic SkyPilot task dictionary (useful for inspection & tests)."""

    mounts: dict[str, str] = {
        REMOTE_BOOTSTRAP_DIR: str(scripts_dir()),
    }
    if spec.bootstrap.vidyagym.mode == "local":
        mounts[REMOTE_VIDYAGYM_SRC_DIR] = str(spec.bootstrap.vidyagym.path)

    return {
        "name": f"vidyagym-{spec.name}",
        "resources": resources_dict(spec),
        "envs": bootstrap_envs(spec),
        "file_mounts": mounts,
        "setup": setup_command(REMOTE_BOOTSTRAP_DIR, spec),
        "run": f"bash {REMOTE_BOOTSTRAP_DIR}/display.sh",
    }


def render_yaml(spec: ClusterSpec) -> str:
    """Render a human-readable SkyPilot YAML representation of `spec`."""

    return yaml.safe_dump(render_task_dict(spec), sort_keys=False)
