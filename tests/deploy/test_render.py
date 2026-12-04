"""Tests for `vidyagym.deploy.bootstrap.render`."""

from pathlib import Path

import yaml

from vidyagym.deploy.bootstrap.render import (
    REMOTE_BOOTSTRAP_DIR,
    REMOTE_VIDYAGYM_SRC_DIR,
    render_yaml,
    scripts_dir,
    stage_bootstrap,
    stage_local_vidyagym,
)
from vidyagym.deploy.config import ClusterSpec


def test_all_bootstrap_scripts_present() -> None:
    root = scripts_dir()
    for fname in ("system.sh", "proton.sh", "vidyagym.sh", "display.sh", "smoke.sh", "d3dtest.c"):
        assert (root / fname).is_file(), f"missing bootstrap asset: {fname}"


def test_stage_local_vidyagym_excludes_heavy_dirs(tmp_path: Path) -> None:
    fake_repo = tmp_path / "vidyagym"
    (fake_repo / "vidyagym" / "__pycache__").mkdir(parents=True)
    (fake_repo / "vidyagym" / "__init__.py").write_text("__version__ = '0.1'\n", encoding="utf-8")
    (fake_repo / "vidyagym" / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (fake_repo / "pyproject.toml").write_text("[project]\nname='vidyagym'\n", encoding="utf-8")
    (fake_repo / "capture" / "src").mkdir(parents=True)
    (fake_repo / "capture" / "Cargo.toml").write_text("[package]\nname='capture'\n", encoding="utf-8")
    (fake_repo / "capture" / "src" / "lib.rs").write_text("// rs\n", encoding="utf-8")
    (fake_repo / "capture" / "target" / "release").mkdir(parents=True)
    (fake_repo / "capture" / "target" / "release" / "huge.bin").write_bytes(b"0" * 1024)
    (fake_repo / "examples" / "biggame").mkdir(parents=True)
    (fake_repo / "examples" / "biggame" / "data.bin").write_bytes(b"1" * 1024)
    (fake_repo / ".venv").mkdir(parents=True)

    dst = stage_local_vidyagym(fake_repo, tmp_path / "staged")
    assert (dst / "pyproject.toml").is_file()
    assert (dst / "vidyagym" / "__init__.py").is_file()
    assert not (dst / "vidyagym" / "__pycache__").exists()
    assert (dst / "capture" / "Cargo.toml").is_file()
    assert (dst / "capture" / "src" / "lib.rs").is_file()
    assert not (dst / "capture" / "target").exists()
    assert not (dst / "examples").exists()
    assert not (dst / ".venv").exists()


def test_stage_bootstrap_and_render_yaml(tmp_path: Path) -> None:
    fake_repo = tmp_path / "vidyagym"
    (fake_repo / "vidyagym").mkdir(parents=True)
    (fake_repo / "vidyagym" / "__init__.py").write_text("", encoding="utf-8")
    (fake_repo / "pyproject.toml").write_text("[project]\nname='vidyagym'\n", encoding="utf-8")

    spec = ClusterSpec(
        name="smoke-test",
        bootstrap={"vidyagym": {"mode": "local", "path": fake_repo}},
    )

    rendered = yaml.safe_load(render_yaml(spec))
    assert rendered["name"] == "vidyagym-smoke-test"
    assert rendered["resources"]["accelerators"] == "L4:1"
    assert REMOTE_BOOTSTRAP_DIR in rendered["file_mounts"]
    assert REMOTE_VIDYAGYM_SRC_DIR in rendered["file_mounts"]
    assert "system.sh" in rendered["setup"]
    assert "proton.sh" in rendered["setup"]
    assert "vidyagym.sh" in rendered["setup"]
    assert "display.sh" in rendered["setup"]

    with stage_bootstrap(spec) as staged:
        assert Path(staged.file_mounts[REMOTE_BOOTSTRAP_DIR]).is_dir()
        assert (Path(staged.file_mounts[REMOTE_VIDYAGYM_SRC_DIR]) / "pyproject.toml").is_file()
