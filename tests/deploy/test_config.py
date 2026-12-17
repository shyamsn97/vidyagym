"""Tests for `vidyagym.deploy.config`."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from vidyagym.deploy.config import ClusterSpec, load_cluster_spec

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "vidyagym" / "deploy" / "configs"


def test_default_cluster_spec_guardrails() -> None:
    spec = ClusterSpec()
    assert spec.autostop.down is True
    assert spec.autostop.idle_minutes == 30
    assert spec.image_id.startswith("projects/")
    assert spec.bootstrap.ge_proton_version.startswith("GE-Proton")


def test_gcp_rejects_family_alias_image_id() -> None:
    with pytest.raises(ValidationError, match="projects/"):
        ClusterSpec(infra="gcp", image_id="ubuntu-2404-lts")


def test_invalid_display_resolution_rejected() -> None:
    with pytest.raises(ValidationError, match="WIDTHxHEIGHT"):
        ClusterSpec(bootstrap={"display_resolution": "1280"})


def test_load_shipped_configs() -> None:
    dev = load_cluster_spec(CONFIGS_DIR / "gcp-l4-dev.yaml")
    assert dev.name == "dev"
    assert dev.use_spot is False
    assert dev.autostop.idle_minutes == 30
    assert dev.autostop.down is True

    spot = load_cluster_spec(
        CONFIGS_DIR / "gcp-l4-spot.yaml",
        name_override="batch-1",
    )
    assert spot.name == "batch-1"
    assert spot.use_spot is True
    assert spot.autostop.idle_minutes == 10
    assert spot.autostop.down is True

    modal_dev = load_cluster_spec(CONFIGS_DIR / "modal-l4-dev.yaml")
    assert modal_dev.provider == "modal"
    assert modal_dev.accelerators == "L4:1"
    assert modal_dev.autostop.down is True
    assert modal_dev.bootstrap.vidyagym.extras == ["train"]


def test_extends_merges_yaml_layers_and_interpolates_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_VG_TOKEN", "secret-123")
    overlay = tmp_path / "custom.yaml"
    overlay.write_text(
        """
extends: modal-l4-dev.yaml
name: custom-cs2
apt: [ffmpeg]
pip: [einops]
setup:
  - echo hello
env:
  MY_TOKEN: ${TEST_VG_TOKEN}
  WITH_DEFAULT: ${UNSET_VAR:-fallback}
""",
        encoding="utf-8",
    )
    spec = load_cluster_spec(overlay)
    assert spec.name == "custom-cs2"
    assert spec.provider == "modal"
    assert spec.accelerators == "L4:1"
    assert spec.apt == ["ffmpeg"]
    assert spec.pip == ["einops"]
    assert spec.setup == ["echo hello"]
    assert spec.env == {"MY_TOKEN": "secret-123", "WITH_DEFAULT": "fallback"}

    example_codex = load_cluster_spec(
        Path(__file__).resolve().parents[2] / "examples" / "deploy" / "modal-codex.yaml"
    )
    assert example_codex.provider == "modal"
    assert any("codex" in cmd for cmd in example_codex.setup)
