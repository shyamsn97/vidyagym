"""Pluggable coding-agent harnesses, SkillBundle auto-refresh, plugin manifests, and `vidyagym build`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vidyagym.builder.harnesses import (
    MANIFEST_FILE,
    ClaudeCodeHarness,
    CodexHarness,
    CursorHarness,
    HarnessNotFound,
    PiHarness,
    RunSpec,
    default_skill_bundle,
    get_harness,
    list_harnesses,
    resolve_harnesses,
)
from vidyagym.builder.skill_resources import install_skills
from vidyagym.builder.workspace import WorkspaceBuilder
from vidyagym.cli import app

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_plugin_and_marketplace_manifests_are_valid():
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    marketplace = json.loads(
        (ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8")
    )
    assert plugin["name"] == "vidyagym"
    assert marketplace["name"] == "vidyagym"
    assert marketplace["plugins"][0]["name"] == "vidyagym"
    for rel in plugin["skills"]:
        skill_root = (ROOT / rel).resolve()
        assert skill_root.is_dir(), rel
        assert any((p / "SKILL.md").is_file() for p in skill_root.iterdir())


def test_default_skill_bundle_combines_vidyagym_and_vendored_skills():
    bundle = default_skill_bundle(include_vendor=True)
    names = {s.name for s in bundle.skills}
    assert "build-learning-environment" in names
    assert "game-recon" in names
    assert "reverse-engineering" in names


def test_skill_bundle_auto_refreshes_when_stale_and_guards_fresh(tmp_path):
    bundle = default_skill_bundle(include_vendor=True)
    target = tmp_path / "skills"
    written = bundle.sync(target)
    assert written and not bundle.is_stale(target)

    # Fresh install refuses to overwrite without force.
    with pytest.raises(FileExistsError):
        bundle.sync(target, force=False)

    # Stale version manifest refreshes automatically without force.
    manifest_path = target / MANIFEST_FILE
    stale = json.loads(manifest_path.read_text(encoding="utf-8"))
    stale["vendor_revision"] = "outdated"
    manifest_path.write_text(json.dumps(stale), encoding="utf-8")
    assert bundle.is_stale(target)
    bundle.sync(target, force=False)
    assert not bundle.is_stale(target)


def test_harness_registry_and_commands(tmp_path):
    names = {h.name for h in list_harnesses()}
    assert {"claude", "codex", "pi", "cursor"} <= names
    assert isinstance(get_harness("pi"), PiHarness)
    assert isinstance(get_harness("claude"), ClaudeCodeHarness)
    assert isinstance(get_harness("codex"), CodexHarness)
    assert isinstance(get_harness("cursor"), CursorHarness)
    assert len(resolve_harnesses("all")) == len(list_harnesses())
    with pytest.raises(HarnessNotFound):
        get_harness("nonexistent")

    spec_interactive = RunSpec(workspace=tmp_path, prompt="build sts2", interactive=True)
    spec_headless = RunSpec(workspace=tmp_path, prompt="build sts2", interactive=False)
    assert get_harness("pi").command(spec_interactive) == ["pi", "build sts2"]
    assert get_harness("pi").command(spec_headless) == ["pi", "-p", "build sts2"]
    assert get_harness("claude").command(spec_headless) == [
        "claude",
        "--dangerously-skip-permissions",
        "--output-format",
        "stream-json",
        "--verbose",
        "-p",
        "build sts2",
    ]
    assert get_harness("codex").command(spec_headless) == ["codex", "exec", "build sts2"]
    with pytest.raises(RuntimeError):
        get_harness("cursor").command(spec_interactive)


def test_install_skills_supports_harness_and_global(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    installed = install_skills(harness="pi", global_=True)
    assert installed
    pi_dir = fake_home / ".pi" / "agent" / "skills"
    assert (pi_dir / "build-learning-environment" / "SKILL.md").is_file()
    assert (pi_dir / "game-recon" / "SKILL.md").is_file()
    assert (pi_dir / MANIFEST_FILE).is_file()


def test_workspace_builder_prepares_pi_and_claude(tmp_path):
    builder = WorkspaceBuilder(tmp_path, harnesses=[get_harness("pi"), get_harness("claude")])
    builder.prepare(interactive=True)
    assert (tmp_path / ".pi" / "agent" / "skills" / "build-learning-environment" / "SKILL.md").is_file()
    assert (tmp_path / ".claude" / "skills" / "build-learning-environment" / "SKILL.md").is_file()
    assert (tmp_path / "AGENTS.md").is_file()
    assert (tmp_path / "CLAUDE.md").read_text(encoding="utf-8") == "@AGENTS.md\n"


def test_cli_harnesses_skills_and_build_dry_run(tmp_path):
    listed = runner.invoke(app, ["harnesses", "--json"])
    assert listed.exit_code == 0, listed.stdout
    data = json.loads(listed.stdout)
    assert {item["name"] for item in data} >= {"claude", "codex", "pi", "cursor"}

    skill_list = runner.invoke(app, ["skills", "list"])
    assert skill_list.exit_code == 0 and "build-learning-environment" in skill_list.stdout

    ws = tmp_path / "ws"
    ws.mkdir()
    installed = runner.invoke(
        app, ["skills", "install", "--project", str(ws), "--harness", "pi"]
    )
    assert installed.exit_code == 0, installed.stdout
    assert (ws / ".pi" / "agent" / "skills" / "build-learning-environment" / "SKILL.md").is_file()

    prompt = "make a slay the spire 2 environment where we face a random boss with a random deck"
    dry = runner.invoke(
        app,
        [
            "build",
            prompt,
            "--dir",
            str(ws),
            "--harness",
            "pi",
            "--dry-run",
            "--json",
        ],
    )
    assert dry.exit_code == 0, dry.stdout
    payload = json.loads(dry.stdout)
    assert payload["harness"] == "pi"
    assert payload["workflow"] == "default"
    assert payload["stages"] == ["build", "audit", "verify", "package"]
    assert payload["action"] == "create"
