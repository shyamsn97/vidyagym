"""Executable contracts for the first VidyaGym SDK milestone."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import vidyagym
from vidyagym.cli import app
from vidyagym.qualification import qualify
from vidyagym.registry import AdapterNotFound, descriptors, get_plugin
from vidyagym.runtime import ContractViolation
from vidyagym.schemas import TickReceipt
from vidyagym.skill_resources import install_claude_code, skill_names


def test_make_runs_shared_gymnasium_facade():
    env = vidyagym.make("dummy", task="counter")
    try:
        observation, info = env.reset(seed=7)
        assert observation in env.observation_space
        assert info["tick"] == 0

        returns = []
        for expected in (1, 2, 3):
            observation, reward, terminated, truncated, info = env.step(1)
            returns.append(reward)
            assert int(observation["counter"][0]) == expected
            assert not truncated
        assert returns == pytest.approx([0.1, 0.1, 1.1])
        assert terminated
        assert info["terminal_reason"] == "task_success"
        assert sum(info["reward_terms"].values()) == pytest.approx(returns[-1])
    finally:
        env.close()


def test_make_accepts_adapter_task_shorthand():
    env = vidyagym.make("dummy/counter")
    try:
        env.reset(seed=1)
    finally:
        env.close()


def test_episode_order_is_enforced():
    env = vidyagym.make("dummy/counter")
    try:
        with pytest.raises(RuntimeError, match="before reset"):
            env.step(0)
        env.reset()
        for _ in range(3):
            env.step(1)
        with pytest.raises(RuntimeError, match="after the episode"):
            env.step(0)
    finally:
        env.close()


def test_adapter_crash_is_a_typed_truncation():
    env = vidyagym.make("dummy/counter", fault="crash")
    try:
        env.reset()
        observation, reward, terminated, truncated, info = env.step(1)
        assert observation in env.observation_space
        assert reward == 0
        assert not terminated
        assert truncated
        assert info["truncation_reason"] == "adapter_error"
    finally:
        env.close()


@pytest.mark.parametrize(
    "fault",
    [
        "stale_observation",
        "off_by_one_action",
        "reset_leak",
        "duplicate_event",
        "wrong_ticks",
    ],
)
def test_qualification_rejects_seeded_faults(fault):
    report = qualify("dummy/counter", options={"fault": fault})
    assert not report.passed
    assert any(check.status.value == "failed" for check in report.checks)


def test_clean_dummy_qualifies():
    report = qualify("dummy/counter")
    assert report.passed, report.model_dump()
    assert {check.name for check in report.checks} >= {
        "gymnasium_api",
        "deterministic_trace",
        "reset_reproducibility",
        "reward_accounting",
        "dummy_action_oracle",
        "crash_becomes_truncation",
    }


def test_schemas_reject_ambiguous_ticks_and_unknown_fields():
    with pytest.raises(ValidationError):
        TickReceipt(
            epoch=0,
            start_tick=1,
            end_tick=1,
            action_seq=0,
        )
    with pytest.raises(ValidationError):
        TickReceipt(
            epoch=0,
            start_tick=0,
            end_tick=1,
            action_seq=0,
            surprise=True,
        )


def test_registry_exposes_side_effect_free_builtin_metadata():
    assert [descriptor.id for descriptor in descriptors()] == ["dummy"]
    assert get_plugin("dummy").descriptor.tasks == ("counter",)
    with pytest.raises(AdapterNotFound):
        get_plugin("missing")


def test_cli_lists_and_qualifies_adapters():
    runner = CliRunner()
    listed = runner.invoke(app, ["adapters", "list", "--json"])
    assert listed.exit_code == 0
    assert '"id": "dummy"' in listed.stdout

    qualified = runner.invoke(app, ["qualify", "dummy/counter"])
    assert qualified.exit_code == 0
    assert "QUALIFIED" in qualified.stdout

    skills = runner.invoke(app, ["skills", "list"])
    assert skills.exit_code == 0
    assert "build-learning-environment" in skills.stdout


def test_contract_violation_ends_episode():
    env = vidyagym.make("dummy/counter", fault="wrong_ticks")
    try:
        env.reset()
        with pytest.raises(ContractViolation, match="advanced 2 ticks"):
            env.step(1)
        with pytest.raises(RuntimeError, match="after the episode"):
            env.step(1)
    finally:
        env.close()


def test_first_party_skills_install_for_claude_code(tmp_path):
    expected = {
        "build-learning-environment",
        "inspect-game-and-select-route",
        "build-game-bridge",
        "discover-game-signals",
        "construct-and-verify-reset",
        "design-task-and-reward",
        "author-adapter-plugin",
        "qualify-environment",
        "package-environment-bundle",
    }
    assert set(skill_names()) == expected

    installed = install_claude_code(tmp_path)
    assert {path.name for path in installed} == expected
    for path in installed:
        assert (path / "SKILL.md").read_text().startswith("---\nname: vidyagym-")
    manifest = tmp_path / ".claude" / "skills" / ".vidyagym.json"
    assert '"vidyagym": "0.1.0a0"' in manifest.read_text()

    with pytest.raises(FileExistsError):
        install_claude_code(tmp_path)
    install_claude_code(tmp_path, force=True)
