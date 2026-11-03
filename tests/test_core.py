"""Runtime contracts: make(), VidyaEnv validation, the dummy adapter, and qualification."""

from __future__ import annotations

import json

import numpy as np
import pytest
from gymnasium import spaces
from typer.testing import CliRunner

import vidyagym
from vidyagym.adapters.dummy.plugin import CounterTask
from vidyagym.cli import app
from vidyagym.qualification import qualify
from vidyagym.registry import AdapterNotFound, descriptors, get_plugin
from vidyagym.runtime import ContractViolation, SimplePlugin, VidyaEnv
from vidyagym.runtime.clock import now
from vidyagym.schemas import (
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    Observed,
    ResetResult,
    TaskResult,
)
from vidyagym.skill_resources import install_skills, skill_names


def test_make_runs_shared_gymnasium_facade():
    env = vidyagym.make("dummy", task="counter")
    try:
        observation, info = env.reset(seed=7)
        assert observation in env.observation_space
        assert info["tick"] == 0
        assert observation["pixels"].shape == (8, 8, 3)

        # Each observation was read while the previous action was held (rtgym's pipeline), so
        # the counter shows one press fewer than were sent.
        returns, times = [], []
        for expected in (0, 1, 2, 3):
            observation, reward, terminated, truncated, info = env.step(1)
            returns.append(reward)
            times.append(info["t"])
            assert int(observation["state"]["counter"][0]) == expected
            assert info["action_seq"] == expected
            assert not truncated
        assert returns == pytest.approx([0.0, 0.1, 0.1, 1.1])
        assert terminated
        assert info["terminal_reason"] == "task_success"
        assert sum(info["reward_terms"].values()) == pytest.approx(returns[-1])
        assert times == sorted(times) and info["timing"]["ok"]
        period = env.unwrapped.timing_config.period
        assert info["timing"]["time_step_duration"] == pytest.approx(period, abs=0.004)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("mode", "check"),
    [
        ("pixels", lambda obs: obs.shape == (8, 8, 3) and obs.dtype == np.uint8),
        ("state", lambda obs: set(obs) == {"counter"}),
        ("text", lambda obs: obs.startswith("The counter is")),
        ("both", lambda obs: set(obs) == {"pixels", "state", "text", "actions"}),
    ],
)
def test_obs_mode_filters_observation(mode, check):
    env = vidyagym.make("dummy/counter", obs_mode=mode)
    try:
        observation, _ = env.reset(seed=0)
        assert check(observation)
        assert observation in env.observation_space
        observation, *_ = env.step(1)
        assert check(observation)
    finally:
        env.close()


def test_render_returns_pixels():
    env = vidyagym.make("dummy/counter", render_mode="rgb_array")
    try:
        env.reset(seed=0)
        assert env.render().shape == (8, 8, 3)
    finally:
        env.close()


def test_episode_order_is_enforced():
    env = vidyagym.make("dummy/counter")
    try:
        with pytest.raises(RuntimeError, match="before reset"):
            env.step(0)
        env.reset()
        terminated = False
        while not terminated:
            _, _, terminated, _, _ = env.step(1)
        with pytest.raises(RuntimeError, match="after the episode"):
            env.step(0)
    finally:
        env.close()


def test_adapter_crash_is_a_typed_truncation():
    env = vidyagym.make("dummy/counter", fault="crash")
    try:
        env.reset()
        env.step(1)
        observation, reward, terminated, truncated, info = env.step(1)
        assert observation in env.observation_space
        assert reward == 0
        assert not terminated
        assert truncated
        assert info["truncation_reason"] == "adapter_error"
    finally:
        env.close()


def test_contract_violation_ends_episode():
    env = vidyagym.make("dummy/counter", fault="stale_seq")
    try:
        env.reset()
        env.step(1)
        with pytest.raises(ContractViolation, match="stale observation"):
            env.step(1)
        with pytest.raises(RuntimeError, match="after the episode"):
            env.step(1)
    finally:
        env.close()


@pytest.mark.parametrize(
    "fault",
    [
        "stale_observation",
        "off_by_one_action",
        "reset_leak",
        "duplicate_event",
        "stale_seq",
        "slow_observe",
    ],
)
def test_qualification_rejects_seeded_faults(fault):
    report = qualify("dummy/counter", options={"fault": fault})
    assert not report.passed
    assert any(check.status.value == "failed" for check in report.checks)


@pytest.mark.parametrize(
    "fault, check",
    [("blank_frames", "frames_change"), ("stale_frames", "frames_follow_state")],
)
def test_qualification_rejects_bad_frames(fault, check):
    report = qualify("dummy/counter", options={"fault": fault})
    failed = [c.name for c in report.checks if c.status.value == "failed"]
    assert failed[0] == check


def test_frames_command_writes_pngs(tmp_path):
    result = CliRunner().invoke(
        app, ["frames", "dummy/counter", "--out", str(tmp_path), "--steps", "2"]
    )
    assert result.exit_code == 0, result.stdout
    pngs = sorted(tmp_path.glob("*.png"))
    assert pngs and all(p.read_bytes().startswith(b"\x89PNG") for p in pngs)


def test_make_passes_task_parameters():
    env = vidyagym.make("dummy/counter", task_kwargs={"target": 5})
    assert env.task.target == 5
    env.close()


def test_env_requires_frames_and_text():
    class Blind(_Walker):
        observation_space = spaces.Dict({"state": _Walker.observation_space["state"]})

    class Mute(_ReachFive):
        describe = None

    config = AdapterConfig(game="walker", task="reach")
    with pytest.raises(ContractViolation, match="pixels"):
        VidyaEnv(Blind(), _ReachFive(), config)
    with pytest.raises(ContractViolation, match="describe"):
        VidyaEnv(_Walker(), Mute(), config)


def test_clean_dummy_qualifies():
    from tests.test_validity import win

    report = qualify("dummy/counter", runs=[win(CounterTask())])
    assert report.passed, report.model_dump()
    assert report.task == "counter"
    assert {check.name for check in report.checks} >= {
        "gymnasium_api",
        "reset_fingerprint",
        "deterministic_trace",
        "reward_accounting",
        "close_idempotent",
        "dummy_action_oracle",
        "schedule",
        "observe_is_latest",
    }
    profile = report.timing_profile
    assert profile["timing"]["step_hz"] == 100 and profile["sources"] == ["defaults", "manifest"]
    assert profile["measured"]["time_step_duration"]["p50"] == pytest.approx(0.01, abs=0.002)


def test_registry_exposes_builtin_metadata():
    assert "dummy" in [descriptor.id for descriptor in descriptors()]
    assert list(get_plugin("dummy").descriptor.tasks) == ["counter"]
    with pytest.raises(AdapterNotFound):
        get_plugin("missing")


class _Walker:
    """A complete adapter in a few lines: position on a line, actions move it as they arrive."""

    observation_space = spaces.Dict(
        {
            "pixels": spaces.Box(0, 255, (4, 4, 3), np.uint8),
            "state": spaces.Dict({"x": spaces.Box(-100, 100, (), np.float32)}),
        }
    )
    action_space = spaces.Discrete(2)

    def __init__(self):
        self.x, self.epoch, self.seq = 0, -1, -1

    def _obs(self):
        return {
            "pixels": np.zeros((4, 4, 3), np.uint8),
            "state": {"x": np.array(self.x, np.float32)},
        }

    def reset(self, *, seed=None, options=None):
        self.x, self.seq = 0, -1
        self.epoch += 1
        return ResetResult(self._obs(), {}, self.epoch, 0, "origin")

    def act(self, action):
        self.x += 1 if int(action) else -1
        self.seq += 1
        return self.seq

    def observe(self, *, ready_after=None, pixels=True):
        return Observed(self._obs(), now(), epoch=self.epoch, action_seq=self.seq)

    def close(self):
        pass


class _ReachFive:
    id = "reach"
    max_steps = 20

    def reset_options(self, seed):
        return {}

    def begin(self, initial):
        pass

    def describe(self, state):
        return f"x={float(state['x']):g}, walk to 5"

    def evaluate(self, transition):
        x = float(transition.observation["state"]["x"])
        return TaskResult(
            {"progress": 0.1 if x > 0 else 0.0}, terminated=x >= 5, reason="reached"
        )


def test_minimal_adapter_runs_end_to_end():
    descriptor = AdapterDescriptor(
        id="walker",
        display_name="Walker",
        tasks={"reach": "walk to x=5"},
        capabilities=CapabilitySet(),
    )
    plugin = SimplePlugin(
        descriptor, adapter=lambda config: _Walker(), tasks={"reach": _ReachFive}
    )
    config = AdapterConfig(game="walker", task="reach", timing={"step_hz": 200})
    env = VidyaEnv(plugin.create_adapter(config), plugin.create_task("reach"), config)
    try:
        env.reset(seed=0)
        total, terminated = 0.0, False
        while not terminated:
            _, reward, terminated, truncated, info = env.step(1)
            total += reward
            assert not truncated
        assert info["terminal_reason"] == "reached"
        assert total == pytest.approx(0.5)
    finally:
        env.close()


def test_simple_plugin_rejects_task_mismatch():
    descriptor = AdapterDescriptor(
        id="walker", display_name="Walker", tasks={"reach": "x"}
    )
    with pytest.raises(ValueError):
        SimplePlugin(
            descriptor, adapter=lambda config: _Walker(), tasks={"other": _ReachFive}
        )


def test_cli_lists_and_qualifies_adapters(tmp_path):
    from tests.test_validity import win

    runner = CliRunner()
    listed = runner.invoke(app, ["adapters", "list", "--json"])
    assert listed.exit_code == 0
    assert '"id": "dummy"' in listed.stdout

    runs = tmp_path / "runs"
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps([{"action": 1, "repeat": len(win(CounterTask())["actions"])}])
    )
    played = runner.invoke(
        app,
        [
            "play",
            "dummy/counter",
            "--plan",
            str(plan),
            "--record",
            str(runs / "w.json"),
        ],
    )
    assert played.exit_code == 0, played.stdout
    report = tmp_path / "q.json"
    qualified = runner.invoke(
        app, ["qualify", "dummy/counter", "--output", str(report), "--runs", str(runs)]
    )
    assert qualified.exit_code == 0, qualified.stdout
    assert "QUALIFIED" in qualified.stdout
    assert '"adapter_id": "dummy"' in report.read_text()

    failed = runner.invoke(app, ["qualify", "dummy/counter", "--fault", "reset_leak"])
    assert failed.exit_code == 1

    doctor = runner.invoke(app, ["doctor", "--json"])
    assert doctor.exit_code == 0
    assert '"launchers"' in doctor.stdout


def test_first_party_skills_install_as_plain_files(tmp_path):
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
        "extend-environment",
    }
    assert set(skill_names()) == expected

    installed = install_skills(tmp_path)
    for skill_dir in (".agents/skills", ".claude/skills"):
        names = {p.name for p in installed if str(p.parent).endswith(skill_dir)}
        assert names == expected, skill_dir
        manifest = tmp_path / skill_dir / ".vidyagym.json"
        assert f'"vidyagym": "{vidyagym.__version__}"' in manifest.read_text()
    for path in installed:
        assert (path / "SKILL.md").read_text().startswith("---\nname: vidyagym-")

    with pytest.raises(FileExistsError):
        install_skills(tmp_path)
    install_skills(tmp_path, force=True)
