"""Tests for multi-agent-by-default VidyaEnv (N = 1, 2, ... with zero mode flags)."""

from __future__ import annotations

import time
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from vidyagym.gym.env import VidyaEnv
from vidyagym.gym.rollout import Rollout
from vidyagym.gym.timing import Timing
from vidyagym.schemas import AdapterConfig, Observed, ResetResult, TaskResult, Transition


class _DummySoloAdapter:
    def __init__(self) -> None:
        self.observation_space = gym.spaces.Dict(
            {
                "pixels": gym.spaces.Box(0, 255, shape=(4, 4, 3), dtype=np.uint8),
                "state": gym.spaces.Dict({"hp": gym.spaces.Box(0.0, 100.0, shape=(), dtype=np.float32)}),
            }
        )
        self.action_space = gym.spaces.Discrete(3)
        self.noop_action = 0
        self._seq = -1
        self._hp = 100.0
        self.last_action: Any = None

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> ResetResult:
        self._seq = -1
        self._hp = 100.0
        return ResetResult(
            observation={
                "pixels": np.zeros((4, 4, 3), dtype=np.uint8),
                "state": {"hp": np.float32(self._hp)},
            },
            epoch=1,
            tick=0,
        )

    def act(self, action: Any) -> int:
        self._seq += 1
        self.last_action = action
        self._hp = max(0.0, self._hp - float(action) * 10.0)
        return self._seq

    def observe(self, *, ready_after: int | None = None, pixels: bool = True) -> Observed:
        return Observed(
            observation={
                "pixels": np.zeros((4, 4, 3), dtype=np.uint8),
                "state": {"hp": np.float32(self._hp)},
            },
            t=time.monotonic(),
            epoch=1,
            tick=self._seq + 1,
            action_seq=self._seq,
        )

    def close(self) -> None:
        pass


class _DummySoloTask:
    id = "solo"
    max_steps = 5

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return {}

    def begin(self, initial: ResetResult) -> None:
        pass

    def describe(self, state: Any) -> str:
        return f"hp={float(state['hp']):.0f}"

    def evaluate(self, transition: Transition) -> TaskResult:
        return TaskResult(reward_terms={"step": 1.0}, terminated=False)


class _DummyDuelAdapter(_DummySoloAdapter):
    agents = ("radiant_0", "dire_0")

    def __init__(self) -> None:
        super().__init__()
        self.action_space = gym.spaces.Dict(
            {aid: gym.spaces.Discrete(3) for aid in self.agents}
        )
        self.noop_action = {aid: 0 for aid in self.agents}

    def act(self, action: Any) -> int:
        self._seq += 1
        self.last_action = dict(action)
        return self._seq


class _DummyDuelTask:
    id = "sf_mid"
    agents = ("radiant_0", "dire_0")
    max_steps = 4

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return {}

    def begin(self, initial: ResetResult) -> None:
        pass

    def describe(self, state: Any) -> dict[str, str]:
        return {
            "radiant_0": f"Radiant view hp={float(state['hp']):.0f}",
            "dire_0": f"Dire view hp={float(state['hp']):.0f}",
        }

    def evaluate(self, transition: Transition) -> TaskResult:
        act = transition.action or {"radiant_0": 0, "dire_0": 0}
        diff = float(act["radiant_0"] - act["dire_0"])
        return TaskResult(
            reward_terms={
                "radiant_0": {"duel": diff},
                "dire_0": {"duel": -diff},
            },
            terminated={"radiant_0": False, "dire_0": False},
            done=False,
        )


def _cfg() -> AdapterConfig:
    return AdapterConfig(game="dummy", task="test", timing={"until": "ready"})


def test_single_agent_is_one_agent_multi_agent_env() -> None:
    adapter = _DummySoloAdapter()
    env = VidyaEnv(adapter, _DummySoloTask(), _cfg(), timing=Timing(until="ready"))
    assert env.agents == ("agent_0",)
    obs, _ = env.reset()
    assert set(obs.keys()) == {"agent_0"}
    assert env.observation_space.contains(obs)
    with pytest.raises(ValueError, match=r"top-level agent IDs.*action\['agent_0'\]"):
        env.step({"agent_0": 0, "w": 1})
    obs, rewards, terms, truncs, info = env.step({"agent_0": 2})
    assert adapter.last_action == 2
    assert rewards == {"agent_0": 1.0}
    assert terms == {"agent_0": False, "__all__": False}
    assert truncs == {"agent_0": False, "__all__": False}
    assert info["agents"] == ("agent_0",)
    env.close()


def test_native_two_agent_zero_sum_env_and_rollout() -> None:
    adapter = _DummyDuelAdapter()
    env = VidyaEnv(adapter, _DummyDuelTask(), _cfg(), timing=Timing(until="ready"))
    assert env.agents == ("radiant_0", "dire_0")
    obs, _ = env.reset()
    assert set(obs.keys()) == {"radiant_0", "dire_0"}
    assert obs["radiant_0"]["text"].startswith("Radiant view")
    assert obs["dire_0"]["text"].startswith("Dire view")
    assert env.observation_space.contains(obs)

    obs, rewards, terms, truncs, info = env.step({"radiant_0": 2, "dire_0": 1})
    assert adapter.last_action == {"radiant_0": 2, "dire_0": 1}
    assert rewards == {"radiant_0": 1.0, "dire_0": -1.0}
    assert terms == {"radiant_0": False, "dire_0": False, "__all__": False}
    assert truncs == {"radiant_0": False, "dire_0": False, "__all__": False}

    ep = Rollout(env).run(lambda: {"radiant_0": 2, "dire_0": 0}, seed=0, cap=4)
    assert ep.steps == 4
    assert ep.ret == 8.0
    assert ep.agent_returns == {"radiant_0": 8.0, "dire_0": -8.0}
    env.close()


def test_multi_pov_package_check_and_trace_verify_dead_slot(tmp_path) -> None:
    import json
    from vidyagym.gym.frames import frame_digest
    from vidyagym.gym.meter import FIELDS
    from vidyagym.gym.qualification.validity import _episode_score, _record_score
    from vidyagym.gym.rollout import Episode
    from vidyagym.gym.traces.verify import verify_trace
    from vidyagym.package.check import _verify_evidence_frames

    dead_px = np.full((8, 8, 3), 10, dtype=np.uint8)
    dead_hash = str(frame_digest(dead_px, length=16))
    frames_npz: dict[str, np.ndarray] = {dead_hash: dead_px}
    lines: list[dict[str, Any]] = [
        {
            "type": "header",
            "environment": "dummy/sf_mid",
            "timing": {"until": "lockstep", "ticks_per_step": 1},
            "timing_sources": ["defaults"],
        },
        {
            "type": "reset",
            "seed": 0,
            "t": 0.0,
            "epoch": 1,
            "observation": {
                "radiant_0": {"state": {"hp": 0}},
                "dire_0": {"state": {"hp": 100, "x": 0}},
            },
            "frame": dead_hash,
            "frames": {"radiant_0": dead_hash, "dire_0": dead_hash},
        },
    ]
    for step_idx in range(1, 8):
        live_px = np.full((8, 8, 3), 20 + step_idx * 10, dtype=np.uint8)
        live_hash = str(frame_digest(live_px, length=16))
        frames_npz[live_hash] = live_px
        lines.append(
            {
                "type": "step",
                "t": float(step_idx) * 0.1,
                "epoch": 1,
                "action_seq": step_idx - 1,
                "action": {"radiant_0": 0, "dire_0": 1},
                "observation": {
                    "radiant_0": {"state": {"hp": 0}},
                    "dire_0": {"state": {"hp": 100, "x": step_idx}},
                },
                "events": [],
                "reward": {"radiant_0": -1.0, "dire_0": 1.0},
                "terminated": False,
                "truncated": False,
                "timing": {
                    **dict.fromkeys(FIELDS, None),
                    "inference_duration": 0.001,
                    "join_duration": 0.001,
                    "send_control_duration": 0.001,
                    "get_obs_duration": 0.001,
                    "step_duration": 0.003,
                    "time_step_duration": 0.1,
                    "ok": True,
                },
                "frame": dead_hash,
                "frames": {"radiant_0": dead_hash, "dire_0": live_hash},
            }
        )

    trace_path = tmp_path / "match.json"
    npz_path = tmp_path / "match.frames.npz"
    trace_path.write_text(json.dumps({"trace": lines}), encoding="utf-8")
    np.savez_compressed(npz_path, **frames_npz)

    assert _verify_evidence_frames(npz_path) is None

    report = verify_trace(lines, frames=True, task=_DummyDuelTask)
    fresh = next(c for c in report.checks if c.name == "fresh")
    assert fresh.status.value == "passed", fresh.detail

    frozen_lines = [dict(line) for line in lines]
    for line in frozen_lines[1:]:
        line["frames"] = {"radiant_0": dead_hash, "dire_0": dead_hash}
    frozen_report = verify_trace(frozen_lines, frames=True, task=_DummyDuelTask)
    frozen_fresh = next(c for c in frozen_report.checks if c.name == "fresh")
    assert frozen_fresh.status.value == "failed"

    ep = Episode(seed=0, rewards=[-7.0], agent_returns={"radiant_0": -7.0, "dire_0": 7.0})
    assert _episode_score(ep) == 7.0
    assert _record_score({"rewards": [-7.0], "trace": lines}) == 7.0


def test_init_workspace_installs_bundled_skill(tmp_path) -> None:
    from vidyagym.package.workspace import init_workspace

    ws = tmp_path / "my_ws"
    res = init_workspace(ws)
    assert res["root"] == str(ws.resolve())
    assert (ws / ".agents" / "skills" / "vidyagym" / "SKILL.md").is_file()
    assert (ws / ".claude" / "skills" / "vidyagym" / "SKILL.md").is_file()
    for client in (".agents", ".claude"):
        skills = ws / client / "skills"
        assert (skills / "vidyagym-collect" / "SKILL.md").is_file()
        assert (skills / "vidyagym" / "references" / "teacher-development.md").is_file()
    assert (ws / ".gitignore").is_file()
    assert (ws / "NOTES.md").is_file()

