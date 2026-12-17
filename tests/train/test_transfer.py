"""Decision parity between a learned environment and an independent target."""

from dataclasses import replace
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from vidyagym.train import DecisionEnv, PolicySpec, VidyaPolicy, train_ppo
from vidyagym.train.wm import (
    WaypointWorldModel,
    WorldMemory,
    WorldModelEnv,
    WorldStep,
    tiny_waypoint_config,
)


SPEC = PolicySpec(
    "navigation/v1", 8, delta_controls=("turn",), tap_controls=("signal",)
)
MOVE = {"walk": 1, "signal": 1, "turn": np.array([6.0], np.float32)}
RGB = np.zeros((24, 32, 3), np.uint8)


class Target(gym.Env):
    """VidyaEnv-style keyed observations, even with only one agent."""

    agents = ("agent_0",)

    def __init__(self, *, limit=8, bound=12.0):
        self.limit = limit
        self.action_space = gym.spaces.Dict(
            {
                "agent_0": gym.spaces.Dict(
                    {
                        "walk": gym.spaces.Discrete(2),
                        "signal": gym.spaces.Discrete(2),
                        "turn": gym.spaces.Box(-bound, bound, (1,), np.float32),
                    }
                )
            }
        )
        self.observation_space = gym.spaces.Dict(
            {
                "agent_0": gym.spaces.Dict(
                    {
                        "pixels": gym.spaces.Box(0, 255, RGB.shape, np.uint8),
                    }
                )
            }
        )

    def observe(self):
        return {"agent_0": {"pixels": RGB, "state": [42], "secret": 1000}}

    def reset(self, **kwargs):
        self.actions = []
        return self.observe(), {}

    def step(self, action):
        self.actions.append(action["agent_0"])
        end = len(self.actions) == self.limit
        return (
            self.observe(),
            {"agent_0": 1.0},
            {"agent_0": end, "__all__": end},
            {
                "agent_0": False,
                "__all__": False,
            },
            {},
        )


class Video(torch.nn.Module):
    config = SimpleNamespace(
        codec_type="rgb",
        frame_hw=RGB.shape[:2],
        temporal_chunk=4,
        disc_heads=[2, 2],
        cont_dim=1,
        state_dim=1,
        scheduler_sigmas=[1, 0.9, 0.75, 0.3, 0],
    )

    def __init__(self, *, outcomes=True):
        super().__init__()
        self.outcomes = outcomes
        self.calls = []

    def init_memory(self, *args, **kwargs):
        return WorldMemory(z=torch.zeros(1, 1, 1, 1))

    def step(self, mem, disc, cont, **kwargs):
        self.calls.append((disc.clone(), cont.clone(), kwargs["steps"]))
        levels = torch.arange(4).view(1, 1, 4, 1, 1, 1) / 3
        return WorldStep(
            frames=levels.expand(1, 1, 4, 3, *RGB.shape[:2]),
            state=torch.ones(1, 4, 1),
            reward=torch.tensor([[[1.0, 2.0, 30.0, 40.0]]]) if self.outcomes else None,
            done=torch.tensor([[0.0, 1.0, 0.0, 0.0]]) if self.outcomes else None,
        ), mem


def video_env(model, *, group=4):
    return WorldModelEnv(
        model,
        [{"init_rgb": RGB, "init_state": [42]}],
        group=group,
        action_space=Target().action_space,
    )


def test_one_video_call_matches_real_subactions_and_stops_at_terminal(tmp_path):
    model = Video()
    learned = DecisionEnv(video_env(model), SPEC, step_hz=32)
    obs, _ = learned.reset()
    assert set(obs) == {"pixels"}
    policy = VidyaPolicy.for_env(learned, obs, device="cpu", pixel_size=24)
    path = policy.save(tmp_path / "policy.pt")
    next_obs, reward, term, trunc, info = learned.step(MOVE)
    assert term and not trunc and reward == 3
    assert np.all(next_obs["pixels"] == 85) and len(info["chunk_frames"]) == 2
    assert len(model.calls) == 1
    disc, cont, steps = model.calls[0]
    assert steps == 4
    assert cont.flatten().tolist() == [1.5] * 4

    target = DecisionEnv(Target(), SPEC, step_hz=32)
    actor = VidyaPolicy.load(path, env=target, device="cpu")
    real_obs, _ = target.reset()
    assert set(real_obs["agent_0"]) == {"pixels"}
    predicted = actor.act(real_obs, agents=target.agents)
    assert target.action_space.contains(predicted)
    np.testing.assert_array_equal(predicted["agent_0"]["turn"], policy.act(obs)["turn"])
    _, total, _, _, _ = target.step({"agent_0": MOVE})
    assert total == {"agent_0": 4}
    actions = target.unwrapped.actions
    assert [a["signal"] for a in actions] == [1, 0, 0, 0]
    assert [a["walk"] for a in actions] == [1] * 4
    assert sum(a["turn"].item() for a in actions) == 6.0
    for slot, action in enumerate(actions):
        d, c = actor.codec.encode(action)
        np.testing.assert_array_equal(disc[0, 0, slot], d)
        np.testing.assert_array_equal(cont[0, 0, slot], c)

    with pytest.raises(ValueError, match="contract"):
        VidyaPolicy.load(
            path, env=DecisionEnv(Target(), replace(SPEC, control_hz=16), step_hz=32)
        )
    with pytest.raises(ValueError, match="codec"):
        VidyaPolicy.load(path, env=DecisionEnv(Target(bound=11.0), SPEC, step_hz=32))


def test_unsupported_clocks_and_missing_predictions():
    with pytest.raises(ValueError, match="multiple"):
        DecisionEnv(Target(), SPEC, step_hz=30)
    with pytest.raises(ValueError, match="full latent"):
        DecisionEnv(video_env(Video(), group=2), SPEC, step_hz=32)
    env = DecisionEnv(video_env(Video(outcomes=False)), SPEC, step_hz=32)
    env.reset()
    with pytest.raises(ValueError, match="reward"):
        env.step(MOVE)


@pytest.mark.parametrize("limit, bootstrap", [(2, False), (8, True)])
def test_ppo_bootstraps_only_at_nonterminal_horizon(limit, bootstrap, monkeypatch):
    env = DecisionEnv(Target(limit=limit), SPEC, step_hz=32)
    policy = VidyaPolicy.for_env(
        env, env.reset()[0], hidden=16, pixel_size=24, device="cpu"
    )
    calls = []
    monkeypatch.setattr(policy, "value_single", lambda obs: calls.append(obs) or 0.5)
    train_ppo(env, policy, seeds=[0], max_steps=1, epochs=1)
    assert len(env.unwrapped.actions) == min(4, limit)
    assert len(calls) == int(bootstrap)


def test_two_agent_state_projection_and_ppo():
    cfg = tiny_waypoint_config(n_agents=2, agent_ids=["blue", "green"])
    model = WaypointWorldModel(cfg, load_base=False, load_codec=True)
    world = WorldModelEnv(
        model,
        [{"init_state": np.arange(cfg.state_dim, dtype=np.float32)}],
        mode="state",
        state_steps=1,
        max_steps=2,
        done_threshold=1.1,
    )
    spec = PolicySpec("paired/v1", 8, pixels=False, state_dim=1)
    with pytest.raises(ValueError, match="project_state"):
        DecisionEnv(world, spec, step_hz=16)
    env = DecisionEnv(
        world,
        spec,
        step_hz=16,
        project_state=lambda aid, state: [state[world.agents.index(aid)]],
    )
    obs, _ = env.reset()
    assert obs["blue"]["state"].tolist() == [0]
    assert obs["green"]["state"].tolist() == [1]
    policy = VidyaPolicy.for_env(env, obs, hidden=16, device="cpu")
    stats = train_ppo(env, policy, seeds=[0, 1], epochs=1, max_steps=2)
    assert stats["samples"] == 4 and stats["updates"] == 1
    assert all(p.grad is None for p in model.parameters())


def test_cartpole_transfer_round_trip(tmp_path):
    from examples.transfer_cartpole import run

    result = run(tmp_path, updates=2)
    assert result["ppo"]["param_delta_l2"] > 0
    for name in ("bc", "imagined"):
        returns = result["cartpole_returns"][name]
        assert len(returns) == 5 and min(returns) > 0
