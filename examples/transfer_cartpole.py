"""CPU transfer smoke test. No pretrained weights, game installation or downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import numpy as np
import torch

from vidyagym.train import (
    DecisionEnv,
    PolicySpec,
    VidyaPolicy,
    collect_teacher_demos,
    evaluate_policy,
    train_bc,
    train_ppo,
)
from vidyagym.train.wm import WaypointWorldModel, WorldModelEnv, tiny_waypoint_config


class CartState(gym.ObservationWrapper):
    def __init__(self):
        super().__init__(gym.make("CartPole-v1"))
        self.observation_space = gym.spaces.Dict({"state": self.env.observation_space})

    def observation(self, observation):
        return {"state": observation}


def teacher(obs, info, env):
    _, _, angle, angular_speed = obs["state"]
    return int(angle + 0.2 * angular_speed > 0)


def fit_world(env, *, updates):
    """Small mixed-policy dataset; row t stores the action *into* state t."""
    rng = np.random.default_rng(42)
    clips, windows = [], []
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        clips.append({"init_state": obs["state"]})
        rows = [(*obs["state"], 0, 0.0, False)]
        for _ in range(64):
            action = (
                int(rng.integers(2)) if rng.random() < 0.5 else teacher(obs, {}, env)
            )
            obs, reward, terminal, truncated, _ = env.step(action)
            rows.append((*obs["state"], action, reward, terminal))
            if len(rows) >= 9:
                windows.append(rows[-9:])
            if terminal or truncated:
                break

    data = torch.tensor(np.asarray(windows, dtype=np.float32))
    cfg = tiny_waypoint_config(state_dim=4, disc_heads=[2], cont_dim=0)
    world = WaypointWorldModel(cfg, load_base=False, load_codec=True)
    opt = torch.optim.AdamW(world.parameters(), lr=0.003)
    for _ in range(updates):
        rows = data[torch.randint(len(data), (16,))]
        loss, _ = world.state_training_step(
            {
                "state": rows[:, :, :4],
                "disc": rows[:, :, 4:5, None].long(),
                "cont": rows.new_empty(16, 9, 1, 0),
                "reward": rows[:, :, 5:6],
                "done": rows[:, :, 6],
            }
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return WorldModelEnv(
        world, clips, mode="state", action_space=env.action_space, state_steps=2
    )


def run(directory: Path, *, updates: int = 100):
    torch.manual_seed(42)
    spec = PolicySpec("cartpole/balance-v1", control_hz=50, pixels=False, state_dim=4)

    def decisions(env):
        return DecisionEnv(
            env, spec, step_hz=50, project_state=lambda aid, state: state
        )

    with decisions(CartState()) as real:
        initial, _ = real.reset(seed=0)
        policy = VidyaPolicy.for_env(real, initial, hidden=32, device="cpu")
        demos, _ = collect_teacher_demos(
            real, teacher, policy, seeds=range(20, 24), max_steps=64
        )
        train_bc(policy, demos, epochs=10, lr=0.003)
        policy.save(directory / "bc.pt")
        learned = fit_world(real, updates=updates)

    with decisions(learned) as imagination:
        stats = train_ppo(
            imagination,
            policy,
            seeds=range(30, 38),
            max_steps=8,
            epochs=2,
            critic_warmup_epochs=1,
            ref_kl=0.02,
        )
        policy.save(directory / "imagined.pt")

    # A fresh target needs only the policy checkpoint and observation contract.
    with decisions(CartState()) as target:
        scores = {}
        for name in ("bc", "imagined"):
            actor = VidyaPolicy.load(directory / f"{name}.pt", env=target, device="cpu")
            scores[name] = evaluate_policy(target, actor, seeds=range(100, 105))[
                "returns"
            ]
    return {"ppo": stats, "cartpole_returns": scores}


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory:
        print(run(Path(directory)))
