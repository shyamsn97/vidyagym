"""Offline checks for the WDDQ image adaptation and shared transition pipeline."""

import numpy as np
import pytest
import torch
from diffusers import AutoencoderTiny
from torch.utils.data import default_collate

from vidyagym import world_model
from vidyagym.data.dataset import EpisodeData
from vidyagym.train.transfer import DecisionEnv, PolicySpec
from vidyagym.train.wm import (
    ImageCodec,
    TransitionWindows,
    WDDQConfig,
    WDDQWorldModel,
    WorldModelTrainer,
    precompute_latents,
)


def tiny(state_dim=0):
    return WDDQWorldModel(
        WDDQConfig(
            frame_hw=(64, 64),
            dim=16,
            heads=2,
            layers=2,
            unmasked_layers=1,
            diffuser_layers=1,
            action_tokens=2,
            disc_heads=[3],
            disc_names=["turn"],
            cont_names=["yaw"],
            state_dim=state_dim,
        )
    )


def controls():
    return (
        torch.randint(3, (2, 5, 1)),
        torch.randn(2, 5, 1),
        torch.rand(2, 5) + 0.01,
        torch.randn(2, 5, 3),
    )


def test_mask_restoration_and_flow_detachment():
    model = tiny(3)
    z = torch.randn(2, 5, 4, 64)
    inputs = controls()
    observed = []
    for block in model.predictor.blocks:
        block.register_forward_pre_hook(
            lambda _, args: observed.append(args[0].shape[2])
        )
    pred, _, _ = model.predictor(z, inputs)
    assert observed == [3, 6]  # 50% total drop, never dropping the two action tokens
    assert pred.shape == z.shape
    flow = model.diffuser(z, torch.rand(2, 5), pred, model.diffuser.condition(*inputs))
    flow.square().mean().backward()
    assert model.diffuser.embed.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.predictor.parameters())
    pred.square().mean().backward()
    assert model.predictor.blocks[0].temporal.qkv.weight.grad.abs().sum() > 0


def test_streaming_matches_batched_causal_predictor_and_row_resets():
    model = tiny(3).eval()
    z = torch.randn(2, 5, 4, 64)
    inputs = controls()
    with torch.no_grad():
        expected, _, _ = model.predictor(z, inputs)
        cache = None
        for i in range(5):
            step, _, cache = model.predictor(
                z[:, i : i + 1], tuple(x[:, i : i + 1] for x in inputs), cache
            )
            torch.testing.assert_close(step[:, 0], expected[:, i], atol=2e-6, rtol=1e-5)
    seed = model.init_memory(z[:, :1], init_state=inputs[3][:, 0], is_latent=True)
    action = (inputs[0][:, 0], inputs[1][:, 0])
    kwargs = dict(steps=2, decode=False, fixed_eps=torch.randn_like(seed.z))
    a, mem = model.step(seed, *action, **kwargs)
    mixed = mem.reset_where(torch.tensor([True, False]), seed)
    b, _ = model.step(mixed, *action, **kwargs)
    c, _ = model.step(mem, *action, **kwargs)
    torch.testing.assert_close(a.z_next[0], b.z_next[0])
    torch.testing.assert_close(c.z_next[1], b.z_next[1])
    assert a.reward.shape == (2, 1, 1) and a.done.shape == (2, 1)
    torch.testing.assert_close(a.state[:, 0], mem.state)
    # Same image, same noise: state, action and elapsed time must each have an effect.
    alt = model.init_memory(seed.z, init_state=seed.state + 5, is_latent=True)
    for out in (
        model.step(alt, *action, **kwargs)[0],
        model.step(seed, action[0], action[1] + 1, **kwargs)[0],
        model.step(seed, *action, dt=0.75, **kwargs)[0],
    ):
        assert not torch.allclose(a.z_next, out.z_next)
    with pytest.raises(ValueError, match="observation state"):
        model.init_memory(seed.z, is_latent=True)
    with pytest.raises(ValueError, match="does not consume"):
        tiny().init_memory(seed.z, init_state=seed.state, is_latent=True)


class Recording:
    info = dict(
        agent_ids=["player"],
        disc_heads=[2],
        disc_names=["jump"],
        cont_names=["yaw"],
        has_state=True,
        state_dim=2,
        video_fps=60,
        measured_fps=8,
    )
    episodes = [
        dict(episode_idx=7, split="train", n_obs=9, schema_version=2),
        dict(episode_idx=9, split="val", n_obs=9, schema_version=2),
    ]

    def __len__(self):
        return len(self.episodes)

    def read_episode(self, index, *, load_video=False, target_hw=None):
        t = np.arange(8)
        pixels = np.broadcast_to(
            np.arange(9, dtype=np.uint8)[:, None, None, None, None] * 20,
            (9, 1, 64, 64, 3),
        ).copy()
        return EpisodeData(
            episode_idx=self.episodes[index]["episode_idx"],
            seed=index,
            policy_tag="test",
            split=self.episodes[index]["split"],
            agent_ids=["player"],
            state=np.arange(18, dtype=np.float32).reshape(9, 1, 2),
            privileged=np.full((9, 1, 2), np.nan, dtype=np.float32),
            disc_action=(t % 2)[:, None, None],
            cont_action=t[:, None, None].astype(np.float32),
            reward=(t - 1)[:, None].astype(np.float32),
            terminated=t == 7,
            truncated=t == 2,
            done=(t == 2) | (t == 7),
            valid=t != 4,
            t_s=np.arange(9) * 0.14,
            pixels=pixels if load_video else None,
        )


@pytest.mark.parametrize(
    "backend,condition", [("predictor", False), ("wddq", False), ("wddq", True)]
)
def test_fit_reload_and_no_future_observations(tmp_path, backend, condition):
    ds = Recording()
    ds.root = tmp_path
    codec = ImageCodec(AutoencoderTiny(), (64, 64), "madebyollin/taesd@test")
    opts = dict(dim=16, heads=2, layers=2)
    if backend == "wddq":
        opts.update(unmasked_layers=1, diffuser_layers=1)
    model = world_model(backend, ds, codec, condition_state=condition, **opts)
    assert model.config.video_fps == 8
    path = precompute_latents(ds, codec, tmp_path, include_reset=True, device="cpu")
    train, val = [
        TransitionWindows(ds, path, model.config, split=s, length=2)
        for s in ("train", "val")
    ]
    assert train.rows == [(7, 0), (7, 1), (7, 5), (7, 6)]
    assert val.rows[0] == (9, 0) and val.terminals == 1
    assert ("state" in train[0]) == condition
    assert train[1]["cont"][:, 0].tolist() == [1, 2]
    assert train[1]["truncated"][-1] and not train[1]["terminated"][-1]
    torch.testing.assert_close(train[1]["dt"], torch.full((2,), 0.14))
    if backend == "wddq":
        assert train[-1]["reward"].tolist() == [5, 6]
    trainer = WorldModelTrainer(model)
    logs = trainer.fit(train, steps=2, batch_size=2)
    assert len(logs) == 2 and np.isfinite(logs[-1]["loss"])
    assert not codec.training and all(p.grad is None for p in codec.parameters())
    if backend == "wddq":
        assert model.outcomes.reward_proj.weight.grad.abs().sum() > 0
        assert model.outcomes.done_proj.weight.grad.abs().sum() > 0
    if condition:
        assert model.state_delta.weight.grad.abs().sum() > 0
    model.save_pretrained(tmp_path / "model")
    restored = type(model).from_pretrained(tmp_path / "model")
    batch = default_collate([val[0], val[-1]])
    torch.manual_seed(9)
    metrics, generated = trainer.evaluate(batch, sample_steps=2)
    if backend == "wddq":
        assert metrics["terminal_events"] == 1
    batch["z"][:, 1:] += 10
    if condition:
        batch["state"][:, 1:] *= -100
    torch.manual_seed(9)
    _, replay = WorldModelTrainer(restored).evaluate(batch, sample_steps=2)
    torch.testing.assert_close(generated, replay)
    seed = {"init_rgb": np.zeros((64, 64, 3), dtype=np.uint8)}
    if condition:
        seed["init_state"] = [0.0, 1.0]
    with pytest.raises(ValueError, match="validated reward"):
        restored.as_env([seed])
    env = restored.as_env([seed], preview=True, sample_steps=2)
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    action = env.action_space.sample()
    pred, _, _, _, info = env.step(action)
    assert env.observation_space.contains(pred)
    assert info["has_outcomes"] == (backend == "wddq")
    env.reset(seed=1)
    np.testing.assert_array_equal(env.step(action)[0]["pixels"], pred["pixels"])
    if backend == "wddq":
        with pytest.raises(ValueError, match="validated reward"):
            DecisionEnv(env, PolicySpec("test/v1", 8), step_hz=8)


def test_reject_unsupported_state_and_missing_outcome_labels():
    with pytest.raises(ValueError, match="does not support state"):
        world_model("predictor", Recording(), None, condition_state=True)
    disc, cont, dt, _ = controls()
    with pytest.raises(ValueError, match="reward and terminated"):
        tiny().training_step(
            dict(z=torch.randn(2, 6, 4, 64), disc=disc, cont=cont, dt=dt)
        )


@pytest.mark.slow
def test_learn_two_futures_distinguished_only_by_state():
    """Same latent, action and sampling noise. Only the state disambiguates the targets."""
    torch.manual_seed(11)
    model = WDDQWorldModel(
        WDDQConfig(
            frame_hw=(64, 64),
            dim=32,
            heads=4,
            layers=2,
            unmasked_layers=1,
            diffuser_layers=1,
            action_tokens=2,
            disc_heads=[2],
            disc_names=["jump"],
            state_dim=1,
        )
    )

    def branch(sign):
        return dict(
            z=torch.stack([torch.zeros(4, 64), torch.full((4, 64), float(sign))]),
            disc=torch.zeros(1, 1, dtype=torch.long),
            cont=torch.empty(1, 0),
            dt=torch.tensor([0.125]),
            state=torch.full((2, 1), float(sign)),
            reward=torch.tensor([float(sign)]),
            terminated=torch.tensor([sign > 0]),
        )

    trainer = WorldModelTrainer(model, lr=0.002)
    trainer.fit([branch(-1), branch(1)] * 4, steps=100, batch_size=8)
    model.eval()
    signs = torch.tensor([-1.0, 1.0])
    memory = model.init_memory(
        torch.zeros(2, 1, 4, 64), init_state=signs[:, None], is_latent=True
    )
    out, _ = model.step(
        memory,
        torch.zeros(2, 1, dtype=torch.long),
        torch.empty(2, 0),
        decode=False,
        fixed_eps=torch.randn(1, 1, 4, 64).expand(2, -1, -1, -1),
    )
    assert (out.z_next.mean((1, 2, 3)) * signs > 0.25).all()
    assert (out.reward.flatten() * signs > 0.25).all()
    assert out.done[0].item() < 0.25 and out.done[1].item() > 0.75
