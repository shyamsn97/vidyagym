import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from examples.joint_pickup import PickupWindows  # noqa: E402
from vidyagym.train.wm import JointConfig, JointWorldModel, WorldModelTrainer  # noqa: E402
from vidyagym.train.wm.joint import JOINT_RGB_PRESETS  # noqa: E402


def test_30m_preset_excludes_frozen_codec():
    # Shape-only construction avoids allocating the 127 MB state dict in CI.
    with torch.device("meta"):
        net = JointWorldModel(JointConfig(**JOINT_RGB_PRESETS["30m"]))
    assert net.codec is None
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) >= 30_000_000


def test_binary_controls_preserve_wire_order():
    net = JointWorldModel(
        JointConfig(
            dim=16,
            layers=1,
            heads=2,
            state_dim=1,
            view_owners=[],
            disc_heads=[2, 2, 2],
            disc_names=["left", "right", "jump"],
        )
    )
    seen = []
    net.action.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    mem = net.init_memory(init_state=torch.zeros(1, 1, 1))
    net.step(mem, torch.tensor([[[1, 0, 1]]]), torch.empty(1, 1, 0))
    assert seen[0].flatten().tolist() == [0, 1, 1, 0, 0, 1, 1]


def model(**kwargs):
    torch.manual_seed(13)
    return JointWorldModel(
        JointConfig(
            dim=16,
            heads=2,
            layers=2,
            hubs=2,
            context=3,
            agent_ids=["a", "b"],
            disc_names=["move", "take"],
            disc_heads=[5, 2],
            state_dim=4,
            frame_hw=(32, 64),
            **kwargs,
        )
    )


def inputs():
    return dict(
        state=torch.randn(2, 7, 2, 4),
        disc=torch.randint(0, 2, (2, 7, 2, 2)),
        cont=torch.empty(2, 7, 2, 0),
        dt=torch.rand(2, 7) + 0.01,
    )


@pytest.mark.parametrize("communication", ["hub", "dense", "isolated"])
def test_causal_cache_wrap_and_permutation(communication):
    net = model(view_owners=[], communication=communication)
    x = inputs()
    expected, _ = net._transition(x)
    mem = None
    for i in range(7):
        step, mem = net._transition({k: v[:, i : i + 1] for k, v in x.items()}, mem)
        for key in step:
            torch.testing.assert_close(
                step[key], expected[key][:, i : i + 1], rtol=1e-5, atol=1e-5
            )
        assert mem.times.shape[1] <= 2
    permuted, _ = net._transition(
        {k: v if k == "dt" else v.flip(2) for k, v in x.items()}
    )
    torch.testing.assert_close(permuted["state"], expected["state"].flip(2))
    torch.testing.assert_close(permuted["end_logits"], expected["end_logits"])
    x["state"][:, 4:] += 5
    x["disc"][:, 4:] = 1 - x["disc"][:, 4:]
    modified, _ = net._transition(x)
    torch.testing.assert_close(modified["state"][:, :4], expected["state"][:, :4])


def test_hybrid_gradients_masks_and_decode_requests():
    net = model(view_owners=[1, 0, 1], rollout_steps=3)
    x = inputs()
    x.update(
        z=torch.randn(2, 8, 3, 2, 64),
        state=torch.randn(2, 8, 2, 4),
        terminated=torch.zeros(2, 7, dtype=torch.bool),
        reward=torch.rand(2, 7, 2),
        reward_known=torch.ones(2, 7, 2, dtype=torch.bool),
        view_known=torch.ones(2, 8, 3, dtype=torch.bool),
    )
    x["view_known"][:, :, 2] = False
    x["z"][:, :, 2] = float("nan")
    x["reward_known"][:, :, 1] = False
    x["reward"][:, :, 1] = float("nan")
    loss, _ = net.training_step(x)
    loss.backward()
    assert torch.isfinite(loss)
    for p in (
        net.agent_in.weight,
        net.views.embed.weight,
        net.action.weight,
        net.reward.weight,
    ):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    class Decode(torch.nn.Module):
        def decode(self, z):
            return z[:, :, :1, :3].transpose(-1, -2).unsqueeze(-1)

    net.codec = Decode()
    seed = net.init_memory(
        x["z"][:, 0].nan_to_num(), is_latent=True, init_state=x["state"][:, 0]
    )

    def step(mem, views):
        return net.step(mem, x["disc"][:, 0], x["cont"][:, 0], requested_views=views)

    all_views, old = step(seed, None)
    one, new = step(seed, [2])
    none, _ = step(seed, [])
    torch.testing.assert_close(one.frames, all_views.frames[:, 2:3])
    torch.testing.assert_close(none.reward, one.reward)
    torch.testing.assert_close(old.z, new.z)
    assert none.frames is None and not seed.kv
    partial = old.reset_where(torch.tensor([True, False]), seed)
    _, mixed = step(partial, [])
    _, live = step(old, [])
    torch.testing.assert_close(mixed.state[0], old.state[0])
    torch.testing.assert_close(mixed.z[1], live.z[1])


def test_pickup_checkpoint_and_budget(tmp_path):
    net = model(view_owners=[], entity_dim=3, outcome_mode="pickup")
    data = PickupWindows()
    trainer = WorldModelTrainer(net)
    history = trainer.fit(data, steps=10, batch_size=8, max_seconds=1e-10)
    assert len(history) == 1
    net.save_pretrained(tmp_path)
    loaded = JointWorldModel.from_pretrained(tmp_path)
    batch = {k: v[:16] for k, v in data.data.items()}
    for m in (net, loaded):
        mem = m.init_memory(
            init_state=batch["state"][:, 0], entities=batch["entities"][:, 0]
        )
        out, nxt = m.step(mem, batch["disc"][:, 0], batch["cont"][:, 0])
        assert (out.reward.sum(1) <= 1).all()
        torch.testing.assert_close(nxt.state[..., 3], out.reward[..., 0])
        torch.testing.assert_close(nxt.entities[..., 2], 1 - out.done)
        if m is net:
            expected = nxt.state
        else:
            torch.testing.assert_close(nxt.state, expected)
    metrics, _ = trainer.evaluate(batch)
    assert "reward_mae" in metrics


def test_joint_preview_requires_full_roster_and_refuses_rl():
    net = model(view_owners=[], entity_dim=3, outcome_mode="pickup")
    row = PickupWindows()[0]
    clips = [dict(init_state=row["state"][0], entities=row["entities"][0])]
    with pytest.raises(ValueError, match="preview"):
        net.as_env(clips)
    env = net.as_env(clips, preview=True, max_steps=1)
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert obs["a"]["state"].tolist() == row["state"][0, 0].tolist()
    with pytest.raises(ValueError, match="agent"):
        env.step({})
    obs, rew, end, trunc, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs) and set(rew) == {"a", "b"}
    assert end["__all__"] != trunc["__all__"] and info["preview"]
    with pytest.raises(RuntimeError, match="reset"):
        env.step(env.action_space.sample())


def test_held_out_rollout_ignores_future_records():
    net = model(view_owners=[0, 1])
    batch = inputs()
    batch.update(
        state=torch.randn(2, 8, 2, 4),
        z=torch.randn(2, 8, 2, 2, 64),
        reward=torch.zeros(2, 7, 2),
        terminated=torch.zeros(2, 7, dtype=torch.bool),
        truncated=torch.ones(2, 7, dtype=torch.bool),
    )
    trainer = WorldModelTrainer(net)
    report, frames = trainer.evaluate(batch)
    assert report["terminal_events"] == 0 and "termination_brier" not in report
    for key in ("state", "z"):
        batch[key][:, 1:] += 100
    batch["reward"] += 4
    batch["terminated"] = ~batch["terminated"]
    _, altered = trainer.evaluate(batch)
    torch.testing.assert_close(frames, altered)
