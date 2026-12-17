"""Small offline integration tests. No downloaded weights or GPU required."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from vidyagym.train.wm import (  # noqa: E402
    JointConfig,
    RendererSelfForcing,
    SelfForcingConfig,
    StateCentricWorldModel,
    StateRenderer,
    view_conditions,
)


def fixture():
    torch.manual_seed(56)
    config = JointConfig(
        dim=16,
        layers=2,
        heads=2,
        context=3,
        agent_ids=["a", "b", "padding"],
        state_dim=4,
        entity_dim=2,
        view_owners=[0, 1],
        frame_hw=[32, 64],
        disc_names=["move"],
        disc_heads=[3],
        cont_names=["yaw"],
    )
    b, t, a = 2, 5, 3
    batch = dict(
        state=torch.randn(b, t, a, 4),
        present=torch.ones(b, t, a, dtype=torch.bool),
        entities=torch.randn(b, t, 2, 2),
        entity_exists=torch.ones(b, t, 2, dtype=torch.bool),
        z=torch.randn(b, t, 2, 2, 8),
        view_known=torch.ones(b, t, 2, dtype=torch.bool),
        reward=torch.randn(b, t - 1, a),
        reward_known=torch.ones(b, t - 1, a, dtype=torch.bool),
        terminated=torch.zeros(b, t - 1, dtype=torch.bool),
        end_known=torch.ones(b, t - 1, dtype=torch.bool),
        disc=torch.randint(3, (b, t - 1, a, 1)),
        cont=torch.randn(b, t - 1, a, 1),
        dt=torch.full((b, t - 1), 0.125),
        valid=torch.ones(b, t - 1, dtype=torch.bool),
    )
    batch["present"][:, :, -1] = False
    batch["entity_exists"][:, :, -1] = False
    prefix = {k: x[:, :2] for k, x in batch.items() if x.size(1) == t}
    noise = {k: torch.randn_like(batch[k][:, 2:]) for k in ("state", "entities")}
    return config, batch, prefix, noise


def test_state_training_detached_suffix_masks_and_gradients():
    cfg, batch, _, _ = fixture()
    model = StateCentricWorldModel(cfg)
    batch["valid"][0, -1] = False
    batch["dt"][0, -1] = 0
    batch["reward_known"][1] = False
    batch["end_known"][1] = False
    batch["reward"][1] = torch.nan
    batch["state"][:, :, -1] = torch.nan
    batch["entities"][:, :, -1] = torch.nan
    batch["disc"][:, :, -1] = -3
    batch["cont"][:, :, -1] = torch.nan
    model.dynamics.fit_stats([{k: x[0] for k, x in batch.items()}])
    for n in (0, 2):
        model.zero_grad(set_to_none=True)
        loss, metrics = model.training_step(batch, self_force=n, steps=2)
        assert set(metrics) == {"state", "entities", "reward", "termination"}
        assert loss.isfinite() and all(not x.requires_grad for x in metrics.values())
        loss.backward()
        for parameter in model.parameters():
            assert parameter.grad is not None and parameter.grad.isfinite().all()
    batch["reward_known"].zero_()
    batch["end_known"].zero_()
    _, metrics = model.training_step(batch)
    assert metrics["reward"] == metrics["termination"] == 0


def test_causality_and_permutation_equivariance():
    cfg, batch, prefix, noise = fixture()
    model = StateCentricWorldModel(cfg).eval()
    out = model.rollout(prefix, batch, noise)
    assert not out["state"][:, :, -1].any()
    assert not out["reward"][:, :, -1].any()
    assert not out["entities"][:, :, -1].any()
    assert out["termination_prob"].shape == (2, 3)
    ix = [1, 0, 2]
    swapped = dict(batch)
    for key in ("present", "state", "disc", "cont"):
        swapped[key] = batch[key][:, :, ix]
    p = {k: x[:, :2] for k, x in swapped.items() if k in prefix}
    alt = model.rollout(p, swapped, dict(noise, state=noise["state"][:, :, ix]))
    for k, v in out.items():
        expected = v[:, :, ix] if k in ("state", "reward", "present") else v
        torch.testing.assert_close(alt[k], expected)
    batch["cont"][:, -1, 0] += 100
    changed = model.rollout(prefix, batch, noise)
    for k, v in out.items():
        torch.testing.assert_close(changed[k][:, :-1], v[:, :-1])
    assert not torch.allclose(out["state"][:, -1, 1], changed["state"][:, -1, 1])
    with pytest.raises(ValueError, match="Align"):
        model.rollout(batch, batch, noise)


def test_cached_shared_flow_matches_recomputation_and_resets():
    cfg, batch, prefix, noise = fixture()
    short = StateCentricWorldModel(cfg).eval()
    with pytest.raises(ValueError, match="fit the model context"):
        short.rollout(prefix, batch, noise, use_cache=True)
    cfg.context = 4
    model = StateCentricWorldModel(cfg).eval()
    batch["dt"][0] = torch.tensor([0.05, 0.1, 0.2, 0.15])
    reference = model.rollout(prefix, batch, noise)
    lengths = []
    model.dynamics.register_forward_hook(
        lambda _, args, out: lengths.append(args[0]["state"].size(1))
    )
    for _ in range(2):
        cached = model.rollout(prefix, batch, noise, use_cache=True)
        torch.testing.assert_close(cached, reference)
    assert lengths == [2, 1, 1] * 2


class Preview(torch.nn.Module):
    def rollout(self, prompt, conditions, noise, steps):
        owner = conditions[:, prompt.size(1) :, :, -2]
        x = (owner * conditions[:, prompt.size(1) :, :, 0]).sum(-1)
        return prompt[:, -1:] + noise + x[..., None, None]


def test_cameras_are_read_only_and_swappable():
    cfg, batch, prefix, noise = fixture()
    model = StateCentricWorldModel(
        cfg, renderer=Preview(), decoder=lambda z: z[..., :3]
    )
    counts = []
    model.dynamics.register_forward_hook(lambda *_: counts.append(1))
    state = model.rollout(prefix, batch, noise)
    assert "z" not in state
    video = torch.randn_like(batch["z"][:, 2:])
    both = model.rollout(prefix, batch, noise, views=[1, 0], view_noise=video)
    one = model.rollout(prefix, batch, noise, views=[0], view_noise=video)
    assert len(counts) == 9
    for k, v in state.items():
        assert torch.equal(v, both[k]) and torch.equal(v, one[k])
    assert torch.equal(both["rgb"][:, :, 1], one["rgb"][:, :, 0])
    assert both["rgb"].shape == (2, 3, 2, 2, 3)
    # Self Forcing can consume a fully generated state path, with no recorded
    # future images or state records in memory.
    prompt, cond = model.renderer_batch(
        {**batch, **prefix}, prompt_length=2, state_noise=noise
    )
    expected = torch.cat(
        [view_conditions(prefix, [0, 1]), view_conditions(state, [0, 1])], 2
    )
    assert prompt.shape[:2] == (4, 2)
    torch.testing.assert_close(cond, expected.flatten(0, 1))
    prefix["view_known"][0, 0, 1] = False
    with pytest.raises(ValueError, match="re-seed"):
        model.rollout(prefix, batch, noise, views=[1], view_noise=video)
    z, c = model.renderer_batch(batch)
    assert len(z) == len(c) == 3
    batch["z"] = batch["z"][:, :2]
    z, c = model.renderer_batch(batch, prompt_length=2)
    assert z.shape[:2] == (3, 2) and c.shape[:2] == (3, 5)


def test_vendored_mira_conditioning_streaming_and_dmd():
    cfg, batch, prefix, noise = fixture()
    net = StateRenderer(
        cfg, grid=(1, 2), channels=8, dim=128, layers=3, heads=2, kv_heads=1
    )
    model = StateCentricWorldModel(cfg, renderer=net)
    z, c = model.renderer_batch(batch)
    net.fit_stats(z)
    # Upstream initializes AdaLN's conditioning projections to zero. They learn
    # on update one; gradients can reach the camera attention on update two.
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    net.loss(z, c).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss = net.loss(z, c)
    loss.backward()
    assert loss.isfinite() and net.conditioner.embed.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.dynamics.parameters())
    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        u = torch.rand(z.shape[:2])
        expected, _ = net(z, u, c)
        _, cache = net(z[:, :2], u[:, :2], c[:, :2])
        for i in range(2, 5):
            pred, cache = net(z[:, i : i + 1], u[:, i : i + 1], c[:, i : i + 1], cache)
            if i <= cfg.context:
                torch.testing.assert_close(
                    pred, expected[:, i : i + 1], atol=1e-5, rtol=1e-4
                )
            assert cache[1][0][0].size(1) <= cfg.context + 1
        alt = view_conditions(batch, [1, 0]).flatten(0, 1)
        changed, _ = net(z, u, alt)
        assert not torch.allclose(expected, changed)
        out = model.rollout(
            prefix,
            batch,
            noise,
            views=[0, 1],
            view_noise=torch.randn_like(batch["z"][:, 2:]),
            video_steps=2,
            view_renoise=torch.randn_like(batch["z"][:, 2:]).unsqueeze(3),
        )
        assert out["z"].shape == (2, 3, 2, 2, 8) and out["z"].isfinite().all()
    sf = RendererSelfForcing(
        net,
        SelfForcingConfig(
            horizon=3,
            flow_steps=2,
            score_updates=1,
            score_lr=1e-4,
            generator_lr=1e-4,
        ),
    )
    initial = net.backbone.head.weight.detach().clone()
    metrics = sf.train_step(*model.renderer_batch(batch, prompt_length=2))
    assert metrics["generator_grad_norm"] > 0 and metrics["score_loss"] > 0
    assert torch.equal(initial, net.backbone.head.weight)
    for student in (sf.score, sf.generator):
        assert not torch.equal(initial, student.backbone.head.weight)
