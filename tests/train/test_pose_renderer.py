from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("PIL")

from examples.ror2.evaluate_renderer import camera_check  # noqa: E402
from examples.ror2.train_renderer import train  # noqa: E402
from vidyagym.train.wm.renderer import PoseRenderer, RendererConfig  # noqa: E402
from vidyagym.train.wm.self_forcing import (  # noqa: E402
    RendererSelfForcing,
    SelfForcingConfig,
    dmd_loss,
)


def fixture():
    torch.manual_seed(414)
    net = PoseRenderer(RendererConfig(dim=16, layers=2, heads=2, context=4, tokens=3))
    z = torch.randn(2, 7, 3, 64)
    poses = torch.randn(2, 7, 5)
    net.fit_stats(z, poses)
    # Move off the zero-initialized output before testing the conditioning path.
    torch.nn.init.normal_(net.out[-1].weight, std=0.04)
    return net, z, poses


def test_flow_loss_and_pose_gradients():
    model, rgb, poses = fixture()
    loss = model.loss(rgb, poses)
    loss.backward()
    assert loss.isfinite()
    for module in (*model.pose, *model.cross):
        assert all(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )
    assert not model.mean.requires_grad


@torch.no_grad()
def test_streaming_equals_causal_parallel_even_after_cache_eviction():
    model, z, poses = fixture()
    model.eval()
    f = model.features(poses)
    u = torch.rand(2, 7)
    expected, _ = model(z, u, f)
    cache, actual = None, []
    for i in range(z.size(1)):
        v, cache = model(z[:, i : i + 1], u[:, i : i + 1], f[:, i : i + 1], cache)
        actual.append(v)
        assert cache[2][0][0].shape[2] <= model.cfg.context - 1
    torch.testing.assert_close(torch.cat(actual, 1), expected)
    z[:, 4:] += 2
    poses[:, 4:] += 1
    changed, _ = model(z, u, model.features(poses))
    torch.testing.assert_close(changed[:, :4], expected[:, :4])


def test_rollout_uses_only_prefix_and_causal_pose():
    model, z, poses = fixture()
    prompt, noise = z[:, :3], torch.randn_like(z[:, 3:])
    a = model.rollout(prompt, poses, noise, steps=3)
    b = model.rollout(prompt.flip(0), poses.flip(0), noise.flip(0), steps=3)
    torch.testing.assert_close(a, b.flip(0))
    poses[:, 5:, 3] += 1
    c = model.rollout(prompt, poses, noise, steps=3)
    torch.testing.assert_close(c[:, :2], a[:, :2])
    assert not torch.allclose(a[:, 2:], c[:, 2:])
    with pytest.raises(ValueError, match="aligned"):
        model.rollout(prompt, poses[:, :-1], noise)


def test_camera_score_rejects_static_and_reversed_motion():
    frame = np.random.default_rng(11).integers(0, 256, (96, 192, 3), dtype=np.uint8)
    game = np.stack([np.roll(frame, i * 6, axis=1) for i in range(9)])
    poses = torch.zeros(len(game), 5)
    poses[:, 3] = torch.arange(len(game)) * 0.12
    assert camera_check(game, game, poses)["passed"]
    assert not camera_check(game, game[::-1], poses)["passed"]
    assert not camera_check(game, np.broadcast_to(frame, game.shape), poses)["passed"]
    assert not camera_check(game, np.zeros_like(game), poses)["passed"]


def test_dmd_sign_scale_and_stop_gradient():
    # tau=.75: reference predicts 1, fake predicts 1.5, generated=2.
    x, noisy, reference, fake = [
        torch.full((1, 1, 1, 1), v, requires_grad=True) for v in (2.0, 0.0, 4.0, 6.0)
    ]
    loss = dmd_loss(x, noisy, 0.75, reference, fake)
    loss.backward()
    assert x.grad.item() == pytest.approx(0.5)
    assert all(t.grad is None for t in (noisy, reference, fake))
    assert dmd_loss(x, noisy, 0.75, reference, reference).item() == 0


def test_stochastic_exit_and_detached_history():
    model, z, poses = fixture()
    prompt = z[:, :4]
    noise = torch.randn_like(z[:, 4:])
    extra = torch.randn(2, 3, 2, 3, 64)
    calls = []

    def trace(module, args, output):
        calls.append((torch.is_grad_enabled(), output[0], output[1]))

    handle = model.register_forward_hook(trace)
    try:
        sample = model.sample_normalized(
            prompt, poses, noise, 3, renoise=extra, exit_step=2
        )
    finally:
        handle.remove()
    assert [grad for grad, _, _ in calls] == [False] + [False, True, False] * 3
    # First call predicts a clean sample at tau=0; re-noise to 1/3.
    at_third = extra[:, :1, 0].lerp(noise[:, :1] + calls[1][1], 1 / 3)
    torch.testing.assert_close(sample[:, :1], at_third + (2 / 3) * calls[2][1])
    for _, _, (prev, levels, cache) in calls[3::3]:
        assert not prev.requires_grad and (levels == 1).all()
        assert all(not v.requires_grad for pair in cache for v in pair)
    # A later output cannot backpropagate into the earlier exit via either cache.
    first, last = torch.autograd.grad(sample[:, -1].sum(), (calls[2][1], calls[8][1]))
    assert not first.any() and last.abs().sum() > 0
    full = model.sample_normalized(prompt, poses, noise, 3, renoise=extra)
    rendered = model.rollout(prompt, poses, noise, steps=3, renoise=extra)
    torch.testing.assert_close(rendered, full * model.std + model.mean)
    extra[:, -1] += 4
    changed = model.rollout(prompt, poses, noise, steps=3, renoise=extra)
    torch.testing.assert_close(changed[:, :-1], rendered[:, :-1])
    assert not torch.allclose(changed[:, -1], rendered[:, -1])


def test_self_forcing_only_updates_active_model():
    parent, z, poses = fixture()
    trainer = RendererSelfForcing(
        parent, SelfForcingConfig(horizon=3, flow_steps=2, score_lr=1e-4)
    )
    original = {name: w.clone() for name, w in parent.state_dict().items()}
    prompt = z[:, :4]
    # Separate FP32 forward passes can differ by roundoff before squaring.
    initial = trainer.loss(prompt, poses, generator_step=True).item()
    assert initial < torch.finfo(torch.float32).eps ** 2
    score_loss, score_norm = trainer.update(prompt, poses, generator_step=False)
    assert score_loss > 0 and score_norm > 0
    torch.testing.assert_close(trainer.generator.state_dict(), original, rtol=0, atol=0)
    score = {name: w.clone() for name, w in trainer.score.state_dict().items()}
    assert not torch.equal(score["out.1.weight"], original["out.1.weight"])
    surrogate, norm = trainer.update(prompt, poses, generator_step=True)
    assert surrogate > 0 and norm > 0
    assert not torch.equal(trainer.generator.out[-1].weight, original["out.1.weight"])
    torch.testing.assert_close(trainer.score.state_dict(), score, rtol=0, atol=0)
    torch.testing.assert_close(parent.state_dict(), original, rtol=0, atol=0)
    assert all(not p.requires_grad and p.grad is None for p in parent.parameters())


def test_self_forcing_trainer_never_uses_recorded_suffix():
    net, z, poses = fixture()
    parent = dict(config=asdict(net.cfg), model=net.state_dict(), sha256="fixture")
    args = SimpleNamespace(
        horizon=3,
        flow_steps=2,
        score_updates=2,
        lr=2e-6,
        score_lr=4e-7,
        batch=1,
        seed=12,
        steps=1,
        seconds=60,
        device="cpu",
    )
    # One possible window per episode. Poisoning all recorded future images
    # must not change normalization, gradient updates or saved generator weights.
    weights, info = train(z, poses, [0, 1], "test", args, parent)
    z[:, 4:] = torch.nan
    other, _ = train(z, poses, [0, 1], "test", args, parent)
    torch.testing.assert_close(weights, other, rtol=0, atol=0)
    assert info["updates"] == 1 and info["score_updates"] == 2
    assert info["log"][0]["generator_grad_norm"] > 0
    assert info["sampler"] == "renoise"
    PoseRenderer(RendererConfig(**info["config"])).load_state_dict(weights)
