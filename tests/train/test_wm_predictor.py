"""CPU checks for chronological alignment, cache isolation and self-contained checkpoints."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vidyagym.train.wm import (
    ImageCodec,
    PredictorConfig,
    VisualWorldModel,
    precompute_latents,
)


def tiny_model(**kwargs):
    return VisualWorldModel(
        PredictorConfig(
            dim=32,
            layers=2,
            heads=4,
            context=3,
            frame_hw=(32, 64),
            disc_heads=[2],
            disc_names=["w"],
            cont_names=["yaw"],
            **kwargs,
        )
    )


@pytest.mark.parametrize("motion", [None, {"yaw": [-2.8, 0]}])
def test_streaming_equals_causal_batch_after_cache_wrap(motion):
    model = tiny_model(motion_px=motion, motion_lag=2).eval()
    z = torch.randn(2, 7, 2, 64)
    disc = torch.randint(2, (2, 7, 1))
    cont = torch.randn(2, 7, 1)
    dt = torch.rand(2, 7)
    expected, _ = model(z, disc, cont, dt)
    for i in range(7):
        mem = model.init_memory(
            z[:, : i + 1],
            is_latent=True,
            prefix_disc=disc[:, :i],
            prefix_cont=cont[:, :i],
            prefix_dt=dt[:, :i],
        )
        out, nxt = model.step(mem, disc[:, i], cont[:, i], dt=dt[:, i], decode=False)
        torch.testing.assert_close(
            out.z_next[:, 0], expected[:, i], atol=2e-6, rtol=1e-5
        )
        assert nxt.pred_mem["kv"][0][0].size(2) <= 2
    alt, _ = model.step(mem, disc[:, -1], cont[:, -1] + 5, dt=dt[:, -1], decode=False)
    replay, _ = model.step(mem, disc[:, -1], cont[:, -1], dt=dt[:, -1], decode=False)
    assert not torch.equal(alt.z_next, out.z_next)
    assert torch.equal(replay.z_next, out.z_next)


def test_transport_shifts_unpacked_cells_at_the_configured_lag(tmp_path):
    model = tiny_model(motion_px={"yaw": [8, 0]}, motion_lag=2).eval()
    with torch.no_grad():
        model.readout[-1].weight.zero_()
        model.readout[-1].bias.zero_()
        model.readout[-1].bias[64:] = 50
    grid = torch.arange(8.0).expand(1, 4, 4, 8)
    z = torch.nn.functional.pixel_unshuffle(grid, 4).flatten(2).transpose(1, 2)
    z = z[:, None].expand(-1, 4, -1, -1)
    disc = torch.zeros(1, 4, 1)
    yaw = torch.tensor([[[1.0], [0.0], [0.0], [0.0]]])
    dt = torch.full((1, 4), 0.125)
    model.save_pretrained(tmp_path)
    restored = VisualWorldModel.from_pretrained(tmp_path).eval()
    pred, _ = restored(z, disc, yaw, dt)
    torch.testing.assert_close(pred[:, [0, 1, 3]], z[:, [0, 1, 3]])
    torch.testing.assert_close(pred[:, 2], (z[:, 2] - 1).clamp_min(0))
    soft, _ = restored(z, disc, yaw * 0.75, dt)
    restored.config.hard_transport = True
    hard, _ = restored(z, disc, yaw * 0.75, dt)
    torch.testing.assert_close(hard, pred)
    assert not torch.equal(hard, soft)
    restored.train()
    training, _ = restored(z, disc, yaw * 0.75, dt)
    torch.testing.assert_close(training, soft)
    with pytest.raises(ValueError, match="motion"):
        tiny_model(motion_px={"unknown": [1, 0]})


def test_loss_targets_next_observation_and_uses_no_future_inputs():
    model = tiny_model()
    z = torch.randn(1, 6, 2, 64)
    disc = torch.zeros(1, 5, 1)
    cont = torch.randn(1, 5, 1)
    dt = torch.full((1, 5), 0.125)
    loss, _ = model.training_step(dict(z=z, disc=disc, cont=cont, dt=dt))
    pred, _ = model(z[:, :-1], disc, cont, dt)
    torch.testing.assert_close(loss, ((pred - z[:, 1:]) ** 2).mean())
    loss.backward()
    assert model.control[0].weight.grad.abs().sum() > 0
    z[:, 3:] *= -1
    cont[:, 3:] += 20
    other, _ = model(z[:, :-1], disc, cont, dt)
    torch.testing.assert_close(pred[:, :3], other[:, :3])
    with pytest.raises(ValueError, match="one agent"):
        PredictorConfig(agent_ids=["a", "b"])


def test_single_frame_codec_cache_and_reload(tmp_path):
    from diffusers import AutoencoderTiny

    codec = ImageCodec(AutoencoderTiny(), (32, 64), "test")
    info = dict(
        agent_ids=["a"],
        video_fps=8,
        disc_heads=[2],
        disc_names=["w"],
        cont_names=["yaw"],
    )
    pixels = np.random.default_rng(5).integers(
        256, size=(4, 1, 32, 64, 3), dtype=np.uint8
    )

    class Fixture:
        episodes = [{"episode_idx": 9, "video_files": {"a": "test.mp4"}}]

        def __len__(self):
            return 1

        def read_episode(self, i, load_video=False):
            assert load_video
            return SimpleNamespace(
                n_obs=4, n_transitions=3, pixels=pixels, state=np.zeros((4, 1, 0))
            )

    ds = Fixture()
    ds.info = info
    ds.root = tmp_path
    cache = precompute_latents(ds, codec, tmp_path / "cache", device="cpu")
    x = torch.from_numpy(pixels[:, 0]).permute(0, 3, 1, 2)[None].float() / 255
    z = codec.encode(x)
    with np.load(cache / "ep_000009.npz") as file:
        np.testing.assert_allclose(
            file["latents"][:, 0], z[0, 1:].numpy(), atol=1e-3, rtol=1e-3
        )
    model = VisualWorldModel.from_dataset(ds, codec, dim=32, heads=2, layers=1).eval()
    model.save_pretrained(tmp_path / "checkpoint")
    restored = VisualWorldModel.from_pretrained(tmp_path / "checkpoint").eval()
    assert not any(p.requires_grad for p in restored.codec.parameters())
    outputs = []
    for net in (model, restored):
        mem = net.init_memory(x[:, :1])
        out, _ = net.step(mem, torch.ones(1, 1), torch.zeros(1, 1))
        assert out.frames.shape == (1, 1, 1, 3, 32, 64)
        outputs.append(out.frames)
    torch.testing.assert_close(*outputs)


def test_g2_windows_keep_outgoing_actions_aligned_across_episodes(tmp_path):
    from examples.ror2.train_predictor import load_windows

    episodes = []
    for i in range(2):
        tick = 100 * i + np.arange(60)
        episodes.append(
            SimpleNamespace(
                schema_version=2,
                agent_ids=["a"],
                episode_idx=i,
                n_obs=61,
                n_transitions=60,
                valid=np.ones(60, bool),
                done=np.zeros(60, bool),
                t_s=np.arange(61) / 8,
                disc_action=tick[:, None, None],
                cont_action=tick[:, None, None].astype(np.float32),
            )
        )
        np.savez(tmp_path / f"ep_{i:06d}.npz", latents=(tick + 1)[:, None, None, None])
    ds = SimpleNamespace(
        episodes=[{"split": "train", "episode_idx": i} for i in range(2)],
        read_episode=episodes.__getitem__,
    )
    keys, batch = load_windows(ds, tmp_path, "train", 8, single=True, device="cpu")
    assert keys == [(0, 25)]
    assert batch(slice(None))["disc"][0, 15:, 0].tolist() == list(range(40, 56))
    episodes[1].valid[17] = False
    keys, batch = load_windows(ds, tmp_path, "train", 8, device="cpu")
    assert (1, 2) not in keys and (1, 18) in keys
    samples = batch(slice(None))
    assert torch.equal(samples["z"][:, :-1, 0], samples["disc"])
    keys, batch = load_windows(
        ds, tmp_path, "train", 8, episodes=[0], horizon=8, stride=16, device="cpu"
    )
    assert keys == [(0, 1), (0, 17), (0, 33)]
    assert batch(slice(None))["disc"].shape == (3, 23, 1)


def test_rollout_never_uses_future_frames_or_capture_times():
    from examples.ror2.train_predictor import drift_diagnostic, rollout

    model = tiny_model().eval()
    batch = dict(
        z=torch.randn(1, 32, 2, 64),
        disc=torch.randint(2, (1, 31, 1)),
        cont=torch.randn(1, 31, 1),
        dt=torch.full((1, 31), 0.125),
    )
    pred = rollout(model, batch)
    drift = drift_diagnostic(model, batch, pred)
    assert drift["generated_history"]["1"] == pytest.approx(drift["real_history"]["1"])
    batch["z"][:, 16:] = torch.nan
    batch["dt"][:, 15:] = torch.nan
    assert torch.equal(pred, rollout(model, batch))


@pytest.mark.parametrize("horizon", [2, 4, 8])
def test_training_feedback_matches_simulator_and_backpropagates(horizon):
    model = tiny_model()
    n = 4 + horizon
    batch = dict(
        z=torch.randn(2, n, 2, 64),
        disc=torch.randint(2, (2, n - 1, 1)),
        cont=torch.randn(2, n - 1, 1),
        dt=torch.full((2, n - 1), 0.125),
    )
    batch["dt"][:, 3:] = torch.nan
    mem = model.init_memory(
        batch["z"][:, :4],
        is_latent=True,
        prefix_disc=batch["disc"][:, :3],
        prefix_cont=batch["cont"][:, :3],
        prefix_dt=batch["dt"][:, :3],
    )
    future = []
    for i in range(3, n - 1):
        out, mem = model.step(
            mem, batch["disc"][:, i], batch["cont"][:, i], decode=False
        )
        future.append(out.z_next)
    predictions = []
    hook = model.readout.register_forward_hook(lambda m, x, y: predictions.append(y))
    loss, stats = model.training_step(batch, rollout_steps=horizon)
    hook.remove()
    expected = (torch.cat(future, 1) - batch["z"][:, 4:]).square().mean()
    torch.testing.assert_close(stats["rollout_mse"], expected)
    torch.testing.assert_close(loss.detach(), (stats["mse"] + expected) / 2)
    grad = torch.autograd.grad(
        predictions[-1].sum(), predictions[0], retain_graph=True
    )[0]
    assert grad[:, -1].abs().sum() > 0
    loss.backward()
    assert torch.isfinite(model.control[0].weight.grad).all()
    with pytest.raises(ValueError, match="real frame"):
        model.training_step(batch, rollout_steps=n)


def test_full_episode_has_one_seed_and_never_resets_or_skips_a_control():
    from examples.ror2.overfit_episode import simulate

    class Counter:
        def init_memory(self, first, *, is_latent):
            assert is_latent
            return first

        def step(self, memory, disc, cont, *, decode):
            assert not decode
            nxt = memory + (disc + cont)[:, None, None, :]
            return SimpleNamespace(z_next=nxt), nxt

    seed = torch.full((1, 1, 1, 1), 7.0)
    disc = torch.ones(1, 184, 1)
    cont = torch.arange(184.0).view(1, 184, 1)
    result = simulate(Counter(), seed, disc, cont)
    torch.testing.assert_close(result, seed + (disc + cont).cumsum(1).unsqueeze(2))
    with pytest.raises(ValueError, match="one initial image"):
        simulate(Counter(), seed.expand(1, 2, 1, 1), disc, cont)


def test_probe_preserves_action_pairs_and_reverses_only_the_camera():
    from examples.ror2.branch_episode import controls

    ticks = torch.arange(16)
    disc = (ticks % 2).view(1, 16, 1)
    cont = torch.stack((ticks, -ticks, ticks * 0 + 0.5), 1)[None]
    d, c = controls(disc, cont, ["pitch", "yaw", "cursor_x"])
    assert torch.equal(d[0], disc[0]) and torch.equal(c[0], cont[0])
    assert not d[1].any() and not c[1, :, :2].any()
    assert (c[:, :, 2] == 0.5).all()
    assert torch.equal(d[2], d[0]) and torch.equal(c[2, :, :2], -c[0, :, :2])
    assert torch.equal(c[3, :, 0].sort().values, ticks)
    assert torch.equal(d[3, :, 0], c[3, :, 0] % 2)


def test_fork_is_yaw_only_and_rejects_different_starts_or_missing_turns():
    from examples.ror2.branch_episode import END, FORK, command, match

    actions = np.array([[command(t, side) for t in range(END)] for side in (-1, 1)])
    assert np.array_equal(*actions[:, :, 0])
    assert np.flatnonzero(actions[0, :, 1] != actions[1, :, 1]).tolist() == list(
        range(FORK, FORK + 8)
    )
    pos = np.zeros((2, END + 1, 3))
    pos[:, -1, 0] = [-5, 5]
    look = np.zeros_like(pos)
    look[:, :, 2] = 1
    rgb = np.zeros((2, END + 1, 8, 8, 3), dtype=np.uint8)
    assert not match(pos, look, rgb)["matched"]
    look[:, -1] = [[-1, 0, 0], [1, 0, 0]]
    assert match(pos, look, rgb)["matched"]
    pos[1, FORK, 0] = 1
    assert not match(pos, look, rgb)["matched"]


def test_scale_memorization_schedule_balancing_and_grid_selection():
    from examples.ror2.scale_memorization import (
        balanced_batches,
        pick_grid_episodes,
        scheduled_sampling_prob,
    )

    assert scheduled_sampling_prob(0.0) == 0.0
    assert scheduled_sampling_prob(0.25) == pytest.approx(0.425)
    assert scheduled_sampling_prob(0.50) == pytest.approx(0.85)
    assert scheduled_sampling_prob(1.0) == pytest.approx(0.85)

    # 8 episodes, batch size 2, 16 steps = exactly 4 passes per episode.
    batches = balanced_batches(8, 2, 16, seed=42)
    assert len(batches) == 16 and all(len(b) == 2 and len(set(b)) == 2 for b in batches)
    counts = [sum(ep in b for b in batches) for ep in range(8)]
    assert counts == [4] * 8

    # Grid always includes episode 0, worst episode, and ep 12 (snow) when available.
    metrics = [{"episode": i, "rollout_vs_codec": 30.0 - (5.0 if i == 7 else 0.0)} for i in range(16)]
    picked = pick_grid_episodes(metrics)
    assert len(picked) == 4 and len(set(picked)) == 4
    assert picked[0] == 0 and 7 in picked and 12 in picked

