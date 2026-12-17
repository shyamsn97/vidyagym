"""Steering protocol regression tests independent of recordings and GPU access."""

import hashlib
import json

import numpy as np
import pytest
import torch

from examples.ror2.evaluate_scwm_fork import (
    branch_detail,
    quality_gate,
    state_scores,
    video_scores,
)
from examples.ror2.mira_clips import FRAMES, PROMPT, read_fork
from examples.ror2.scwm_fork import (
    fork_batch,
    make_model,
    predict,
    render_paths,
    segment,
)
from vidyagym.train.wm.renderer_training import (
    DiffusionForcing,
    RolloutForcingConfig,
    post_train,
    rollout_force,
)
from vidyagym.train.wm.self_forcing import SelfForcingConfig


def test_common_prefix_and_alignment(tmp_path):
    yaw = np.zeros((2, 72))
    yaw[:, 40:48] = np.array([[-9], [9]])
    heading = np.deg2rad(167 + np.pad(yaw.cumsum(1), ((0, 0), (1, 0))))
    look = np.stack([np.sin(heading), heading * 0, np.cos(heading)], -1)
    position = np.zeros_like(look)
    recording, cache = tmp_path / "fork.npz", tmp_path / "cache.pt"
    raw = dict(
        pixels=np.zeros((2, 73, 8, 16, 3), dtype=np.uint8),
        position=position,
        look=look,
        yaw=yaw,
        w=np.ones_like(yaw),
    )
    np.savez(recording, **raw)
    rgb, keys, controls = read_fork(recording)
    torch.save(
        dict(
            source="fork",
            rgb=rgb,
            keys=keys,
            look=controls,
            grid=(3, 6),
            tokens=torch.zeros(2, FRAMES, 18, 64),
        ),
        cache,
    )
    batch, _ = fork_batch(recording, cache)
    assert batch["cont"][:, PROMPT - 1, 0, 0].tolist() == [-9, 9]
    yaw_deg = batch["state"][:, :, 0, 3].rad2deg()
    assert yaw_deg[:, :PROMPT].abs().max() < 1e-5
    torch.testing.assert_close(yaw_deg[:, -1], torch.tensor([-72.0, 72.0]))
    window = segment(batch, 3, 15)
    assert window["state"].size(1) == 12 and window["disc"].size(1) == 11
    position[1, 40, 0] += 1
    np.savez(recording, **raw)
    with pytest.raises(ValueError, match="same camera"):
        fork_batch(recording, cache)


def test_rollout_ignores_future_images_states_and_branch_index():
    torch.manual_seed(2)
    model = make_model(tiny=True).eval()
    batch = dict(
        z=torch.randn(2, FRAMES, 1, 18, 64),
        state=torch.randn(2, FRAMES, 1, 5),
        present=torch.ones(2, FRAMES, 1, dtype=torch.bool),
        disc=torch.ones(2, FRAMES - 1, 1, 1, dtype=torch.long),
        cont=torch.zeros(2, FRAMES - 1, 1, 1),
        dt=torch.full((2, FRAMES - 1), 0.125),
    )
    batch["state"][1, :PROMPT] = batch["state"][0, :PROMPT]
    batch["z"][1, :PROMPT] = batch["z"][0, :PROMPT]
    batch["z"][:, PROMPT:] = torch.nan
    pred = predict(model, batch, seeds=(0,), steps=1)
    replay = render_paths(model, batch, pred["state"], seeds=(0,), steps=1)
    torch.testing.assert_close(replay, pred, atol=1e-5, rtol=1e-4)
    sampled = render_paths(
        model, batch, pred["state"], seeds=(0,), steps=2, stochastic=True
    )
    torch.testing.assert_close(sampled["generated"][0], sampled["generated"][1])
    for k in ("state", "generated"):
        assert torch.equal(pred[k][0], pred[k][1])
    batch["state"][:, PROMPT:] += 20
    batch["z"][:, PROMPT:] = 0
    changed = predict(model, batch, seeds=(0,), steps=1)
    for k in ("state", "generated"):
        torch.testing.assert_close(changed[k], pred[k])


def test_branch_metrics_reject_swapped_predictions():
    game = torch.stack([torch.zeros(FRAMES, 3, 4, 4), torch.ones(FRAMES, 3, 4, 4)])
    correct = game.repeat_interleave(3, 0)
    assert video_scores(correct, game)["matches"] == 6
    assert video_scores(correct.flip(0), game)["matches"] == 0
    poses = torch.zeros(2, FRAMES - PROMPT, 5)
    poses[:, -1, 3] = torch.tensor([-1.0, 1.0])
    assert not any(state_scores(poses.flip(0), poses)["correct_direction"])


def test_gate_checks_both_turns_and_excludes_prompt():
    game = torch.rand(2, FRAMES, 3, 96, 192)
    pred = game.repeat_interleave(3, 0)
    pred[:, :PROMPT] = 0
    scores = video_scores(pred, game)
    scores.update(branch_detail(pred, game))
    assert quality_gate(scores)["passed"]
    assert not quality_gate(dict(scores, edge_ratio=[1.0, 0.51]))["passed"]
    assert not quality_gate(dict(scores, matches=5))["passed"]
    scores["turns"]["positive"]["correct_db"] = [29.0] * 3
    assert not quality_gate(scores)["passed"]


def test_default_diffusion_objective_and_jitter_contract():
    class Probe:
        mean, std = 0.0, 1.0

        def features(self, c):
            return c

        def score_velocity(self, noisy, levels, features, history):
            self.inputs = noisy, levels, history
            return torch.zeros_like(noisy)

    probe = Probe()
    z = torch.randn(2, 128, 2, 3)
    torch.manual_seed(28)
    noise = torch.randn_like(z)
    levels = torch.rand(z.shape[:2])
    for objective in (DiffusionForcing(), DiffusionForcing(0.15, 0.2, 0.25)):
        torch.manual_seed(28)
        loss = objective(probe, z, None)
        torch.testing.assert_close(loss, (z - noise).square().mean())
        x, u, history = probe.inputs
        torch.testing.assert_close(x, noise.lerp(z, u[..., None, None]))
        if objective.history_jitter:
            assert (u == 0).any() and (u == 1).any()
            assert not torch.equal(history, z)
        else:
            assert torch.equal(history, z) and torch.equal(u, levels)
    with pytest.raises(ValueError):
        DiffusionForcing(0.6, 0.5)


def test_post_training_only_sees_visual_prompt():
    class Probe:
        def __init__(self, renderer, config):
            self.generator = renderer

        def train_step(self, images, states):
            assert images.shape[1] == states.shape[1] - 8
            assert images.isfinite().all()
            return {}

    z = torch.zeros(2, 16, 2, 3)
    z[:, 8:] = torch.nan
    _, log = post_train(
        torch.nn.Identity(),
        z,
        torch.zeros(2, 16, 5),
        prompt=8,
        config=SelfForcingConfig(horizon=8),
        cycles=1,
        seconds=1,
        trainer=Probe,
    )
    assert log["cycles"] == 1


def test_paid_post_training_requires_evaluated_parent(tmp_path):
    pytest.importorskip("modal")
    from examples.ror2.scwm_fork_modal import resume_inputs

    (tmp_path / "source.json").write_text(json.dumps({"sha256": "fixture"}))
    (tmp_path / "fit.json").write_text(json.dumps({"stage": "diffusion"}))
    (tmp_path / "renderer.safetensors").write_bytes(b"model")
    predictions = tmp_path / "predictions.safetensors"
    predictions.write_bytes(b"poses")
    gate = {
        "passed": False,
        "weights_sha256": hashlib.sha256(b"model").hexdigest(),
        "predictions_sha256": hashlib.sha256(b"poses").hexdigest(),
    }
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"gate": gate}))
    with pytest.raises(ValueError, match="passing evaluation"):
        resume_inputs(tmp_path, "self-forcing", "fixture")
    gate["passed"] = True
    metrics.write_text(json.dumps({"gate": gate}))
    assert resume_inputs(tmp_path, "self-forcing", "fixture") == (b"model", b"poses")
    with pytest.raises(ValueError, match="do not match"):
        resume_inputs(tmp_path, "self-forcing", "other fixture")
    predictions.write_bytes(b"changed")
    with pytest.raises(ValueError, match="passing evaluation"):
        resume_inputs(tmp_path, "self-forcing", "fixture")


def test_past_prefix_matches_streaming_kv_cache_and_rollout_forcing_trains():
    torch.manual_seed(7)
    model = make_model(tiny=True)
    net = model.renderer.eval()
    b, t = 2, 12
    z = torch.randn(b, t, 18, 64)
    cond = torch.randn(b, t, 1, 7)
    net.fit_stats(z)
    clean = (z - net.mean) / net.std
    with torch.no_grad():
        _, (_, full_kv) = net(clean[:, :-1], torch.ones(b, t - 1), cond[:, :-1])
        _, seq_cache = net(clean[:, :8], torch.ones(b, 8), cond[:, :8])
        for step in range(8, t):
            u = torch.full((b, 1), 0.3)
            noisy = torch.randn(b, 1, 18, 64)
            from_slice, _ = net(
                noisy, u, cond[:, step : step + 1], net.past_prefix(clean[:, :-1], full_kv, step)
            )
            from_seq, _ = net(noisy, u, cond[:, step : step + 1], seq_cache)
            torch.testing.assert_close(from_slice, from_seq, atol=1e-5, rtol=1e-4)
            _, seq_cache = net(
                clean[:, step : step + 1],
                torch.ones(b, 1),
                cond[:, step : step + 1],
                seq_cache,
            )
    initial = net.backbone.head.weight.detach().clone()
    cfg = RolloutForcingConfig(
        horizons=(2, 4),
        stage_steps=(2, 2),
        stage_weights=(1.0, 1.0),
        euler_steps=2,
        refresh_every=1,
        warmup_steps=1,
    )
    trained, log = rollout_force(net, z, cond, prompt=8, config=cfg, seconds=30)
    assert trained is net
    assert log["total_steps"] == 4
    assert [s["horizon"] for s in log["stages"]] == [2, 4]
    assert not torch.equal(initial, net.backbone.head.weight)


def test_rollout_forcing_parent_requires_verified_hashes_not_gate(tmp_path):
    pytest.importorskip("modal")
    from examples.ror2.scwm_fork_modal import resume_inputs

    (tmp_path / "source.json").write_text(json.dumps({"sha256": "fixture"}))
    (tmp_path / "fit.json").write_text(json.dumps({"stage": "diffusion"}))
    (tmp_path / "renderer.safetensors").write_bytes(b"model")
    predictions = tmp_path / "predictions.safetensors"
    predictions.write_bytes(b"poses")
    gate = {
        "passed": False,
        "weights_sha256": hashlib.sha256(b"model").hexdigest(),
        "predictions_sha256": hashlib.sha256(b"poses").hexdigest(),
    }
    (tmp_path / "metrics.json").write_text(json.dumps({"gate": gate}))
    assert resume_inputs(tmp_path, "rollout-forcing", "fixture") == (b"model", b"poses")
    predictions.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="evaluated parent"):
        resume_inputs(tmp_path, "rollout-forcing", "fixture")
