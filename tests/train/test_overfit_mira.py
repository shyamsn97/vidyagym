"""Integration checks for the vendored MIRA code and cached-latent adapter."""

import numpy as np
import pytest
import torch

from examples.ror2.evaluate_mira import (
    fork_scores,
    matched_inputs,
    psnr,
    refreshed_pairs,
    rollout,
)
from examples.ror2.fit_mira_decoder import TileDecoder, neighborhoods
from examples.ror2.mira_clips import cache_clips, read_fork
from examples.ror2.overfit_mira import (
    BUTTONS,
    FPS,
    FRAMES,
    HW,
    PROMPT,
    CachedMira,
    action_batch,
    make_config,
    pair,
    unpair,
)
from examples.ror2.replay_mira_clip import score


def test_fork_shares_prompt_and_seed_but_steers_in_opposite_directions(tmp_path):
    pixels = np.zeros((2, 73, 8, 16, 3), dtype=np.uint8)
    pixels[1] = 255
    yaw = np.zeros((2, 72))
    yaw[:, 40:48] = np.array([[-9], [9]])
    path = tmp_path / "pair.npz"
    np.savez(path, pixels=pixels, w=np.ones_like(yaw), yaw=yaw)
    rgb, keys, look = read_fork(path)
    assert torch.equal(rgb[0, :PROMPT], rgb[1, :PROMPT])
    assert rgb[1, PROMPT:].min() == 255
    with pytest.raises(ValueError, match="copies"):
        action_batch(keys, look, 3, "cpu")
    train = action_batch(keys, look, 4, "cpu")
    assert train.mouse_movements[:, PROMPT - 1, 0].tolist() == [-9, 9, -9, 9]
    prompt = torch.zeros(1, PROMPT // 2, 3, 6, 128)
    actions, noise = matched_inputs(prompt, keys, look, [3, 7], "cpu")
    torch.testing.assert_close(noise[:2], noise[2:])
    assert not actions.mouse_movements[:, : PROMPT - 1].any()
    assert actions.mouse_movements[:, PROMPT - 1, 0].tolist() == [-9, -9, 9, 9]
    assert not actions.mouse_movements[:, PROMPT - 1 + FPS :].any()
    game = rgb.float() / 255
    correct = fork_scores(game[:1], game[1:], game)
    swapped = fork_scores(game[1:], game[:1], game)
    assert all(row["correct_preferred"] == [True] for row in correct.values())
    assert all(row["correct_preferred"] == [False] for row in swapped.values())


def test_swappable_encoder_grid_and_dynamics_width():
    class Encoder:
        grid_hw = (6, 12)
        latent_channels = 8
        variant = "test"

        def encode(self, pixels):
            assert not torch.is_grad_enabled()
            return torch.randn(*pixels.shape[:2], 72, self.latent_channels)

    rgb = torch.zeros(1, FRAMES, *HW, 3, dtype=torch.uint8)
    keys = torch.zeros(1, FRAMES - 1, len(BUTTONS), dtype=torch.int)
    look = torch.zeros(1, FRAMES - 1, 2)
    clips = cache_clips(Encoder(), "ep0", rgb, keys, look)
    z = pair(clips["tokens"], clips["grid"])
    cfg = make_config(z).model_copy(
        update=dict(hidden_dim=128, n_head=2, n_kv_head=1, n_layers=2)
    )
    model = CachedMira(cfg, channels=8, spatial_stride=16)
    assert model.bos.shape == (6, 12, 16)
    assert torch.isfinite(model(z, action_batch(keys, look, 1, "cpu")))


def test_frame_pairs_are_lossless_and_chronological():
    z = torch.arange(2 * FRAMES * 18 * 64).reshape(2, FRAMES, 18, 64)
    packed = pair(z, (3, 6))
    assert packed.shape == (2, FRAMES // 2, 3, 6, 128)
    assert torch.equal(packed[:, 1, 0, 0, 64:], z[:, 3, 0])
    assert torch.equal(unpair(packed), z)


def test_ablation_has_identical_noise_and_prompt_controls():
    keys = torch.ones(FRAMES - 1, len(BUTTONS), dtype=torch.int)
    look = torch.ones(FRAMES - 1, 2)
    z = torch.zeros(1, PROMPT // 2, 3, 6, 128)
    a, noise = matched_inputs(z, keys, look, [1, 2], "cpu")
    assert torch.equal(noise[:2], noise[2:])
    assert not torch.equal(noise[0], noise[1])
    for controls in (a.key_presses, a.mouse_movements):
        assert controls[:2].all() and controls[2:, : PROMPT - 1].all()
        assert not controls[2:, PROMPT - 1 :].any()
    with pytest.raises(ValueError):
        matched_inputs(z.repeat(1, 5, 1, 1, 1), keys, look, [1], "cpu")


@pytest.mark.parametrize("full_history", [False, True])
def test_mira_backward_and_causal_rollout(full_history):
    z = torch.randn(1, FRAMES // 2, 3, 6, 128)
    cfg = make_config(z).model_copy(
        update=dict(hidden_dim=128, n_head=2, n_kv_head=1, n_layers=2)
    )
    model = CachedMira(cfg)
    keys = torch.zeros(FRAMES - 1, len(BUTTONS), dtype=torch.int)
    look = torch.zeros(FRAMES - 1, 2)
    # Control 9 belongs to the *second* generated pair, never the first.
    look[PROMPT + 1] = 15
    prompt = z[:, : PROMPT // 2]
    actions, noise = matched_inputs(prompt, keys, look, [0], "cpu")
    loss = model(model.normalize_tokens(z.repeat(2, 1, 1, 1, 1)), actions)
    loss.backward()
    assert torch.isfinite(loss) and model.bos.grad is not None
    seen = []
    hook = model.action_encoder.register_forward_pre_hook(
        lambda _, inputs: seen.append(inputs[0].mouse_movements[0, -2:].clone())
    )
    out = rollout(
        model.eval(), prompt, actions, noise[:, :2], full_history=full_history, steps=2
    )
    hook.remove()
    torch.testing.assert_close(seen[0], look[7:9])
    torch.testing.assert_close(seen[1], look[9:11])
    torch.testing.assert_close(out[0, :-1], out[1, :-1])
    torch.testing.assert_close(out[:1, : PROMPT // 2], prompt)
    assert torch.isfinite(out).all()
    forced = refreshed_pairs(
        model, z, actions.slice_batch(0, 1), noise[:1, :2], steps=2
    )
    torch.testing.assert_close(
        forced[:, : PROMPT // 2 + 1], out[:1, : PROMPT // 2 + 1], atol=1e-5, rtol=1e-5
    )


def test_scores_exclude_prompt():
    game = torch.zeros(1, FRAMES, 3, 2, 2)
    pred = torch.ones_like(game)
    pred[:, :PROMPT] = 0
    assert psnr(pred, game) == [0.0]


@pytest.mark.parametrize("binary", [False, True])
def test_clip_decoder_has_no_sequence_or_batch_index(binary):
    tokens = torch.randn(2, 3, 18, 64)
    decoder = TileDecoder(binary=binary).eval()
    frames = decoder.decode(tokens)
    assert frames.shape == (2, 3, 3, *HW)
    torch.testing.assert_close(decoder.decode(tokens.flip((0, 1))), frames.flip((0, 1)))
    torch.testing.assert_close(decoder.decode(tokens[:1, 1:2]), frames[:1, 1:2])
    patches = neighborhoods(tokens).view(2, 3, 18, 64, 9)
    torch.testing.assert_close(patches[..., 4], tokens)


def test_worst_generated_frame_and_exact_rgb_accounting():
    game = torch.zeros(1, FRAMES, 3, 2, 2)
    pred = game.repeat(2, 1, 1, 1, 1)
    pred[:, :PROMPT] = 1
    pred[1, 13, 0, 1, 1] = 2 / 255
    metrics = score(pred, game)
    assert metrics["worst_row"] == 1 and metrics["worst_frame"] == 13
    assert metrics["max_error_8bit"] == 2
    assert metrics["nonmatching_pixels"] == [0, 1]
    assert metrics["exact_frames"] == [32, 31]
    assert metrics["exact_pixel_fraction"] == 1 - 1 / (2 * (FRAMES - PROMPT) * 4)
