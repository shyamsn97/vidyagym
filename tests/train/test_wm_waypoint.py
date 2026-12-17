"""Fast CPU unit tests for `WaypointWorldModel` (clean-room MIT Waypoint-1.5 + LoRA + SCWM)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from vidyagym.train.wm import (
    WaypointWorldModel,
    WorldModelEnv,
    merge_lora,
    tiny_waypoint_config,
    unmerge_lora,
)
from vidyagym.train.wm.codecs import TAEHVCodec


class _TrimmedVideo(torch.nn.Module):
    frames_to_trim = 3

    def encode_video(self, pixels, **kwargs):
        return pixels[:, ::4]

    def decode_video(self, z, **kwargs):
        return z[:, :, :3].repeat_interleave(4, dim=1)[:, self.frames_to_trim :]


def test_video_tail_uses_last_rgb_and_preserves_alignment() -> None:
    codec = TAEHVCodec(_TrimmedVideo(), frame_hw=(2, 4), spatial_compression=1, c_lat=3)
    pixels = torch.arange(8).float().view(1, 8, 1, 1, 1).expand(2, 8, 3, 2, 4) / 8
    tokens, tail = codec.encode_with_tail(pixels)
    assert torch.equal(tokens, codec.encode(pixels))
    assert tail is not None and not torch.equal(tail, tokens[:, -1:])
    flushed = codec.decode(tokens, tail=tail)
    duplicate = codec.decode(tokens)
    assert flushed.shape == pixels.shape
    assert torch.equal(flushed[:, :-3], duplicate[:, :-3])
    assert torch.equal(flushed[:, -3:], pixels[:, -1:].expand_as(flushed[:, -3:]))
    assert not torch.equal(flushed[:, -3:], duplicate[:, -3:])
    codec.taehv.frames_to_trim = 0
    untrimmed, tail = codec.encode_with_tail(pixels)
    assert tail is None and codec.decode(untrimmed).shape == pixels.shape


def test_predicted_video_tail_does_not_advance_simulation_or_rng() -> None:
    cfg = tiny_waypoint_config(temporal_chunk=4, use_state_dynamics=False, predict_decode_tail=True)
    model = WaypointWorldModel(cfg, load_codec=False, load_base=False).eval()
    codec = TAEHVCodec(_TrimmedVideo(), frame_hw=(1, 8), spatial_compression=1, patch_size=1, c_lat=8)
    model.attach_codec(codec)
    ctx = torch.randn(1, 2, cfg.tokens_per_frame, cfg.latent_channels)
    mem = model.init_memory(ctx, is_latent=True)
    disc = torch.zeros(1, 1, 4, 3, dtype=torch.long)
    cont = torch.zeros(1, 1, 4, 2)
    noise = torch.randn(4, 1, 1, 8, 1, 8)
    _, plain = model.step(mem, disc, cont, decode=False, fixed_eps=noise)
    rng = torch.get_rng_state()
    out, rendered = model.step(mem, disc, cont, decode=True, fixed_eps=noise)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(plain.z, rendered.z)
    torch.testing.assert_close(plain.pred_mem, rendered.pred_mem, rtol=0, atol=0)
    tail = model.sample_decode_tail(plain.pred_mem, batch_size=1)
    expected = codec.decode(torch.cat([mem.z, plain.z], dim=1), tail=tail)
    assert torch.equal(out.frames[:, 0], expected[:, -4:])


def test_tiny_waypoint_forward_and_training_step() -> None:
    cfg = tiny_waypoint_config()
    model = WaypointWorldModel(cfg, load_codec=True, load_base=False)
    assert model.lora_count > 0

    b, t = 2, 4
    batch = {
        "z": torch.randn(b, t, cfg.tokens_per_frame, cfg.latent_channels),
        "disc": torch.randint(0, 2, (b, t, cfg.temporal_chunk, len(cfg.disc_heads))),
        "cont": torch.randn(b, t, cfg.temporal_chunk, cfg.cont_dim),
        "state_chunk": torch.randn(b, t, cfg.temporal_chunk, cfg.state_dim),
    }
    model.train()
    loss, info = model.training_step(batch)
    assert torch.isfinite(loss)
    assert "x0_mse" in info
    loss.backward()

    # Verify frozen base weights received NO gradients while LoRA & adapters received gradients
    base_grads = [p.grad for n, p in model.dit.named_parameters() if ".lora_" not in n]
    assert all(g is None for g in base_grads)
    lora_grads = [p.grad for n, p in model.dit.named_parameters() if ".lora_" in n]
    assert any(g is not None and g.abs().sum() > 0 for g in lora_grads)


def test_lora_merge_unmerge_exact_equivalence() -> None:
    cfg = tiny_waypoint_config(lora_r=4, lora_alpha=8.0)
    model = WaypointWorldModel(cfg, load_codec=True, load_base=False).eval()

    # Set non-zero lora_b so adapter contributes non-trivial delta
    with torch.no_grad():
        for n, p in model.dit.named_parameters():
            if n.endswith(".lora_b"):
                p.normal_(0.0, 0.05)

    z = torch.randn(1, 3, cfg.latent_channels, cfg.grid_hw[0] * cfg.patch_size, cfg.grid_hw[1] * cfg.patch_size)
    sigma = torch.tensor([[0.0, 0.75, 0.3]])
    with torch.no_grad():
        y_unmerged, _ = model.dit.forward_latents(z, sigma)
        merge_lora(model.dit)
        y_merged, _ = model.dit.forward_latents(z, sigma)
        unmerge_lora(model.dit)
        y_restored, _ = model.dit.forward_latents(z, sigma)

    assert torch.allclose(y_unmerged, y_merged, atol=1e-5)
    assert torch.allclose(y_unmerged, y_restored, atol=1e-5)


def test_zero_init_adapters_exact_zero_at_init() -> None:
    cfg = tiny_waypoint_config()
    model = WaypointWorldModel(cfg, load_codec=True, load_base=False).eval()

    disc = torch.randint(0, 2, (2, 3, cfg.temporal_chunk, len(cfg.disc_heads)))
    cont = torch.randn(2, 3, cfg.temporal_chunk, cfg.cont_dim)
    state = torch.randn(2, 3, cfg.temporal_chunk, cfg.state_dim)

    with torch.no_grad():
        act_res = model.action_adapter.build_residual(disc, cont)
        st_res = model.state_adapter(state, training=False)  # type: ignore[misc]
    assert torch.all(act_res == 0.0)
    assert st_res is not None and all(torch.all(r == 0.0) for r in st_res)


def test_state_dynamics_step_and_world_model_env_drop_in(tmp_path: Path) -> None:
    cfg = tiny_waypoint_config()
    model = WaypointWorldModel(cfg, load_codec=True, load_base=False)

    # 1. State dynamics training step
    st_batch = {
        "state": torch.randn(2, 8, cfg.state_dim),
        "disc": torch.randint(0, 2, (2, 8, cfg.n_agents, len(cfg.disc_heads))),
        "cont": torch.randn(2, 8, cfg.n_agents, cfg.cont_dim),
        "reward": torch.randn(2, 8, cfg.n_agents),
        "done": torch.zeros(2, 8),
    }
    st_loss, _ = model.state_training_step(st_batch)
    assert torch.isfinite(st_loss)
    st_loss.backward()

    # 2. Lightweight adapter save/load round-trip
    ckpt = model.save_adapter(tmp_path / "adapter")
    assert (ckpt / "adapter_model.safetensors").is_file()
    reloaded = WaypointWorldModel.from_adapter(ckpt, load_base=False, load_codec=True)

    # 3. WorldModelEnv 1:1 drop-in (both state and scwm modes)
    seed_clip = {
        "init_obs": np.random.randn(2, cfg.state_dim).astype(np.float32),
        "init_state": np.random.randn(cfg.state_dim).astype(np.float32),
        "init_rgb": np.zeros(cfg.state_dim, dtype=np.float32),
    }
    for mode in ("state", "scwm"):
        env = WorldModelEnv(reloaded, [seed_clip], mode=mode, sample_steps=4, state_steps=2, max_steps=4)
        obs, _ = env.reset(seed=0)
        assert obs["state"] is not None
        action = env.action_space.sample()
        obs2, rew, term, trunc, info = env.step(action)
        assert isinstance(rew, float)
        assert isinstance(term, bool) and isinstance(trunc, bool)
        assert obs2["state"] is not None


def test_semantic_action_adapter_maps_by_name_any_order() -> None:
    from vidyagym.train.wm.waypoint import VK_CODES

    # Even if a legacy dataset stored pitch before yaw, name-based lookup maps yaw -> col 0 & pitch -> col 1
    cfg = tiny_waypoint_config(
        env_id="any_game/task",
        disc_heads=[2, 2, 2],
        disc_names=["mouse_left", "space", "w"],
        cont_dim=3,
        cont_names=["pitch", "yaw", "scroll"],
        mouse_scale=0.1,
    )
    model = WaypointWorldModel(cfg, load_codec=True, load_base=False).eval()
    disc = torch.tensor([[[1, 0, 1]]], dtype=torch.long)  # mouse_left=1, space=0, w=1
    cont = torch.tensor([[[4.0, -10.0, 2.0]]], dtype=torch.float32)  # pitch=4, yaw=-10, scroll=2
    ctrl = model.action_adapter.build_ctrl_vec(disc, cont)

    assert torch.isclose(ctrl[0, 0, 0], torch.tensor(-1.0))  # yaw * 0.1 -> mouse_dx
    assert torch.isclose(ctrl[0, 0, 1], torch.tensor(0.4))   # pitch * 0.1 -> mouse_dy
    assert torch.isclose(ctrl[0, 0, 258], torch.tensor(2.0)) # scroll -> col 258
    assert ctrl[0, 0, 2 + VK_CODES["mouse_left"]].item() == 1.0
    assert ctrl[0, 0, 2 + VK_CODES["space"]].item() == 0.0
    assert ctrl[0, 0, 2 + VK_CODES["w"]].item() == 1.0


def test_zero_init_dt_adapter_and_full_noise_determinism() -> None:
    cfg = tiny_waypoint_config(temporal_chunk=1)
    model = WaypointWorldModel(cfg, load_codec=True, load_base=False).eval()

    # Zero-init dt_adapter produces exact zero at init for both 60 FPS and 32 FPS
    dt_60 = torch.full((2, 3), 4.0 / 60.0)
    dt_32 = torch.full((2, 3), 4.0 / 32.0)
    with torch.no_grad():
        assert torch.all(model.dt_adapter(dt_60) == 0.0)
        assert torch.all(model.dt_adapter(dt_32) == 0.0)

    # Full 6D noise trace guarantees bit-for-bit identical 4-step rollout replay
    z_ctx = torch.randn(1, 2, cfg.tokens_per_frame, cfg.latent_channels)
    mem1 = model.init_memory(z_ctx, is_latent=True)
    mem2 = model.init_memory(z_ctx, is_latent=True)
    disc_a = torch.tensor([[[[1, 0, 0]]]], dtype=torch.long)
    cont_a = torch.tensor([[[[0.5, -0.2]]]], dtype=torch.float32)
    disc_b = torch.tensor([[[[0, 1, 1]]]], dtype=torch.long)
    cont_b = torch.tensor([[[[-0.5, 0.2]]]], dtype=torch.float32)

    n_steps = len(cfg.scheduler_sigmas) - 1
    h_l, w_l = cfg.grid_hw[0] * cfg.patch_size, cfg.grid_hw[1] * cfg.patch_size
    noise_trace = torch.randn(n_steps, 1, 1, cfg.latent_channels, h_l, w_l)

    out1, _ = model.step(mem1, disc_a, cont_a, decode=False, steps=n_steps, fixed_eps=noise_trace)
    out2, _ = model.step(mem2, disc_a, cont_a, decode=False, steps=n_steps, fixed_eps=noise_trace)
    assert out1.z_next is not None and out2.z_next is not None
    assert torch.allclose(out1.z_next, out2.z_next, atol=0.0, rtol=0.0)

    # Different actions from identical prefix + noise diverge cleanly
    mem3 = model.init_memory(z_ctx, is_latent=True)
    out3, _ = model.step(mem3, disc_b, cont_b, decode=False, steps=n_steps, fixed_eps=noise_trace)
    assert out3.z_next is not None
    assert not torch.allclose(out1.z_next, out3.z_next, atol=1e-5)


def test_video_reward_head_without_state_dynamics() -> None:
    cfg = tiny_waypoint_config(state_dim=0, use_state_dynamics=False, reward_head_type="video", temporal_chunk=1)
    model = WaypointWorldModel(cfg, load_codec=True, load_base=False)
    assert model.state_dynamics is None
    assert model.video_reward_head is not None

    b, t = 2, 4
    batch = {
        "z": torch.randn(b, t, cfg.tokens_per_frame, cfg.latent_channels),
        "disc": torch.randint(0, 2, (b, t, cfg.temporal_chunk, len(cfg.disc_heads))),
        "cont": torch.randn(b, t, cfg.temporal_chunk, cfg.cont_dim),
        "reward": torch.randn(b, t, cfg.temporal_chunk),
        "done": torch.zeros(b, t, cfg.temporal_chunk),
        "valid": torch.ones(b, t, cfg.temporal_chunk, dtype=torch.bool),
    }
    model.train()
    loss, info = model.training_step(batch)
    assert torch.isfinite(loss)
    assert "video_reward_ce" in info and "video_done_bce" in info
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.video_reward_head.parameters())

    # WorldModelEnv works in video mode with reward + done from video_reward_head
    model.eval()
    seed_clip = {
        "init_z": torch.randn(1, 2, cfg.tokens_per_frame, cfg.latent_channels).numpy(),
        "init_rgb": np.zeros(cfg.latent_channels, dtype=np.float32),
        "is_latent": True,
    }
    env = WorldModelEnv(model, [seed_clip], mode="video", sample_steps=4, max_steps=4)
    env.reset(seed=0)
    _, rew, term, trunc, step_info = env.step(env.action_space.sample())
    assert isinstance(rew, float)
    assert step_info["has_outcomes"] is True
    assert isinstance(term, bool) and isinstance(trunc, bool)


def test_strict_adapter_save_load_and_hub_validation(tmp_path: Path, monkeypatch) -> None:
    import pytest
    from safetensors.torch import load_file, save_file

    from vidyagym.cli.wm import validate_adapter_bundle

    cfg = tiny_waypoint_config()
    model = WaypointWorldModel(cfg, load_codec=True, load_base=False)
    ckpt = model.save_adapter(tmp_path / "good_adapter")
    assert (ckpt / "README.md").is_file()
    assert (ckpt / "vidyagym_meta.json").is_file()
    validate_adapter_bundle(ckpt)

    # 1. Missing adapter_model.safetensors must fail loudly
    missing_dir = tmp_path / "missing_adapter"
    missing_dir.mkdir()
    cfg.save_pretrained(missing_dir)
    with pytest.raises(FileNotFoundError, match="Missing required adapter weights"):
        WaypointWorldModel.from_adapter(missing_dir, load_base=False, load_codec=True)

    # 2. Missing key inside adapter_model.safetensors must raise RuntimeError
    corrupt_dir = tmp_path / "corrupt_adapter"
    corrupt_dir.mkdir()
    cfg.save_pretrained(corrupt_dir)
    sd = load_file(str(ckpt / "adapter_model.safetensors"), device="cpu")
    first_key = next(iter(sd.keys()))
    del sd[first_key]
    save_file(sd, str(corrupt_dir / "adapter_model.safetensors"))
    with pytest.raises(RuntimeError, match="Adapter weight mismatch"):
        WaypointWorldModel.from_adapter(corrupt_dir, load_base=False, load_codec=True)

    # 3. Mocked HF Hub snapshot_download reload works seamlessly
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, revision=None: str(ckpt))
    reloaded = WaypointWorldModel.from_adapter("vidyagym/fake-repo", load_base=False, load_codec=True)
    assert set(reloaded.adapter_state_dict().keys()) == set(model.adapter_state_dict().keys())

    # 4. validate_adapter_bundle rejects latents/ and .mp4 artifacts
    bad_lat = tmp_path / "bad_lat"
    model.save_adapter(bad_lat)
    (bad_lat / "latents").mkdir()
    with pytest.raises(ValueError, match="latents/"):
        validate_adapter_bundle(bad_lat)

    bad_mp4 = tmp_path / "bad_mp4"
    model.save_adapter(bad_mp4)
    (bad_mp4 / "rollout.mp4").write_bytes(b"fake")
    with pytest.raises(ValueError, match="MP4"):
        validate_adapter_bundle(bad_mp4)


def test_wm_cli_dry_run_json_and_contradictory_flags(tmp_path: Path) -> None:
    import json

    from typer.testing import CliRunner

    from vidyagym.cli.wm import wm_app
    from vidyagym.data import VidyaDataset
    from vidyagym.data.recorder import RecordVideo

    import gymnasium as gym

    class _TinyEnv(gym.Env):
        def __init__(self) -> None:
            self.action_space = gym.spaces.Discrete(2)
            self.observation_space = gym.spaces.Dict({"state": gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32)})
            self._t = 0

        def reset(self, *, seed=None, options=None):
            self._t = 0
            return {"state": np.zeros(3, dtype=np.float32)}, {}

        def step(self, action):
            self._t += 1
            return {"state": np.ones(3, dtype=np.float32) * self._t}, 1.0, self._t >= 4, False, {}

    ds_dir = tmp_path / "cli_ds"
    rec = RecordVideo(_TinyEnv(), ds_dir, fps=60, frame_hw=(360, 640), record_video=False)
    for ep_i, sp in enumerate(("train", "val")):
        rec.split = sp
        rec.reset(seed=ep_i)
        for _ in range(4):
            rec.step(1)
    rec._finish_episode(success=False)
    ds = VidyaDataset(ds_dir)
    ds.finalize(extra_info={"env_id": "cli/test", "fps": 60, "frame_hw": [360, 640], "disc_heads": [2], "cont_dim": 0})

    runner = CliRunner()
    res_train = runner.invoke(wm_app, ["train", "--data", str(ds_dir), "--dry-run", "--json"])
    assert res_train.exit_code == 0, res_train.output
    payload = json.loads(res_train.output)
    assert payload["dry_run"] is True
    assert payload["dataset_frame_hw"] == [360, 640]
    assert payload["frame_hw"] == [256, 512]
    assert payload["grid_hw"] == [8, 16]
    assert payload["tokens_per_frame"] == 128
    assert payload["state_dim"] == 3

    res_eval = runner.invoke(wm_app, ["eval", "--data", str(ds_dir), "--dry-run", "--json"])
    assert res_eval.exit_code == 0, res_eval.output
    assert json.loads(res_eval.output)["eval_episodes"] == 1

    res_roll = runner.invoke(
        wm_app, ["rollout", "--data", str(ds_dir), "--counterfactual", "yaw_lr", "--dry-run", "--json"]
    )
    assert res_roll.exit_code == 0, res_roll.output
    assert json.loads(res_roll.output)["counterfactual"] == "yaw_lr"

    # Contradictory flags: --no-state + --reward-head state must fail loudly
    res_bad = runner.invoke(wm_app, ["train", "--data", str(ds_dir), "--no-state", "--reward-head", "state", "--dry-run"])
    assert res_bad.exit_code != 0


def test_waypoint_euler_ode_and_per_block_cond_heads() -> None:
    """Verify per-block cond_proj heads are non-aliased and 4-step Euler ODE is deterministic from z0."""
    cfg = tiny_waypoint_config()
    model = WaypointWorldModel(cfg, load_base=False, load_codec=True)
    model.eval()
    blocks = model.dit.transformer.blocks
    assert len(blocks) >= 2
    assert blocks[0].attn_cond_head is not blocks[1].attn_cond_head
    assert blocks[0].mlp_cond_head is not blocks[1].mlp_cond_head
    assert blocks[0].attn_cond_head.cond_proj is not blocks[1].attn_cond_head.cond_proj
    assert blocks[0].mlp_cond_head.cond_proj is not blocks[1].mlp_cond_head.cond_proj

    # Same single initial noise z0 produces bitwise-identical outputs across repeated Euler ODE calls
    z_ctx = torch.randn(1, 2, cfg.tokens_per_frame, cfg.latent_channels)
    mem1 = model.init_memory(z_ctx, is_latent=True)
    mem2 = model.init_memory(z_ctx, is_latent=True)
    d = torch.zeros(1, 1, cfg.temporal_chunk, len(cfg.disc_heads), dtype=torch.long)
    c = torch.zeros(1, 1, cfg.temporal_chunk, cfg.cont_dim)
    z0 = torch.randn(1, 1, cfg.latent_channels, cfg.grid_hw[0] * cfg.patch_size, cfg.grid_hw[1] * cfg.patch_size)
    with torch.no_grad():
        out1, _ = model.step(mem1, d, c, decode=False, fixed_eps=z0)
        out2, _ = model.step(mem2, d, c, decode=False, fixed_eps=z0)
    assert out1.z_next is not None and out2.z_next is not None
    assert torch.allclose(out1.z_next, out2.z_next, atol=1e-6)


def test_long_context_compacted_kv_sink_and_multistep_self_forcing() -> None:
    """Verify sink-preserving KV compaction past global_window, multi-step Self-Forcing, and learnable mouse_scale_xy."""
    cfg = tiny_waypoint_config(
        n_layers=4,
        local_window=4,
        global_window=12,
        global_pinned_dilation=4,
        global_attn_period=4,
        global_attn_offset=-1,
        sf_rollout_steps=3,
        ctx_noise_max=0.06,
        state_max_ctx=256,
    )
    model = WaypointWorldModel(cfg, load_base=False, load_codec=True)
    assert model.state_dynamics is not None
    assert model.state_dynamics.max_ctx == 256

    # 1) Long autoregressive rollout (20 steps > global_window=12): verify sink-0 retention & O(1) compaction
    model.eval()
    z_ctx = torch.randn(1, 2, cfg.tokens_per_frame, cfg.latent_channels)
    mem = model.init_memory(z_ctx, is_latent=True)
    d = torch.zeros(1, 1, cfg.temporal_chunk, len(cfg.disc_heads), dtype=torch.long)
    c = torch.randn(1, 1, cfg.temporal_chunk, cfg.cont_dim)
    with torch.no_grad():
        for _ in range(20):
            out, mem = model.step(mem, d, c, decode=False)
            assert out.z_next is not None and torch.isfinite(out.z_next).all()

    assert mem.pred_mem is not None
    kvs = mem.pred_mem["kvs"]
    # Layer 0 is local: strictly capped at local_window=4 frames
    local_pos = kvs[0][2].tolist()
    assert len(local_pos) == 4
    assert local_pos == [18, 19, 20, 21]
    # Layer 3 is global: retains sink frame 0, recent 4 dense frames [18..21], and compacted pinned multiples of 4
    global_pos = kvs[3][2].tolist()
    assert global_pos[0] == 0, f"Attention sink frame 0 must always be preserved, got {global_pos}"
    assert global_pos[-4:] == [18, 19, 20, 21]
    assert len(global_pos) <= 1 + (12 // 4) + 4  # sink + max_pinned + local = 8 (vs 22 uncompacted!)
    for p in global_pos[1:-4]:
        assert p % 4 == 0, f"Non-pinned stale frame {p} was not compacted out: {global_pos}"

    # 2) Multi-step Self-Forcing + prefix noise + long sequence (t=10 > local_window=4) + learnable mouse_scale_xy
    model.train()
    model.zero_grad()
    batch = {
        "z": torch.randn(2, 10, cfg.tokens_per_frame, cfg.latent_channels),
        "disc": torch.randint(0, 2, (2, 10, cfg.temporal_chunk, len(cfg.disc_heads))),
        "cont": torch.randn(2, 10, cfg.temporal_chunk, cfg.cont_dim),
        "state_chunk": torch.randn(2, 10, cfg.temporal_chunk, cfg.state_dim),
    }
    loss, info = model.training_step(batch)
    assert torch.isfinite(loss)
    assert "m_roll" in info
    loss.backward()
    assert model.action_adapter.mouse_scale_xy.grad is not None
    assert torch.isfinite(model.action_adapter.mouse_scale_xy.grad).all()


def test_pso_adm_and_frozen_backbone_adapter_only_modes() -> None:
    """Verify disable_lora, PSO + ADM 3D latent discriminator, frozen-backbone lora_r=0, and EMA."""
    from vidyagym.train.wm.trainer import _AdapterEMA
    from vidyagym.train.wm.waypoint import _LatentFeatureDiscriminator, disable_lora

    # 1) disable_lora matches exact unadapted base weights (zero extra VRAM)
    cfg = tiny_waypoint_config(lora_r=4, lora_alpha=8.0, train_mode="pso", sf_rollout_steps=3, adv_weight=0.1)
    model = WaypointWorldModel(cfg, load_base=False, load_codec=True)
    z_in = torch.randn(1, 2, cfg.latent_channels, cfg.grid_hw[0] * cfg.patch_size, cfg.grid_hw[1] * cfg.patch_size)
    sig = torch.tensor([[0.0, 0.75]])
    with torch.no_grad():
        y_init, _ = model.dit.forward_latents(z_in, sig)
        for n, p in model.dit.named_parameters():
            if n.endswith(".lora_b"):
                p.normal_(0.0, 0.1)
        y_adapted, _ = model.dit.forward_latents(z_in, sig)
        with disable_lora(model.dit):
            y_disabled, _ = model.dit.forward_latents(z_in, sig)
    assert not torch.allclose(y_init, y_adapted, atol=1e-4)
    assert torch.allclose(y_init, y_disabled, atol=1e-5)

    # 2) PSO + ADM 3D latent discriminator forward/backward (G-step + D-step)
    disc = _LatentFeatureDiscriminator(cfg, mid_dim=32)
    batch = {
        "z": torch.randn(2, 6, cfg.tokens_per_frame, cfg.latent_channels),
        "disc": torch.randint(0, 2, (2, 6, cfg.temporal_chunk, len(cfg.disc_heads))),
        "cont": torch.randn(2, 6, cfg.temporal_chunk, cfg.cont_dim),
        "state_chunk": torch.randn(2, 6, cfg.temporal_chunk, cfg.state_dim),
        "dt_chunk": torch.full((2, 6), 4.0 / 60.0),
    }
    model.train()
    model.dit.gradient_checkpointing = True
    model.zero_grad()
    disc.zero_grad()
    loss_g, info_g, aux_d = model.pso_training_step(batch, discriminator=disc, adv_weight=0.1)
    assert torch.isfinite(loss_g)
    assert {"pso_loss", "pso_margin", "pso_acc", "g_adv", "x0_mse"} <= set(info_g.keys())
    loss_g.backward()
    model.dit.gradient_checkpointing = False

    # Frozen DiT base weights and discriminator heads must have NO grads from G-step
    base_grads = [p.grad for n, p in model.dit.named_parameters() if ".lora_" not in n]
    assert all(g is None for g in base_grads)
    assert all(p.grad is None for p in disc.parameters())
    # LoRA + zero-init adapters MUST receive finite non-zero grads
    lora_grads = [p.grad for n, p in model.dit.named_parameters() if ".lora_" in n]
    assert any(g is not None and g.abs().sum() > 0 for g in lora_grads)
    assert model.action_adapter.to_ctrl.weight.grad is not None
    assert model.action_adapter.to_ctrl.weight.grad.abs().sum() > 0

    # D-step Hinge loss updates ONLY discriminator heads
    loss_d, info_d = model.discriminator_loss(disc, aux_d)
    assert torch.isfinite(loss_d)
    assert {"d_loss", "d_real", "d_fake"} <= set(info_d.keys())
    loss_d.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in disc.parameters())
    # Adapter bundle never includes discriminator weights
    assert not any("discriminator" in k.lower() for k in model.adapter_state_dict())

    # 3) Frozen-backbone LingBot-World adapter-only mode (lora_r=0)
    cfg_frozen = tiny_waypoint_config(lora_r=0, train_mode="pso", sf_rollout_steps=2, adv_weight=0.05)
    m0 = WaypointWorldModel(cfg_frozen, load_base=False, load_codec=True)
    assert m0.lora_count == 0
    m0.train()
    m0.zero_grad()
    loss0, _, _ = m0.pso_training_step(batch, discriminator=None, adv_weight=0.0)
    assert torch.isfinite(loss0)
    loss0.backward()
    assert all(p.grad is None for p in m0.dit.parameters())
    assert m0.action_adapter.to_ctrl.weight.grad is not None
    assert m0.action_adapter.to_ctrl.weight.grad.abs().sum() > 0
    assert m0.state_adapter is not None and m0.state_adapter.projs[0].weight.grad is not None

    # 4) EMA shadow swap and restore
    named = [(n, p) for n, p in m0.named_parameters() if p.requires_grad]
    ema = _AdapterEMA(named, decay=0.9)
    with torch.no_grad():
        orig = m0.action_adapter.mouse_scale_xy.clone()
        m0.action_adapter.mouse_scale_xy.add_(1.0)
    ema.update()
    live = m0.action_adapter.mouse_scale_xy.clone()
    with ema.apply_shadow():
        swapped = m0.action_adapter.mouse_scale_xy.clone()
        assert not torch.allclose(swapped, live)
        assert not torch.allclose(swapped, orig)
    assert torch.allclose(m0.action_adapter.mouse_scale_xy, live)





