"""Tests for `vidyagym.data`: streaming MP4+Parquet/NPZ recording, action alignment (Bug Guard 1), and `collect()`."""

from __future__ import annotations

import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import vidyagym
from vidyagym.data import VidyaDataset, collect


class _DeterministicPhysicsEnv(gym.Env):
    """Toy 1D/2D deterministic env where `pos_{t+1} = pos_t + action_t` and `reward_t = -|goal - pos_{t+1}|`.

    Used to assert exact 0-shift alignment between `(obs_t, action_t, reward_t, obs_{t+1})`.
    """

    def __init__(self, *, with_pixels: bool = True, max_steps: int = 12) -> None:
        super().__init__()
        self.with_pixels = with_pixels
        self.max_steps = max_steps
        self.action_space = gym.spaces.Dict(
            {
                "move": gym.spaces.Discrete(3),  # 0 -> -1, 1 -> 0, 2 -> +1
                "aim": gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
            }
        )
        obs_spaces: dict[str, gym.Space] = {
            "state": gym.spaces.Box(low=-20.0, high=20.0, shape=(4,), dtype=np.float32)
        }
        if with_pixels:
            obs_spaces["pixels"] = gym.spaces.Box(low=0, high=255, shape=(64, 96, 3), dtype=np.uint8)
        self.observation_space = gym.spaces.Dict(obs_spaces)
        self.pos = 0.0
        self.goal = 4.0
        self.step_count = 0

    def _obs(self) -> dict[str, np.ndarray]:
        st = np.array([self.pos, self.goal, self.goal - self.pos, float(self.step_count)], dtype=np.float32)
        out: dict[str, np.ndarray] = {"state": st}
        if self.with_pixels:
            img = np.zeros((64, 96, 3), dtype=np.uint8)
            col = int(np.clip((self.pos + 10.0) / 20.0 * 90, 2, 92))
            img[20:44, col - 2 : col + 2, 0] = 255
            img[:, :, 2] = int((self.step_count * 20) % 255)
            out["pixels"] = img
        return out

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self.pos = 0.0
        self.goal = 4.0
        self.step_count = 0
        return self._obs(), {"privileged": {"position": [self.pos, 0.0, 0.0]}}

    def step(self, action):
        delta = float(int(action["move"]) - 1)
        self.pos += delta
        self.step_count += 1
        reward = -abs(self.goal - self.pos)
        reached = abs(self.goal - self.pos) < 1e-5
        terminated = reached
        truncated = self.step_count >= self.max_steps and not terminated
        return (
            self._obs(),
            float(reward),
            terminated,
            truncated,
            {"success": reached, "privileged": {"position": [self.pos, 0.0, 0.0]}},
        )


def test_collect_alignment_bug_guard_1_and_mp4_roundtrip(tmp_path: Path) -> None:
    """Bug Guard 1: verify `state[t+1] - state[t] == action[t] - 1` (zero off-by-one shift) + MP4 decode."""
    has_ffmpeg = shutil.which("ffmpeg") is not None
    env = _DeterministicPhysicsEnv(with_pixels=has_ffmpeg, max_steps=10)

    def scripted_policy(obs):
        pos = float(obs["state"][0])
        move = 2 if pos < 4.0 else 0
        return {"move": move, "aim": np.array([0.25, -0.5], dtype=np.float32)}

    ds = collect(
        env,
        tmp_path / "ds",
        episodes=6,
        policies={"scripted": 0.5, "random": 0.3, "idle": 0.2},
        policy_objects={"scripted": scripted_policy},
        frame="96x64",
        fps=10,
        record_video=has_ffmpeg,
        seed=42,
        val_frac=0.2,
    )

    assert len(ds) == 6
    summary = ds.summary()
    assert summary["episodes"] == 6
    assert summary["state_dim"] == 4
    assert summary["disc_heads"] == [3]
    assert summary["cont_dim"] == 2
    assert set(summary["splits"].keys()) == {"train", "val"}

    # Bug Guard 1: check exact 0-shift transition consistency on EVERY episode & step!
    for i in range(len(ds)):
        ep = ds.read_episode(i, load_video=has_ffmpeg)
        assert ep.state.ndim == 3 and ep.state.shape[1] == 1
        for t in range(ep.state.shape[0] - 1):
            pos_t = float(ep.state[t, 0, 0])
            pos_next = float(ep.state[t + 1, 0, 0])
            move_t = int(ep.disc_action[t, 0, 0]) - 1
            assert pos_next == pytest.approx(pos_t + move_t, abs=1e-5), (
                f"Off-by-one action alignment detected at ep={i} step={t}: "
                f"pos_t={pos_t}, move_t={move_t}, pos_next={pos_next}"
            )
        if has_ffmpeg:
            assert ep.pixels is not None
            assert ep.pixels.shape[0] == ep.state.shape[0]
            assert ep.pixels.shape[2:] == (64, 96, 3)

    # Verify top-level export exists
    assert vidyagym.collect is collect
    assert vidyagym.VidyaDataset is VidyaDataset


def test_v2_terminal_impulse_state_window_and_alignment(tmp_path: Path) -> None:
    """Verify exact 0-shift alignment for alternating moves, isolated impulse, terminal reward, and timeout."""
    env = _DeterministicPhysicsEnv(with_pixels=False, max_steps=6)

    # Sequence 0: isolated impulse +1 at t=3, then +1,+1,+1 to hit goal=4 (terminated=True)
    # Sequence 1: alternating +1, -1, +1, -1, +1, -1 -> timeout (truncated=True, terminated=False)
    patterns = [
        [1, 1, 1, 2, 2, 2, 2],  # move: 0,0,0,+1,+1,+1,+1 (goal at step 7 -> wait max_steps=8)
        [2, 0, 2, 0, 2, 0],     # move: +1,-1,+1,-1,+1,-1 -> timeout at step 6
    ]
    env = _DeterministicPhysicsEnv(with_pixels=False, max_steps=8)
    ep_counter = {"i": 0, "t": 0}

    class _PatternPolicy:
        def reset(self, obs, info):
            ep_counter["t"] = 0

        def act(self, obs, info):
            pat = patterns[ep_counter["i"] % len(patterns)]
            t = ep_counter["t"]
            move = pat[t] if t < len(pat) else 1
            ep_counter["t"] += 1
            if t == 0 and ep_counter["i"] > 0:
                pass
            return {"move": move, "aim": np.zeros(2, dtype=np.float32)}

    # Collect two deterministic episodes manually via RecordVideo so patterns are exact
    from vidyagym.data.recorder import RecordVideo

    out_dir = tmp_path / "imp_ds"
    rec = RecordVideo(env, out_dir, fps=60, record_video=False)
    for ep_i, pat in enumerate(patterns):
        rec.policy_tag = f"pat_{ep_i}"
        rec.split = "train"
        obs, _ = rec.reset(seed=ep_i)
        for t in range(8):
            move = pat[t] if t < len(pat) else 1
            obs, _, term, trunc, _ = rec.step({"move": move, "aim": np.zeros(2, dtype=np.float32)})
            if term or trunc:
                break
    rec._finish_episode(success=False)

    ds = VidyaDataset(out_dir)
    ds.finalize(
        extra_info={
            "env_id": "test/imp",
            "fps": 60,
            "video_fps": 60.0,
            "decision_hz": 15.0,
            "action_repeat": 4,
            "disc_heads": [3],
            "cont_dim": 2,
        }
    )

    # Episode 0: reached goal=4 on transition index 6 (7 transitions, 8 observations including post-done!)
    ep0 = ds.read_episode(0, load_video=False)
    assert ep0.schema_version == 2
    assert ep0.n_transitions == 7
    assert ep0.n_obs == 8
    assert ep0.terminated[-1] == 1.0
    assert ep0.truncated[-1] == 0.0
    assert float(ep0.state[-1, 0, 0]) == pytest.approx(4.0)
    assert float(ep0.reward[-1, 0]) == pytest.approx(0.0)  # -|4 - 4| on terminal transition!
    # Verify isolated impulse at t=3: pos[3]=0 -> pos[4]=1
    assert float(ep0.state[3, 0, 0]) == pytest.approx(0.0)
    assert float(ep0.state[4, 0, 0]) == pytest.approx(1.0)
    assert int(ep0.disc_action[3, 0, 0]) == 2

    # Episode 1: alternating moves, timeout (truncated=1, terminated=0)
    ep1 = ds.read_episode(1, load_video=False)
    assert ep1.n_transitions == 8
    assert ep1.n_obs == 9
    assert ep1.terminated[-1] == 0.0
    assert ep1.truncated[-1] == 1.0
    assert ep1.done[-1] == 1.0
    for t in range(ep1.n_transitions):
        delta = float(ep1.state[t + 1, 0, 0] - ep1.state[t, 0, 0])
        assert delta == pytest.approx(float(ep1.disc_action[t, 0, 0] - 1))

    # Verify StateSequenceDataset produces exact outgoing alignment and rejects empty val split!
    from vidyagym.train.wm.trainer import LatentChunkDataset, StateSequenceDataset

    with pytest.raises(ValueError, match="No valid state windows for split='val'"):
        StateSequenceDataset(ds, split="val", seq_len=4, state_dim=4)

    st_ds = StateSequenceDataset(ds, split="train", seq_len=4, state_dim=4)
    sample = st_ds[0]
    assert sample["state"].shape == (5, 4)  # L + 1 observations
    assert sample["disc"].shape == (4, 1, 1)  # L outgoing transitions
    assert sample["valid"].shape == (4,)
    assert sample["dt"].shape == (4,)

    # Verify exact 0-shift in LatentChunkDataset & precompute_latents (including cache invalidation)
    from vidyagym.train.wm.codecs import StateOnlyCodec, precompute_latents

    codec = StateOnlyCodec(state_dim=4, n_latent_tokens=8)
    lat_dir = precompute_latents(ds, codec, tmp_path / "latents", device="cpu")
    with pytest.raises(ValueError, match="No valid latent episodes found for split='val'"):
        LatentChunkDataset(ds, lat_dir, split="val", seq_len=2, temporal_chunk=1, state_dim=4)

    lat_ds = LatentChunkDataset(ds, lat_dir, split="train", seq_len=4, temporal_chunk=1, state_dim=4)
    l_sample = lat_ds[0]
    assert l_sample["z"].shape == (4, 8, 4)
    assert l_sample["disc"].shape == (4, 1, 1)
    assert l_sample["dt_chunk"].shape == (4,)

    # Check chunk alignment with F=4 using slice_chunk_window directly on ep1 (8 transitions, 9 obs)
    from vidyagym.data.windows import available_chunks, chunk_frame_offset, slice_chunk_window

    assert chunk_frame_offset(ep1) == 1
    assert available_chunks(ep1, 4) == 2
    w = slice_chunk_window(ep1, start_chunk=0, n_chunks=2, temporal_chunk=4, stats=None, state_dim=4)
    # Chunk 0 encodes post-action obs[1..4], caused by trans[0..3]
    np.testing.assert_allclose(w.state_chunk[0], ep1.state[1:5, 0, :])
    np.testing.assert_array_equal(w.disc[0, 0], ep1.disc_action[0:4, 0, :])

    # Verify FlowStateDynamics.loss() learns exact 0-shift impulse (and shifted labels have much worse loss)
    import torch

    from vidyagym.train.wm import WaypointWorldModel, tiny_waypoint_config

    torch.manual_seed(0)
    cfg = tiny_waypoint_config(state_dim=4, disc_heads=[3], cont_dim=2, state_d_model=32, state_layers=2, state_heads=4)
    model = WaypointWorldModel(cfg, load_codec=False, load_base=False)
    opt = torch.optim.AdamW(
        list(model.state_dynamics.parameters()) + list(model.state_action_encoder.parameters()),  # type: ignore[union-attr]
        lr=3e-3,
    )
    # Each lookup samples a random window. All fields must come from the same draw.
    samples = [st_ds[i] for i in range(16)]
    batch = {key: torch.stack([row[key] for row in samples])
             for key in ("state", "disc", "cont", "reward", "done", "valid", "dt")}
    model.train()
    for _ in range(80):
        opt.zero_grad()
        loss, _ = model.state_training_step(batch)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        torch.manual_seed(123)
        loss_aligned, m_aligned = model.state_training_step(batch)
        shifted_batch = dict(batch)
        shifted_batch["disc"] = torch.roll(batch["disc"], shifts=1, dims=1)
        torch.manual_seed(123)
        loss_shifted, m_shifted = model.state_training_step(shifted_batch)
    assert m_aligned["state_fm"] < m_shifted["state_fm"], (
        f"Expected aligned state_fm ({m_aligned['state_fm']:.4f}) < shifted ({m_shifted['state_fm']:.4f})"
    )


def test_rgb_only_and_multi_agent_config_resolution(tmp_path: Path) -> None:
    """Verify RGB-only fixture resolves state_dim=0 and 2-agent 360p fixture resolves exact geometry."""
    from vidyagym.cli.wm import resolve_wm_config
    from vidyagym.data.recorder import RecordVideo

    # 1) RGB-only env (no 'state' key at all)
    class _RgbOnlyEnv(gym.Env):
        def __init__(self) -> None:
            self.action_space = gym.spaces.Discrete(2)
            self.observation_space = gym.spaces.Dict(
                {"pixels": gym.spaces.Box(low=0, high=255, shape=(360, 640, 3), dtype=np.uint8)}
            )
            self._t = 0

        def reset(self, *, seed=None, options=None):
            self._t = 0
            return {"pixels": np.zeros((360, 640, 3), dtype=np.uint8)}, {}

        def step(self, action):
            self._t += 1
            return {"pixels": np.zeros((360, 640, 3), dtype=np.uint8)}, 0.0, self._t >= 4, False, {}

    rgb_dir = tmp_path / "rgb_ds"
    rec = RecordVideo(_RgbOnlyEnv(), rgb_dir, fps=60, frame_hw=(360, 640), record_video=False)
    rec.reset(seed=0)
    for _ in range(4):
        rec.step(1)
    rec._finish_episode(success=False)
    rgb_ds = VidyaDataset(rgb_dir)
    rgb_ds.finalize(extra_info={"env_id": "rgb/test", "fps": 60, "frame_hw": [360, 640], "disc_heads": [2], "cont_dim": 0})
    assert rgb_ds.info["has_state"] is False
    assert rgb_ds.info["state_dim"] == 0

    cfg_rgb = resolve_wm_config(rgb_ds, codec="taehv1_5")
    assert cfg_rgb.state_dim == 0
    assert cfg_rgb.use_state_dynamics is False
    # Waypoint-1.5-1B-360P natively operates at (256, 512) -> 8x16 = 128 tokens/frame
    assert cfg_rgb.frame_hw == [256, 512]
    assert cfg_rgb.grid_hw == [8, 16]
    assert cfg_rgb.tokens_per_frame == 128

    # Contradictory flag: requesting --reward-head state on state-free dataset raises ValueError
    with pytest.raises(ValueError, match="Contradictory"):
        resolve_wm_config(rgb_ds, reward_head="state")

    # 2) Two-agent env
    class _TwoAgentEnv(gym.Env):
        def __init__(self) -> None:
            single_a = gym.spaces.Discrete(3)
            single_o = gym.spaces.Dict({"state": gym.spaces.Box(-10, 10, shape=(2,), dtype=np.float32)})
            self.action_space = gym.spaces.Dict({"p0": single_a, "p1": single_a})
            self.observation_space = gym.spaces.Dict({"p0": single_o, "p1": single_o})
            self._t = 0

        def reset(self, *, seed=None, options=None):
            self._t = 0
            return {"p0": {"state": np.zeros(2, dtype=np.float32)}, "p1": {"state": np.ones(2, dtype=np.float32)}}, {}

        def step(self, action):
            self._t += 1
            done = self._t >= 4
            return (
                {"p0": {"state": np.zeros(2, dtype=np.float32)}, "p1": {"state": np.ones(2, dtype=np.float32)}},
                {"p0": 1.0, "p1": -1.0},
                {"p0": done, "p1": done, "__all__": done},
                {"p0": False, "p1": False, "__all__": False},
                {},
            )

    ma_dir = tmp_path / "ma_ds"
    rec2 = RecordVideo(_TwoAgentEnv(), ma_dir, fps=60, record_video=False)
    rec2.reset(seed=0)
    for _ in range(4):
        rec2.step({"p0": 1, "p1": 2})
    rec2._finish_episode(success=False)
    ma_ds = VidyaDataset(ma_dir)
    ma_ds.finalize(extra_info={"env_id": "ma/test", "fps": 60, "frame_hw": [360, 640], "disc_heads": [3], "cont_dim": 0})
    cfg_ma = resolve_wm_config(ma_ds, codec="taehv1_5")
    assert cfg_ma.n_agents == 2
    assert cfg_ma.agent_ids == ["p0", "p1"]
    assert cfg_ma.state_dim == 4  # 2 agents * 2 dims

