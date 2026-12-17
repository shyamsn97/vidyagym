"""Pure-PyTorch actor-critic policy supporting 1-agent and N-agent pixel/state VidyaGym envs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.data.codec import (
    ActionCodec,
    _flatten_numeric,
    single_agent_action_space,
)


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for `vidyagym.train`. Install with: `uv sync --extra train`"
        ) from exc
    return torch, nn


def resolve_device(device: str = "auto") -> str:
    torch, _ = _require_torch()
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def extract_agent_obs(obs_single: Any, *, pixel_size: int = 64) -> tuple[np.ndarray | None, np.ndarray]:
    """Extract normalized `(C, H, W)` float32 pixels (optional) and flat float32 state vector."""
    pixels: np.ndarray | None = None
    state_vals: list[float] = []
    if isinstance(obs_single, Mapping):
        raw_px = obs_single.get("pixels")
        if isinstance(raw_px, np.ndarray) and raw_px.ndim == 3 and raw_px.size > 0:
            rgb = raw_px[..., :3]
            h, w, _ = rgb.shape
            if h != pixel_size or w != pixel_size:
                ys = np.linspace(0, h - 1, pixel_size).astype(np.int64)
                xs = np.linspace(0, w - 1, pixel_size).astype(np.int64)
                rgb = rgb[np.ix_(ys, xs)]
            pixels = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
        if "state" in obs_single:
            _flatten_numeric(obs_single["state"], state_vals)
        else:
            for k in sorted(obs_single.keys(), key=str):
                if k not in ("pixels", "text"):
                    _flatten_numeric(obs_single[k], state_vals)
    else:
        _flatten_numeric(obs_single, state_vals)
    state = np.asarray(state_vals or [0.0], dtype=np.float32)
    return pixels, state


def _policy_contract(env: gym.Env) -> dict[str, Any] | None:
    try:
        return env.get_wrapper_attr("policy_contract")
    except AttributeError:
        return None


class VidyaPolicy:
    """Shared-weight PyTorch CNN/MLP actor-critic for 1-agent and N-agent VidyaGym envs."""

    def __init__(
        self,
        *,
        codec: ActionCodec,
        state_dim: int,
        has_pixels: bool,
        pixel_size: int = 64,
        hidden: int = 128,
        device: str = "auto",
    ):
        torch, nn = _require_torch()
        self.codec = codec
        self.state_dim = state_dim
        self.has_pixels = has_pixels
        self.pixel_size = pixel_size
        self.hidden = hidden
        self.device = resolve_device(device)
        self.policy_contract: dict[str, Any] | None = None
        self.pixel_only = False

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                feat = 0
                if has_pixels:
                    self.cnn = nn.Sequential(
                        nn.Conv2d(3, 16, 4, stride=2, padding=1), nn.ReLU(),
                        nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.ReLU(),
                        nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
                        nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                    )
                    feat += 32 * 16
                else:
                    self.cnn = None
                self.state_enc = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh())
                feat += hidden
                self.trunk = nn.Sequential(nn.Linear(feat, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
                self.disc_heads = nn.ModuleList([nn.Linear(hidden, n) for n in codec.disc_heads])
                self.cont_mean = nn.Linear(hidden, codec.cont_dim) if codec.cont_dim else None
                self.cont_logstd = nn.Parameter(torch.zeros(codec.cont_dim)) if codec.cont_dim else None
                self.critic = nn.Linear(hidden, 1)

            def forward(self, px, st):
                parts = [self.state_enc(st)]
                if self.cnn is not None:
                    parts.append(self.cnn(px))
                h = self.trunk(torch.cat(parts, dim=-1))
                logits = [head(h) for head in self.disc_heads]
                cont = self.cont_mean(h) if self.cont_mean is not None else None
                return logits, cont, self.critic(h).squeeze(-1)

        self.net = _Net().to(self.device)

    @classmethod
    def from_dataset(cls, dataset, **kwargs):
        """Construct an RGB-only policy without a game or privileged inputs."""
        from vidyagym.gym.input_space import STANDARD_ACTION_SPACE

        leaves = dataset.info.get("action_codec")
        codec = ActionCodec.from_dict(leaves) if leaves else ActionCodec(STANDARD_ACTION_SPACE)
        policy = cls(codec=codec, state_dim=1, has_pixels=True, **kwargs)
        policy.pixel_only = True
        policy._check_dataset(dataset)
        return policy

    def _check_dataset(self, dataset):
        info = dataset.info
        if (not self.pixel_only or list(self.codec.disc_names) != info["disc_names"]
                or list(self.codec.cont_names) != info["cont_names"]
                or list(self.codec.disc_heads) != info["disc_heads"]
                or (info.get("action_codec") and self.codec.to_dict() != ActionCodec.from_dict(info["action_codec"]).to_dict())):
            raise ValueError("Expected matching recorded controls and a pixel-only policy from_dataset")

    def fit(self, dataset, *, labels="expert", agent="agent_0", **options):
        from .bc import train_bc
        from .dataset import PolicySamples

        self._check_dataset(dataset)
        return train_bc(self, PolicySamples(dataset, labels=labels, agent=agent), **options)

    def _inputs(self, obs):
        if self.pixel_only:
            obs = {"pixels": obs["pixels"]}
        return extract_agent_obs(obs, pixel_size=self.pixel_size)

    @classmethod
    def for_env(cls, env: gym.Env, sample_obs: Any, *, hidden: int = 128, pixel_size: int = 64, device: str = "auto") -> VidyaPolicy:
        agents, a_space = single_agent_action_space(env)
        first = sample_obs[agents[0]] if isinstance(sample_obs, Mapping) and agents[0] in sample_obs else sample_obs
        px, st = extract_agent_obs(first, pixel_size=pixel_size)
        policy = cls(
            codec=ActionCodec(a_space),
            state_dim=int(st.shape[0]),
            has_pixels=px is not None,
            pixel_size=pixel_size,
            hidden=hidden,
            device=device,
        )
        policy.policy_contract = _policy_contract(env)
        return policy

    def check_env(self, env: gym.Env) -> None:
        """Require both ends of a transfer to declare the same decision contract."""
        contract = _policy_contract(env)
        if contract != self.policy_contract:
            raise ValueError("Policy contract mismatch: check task, agents, inputs and control clock")
        if contract is not None:
            _, space = single_agent_action_space(env)
            if self.codec.to_dict() != ActionCodec(space).to_dict():
                raise ValueError("Policy action codec mismatch: check controls, shapes and bounds")

    def value_single(self, obs_single: Any) -> float:
        """Bootstrap a truncated rollout without sampling an extra action."""
        torch, _ = _require_torch()
        px, st = self._inputs(obs_single)
        px_t = torch.from_numpy(px[None]).to(self.device) if self.has_pixels and px is not None else None
        with torch.no_grad():
            _, _, values = self.net(px_t, torch.from_numpy(st[None]).to(self.device))
        return float(values[0].item())

    def act_single(self, obs_single: Any, *, deterministic: bool = False) -> tuple[Any, np.ndarray, np.ndarray, float, float]:
        torch, _ = _require_torch()
        px, st = self._inputs(obs_single)
        px_t = torch.from_numpy(px[None]).to(self.device) if (self.has_pixels and px is not None) else None
        st_t = torch.from_numpy(st[None]).to(self.device)
        with torch.no_grad():
            logits, cont, val = self.net(px_t, st_t)
            disc_idx: list[int] = []
            logp = torch.zeros((), device=self.device)
            for head_logits in logits:
                dist = torch.distributions.Categorical(logits=head_logits[0])
                choice = head_logits[0].argmax() if deterministic else dist.sample()
                disc_idx.append(int(choice.item()))
                logp = logp + dist.log_prob(choice)
            if cont is not None and self.net.cont_logstd is not None:
                std = self.net.cont_logstd.exp()
                dist_c = torch.distributions.Normal(cont[0], std)
                c_choice = cont[0] if deterministic else dist_c.sample()
                logp = logp + dist_c.log_prob(c_choice).sum()
                cont_arr = c_choice.cpu().numpy().astype(np.float32)
            else:
                cont_arr = np.zeros(0, dtype=np.float32)
        disc_arr = np.asarray(disc_idx, dtype=np.int64)
        return self.codec.decode(disc_arr, cont_arr), disc_arr, cont_arr, float(logp.item()), float(val[0].item())

    def act(self, obs: Any, agents: tuple[str, ...] | None = None, *, deterministic: bool = True) -> Any:
        if agents and isinstance(obs, Mapping) and all(a in obs for a in agents):
            return {aid: self.act_single(obs[aid], deterministic=deterministic)[0] for aid in agents}
        return self.act_single(obs, deterministic=deterministic)[0]

    def save(self, path: str | Path) -> Path:
        torch, _ = _require_torch()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "codec": self.codec.to_dict(),
                "state_dim": self.state_dim,
                "has_pixels": self.has_pixels,
                "pixel_size": self.pixel_size,
                "hidden": self.hidden,
                "policy_contract": self.policy_contract,
                "pixel_only": self.pixel_only,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: str | Path, *, device: str = "auto", env: gym.Env | None = None) -> VidyaPolicy:
        torch, _ = _require_torch()
        blob = torch.load(Path(path), map_location="cpu", weights_only=False)
        pol = cls(
            codec=ActionCodec.from_dict(blob["codec"]),
            state_dim=int(blob["state_dim"]),
            has_pixels=bool(blob["has_pixels"]),
            pixel_size=int(blob.get("pixel_size", 64)),
            hidden=int(blob.get("hidden", 128)),
            device=device,
        )
        pol.policy_contract = blob.get("policy_contract")
        pol.pixel_only = blob.get("pixel_only", False)
        if env is not None:
            pol.check_env(env)
        pol.net.load_state_dict(blob["state_dict"])
        pol.net.eval()
        return pol


def load_checkpoint_policy(env: gym.Env, *, path: str | Path, deterministic: bool = True):
    """Wrap a saved `.pt` checkpoint as a standard VidyaGym `Policy` callable."""
    pol = VidyaPolicy.load(path, env=env)
    agents = tuple(getattr(env.unwrapped, "agents", ("agent_0",)))

    def _choose(obs: Any, info: Any = None) -> Any:
        return pol.act(obs, agents=agents, deterministic=deterministic)

    return _choose
