"""Policy adapter so `vidyagym play --policy "vidyagym.train.policy:load?path=..."` works."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.train.extractors import build_features_extractor_class, require_train_deps
from vidyagym.train.runner import _select_algo_class
from vidyagym.train.wrappers import VidyaActionAdapter, VidyaActionMasker, VidyaObsAdapter


class SB3Policy:
    """Wraps a saved SB3 / sb3-contrib checkpoint as a callable VidyaGym `Policy`."""

    def __init__(
        self,
        env: gym.Env,
        *,
        path: str | Path,
        deterministic: bool = True,
        device: str = "auto",
    ) -> None:
        _, sb3, sb3_contrib = require_train_deps()
        ckpt = Path(path).expanduser().resolve()
        meta_path = ckpt.parent / "vidyagym_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        self.obs_adapter = VidyaObsAdapter(
            env,
            obs_mode=meta.get("obs_mode", "auto"),
            include_text=bool(meta.get("include_text", False)),
            text_buckets=int(meta.get("text_buckets", 256)),
            symlog_state=bool(meta.get("symlog_state", True)),
        )
        self.action_adapter = VidyaActionAdapter(self.obs_adapter)
        self.masker = VidyaActionMasker(self.action_adapter)
        self.algo_name = str(meta.get("algo", "ppo"))
        self.deterministic = bool(deterministic)
        self._lstm_states: Any = None
        self._ep_start = np.ones((1,), dtype=bool)

        algo_cls = _select_algo_class(self.algo_name, sb3, sb3_contrib)
        ExtractorCls = build_features_extractor_class()
        self.model = algo_cls.load(
            str(ckpt),
            device=device,
            custom_objects={"features_extractor_class": ExtractorCls},
        )

    def reset(self) -> None:
        self._lstm_states = None
        self._ep_start = np.ones((1,), dtype=bool)

    def __call__(self, observation: Any) -> Any:
        obs = self.obs_adapter.observation(observation)
        if self.algo_name == "maskable_ppo":
            raw_act, _ = self.model.predict(
                obs,
                action_masks=self.masker.action_masks(),
                deterministic=self.deterministic,
            )
        elif self.algo_name == "recurrent_ppo":
            raw_act, self._lstm_states = self.model.predict(
                obs,
                state=self._lstm_states,
                episode_start=self._ep_start,
                deterministic=self.deterministic,
            )
            self._ep_start = np.zeros((1,), dtype=bool)
        else:
            raw_act, _ = self.model.predict(obs, deterministic=self.deterministic)
        return self.action_adapter.action(raw_act)


def load(
    env: gym.Env,
    *,
    path: str | Path,
    deterministic: bool = True,
    device: str = "auto",
) -> SB3Policy:
    """Factory compatible with `vidyagym play --policy vidyagym.train.policy:load?path=...`."""
    return SB3Policy(env, path=path, deterministic=deterministic, device=device)


__all__ = ["SB3Policy", "load"]
