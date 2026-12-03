"""Pydantic schemas and architecture presets for `vidyagym train`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import yaml
from pydantic import BaseModel, Field


class VisionEncoderConfig(BaseModel):
    encoder: Literal["none", "nature_cnn", "impala_cnn"] = "impala_cnn"
    channels: list[int] = Field(default_factory=lambda: [16, 32, 32])
    out_dim: int = 128
    coord_conv: bool = False


class StateEncoderConfig(BaseModel):
    encoder: Literal["none", "mlp", "residual_mlp"] = "mlp"
    hidden_dims: list[int] = Field(default_factory=lambda: [128, 128])
    activation: Literal["relu", "silu", "gelu", "tanh"] = "silu"
    layer_norm: bool = True
    symlog_inputs: bool = True


class TextEncoderConfig(BaseModel):
    encoder: Literal["none", "hashed_bow"] = "none"
    buckets: int = 256
    out_dim: int = 64


class FusionConfig(BaseModel):
    hidden_dims: list[int] = Field(default_factory=lambda: [256, 128])
    recurrent: Literal["none", "lstm"] = "none"
    lstm_hidden_size: int = 128


class AlgoConfig(BaseModel):
    name: Literal["auto", "ppo", "maskable_ppo", "recurrent_ppo"] = "auto"
    learning_rate: float = 3e-4
    n_steps: int = 256
    batch_size: int = 64
    n_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    clip_range: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5


class ModelSchema(BaseModel):
    """Composable architecture + PPO hyperparameter schema for SB3."""

    vision: VisionEncoderConfig = Field(default_factory=VisionEncoderConfig)
    state: StateEncoderConfig = Field(default_factory=StateEncoderConfig)
    text: TextEncoderConfig = Field(default_factory=TextEncoderConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    algo: AlgoConfig = Field(default_factory=AlgoConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelSchema:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Architecture file {path} must contain a YAML mapping")
        return cls.model_validate(raw)


class TrainConfig(BaseModel):
    """Serializable configuration written to `runs/<id>/config.json`."""

    env_id: str
    total_timesteps: int = 20_000
    obs_mode: Literal["auto", "state", "pixels", "both"] = "auto"
    include_text: bool = False
    arch: str = "auto"
    num_envs: int = 1
    timescale: float | None = None
    frame: str | None = None
    seed: int = 0
    device: str = "auto"
    eval_every: int = 4_000
    eval_episodes: int = 3
    baseline_episodes: int = 3
    teacher: str | None = None
    bc_episodes: int = 0
    bc_top_pct: float = 0.5
    bc_epochs: int = 10
    bc_lr: float = 1e-3
    critic_warmup_steps: int = 0
    kl_coef: float = 0.0
    out_dir: str = "runs/vidyagym-ppo"
    model_schema: ModelSchema = Field(default_factory=ModelSchema)
    make_kwargs: dict[str, Any] = Field(default_factory=dict)


PRESETS: dict[str, ModelSchema] = {
    "state_mlp": ModelSchema(
        vision=VisionEncoderConfig(encoder="none"),
        state=StateEncoderConfig(encoder="mlp", hidden_dims=[128, 128], layer_norm=True),
        text=TextEncoderConfig(encoder="none"),
        fusion=FusionConfig(hidden_dims=[128]),
        algo=AlgoConfig(name="auto"),
    ),
    "nature_cnn": ModelSchema(
        vision=VisionEncoderConfig(encoder="nature_cnn", out_dim=128),
        state=StateEncoderConfig(encoder="mlp", hidden_dims=[128]),
        text=TextEncoderConfig(encoder="none"),
        fusion=FusionConfig(hidden_dims=[256, 128]),
        algo=AlgoConfig(name="auto"),
    ),
    "impala_cnn": ModelSchema(
        vision=VisionEncoderConfig(encoder="impala_cnn", channels=[16, 32, 32], out_dim=128),
        state=StateEncoderConfig(encoder="mlp", hidden_dims=[128, 128]),
        text=TextEncoderConfig(encoder="none"),
        fusion=FusionConfig(hidden_dims=[256, 128]),
        algo=AlgoConfig(name="auto"),
    ),
    "recurrent_impala": ModelSchema(
        vision=VisionEncoderConfig(encoder="impala_cnn", channels=[16, 32, 32], out_dim=128),
        state=StateEncoderConfig(encoder="mlp", hidden_dims=[128, 128]),
        text=TextEncoderConfig(encoder="none"),
        fusion=FusionConfig(hidden_dims=[256, 128], recurrent="lstm", lstm_hidden_size=128),
        algo=AlgoConfig(name="recurrent_ppo"),
    ),
}


def resolve_model_schema(
    arch: str = "auto",
    *,
    obs_space: gym.Space,
    has_action_mask: bool = False,
    arch_file: str | Path | None = None,
    algo_override: str | None = None,
) -> ModelSchema:
    """Resolve preset or YAML file and adapt encoders/algorithm to the env's spaces."""
    if arch_file is not None:
        schema = ModelSchema.from_yaml(arch_file)
    elif arch == "auto":
        keys = set(obs_space.spaces) if isinstance(obs_space, gym.spaces.Dict) else set()
        has_pixels = "pixels" in keys
        has_state = "state" in keys
        has_text = "text" in keys
        if has_pixels:
            schema = PRESETS["impala_cnn"].model_copy(deep=True)
            if not has_state:
                schema.state.encoder = "none"
        else:
            schema = PRESETS["state_mlp"].model_copy(deep=True)
        if has_text:
            schema.text.encoder = "hashed_bow"
    elif arch in PRESETS:
        schema = PRESETS[arch].model_copy(deep=True)
    else:
        raise ValueError(
            f"Unknown architecture preset {arch!r}; expected one of {sorted(['auto', *PRESETS])}"
        )

    # Disable encoders whose modalities are absent from the adapted observation space.
    if isinstance(obs_space, gym.spaces.Dict):
        keys = set(obs_space.spaces)
        if "pixels" not in keys:
            schema.vision.encoder = "none"
        if "state" not in keys:
            schema.state.encoder = "none"
        if "text" not in keys:
            schema.text.encoder = "none"
        else:
            if schema.text.encoder == "none":
                schema.text.encoder = "hashed_bow"

    if algo_override and algo_override != "auto":
        schema.algo.name = algo_override  # type: ignore[assignment]
    if schema.algo.name == "auto":
        if schema.fusion.recurrent == "lstm":
            schema.algo.name = "recurrent_ppo"
        elif has_action_mask:
            schema.algo.name = "maskable_ppo"
        else:
            schema.algo.name = "ppo"

    return schema


__all__ = [
    "AlgoConfig",
    "FusionConfig",
    "ModelSchema",
    "PRESETS",
    "StateEncoderConfig",
    "TextEncoderConfig",
    "TrainConfig",
    "VisionEncoderConfig",
    "resolve_model_schema",
]
