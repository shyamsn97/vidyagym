"""Modular PyTorch / SB3 feature extractors compiled from `ModelSchema`.

Imports `torch` and `stable_baselines3` lazily so core `vidyagym` stays zero-torch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym

from vidyagym.train.schema import ModelSchema


def require_train_deps() -> tuple[Any, Any, Any]:
    """Import `(torch, stable_baselines3, sb3_contrib)` or raise an actionable install error."""
    try:
        import sb3_contrib
        import stable_baselines3
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are not installed. Install them with:\n"
            '  pip install "vidyagym[train]"   # or: uv pip install torch stable-baselines3 sb3-contrib'
        ) from exc
    return torch, stable_baselines3, sb3_contrib


def _activation(torch: Any, name: str) -> Any:
    nn = torch.nn
    return {
        "relu": nn.ReLU,
        "silu": nn.SiLU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
    }[name]()


def _make_coord_conv_wrapper(torch: Any, module: Any) -> Any:
    """Append normalized [-1, 1] (x, y) coordinate channels to (B, C, H, W) inputs."""
    nn = torch.nn

    class _CoordConv(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: Any) -> Any:
            b, _, h, w = x.shape
            yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
            xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
            grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
            coords = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0).expand(b, -1, -1, -1)
            return self.inner(torch.cat((x, coords), dim=1))

    return _CoordConv(module)


def _build_nature_cnn(
    torch: Any, shape: tuple[int, ...], out_dim: int, coord_conv: bool = False, **_: Any
) -> Any:
    nn = torch.nn
    c, h, w = shape
    in_ch = c + (2 if coord_conv else 0)
    conv = nn.Sequential(
        nn.Conv2d(in_ch, 32, kernel_size=8, stride=4),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, stride=1),
        nn.ReLU(),
        nn.Flatten(),
    )
    with torch.no_grad():
        flat = conv(torch.zeros(1, in_ch, h, w)).shape[1]
    net = nn.Sequential(conv, nn.Linear(flat, out_dim), nn.ReLU())
    return _make_coord_conv_wrapper(torch, net) if coord_conv else net


def _build_impala_cnn(
    torch: Any,
    shape: tuple[int, ...],
    out_dim: int,
    channels: list[int] | None = None,
    coord_conv: bool = False,
) -> Any:
    nn = torch.nn

    class _ResBlock(nn.Module):
        def __init__(self, ch: int) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.ReLU(),
                nn.Conv2d(ch, ch, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(ch, ch, kernel_size=3, padding=1),
            )

        def forward(self, x: Any) -> Any:
            return x + self.block(x)

    c, h, w = shape
    stages: list[Any] = []
    in_ch = c + (2 if coord_conv else 0)
    for ch in channels or [16, 32, 32]:
        stages.extend(
            [
                nn.Conv2d(in_ch, ch, kernel_size=3, padding=1),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                _ResBlock(ch),
                _ResBlock(ch),
            ]
        )
        in_ch = ch
    stages.extend([nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten()])
    backbone = nn.Sequential(*stages)
    with torch.no_grad():
        flat = backbone(torch.zeros(1, c + (2 if coord_conv else 0), h, w)).shape[1]
    net = nn.Sequential(backbone, nn.Linear(flat, out_dim), nn.ReLU())
    return _make_coord_conv_wrapper(torch, net) if coord_conv else net


def _build_mlp(
    torch: Any,
    in_dim: int,
    hidden_dims: list[int],
    activation: str = "silu",
    layer_norm: bool = True,
) -> tuple[Any, int]:
    nn = torch.nn
    layers: list[Any] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(_activation(torch, activation))
        cur = h
    return nn.Sequential(*layers) if layers else nn.Identity(), cur


def _build_residual_mlp(
    torch: Any,
    in_dim: int,
    hidden_dims: list[int],
    activation: str = "silu",
    layer_norm: bool = True,
) -> tuple[Any, int]:
    nn = torch.nn
    width = hidden_dims[0] if hidden_dims else in_dim
    depth = max(1, len(hidden_dims))

    class _ResMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(in_dim, width)
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(width) if layer_norm else nn.Identity(),
                        nn.Linear(width, width),
                        _activation(torch, activation),
                        nn.Linear(width, width),
                    )
                    for _ in range(depth)
                ]
            )
            self.out_act = _activation(torch, activation)

        def forward(self, x: Any) -> Any:
            h = self.in_proj(x)
            for blk in self.blocks:
                h = h + blk(h)
            return self.out_act(h)

    return _ResMLP(), width


VISION_ENCODERS: dict[str, Callable[..., Any]] = {
    "nature_cnn": _build_nature_cnn,
    "impala_cnn": _build_impala_cnn,
}

STATE_ENCODERS: dict[str, Callable[..., tuple[Any, int]]] = {
    "mlp": _build_mlp,
    "residual_mlp": _build_residual_mlp,
}


def build_features_extractor_class() -> type[Any]:
    """Return `VidyaFeaturesExtractor(BaseFeaturesExtractor)` class."""
    torch, sb3, _ = require_train_deps()
    nn = torch.nn
    BaseFeaturesExtractor = sb3.common.torch_layers.BaseFeaturesExtractor

    class VidyaFeaturesExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space: gym.spaces.Dict,
            schema: dict[str, Any] | ModelSchema,
        ) -> None:
            model_schema = (
                schema if isinstance(schema, ModelSchema) else ModelSchema.model_validate(schema)
            )
            fusion_dims = list(model_schema.fusion.hidden_dims)
            out_dim = fusion_dims[-1] if fusion_dims else 128
            super().__init__(observation_space, features_dim=out_dim)

            self.encoders = nn.ModuleDict()
            branch_dims: list[int] = []

            if "pixels" in observation_space.spaces and model_schema.vision.encoder != "none":
                pbox = observation_space.spaces["pixels"]
                enc_fn = VISION_ENCODERS[model_schema.vision.encoder]
                self.encoders["pixels"] = enc_fn(
                    torch,
                    pbox.shape,
                    model_schema.vision.out_dim,
                    channels=model_schema.vision.channels,
                    coord_conv=model_schema.vision.coord_conv,
                )
                branch_dims.append(model_schema.vision.out_dim)

            if "state" in observation_space.spaces and model_schema.state.encoder != "none":
                sbox = observation_space.spaces["state"]
                enc_fn = STATE_ENCODERS[model_schema.state.encoder]
                mod, s_out = enc_fn(
                    torch,
                    int(sbox.shape[0]),
                    model_schema.state.hidden_dims,
                    activation=model_schema.state.activation,
                    layer_norm=model_schema.state.layer_norm,
                )
                self.encoders["state"] = mod
                branch_dims.append(s_out)

            if "text" in observation_space.spaces and model_schema.text.encoder != "none":
                tbox = observation_space.spaces["text"]
                mod, t_out = _build_mlp(
                    torch,
                    int(tbox.shape[0]),
                    [model_schema.text.out_dim],
                    activation="silu",
                    layer_norm=True,
                )
                self.encoders["text"] = mod
                branch_dims.append(t_out)

            total_in = sum(branch_dims)
            if total_in <= 0:
                raise ValueError("ModelSchema disabled all available observation modalities")

            self.fusion, final_dim = _build_mlp(
                torch,
                total_in,
                fusion_dims,
                activation=model_schema.state.activation,
                layer_norm=model_schema.state.layer_norm,
            )
            self._features_dim = final_dim

        def forward(self, observations: dict[str, Any]) -> Any:
            feats = []
            for key, enc in self.encoders.items():
                x = observations[key]
                if key == "pixels":
                    x = x.float() / 255.0
                else:
                    x = x.float()
                feats.append(enc(x))
            combined = torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]
            return self.fusion(combined)

    return VidyaFeaturesExtractor


__all__ = [
    "STATE_ENCODERS",
    "VISION_ENCODERS",
    "build_features_extractor_class",
    "require_train_deps",
]
