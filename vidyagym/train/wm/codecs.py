"""Frozen pretrained video codecs (`TAEHVCodec`) and fast CPU smoke codec (`StateOnlyCodec`)."""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from vidyagym.data.dataset import VidyaDataset
from vidyagym.data.windows import available_chunks, chunk_frame_offset
from vidyagym.train.wm.core import BaseCodec

# Pretrained TAEHV variant metadata: (filename, latent_channels, spatial_compression, temporal_compression)
# Note: taehv1_5* and taew2_2* use patch_size=2 pixelunshuffle + 3x stride-2 convs = 16x spatial compression.
TAEHV_SPECS: dict[str, tuple[str, int, int, int]] = {
    "taehv1_5_super": ("taehv1_5_super.pth", 32, 16, 4),
    "taehv1_5": ("taehv1_5.pth", 32, 16, 4),
    "taew2_2_super": ("taew2_2_super.pth", 48, 16, 4),
    "taew2_2": ("taew2_2.pth", 48, 16, 4),
    "taew2_1": ("taew2_1.pth", 16, 8, 4),
}


def _unpack_image_tokens(tokens, grid_hw, patch_size, dtype):
    b, t, n, c = tokens.shape
    if (n, c) != (grid_hw[0] * grid_hw[1], 4 * patch_size**2):
        raise ValueError("Incompatible TAESD token grid or channel count")
    x = tokens.transpose(-1, -2).reshape(b * t, c, *grid_hw)
    return F.pixel_shuffle(x, patch_size).to(dtype)


class ImageDecoder(nn.Module):
    """Independent trainable TAESD decoder: raw frame tokens -> RGB in [0, 1]."""

    def __init__(self, codec: ImageCodec):
        super().__init__()
        self.decoder = deepcopy(codec.vae.decoder).requires_grad_(True)
        self.grid_hw = codec.grid_hw
        self.patch_size = codec.patch_size
        self.variant = codec.variant

    def forward(self, tokens: Tensor) -> Tensor:
        dtype = next(self.decoder.parameters()).dtype
        z = _unpack_image_tokens(tokens, self.grid_hw, self.patch_size, dtype)
        pixels = torch.cat([self.decoder(part) for part in z.split(16)])
        return ((pixels.float() + 1) * 0.5).clamp(0, 1).unflatten(0, tokens.shape[:2])


class ImageCodec(BaseCodec):
    """Frozen TAESD: one RGB observation per latent, with no temporal padding."""

    temporal_chunk = 1
    patch_size = 4
    latent_channels = 4 * patch_size**2

    def __init__(self, vae: nn.Module, frame_hw: tuple[int, int], variant: str) -> None:
        super().__init__()
        self.vae = vae.eval().requires_grad_(False)
        self.frame_hw = tuple(frame_hw)
        self.variant = variant
        h, w = self.frame_hw
        if min(h, w) <= 0 or h % 32 or w % 32:
            raise ValueError("ImageCodec requires positive frame dimensions divisible by 32")
        self.grid_hw = (h // 32, w // 32)
        self.latent_tokens = self.grid_hw[0] * self.grid_hw[1]

    @classmethod
    def from_pretrained(cls, frame_hw: tuple[int, int] = (256, 512), *, revision: str | None = None):
        from diffusers import AutoencoderTiny
        from huggingface_hub import snapshot_download

        repo = "madebyollin/taesd"
        path = snapshot_download(repo, revision=revision, allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"])
        vae = AutoencoderTiny.from_pretrained(path, use_safetensors=True)
        return cls(vae, frame_hw, f"{repo}@{Path(path).name}")

    @classmethod
    def _from_config(cls, settings, frame_hw, variant):
        from diffusers import AutoencoderTiny

        settings = {
            k: v for k, v in settings.items()
            if not k.startswith("_") and k != "block_out_channels"
        }
        return cls(AutoencoderTiny.from_config(settings), frame_hw, variant)

    @classmethod
    def from_checkpoint(cls, path: Path, frame_hw: tuple[int, int]) -> ImageCodec:
        """Reuse only TAESD weights from a local single-shard image checkpoint."""
        from safetensors import safe_open

        cfg = json.loads((path / "config.json").read_text())
        if not cfg.get("codec_config") or not cfg.get("codec_id", "").startswith("madebyollin/taesd@"):
            raise ValueError("Expected a checkpoint with an embedded TAESD codec")
        codec = cls._from_config(cfg["codec_config"], frame_hw, cfg["codec_id"])
        with safe_open(path / "model.safetensors", framework="pt") as weights:
            codec.load_state_dict({
                key.removeprefix("codec."): weights.get_tensor(key)
                for key in weights.keys() if key.startswith("codec.")
            })
        return codec

    @classmethod
    def bind(cls, config, codec: ImageCodec | None) -> ImageCodec | None:
        """Persist frozen codec metadata or rebuild the module before loading weights."""
        if codec is None and config.codec_config is not None:
            codec = cls._from_config(config.codec_config, config.frame_hw, config.codec_id)
        if codec is not None:
            if tuple(config.frame_hw) != codec.frame_hw:
                raise ValueError("Codec and predictor frame sizes must match")
            config.codec_id = codec.variant
            config.codec_config = {k: v for k, v in codec.vae.config.items() if not k.startswith("_")}
        return codec

    @torch.no_grad()
    def encode(self, pixels: Tensor) -> Tensor:
        b, t = pixels.shape[:2]
        chunks = []
        for x in pixels.flatten(0, 1).split(16):
            x = F.interpolate(x.float(), size=self.frame_hw, mode="bilinear", align_corners=False)
            z = self.vae.encode((2 * x - 1).to(self.vae.dtype)).latents
            chunks.append(F.pixel_unshuffle(z, self.patch_size).flatten(2).transpose(1, 2))
        return torch.cat(chunks).reshape(b, t, self.latent_tokens, self.latent_channels).float()

    @torch.no_grad()
    def decode(self, z_tokens: Tensor) -> Tensor:
        z = _unpack_image_tokens(z_tokens, self.grid_hw, self.patch_size, self.vae.dtype)
        pixels = torch.cat([self.vae.decode(part).sample for part in z.split(16)])
        return ((pixels.float() + 1) * 0.5).clamp(0, 1).unflatten(0, z_tokens.shape[:2])


class StateOnlyCodec(BaseCodec):
    """Zero-download CPU/CI smoke codec mapping normalized `(B, T, D_s)` -> `(B, T, S_z, D_s)`."""

    def __init__(self, state_dim: int, n_latent_tokens: int = 8) -> None:
        super().__init__()
        self.temporal_chunk = 1
        self.latent_tokens = max(int(n_latent_tokens), 1)
        self.latent_channels = max(int(state_dim), 1)

    @torch.no_grad()
    def encode(self, state: Tensor) -> Tensor:
        # state: (T, D_s) or (B, T, D_s) -> (B, T, S_z, D_s)
        if state.ndim == 2:
            state = state.unsqueeze(0)
        return state.unsqueeze(2).expand(-1, -1, self.latent_tokens, -1).contiguous()

    @torch.no_grad()
    def decode(self, z: Tensor) -> Tensor:
        # z: (B, T, S_z, D_s) -> (B, T, D_s)
        return z.mean(dim=2)


def codec_latent_geometry(
    codec_type: str,
    frame_hw: tuple[int, int] = (360, 640),
    patch_size: int = 2,
    state_dim: int = 8,
    state_tokens: int = 8,
) -> tuple[int, int, int, tuple[int, int]]:
    """Return `(temporal_chunk, latent_tokens, latent_channels, grid_hw)` without loading weights."""
    if codec_type == "state_only":
        return 1, max(int(state_tokens), 1), max(int(state_dim), 1), (1, max(int(state_tokens), 1))
    if codec_type not in TAEHV_SPECS:
        raise ValueError(f"Unknown codec_type {codec_type!r}; choose from ['state_only', *sorted(TAEHV_SPECS)]")
    _, c_lat, s_down, t_down = TAEHV_SPECS[codec_type]
    stride = s_down * int(patch_size)
    h_pad = ((int(frame_hw[0]) + stride - 1) // stride) * stride
    w_pad = ((int(frame_hw[1]) + stride - 1) // stride) * stride
    grid_hw = (h_pad // stride, w_pad // stride)
    return t_down, grid_hw[0] * grid_hw[1], c_lat * int(patch_size) * int(patch_size), grid_hw


class TAEHVCodec(BaseCodec):
    """Frozen pretrained `madebyollin/taehv` codec (~1.8 ms/frame live decode, <0.8 GB VRAM).

    Conventions (matching `madebyollin/taehv` natively):
      - Input/output video is `NTCHW` `(B, T, 3, H, W)` in `[0, 1]`.
      - Latents are `NTCHW` `(B, T_lat, C_lat, H_l, W_l)` with zero extra mean/std rescaling.
      - Applies `patch_size x patch_size` spatial patchify -> `(B, T_lat, S_z, C_lat * p^2)`.
    """

    def __init__(
        self,
        taehv: nn.Module,
        *,
        frame_hw: tuple[int, int] = (360, 640),
        patch_size: int = 2,
        spatial_compression: int = 16,
        temporal_compression: int = 4,
        c_lat: int | None = None,
        variant: str = "taehv1_5",
    ) -> None:
        super().__init__()
        self.taehv = taehv.eval()
        for p in self.taehv.parameters():
            p.requires_grad_(False)

        self.variant = str(variant)
        self.frame_hw = (int(frame_hw[0]), int(frame_hw[1]))
        self.patch_size = max(int(patch_size), 1)
        self.spatial_compression = int(spatial_compression)
        self.temporal_chunk = int(temporal_compression)
        self.c_lat = int(c_lat or getattr(taehv, "latent_channels", 32))

        stride = self.spatial_compression * self.patch_size
        self.padded_hw = (
            ((self.frame_hw[0] + stride - 1) // stride) * stride,
            ((self.frame_hw[1] + stride - 1) // stride) * stride,
        )
        self.grid_hw = (self.padded_hw[0] // stride, self.padded_hw[1] // stride)
        self.latent_tokens = self.grid_hw[0] * self.grid_hw[1]
        self.latent_channels = self.c_lat * self.patch_size * self.patch_size

    @classmethod
    def from_pretrained(
        cls,
        variant: str = "taehv1_5",
        *,
        frame_hw: tuple[int, int] = (360, 640),
        patch_size: int = 2,
        checkpoint_path: str | Path | None = None,
        revision: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> TAEHVCodec:
        """Load frozen pretrained `madebyollin/taehv` weights (downloading once to cache if needed)."""
        if variant not in TAEHV_SPECS:
            raise ValueError(f"Unsupported TAEHV variant {variant!r}; choose from {sorted(TAEHV_SPECS)}")
        filename, c_lat, s_down, t_down = TAEHV_SPECS[variant]
        try:
            from taehv import TAEHV
        except ImportError as exc:
            raise ImportError(
                "TAEHVCodec requires `taehv` (https://github.com/madebyollin/taehv): "
                "`pip install git+https://github.com/madebyollin/taehv.git`"
            ) from exc

        if checkpoint_path is None:
            rev = str(revision or "main")
            cache_dir = Path(os.environ.get("VIDYAGYM_CACHE_DIR", Path.home() / ".cache" / "vidyagym" / "taehv"))
            if rev != "main":
                cache_dir = cache_dir / rev
            cache_dir.mkdir(parents=True, exist_ok=True)
            local_ckpt = cache_dir / filename
            if not local_ckpt.is_file():
                import urllib.request

                url = f"https://github.com/madebyollin/taehv/raw/{rev}/{filename}"
                urllib.request.urlretrieve(url, str(local_ckpt))
            ckpt = str(local_ckpt)
        else:
            ckpt = str(checkpoint_path)

        model = TAEHV(ckpt, arch_name=variant)
        if dtype is None:
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = model.to(dtype=dtype)
        return cls(
            model,
            frame_hw=frame_hw,
            patch_size=patch_size,
            spatial_compression=s_down,
            temporal_compression=t_down,
            c_lat=c_lat,
            variant=variant,
        )

    def _prepare_video(self, pixels: Tensor) -> Tensor:
        b, t, c, h, w = pixels.shape
        x = pixels.reshape(b * t, c, h, w).float()
        if (h, w) != self.frame_hw:
            x = F.interpolate(x, size=self.frame_hw, mode="bilinear", align_corners=False)
        pad_h = self.padded_hw[0] - self.frame_hw[0]
        pad_w = self.padded_hw[1] - self.frame_hw[1]
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x.clamp(0.0, 1.0).reshape(b, t, c, self.padded_hw[0], self.padded_hw[1])

    def _taehv_dtype(self) -> torch.dtype:
        p = next(self.taehv.parameters(), None)
        return p.dtype if p is not None else torch.float32

    @torch.no_grad()
    def encode(self, pixels: Tensor) -> Tensor:
        # pixels: (T*4, 3, H, W) or (B, T*4, 3, H, W) in [0, 1] -> (B, T_lat, S_z, D_z)
        if pixels.ndim == 4:
            pixels = pixels.unsqueeze(0)
        vid = self._prepare_video(pixels).to(self._taehv_dtype())
        try:
            z = self.taehv.encode_video(vid, parallel=True, show_progress_bar=False).float()
        except TypeError:
            z = self.taehv.encode_video(vid, parallel=True).float()
        b, t_lat, c, h_l, w_l = z.shape
        p = self.patch_size
        return (
            z.view(b, t_lat, c, h_l // p, p, w_l // p, p)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .contiguous()
            .view(b, t_lat, (h_l // p) * (w_l // p), c * p * p)
        )

    @property
    def needs_decode_tail(self) -> bool:
        """A trimmed decoder needs one additional latent to render the last chunk."""
        return int(getattr(self.taehv, "frames_to_trim", 0)) > 0

    @torch.no_grad()
    def encode_with_tail(self, pixels: Tensor) -> tuple[Tensor, Tensor | None]:
        """Encode a complete target clip and a separate end-of-clip flush target.

        Repeating the final RGB observation through the temporal encoder preserves
        its history. This is NOT the same as copying the previous latent. No
        observations beyond this clip are required. Never use the tail as context.
        """
        if pixels.ndim == 4:
            pixels = pixels.unsqueeze(0)
        if not pixels.size(1) or pixels.size(1) % self.temporal_chunk:
            raise ValueError("Expected a nonempty whole number of video chunks")
        if not self.needs_decode_tail:
            return self.encode(pixels), None
        pad = pixels[:, -1:].expand(-1, self.temporal_chunk, -1, -1, -1)
        encoded = self.encode(torch.cat([pixels, pad], dim=1))
        return encoded[:, :-1], encoded[:, -1:]

    @torch.no_grad()
    def decode(self, z_tokens: Tensor, *, tail: Tensor | None = None) -> Tensor:
        """Decode exactly T chunks. A flush latent supplies decoder context, never extra frames."""
        # z_tokens: (B, T_lat, S_z, D_z) -> (B, T_lat * C_t, 3, H, W) in [0, 1]
        b, t_lat, _, _ = z_tokens.shape
        if tail is not None:
            if not self.needs_decode_tail or tail.shape != z_tokens[:, -1:].shape:
                raise ValueError("Expected one matching tail latent for a trimmed video decoder")
            z_tokens = torch.cat([z_tokens, tail], dim=1)
        elif self.needs_decode_tail:
            # Compatibility for standalone callers without a predictor or source pixels.
            z_tokens = torch.cat([z_tokens, z_tokens[:, -1:]], dim=1)
        t_in = z_tokens.shape[1]
        h_g, w_g = self.grid_hw
        p = self.patch_size
        c = self.c_lat
        z = (
            z_tokens.to(self._taehv_dtype())
            .view(b, t_in, h_g, w_g, c, p, p)
            .permute(0, 1, 4, 2, 5, 3, 6)
            .contiguous()
            .view(b, t_in, c, h_g * p, w_g * p)
        )
        try:
            vid = self.taehv.decode_video(z, parallel=True, show_progress_bar=False).float().clamp(0.0, 1.0)
        except TypeError:
            vid = self.taehv.decode_video(z, parallel=True).float().clamp(0.0, 1.0)
        target_t = t_lat * self.temporal_chunk
        if vid.shape[1] > target_t:
            vid = vid[:, :target_t]
        return vid[:, :, :, : self.frame_hw[0], : self.frame_hw[1]].contiguous()


def build_codec(
    codec_type: str,
    *,
    frame_hw: tuple[int, int] = (360, 640),
    patch_size: int = 2,
    state_dim: int = 8,
    state_tokens: int = 8,
    checkpoint_path: str | Path | None = None,
    revision: str | None = None,
    **kwargs: Any,
) -> BaseCodec:
    """Construct the frozen codec specified in `WaypointConfig`."""
    del kwargs
    if codec_type == "state_only":
        return StateOnlyCodec(state_dim=state_dim, n_latent_tokens=state_tokens)
    return TAEHVCodec.from_pretrained(
        codec_type,
        frame_hw=frame_hw,
        patch_size=patch_size,
        checkpoint_path=checkpoint_path,
        revision=revision,
    )


def _episode_fingerprint(dataset: VidyaDataset, meta: dict[str, Any], codec: BaseCodec) -> str:
    """Hash episode source files + codec geometry so stale latent caches are invalidated."""
    h = hashlib.sha256()
    payload = {
        "codec_cls": type(codec).__name__,
        "variant": getattr(codec, "variant", "state_only"),
        "frame_hw": list(getattr(codec, "frame_hw", ())),
        "patch_size": int(getattr(codec, "patch_size", 1)),
        "temporal_chunk": int(codec.temporal_chunk),
        "latent_tokens": int(codec.latent_tokens),
        "latent_channels": int(codec.latent_channels),
        "episode_id": meta.get("episode_id"),
        "agent_ids": meta.get("agent_ids"),
        "view_ids": dataset.info.get("view_ids"),
        "schema_version": int(meta.get("schema_version", 1)),
        "length": int(meta.get("length", 0)),
        "n_obs": int(meta.get("n_obs", 0)),
    }
    h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    for rel in [meta.get("data_file") or meta.get("data_path"),
                *(meta.get("video_files") or meta.get("video_paths") or {}).values()]:
        if not rel:
            continue
        p = dataset.root / str(rel)
        if p.is_file():
            st = p.stat()
            h.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()[:16]


@torch.no_grad()
def precompute_latents(
    dataset: VidyaDataset,
    codec: BaseCodec,
    out_dir: str | os.PathLike[str],
    *,
    device: str = "cuda",
    include_reset: bool = False,
) -> Path:
    """Encode every episode's POV videos (or per-agent states) into fp16 `(T_lat, N, S_z, D_z)` shards.

    In Dataset v2 (`schema_version >= 2`), visual chunk `k` encodes post-action frames
    `obs[1 + k*F .. (k+1)*F]`, matching `vidyagym/data/windows.py` 1:1 with zero shift.
    With `include_reset=True`, mmap-ready ImageCodec shards contain obs[0] through obs[T].
    """
    if include_reset and not isinstance(codec, ImageCodec):
        raise ValueError("Including obs[0] requires a per-frame ImageCodec")
    # Keep full-observation caches separate from the legacy post-action shards.
    out = Path(out_dir) / "with_reset" if include_reset else Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    codec = codec.to(device).eval()
    is_visual = not isinstance(codec, StateOnlyCodec)
    if not is_visual:
        stats = dataset.stats
        s_mean = stats["state_mean"]
        s_std = np.maximum(stats["state_std"], 1e-3)
    ct = max(int(codec.temporal_chunk), 1)

    meta_path = out / "cache_meta.json"
    cache_meta: dict[str, str] = {}
    if meta_path.is_file():
        try:
            cache_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            cache_meta = {}

    for idx in range(len(dataset)):
        meta = dataset.episodes[idx]
        ep_idx = int(meta["episode_idx"])
        key = str(ep_idx)
        fp = _episode_fingerprint(dataset, meta, codec)
        suffix = "npy" if include_reset else "npz"
        dst = out / f"ep_{ep_idx:06d}.{suffix}"
        if dst.is_file() and cache_meta.get(key) == fp:
            try:
                if include_reset:
                    shape = np.load(dst, mmap_mode="r", allow_pickle=False).shape
                else:
                    with np.load(dst, allow_pickle=False) as arc:
                        shape = arc["latents"].shape
                if (len(shape) == 4 and shape[2:] == (codec.latent_tokens, codec.latent_channels)
                        and (not include_reset or shape[0] == meta.get("n_obs"))):
                    continue
            except Exception:
                pass
        if include_reset:
            ep = dataset.read_episode(idx, load_video=True, target_hw=codec.frame_hw)
            if ep.schema_version < 2 or ep.n_obs != ep.n_transitions + 1:
                raise ValueError(f"Episode {ep_idx} needs T+1 RGB observations for T transitions")
        else:
            ep = dataset.read_episode(idx, load_video=is_visual)
        offset = chunk_frame_offset(ep)
        n_chunks = available_chunks(ep, ct)
        if n_chunks <= 0:
            continue
        frame_start = 0 if include_reset else offset
        frame_end = offset + n_chunks * ct
        n_agents = ep.state.shape[1]
        per_agent_latents: list[np.ndarray] = []

        if is_visual:
            if ep.pixels is None:
                raise ValueError(f"Episode {ep_idx} has no video for {type(codec).__name__}")
            n_cam = ep.pixels.shape[1]
            for a_i in range(n_cam):
                px = (
                    torch.from_numpy(ep.pixels[frame_start:frame_end, a_i].astype(np.float32) / 255.0)
                    .permute(0, 3, 1, 2)
                    .unsqueeze(0)
                    .to(device)
                )
                per_agent_latents.append(codec.encode(px)[0].cpu().numpy().astype(np.float16))
        else:
            for a_i in range(n_agents):
                raw_st = ep.state[frame_start:frame_end, a_i, :]
                if s_mean.shape[0] == raw_st.shape[-1]:
                    st = ((raw_st - s_mean) / s_std).astype(np.float32)
                else:
                    st = raw_st.astype(np.float32)
                lat_i = codec.encode(torch.from_numpy(st).unsqueeze(0).to(device))[0].cpu().numpy().astype(np.float16)
                per_agent_latents.append(lat_i)

        lat = np.stack(per_agent_latents, axis=1)  # (T_lat, N, S_z, D_z)
        if include_reset:
            np.save(dst, lat, allow_pickle=False)
        else:
            np.savez_compressed(dst, latents=lat)
        cache_meta[key] = fp

    meta_path.write_text(json.dumps(cache_meta, indent=2), encoding="utf-8")
    return out
