"""Cache raw, unnormalized frame tokens once for independent decoder and dynamics fits."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from examples.ror2.train_pose import ANGLES, BUTTONS, DATA
from examples.ror2.train_renderer import CODEC, HW
from vidyagym.data import VidyaDataset
from vidyagym.train.wm.codecs import ImageCodec

FPS, FRAMES, PROMPT = 8, 40, 8
FORK = Path("examples/ror2/train_fork_1212/live11/pair.npz")


def read_clip(data):
    ds = VidyaDataset(data, split="train")
    ep = ds.read_episode(ds.episode_index_by_id(0), load_video=True, target_hw=HW)
    if (
        ds.info["decision_hz"] != FPS
        or ep.episode_idx != 0
        or len(ep.pixels) != ep.n_transitions + 1
        or len(ep.pixels) < FRAMES
        or not ep.valid[: FRAMES - 1].all()
        or ep.done[: FRAMES - 2].any()
    ):
        raise ValueError(
            "Expected 40 reset-inclusive observations of G2 train episode 0"
        )
    buttons = [ds.info["disc_names"].index(k) for k in BUTTONS]
    angles = [ds.info["cont_names"].index(k) for k in ANGLES]
    rgb = torch.from_numpy(ep.pixels[:FRAMES, 0].copy())
    keys = torch.from_numpy(ep.disc_action[: FRAMES - 1, 0][:, buttons]).int()
    look = torch.from_numpy(ep.cont_action[: FRAMES - 1, 0][:, angles]).float()
    return rgb, keys, look


def read_fork(path):
    # The first different command is transition 40, from frame 40 to 41.
    start = 41 - PROMPT
    with np.load(path) as rec:
        pixels = torch.from_numpy(rec["pixels"][:, start : start + FRAMES])
        keys = torch.zeros(2, FRAMES - 1, len(BUTTONS), dtype=torch.int)
        look = torch.zeros(2, FRAMES - 1, len(ANGLES))
        keys[..., BUTTONS.index("w")] = torch.from_numpy(rec["w"][:, start:])
        look[..., ANGLES.index("yaw")] = torch.from_numpy(rec["yaw"][:, start:])
    if not torch.equal(keys[0], keys[1]) or look[:, : PROMPT - 1].any():
        raise ValueError("Expected identical prompt controls and forward commands")
    expected = torch.zeros_like(look)
    expected[:, PROMPT - 1 : PROMPT - 1 + FPS, 0] = torch.tensor([[-9.0], [9.0]])
    if not torch.equal(look, expected):
        raise ValueError("Unexpected steering fork or turn order")
    rgb = (
        F.interpolate(
            pixels.flatten(0, 1).permute(0, 3, 1, 2).float(),
            size=HW,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        .round()
        .byte()
        .permute(0, 2, 3, 1)
        .reshape(2, FRAMES, *HW, 3)
    )
    # Native resets differ slightly. Do not let the prompt identify the branch.
    rgb[1, :PROMPT] = rgb[0, :PROMPT]
    return rgb, keys, look


@torch.no_grad()
def cache_clips(encoder, source, rgb, keys, look):
    """Frame encoder interface: [B,T,3,H,W] in [0,1] -> [B,T,grid_h*grid_w,C]."""
    tokens = encoder.encode(rgb.permute(0, 1, 4, 2, 3).float() / 255)
    h, w = encoder.grid_hw
    if tokens.shape != (len(rgb), FRAMES, h * w, encoder.latent_channels):
        raise ValueError("Expected a grid of tokens per frame")
    return dict(
        source=source,
        codec=encoder.variant,
        grid=(h, w),
        rgb=rgb,
        keys=keys,
        look=look,
        tokens=tokens.detach().cpu(),
    )


def load_clips(path):
    clips = torch.load(path, map_location="cpu", weights_only=True)
    n = {"ep0": 1, "fork": 2}[clips["source"]]
    h, w = clips["grid"]
    z = clips["tokens"]
    if (
        clips["rgb"].shape != (n, FRAMES, *HW, 3)
        or clips["keys"].shape != (n, FRAMES - 1, len(BUTTONS))
        or clips["look"].shape != (n, FRAMES - 1, len(ANGLES))
        or z.ndim != 4
        or z.shape[:3] != (n, FRAMES, h * w)
        or not torch.isfinite(z).all()
    ):
        raise ValueError("Cache does not match the RoR2 clip format")
    if n == 2 and not torch.equal(z[0, :PROMPT], z[1, :PROMPT]):
        raise ValueError("Steering branches require identical encoded prompts")
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--fork", type=Path, default=FORK)
    parser.add_argument("--codec-checkpoint", type=Path, default=CODEC)
    parser.add_argument("--source", choices=["ep0", "fork"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    codec = ImageCodec.from_checkpoint(args.codec_checkpoint, HW).eval()
    clips = (
        tuple(x.unsqueeze(0) for x in read_clip(args.data))
        if args.source == "ep0"
        else read_fork(args.fork)
    )
    cache = cache_clips(codec, args.source, *clips)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as f:
        torch.save(cache, f)
    print(args.out, cache["codec"], cache["tokens"].shape)
