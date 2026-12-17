"""Offline preflight for the modular state + MIRA pipeline. No training or network calls."""

import argparse
from pathlib import Path

import torch

from examples.ror2.mira_clips import CODEC, DATA, FPS, FRAMES, HW, PROMPT, load_clips
from examples.ror2.train_pose import ANGLES, BUTTONS
from examples.ror2.tune_frame_decoder import load_decoder
from vidyagym.data import VidyaDataset
from vidyagym.train.wm import (
    ImageCodec,
    JointConfig,
    JointWindows,
    StateCentricWorldModel,
    StateRenderer,
)


def load_example(data, cache):
    """Align the existing single-clip TAESD cache with observed G2 state and actions."""
    clips = load_clips(cache)
    ds = VidyaDataset(data)
    info = ds.info
    if clips["source"] != "ep0" or info["decision_hz"] != FPS:
        raise ValueError("Expected the 8 Hz G2 episode 0 cache")
    schema = {
        k: info[k] for k in ("agent_ids", "disc_names", "disc_heads", "cont_names")
    }
    settings = dict(
        **schema, state_dim=37, video_fps=FPS, frame_hw=HW, dim=512, heads=8, layers=4
    )
    # The clip cache covers only the first 40 frames, not a full JointWindows shard.
    windows = JointWindows(
        ds,
        None,
        JointConfig(**settings, view_owners=[]),
        split="train",
        length=FRAMES - 1,
    )
    clip = windows[windows.rows.index((0, 0))]
    for field, names, target in (("disc", BUTTONS, "keys"), ("cont", ANGLES, "look")):
        columns = [info[field + "_names"].index(name) for name in names]
        if not torch.equal(clip[field][:, 0, columns], clips[target][0]):
            raise ValueError("The cache and G2 window have different controls")
    if not clip["valid"].all():
        raise ValueError("Episode 0 must contain the entire clip")
    batch = {k: x[None] for k, x in clip.items()}
    batch["z"] = clips["tokens"][:, :, None]
    cfg = JointConfig(**settings, view_owners=[0], codec_id=clips["codec"])
    return cfg, batch


def build(cfg, batch, *, decoder=None):
    """Fresh modules. Compute normalization from just this one training example."""
    renderer = StateRenderer(cfg)
    model = StateCentricWorldModel(cfg, renderer=renderer, decoder=decoder)
    model.dynamics.fit_stats([{key: x[0] for key, x in batch.items()}])
    renderer.fit_stats(batch["z"])
    return model


@torch.no_grad()
def preflight(args):
    torch.manual_seed(28)
    cfg, batch = load_example(args.data, args.cache)
    codec = ImageCodec.from_checkpoint(args.codec_checkpoint, HW)
    if cfg.codec_id != codec.variant:
        raise ValueError("Encoder revision does not match the clip cache")
    decoder = load_decoder(codec, args.decoder) if args.decoder else codec.decode
    model = build(cfg, batch, decoder=decoder).eval()
    # Supply exactly eight real frames and two future commands, not future observations.
    prefix = {k: batch[k][:, :PROMPT] for k in ("state", "present", "z")}
    controls = {
        k: batch[k][:, : PROMPT + 1] for k in ("disc", "cont", "dt", "eligible")
    }
    draws = {"state": torch.randn(1, 2, 1, cfg.state_dim)}
    state = model.rollout(prefix, controls, draws)
    output = model.rollout(
        prefix,
        controls,
        draws,
        views=[0],
        video_steps=2,
        view_noise=torch.randn(1, 2, 1, codec.latent_tokens, codec.latent_channels),
    )
    if not all(torch.equal(x, output[k]) for k, x in state.items()):
        raise RuntimeError("Requesting video changed the predicted world")
    if not all(torch.isfinite(x).all() for x in output.values()):
        raise FloatingPointError("Non-finite rollout")
    for name in ("dynamics", "outcomes", "renderer"):
        print(name, sum(p.numel() for p in getattr(model, name).parameters()))
    print(
        "Untrained wiring check passed; identical state and outcomes, RGB:",
        tuple(output["rgb"].shape),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--codec-checkpoint", type=Path, default=CODEC)
    parser.add_argument("--decoder", type=Path)
    preflight(parser.parse_args())
