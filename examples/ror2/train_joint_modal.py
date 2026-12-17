"""Train the 30M joint model on one ephemeral Modal L4, then evaluate locally.

Run from the project root with `python -m examples.ror2.train_joint_modal`.
Only training windows are sent; the frozen codec, source video and held-out
episodes stay local. The model starts from scratch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import modal


app = modal.App("vidyagym-ror2-joint-30m", include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch==2.8.0",
        "transformers==5.17.0",
        "gymnasium>=1.0",
        "numpy>=1.26",
        "pydantic>=2.8",
        "pyyaml>=6",
        "typer>=0.12",
        "rich>=13",
        "safetensors>=0.5",
        "einops>=0.8",
        "pillow>=10",
    )
    .add_local_python_source("vidyagym")
)


def pack_training_split(windows):
    """Keep each episode once and preserve the validated list of window starts."""
    import torch
    from safetensors.torch import save

    keys = (
        "z",
        "disc",
        "cont",
        "dt",
        "valid",
        "eligible",
        "present",
        "view_known",
        "reward",
        "reward_known",
        "terminated",
        "end_known",
    )
    tensors = {}
    for episode, data in windows.episodes.items():
        if "state" in data or "entities" in data:
            raise ValueError("This runner only supports RGB windows")
        for key in keys:
            tensors[f"{episode}/{key}"] = data[key].contiguous()
    if any(not windows[i]["valid"].all() for i in range(len(windows))):
        raise ValueError("This runner expects full, unpadded G2 windows")
    tensors["rows"] = torch.tensor(windows.rows, dtype=torch.long)
    return save(tensors)


@app.function(
    image=image,
    gpu="L4",
    timeout=600,
    max_containers=1,
    retries=0,
    serialized=True,
    scaledown_window=2,
)
def fit(payload, config, settings):
    import time

    import torch
    from safetensors.torch import load, save

    from vidyagym.train.wm import JointConfig, JointWorldModel, WorldModelTrainer

    data = load(payload)
    rows = data.pop("rows").tolist()
    episodes = {}
    for name, tensor in data.items():
        index, column = name.split("/")
        episodes.setdefault(int(index), {})[column] = tensor

    class Windows:
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            episode, start = rows[i]
            end = start + settings["seq_len"]
            return {
                k: v[start : end + int(k in ("z", "present", "view_known"))]
                for k, v in episodes[episode].items()
            }

    torch.manual_seed(settings["seed"])
    torch.set_float32_matmul_precision("high")
    model = JointWorldModel(JointConfig(**config))
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count < 30_000_000 or model.codec is not None or model.config.state_dim:
        raise ValueError(
            "Expected a 30M+ RGB-only model without embedded codec weights"
        )
    gpu = torch.cuda.get_device_name()
    print(
        f"{gpu}: {count:,} trainable parameters, {len(rows)} train windows", flush=True
    )
    trainer = WorldModelTrainer(model, device="cuda", lr=settings["lr"])
    started = time.monotonic()
    history = trainer.fit(
        Windows(),
        steps=settings["steps"],
        batch_size=settings["batch_size"],
        max_seconds=settings["max_seconds"],
    )
    elapsed = time.monotonic() - started
    print(
        f"Completed {len(history)} updates in {elapsed:.1f}s: {history[-1]}", flush=True
    )
    return save(model.cpu().state_dict()), {
        "device": gpu,
        "trainable_parameters": count,
        "fit_seconds": elapsed,
        "steps": len(history),
        "training": history,
    }


def main():
    import torch
    from safetensors.torch import load
    from torch.utils.data import default_collate

    from vidyagym.data import VidyaDataset
    from vidyagym.train.wm import (
        ImageCodec,
        JointConfig,
        JointWorldModel,
        precompute_latents,
    )
    from vidyagym.train.wm.joint import JOINT_RGB_PRESETS
    from vidyagym.train.wm.pipeline import evaluate_joint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--codec-checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a fresh directory")
    torch.set_num_threads(4)
    ds = VidyaDataset(args.data)
    codec = ImageCodec.from_checkpoint(args.codec_checkpoint, (96, 192))
    model = JointWorldModel.from_dataset(
        ds, codec, rollout_steps=4, **JOINT_RGB_PRESETS["30m"]
    )
    cache = precompute_latents(ds, codec, args.cache, device="cpu", include_reset=True)
    train, val = model.windows(ds, cache=cache, length=16)
    c = model.config
    if c.n_agents != 1 or c.view_owners != [0] or c.state_dim or c.entity_dim:
        raise ValueError("Expected the single-view RGB-only RoR2 split")
    c.split_digest, c.clock_source = train.split_digest, train.clock_source
    config = {
        key: getattr(c, key)
        for key in (
            "agent_ids",
            "disc_heads",
            "disc_names",
            "cont_names",
            "view_owners",
            "frame_hw",
            "video_fps",
            "rollout_steps",
            "dim",
            "heads",
            "layers",
            "hubs",
            "context",
            "outcome_mode",
            "communication",
        )
    }
    settings = dict(
        steps=869, batch_size=4, lr=3e-4, seed=11, seq_len=16, max_seconds=480
    )
    payload = pack_training_split(train)
    print(
        f"Training split only: {len(payload):,} bytes, {len(train.episodes)} episodes",
        flush=True,
    )
    with modal.enable_output(), app.run():
        weights, report = fit.remote(payload, config, settings)
    # Preserve the returned tensors before decoding any media.
    args.out.mkdir(parents=True, exist_ok=False)
    raw = args.out / "dynamics.safetensors"
    raw.write_bytes(weights)
    dynamics = JointWorldModel(JointConfig(**config))
    dynamics.load_state_dict(load(weights), strict=True)
    dynamics.config = c
    dynamics.codec = codec
    dynamics.eval().save_pretrained(args.out / "checkpoint")
    first = {}
    for i, (episode, _) in enumerate(val.rows):
        first.setdefault(episode, i)
    indices = list(first.values())
    validation, _ = evaluate_joint(dynamics, default_collate([val[i] for i in indices]))
    report = {
        **settings,
        **report,
        "requested_steps": settings["steps"],
        "architecture": "joint",
        "config": config,
        "state_dim": 0,
        "codec": codec.variant,
        "split_digest": train.split_digest,
        "train_windows": len(train),
        "val_windows": len(val),
        "train_terminals": train.terminals,
        "val_terminals": val.terminals,
        "eval_windows": [val.rows[i] for i in indices],
        "validation": validation,
    }
    (args.out / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Local validation:", validation)


if __name__ == "__main__":
    main()
