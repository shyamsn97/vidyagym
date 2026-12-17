"""One bounded Modal job: training latents, poses, code and optional parent weights."""

import time
from pathlib import Path

import modal

from examples.ror2.train_joint_modal import image as wm_image

app = modal.App("vidyagym-ror2-renderer", include_source=False)
image = wm_image
for name in ("train_pose.py", "train_renderer.py"):
    image = image.add_local_file(
        Path(__file__).with_name(name), f"/root/examples/ror2/{name}"
    )


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=360,
    max_containers=1,
    retries=0,
    scaledown_window=2,
    serialized=True,
)
def fit_gpu(payload, ids, variant, settings, parent=None):
    from types import SimpleNamespace

    import torch
    from safetensors.torch import load, save

    from examples.ror2.train_renderer import train

    # During self-forcing the reference and learned score differ by tiny updates.
    torch.set_float32_matmul_precision("highest" if parent is not None else "high")
    batch = load(payload)
    if parent is not None:
        parent = {**parent, "model": load(parent["model"])}
    weights, info = train(
        batch["z"],
        batch["poses"],
        ids,
        variant,
        SimpleNamespace(device="cuda", **settings),
        parent,
    )
    return save(weights), info


def remote_fit(latents, poses, ids, variant, args, parent=None):
    from safetensors.torch import load, save

    if (
        ids != list(range(12))
        or len(latents) != len(ids)
        or latents.shape[:2] != poses.shape[:2]
    ):
        raise ValueError("Expected only the 12 aligned G2 training episodes")
    settings = dict(
        steps=args.steps,
        batch=args.batch,
        lr=args.lr,
        seed=args.seed,
        seconds=min(240, args.seconds),
    )
    if parent is not None:
        settings.update(
            horizon=args.horizon,
            flow_steps=args.flow_steps,
            score_updates=args.score_updates,
            score_lr=args.score_lr,
        )
        parent = {**parent, "model": save(parent["model"])}
    payload = save({"z": latents.contiguous(), "poses": poses.contiguous()})
    start = time.monotonic()
    with modal.enable_output(), app.run():
        blob, info = fit_gpu.remote(payload, ids, variant, settings, parent)
    info["modal_round_trip_seconds"] = time.monotonic() - start
    print("Modal round trip:", info["modal_round_trip_seconds"], flush=True)
    return load(blob), info
