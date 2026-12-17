"""Bounded MIRA + TAESD overfit runs. Only the requested clip caches and codec are uploaded."""

import argparse
from pathlib import Path

import modal

app = modal.App("vidyagym-ror2-mira", include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "torch==2.8.0",
        "transformers==5.17.0",
        "diffusers==0.39.0",
        "gymnasium>=1",
        "numpy>=1.26",
        "pydantic>=2.8",
        "pyyaml>=6",
        "typer>=0.12",
        "rich>=13",
        "safetensors>=0.5",
        "einops>=0.8",
        "pillow>=10.1",
        "psutil",
    )
    .add_local_python_source("vidyagym")
    .add_local_file(
        "vidyagym/train/wm/backbones/mira/LICENSE",
        "/root/vidyagym/train/wm/backbones/mira/LICENSE",
    )
)
for name in (
    "mira_clips",
    "train_pose",
    "train_renderer",
    "overfit_mira",
    "tune_frame_decoder",
    "evaluate_mira",
):
    image = image.add_local_file(
        Path(__file__).with_name(f"{name}.py"), f"/root/examples/ror2/{name}.py"
    )


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=600,
    max_containers=1,
    scaledown_window=2,
    serialized=True,
)
def run_gpu(caches, config, weights, steps, decoder_steps):
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    import torch

    from examples.ror2 import evaluate_mira, overfit_mira, tune_frame_decoder

    print("GPU:", torch.cuda.get_device_name(), flush=True)
    torch.set_float32_matmul_precision("high")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "config.json").write_bytes(config)
        (root / "model.safetensors").write_bytes(weights)
        for source, data in caches.items():
            cache = root / f"{source}.pt"
            cache.write_bytes(data)
            out = root / source
            base = dict(device="cuda", cache=cache, codec_checkpoint=root)
            print(f"{source}: fine-tuning TAESD decoder", flush=True)
            tune_frame_decoder.train(
                SimpleNamespace(
                    **base,
                    out=out / "decoder",
                    steps=decoder_steps,
                    seconds=45,
                    lr=1e-4,
                    batch=4,
                )
            )
            print(f"{source}: training MIRA from scratch", flush=True)
            overfit_mira.train(
                SimpleNamespace(
                    **base,
                    out=out / "dynamics",
                    steps=steps,
                    seconds=190,
                    action_dropout=0.0 if source == "fork" else None,
                    warm_start=None,
                    batch=2,
                    lr=1e-4,
                    cosine=True,
                )
            )
            # Transfer the live weights before evaluation. Skip the unused EMA copy.
            for name in (
                "decoder/decoder.pt",
                "decoder/fit.json",
                "dynamics/live.pt",
                "dynamics/fit.json",
            ):
                yield f"{source}/{name}", (out / name).read_bytes()
            for mode in ("full", "stream"):
                evaluate_mira.evaluate(
                    SimpleNamespace(
                        **base,
                        run=out / "dynamics",
                        decoder=out / "decoder/decoder.pt",
                        out=out / mode,
                        weights="live",
                        steps=10,
                        full_history=mode == "full",
                        refreshed=False,
                    )
                )
                for artifact in (out / mode).iterdir():
                    yield f"{source}/{mode}/{artifact.name}", artifact.read_bytes()


def main():
    from safetensors import safe_open
    from safetensors.torch import save

    from examples.ror2.mira_clips import CODEC, load_clips

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--codec-checkpoint", type=Path, default=CODEC)
    parser.add_argument("--source", choices=["ep0", "fork", "both"], default="both")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--decoder-steps", type=int, default=1200)
    args = parser.parse_args()
    if min(args.steps, args.decoder_steps) < 1:
        parser.error("Positive step counts required")
    sources = ("ep0", "fork") if args.source == "both" else (args.source,)
    caches = {}
    for source in sources:
        path = args.cache_dir / f"{source}.pt"
        if load_clips(path)["source"] != source:
            raise ValueError(f"Wrong clip source: {path}")
        caches[source] = path.read_bytes()
    config = (args.codec_checkpoint / "config.json").read_bytes()
    with safe_open(args.codec_checkpoint / "model.safetensors", framework="pt") as f:
        weights = save({k: f.get_tensor(k) for k in f.keys() if k.startswith("codec.")})
    args.out.mkdir(parents=True, exist_ok=False)
    with modal.enable_output(), app.run():
        for name, blob in run_gpu.remote_gen(
            caches, config, weights, args.steps, args.decoder_steps
        ):
            path = args.out / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(blob)
            print("Saved", path, flush=True)


if __name__ == "__main__":
    main()
