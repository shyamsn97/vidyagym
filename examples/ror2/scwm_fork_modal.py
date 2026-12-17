"""One capped Modal overfit of the paired steering fixture. Decode predictions locally."""

import argparse
from pathlib import Path

import modal

from examples.ror2.mira_modal import image

app = modal.App("vidyagym-scwm-steering", include_source=False)
image = image.add_local_file(
    Path(__file__).with_name("scwm_fork.py"), "/root/examples/ror2/scwm_fork.py"
)


@app.function(
    image=image,
    gpu="A100-40GB",
    max_containers=1,
    timeout=600,
    scaledown_window=2,
    serialized=True,
)
def train(payload, stage, weights, predictions):
    import torch
    from safetensors.torch import load
    from examples.ror2.scwm_fork import Budget, fit, refine

    print(torch.cuda.get_device_name(), flush=True)
    if stage == "full":
        yield from fit(load(payload), Budget(), "cuda")
    else:
        yield from refine(
            load(payload), load(weights), load(predictions)["state"], stage, "cuda"
        )


def resume_inputs(parent, stage, digest):
    """Reject stale caches, wrong parents or a failed gate before starting Modal."""
    import hashlib
    import json

    source = json.loads((parent / "source.json").read_text())
    if source["sha256"] != digest:
        raise ValueError("Parent data do not match this steering fixture")
    if stage == "diffusion" and (parent / "base.safetensors").is_file():
        weights = (parent / "base.safetensors").read_bytes()
        predictions = (parent / "base_predictions.safetensors").read_bytes()
    else:
        info = json.loads((parent / "fit.json").read_text())
        if info.get("stage") not in {"diffusion", "rollout-forcing"}:
            raise ValueError("Expected a diffusion-forcing or rollout-forcing parent")
        weights = (parent / "renderer.safetensors").read_bytes()
        predictions = (parent / "predictions.safetensors").read_bytes()
        if stage in {"rollout-forcing", "self-forcing"}:
            gate = json.loads((parent / "metrics.json").read_text())["gate"]
            hashes_ok = (
                gate["weights_sha256"] == hashlib.sha256(weights).hexdigest()
                and gate["predictions_sha256"]
                == hashlib.sha256(predictions).hexdigest()
            )
            if not hashes_ok or (stage == "self-forcing" and not gate["passed"]):
                raise ValueError(
                    "Self-forcing requires a passing evaluation of these weights"
                    if stage == "self-forcing"
                    else "Rollout-forcing requires an evaluated parent matching these weights"
                )
    return weights, predictions


def main():
    import hashlib
    import json
    from examples.ror2.mira_clips import FORK
    from examples.ror2.scwm_fork import fork_batch, pack

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fork", type=Path, default=FORK)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=["full", "diffusion", "rollout-forcing", "self-forcing"],
        default="full",
    )
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    if (args.parent is None) != (args.stage == "full"):
        parser.error("Only diffusion and self-forcing stages require --parent")
    batch, clips = fork_batch(args.fork, args.cache)
    payload = pack(batch)
    digest = hashlib.sha256(payload).hexdigest()
    weights = predictions = None
    if args.parent:
        weights, predictions = resume_inputs(args.parent, args.stage, digest)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "source.json").write_text(
        json.dumps(
            dict(
                codec=clips["codec"],
                grid=clips["grid"],
                sha256=digest,
                parent=str(args.parent) if args.parent else None,
                parent_sha256=hashlib.sha256(weights).hexdigest() if weights else None,
                stage=args.stage,
                fork=str(args.fork),
                cache=str(args.cache),
            ),
            indent=2,
        )
    )
    with modal.enable_output(), app.run():
        for name, blob in train.remote_gen(payload, args.stage, weights, predictions):
            (args.out / name).write_bytes(blob)
            print("Saved", args.out / name, flush=True)


if __name__ == "__main__":
    main()
