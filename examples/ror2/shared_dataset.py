"""Train a pixel policy and predictor, optionally frozen VLA heads, on the same RoR2 episode."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import vidyagym as vg
from vidyagym.train import VidyaPolicy
from vidyagym.train.wm import ImageCodec

DATA = Path("examples/ror2/train_drift_1212/dataset_g2/dataset_g2")
TAESD = "614f76814bbe30edbe2e627ace1c2234c81a2c0e"


def fit_heads(ds, out, device):
    from examples.ror2.overfit_vla import SPEC, TASK
    from vidyagym.train.vla.cache import extract
    from vidyagym.train.vla.data import read_clip
    from vidyagym.train.vla.fit import fit
    from vidyagym.train.vla.smolvlm import FrozenSmolVLM

    clip = read_clip(ds, 0, SPEC, env_id="ror2/stage", hz=8, labels="recorded")
    extract(clip, SPEC, FrozenSmolVLM(device, TASK), out / "features", batch=4)
    return fit(
        out / "features",
        out / "heads",
        SPEC,
        start=0,
        stop=len(clip.rgb),
        history=1,
        steps=1500,
        device="cpu",
        center=True,
    )


def probe_heads(source, episode, out, device):
    """Score another recording without updating the encoder, centering or heads."""
    from examples.ror2.overfit_vla import SPEC, TASK
    from vidyagym.train.vla.cache import extract, read_cache
    from vidyagym.train.vla.data import read_clip
    from vidyagym.train.vla.fit import predict, restore
    from vidyagym.train.vla.history import windows
    from vidyagym.train.vla.metrics import baselines, score, summary
    from vidyagym.train.vla.smolvlm import FrozenSmolVLM

    cfg, heads = restore(out / "heads", SPEC, "cpu")
    clip = read_clip(source, episode, SPEC, env_id="ror2/stage", hz=8, labels="recorded")
    if clip.source["seed"] == cfg["manifest"]["source"]["seed"]:
        raise ValueError("Use a different seed for the probe")
    cache = out / f"probe_ep{episode}"
    if not cache.exists():
        extract(clip, SPEC, FrozenSmolVLM(device, TASK), cache, batch=4)
    meta, features, held, degrees = read_cache(cache, SPEC)
    if meta["source"] != clip.identity() or any(
        meta[k] != cfg["manifest"][k] for k in ("encoder", "weights")
    ):
        raise ValueError("Probe cache does not match the recording and encoder")
    target = held.numpy(), degrees.numpy()
    actions = predict(heads, windows(features, cfg["history"]))
    return dict(
        source=clip.identity(),
        adapter=summary(score(SPEC, target, actions)),
        repeat=summary(baselines(SPEC, *target)["repeat"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--episode", type=int, default=9)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--vla-device", help="Also extract frozen SmolVLM features on cpu, mps or cuda")
    parser.add_argument("--probe-episode", type=int, help="Score the VLA on a separate development recording")
    args = parser.parse_args()
    if args.probe_episode is not None and not args.vla_device:
        parser.error("--probe-episode requires --vla-device")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    source = vg.Dataset(args.data, split="train")
    if source.info.get("env_id") != "ror2/stage" or source.info.get("decision_hz") != 8:
        parser.error("Expected RoR2 stage at 8 Hz")
    args.out.mkdir(parents=True, exist_ok=False)
    ds = source.select([args.episode], out=args.out / "dataset")
    ds.validate().raise_for_errors()

    # Historical G2 tags alone are not a review. Imitate recorded actions only
    # for this pipeline smoke test; never upgrade them to expert demonstrations.
    policy = VidyaPolicy.from_dataset(ds, device=args.device)
    bc = policy.fit(ds, labels="recorded", epochs=12, batch_size=32)
    policy.save(args.out / "bc.pt")
    print("Pixel BC:", bc, flush=True)

    codec = ImageCodec.from_pretrained((64, 128), revision=TAESD)
    model = vg.world_model("predictor", ds, codec, dim=64, heads=4, layers=2, context=8)
    history = model.fit(ds, cache=args.out / "latents", device=args.device, length=8, steps=100, batch_size=8)
    model.save_pretrained(args.out / "predictor")
    mse = np.array([step["mse"] for step in history])
    report = dict(
        episode=args.episode,
        episode_id=ds.episodes[0]["episode_id"],
        dataset=ds.summary(),
        labels="recorded",
        bc=bc,
        predictor=dict(updates=len(history), first_10_mse=mse[:10].mean(), last_10_mse=mse[-10:].mean()),
    )
    print(report["predictor"])
    if args.vla_device:
        report["vla_overfit_passed"] = fit_heads(ds, args.out, args.vla_device)
        if args.probe_episode is not None:
            report["probe"] = probe_heads(source, args.probe_episode, args.out, args.vla_device)
            print(report["probe"])
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
