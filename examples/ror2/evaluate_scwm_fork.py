"""Decode the paired steering rollouts locally. No further Modal calls."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from examples.ror2.evaluate_mira import fork_scores, psnr, save_panels
from examples.ror2.mira_clips import CODEC, HW, PROMPT
from examples.ror2.scwm_fork import FRAMES, fork_batch, make_model, pack
from examples.ror2.tune_frame_decoder import load_decoder
from vidyagym.train.wm import ImageCodec
from vidyagym.train.wm.pose_flow import wrap


def state_scores(pred, truth):
    """Keep seed order: three negative, then three positive. No prompt in either."""
    truth = truth.repeat_interleave(len(pred) // len(truth), dim=0)
    diff = pred - truth
    yaw = wrap(diff[..., 3]).rad2deg().abs()
    endpoint = diff[:, -1, :3].norm(dim=-1)
    return {
        "actual_final_yaw_deg": truth[:, -1, 3].rad2deg().tolist(),
        "predicted_final_yaw_deg": pred[:, -1, 3].rad2deg().tolist(),
        "mean_final_yaw_error_deg": yaw[:, -1].mean().item(),
        "yaw_mae_deg": yaw.mean(1).tolist(),
        "endpoint_error": endpoint.tolist(),
        "correct_direction": (pred[:, -1, 3] * truth[:, -1, 3] > 0).tolist(),
    }


@torch.no_grad()
def ablate_yaw(model, batch, seeds):
    """Forward remains pressed. Only yaw changes; neither branch contains a straight target."""
    prefix = {
        k: batch[k][:1, :PROMPT].repeat_interleave(2 * len(seeds), 0)
        for k in ("state", "present")
    }
    controls = {
        k: batch[k].repeat_interleave(len(seeds), 0) for k in ("disc", "dt", "cont")
    }
    controls["cont"].zero_()
    draws = torch.stack(
        [
            torch.randn(
                FRAMES - PROMPT, 1, 5, generator=torch.Generator().manual_seed(i)
            )
            for i in seeds
        ]
    ).repeat(2, 1, 1, 1)
    path = model.rollout(prefix, controls, {"state": draws}, steps=10)["state"]
    a, b = path.chunk(2)
    torch.testing.assert_close(a, b)
    return a[:, -1, 0, 3].rad2deg().tolist()


def video_scores(pred, game):
    neg, pos = pred.chunk(2)
    turns = fork_scores(neg, pos, game)
    correct = [d for row in turns.values() for d in row["correct_db"]]
    swapped = [d for row in turns.values() for d in row["swapped_db"]]
    return {
        "matches": sum(i > j for i, j in zip(correct, swapped, strict=True)),
        "mean_psnr_db": sum(correct) / len(correct),
        "mean_margin_db": (sum(correct) - sum(swapped)) / len(correct),
        "turns": turns,
    }


def edge_strength(frames):
    """Mean absolute spatial gradient per frame on the 192x96 central play area."""
    gray = frames[:, PROMPT:, :, 10:82, 19:173].mean(2)
    return 0.5 * sum(gray.diff(dim=d).abs().mean((-1, -2)) for d in (-1, -2))


def branch_detail(pred, game):
    observed = edge_strength(game)
    generated = edge_strength(pred).unflatten(0, (2, 3)).mean(1)

    def ratio(x, y):
        return x.mean(-1) / y.mean(-1).clamp_min(1e-8)

    return dict(
        edge_ratio=ratio(generated, observed).tolist(),
        edge_ratio_per_second=ratio(
            generated.reshape(2, 4, 8), observed.reshape(2, 4, 8)
        ).tolist(),
    )


def quality_gate(oracle, *, min_db=30.0, min_edge=0.70, max_edge=1.30):
    """Check renderer memorization independently of the state predictor."""
    means = [
        sum(row["correct_db"]) / len(row["correct_db"])
        for row in oracle["turns"].values()
    ]
    passed = (
        oracle["matches"] == 6
        and min(means) >= min_db
        and all(min_edge <= x <= max_edge for x in oracle["edge_ratio"])
    )
    return dict(
        passed=passed,
        psnr_by_turn=means,
        min_db=min_db,
        min_edge=min_edge,
        max_edge=max_edge,
    )


def evaluation_pairs(run, source):
    """Return matching (label, predictions) pairs; never compare different samplers."""
    stage = source.get("stage", "full")
    if stage == "full":
        return {
            "euler10": (
                ("Before SF", run / "base_predictions.safetensors"),
                ("After SF", run / "sf_predictions.safetensors"),
            )
        }
    parent = Path(source["parent"])
    parent_name = "base" if (parent / "base.safetensors").exists() else "renderer"
    if (
        hashlib.sha256((parent / f"{parent_name}.safetensors").read_bytes()).hexdigest()
        != source["parent_sha256"]
    ):
        raise ValueError("Parent weights changed since training")
    old = parent / (
        "base_predictions.safetensors"
        if parent_name == "base"
        else "predictions.safetensors"
    )
    label = {"diffusion": "DF", "rollout-forcing": "RF", "self-forcing": "SF"}[stage]
    pairs = {
        "euler10": (
            (f"Before {label}", old),
            (f"After {label}", run / "predictions.safetensors"),
        )
    }
    if stage == "self-forcing":
        pairs["stochastic4"] = (
            ("Before SF", run / "parent_stochastic.safetensors"),
            ("After SF", run / "stochastic.safetensors"),
        )
    return pairs


@torch.no_grad()
def evaluate(run, decoder, codec_checkpoint=CODEC, device="cpu"):
    source = json.loads((run / "source.json").read_text())
    batch, clips = fork_batch(Path(source["fork"]), Path(source["cache"]))
    if hashlib.sha256(pack(batch)).hexdigest() != source["sha256"]:
        raise ValueError("The local recording or cached targets changed since training")
    codec = ImageCodec.from_checkpoint(codec_checkpoint, HW)
    if codec.variant != clips["codec"] or codec.variant != source["codec"]:
        raise ValueError("Incompatible encoder checkpoint")
    tuned = load_decoder(codec, decoder).to(device)

    def decode(tokens):
        return tuned(tokens.to(device)).cpu()

    game = clips["rgb"].permute(0, 1, 4, 2, 3).float() / 255
    reference = decode(clips["tokens"])
    report = {
        "seeds": [0, 1, 2],
        "prompt_frames": PROMPT,
        "decoder": str(decoder),
        "decode_device": device,
        "last_frame_db": psnr(game[:, PROMPT - 1 : PROMPT].expand_as(game), game),
        "codec_db": psnr(reference, game),
    }
    full = source.get("stage", "full") == "full"
    if full:
        dynamics_only = make_model(video=False).eval()
        dynamics_only.dynamics.load_state_dict(load_file(run / "dynamics.safetensors"))
        report["yaw_off_final_deg"] = ablate_yaw(dynamics_only, batch, report["seeds"])
    for sampler, pair in evaluation_pairs(run, source).items():
        out = run if sampler == "euler10" else run / sampler
        result = compare_pair(out, pair, game, reference, decode, batch, full=full)
        if full:
            report.update(result)
        else:
            report[sampler] = result
    if source.get("stage") in {"diffusion", "rollout-forcing"}:
        gate = quality_gate(report["euler10"]["after"]["oracle"])
        for key, name in (("weights", "renderer"), ("predictions", "predictions")):
            with (run / f"{name}.safetensors").open("rb") as stream:
                gate[f"{key}_sha256"] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
        report["gate"] = gate
        print("Renderer quality gate:", gate, flush=True)
    (run / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def compare_pair(run, pair, game, reference, decode, batch, *, full):
    report = {}
    outputs = {}
    before, after = ("base", "sf") if full else ("before", "after")
    labels = {}
    for stage, (label, filename) in zip((before, after), pair, strict=True):
        labels[stage] = label
        raw = load_file(filename)
        if not all(x.isfinite().all() for x in raw.values()):
            raise FloatingPointError(f"Non-finite {stage} predictions")
        if stage == before:
            states = raw["state"]
            report["state"] = state_scores(states, batch["state"][:, PROMPT:, 0])
        else:
            torch.testing.assert_close(raw["state"], states, rtol=0, atol=0)
        report[stage] = {}
        for path in ("generated", "oracle"):
            z = raw[path]
            if z.shape[:2] != (6, FRAMES - PROMPT):
                raise ValueError("Expected six aligned full-length rollouts")
            prefix = reference[:1, :PROMPT].expand(len(z), -1, -1, -1, -1)
            pred = torch.cat([prefix, decode(z)], 1)
            scores = video_scores(pred, game)
            scores.update(branch_detail(pred, game))
            report[stage][path] = scores
            outputs[stage, path] = pred
            print(
                stage,
                path,
                scores["matches"],
                "/ 6, PSNR",
                scores["mean_psnr_db"],
                "margin",
                scores["mean_margin_db"],
                flush=True,
            )
    for stage, label in labels.items():
        for seed in range(3):
            panels = []
            for i, angle in enumerate(("-72", "+72")):
                panels += [
                    (f"Game / {angle} degrees", game[i]),
                    (
                        f"{label} / {angle} degrees",
                        outputs[stage, "generated"][i * 3 + seed],
                    ),
                ]
            save_panels(run, panels, f"{stage}_seed{seed}")
    for i, name in enumerate(("negative", "positive")):
        if not full:
            save_panels(
                run,
                [
                    ("Game recording", game[i]),
                    ("Codec reconstruction", reference[i]),
                    (f"{labels[before]} / real pose", outputs[before, "oracle"][3 * i]),
                    (f"{labels[after]} / real pose", outputs[after, "oracle"][3 * i]),
                ],
                f"{name}_renderer",
            )
        save_panels(
            run,
            [
                ("Game recording", game[i]),
                (
                    f"{labels[before]} / predicted pose",
                    outputs[before, "generated"][3 * i],
                ),
                (
                    f"{labels[after]} / predicted pose",
                    outputs[after, "generated"][3 * i],
                ),
                (f"{labels[after]} / real pose", outputs[after, "oracle"][3 * i]),
            ],
            name,
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--codec-checkpoint", type=Path, default=CODEC)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.run, args.decoder, args.codec_checkpoint, args.device)
