"""Memorization diagnostic, not a general-purpose fine-tuning recipe.

Run on CUDA: python overfit_waypoint.py --data /path/to/dataset_g2 --out /path/to/new/run
Only the prefix is observed. Fit the exact four-step rollout at one fixed noise
seed. Compare with fresh noise and another episode after selecting by train error.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vidyagym.cli.wm import _write_mp4, _write_png, resolve_wm_config
from vidyagym.data import VidyaDataset
from vidyagym.data.windows import chunk_frame_offset, slice_chunk_window
from vidyagym.train.wm import WaypointWorldModel, evaluate_waypoint_rollout
from vidyagym.train.wm.trainer import _psnr_uint8, _sample_rollout_noise_trace


def fit_step(model, prefix, targets, disc, cont, dt, trace, tail_target):
    """Backprop through all Euler steps, but truncate at each generated KV commit."""
    ctx = prefix.shape[1]
    mem = model.init_memory(
        prefix,
        is_latent=True,
        prefix_disc=disc[:, :ctx],
        prefix_cont=cont[:, :ctx],
        prefix_dt=dt[:, :ctx],
    )
    kv = mem.pred_mem["kvs"]
    ctrl = model.action_adapter.build_ctrl_vec(disc, cont)
    total = prefix.new_zeros(())
    count = len(trace) + int(tail_target is not None)
    for j, noise in enumerate(trace):
        i = ctx + j
        # Only DiT LoRA is trainable. Frozen game/time residuals are exactly zero.
        cond = dict(
            ctrl_vec=ctrl[:, i : i + 1],
            ctrl_residual=None,
            state_residuals=None,
            past_kvs=kv,
            t_offset=i,
        )
        pred = model._sample_chunk(
            b=1,
            device=prefix.device,
            sigmas=model.config.scheduler_sigmas,
            grad_from=0,
            noise=noise,
            **cond,
        )
        loss = F.mse_loss(pred, targets[:, j : j + 1]) / count
        loss.backward()
        total += loss.detach()
        if j + 1 < count:
            with torch.no_grad():
                _, _, kv = model._denoise_step(
                    pred.detach(), pred.new_zeros(1, 1), commit_kv=True, **cond
                )
    rollout_mse = total.item() * count / len(trace)
    tail_mse = None
    if tail_target is not None:
        tail = model.sample_decode_tail(
            {"kvs": kv, "t_offset": ctx + len(trace)}, batch_size=1, grad_from=0
        )
        loss = F.mse_loss(tail, tail_target)
        (loss / count).backward()
        tail_mse = loss.item()
    return rollout_mse, tail_mse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start", type=int, default=6)
    parser.add_argument("--ctx", type=int, default=4)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument(
        "--select-by-codec",
        action="store_true",
        help="Select by similarity to the decoded target latent, not to raw pixels.",
    )
    args = parser.parse_args()
    if (
        min(args.ctx, args.chunks, args.steps, args.rank, args.seconds) < 1
        or args.lr <= 0
        or args.start < 0
    ):
        parser.error("Expected positive sizes, lr and budget, and a nonnegative start.")
    torch.manual_seed(args.seed)
    ds = VidyaDataset(args.data)
    idx = ds.episode_index_by_id(args.episode)
    if ds.episodes[idx]["split"] != "train":
        parser.error("Only fit a training episode")
    val = next(i for i, m in enumerate(ds.episodes) if m.get("split") == "val")
    cfg = resolve_wm_config(ds, no_state=True, reward_head="none", lora_r=args.rank)
    cfg.predict_decode_tail = True
    cfg.lora_targets = [*cfg.lora_targets, "fc2"]
    model = WaypointWorldModel(cfg, load_base=True, load_codec=True).cuda().eval()
    model.dit.bfloat16()
    params = []
    for name, p in model.named_parameters():
        p.requires_grad_(".lora_" in name)
        if p.requires_grad:
            # Keep small Adam updates out of bfloat16 rounding.
            p.data = p.data.float()
            params.append(p)

    ep = ds.read_episode(idx, load_video=True)
    n = args.ctx + args.chunks
    ct = cfg.temporal_chunk
    w = slice_chunk_window(
        ep,
        start_chunk=args.start,
        n_chunks=n,
        temporal_chunk=ct,
        state_dim=0,
        default_fps=cfg.video_fps,
    )
    if not w.valid.all():
        raise ValueError("Invalid transition in training window")
    disc, cont, dt = [
        torch.from_numpy(x).unsqueeze(0).cuda()
        for x in (w.disc[:, 0], w.cont[:, 0], w.dt_chunk)
    ]
    start = chunk_frame_offset(ep) + args.start * ct
    pixels = (
        torch.from_numpy(ep.pixels[start : start + n * ct, 0])
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )
    pixels = F.interpolate(
        pixels, size=tuple(cfg.frame_hw), mode="bilinear", align_corners=False
    )[None].cuda()
    # Encode the observed prefix separately; never use future frames for prefill.
    prefix = model.codec.encode(pixels[:, : args.ctx * ct])
    encoded, tail_target = model.codec.encode_with_tail(pixels)
    tokens = encoded[:, args.ctx :]
    targets = model._tokens_to_grid(tokens).float()
    assert targets.shape[1] == args.chunks and prefix.shape[1] == args.ctx
    trace = _sample_rollout_noise_trace(
        model,
        n_chunks=args.chunks,
        n_steps=len(cfg.scheduler_sigmas) - 1,
        device="cuda",
        seed=args.seed,
    )
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    def evaluate(net, episode, seed):
        result = evaluate_waypoint_rollout(
            net,
            ds,
            ep_idx=episode,
            ctx_chunks=args.ctx,
            rollout_chunks=args.chunks,
            start_chunk=args.start,
            state_source="none",
            seed=seed,
            device="cuda",
        )
        if (
            result["start_chunk"] != args.start
            or result["gen_frames"] != ct * args.chunks
        ):
            raise ValueError("Evaluation window differs from requested clip")
        return result

    def measures(res):
        return {key: res[key] for key in ("psnr_db", "psnr_by_chunk", "l1")}

    before = evaluate(model, idx, args.seed)
    gt = before["gt_u8"]
    full = torch.cat([prefix, tokens], dim=1)
    decoded = model.codec.decode(full, tail=tail_target)[0, args.ctx * ct :]
    reconstruction = (decoded.permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()
    legacy = model.codec.decode(full)[0, args.ctx * ct :]
    legacy = (legacy.permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()

    def codec_score(res):
        return _psnr_uint8(res["pred_u8"], reconstruction)

    last = (
        (pixels[0, args.ctx * ct - 1].permute(1, 2, 0) * 255)
        .round()
        .byte()
        .cpu()
        .numpy()
    )
    summary = dict(
        settings=vars(args),
        target_obs=[start + args.ctx * ct, start + n * ct - 1],
        val_episode=ds.episodes[val]["episode_idx"],
        params=sum(p.numel() for p in params),
        before=measures(before),
        codec_db=_psnr_uint8(reconstruction, gt),
        codec_last_chunk_db=_psnr_uint8(reconstruction[-ct:], gt[-ct:]),
        duplicate_codec_db=_psnr_uint8(legacy, gt),
        duplicate_codec_last_chunk_db=_psnr_uint8(legacy[-ct:], gt[-ct:]),
        before_vs_codec_db=codec_score(before),
        repeat_last_db=_psnr_uint8(np.broadcast_to(last, gt.shape), gt),
        fresh_before=measures(evaluate(model, idx, args.seed + 1)),
        val_before=measures(evaluate(model, val, args.seed)),
    )
    print(json.dumps(summary, default=str), flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0)
    best = -math.inf
    t0 = time.monotonic()
    with (out / "curve.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            mse, tail_mse = fit_step(model, prefix, targets, disc, cont, dt, trace, tail_target)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            frac = max(step / args.steps, (time.monotonic() - t0) / args.seconds)
            opt.param_groups[0]["lr"] = args.lr * (
                0.05 + 0.95 * math.cos(min(1.0, frac) * math.pi / 2) ** 2
            )
            opt.step()
            row = dict(
                step=step,
                pre_update_mse=mse,
                tail_mse=tail_mse,
                grad_norm=float(norm),
                seconds=time.monotonic() - t0,
            )
            if step in (1, 10, 25, args.steps) or step % 50 == 0 or frac >= 1:
                ev = evaluate(model, idx, args.seed)
                row.update(measures(ev))
                row["vs_codec_db"] = codec_score(ev)
                score = row["vs_codec_db"] if args.select_by_codec else ev["psnr_db"]
                if score > best:
                    best = score
                    summary["best_step"] = step
                    model.save_adapter(out / "adapter")
                print(json.dumps(row), flush=True)
            print(json.dumps(row), file=log, flush=True)
            if frac >= 1:
                break

    # Verify what actually ships, through the standard inference path.
    del opt, params, model
    net = WaypointWorldModel.from_adapter(
        out / "adapter", load_codec=True, device="cuda", dtype=torch.bfloat16
    ).eval()
    assert net.config.predict_decode_tail
    after = evaluate(net, idx, args.seed)
    assert np.array_equal(gt, after["gt_u8"])
    summary.update(
        after=measures(after),
        after_vs_codec_db=codec_score(after),
        after_vs_codec_db_per_frame=[
            _psnr_uint8(pred, ref)
            for pred, ref in zip(after["pred_u8"], reconstruction, strict=True)
        ],
        fresh_after=measures(evaluate(net, idx, args.seed + 1)),
        val_after=measures(evaluate(net, val, args.seed)),
        steps=step,
    )
    net.config.predict_decode_tail = False
    duplicate = evaluate(net, idx, args.seed)
    summary["after_duplicate"] = measures(duplicate)
    net.config.predict_decode_tail = True
    (out / "summary.json").write_text(json.dumps(summary, default=str, indent=2))
    print(json.dumps(summary, default=str), flush=True)
    rows = [gt, before["pred_u8"], after["pred_u8"]]
    ids = np.linspace(0, len(gt) - 1, 4).round().astype(int)
    _write_png(
        out / "comparison.png", np.vstack([np.hstack(frames[ids]) for frames in rows])
    )
    _write_png(
        out / "codec_comparison.png",
        np.vstack(
            [np.hstack(frames[ids]) for frames in (gt, reconstruction, *rows[1:])]
        ),
    )
    _write_mp4(
        out / "comparison.mp4", np.concatenate(rows, axis=2), fps=round(cfg.video_fps)
    )


if __name__ == "__main__":
    main()
