"""Fine-tune the actual pretrained TAESD decoder on frozen frame tokens, without MIRA."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from examples.ror2.mira_clips import CODEC, HW, load_clips
from vidyagym.train.wm.codecs import ImageCodec, ImageDecoder


def load_decoder(codec, path, *, build_decoder=ImageDecoder):
    decoder = build_decoder(codec)
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["codec"] != codec.variant or state["grid"] != codec.grid_hw:
        raise ValueError("Decoder requires a matching encoder revision and token grid")
    decoder.load_state_dict(state["weights"])
    return decoder.eval()


def fit_decoder(decoder, clips, *, steps, seconds, batch, lr, device):
    """The trainable module only sees raw [B,T,S,C] tokens, never actions or time IDs."""
    if clips["codec"] != decoder.variant or clips["grid"] != decoder.grid_hw:
        raise ValueError("Decoder and cached token spaces differ")
    tokens = clips["tokens"].flatten(0, 1).to(device)
    pixels = clips["rgb"].flatten(0, 1).permute(0, 3, 1, 2).to(device).float() / 255
    decoder.to(device).train()
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=lr, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=lr / 20
    )
    log = []
    start = time.monotonic()
    for step in range(1, steps + 1):
        idx = torch.randint(len(tokens), (batch,)).to(device)
        optimizer.zero_grad(set_to_none=True)
        pred = decoder(tokens[idx, None])[:, 0]
        loss = F.mse_loss(pred, pixels[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        elapsed = time.monotonic() - start
        stop = step == steps or elapsed >= seconds
        if step == 1 or step % 100 == 0 or stop:
            log.append(dict(step=step, batch_mse=loss.item(), seconds=elapsed))
            print(log[-1], flush=True)
        if stop:
            break
    decoder.cpu().eval()
    return log


def train(args, *, load_codec=ImageCodec.from_checkpoint, build_decoder=ImageDecoder):
    torch.set_num_threads(4)
    torch.manual_seed(28)
    clips = load_clips(args.cache)
    codec = load_codec(args.codec_checkpoint, HW).eval()
    decoder = build_decoder(codec)
    args.out.mkdir(parents=True, exist_ok=False)
    log = fit_decoder(
        decoder,
        clips,
        steps=args.steps,
        seconds=args.seconds,
        batch=args.batch,
        lr=args.lr,
        device=args.device,
    )
    torch.save(
        dict(codec=decoder.variant, grid=decoder.grid_hw, weights=decoder.state_dict()),
        args.out / "decoder.pt",
    )
    info = dict(
        source=clips["source"],
        codec=decoder.variant,
        grid=decoder.grid_hw,
        parameters=sum(p.numel() for p in decoder.parameters()),
        seed=28,
        lr=args.lr,
        steps=args.steps,
        batch=args.batch,
        device=args.device,
        log=log,
    )
    (args.out / "fit.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--codec-checkpoint", type=Path, default=CODEC)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seconds", type=int, default=240)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    if min(args.batch, args.steps, args.seconds, args.lr) <= 0:
        parser.error("Positive batch, steps, seconds and learning rate required")
    train(args)
