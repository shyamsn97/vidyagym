"""Behavior cloning from cached feature vectors, independent of the visual model."""

import json
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .cache import read_cache, signature
from .heads import ActionHeads
from .history import windows
from .metrics import baselines, passes, score, summary


def train(heads, x, target, spec, steps, *, tiny=False, lr=1e-3):
    device = x.device
    held, degrees = (torch.as_tensor(v, device=device) for v in target)
    look = degrees / heads.scales
    opt = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=0)
    params = {id(p) for group in opt.param_groups for p in group["params"]}
    if params != {id(p) for head in (heads.buttons, heads.look) for p in head.parameters()}:
        raise RuntimeError("Unexpected parameters in optimizer")
    log = []
    start = perf_counter()
    step = 0
    while step < steps:
        for idx in torch.randperm(len(x), device=device).split(32):
            heads.train()
            logits, angles = heads(x[idx])
            bce = F.binary_cross_entropy_with_logits(logits, held[idx])
            reg = F.smooth_l1_loss(angles, look[idx], beta=0.1)
            opt.zero_grad(set_to_none=True)
            (bce + reg).backward()
            if not step:
                for head in (heads.buttons, heads.look):
                    if not any(p.grad is not None and p.grad.count_nonzero() for p in head.parameters()):
                        raise RuntimeError("Disconnected head")
            torch.nn.utils.clip_grad_norm_(heads.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            if step % 50 and step < steps:
                continue
            heads.eval()
            prediction = predict(heads, x)
            metrics = score(spec, target, prediction)
            log.append(dict(step=step, bce=bce.item(), look_loss=reg.item(), **summary(metrics)))
            if passes(metrics, tiny) or step == steps:
                return metrics, prediction, log, perf_counter() - start


def predict(heads, x):
    return tuple(v.cpu().numpy() for v in heads.predict(x))


def write_predictions(file, indices, spec, target, prediction):
    def row(buttons, angles):
        return dict(held=[k for k, b in zip(spec.buttons, buttons) if b], degrees=angles.tolist())

    with file.open("w") as f:
        for i, t in enumerate(indices):
            f.write(
                json.dumps(
                    dict(
                        t=int(t),
                        teacher=row(target[0][i], target[1][i]),
                        predicted=row(prediction[0][i], prediction[1][i]),
                    )
                )
                + "\n"
            )


def fit(cache, run, spec, *, start, stop, history, steps, device, tiny=False, lr=1e-3, seed=42, center=False):
    m, features, held, degrees = read_cache(cache, spec)
    if not (0 <= start < stop <= len(features) and history > 0 and steps > 0 and lr > 0):
        raise ValueError("Invalid fit interval or training budget")
    torch.manual_seed(seed)
    indices = np.arange(start, stop)
    x = windows(features[start:stop], history)
    if tiny:
        # Eight different chords, not eight adjacent frames holding the same keys.
        _, first = np.unique(held[start:stop].numpy(), axis=0, return_index=True)
        if len(first) < 8:
            raise ValueError("Need eight distinct button combinations")
        select = np.sort(first)[:8]
        indices, x = indices[select], x[select]
    x = x.to(device)
    target = held[indices].numpy(), degrees[indices].numpy()
    heads = ActionHeads(features.shape[1], history, spec).to(device)
    if center:
        # Remove the shared prompt/background component before per-example LayerNorm.
        heads.center.copy_(x[:, -1].mean(0))
    metrics, prediction, log, seconds = train(heads, x, target, spec, steps, tiny=tiny, lr=lr)
    shuffled = score(spec, target, predict(heads, x[torch.randperm(len(x))]))
    constant = score(spec, target, predict(heads, x[:1, :1].expand_as(x)))
    passed = passes(metrics, tiny) and not passes(shuffled, tiny) and not passes(constant, tiny)
    config = dict(
        version=1,
        manifest=m,
        start=start,
        stop=stop,
        history=history,
        seed=seed,
        tiny=tiny,
        lr=lr,
        budget=steps,
        threshold=0.0,
        center=center,
    )
    report = dict(
        passed=passed,
        fit=metrics,
        shuffled=summary(shuffled),
        constant=summary(constant),
        baselines=baselines(spec, *target),
        seconds=seconds,
        steps=log[-1]["step"],
        trainable=sum(p.numel() for p in heads.parameters()),
        log=log,
    )
    run.mkdir(parents=True, exist_ok=False)
    save_file(heads.state_dict(), run / "adapter.safetensors", metadata={"config": signature(config)})
    (run / "config.json").write_text(json.dumps(config, indent=2))
    (run / "metrics.json").write_text(json.dumps(report, indent=2))
    write_predictions(run / "predictions.jsonl", indices, spec, target, prediction)
    print(f"{run.name}: passed={passed} {log[-1]} in {seconds:.2f}s", flush=True)
    return passed


def restore(run, spec, device):
    config = json.loads((run / "config.json").read_text())
    m = config["manifest"]
    file = run / "adapter.safetensors"
    with safe_open(file, framework="pt") as f:
        if (
            config["version"] != 1
            or m["actions"] != spec.config()
            or f.metadata()["config"] != signature(config)
        ):
            raise ValueError("Incompatible adapter configuration")
    heads = ActionHeads(m["encoder"]["width"], config["history"], spec)
    heads.load_state_dict(load_file(file))
    return config, heads.eval().to(device)
