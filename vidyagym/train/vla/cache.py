"""Immutable, self-contained input to an offline head fit."""

import json
from hashlib import sha256
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

from .data import digest


def signature(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def extract(clip, spec, encoder, path, batch=8):
    path.mkdir(parents=True, exist_ok=False)
    if any(p.requires_grad or p.grad is not None for p in encoder.model.parameters()):
        raise ValueError("Backbone must be frozen")
    before = encoder.fingerprint()
    start = perf_counter()
    with torch.no_grad():
        x = torch.cat([encoder.encode(clip.rgb[i : i + batch]) for i in range(0, len(clip.rgb), batch)])
    elapsed = perf_counter() - start
    if before != encoder.fingerprint():
        raise ValueError("Backbone changed during extraction")
    if x.shape != (len(clip.rgb), encoder.config["width"]) or not torch.isfinite(x).all():
        raise ValueError("Unexpected encoder output")
    print(f"Encoded {len(x)} frames in {elapsed:.2f}s; mean feature std {x.std(0).mean():.5g}")
    manifest = dict(
        version=1,
        encoder=encoder.config,
        weights=before,
        source=clip.identity(),
        actions=spec.config(),
        features=digest(x.numpy()),
    )
    save_file(
        dict(
            x=x,
            index=torch.arange(len(x)),
            held=torch.from_numpy(clip.held).contiguous(),
            degrees=torch.from_numpy(clip.degrees).contiguous(),
        ),
        path / "features.safetensors",
    )
    record = dict(manifest=manifest, id=signature(manifest), seconds=elapsed)
    (path / "cache.json").write_text(json.dumps(record, indent=2))


def read_cache(path, spec):
    record = json.loads((path / "cache.json").read_text())
    m = record["manifest"]
    if m["version"] != 1 or signature(m) != record["id"] or m["actions"] != spec.config():
        raise ValueError("Incompatible cache metadata or action spec")
    data = load_file(path / "features.safetensors")
    n = m["source"]["frames"]
    x, held, degrees = data["x"], data["held"], data["degrees"]
    if (
        x.shape != (n, m["encoder"]["width"])
        or not torch.equal(data["index"], torch.arange(n))
        or held.shape != (n, len(spec.buttons))
        or degrees.shape != (n, 2)
        or digest(x.numpy()) != m["features"]
        or digest(held.numpy(), degrees.numpy()) != m["source"]["target_sha256"]
    ):
        raise ValueError("Incomplete or mismatched feature cache")
    return m, x, held, degrees
