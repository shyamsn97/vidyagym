"""Report actual control errors; a stream of mostly released keys is not a score."""

import numpy as np


def score(spec, target, prediction):
    held, degrees = target
    buttons, look = prediction
    if buttons.shape != held.shape or look.shape != degrees.shape or not np.isfinite(look).all():
        raise ValueError("Invalid prediction")
    exact = (held == buttons).all(1)
    changed = (held[1:] != held[:-1]).any(1)
    stats = {}
    for name, y, p in zip(spec.buttons, held.T, buttons.T, strict=True):
        tp = int(((y == 1) & (p == 1)).sum())
        n, positives = int(y.sum()), int(p.sum())
        stats[name] = dict(
            support=n,
            fp=positives - tp,
            fn=n - tp,
            precision=tp / positives if positives else None,
            recall=tp / n if n else None,
            f1=2 * tp / (n + positives) if n else None,
        )
    error = np.abs(degrees - look)
    return dict(
        rows=len(held),
        exact=int(exact.sum()),
        changes=int(changed.sum()),
        change_hits=int(exact[1:][changed].sum()),
        buttons=stats,
        mae=error.mean(0).tolist(),
        p95=np.percentile(error, 95, axis=0).tolist(),
    )


def passes(m, tiny=False):
    if tiny:
        return m["exact"] == m["rows"] and max(m["mae"]) < 0.25
    return (
        m["exact"] >= 0.98 * m["rows"]
        and m["changes"] > 0
        and m["change_hits"] >= 0.95 * m["changes"]
        and all(b["support"] or b["fp"] == 0 for b in m["buttons"].values())
        and max(m["mae"]) <= 0.25
        and max(m["p95"]) <= 0.75
    )


def baselines(spec, held, degrees):
    y = (held, degrees)
    zero = tuple(np.zeros_like(a) for a in y)
    prev = tuple(np.concatenate([z[:1], a[:-1]]) for z, a in zip(zero, y))
    return dict(neutral=score(spec, y, zero), repeat=score(spec, y, prev))


def summary(m):
    return {k: v for k, v in m.items() if k != "buttons"}
