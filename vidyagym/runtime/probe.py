"""Action-to-effect latency: send an action with an immediate visible effect and time until a
frame shows it (the one-step spike measurement of Tan et al. 2018)."""

from __future__ import annotations

import hashlib
import time
from typing import Any

from vidyagym.runtime.clock import now
from vidyagym.schemas import Observed

POLL_S = 0.002
DEFAULT_SETTLE_S = 0.1


def _region(adapter: Any, observed: Observed) -> bytes:
    pixels = observed.observation["pixels"]
    region = getattr(adapter, "probe_region", None)
    if region is not None:
        top, bottom, left, right = region
        pixels = pixels[top:bottom, left:right]
    return hashlib.sha1(pixels.tobytes()).digest()


def probe_latency(adapter: Any, *, timeout: float = 2.0) -> float | None:
    """Seconds from sending `adapter.probe_action` to the first frame where `probe_region`
    changed (the frame's own time when the bridge reports frame ages). None if the plugin
    declares no probe or nothing changed within `timeout`.

    First the do-nothing action is held until the region has not changed for
    `adapter.probe_settle` seconds (default 0.1: set it longer than the probe's effect lasts)."""

    probe = getattr(adapter, "probe_action", None)
    if probe is None:
        return None
    noop = getattr(adapter, "noop_action", None)
    quiet = float(getattr(adapter, "probe_settle", None) or DEFAULT_SETTLE_S)
    if noop is not None:
        adapter.act(noop)
    last, since = _region(adapter, adapter.observe()), now()
    deadline = since + quiet + timeout
    while now() - since < quiet:
        if now() > deadline:
            return None
        time.sleep(POLL_S)
        current = _region(adapter, adapter.observe())
        if current != last:
            last, since = current, now()
    sent = now()
    adapter.act(probe)
    try:
        while now() - sent < timeout:
            observed = adapter.observe()
            if _region(adapter, observed) != last:
                shown = observed.t - (observed.frame_age or 0.0)
                return max(shown - sent, 0.0)
            time.sleep(POLL_S)
        return None
    finally:
        if noop is not None:
            adapter.act(noop)
