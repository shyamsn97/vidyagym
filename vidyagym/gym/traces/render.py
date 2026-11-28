"""Look at saved traces and recordings: summaries, failed steps, per-action stats, and frames.

`vidyagym trace show` and `vidyagym trace render` wrap these, so an agent never writes its own
scripts to read a trace.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import zlib
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from vidyagym.gym.images import png_chunk
from vidyagym.gym.rollout import write_png
from vidyagym.gym.traces.io import ERROR_REASONS, episodes, frames_path, restart_episodes
from vidyagym.gym.timing_stats import percentile_summary


def failed(step: dict[str, Any]) -> bool:
    return bool(step.get("error")) or step.get("reason") in ERROR_REASONS


def summary(lines: list[dict[str, Any]]) -> list[str]:
    """The header in one line, then one line per episode."""

    head = lines[0] if lines and lines[0].get("type") == "header" else {}
    timing = head.get("timing") or {}
    out = [
        f"{head.get('environment')}  code {head.get('code')}  until {timing.get('until')}  "
        f"step_hz {timing.get('step_hz')}  max_steps {head.get('max_steps')}"
    ]
    tables = (head.get("actions") or {}).get("tables") or {}
    for key, values in tables.items():
        out.append(f"  {key} bins: " + " ".join(f"{v:.3g}" for v in values))
    restarts = set(restart_episodes(lines))
    for n, (reset, steps) in enumerate(episodes(lines)):
        ret = sum(float(s.get("reward") or 0.0) for s in steps)
        end = steps[-1] if steps else {}
        state = (
            "terminated" if end.get("terminated") else "truncated" if end.get("truncated") else "open"
        )
        errors = sum(failed(s) for s in steps)
        out.append(
            f"episode {n}: seed {reset.get('seed')}  steps {len(steps)}  return {ret:.4g}  "
            f"{state} {end.get('reason') or ''}".rstrip()
            + (f"  errors {errors}" if errors else "")
            + ("  (bridge reconnected before it)" if n in restarts else "")
        )
    return out


def error_steps(lines: list[dict[str, Any]]) -> list[str]:
    """Each failed step: where, its reason, and the error."""

    out = []
    for n, (_, steps) in enumerate(episodes(lines)):
        for i, step in enumerate(steps):
            if failed(step):
                out.append(
                    f"episode {n} step {i + 1} t={step.get('t')}: {step.get('reason')}: "
                    f"{step.get('error')}"
                )
    return out


def step_line(lines: list[dict[str, Any]], episode: int, step: int) -> dict[str, Any]:
    """Episode `episode`'s step `step` (1-based; 0 is its reset line)."""

    found = list(episodes(lines))
    if not 0 <= episode < len(found):
        raise IndexError(f"the trace has {len(found)} episodes")
    reset, steps = found[episode]
    if not 0 <= step <= len(steps):
        raise IndexError(f"episode {episode} has {len(steps)} steps")
    return reset if step == 0 else steps[step - 1]


def lookup(line: dict[str, Any], key: str) -> Any:
    """`line`'s value at a dotted path such as `action.kind` or `observation.state.hp`."""

    value: Any = line
    for part in key.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        elif isinstance(value, list) and part.lstrip("-").isdigit():
            index = int(part)
            value = value[index] if -len(value) <= index < len(value) else None
        else:
            return None
    return value


STAT_TIMINGS = ("step_duration", "time_step_duration", "obs_age")
"""Step timings `stats` reports as p50/p99 milliseconds."""


def _ms(steps: list[dict[str, Any]], key: str) -> str:
    values = [
        v for s in steps if isinstance(v := (s.get("timing") or {}).get(key), (int, float))
    ]
    if not values:
        return "-"
    summary = percentile_summary(values)
    return f"{summary['p50'] * 1000:.3g}/{summary['p99'] * 1000:.3g}"


def stats(lines: list[dict[str, Any]], by: str) -> list[str]:
    """Steps grouped by the value at `by`: count, mean and total reward, failures, late steps,
    episode ends, and p50/p99 milliseconds of each of `STAT_TIMINGS`."""

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, steps in episodes(lines):
        for step in steps:
            value = lookup(step, by)
            groups[value if isinstance(value, str) else json.dumps(value)].append(step)
    width = max([len("value"), *(len(k) for k in groups)])
    columns = "  ".join(f"{key + '_ms':>18}" for key in STAT_TIMINGS)
    out = [
        f"{'value':{width}}  steps  mean_reward  total_reward  errors  late  ends  {columns}"
    ]
    for value, steps in sorted(groups.items(), key=lambda item: -len(item[1])):
        rewards = [float(s.get("reward") or 0.0) for s in steps]
        ends = sum(bool(s.get("terminated") or s.get("truncated")) for s in steps)
        late = sum(bool((s.get("timing") or {}).get("late")) for s in steps)
        timings = "  ".join(f"{_ms(steps, key):>18}" for key in STAT_TIMINGS)
        out.append(
            f"{value:{width}}  {len(steps):5d}  {np.mean(rewards):11.4g}  {sum(rewards):12.4g}  "
            f"{sum(failed(s) for s in steps):6d}  {late:4d}  {ends:4d}  {timings}"
        )
    return out


# --------------------------------------------------------------------------- frames


class RenderError(RuntimeError):
    pass


def trace_frames(
    trace: Path, lines: list[dict[str, Any]], episode: int | None = None
) -> list[tuple[str, np.ndarray]]:
    """`(label, frame)` for each recorded line, in order; labels are `EPISODE:STEP`, as
    `trace show --step` takes them."""

    path = frames_path(trace)
    if not path.is_file():
        raise RenderError(
            f"no frames next to {trace} (expected {path.name}); record with "
            "`vidyagym trace record --pixels`, or use a `vidyagym session`/`play` recording"
        )
    stored = np.load(path)
    out = []
    for n, (reset, steps) in enumerate(episodes(lines)):
        if episode is not None and n != episode:
            continue
        for i, line in enumerate([reset, *steps]):
            key = line.get("frame")
            if key is not None and key in stored:
                out.append((f"{n}:{i}", stored[key]))
    if not out:
        raise RenderError("no frames recorded for the selected episodes")
    return out


def _same_size(frames: list[np.ndarray]) -> list[np.ndarray]:
    height = max(f.shape[0] for f in frames)
    width = max(f.shape[1] for f in frames)
    return [
        np.pad(f[..., :3], ((0, height - f.shape[0]), (0, width - f.shape[1]), (0, 0)))
        for f in frames
    ]


def contact_sheet(frames: list[np.ndarray], columns: int | None = None, gap: int = 2) -> np.ndarray:
    """The frames in a grid, row by row, on a gray background."""

    frames = _same_size(frames)
    columns = columns or math.ceil(math.sqrt(len(frames)))
    rows = math.ceil(len(frames) / columns)
    height, width, _ = frames[0].shape
    sheet = np.full(
        (rows * (height + gap) + gap, columns * (width + gap) + gap, 3), 96, dtype=np.uint8
    )
    for n, frame in enumerate(frames):
        y, x = gap + (n // columns) * (height + gap), gap + (n % columns) * (width + gap)
        sheet[y : y + height, x : x + width] = frame
    return sheet


def write_apng(path: Path, frames: list[np.ndarray], fps: float) -> Path:
    """An animated PNG, which browsers and most image viewers play; no extra libraries."""

    frames = _same_size(frames)
    height, width, _ = frames[0].shape

    def pixels(frame: np.ndarray) -> bytes:
        return zlib.compress(b"".join(b"\x00" + row.tobytes() for row in frame))

    delay = max(1, round(1000 / fps))
    out = [
        b"\x89PNG\r\n\x1a\n",
        png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
        png_chunk(b"acTL", struct.pack(">II", len(frames), 0)),
    ]
    seq = 0
    for n, frame in enumerate(frames):
        out.append(
            png_chunk(
                b"fcTL",
                struct.pack(">IIIIIHHBB", seq, width, height, 0, 0, delay, 1000, 0, 0),
            )
        )
        seq += 1
        if n == 0:
            out.append(png_chunk(b"IDAT", pixels(frame)))
        else:
            out.append(png_chunk(b"fdAT", struct.pack(">I", seq) + pixels(frame)))
            seq += 1
    out.append(png_chunk(b"IEND", b""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(out))
    return path


def write_video(path: Path, frames: list[np.ndarray], fps: float) -> Path:
    """An mp4 or gif through ffmpeg."""

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RenderError("mp4 and gif need ffmpeg on PATH; write .apng or .png instead")
    frames = _same_size(frames)
    height, width, _ = frames[0].shape
    if path.suffix == ".gif":
        codec = ["-vf", "split[a][b];[a]palettegen[p];[b][p]paletteuse"]
    else:
        codec = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"]
    path.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        + ["-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-", *codec, str(path)],
        input=b"".join(np.ascontiguousarray(f, np.uint8).tobytes() for f in frames),
        capture_output=True,
    )
    if done.returncode != 0:
        raise RenderError(f"ffmpeg failed: {done.stderr.decode(errors='replace').strip()}")
    return path


def _scaled(frames: Iterable[np.ndarray], scale: int) -> list[np.ndarray]:
    return [np.repeat(np.repeat(f, scale, 0), scale, 1) if scale > 1 else f for f in frames]


def render(
    trace: str | Path,
    out: str | Path,
    *,
    episode: int | None = None,
    every: int = 1,
    limit: int | None = None,
    fps: float | None = None,
    scale: int | None = None,
    columns: int | None = None,
) -> tuple[Path, list[str]]:
    """Write a trace's frames to `out` and return it with each frame's label.

    `.png` is a contact sheet (one image to look at), `.apng` an animation, `.mp4`/`.gif` a
    video through ffmpeg. `every` keeps every Nth frame; `limit` samples that many evenly
    (default 36 for a sheet). `fps` defaults to the trace's step_hz."""

    from vidyagym.gym.traces.io import read_trace

    trace, out = Path(trace), Path(out)
    lines = read_trace(trace)
    labeled = trace_frames(trace, lines, episode)[:: max(1, every)]
    if limit is None and out.suffix == ".png":
        limit = 36
    if limit is not None and len(labeled) > limit:
        picks = np.linspace(0, len(labeled) - 1, limit).round().astype(int)
        labeled = [labeled[i] for i in picks]
    labels = [label for label, _ in labeled]
    frames = [frame for _, frame in labeled]
    if scale is None:
        scale = max(1, math.ceil(160 / max(frames[0].shape[1], 1)))
    frames = _scaled(frames, scale)
    head = lines[0] if lines and lines[0].get("type") == "header" else {}
    fps = fps or float((head.get("timing") or {}).get("step_hz") or 10.0)
    if out.suffix == ".png":
        write_png(out, contact_sheet(frames, columns), scale=1)
    elif out.suffix == ".apng":
        write_apng(out, frames, fps)
    elif out.suffix in (".mp4", ".gif"):
        write_video(out, frames, fps)
    else:
        raise RenderError(f"unknown output type {out.suffix!r}: use .png, .apng, .mp4 or .gif")
    return out, labels


def format_trace_show(
    traces: list[Path],
    *,
    errors: bool = False,
    step: str | None = None,
    stats_flag: bool = False,
    by: str = "action",
) -> list[str]:
    """Render `vidyagym trace show` output lines for one or more traces."""
    import json
    from vidyagym.gym.traces.io import read_trace

    loaded = {path: read_trace(path) for path in traces}
    if step is not None:
        if len(loaded) != 1:
            raise ValueError("--step reads one trace")
        episode, _, number = step.partition(":")
        line = step_line(loaded[traces[0]], int(episode), int(number or 0))
        return [json.dumps(line, indent=2, default=str)]
    out: list[str] = []
    for path, lines in loaded.items():
        if len(loaded) > 1:
            out.append(f"{path}:")
        out.extend(summary(lines))
        if errors:
            found = error_steps(lines)
            out.append(f"{len(found)} failed steps" + (":" if found else ""))
            out.extend(f"  {line}" for line in found)
    if stats_flag:
        out.extend(stats([line for lines in loaded.values() for line in lines], by))
    return out


__all__ = [
    "RenderError",
    "contact_sheet",
    "error_steps",
    "failed",
    "format_trace_show",
    "lookup",
    "render",
    "stats",
    "step_line",
    "summary",
    "trace_frames",
    "write_apng",
    "write_video",
]
