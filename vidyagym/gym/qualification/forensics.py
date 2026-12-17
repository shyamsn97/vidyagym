"""Deterministic teacher video recording, contact-sheet rendering, and replay forensics.

Completely game-agnostic: works with any multi-agent-by-default `VidyaEnv` (`N = 1, 2, 10, ...`)
to produce:
  - `teacher.mp4` (decision RGB during development, X11 where available for verification)
  - `teacher_contact_sheet.png` (6 evenly spaced keyframes in a 3x2 grid)
  - `teacher_forensics.json` (action histograms, aim smoothness/oscillation stats, native events)
  - `reference_contact_sheet.png` (optional 3x2 grid from a user-supplied video path or URL)
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, deque
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from vidyagym.gym.codec import to_wire
from vidyagym.gym.qualification.timing import _extract_sim_t, step_costs_ms, summarize_costs
from vidyagym.gym.rollout import Episode, reward_terms, write_png
from vidyagym.gym.traces.format import first_pixels, frame_hash
from vidyagym.integrity import sha256_file


def _find_titled_window_geom() -> tuple[str, str, str]:
    """Return `(DISPLAY, WxH, X,Y)` for the largest titled non-WM window on X11,
    clamped strictly inside the root display bounds so ffmpeg `x11grab` never fails."""
    disp = os.environ.get("DISPLAY", ":99")
    env = {**os.environ, "DISPLAY": disp}
    root_w, root_h = 1920, 1080
    try:
        root_info = subprocess.check_output(
            ["xwininfo", "-root"],
            env=env,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        mw = re.search(r"Width:\s*(\d+)", root_info)
        mh = re.search(r"Height:\s*(\d+)", root_info)
        if mw and mh:
            root_w, root_h = int(mw.group(1)), int(mh.group(1))
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["xwininfo", "-root", "-tree"],
            env=env,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        best: tuple[int, str, str] | None = None
        for line in out.splitlines():
            low = line.lower()
            if "(has no name)" in low or "fluxbox" in low or "steamwebhelper" in low:
                continue
            m = re.search(
                r"(\d+)x(\d+)\+(-?\d+)\+(-?\d+)\s+\+(-?\d+)\+(-?\d+)",
                line,
            )
            if not m:
                continue
            w, h = int(m.group(1)), int(m.group(2))
            ax, ay = int(m.group(5)), int(m.group(6))
            x = max(0, min(ax, max(0, root_w - 2)))
            y = max(0, min(ay, max(0, root_h - 2)))
            # Clip capture rect to root bounds (handling e.g. 1440x1080+0+29 on 1920x1080).
            cw = min(w - max(0, -ax), root_w - x)
            ch = min(h - max(0, -ay), root_h - y)
            cw -= cw % 2
            ch -= ch % 2
            if 320 <= cw <= root_w and 180 <= ch <= root_h:
                if best is None or cw * ch > best[0]:
                    best = (cw * ch, f"{cw}x{ch}", f"{x},{y}")
        if best is not None:
            return disp, best[1], best[2]
    except Exception:
        pass
    rw = root_w - (root_w % 2)
    rh = root_h - (root_h % 2)
    return disp, f"{rw}x{rh}", "0,0"


def _compose_grid_frame(frames: list[np.ndarray], *, cols: int = 3, pad: int = 4) -> np.ndarray | None:
    if not frames:
        return None
    h, w, _ = frames[0].shape
    grid_cols = max(1, min(cols, len(frames)))
    grid_rows = math.ceil(len(frames) / grid_cols)
    out_h = grid_rows * h + (grid_rows + 1) * pad
    out_w = grid_cols * w + (grid_cols + 1) * pad
    out_h += out_h % 2
    out_w += out_w % 2
    canvas = np.full((out_h, out_w, 3), 24, dtype=np.uint8)
    for idx, frame in enumerate(frames):
        if frame.shape[:2] != (h, w):
            continue
        row, col = divmod(idx, grid_cols)
        y0 = pad + row * (h + pad)
        x0 = pad + col * (w + pad)
        canvas[y0 : y0 + h, x0 : x0 + w] = frame[:, :, :3]
    return canvas


def _render_grid_png(frames: list[np.ndarray], output_path: Path, *, cols: int = 3, pad: int = 4) -> Path | None:
    canvas = _compose_grid_frame(frames, cols=cols, pad=pad)
    if canvas is None:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return write_png(output_path, canvas, scale=max(1, min(4, 1600 // canvas.shape[1])))


def _extract_agent_pixels(obs: Any, agents: tuple[str, ...]) -> list[tuple[str, np.ndarray]]:
    if not isinstance(obs, dict) or len(agents) <= 1:
        return []
    out: list[tuple[str, np.ndarray]] = []
    for aid in agents:
        sub = obs.get(aid)
        pixels = first_pixels(sub)
        if pixels is not None:
            arr = np.asarray(pixels, dtype=np.uint8)
            if arr.ndim == 3 and arr.shape[2] >= 3:
                out.append((aid, arr[:, :, :3]))
    return out


def _multi_pov_stats(agent_frames: list[tuple[str, np.ndarray]]) -> dict[str, Any]:
    if len(agent_frames) <= 1:
        return {}
    digests = [frame_hash(arr) for _, arr in agent_frames]
    distinct_count = len(set(digests))
    diffs: list[float] = []
    for i in range(len(agent_frames)):
        a = agent_frames[i][1].astype(np.int16)
        for j in range(i + 1, len(agent_frames)):
            b = agent_frames[j][1]
            if b.shape == a.shape:
                diffs.append(float(np.mean(np.abs(a - b.astype(np.int16)))))
    return {
        "agents_with_pixels": len(agent_frames),
        "distinct_pov_count": distinct_count,
        "all_povs_distinct": distinct_count == len(agent_frames),
        "mean_pairwise_l1": round(sum(diffs) / len(diffs), 2) if diffs else 0.0,
    }


def extract_contact_sheet_from_mp4(mp4_path: Path, output_path: Path, *, cols: int = 3, rows: int = 2) -> Path | None:
    """Render a `cols x rows` keyframe contact sheet from any video file using `ffmpeg`."""
    ff = shutil.which("ffmpeg")
    if not ff or not mp4_path.is_file():
        return None
    total = cols * rows
    # Probe duration with ffprobe so we sample evenly across the clip
    dur = 0.0
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            out = subprocess.check_output(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(mp4_path)],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            dur = float(out)
        except Exception:
            dur = 0.0
    fps_expr = f"{max(0.05, total / max(dur, 1.0)):.4f}" if dur > 0.5 else "0.5"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ff, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(mp4_path),
        "-vf", f"fps={fps_expr},scale=480:-2,tile={cols}x{rows}:padding=4:margin=4",
        "-frames:v", "1",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return output_path if res.returncode == 0 and output_path.is_file() else None


def _format_action_label(step: int, act_map: dict[str, Any], agents: tuple[str, ...]) -> str:
    """Compact human-readable action summary for frame overlay (`t=72 | yaw=+4.2 pitch=-0.8 | w+m1`)."""
    primary = act_map.get(agents[0]) if (agents and isinstance(act_map, dict)) else act_map
    if not isinstance(primary, dict):
        return f"t={step} | act={primary}"
    parts = [f"t={step}"]
    aim: list[str] = []
    for axis in ("yaw", "pitch"):
        if axis in primary:
            try:
                aim.append(f"{axis}={float(primary[axis]):+.1f}")
            except (TypeError, ValueError):
                pass
    if aim:
        parts.append(" ".join(aim))
    alias = {"mouse_left": "M1", "mouse_right": "M2", "mouse_middle": "M3", "space": "SPC", "shift": "SHF"}
    held = [
        alias.get(k, k.upper())
        for k, v in primary.items()
        if k not in ("yaw", "pitch") and isinstance(v, (int, float, bool, np.number)) and float(v) != 0.0
    ]
    parts.append("+".join(held[:6]) if held else "idle")
    return " | ".join(parts)


def _annotate_frame_action(frame: np.ndarray, label: str) -> np.ndarray:
    """Draw a compact dark banner with step + action overlay at the top of a uint8 RGB frame."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame
    img = Image.fromarray(np.ascontiguousarray(frame[..., :3], dtype=np.uint8))
    draw = ImageDraw.Draw(img)
    bar_h = min(18, max(14, img.height // 12))
    draw.rectangle([(0, 0), (img.width, bar_h)], fill=(12, 12, 16))
    draw.text((4, 2), label[:64], fill=(245, 245, 160))
    return np.asarray(img, dtype=np.uint8)


def extract_motion_strip_from_mp4(
    mp4_path: Path, output_path: Path, *, frames: int = 8, fps: float = 4.0
) -> Path | None:
    """Render a 4x2 dense consecutive frame strip (~0.25s apart) from mid-episode to audit human smoothness."""
    ff = shutil.which("ffmpeg")
    if not ff or not mp4_path.is_file():
        return None
    dur = 0.0
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            out = subprocess.check_output(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(mp4_path)],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            dur = float(out)
        except Exception:
            dur = 0.0
    start_s = max(0.0, dur * 0.35) if dur > 2.0 else 0.0
    cols = min(4, max(1, frames))
    rows = max(1, math.ceil(frames / cols))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ff, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.2f}",
        "-i", str(mp4_path),
        "-vf", f"fps={fps:.2f},scale=360:-2,tile={cols}x{rows}:padding=4:margin=4",
        "-frames:v", "1",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return output_path if res.returncode == 0 and output_path.is_file() else None


def _is_frame_coherent(frame: np.ndarray | None, ref_shape: tuple[int, ...] | None) -> bool:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    if ref_shape is not None and tuple(frame.shape) != ref_shape:
        return False
    # Reject completely flat / blank frames (std < 1.0 across all channels)
    return float(np.std(frame)) >= 1.0


def run_speedup_sweep(
    env_factory: Any,
    out_dir: Path,
    *,
    teacher_fn: Any = None,
    speeds: tuple[float, ...] = (1.0, 4.0, 8.0, 16.0, 20.0),
    probe_steps: int = 30,
    max_probe_seconds: float = 6.0,
    seed: int = 502,
    reward_rel_tol: float = 0.50,
) -> dict[str, Any]:
    """Seeded speedup & parity sweep (`1x` vs `4x/8x/16x/20x`) on the exact same seed.

    Runs `1x` first with `seed` to establish baseline wall-clock `steps/s`, reward,
    and a reference visual frame. Then replays the exact same `seed` (and deterministic
    `teacher_fn` or recorded `1x` action sequence) at each accelerated speed `N`,
    checking:
      1. Genuine wall-clock speedup (`effective_speedup >= 1.25x`)
      2. Reward / mechanics parity against `1x` on the same seed
      3. Visual parity (saves a side-by-side `[1x | max_stable_speed]` PNG)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    parity_frame_path = out_dir / "speed_parity_frame.png"
    per_speed: list[dict[str, Any]] = []
    ref_shape: tuple[int, ...] | None = None
    baseline_sps: float | None = None
    baseline_reward: float | None = None
    baseline_frame: np.ndarray | None = None
    baseline_actions: list[Any] = []
    max_stable_speed: float = 1.0
    best_speedup: float = 1.0
    best_parity_frame: np.ndarray | None = None

    for spd in speeds:
        env = None
        try:
            env = env_factory(float(spd))
            caps = getattr(env.unwrapped, "capabilities", None)
            if spd == speeds[0] and caps is not None and not getattr(caps, "timescale", False):
                return {
                    "supported": False,
                    "reason": "adapter does not claim timescale",
                    "seed": seed,
                    "max_stable_speed": 1.0,
                    "effective_speedup": 1.0,
                    "per_speed": [],
                    "speed_parity_frame": None,
                }
            obs, info = env.reset(seed=seed, options={"speed": float(spd)})
            agents = tuple(getattr(env.unwrapped, "agents", ("agent_0",)))
            noop = getattr(env, "noop_action", getattr(env.unwrapped, "noop_action", None))
            px0 = first_pixels(obs)
            if ref_shape is None and px0 is not None:
                ref_shape = tuple(np.asarray(px0).shape)

            hashes: set[str] = set()
            if px0 is not None:
                hashes.add(frame_hash(np.asarray(px0)))
            last_valid_frame: np.ndarray | None = (
                np.asarray(px0, dtype=np.uint8) if _is_frame_coherent(px0, ref_shape) else None
            )

            t0 = time.monotonic()
            steps = 0
            total_reward = 0.0
            nan_detected = False
            while steps < probe_steps and (time.monotonic() - t0) < max_probe_seconds:
                if callable(teacher_fn):
                    act = teacher_fn(obs, info, env)
                    if len(agents) == 1 and (not isinstance(act, dict) or agents[0] not in act):
                        act = {agents[0]: act}
                elif spd > 1.0 and steps < len(baseline_actions):
                    # Deterministic open-loop replay of the exact 1x action sequence
                    act = baseline_actions[steps]
                elif noop is not None:
                    act = noop
                else:
                    act = env.action_space.sample()

                if spd <= 1.0:
                    baseline_actions.append(act)

                obs, r, term, trunc, info = env.step(act)
                steps += 1
                step_r = (
                    sum(float(v) for v in r.values())
                    if isinstance(r, dict)
                    else float(r)
                )
                if not math.isfinite(step_r):
                    nan_detected = True
                    break
                total_reward += step_r
                px = first_pixels(obs)
                if px is not None:
                    arr = np.asarray(px, dtype=np.uint8)
                    hashes.add(frame_hash(arr))
                    if _is_frame_coherent(arr, ref_shape):
                        last_valid_frame = arr
                t_all = bool(term.get("__all__", any(term.values()))) if isinstance(term, dict) else bool(term)
                tr_all = bool(trunc.get("__all__", any(trunc.values()))) if isinstance(trunc, dict) else bool(trunc)
                if t_all or tr_all:
                    break

            wall_s = max(time.monotonic() - t0, 1e-6)
            wall_sps = steps / wall_s
            if baseline_sps is None:
                baseline_sps = max(wall_sps, 1e-6)
                baseline_reward = total_reward
                baseline_frame = last_valid_frame

            eff_speedup = wall_sps / baseline_sps
            frames_distinct = (ref_shape is None) or (len(hashes) >= 2) or (steps < 4)
            frame_valid = (ref_shape is None) or (last_valid_frame is not None and frames_distinct)
            scaled_ok = True if spd <= 1.0 else (eff_speedup >= 1.25)

            # Seeded reward parity against 1x is tighter for decision-bound stepping.
            timing_cfg = getattr(env.unwrapped, "timing_config", None)
            decision_bound = getattr(timing_cfg, "until", None) in ("ready", "lockstep")
            eff_tol = min(reward_rel_tol, 0.15) if decision_bound else reward_rel_tol
            base_r = baseline_reward if baseline_reward is not None else 0.0
            reward_rel_diff = (
                abs(total_reward - base_r) / max(abs(base_r), 1e-6)
                if abs(base_r) > 1e-3
                else abs(total_reward - base_r)
            )
            reward_parity_ok = True if spd <= 1.0 else (
                (abs(base_r) <= 1e-3 and abs(total_reward - base_r) <= 1.0)
                or (abs(base_r) > 1e-3 and reward_rel_diff <= eff_tol)
            )
            parity_ok = (
                (not nan_detected)
                and frame_valid
                and scaled_ok
                and reward_parity_ok
                and steps >= 2
            )

            entry = {
                "speed": float(spd),
                "seed": seed,
                "steps": steps,
                "wall_s": round(wall_s, 3),
                "wall_sps": round(wall_sps, 2),
                "effective_speedup": round(eff_speedup, 2),
                "total_reward": round(total_reward, 4),
                "reward_rel_diff_vs_1x": round(reward_rel_diff, 3),
                "reward_parity_ok": reward_parity_ok,
                "frame_valid": frame_valid,
                "distinct_frames": len(hashes),
                "parity_ok": parity_ok,
            }
            per_speed.append(entry)

            if spd > 1.0:
                if parity_ok and eff_speedup > best_speedup * 1.05:
                    max_stable_speed = float(spd)
                    best_speedup = eff_speedup
                    if last_valid_frame is not None:
                        best_parity_frame = last_valid_frame
                elif not parity_ok:
                    # Stop sweeping higher speeds once physics/visuals/scaling breaks
                    break
        except Exception as exc:
            per_speed.append({"speed": float(spd), "seed": seed, "parity_ok": False, "error": str(exc)})
            if spd > 1.0:
                break
        finally:
            if env is not None:
                try:
                    env.reset(seed=seed, options={"speed": 1.0})
                except Exception:
                    pass
                try:
                    env.close()
                except Exception:
                    pass

    saved_frame: str | None = None
    if best_parity_frame is not None:
        if baseline_frame is not None and baseline_frame.shape == best_parity_frame.shape:
            # Side-by-side [1x | max_stable_speed] visual parity comparison
            _render_grid_png([baseline_frame, best_parity_frame], parity_frame_path, cols=2)
        else:
            write_png(parity_frame_path, best_parity_frame)
        saved_frame = str(parity_frame_path)

    return {
        "supported": True,
        "seed": seed,
        "max_stable_speed": max_stable_speed,
        "effective_speedup": round(best_speedup, 2),
        "per_speed": per_speed,
        "speed_parity_frame": saved_frame,
    }


def extract_reference_contact_sheet(reference_video: str, output_path: Path) -> Path | None:
    """Extract a 3x2 reference contact sheet from a local video file or URL (via `yt-dlp`)."""
    ref = reference_video.strip()
    if not ref:
        return None
    local = Path(ref).expanduser()
    if local.is_file():
        return extract_contact_sheet_from_mp4(local, output_path)
    if ref.startswith(("http://", "https://")):
        ytdlp = shutil.which("yt-dlp")
        if not ytdlp:
            return None
        tmp_mp4 = output_path.parent / "_reference_clip.mp4"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ytdlp,
            "-f", "bv[height<=720][ext=mp4]/b[height<=720]/best",
            "--download-sections", "*0:05-0:45",
            "--force-keyframes-at-cuts",
            "-o", str(tmp_mp4),
            ref,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode == 0 and tmp_mp4.is_file():
            sheet = extract_contact_sheet_from_mp4(tmp_mp4, output_path)
            try:
                tmp_mp4.unlink()
            except OSError:
                pass
            return sheet
    return None


def _compute_forensics(
    *,
    env_id: str,
    agents: tuple[str, ...],
    steps: int,
    totals: dict[str, float],
    success: Any,
    truncated: bool,
    action_log: list[dict[str, Any]],
    event_counts: Counter[str],
    declared_controls: tuple[str, ...],
) -> dict[str, Any]:
    key_counts: Counter[str] = Counter()
    aim_series: dict[str, list[float]] = {"yaw": [], "pitch": []}
    discrete_counts: Counter[str] = Counter()

    for act_map in action_log:
        primary = act_map.get(agents[0]) if agents else None
        if isinstance(primary, dict):
            for k, v in primary.items():
                if k in ("yaw", "pitch"):
                    try:
                        aim_series[k].append(float(v))
                    except (TypeError, ValueError):
                        pass
                elif isinstance(v, (int, float, bool, np.number)) and float(v) != 0.0:
                    key_counts[k] += 1
        elif primary is not None:
            discrete_counts[str(primary)] += 1

    aim_stats: dict[str, Any] = {}
    for axis, vals in aim_series.items():
        if vals:
            arr = np.asarray(vals, dtype=float)
            diffs = np.abs(np.diff(arr)) if len(arr) > 1 else np.asarray([0.0])
            signs = np.sign(arr[np.abs(arr) > 1e-3])
            flips = int(np.sum(signs[1:] * signs[:-1] < 0)) if len(signs) > 1 else 0
            # Detect violent human-unlike camera thrashing (consecutive large opposite-sign snaps >= 5 deg)
            large_flips = (
                int(np.sum((arr[1:] * arr[:-1] < 0) & (np.abs(arr[1:]) >= 5.0) & (np.abs(arr[:-1]) >= 5.0)))
                if len(arr) > 1
                else 0
            )
            large_flip_rate = large_flips / max(1, len(arr) - 1)
            aim_stats[axis] = {
                "mean_abs": round(float(np.mean(np.abs(arr))), 3),
                "max_abs": round(float(np.max(np.abs(arr))), 3),
                "mean_step_delta": round(float(np.mean(diffs)), 3),
                "sign_flip_rate": round(flips / max(1, len(signs) - 1), 3),
                "large_sign_flip_rate": round(large_flip_rate, 3),
                "thrash_detected": bool(large_flip_rate >= 0.25),
            }

    denom = max(1, steps)
    control_rates = {k: round(c / denom, 3) for k, c in key_counts.most_common(20)}
    unused_controls = [
        c for c in declared_controls if c not in key_counts and c not in ("yaw", "pitch")
    ]
    return {
        "environment": env_id,
        "agents": list(agents),
        "steps": steps,
        "returns": {k: round(float(v), 4) for k, v in totals.items()},
        "success": success,
        "truncated": bool(truncated),
        "control_activation_rates": control_rates,
        "discrete_action_top": dict(discrete_counts.most_common(12)),
        "unused_declared_controls": unused_controls,
        "aim_stats": aim_stats,
        "event_counts": dict(event_counts.most_common(20)),
    }


class EpisodeRecorder:
    """Stream one attempt at a time. Only publish files from this attempt."""

    files = {
        "mp4": "teacher.mp4",
        "contact_sheet": "teacher_contact_sheet.png",
        "motion_strip": "teacher_motion_strip.png",
        "multiview_mp4": "teacher_multiview.mp4",
        "pov_grid": "teacher_pov_grid.png",
        "forensics_path": "teacher_forensics.json",
    }

    def __init__(self, env_id: str, out_dir: Path, *, development: bool = False, **metadata: Any):
        self.env_id, self.out_dir, self.metadata = env_id, out_dir, metadata
        self.development = development
        self.teacher_ms: float | None = None
        self.result: dict[str, Any] = {}
        self.agents = ("agent_0",)
        self.controls: tuple[str, ...] = ()
        self.attempt = 1
        self.fps = 8.0

    def on_reset(self, episode: Episode, observation: Any, info: dict) -> None:
        self.result = {"ok": False, "attempt": self.attempt, "seed": episode.seed}
        self.encoders = ExitStack()
        self.streams: dict[str, subprocess.Popen[bytes]] = {}
        self.events: Counter[str] = Counter()
        self.samples: list[np.ndarray] = []
        self.motion: deque[tuple[int, np.ndarray]] = deque(maxlen=8)
        self.timeline: list[dict[str, Any]] = []
        self.povs: list[tuple[str, np.ndarray]] = []
        self.stride = 1
        self.last_step = -1
        self.tmp = None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tmp = TemporaryDirectory(dir=self.out_dir)
        self.root = Path(self.tmp.name)
        self.ff = shutil.which("ffmpeg")
        # Development reuses decision RGB at game cadence, even on accelerated X11 hosts.
        # The bounded stdin pipe applies backpressure rather than dropping or queuing frames.
        self.x11 = bool(not self.development and self.ff and os.environ.get("DISPLAY"))
        if self.x11:
            disp, size, offset = _find_titled_window_geom()
            self._start("mp4", ["-f", "x11grab", "-framerate", "24", "-video_size", size,
                                "-i", f"{disp}+{offset}"])
        self._frame(observation, 0)
        if self.development:
            self.sim_start = _extract_sim_t(info)
            self.sim_end = None
            self.last_decision = time.monotonic()
            self.play_start = self.last_decision

    def _start(self, key: str, source: list[str]) -> None:
        assert self.ff
        proc = subprocess.Popen([
            self.ff, "-hide_banner", "-loglevel", "error", *source,
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(self.root / self.files[key]),
        ], stdin=subprocess.PIPE)
        self.streams[key] = proc
        self.encoders.callback(self._close, proc, self.x11 and key == "mp4")

    @staticmethod
    def _close(proc: subprocess.Popen[bytes], x11: bool) -> None:
        try:
            proc.communicate(input=b"q" if x11 else None, timeout=15)
        except Exception:
            proc.kill()
            proc.wait()
            raise
        if proc.returncode:
            raise RuntimeError(f"ffmpeg exited with code {proc.returncode}")

    def _stream(self, key: str, frame: np.ndarray) -> None:
        if not self.ff:
            return
        if key not in self.streams:
            h, w = frame.shape[:2]
            self._start(key, ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                              "-r", str(self.fps), "-i", "-"])
        pipe = self.streams[key].stdin
        assert pipe
        pipe.write(frame.tobytes())

    def _frame(self, observation: Any, step: int) -> None:
        pixels = first_pixels(observation)
        if pixels is None:
            raise ValueError(f"missing RGB at step {step}")
        frame = np.asarray(pixels[..., :3], dtype=np.uint8)
        if not self.x11:
            self._stream("mp4", frame)
        if step % self.stride == 0:
            self.samples.append(frame.copy())
            if len(self.samples) > 12:
                self.samples = self.samples[::2]
                self.stride *= 2
        if step:
            self.motion.append((step, frame.copy()))
        if len(self.agents) > 1:
            povs = _extract_agent_pixels(observation, self.agents)
            if len(povs) != len(self.agents):
                raise ValueError(f"missing agent POV at step {step}")
            cols = 5 if len(povs) == 10 else math.ceil(math.sqrt(len(povs)))
            grid = _compose_grid_frame([a for _, a in povs], cols=cols, pad=2)
            assert grid is not None
            self._stream("multiview_mp4", grid)
            if step % self.stride == 0:
                self.povs = [(aid, arr.copy()) for aid, arr in povs]
                self.grid = grid
        self.last_step = step

    def on_step(self, episode: Episode, observation: Any, info: dict) -> None:
        started = time.monotonic()
        common = info.get("__common__", info)
        kinds = []
        for event in common.get("events") or ():
            if isinstance(event, dict):
                kind = event.get("kind") or event.get("type") or event.get("event")
                if kind:
                    self.events[str(kind)] += 1
                    kinds.append(str(kind))
        action = episode.actions[-1]
        if not isinstance(action, dict) or self.agents[0] not in action:
            action = {self.agents[0]: action}
        self.timeline.append({"step": episode.steps, "t": time.monotonic() - episode.began,
                              "action": to_wire(action)})
        self._frame(observation, episode.steps)
        if self.development:
            self.timeline[-1].update(
                reward=episode.rewards[-1], agent_rewards=episode.last_agent_rewards,
                reward_terms={k: v for k, v in reward_terms(common).items() if v},
                events=kinds, progress=to_wire(common.get("progress")),
            )
            costs = step_costs_ms(info)
            self.sim_end = _extract_sim_t(info)
            if self.teacher_ms is not None:
                costs["teacher"] = self.teacher_ms
            now = time.monotonic()
            costs["record"] = (now - started) * 1000
            costs["decision"] = (now - self.last_decision) * 1000
            self.timeline[-1]["cost_ms"] = costs
            self.last_decision = now

    def on_end(self, episode: Episode) -> None:
        closing = time.monotonic()
        try:
            self.encoders.close()
        except Exception as exc:
            self.result["error"] = str(exc)
        if self.development and hasattr(self, "play_start"):
            wall = closing - self.play_start
            sim_s = None
            if self.sim_start is not None and self.sim_end is not None and self.sim_end >= self.sim_start:
                sim_s = self.sim_end - self.sim_start
            self.result.update(
                **episode.reward_summary(),
                wall_s=wall, sim_s=sim_s, wall_sps=episode.steps / wall if wall else None,
                game_hours_per_wall_hour=sim_s / wall if wall and sim_s is not None else None,
                encoder_close_ms=(time.monotonic() - closing) * 1000,
                cost_ms=summarize_costs([row.get("cost_ms", {}) for row in self.timeline]),
            )
        if self.tmp is None:
            return
        with self.tmp:
            self._publish(episode)

    def _check_video(self, path: Path, ep: Episode, *, x11: bool) -> None:
        """A successful encoder exit alone can still leave a header-only or cut-off file."""
        try:
            data = subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=nb_frames,duration", "-of", "json", str(path),
            ], timeout=10)
            stream = json.loads(data)["streams"][0]
            frames = int(stream["nb_frames"])
            if x11:
                elapsed = (ep.ended or time.monotonic()) - ep.began
                if frames < 1 or float(stream["duration"]) + 1.0 < elapsed:
                    raise ValueError("incomplete display capture")
            elif frames != ep.steps + 1:
                raise ValueError(f"expected {ep.steps + 1} frames, got {frames}")
        except (OSError, subprocess.SubprocessError, KeyError, IndexError, ValueError) as exc:
            self.result["error"] = f"{path.name}: {exc}"
            self.result["partial"] = True

    def _publish(self, ep: Episode) -> None:
        partial = self.last_step != ep.steps or not ep.complete
        self.result.update(steps=ep.steps, success=ep.success, terminated=ep.terminated,
                           truncated=ep.truncated, reason=ep.reason, partial=partial,
                           step_range=[0, self.last_step] if self.last_step >= 0 else None,
                           source="x11" if self.x11 else "observations")
        stats = _compute_forensics(
            env_id=self.env_id, agents=self.agents, steps=ep.steps,
            totals=ep.agent_returns or {self.agents[0]: ep.ret}, success=ep.success,
            truncated=ep.truncated, action_log=[row["action"] for row in self.timeline],
            event_counts=self.events, declared_controls=self.controls,
        )
        required = {"mp4", "contact_sheet", "motion_strip", "forensics_path"}
        if len(self.agents) > 1:
            required.update(("multiview_mp4", "pov_grid"))
            self.result["multi_pov"] = _multi_pov_stats(self.povs) or {"all_povs_distinct": False}
            if self.povs:
                write_png(self.root / self.files["pov_grid"], self.grid, scale=1)
        if self.motion and self.last_step % self.stride:
            self.samples.append(self.motion[-1][1])
        indices = np.linspace(0, len(self.samples) - 1, min(6, len(self.samples)), dtype=int)
        _render_grid_png([self.samples[i] for i in indices], self.root / self.files["contact_sheet"])
        strip = [
            _annotate_frame_action(frame, _format_action_label(i, self.timeline[i-1]["action"], self.agents))
            for i, frame in self.motion
        ]
        _render_grid_png(strip, self.root / self.files["motion_strip"], cols=4)
        paths = {}
        for key, name in self.files.items():
            if key == "forensics_path":
                continue
            src = self.root / name
            dst = self.out_dir / name
            if key in self.streams and src.is_file():
                self._check_video(src, ep, x11=key == "mp4" and self.x11)
            if src.is_file() and src.stat().st_size and not (key.endswith("mp4") and "error" in self.result):
                src.replace(dst)
                paths[key] = name
            else:
                dst.unlink(missing_ok=True)
        paths["forensics_path"] = self.files["forensics_path"]
        missing = sorted(required - paths.keys())
        if missing:
            self.result.setdefault("error", f"missing media: {', '.join(missing)}")
        self.result.update(paths=paths, ok=not self.result["partial"] and "error" not in self.result)
        stats.update(self.metadata, **self.result, timeline=self.timeline, episode_error=ep.error)
        path = self.root / paths["forensics_path"]
        path.write_text(json.dumps(stats) + "\n", encoding="utf-8")
        path.replace(self.out_dir / path.name)
        self.result["sha256"] = {k: sha256_file(self.out_dir / name) for k, name in paths.items()}


def _recommended_speed(out: Path, env_id: str, profile: dict) -> float:
    """Only trust a matching, successful diagnostic and an actually measured passing rung."""
    try:
        report = json.loads((out / "performance.json").read_text())
        if report["ok"] is not True or f"{report['adapter_id']}/{report['task']}" != env_id:
            return 1.0
        if report["profile"] != profile or not any(
            c["name"] == "timescale" and c["status"] == "passed" for c in report["checks"]
        ):
            return 1.0
        measurements = report["measurements"]
        speed = float(measurements["recommended_speed"])
        if math.isfinite(speed) and speed > 1 and any(
            row["speed"] == speed and row["status"] == "passed"
            for row in measurements["parity_ladder"]
        ):
            return speed
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return 1.0


def _keep_trial(out: Path, row: dict[str, Any], result: dict[str, Any]) -> None:
    """Keep bounded, independently playable development clips outside scored evidence."""
    slots = []
    if row["steps"] and not row["error"] and "mp4" in result.get("paths", {}):
        slots.append("final")
        if not (out / "teacher_first.mp4").is_file():
            slots.append("first")
        best = out / "teacher_best.json"
        previous = json.loads(best.read_text()) if best.exists() else None

        def rank(trial: dict) -> tuple:
            return trial["success"], trial["progress"], trial["return"]

        if previous is None or rank(row) > rank(previous):
            slots.append("best")
        with TemporaryDirectory(dir=out) as tmp:
            for slot in slots:
                for key in ("mp4", "multiview_mp4"):
                    if key not in result["paths"]:
                        continue
                    filename = Path(result["paths"][key])
                    name = f"{filename.stem}_{slot}.mp4"
                    staged = Path(tmp) / name
                    # The recorder publishes by replacement, never by truncating an old file.
                    try:
                        staged.hardlink_to(out / filename)
                    except OSError:
                        shutil.copyfile(out / filename, staged)
                    staged.replace(out / name)
                meta = Path(tmp) / f"teacher_{slot}.json"
                meta.write_text(json.dumps(row, indent=2) + "\n")
                meta.replace(out / meta.name)
    row["retained_at_run"] = slots
    with (out / "trials.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def development_output(root: Path, policy: str) -> Path:
    """Separate rankings by policy, keeping the original teacher layout."""
    if policy == "teacher":
        out = root
    elif policy in ("noop", "random"):
        out = root / "policies" / policy
    else:
        location, sep, factory = policy.rpartition(":")
        if not sep or not location.endswith(".py") or factory != "make_teacher":
            raise ValueError("--policy expects teacher, noop, random or path.py:make_teacher")
        key = hashlib.sha256(str(Path(location).expanduser().resolve()).encode()).hexdigest()[:12]
        out = root / "policies" / f"custom-{key}"
    resolved = out.resolve()
    if any(p.name == "forensics" and p.parent.name == "evidence" for p in (resolved, *resolved.parents)):
        raise ValueError("development trials cannot write to scored evidence/forensics")
    return out


def _development_policy(policy: str, env_id: str, env: Any):
    from vidyagym.gym.policies.loader import load_policy, load_teacher
    from vidyagym.gym.qualification.validity import _try_load_package_teacher

    if policy == "noop":
        action = getattr(env, "noop_action", getattr(env.unwrapped, "noop_action", None))
        if action is None:
            raise ValueError("this environment does not declare a noop_action")
        return (lambda *_: action), None
    if policy == "random":
        sample = load_policy("random", env)
        return (lambda obs, *_: sample(obs)), None
    if policy != "teacher":
        path = Path(policy.rpartition(":")[0]).expanduser()
        return load_teacher(policy, env_id, env), sha256_file(path)
    teacher, err = _try_load_package_teacher(env)
    if teacher is None:
        raise RuntimeError(f"teacher load failed: {err}")
    source = getattr(teacher, "teacher_source", teacher)
    module = inspect.getmodule(source if inspect.isroutine(source) else type(source))
    path = getattr(module, "__file__", None)
    return teacher, sha256_file(Path(path)) if path and Path(path).is_file() else None


def record_teacher_artifacts(
    env_id: str,
    out_dir: Path,
    *,
    max_steps: int | None = None,
    speed: float | None = None,
    seed: int = 501,
    attach: bool = True,
    sweep_speedup: bool = False,
    options: dict[str, Any] | None = None,
    policy: str = "teacher",
) -> dict[str, Any]:
    """One development trial; never used for scored qualification or its evidence."""
    from vidyagym.gym.api import make
    from vidyagym.gym.qualification.validity import _run_teacher_episodes

    if policy != "teacher" and sweep_speedup:
        raise ValueError("--sweep-speedup is only available for the package teacher")
    root = out_dir
    out_dir = development_output(root, policy)
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = {**(options or {}), "attach": attach}
    if profile.keys() & {"record", "record_video", "speed"}:
        raise ValueError("forensics manages recording and speed; use --speed for an override")
    first = out_dir / "teacher_first.json"
    if first.exists():
        baseline = json.loads(first.read_text())
        if (baseline["environment"] != env_id or baseline["profile"] != profile
                or baseline.get("policy", "teacher") != policy):
            raise ValueError("choose a separate --out directory for each environment and profile")
    if speed is None:
        speed = _recommended_speed(root, env_id, profile)
    recorder = EpisodeRecorder(
        env_id, out_dir, development=True, profile={**profile, "speed": speed}, policy=policy,
    )
    trial = {"environment": env_id, "profile": profile, "seed": seed, "speed": speed,
             "steps": 0, "policy": policy}
    env = None
    try:
        env = make(env_id, speed=speed, record=False, **profile)
        teacher, revision = _development_policy(policy, env_id, env)
        trial["policy_sha256"] = recorder.metadata["policy_sha256"] = revision
        cap = max_steps or getattr(getattr(env.unwrapped, "task", None), "max_steps", None) or 240
        episode, = _run_teacher_episodes(
            env, teacher, episodes=1, seed=seed, cap=cap, recorder=recorder, policy_label=policy,
        )
    except Exception as exc:
        _keep_trial(out_dir, {**trial, "error": f"{type(exc).__name__}: {exc}"}, {})
        raise
    finally:
        if env is not None:
            env.close()
    result = recorder.result
    outcome = "win" if episode.success else "loss" if episode.complete else "step_cap"
    trial = {
        **trial, "teacher_sha256": revision, "fingerprint": episode.fingerprint,
        "step_hz": recorder.fps, "max_steps": cap, "steps": episode.steps,
        "success": episode.success, "return": episode.ret, "agent_returns": episode.agent_returns,
        **episode.reward_summary(),
        "progress": max(episode.progress, default=0.0),
        "reason": episode.reason or ("error" if episode.error else outcome),
        "partial": not episode.complete, "error": episode.error or result.get("error"),
        "video_sha256": result.get("sha256", {}).get("mp4"),
        **{key: result.get(key) for key in (
            "wall_s", "sim_s", "wall_sps", "game_hours_per_wall_hour", "cost_ms", "encoder_close_ms",
        )},
    }
    _keep_trial(out_dir, trial, result)
    if trial["error"] or "mp4" not in result.get("paths", {}):
        raise RuntimeError(trial["error"] or "no development recording")
    path = out_dir / result["paths"]["forensics_path"]
    stats = json.loads(path.read_text(encoding="utf-8"))
    if sweep_speedup:
        stats["speedup_sweep"] = run_speedup_sweep(
            lambda spd: make(env_id, speed=spd, record=False, **profile),
            out_dir, teacher_fn=teacher, seed=seed + 1,
        )
        path.write_text(json.dumps(stats) + "\n", encoding="utf-8")
        result["sha256"]["forensics_path"] = sha256_file(path)
    return {
        **result, "forensics": stats, "trial": trial, "out_dir": str(out_dir),
        **{k: str(out_dir / v) if k in result["paths"] else None for k, v in recorder.files.items()},
        "speed_parity_frame": stats.get("speedup_sweep", {}).get("speed_parity_frame"),
    }


def _cli_main() -> int:
    """Standalone recording experiment."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--attach", action="store_true")
    parser.add_argument("--speedup-sweep", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    result = record_teacher_artifacts(
        args.env,
        Path(args.out_dir),
        max_steps=args.max_steps,
        speed=args.speed,
        seed=args.seed,
        attach=args.attach,
        sweep_speedup=args.speedup_sweep,
    )
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(_cli_main())
