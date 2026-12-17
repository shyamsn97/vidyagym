"""Unified Weights & Biases (`wandb`) + local JSONL metrics & video logger."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np


class MetricsLogger:
    """Logs scalar metrics and side-by-side rollout videos to local JSONL and optionally W&B."""

    def __init__(
        self,
        out_dir: str | os.PathLike[str],
        *,
        wandb_project: str | None = None,
        wandb_entity: str | None = None,
        wandb_run_name: str | None = None,
        wandb_tags: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / "metrics.jsonl"
        self._start_time = time.monotonic()
        self._wandb_run: Any = None
        self._wandb_mod: Any = None

        if wandb_project:
            try:
                import wandb

                self._wandb_mod = wandb
                self._wandb_run = wandb.init(
                    project=wandb_project,
                    entity=wandb_entity,
                    name=wandb_run_name,
                    tags=wandb_tags,
                    config=config or {},
                    dir=str(self.out_dir),
                    reinit="finish_previous",
                )
                print(f"[vidyagym.wm] W&B run: {getattr(self._wandb_run, 'url', 'active')}", flush=True)
            except Exception as exc:
                print(f"[vidyagym.wm] W&B disabled ({exc}); continuing with {self.jsonl_path}")
                self._wandb_run = None

    @property
    def has_wandb(self) -> bool:
        return self._wandb_run is not None

    def log_scalars(self, step: int, metrics: dict[str, float | int]) -> None:
        clean: dict[str, float] = {}
        for k, v in metrics.items():
            fv = float(v)
            if np.isfinite(fv):
                clean[k] = fv
        record = {
            "step": int(step),
            "wall_s": round(time.monotonic() - self._start_time, 3),
            **clean,
        }
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        if self._wandb_run is not None and clean:
            self._wandb_run.log(clean, step=int(step))
        summary_items = " ".join(f"{k}={v:.4f}" for k, v in list(clean.items())[:6])
        print(f"[step {int(step):05d} | {record['wall_s']:6.1f}s] {summary_items}", flush=True)

    def log_video(self, step: int, key: str, frames_thwc: np.ndarray, *, fps: int = 10) -> None:
        """Log a uint8 `(T, H, W, 3)` video clip to W&B and save an H.264 MP4 copy locally."""
        frames = np.asarray(frames_thwc, dtype=np.uint8)
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape[0] == 0:
            return
        safe_key = key.replace("/", "_")
        vid_dir = self.out_dir / "videos"
        vid_dir.mkdir(parents=True, exist_ok=True)
        mp4_path = vid_dir / f"{safe_key}_step{int(step):06d}.mp4"
        wrote_mp4 = False
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is not None:
            h, w = int(frames.shape[1]), int(frames.shape[2])
            h2, w2 = h - (h % 2), w - (w % 2)
            clipped = np.ascontiguousarray(frames[:, :h2, :w2, :])
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w2}x{h2}",
                "-r",
                str(max(int(fps), 1)),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ]
            proc = subprocess.run(cmd, input=clipped.tobytes(), check=False)
            wrote_mp4 = proc.returncode == 0 and mp4_path.is_file()

        if self._wandb_run is not None and self._wandb_mod is not None:
            if wrote_mp4:
                self._wandb_run.log({key: self._wandb_mod.Video(str(mp4_path), format="mp4")}, step=int(step))
            else:
                tchw = np.transpose(frames, (0, 3, 1, 2))
                self._wandb_run.log(
                    {key: self._wandb_mod.Video(tchw, fps=int(fps), format="mp4")},
                    step=int(step),
                )

    def log_image(self, step: int, key: str, image_hwc: np.ndarray, *, caption: str | None = None) -> Path | None:
        """Save a uint8 `(H, W, 3)` PNG locally and log it to W&B (checkpoint intervals only)."""
        arr = np.asarray(image_hwc, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            return None
        safe_key = key.replace("/", "_")
        img_dir = self.out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        png_path = img_dir / f"{safe_key}_step{int(step):06d}.png"
        from PIL import Image

        Image.fromarray(arr).save(png_path)
        if self._wandb_run is not None and self._wandb_mod is not None:
            self._wandb_run.log(
                {key: self._wandb_mod.Image(str(png_path), caption=caption)},
                step=int(step),
            )
        return png_path

    def finish(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None
