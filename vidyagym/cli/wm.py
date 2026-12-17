"""Thin CLI wrappers around `vidyagym.collect` and `vidyagym.train.wm` (Waypoint-1.5 + LoRA + SCWM)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from vidyagym.cli.common import JsonFlag, OptionList, emit, parse_options

wm_app = typer.Typer(
    help="Fit image world models or train, evaluate and publish Waypoint adapters.",
    no_args_is_help=True,
)


def _parse_policy_mix(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            name, weight = part.split(":", 1)
            out[name.strip()] = float(weight.strip())
        else:
            out[part] = 1.0
    if not out:
        raise typer.BadParameter("Expected at least one policy in --mix (e.g. teacher:0.4,random:0.6)")
    return out


def _write_png(path: Path, rgb_hwc: np.ndarray) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb_hwc, dtype=np.uint8)).save(path)
    return path


def _write_mp4(path: Path, video_thwc: np.ndarray, *, fps: int = 15) -> Path | None:
    """Encode `(T, H, W, 3) uint8` array to H.264 MP4 via ffmpeg if available."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or video_thwc.size == 0:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(video_thwc, dtype=np.uint8)
    _, h, w, _ = arr.shape
    # Ensure even dimensions for yuv420p
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        h, w = arr.shape[1], arr.shape[2]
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
        f"{w}x{h}",
        "-r",
        str(max(int(fps), 1)),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.run(cmd, input=arr.tobytes(), check=False)
    return path if proc.returncode == 0 and path.is_file() else None


def resolve_wm_config(
    ds: Any,
    *,
    base_model: str = "Overworld/Waypoint-1.5-1B-360P",
    base_revision: str | None = None,
    codec: str = "taehv1_5",
    codec_revision: str | None = None,
    lora_r: int = 8,
    no_state: bool = False,
    reward_head: str = "auto",
) -> Any:
    """Resolve a validated `WaypointConfig` from a `VidyaDataset`'s real metadata & stats."""
    from vidyagym.train.wm import waypoint_config

    info = ds.info
    agent_ids = list(info.get("agent_ids") or ["agent_0"])
    n_agents = max(len(agent_ids), 1)
    has_state = bool(info.get("has_state", True))
    stats = ds.stats
    state_mean = stats.get("state_mean", np.zeros(0, dtype=np.float32)).reshape(-1)
    raw_state_dim = int(info.get("state_dim") or state_mean.shape[0])
    priv_dim = int(info.get("privileged_dim") or 0)
    if not has_state or (raw_state_dim == 0 and priv_dim == 0):
        global_state_dim = 0
    elif raw_state_dim > 0:
        global_state_dim = raw_state_dim
    else:
        global_state_dim = priv_dim

    if no_state:
        effective_state_dim = 0
    else:
        effective_state_dim = global_state_dim

    use_state_dynamics = effective_state_dim > 0

    rh = str(reward_head).lower().strip()
    if rh not in ("auto", "none", "state", "video"):
        raise ValueError(f"Unsupported --reward-head {reward_head!r}; choose from auto, none, state, video")
    if rh == "auto":
        resolved_rh = "state" if use_state_dynamics else "none"
    elif rh == "state":
        if no_state:
            raise ValueError("Contradictory flags: --reward-head state cannot be combined with --no-state")
        if not use_state_dynamics:
            raise ValueError("Contradictory flags: --reward-head state requires a dataset with state observations")
        resolved_rh = "state"
    else:
        resolved_rh = rh

    # Resolve model operating geometry:
    # Waypoint-1.5-1B-360P natively operates at (256, 512) -> 16x32 TAEHV1.5 latents -> 8x16 = 128 tokens/frame
    # (arXiv:2609.37107 Table 1). Recorded 640x360 dataset videos are bilinearly resized by TAEHVCodec.
    raw_hw = info.get("frame_hw")
    if not raw_hw and ds.episodes:
        raw_hw = ds.episodes[0].get("frame_hw")
    dataset_hw = (int(raw_hw[0]), int(raw_hw[1])) if raw_hw and len(raw_hw) == 2 else (360, 640)

    bm_lower = str(base_model).lower()
    if "waypoint-1.5" in bm_lower and "360p" in bm_lower:
        frame_hw = (256, 512)
    elif "waypoint-1.5" in bm_lower and "720p" in bm_lower:
        frame_hw = (512, 1024)
    else:
        frame_hw = dataset_hw

    video_fps = float(info.get("measured_fps") or info.get("video_fps") or info.get("fps") or 60.0)
    action_repeat = max(int(info.get("action_repeat") or 1), 1)
    decision_hz = float(video_fps) / float(action_repeat)

    disc_heads = list(info.get("disc_heads") or [])
    disc_names = list(info.get("disc_names") or []) or None
    cont_dim = int(info.get("cont_dim") or 0)
    cont_names = list(info.get("cont_names") or []) or None
    env_id = str(info.get("env_id") or info.get("environment") or "")

    return waypoint_config(
        env_id=env_id,
        disc_heads=disc_heads,
        disc_names=disc_names,
        cont_dim=cont_dim,
        cont_names=cont_names,
        state_dim=effective_state_dim,
        n_agents=n_agents,
        agent_ids=agent_ids,
        base_model_id=base_model,
        base_model_revision=base_revision,
        codec_type=codec,
        codec_revision=codec_revision,
        frame_hw=frame_hw,
        video_fps=video_fps,
        decision_hz=decision_hz,
        lora_r=lora_r,
        use_state_dynamics=use_state_dynamics,
        reward_head_type=resolved_rh,
    )


def _config_summary(cfg: Any, ds: Any) -> dict[str, Any]:
    raw_hw = ds.info.get("frame_hw")
    if not raw_hw and ds.episodes:
        raw_hw = ds.episodes[0].get("frame_hw")
    dataset_hw = [int(raw_hw[0]), int(raw_hw[1])] if raw_hw and len(raw_hw) == 2 else list(cfg.frame_hw)
    return {
        "env_id": cfg.env_id,
        "base_model_id": cfg.base_model_id,
        "base_model_revision": cfg.base_model_revision,
        "codec_type": cfg.codec_type,
        "codec_revision": cfg.codec_revision,
        "dataset_frame_hw": dataset_hw,
        "frame_hw": list(cfg.frame_hw),
        "grid_hw": list(cfg.grid_hw),
        "tokens_per_frame": int(cfg.tokens_per_frame),
        "temporal_chunk": int(cfg.temporal_chunk),
        "video_fps": float(cfg.video_fps),
        "decision_hz": float(cfg.decision_hz),
        "measured_fps": ds.info.get("measured_fps"),
        "n_agents": int(cfg.n_agents),
        "agent_ids": list(cfg.agent_ids),
        "state_dim": int(cfg.state_dim),
        "use_state_dynamics": bool(cfg.use_state_dynamics),
        "reward_head_type": cfg.reward_head_type,
        "lora_r": int(cfg.lora_r),
        "disc_heads": list(cfg.disc_heads),
        "cont_dim": int(cfg.cont_dim),
        "episodes": len(ds),
        "splits": ds.summary().get("splits", {}),
    }


def _load_eval_model(
    *,
    ds: Any,
    checkpoint: str | None,
    base_model: str,
    base_revision: str | None,
    codec: str,
    codec_revision: str | None,
    no_state: bool,
    device: str,
) -> tuple[Any, Any]:
    import torch

    from vidyagym.train.wm import WaypointWorldModel

    use_bf16 = device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dit_dtype = torch.bfloat16 if use_bf16 else None
    if checkpoint:
        model = WaypointWorldModel.from_adapter(
            checkpoint,
            load_base=(codec != "state_only"),
            load_codec=True,
            device=device,
            dtype=dit_dtype,
        )
        return model, model.config

    cfg = resolve_wm_config(
        ds,
        base_model=base_model,
        base_revision=base_revision,
        codec=codec,
        codec_revision=codec_revision,
        lora_r=0,
        no_state=no_state,
        reward_head="none" if no_state else "auto",
    )
    model = WaypointWorldModel(cfg, load_base=(codec != "state_only"), load_codec=True)
    if dit_dtype is not None:
        model.dit.to(dtype=dit_dtype)
    model.to(device).eval()
    return model, cfg


def _build_counterfactual_actions(
    cfg: Any,
    mode: str,
    *,
    rollout_chunks: int,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, np.ndarray]]:
    """Build paired action tensors `(actions_a, actions_b)` for deterministic counterfactual testing."""
    ct = int(cfg.temporal_chunk)
    k_disc = len(cfg.disc_heads)
    c_dim = int(cfg.cont_dim)
    zeros_d = np.zeros((rollout_chunks, ct, k_disc), dtype=np.int64)
    zeros_c = np.zeros((rollout_chunks, ct, c_dim), dtype=np.float32)

    if mode == "idle":
        # A = ground-truth dataset actions (None), B = all zeros (idle)
        return None, (zeros_d, zeros_c)

    if mode == "yaw_lr":
        a_c = zeros_c.copy()
        b_c = zeros_c.copy()
        if c_dim >= 1:
            # Find yaw index if named, else 0
            yaw_i = 0
            if cfg.cont_names:
                norm = [str(n).lower().split(".")[-1].split("[")[0] for n in cfg.cont_names]
                yaw_i = next((i for i, n in enumerate(norm) if n in ("yaw", "mouse_dx", "look_x", "aim_x")), 0)
            a_c[..., yaw_i] = 1.0
            b_c[..., yaw_i] = -1.0
        return (zeros_d.copy(), a_c), (zeros_d.copy(), b_c)

    if mode == "move_fb":
        a_d = zeros_d.copy()
        b_d = zeros_d.copy()
        if k_disc >= 1:
            w_i = 0
            s_i = 1 if k_disc > 1 else 0
            if cfg.disc_names:
                norm = [str(n).lower().split(".")[-1].split("[")[0] for n in cfg.disc_names]
                w_i = next((i for i, n in enumerate(norm) if n in ("w", "up", "forward")), 0)
                s_i = next((i for i, n in enumerate(norm) if n in ("s", "down", "back")), s_i)
            a_d[..., w_i] = 1
            if s_i != w_i:
                b_d[..., s_i] = 1
        return (a_d, zeros_c.copy()), (b_d, zeros_c.copy())

    raise ValueError(f"Unsupported counterfactual mode {mode!r}; choose from ('none', 'idle', 'yaw_lr', 'move_fb')")


def collect_command(
    environment: Annotated[str, typer.Argument(help="adapter/task id (e.g. ror2/stage, cs2/dust2_5v5).")],
    out: Annotated[Path, typer.Option("--out", help="Output VidyaDataset directory.")] = Path("data/dataset"),
    episodes: Annotated[int | None, typer.Option("--episodes", help="Number of episodes (default 50).")] = None,
    decisions: Annotated[int | None, typer.Option("--decisions")] = None,
    hours: Annotated[float | None, typer.Option("--hours", help="Recorded hours at 1x.")] = None,
    policy: Annotated[str | None, typer.Option("--policy", help="teacher or module/file.py:factory")] = None,
    split: Annotated[str | None, typer.Option("--split", help="train, val or test")] = None,
    resume: Annotated[bool, typer.Option("--resume", help="Use resumable single-policy shards.")] = False,
    mix: Annotated[
        str | None,
        typer.Option("--mix", help="Policy mix, e.g. teacher:0.4,noisy_teacher:0.25,random:0.2,idle:0.15"),
    ] = None,
    frame: Annotated[str, typer.Option("--frame", help="Capture video resolution WxH (e.g. 640x360).")] = "640x360",
    fps: Annotated[int, typer.Option("--fps", help="Env step_hz & video FPS for MP4 recording.")] = 60,
    action_repeat: Annotated[
        int,
        typer.Option("--action-repeat", help="Repeat each policy decision for N env steps (e.g. 4 at 60 FPS -> 15 Hz)."),
    ] = 4,
    max_steps: Annotated[int | None, typer.Option("--max-steps", help="Max steps per episode.")] = None,
    reset_skip_frames: Annotated[
        int,
        typer.Option("--reset-skip-frames", help="Skip first N frames after reset (e.g. spawn/fade-in)."),
    ] = 0,
    no_video: Annotated[bool, typer.Option("--no-video", help="Record state/actions only (skip MP4 encoding).")] = False,
    seed: Annotated[int, typer.Option("--seed", help="Starting episode seed.")] = 1000,
    val_frac: Annotated[float | None, typer.Option("--val-frac", help="Fraction assigned to validation.")] = None,
    option: OptionList = None,
    as_json: JsonFlag = False,
) -> None:
    """Collect mixed-policy episodes into a HuggingFace-compatible `VidyaDataset`."""
    from vidyagym.data import collect

    if policy is not None and mix is not None:
        raise typer.BadParameter("Use either --policy or --mix")
    if policy is None:
        mix = mix or "teacher:0.4,noisy_teacher:0.25,random:0.2,idle:0.15"
    ds = collect(
        environment,
        out,
        episodes=episodes,
        policy=policy, policies=_parse_policy_mix(mix) if mix else None,
        decisions=decisions, hours=hours, split=split, resume=resume,
        frame=frame,
        fps=fps,
        action_repeat=action_repeat,
        max_steps=max_steps,
        reset_skip_frames=reset_skip_frames,
        record_video=not no_video,
        seed=seed,
        val_frac=val_frac,
        env_options=parse_options(option),
    )
    summary = ds.summary()
    emit(
        summary,
        [
            f"dataset:  {summary['root']}",
            f"episodes: {summary['episodes']} ({summary['total_steps']} steps, splits={summary['splits']})",
            f"policies: {summary['policies']}",
            f"metrics:  mean_return={summary['mean_return']} win_rate={summary['win_rate']}",
        ],
        as_json,
    )


@wm_app.command("fit")
def wm_fit(
    data: Annotated[Path, typer.Option("--data", exists=True, file_okay=False)],
    out: Annotated[Path, typer.Option("--out")],
    architecture: Annotated[str, typer.Option("--architecture", help="wddq, predictor or joint")] = "wddq",
    condition_state: Annotated[bool, typer.Option("--condition-state", help="Use recorded observation state.")] = False,
    steps: Annotated[int, typer.Option("--steps", min=1)] = 100,
    seq_len: Annotated[int, typer.Option("--seq-len", min=1)] = 16,
    batch_size: Annotated[int, typer.Option("--batch-size", min=1)] = 1,
    lr: Annotated[float, typer.Option("--lr", min=1e-10)] = 3e-4,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    seed: Annotated[int, typer.Option("--seed")] = 0,
    tiny: Annotated[bool, typer.Option("--tiny", help="64x128 smoke model for wiring tests.")] = False,
    codec_checkpoint: Annotated[Path | None, typer.Option("--codec-checkpoint", help="Reuse only a local checkpoint's TAESD weights.")] = None,
    cache: Annotated[Path | None, typer.Option("--cache")] = None,
    max_seconds: Annotated[float | None, typer.Option("--max-seconds", min=0.001, help="Fit budget, checked after each optimizer step.")] = None,
    rollout_steps: Annotated[int, typer.Option("--rollout-steps", min=1, help="Joint autoregressive training horizon.")] = 1,
) -> None:
    """Fit on recorded v2 views and compare a held-out rollout to the recording."""
    import time

    import torch
    from torch.utils.data import default_collate

    from vidyagym.data import VidyaDataset
    from vidyagym.train.wm import (
        IMAGE_BACKENDS, ImageCodec, TransitionWindows, WorldModelTrainer, precompute_latents, world_model,
    )

    if architecture not in IMAGE_BACKENDS:
        raise typer.BadParameter(f"Choose from {list(IMAGE_BACKENDS)}", param_hint="--architecture")
    if (out / "checkpoint").exists():
        raise typer.BadParameter("Use a fresh output directory; checkpoint already exists", param_hint="--out")
    torch.manual_seed(seed)
    ds = VidyaDataset(data)
    if not len(ds):
        raise typer.BadParameter("No recorded episodes in dataset", param_hint="--data")
    hw = (64, 128) if tiny else (256, 512)
    options = dict(dim=64, heads=4, layers=3) if tiny else {}
    if architecture == "joint":
        if rollout_steps > seq_len:
            raise typer.BadParameter("Cannot exceed --seq-len", param_hint="--rollout-steps")
        if not tiny:
            hw = (96, 192)
            options = dict(dim=96, heads=4, layers=2)
        options["rollout_steps"] = rollout_steps
        if max_seconds is None:
            max_seconds = 300.
    elif rollout_steps != 1:
        raise typer.BadParameter("Requires --architecture joint", param_hint="--rollout-steps")
    if tiny and architecture == "wddq":
        options.update(unmasked_layers=1, diffuser_layers=2)
    try:
        if codec_checkpoint is None:
            codec = ImageCodec.from_pretrained(hw, revision="614f76814bbe30edbe2e627ace1c2234c81a2c0e")
        else:
            codec = ImageCodec.from_checkpoint(codec_checkpoint, hw)
        model = world_model(architecture, ds, codec, condition_state=condition_state, **options)
        shards = precompute_latents(ds, codec, cache or out / "cache", device=device, include_reset=True)
        if architecture == "joint":
            train, val = model.windows(ds, cache=shards, length=seq_len)
            model.config.split_digest = train.split_digest
            model.config.clock_source = train.clock_source
        else:
            train, val = (
                TransitionWindows(ds, shards, model.config, split=split, length=seq_len)
                for split in ("train", "val")
            )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    trainer = WorldModelTrainer(model, device=device, lr=lr)
    if getattr(model.config, "predict_outcomes", False) and (not train.terminals or not val.terminals):
        typer.echo("No terminal examples in at least one split. This run cannot validate termination.", err=True)
    started = time.monotonic()
    history = trainer.fit(train, steps=steps, batch_size=batch_size, max_seconds=max_seconds)
    elapsed = time.monotonic() - started
    model.save_pretrained(out / "checkpoint")
    # One deterministic window per held-out episode; never use its targets as inputs.
    first = {}
    for index, (ep_id, _) in enumerate(val.rows):
        first.setdefault(ep_id, index)
    indices = list(first.values())[:8]
    metrics, generated = trainer.evaluate(default_collate([val[i] for i in indices]))
    episode, start = val.rows[indices[0]]
    reference = ds.read_episode(ds.episode_index_by_id(episode), load_video=True, target_hw=hw)
    truth = reference.pixels[start + 1 : start + seq_len + 1, 0]
    if architecture == "joint":
        truth = truth[:int(val[indices[0]]["valid"].sum())]
        generated = generated[:, :len(truth), 0]
    rgb = codec.decode(generated[:1])[0].permute(0, 2, 3, 1).cpu().numpy()
    comparison = np.concatenate((truth, np.rint(rgb * 255).astype(np.uint8)), axis=2)
    video = _write_mp4(out / "comparison.mp4", comparison, fps=round(model.config.video_fps))
    report = {
        "architecture": architecture, "seed": seed, "steps": len(history), "lr": lr, "batch_size": batch_size,
        "device": device, "requested_steps": steps, "fit_seconds": elapsed, "max_seconds": max_seconds,
        "rollout_steps": rollout_steps, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "seq_len": seq_len, "state_dim": model.config.state_dim, "codec": codec.variant,
        "frame_hw": hw, "train_windows": len(train), "val_windows": len(val),
        "train_terminals": train.terminals, "val_terminals": val.terminals,
        "eval_windows": [val.rows[i] for i in indices], "comparison": str(video) if video else None,
        "validation": metrics, "training": history,
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    typer.echo(f"Saved {out / 'checkpoint'} and {out / 'metrics.json'}")
    typer.echo(json.dumps(metrics))


@wm_app.command("train")
def wm_train(
    data: Annotated[Path, typer.Option("--data", help="Path to a VidyaDataset directory.")],
    out: Annotated[Path, typer.Option("--out", help="Output directory for checkpoints & metrics.")] = Path("runs/wm"),
    base_model: Annotated[
        str, typer.Option("--base-model", help="Apache-2.0 Waypoint-1.5 HuggingFace repo id.")
    ] = "Overworld/Waypoint-1.5-1B-360P",
    base_revision: Annotated[str | None, typer.Option("--base-revision", help="Optional HF revision/SHA.")] = None,
    codec: Annotated[
        str, typer.Option("--codec", help="Frozen MIT codec: taehv1_5, taehv1_5_super, or state_only.")
    ] = "taehv1_5",
    codec_revision: Annotated[str | None, typer.Option("--codec-revision", help="Optional TAEHV git revision.")] = None,
    lora_r: Annotated[int, typer.Option("--lora-r", help="LoRA rank (default 8; 0 disables LoRA).")] = 8,
    state_steps: Annotated[int, typer.Option("--state-steps", help="Stage A FlowStateDynamics steps.")] = 600,
    state_seq_len: Annotated[int, typer.Option("--state-seq-len", help="Native-tick sequence length for Stage A.")] = 128,
    lora_steps: Annotated[int, typer.Option("--lora-steps", help="Stage B Waypoint-1.5 LoRA steps.")] = 200,
    seq_len: Annotated[
        int, typer.Option("--seq-len", help="Latent chunks per LoRA sequence (>=24 exercises global pinned layers).")
    ] = 24,
    sf_rollout_steps: Annotated[
        int, typer.Option("--sf-rollout-steps", help="Max multi-step Self-Forcing rollout horizon during Stage B.")
    ] = 6,
    ctx_noise_max: Annotated[
        float, typer.Option("--ctx-noise-max", help="Max prefix noise sigma (0.0 for distilled Waypoint-1.5 §5.2).")
    ] = 0.0,
    train_mode: Annotated[
        str, typer.Option("--train-mode", help="Stage B objective: pso (ICLR 2025 + ADM) or l1 (legacy regression).")
    ] = "pso",
    pso_beta: Annotated[
        float, typer.Option("--pso-beta", help="PSO preference margin temperature beta (ICLR 2025).")
    ] = 2.0,
    adv_weight: Annotated[
        float, typer.Option("--adv-weight", help="ADM 3D latent discriminator generator weight (0 disables GAN).")
    ] = 0.05,
    ema_decay: Annotated[
        float, typer.Option("--ema-decay", help="EMA decay over trainable Stage B adapter/LoRA parameters.")
    ] = 0.99,
    adapter_lr_mult: Annotated[
        float, typer.Option("--adapter-lr-mult", help="LR multiplier for zero-init action/state/dt adapters vs LoRA.")
    ] = 10.0,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Micro-batch size for Stage B.")] = 2,
    grad_accum: Annotated[int, typer.Option("--grad-accum", help="Gradient accumulation steps.")] = 2,
    lr: Annotated[float, typer.Option("--lr", help="Peak Stage B LoRA learning rate (5e-6 for PSO distilled models).")] = 5e-6,
    checkpoint_every: Annotated[
        int, typer.Option("--checkpoint-every", help="Checkpoint & W&B video/image logging interval.")
    ] = 100,
    max_wall_minutes: Annotated[
        float, typer.Option("--max-wall-minutes", help="Strict wall-clock budget cap in minutes.")
    ] = 20.0,
    no_state: Annotated[bool, typer.Option("--no-state", help="Disable FlowStateDynamics & state conditioning.")] = False,
    reward_head: Annotated[
        str, typer.Option("--reward-head", help="Reward/done head: auto, none, state, or video.")
    ] = "auto",
    wandb_project: Annotated[str | None, typer.Option("--wandb-project")] = None,
    wandb_run_name: Annotated[str | None, typer.Option("--wandb-run-name")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Resolve and print config without loading weights.")] = False,
    as_json: JsonFlag = False,
) -> None:
    """Fine-tune Waypoint-1.5 + LoRA + Kyutai SCWM state dynamics on any `VidyaDataset`."""
    from vidyagym.data import VidyaDataset
    from vidyagym.train.wm import WaypointTrainer, WaypointWorldModel

    ds = VidyaDataset(data)
    try:
        cfg = resolve_wm_config(
            ds,
            base_model=base_model,
            base_revision=base_revision,
            codec=codec,
            codec_revision=codec_revision,
            lora_r=lora_r,
            no_state=no_state,
            reward_head=reward_head,
        )
        cfg.sf_rollout_steps = max(int(sf_rollout_steps), 1)
        cfg.ctx_noise_max = max(float(ctx_noise_max), 0.0)
        if train_mode not in ("pso", "l1"):
            raise ValueError(f"Unsupported --train-mode {train_mode!r}; choose from ('pso', 'l1')")
        cfg.train_mode = str(train_mode)
        cfg.pso_beta = max(float(pso_beta), 0.1)
        cfg.adv_weight = max(float(adv_weight), 0.0)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if dry_run:
        info = _config_summary(cfg, ds)
        info["dry_run"] = True
        info["state_steps"] = 0 if not cfg.use_state_dynamics else state_steps
        info["lora_steps"] = lora_steps
        emit(
            info,
            [
                f"dry_run:  env={info['env_id']} frame_hw={info['frame_hw']} grid_hw={info['grid_hw']}",
                f"timing:   video_fps={info['video_fps']} decision_hz={info['decision_hz']} measured_fps={info['measured_fps']}",
                f"heads:    state_dim={info['state_dim']} state_dynamics={info['use_state_dynamics']} reward_head={info['reward_head_type']}",
                f"agents:   n_agents={info['n_agents']} ({info['agent_ids']})",
            ],
            as_json,
        )
        return

    model = WaypointWorldModel(cfg, load_base=(codec != "state_only"), load_codec=True)
    trainer = WaypointTrainer(
        model,
        dataset=ds,
        out_dir=out,
        state_steps=0 if not cfg.use_state_dynamics else state_steps,
        state_seq_len=state_seq_len,
        lora_steps=lora_steps,
        lora_batch_size=batch_size,
        lora_grad_accum=grad_accum,
        lora_seq_len=seq_len,
        lora_lr=lr,
        adapter_lr_mult=adapter_lr_mult,
        ema_decay=ema_decay,
        checkpoint_every=checkpoint_every,
        max_wall_minutes=max_wall_minutes,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
    )
    summary = trainer.fit()
    emit(
        summary,
        [
            f"checkpoint: {summary['checkpoint']} ({summary['trainable_params']:,} trainable / {summary['total_params']:,} total, {summary['wall_s']}s)",
            f"metrics:    {summary['metrics']}",
        ],
        as_json,
    )


@wm_app.command("eval")
def wm_eval(
    data: Annotated[Path, typer.Option("--data", help="Path to a VidyaDataset directory.")],
    out: Annotated[Path, typer.Option("--out", help="Output directory for strips, MP4s, and eval_summary.json.")] = Path(
        "runs/wm_eval"
    ),
    checkpoint: Annotated[
        str | None, typer.Option("--checkpoint", help="Adapter directory or HF Hub repo id (omit for frozen base).")
    ] = None,
    base_model: Annotated[
        str, typer.Option("--base-model", help="Frozen Waypoint-1.5 repo id when --checkpoint is omitted.")
    ] = "Overworld/Waypoint-1.5-1B-360P",
    base_revision: Annotated[str | None, typer.Option("--base-revision")] = None,
    codec: Annotated[str, typer.Option("--codec")] = "taehv1_5",
    codec_revision: Annotated[str | None, typer.Option("--codec-revision")] = None,
    split: Annotated[str, typer.Option("--split", help="Dataset split to evaluate: val or train.")] = "val",
    episodes: Annotated[int, typer.Option("--episodes", help="Max episodes to evaluate.")] = 3,
    ctx_chunks: Annotated[int, typer.Option("--ctx-chunks", help="Prefix context chunks.")] = 4,
    horizon_seconds: Annotated[float, typer.Option("--horizon-seconds", help="Open-loop rollout duration in seconds.")] = 2.0,
    rollout_chunks: Annotated[
        int | None, typer.Option("--rollout-chunks", help="Explicit number of chunks to roll out (overrides --horizon-seconds).")
    ] = None,
    state_source: Annotated[
        str, typer.Option("--state-source", help="State conditioning mode: auto, none, supplied, or predicted.")
    ] = "auto",
    no_state: Annotated[bool, typer.Option("--no-state")] = False,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    as_json: JsonFlag = False,
) -> None:
    """Evaluate a frozen Waypoint-1.5 base model or fine-tuned adapter on held-out episodes."""
    import torch

    from vidyagym.data import VidyaDataset
    from vidyagym.train.wm import evaluate_state_rollout, evaluate_waypoint_rollout

    ds = VidyaDataset(data)
    target_indices = [i for i, m in enumerate(ds.episodes) if m.get("split", "train") == split]
    if not target_indices:
        raise typer.BadParameter(f"No episodes found for split={split!r} in {data}")
    target_indices = target_indices[: max(int(episodes), 1)]

    if dry_run:
        cfg = resolve_wm_config(
            ds,
            base_model=base_model,
            base_revision=base_revision,
            codec=codec,
            codec_revision=codec_revision,
            lora_r=0,
            no_state=no_state,
            reward_head="none" if no_state else "auto",
        )
        info = _config_summary(cfg, ds)
        info.update({"dry_run": True, "split": split, "eval_episodes": len(target_indices), "checkpoint": checkpoint})
        emit(info, [f"dry_run eval: split={split} episodes={len(target_indices)} frame_hw={info['frame_hw']}"], as_json)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = _load_eval_model(
        ds=ds,
        checkpoint=checkpoint,
        base_model=base_model,
        base_revision=base_revision,
        codec=codec,
        codec_revision=codec_revision,
        no_state=no_state,
        device=device,
    )

    resolved_state_src = state_source
    if resolved_state_src == "auto":
        resolved_state_src = "predicted" if (not no_state and model.state_dynamics is not None) else "none"

    vid_fps = float(ds.info.get("measured_fps") or ds.info.get("video_fps") or ds.info.get("fps") or 60.0)
    chunk_s = float(cfg.temporal_chunk) / max(vid_fps, 1.0)
    n_rollout = int(rollout_chunks) if rollout_chunks is not None else max(1, int(round(float(horizon_seconds) / chunk_s)))

    out.mkdir(parents=True, exist_ok=True)
    per_ep: list[dict[str, Any]] = []
    for k, list_idx in enumerate(target_indices):
        stored_id = int(ds.episodes[list_idx]["episode_idx"])
        ev = evaluate_waypoint_rollout(
            model,
            ds,
            ep_idx=list_idx,
            ctx_chunks=ctx_chunks,
            rollout_chunks=n_rollout,
            state_source=resolved_state_src,
            seed=seed + k,
            device=device,
        )
        strip_path = _write_png(out / f"ep_{stored_id:06d}_gt_vs_pred.png", ev["strip"])
        mp4_path = _write_mp4(
            out / f"ep_{stored_id:06d}_gt_vs_pred.mp4",
            ev["sbs_video"],
            fps=min(int(round(vid_fps)), 60),
        )
        row: dict[str, Any] = {
            "episode_idx": stored_id,
            "psnr_db": round(float(ev["psnr_db"]), 3),
            "psnr_by_chunk": ev["psnr_by_chunk"],
            "l1": round(float(ev["l1"]), 4),
            "fps": round(float(ev["fps"]), 2),
            "gen_frames": int(ev["gen_frames"]),
            "strip": str(strip_path),
            "mp4": str(mp4_path) if mp4_path else None,
        }
        if model.state_dynamics is not None and resolved_state_src != "none":
            row["state_eval"] = evaluate_state_rollout(model, ds, ep_idx=list_idx, device=device)
        per_ep.append(row)

    summary = {
        "split": split,
        "checkpoint": checkpoint or base_model,
        "state_source": resolved_state_src,
        "frame_hw": list(cfg.frame_hw),
        "video_fps": vid_fps,
        "rollout_chunks": n_rollout,
        "mean_psnr_db": round(float(np.mean([r["psnr_db"] for r in per_ep])), 3),
        "mean_l1": round(float(np.mean([r["l1"] for r in per_ep])), 4),
        "mean_fps": round(float(np.mean([r["fps"] for r in per_ep])), 2),
        "episodes": per_ep,
    }
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    emit(
        summary,
        [
            f"eval ({split}): mean_psnr={summary['mean_psnr_db']} dB, mean_l1={summary['mean_l1']}, mean_fps={summary['mean_fps']}",
            f"artifacts: {out}",
        ],
        as_json,
    )


@wm_app.command("rollout")
def wm_rollout(
    data: Annotated[Path, typer.Option("--data", help="Path to a VidyaDataset directory.")],
    out: Annotated[Path, typer.Option("--out", help="Output directory for rollout video & strip.")] = Path(
        "runs/wm_rollout"
    ),
    checkpoint: Annotated[
        str | None, typer.Option("--checkpoint", help="Adapter directory or HF Hub repo id (omit for frozen base).")
    ] = None,
    base_model: Annotated[str, typer.Option("--base-model")] = "Overworld/Waypoint-1.5-1B-360P",
    base_revision: Annotated[str | None, typer.Option("--base-revision")] = None,
    codec: Annotated[str, typer.Option("--codec")] = "taehv1_5",
    codec_revision: Annotated[str | None, typer.Option("--codec-revision")] = None,
    episode: Annotated[int | None, typer.Option("--episode", help="Stored episode_idx (default: first val or ep 0).")] = None,
    ctx_chunks: Annotated[int, typer.Option("--ctx-chunks")] = 4,
    horizon_seconds: Annotated[float, typer.Option("--horizon-seconds")] = 2.0,
    rollout_chunks: Annotated[
        int | None, typer.Option("--rollout-chunks", help="Explicit number of chunks to roll out (overrides --horizon-seconds).")
    ] = None,
    state_source: Annotated[str, typer.Option("--state-source")] = "auto",
    counterfactual: Annotated[
        str, typer.Option("--counterfactual", help="Counterfactual mode: none, idle, yaw_lr, or move_fb.")
    ] = "none",
    no_state: Annotated[bool, typer.Option("--no-state")] = False,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    as_json: JsonFlag = False,
) -> None:
    """Run a deterministic rollout or paired counterfactual rollout from identical prefix + noise."""
    import torch

    from vidyagym.data import VidyaDataset
    from vidyagym.train.wm import evaluate_counterfactual_rollout, evaluate_waypoint_rollout

    ds = VidyaDataset(data)
    if episode is not None:
        list_idx = ds.episode_index_by_id(episode)
    else:
        val_eps = [i for i, m in enumerate(ds.episodes) if m.get("split") == "val"]
        list_idx = val_eps[0] if val_eps else 0
    stored_id = int(ds.episodes[list_idx]["episode_idx"])

    if counterfactual not in ("none", "idle", "yaw_lr", "move_fb"):
        raise typer.BadParameter(f"Unsupported --counterfactual {counterfactual!r}; choose from none, idle, yaw_lr, move_fb")

    if dry_run:
        cfg = resolve_wm_config(
            ds,
            base_model=base_model,
            base_revision=base_revision,
            codec=codec,
            codec_revision=codec_revision,
            lora_r=0,
            no_state=no_state,
            reward_head="none" if no_state else "auto",
        )
        info = _config_summary(cfg, ds)
        info.update({"dry_run": True, "episode_idx": stored_id, "counterfactual": counterfactual})
        emit(info, [f"dry_run rollout: episode={stored_id} counterfactual={counterfactual}"], as_json)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = _load_eval_model(
        ds=ds,
        checkpoint=checkpoint,
        base_model=base_model,
        base_revision=base_revision,
        codec=codec,
        codec_revision=codec_revision,
        no_state=no_state,
        device=device,
    )
    resolved_state_src = state_source
    if resolved_state_src == "auto":
        resolved_state_src = "predicted" if (not no_state and model.state_dynamics is not None) else "none"

    vid_fps = float(ds.info.get("measured_fps") or ds.info.get("video_fps") or ds.info.get("fps") or 60.0)
    chunk_s = float(cfg.temporal_chunk) / max(vid_fps, 1.0)
    n_rollout = int(rollout_chunks) if rollout_chunks is not None else max(1, int(round(float(horizon_seconds) / chunk_s)))
    out.mkdir(parents=True, exist_ok=True)

    if counterfactual != "none":
        actions_a, actions_b = _build_counterfactual_actions(cfg, counterfactual, rollout_chunks=n_rollout)
        cf = evaluate_counterfactual_rollout(
            model,
            ds,
            ep_idx=list_idx,
            actions_a=actions_a,
            actions_b=actions_b,
            ctx_chunks=ctx_chunks,
            rollout_chunks=n_rollout,
            state_source=resolved_state_src,
            seed=seed,
            device=device,
        )
        strip_path = _write_png(out / f"ep_{stored_id:06d}_cf_{counterfactual}_strip.png", cf["strip"])
        mp4_path = _write_mp4(
            out / f"ep_{stored_id:06d}_cf_{counterfactual}.mp4",
            cf["sbs_video"],
            fps=min(int(round(vid_fps)), 60),
        )
        result = {
            "episode_idx": stored_id,
            "counterfactual": counterfactual,
            "diff_l1": round(float(cf["diff_l1"]), 4),
            "max_frame_diff_l1": round(float(cf["max_frame_diff_l1"]), 4),
            "onset_frame": int(cf["onset_frame"]),
            "l1_per_frame": cf["l1_per_frame"],
            "a_psnr_vs_gt": round(float(cf["a_psnr_vs_gt"]), 3),
            "b_psnr_vs_gt": round(float(cf["b_psnr_vs_gt"]), 3),
            "strip": str(strip_path),
            "mp4": str(mp4_path) if mp4_path else None,
        }
        (out / f"cf_{counterfactual}_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        emit(
            result,
            [
                f"counterfactual ({counterfactual}): diff_l1={result['diff_l1']} max={result['max_frame_diff_l1']} onset_frame={result['onset_frame']}",
                f"strip: {result['strip']}",
                f"mp4:   {result['mp4']}",
            ],
            as_json,
        )
        return

    ev = evaluate_waypoint_rollout(
        model,
        ds,
        ep_idx=list_idx,
        ctx_chunks=ctx_chunks,
        rollout_chunks=n_rollout,
        state_source=resolved_state_src,
        seed=seed,
        device=device,
    )
    strip_path = _write_png(out / f"ep_{stored_id:06d}_rollout_strip.png", ev["strip"])
    mp4_path = _write_mp4(
        out / f"ep_{stored_id:06d}_rollout.mp4",
        ev["sbs_video"],
        fps=min(int(round(vid_fps)), 60),
    )
    result = {
        "episode_idx": stored_id,
        "psnr_db": round(float(ev["psnr_db"]), 3),
        "psnr_by_chunk": ev["psnr_by_chunk"],
        "l1": round(float(ev["l1"]), 4),
        "fps": round(float(ev["fps"]), 2),
        "gen_frames": int(ev["gen_frames"]),
        "strip": str(strip_path),
        "mp4": str(mp4_path) if mp4_path else None,
    }
    (out / "rollout_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    emit(
        result,
        [
            f"rollout ep={stored_id}: psnr={result['psnr_db']} dB, l1={result['l1']}, fps={result['fps']}",
            f"strip: {result['strip']}",
            f"mp4:   {result['mp4']}",
        ],
        as_json,
    )


def validate_adapter_bundle(checkpoint: Path) -> None:
    """Validate that a checkpoint directory is a clean, lightweight HF adapter bundle before upload."""
    if not checkpoint.is_dir():
        raise ValueError(f"Checkpoint path is not a directory: {checkpoint}")
    required = ["config.json", "adapter_model.safetensors"]
    for name in required:
        if not (checkpoint / name).is_file():
            raise ValueError(f"Adapter bundle missing required file {name!r} in {checkpoint}")
    if (checkpoint / "latents").exists():
        raise ValueError(f"Refusing to push directory containing `latents/` cache: {checkpoint}")
    bad_videos = list(checkpoint.rglob("*.mp4"))
    if bad_videos:
        raise ValueError(f"Refusing to push directory containing MP4 files (e.g. {bad_videos[0].name}): {checkpoint}")


@wm_app.command("push")
def wm_push(
    checkpoint: Annotated[Path, typer.Argument(help="Saved WaypointWorldModel adapter directory.")],
    repo_id: Annotated[str, typer.Option("--repo-id", help="HuggingFace Hub repo id, e.g. vidyagym/ror2-waypoint-lora.")],
    private: Annotated[bool, typer.Option("--private")] = False,
) -> None:
    """Validate and upload a lightweight (~40-60 MB) Waypoint-1.5 LoRA + SCWM adapter to HuggingFace Hub."""
    from huggingface_hub import HfApi

    try:
        validate_adapter_bundle(checkpoint)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    api = HfApi()
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    url = api.upload_folder(folder_path=str(checkpoint), repo_id=repo_id)
    typer.echo(f"Pushed adapter to {url}")
