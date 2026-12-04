"""Train a Stable-Baselines3 PPO policy on CS2 (`cs2/aim`) on a Modal NVIDIA L4 sandbox.

Provisions a Modal L4 sandbox, uploads the local `vidyagym-cs2` package, installs `vidyagym[train]`
(`torch` + `stable-baselines3` + `sb3-contrib`), runs `vidyagym train`, syncs checkpoints and
telemetry (`status.json`, `metrics.jsonl`, `best_model.zip`, `last_model.zip`) back locally, and
always tears down the GPU sandbox in a `finally` block.

Usage:
    uv run python examples/deploy/train_cs2_aim.py --steps 512 --n-steps 128 --batch-size 64
"""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from vidyagym.deploy.config import ClusterSpec, load_cluster_spec
from vidyagym.deploy.providers.modal_provider import ModalProvider

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "vidyagym" / "deploy" / "configs" / "modal-l4-dev.yaml"
DEFAULT_PKG = Path(__file__).resolve().parents[2] / "examples" / "cs2_auto/vidyagym-cs2"
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "examples" / "cs2_auto/train_run"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Stable-Baselines3 PPO model on CS2 on Modal L4."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cluster", default="modal-cs2-train")
    parser.add_argument("--pkg", type=Path, default=DEFAULT_PKG)
    parser.add_argument("--env", default="cs2/aim")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--obs-mode", default="both")
    parser.add_argument("--arch", default="impala_cnn")
    parser.add_argument("--algo", default="auto")
    parser.add_argument("--frame", default="128x128")
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=128)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--baseline-episodes", type=int, default=1)
    parser.add_argument("--teacher", default=None)
    parser.add_argument("--bc-episodes", type=int, default=None)
    parser.add_argument("--bc-top-pct", type=float, default=0.5)
    parser.add_argument("--bc-epochs", type=int, default=10)
    parser.add_argument("--critic-warmup-steps", type=int, default=None)
    parser.add_argument("--kl-coef", type=float, default=None)
    parser.add_argument("--timescale", default="auto")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--record-videos", action="store_true")
    parser.add_argument("--videos-only", action="store_true", help="Skip training and record teacher.mp4 + policy.mp4 from existing --out checkpoints.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--keep-alive", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pkg_local = args.pkg.expanduser().resolve()
    if not pkg_local.is_dir():
        raise SystemExit(f"Package directory not found: {pkg_local}")
    out_local = args.out.expanduser().resolve()
    out_local.mkdir(parents=True, exist_ok=True)

    base: ClusterSpec = load_cluster_spec(args.config)
    autostop = base.autostop.model_copy(update={"idle_minutes": 60})
    spec = base.model_copy(update={"name": args.cluster, "autostop": autostop})
    provider = ModalProvider()

    remote_ws = "/tmp/cs2-train-ws"
    remote_pkg = f"{remote_ws}/vidyagym-cs2"
    remote_out = f"{remote_ws}/train_run"

    print(f"[train_cs2_aim] provisioning Modal sandbox {spec.name!r} ({spec.accelerators})...", flush=True)
    provider.up(spec)

    rc = 1
    try:
        provider.rsync(
            spec.name,
            str(pkg_local),
            remote_pkg,
            direction="up",
            excludes=("__pycache__", ".pytest_cache", ".git"),
        )
        if args.videos_only:
            provider.rsync(
                spec.name,
                str(out_local),
                remote_out,
                direction="up",
                excludes=("*.mp4",),
            )
        train_cmd = [
            "vidyagym",
            "train",
            args.env,
            "--steps",
            str(args.steps),
            "--obs-mode",
            args.obs_mode,
            "--arch",
            args.arch,
            "--algo",
            args.algo,
            "--frame",
            args.frame,
            "--n-steps",
            str(args.n_steps),
            "--batch-size",
            str(args.batch_size),
            "--eval-every",
            str(args.eval_every),
            "--eval-episodes",
            str(args.eval_episodes),
            "--baseline-episodes",
            str(args.baseline_episodes),
            "--timescale",
            str(args.timescale),
            "--device",
            args.device,
            "--out",
            remote_out,
        ]
        if args.teacher is not None:
            train_cmd.extend(["--teacher", str(args.teacher)])
        if args.bc_episodes is not None:
            train_cmd.extend(["--bc-episodes", str(args.bc_episodes)])
        if args.bc_top_pct is not None and args.teacher is not None:
            train_cmd.extend(["--bc-top-pct", str(args.bc_top_pct)])
        if args.bc_epochs is not None and args.teacher is not None:
            train_cmd.extend(["--bc-epochs", str(args.bc_epochs)])
        if args.critic_warmup_steps is not None:
            train_cmd.extend(["--critic-warmup-steps", str(args.critic_warmup_steps)])
        if args.kl_coef is not None:
            train_cmd.extend(["--kl-coef", str(args.kl_coef)])
        quoted_train = " ".join(shlex.quote(a) for a in train_cmd)
        script_lines = [
            "set -euo pipefail",
            'export PATH="$HOME/.local/bin:/root/vidyagym-venv/bin:$PATH"',
            '[ -f "$HOME/.vidyagym-infra/env.sh" ] && source "$HOME/.vidyagym-infra/env.sh"',
            f"mkdir -p {shlex.quote(remote_out)}",
            f"cd {shlex.quote(remote_ws)}",
            'echo "=== 1. Ensure torch + stable-baselines3 + sb3-contrib + install vidyagym-cs2 ==="',
            'uv pip install --python /root/vidyagym-venv/bin/python "torch>=2.2" "stable-baselines3>=2.4" "sb3-contrib>=2.4" >/dev/null',
            'CS2_DIR="$HOME/.local/share/Steam/steamapps/common/Counter-Strike Global Offensive"',
            'WS_DIR="$HOME/.local/share/Steam/steamapps/workshop/content/730/3070244462"',
            'if [ ! -f "$CS2_DIR/game/csgo/maps/aim_botz.vpk" ] && [ -f "$WS_DIR/3070244462_dir.vpk" ]; then',
            '  echo "[sandbox] restoring aim_botz addon from Steam workshop cache..."',
            '  uv pip install --python /root/vidyagym-venv/bin/python vpk >/dev/null 2>&1 || true',
            '  /root/vidyagym-venv/bin/python -c "'
            'import os, shutil, vpk; '
            'ws=os.path.expanduser(\\"~/.local/share/Steam/steamapps/workshop/content/730/3070244462/3070244462_dir.vpk\\"); '
            'cs2=os.path.expanduser(\\"~/.local/share/Steam/steamapps/common/Counter-Strike Global Offensive/game\\"); '
            'addon=os.path.join(cs2, \\"csgo_addons/aim_botz\\"); '
            'pak=vpk.open(ws); '
            '[os.makedirs(os.path.dirname(os.path.join(addon, p)), exist_ok=True) or open(os.path.join(addon, p), \\"wb\\").write(pak[p].read()) for p in pak]; '
            'm=os.path.join(addon, \\"maps/aim_botz.vpk\\"); '
            'os.path.isfile(m) and shutil.copy2(m, os.path.join(cs2, \\"csgo/maps/aim_botz.vpk\\"))'
            '"',
            'fi',
            'rm -f "$CS2_DIR"/game/csgo/cfg/gamestate_integration_*.cfg',
            "vidyagym install vidyagym-cs2 --json >/dev/null",
        ]
        if not args.videos_only:
            script_lines.extend(
                [
                    'echo "=== 2. Running vidyagym train on GPU ==="',
                    quoted_train,
                    'echo "=== 3. Final status ==="',
                    f"vidyagym train-status {shlex.quote(remote_out)} --json",
                ]
            )
        if args.record_videos or args.videos_only:
            script_lines.extend(
                [
                    'echo "=== 4. Recording teacher.mp4 and policy.mp4 ==="',
                    'command -v ffmpeg >/dev/null 2>&1 || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg >/dev/null 2>&1 || true)',
                    f"cat > {shlex.quote(remote_ws)}/record_videos.py <<'PYEOF'",
                    "import json, os, re, shutil, signal, subprocess, sys, time",
                    "from pathlib import Path",
                    "import numpy as np",
                    "import vidyagym",
                    "from vidyagym.train.bc import load_teacher, _unwrap_action_adapter, _unwrap_obs_adapter",
                    "from vidyagym.train.schema import TrainConfig, resolve_model_schema",
                    "from vidyagym.train.wrappers import wrap_for_sb3",
                    "from vidyagym.train.extractors import require_train_deps",
                    "from vidyagym.train.runner import _select_algo_class",
                    "",
                    f"ENV_ID = {args.env!r}",
                    f"OUT_DIR = Path({remote_out!r})",
                    f"OBS_MODE = {args.obs_mode!r}",
                    f"FRAME = {args.frame!r}",
                    f"TEACHER_SPEC = {(args.teacher or 'auto')!r}",
                    f"DEVICE = {args.device!r}",
                    "",
                    "def _find_window_geom():",
                    "    disp = os.environ.get('DISPLAY', ':99')",
                    "    env = {**os.environ, 'DISPLAY': disp}",
                    "    try:",
                    "        wids = subprocess.check_output(['xdotool', 'search', '--onlyvisible', '--name', '.'], env=env, text=True, stderr=subprocess.DEVNULL).split()",
                    "        best = None",
                    "        for wid in wids:",
                    "            g = subprocess.check_output(['xdotool', 'getwindowgeometry', '--shell', wid], env=env, text=True, stderr=subprocess.DEVNULL)",
                    "            kv = dict(line.split('=', 1) for line in g.splitlines() if '=' in line)",
                    "            w, h, x, y = int(kv.get('WIDTH', 0)), int(kv.get('HEIGHT', 0)), int(kv.get('X', 0)), int(kv.get('Y', 0))",
                    "            if w >= 640 and h >= 360 and (w, h) != (1920, 1080):",
                    "                if best is None or w * h > best[0]:",
                    "                    best = (w * h, f'{w}x{h}', f'{max(0, x)},{max(0, y)}')",
                    "        if best is not None:",
                    "            return disp, best[1], best[2]",
                    "    except Exception:",
                    "        pass",
                    "    return disp, '1280x720', '320,180'",
                    "",
                    "def _start_ffmpeg(mp4_path: Path):",
                    "    ff = shutil.which('ffmpeg')",
                    "    if not ff:",
                    "        print('[record] WARNING: ffmpeg not found; skipping x11grab', flush=True)",
                    "        return None",
                    "    disp, size, offset = _find_window_geom()",
                    "    cmd = [",
                    "        ff, '-y', '-hide_banner', '-loglevel', 'error',",
                    "        '-f', 'x11grab', '-framerate', '24', '-video_size', size,",
                    "        '-i', f'{disp}+{offset}',",
                    "        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '22',",
                    "        '-pix_fmt', 'yuv420p', '-movflags', '+faststart',",
                    "        str(mp4_path),",
                    "    ]",
                    "    print(f'[record] starting ffmpeg x11grab ({size} @ {disp}+{offset}) -> {mp4_path.name}', flush=True)",
                    "    return subprocess.Popen(cmd, stdin=subprocess.PIPE)",
                    "",
                    "def _stop_ffmpeg(proc):",
                    "    if proc is None:",
                    "        return",
                    "    try:",
                    "        if proc.stdin:",
                    "            proc.stdin.write(b'q')",
                    "            proc.stdin.flush()",
                    "        proc.wait(timeout=15)",
                    "    except Exception:",
                    "        proc.send_signal(signal.SIGINT)",
                    "        try:",
                    "            proc.wait(timeout=10)",
                    "        except Exception:",
                    "            proc.kill()",
                    "",
                    "def main():",
                    "    torch, sb3, sb3_contrib = require_train_deps()",
                    "    raw_env = vidyagym.make(ENV_ID, frame=FRAME)",
                    "    env = wrap_for_sb3(raw_env, obs_mode=OBS_MODE)",
                    "    schema = resolve_model_schema('auto', obs_space=env.observation_space, has_action_mask=env.has_masking)",
                    "    adapter = _unwrap_action_adapter(env)",
                    "    obs_adapter = _unwrap_obs_adapter(env)",
                    "    try:",
                    "        # 1. Record Teacher episode",
                    "        teacher = load_teacher(TEACHER_SPEC, ENV_ID, env)",
                    "        obs, info = env.reset(seed=777)",
                    "        if hasattr(teacher, 'reset'):",
                    "            try: teacher.reset()",
                    "            except TypeError: teacher.reset(info)",
                    "        proc = _start_ffmpeg(OUT_DIR / 'teacher.mp4')",
                    "        ep_ret, steps = 0.0, 0",
                    "        done = False",
                    "        while not done:",
                    "            t_obs = getattr(obs_adapter, '_last_raw_obs', obs) if obs_adapter is not None else obs",
                    "            raw_act = teacher(t_obs, info if isinstance(info, dict) else {}, env.unwrapped)",
                    "            sb3_act = adapter.encode_action(raw_act) if adapter is not None else raw_act",
                    "            obs, r, term, trunc, info = env.step(sb3_act)",
                    "            ep_ret += float(r)",
                    "            steps += 1",
                    "            done = bool(term or trunc)",
                    "        _stop_ffmpeg(proc)",
                    "        t_kills = float((info or {}).get('metrics', {}).get('kills', 0.0))",
                    "        print(f'[record] teacher.mp4 done: steps={steps} return={ep_ret:.3f} kills={t_kills:.0f}', flush=True)",
                    "",
                    "        # 2. Record Trained Student Policy episode",
                    "        ckpt = OUT_DIR / 'best_model.zip'",
                    "        if not ckpt.is_file():",
                    "            ckpt = OUT_DIR / 'last_model.zip'",
                    "        if ckpt.is_file():",
                    "            status = json.loads((OUT_DIR / 'status.json').read_text()) if (OUT_DIR / 'status.json').is_file() else {}",
                    "            algo_name = status.get('algo', schema.algo)",
                    "            algo_cls = _select_algo_class(algo_name, sb3, sb3_contrib)",
                    "            model = algo_cls.load(str(ckpt), device=DEVICE)",
                    "            obs, info = env.reset(seed=777)",
                    "            proc = _start_ffmpeg(OUT_DIR / 'policy.mp4')",
                    "            ep_ret, steps = 0.0, 0",
                    "            lstm_states = None",
                    "            ep_start = np.ones((1,), dtype=bool)",
                    "            done = False",
                    "            while not done:",
                    "                if algo_name == 'maskable_ppo':",
                    "                    action, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())",
                    "                elif algo_name == 'recurrent_ppo':",
                    "                    action, lstm_states = model.predict(obs, state=lstm_states, episode_start=ep_start, deterministic=True)",
                    "                    ep_start = np.zeros((1,), dtype=bool)",
                    "                else:",
                    "                    action, _ = model.predict(obs, deterministic=True)",
                    "                obs, r, term, trunc, info = env.step(action)",
                    "                ep_ret += float(r)",
                    "                steps += 1",
                    "                done = bool(term or trunc)",
                    "            _stop_ffmpeg(proc)",
                    "            p_kills = float((info or {}).get('metrics', {}).get('kills', 0.0))",
                    "            print(f'[record] policy.mp4 ({ckpt.name}) done: steps={steps} return={ep_ret:.3f} kills={p_kills:.0f}', flush=True)",
                    "        else:",
                    "            print('[record] WARNING: no model checkpoint found', flush=True)",
                    "    finally:",
                    "        env.close()",
                    "",
                    "if __name__ == '__main__':",
                    "    main()",
                    "PYEOF",
                    f"/root/vidyagym-venv/bin/python {shlex.quote(remote_ws)}/record_videos.py",
                ]
            )
        script_lines.append("vidyagym host stop --all || true")
        script = "\n".join(script_lines)
        res = provider.launch_job(spec.name, script, capture_output=False)
        rc = int(res.exit_code)
        print(f"[train_cs2_aim] exited with code {rc}", flush=True)
        provider.rsync(spec.name, remote_out, str(out_local), direction="down")
    finally:
        if args.keep_alive:
            print(f"[train_cs2_aim] --keep-alive set; tear down with: uv run vidyagym deploy down {spec.name} --yes")
        else:
            print(f"[train_cs2_aim] tearing down Modal sandbox {spec.name!r}...", flush=True)
            provider.down(spec.name)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
