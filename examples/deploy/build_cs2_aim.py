"""End-to-end fresh CS2 flat-ground aim-training build on a Modal NVIDIA L4 sandbox.

Provisions a fresh Modal L4 sandbox with the local `/Users/shyam/Code/vidyagym` checkout,
runs the single unified `vidyagym build` pipeline (`build -> verify -> audit -> package`),
backs up the workspace to the Modal volume, pulls the built package + visual critic contact
sheets locally, and always tears down the GPU sandbox in a `finally` block.

Usage:
    # Requires CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY in your shell environment.
    uv run python examples/deploy/build_cs2_aim.py

    # Optional overrides:
    uv run python examples/deploy/build_cs2_aim.py --timeout 60m --no-audit
    uv run python examples/deploy/build_cs2_aim.py --out /Users/shyam/Code/vidyagym/examples/cs2
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

from vidyagym.deploy.config import ClusterSpec, load_cluster_spec
from vidyagym.deploy.providers.modal_provider import ModalProvider

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "vidyagym" / "deploy" / "configs" / "modal-l4-dev.yaml"
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "examples" / "cs2"
DEFAULT_PROMPT = (
    "Counter-Strike 2 aim-training environment on the aim_botz map. "
    "Place the player and stationary respawning bots on open ground with completely unobstructed "
    "line-of-sight (no walls, ledges, or railings between player and bots — full bot bodies clearly visible). "
    "Bots must spawn and respawn at randomized positions across the open area in front of the player's starting "
    "view (varied angles and distances every episode and every respawn — never reusing the same fixed spots), "
    "and the agent aims and kills as many bots as possible within a fixed episode time limit."
)


def _claude_auth_env() -> dict[str, str]:
    env: dict[str, str] = {"IS_SANDBOX": "1"}
    for key in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    if "CLAUDE_CODE_OAUTH_TOKEN" not in env and "ANTHROPIC_API_KEY" not in env:
        raise SystemExit(
            "Error: set CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY before running."
        )
    return env


def _build_remote_script(
    *,
    prompt: str,
    remote_ws: str,
    volume_backup: str,
    harness: str,
    timeout: str,
    max_repairs: int,
    audit: bool,
    max_budget_usd: float | None,
) -> str:
    cmd = [
        "vidyagym",
        "build",
        prompt,
        "--dir",
        remote_ws,
        "--harness",
        harness,
        "--audit" if audit else "--no-audit",
        "--max-repairs",
        str(max_repairs),
        "--timeout",
        timeout,
    ]
    if max_budget_usd is not None:
        cmd.extend(["--max-budget-usd", str(max_budget_usd)])

    quoted_cmd = " ".join(shlex.quote(arg) for arg in cmd)
    return "\n".join(
        [
            "set -euo pipefail",
            'export PATH="$HOME/.local/bin:/root/vidyagym-venv/bin:$PATH"',
            '[ -f "$HOME/.vidyagym-infra/env.sh" ] && source "$HOME/.vidyagym-infra/env.sh"',
            # Ensure Claude Code CLI is available inside the sandbox
            'if ! command -v claude >/dev/null 2>&1; then',
            '  echo "[sandbox] installing Claude Code CLI..."',
            '  curl -fsSL https://claude.ai/install.sh | bash',
            '  export PATH="$HOME/.local/bin:$PATH"',
            "fi",
            # Fresh workspace + clean leftover CS2 runtime files
            f"rm -rf {shlex.quote(remote_ws)} && mkdir -p {shlex.quote(remote_ws)}",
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
            'rm -f "$CS2_DIR"/game/csgo/cfg/vg_*.cfg '
            '"$CS2_DIR"/game/csgo/cfg/gamestate_integration_*.cfg '
            '"$CS2_DIR"/game/csgo/console.log',
            # Wait briefly for Steam Offline Mode + Xorg display to be ready
            'echo "[sandbox] starting unified vidyagym build..."',
            "set +e",
            quoted_cmd,
            "BUILD_RC=$?",
            "set -e",
            # Persist a backup copy on the Modal Volume regardless of exit code
            f"rm -rf {shlex.quote(volume_backup)} && mkdir -p {shlex.quote(volume_backup)}",
            f"cp -a {shlex.quote(remote_ws)}/. {shlex.quote(volume_backup)}/ || true",
            'exit "$BUILD_RC"',
        ]
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a fresh CS2 flat-ground aim-training build on Modal L4."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cluster", default="modal-cs2-aim")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--harness", default="claude")
    parser.add_argument("--timeout", default="60m")
    parser.add_argument("--idle-minutes", type=int, default=90)
    parser.add_argument("--max-repairs", type=int, default=3)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--audit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--keep-alive",
        action="store_true",
        help="Do not tear down the Modal sandbox on exit (remember to stop it manually!).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    auth_env = _claude_auth_env()

    base: ClusterSpec = load_cluster_spec(args.config)
    spec = base.model_copy(
        update={
            "name": args.cluster,
            "autostop": base.autostop.model_copy(
                update={"idle_minutes": args.idle_minutes, "down": True}
            ),
        }
    )

    remote_ws = "/tmp/cs2-aim-ws"
    volume_backup = "/mnt/vidyagym/workspaces/cs2-aim"
    provider = ModalProvider()

    print(f"[build_cs2_aim] provisioning Modal sandbox {spec.name!r} ({spec.accelerators})...")
    provider.up(spec)

    exit_code = 1
    try:
        script = _build_remote_script(
            prompt=args.prompt,
            remote_ws=remote_ws,
            volume_backup=volume_backup,
            harness=args.harness,
            timeout=args.timeout,
            max_repairs=args.max_repairs,
            audit=args.audit,
            max_budget_usd=args.max_budget_usd,
        )
        result = provider.launch_job(spec.name, script, env=auth_env, capture_output=False)
        exit_code = int(result.exit_code)
        print(f"\n[build_cs2_aim] remote build exited with code {exit_code}")

        # Pull workspace artifacts (vidyagym-cs2 + audit contact sheets + run logs) locally
        out_dir = args.out.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[build_cs2_aim] syncing {remote_ws} -> {out_dir} ...")
        provider.rsync(
            spec.name,
            remote_ws,
            str(out_dir),
            direction="down",
            excludes=("__pycache__", ".pytest_cache", ".git"),
        )
        sheets = sorted(out_dir.glob(".vidyagym/build-runs/*/contact-sheet-*.png"))
        if sheets:
            print("[build_cs2_aim] visual critic contact sheet(s):")
            for sheet in sheets:
                print(f"  {sheet}")
    finally:
        if args.keep_alive:
            print(
                f"[build_cs2_aim] --keep-alive set; tear down manually with: "
                f"uv run vidyagym deploy down {spec.name} --yes"
            )
        else:
            print(f"[build_cs2_aim] tearing down Modal sandbox {spec.name!r}...")
            try:
                provider.down(spec.name)
            except Exception as exc:
                print(f"[build_cs2_aim] warning: teardown failed: {exc}", file=sys.stderr)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
