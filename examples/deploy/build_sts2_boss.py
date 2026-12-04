"""End-to-end fresh Slay the Spire 2 random-boss build on a Modal NVIDIA L4 sandbox.

Provisions a separate Modal L4 sandbox (`modal-sts2-boss`) with the local
`/Users/shyam/Code/vidyagym` checkout, ensures .NET 9 SDK + Claude Code CLI are
available, runs the unified `vidyagym build` pipeline (`build -> verify -> package`),
backs up the workspace to `/mnt/vidyagym/workspaces/sts2-boss`, pulls the built
package locally, and always tears down the GPU sandbox in a `finally` block.

Usage:
    # Requires CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY in your shell environment.
    uv run python examples/deploy/build_sts2_boss.py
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
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "examples" / "sts2_modal"
DEFAULT_PROMPT = (
    "make a slay the spire 2 environment where we face a random boss with a random deck "
    "of cards. everything should be configurable through the environment"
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
            'export PATH="$HOME/.dotnet:$HOME/.local/bin:/root/vidyagym-venv/bin:$PATH"',
            'export DOTNET_ROOT="$HOME/.dotnet"',
            '[ -f "$HOME/.vidyagym-infra/env.sh" ] && source "$HOME/.vidyagym-infra/env.sh"',
            # Ensure .NET 9 SDK is available for C# Godot/STS2 mods
            'if ! command -v dotnet >/dev/null 2>&1; then',
            '  echo "[sandbox] installing .NET 9 SDK..."',
            '  curl -fsSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 9.0 --install-dir "$HOME/.dotnet"',
            '  export PATH="$HOME/.dotnet:$PATH"',
            "fi",
            # Ensure Claude Code CLI is available inside the sandbox
            'if ! command -v claude >/dev/null 2>&1; then',
            '  echo "[sandbox] installing Claude Code CLI..."',
            '  curl -fsSL https://claude.ai/install.sh | bash',
            '  export PATH="$HOME/.local/bin:$PATH"',
            "fi",
            # Fresh workspace
            f"rm -rf {shlex.quote(remote_ws)} && mkdir -p {shlex.quote(remote_ws)}",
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
        description="Run a fresh Slay the Spire 2 random-boss build on Modal L4."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cluster", default="modal-sts2-boss")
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

    remote_ws = "/tmp/sts2-boss-ws"
    volume_backup = "/mnt/vidyagym/workspaces/sts2-boss"
    provider = ModalProvider()

    print(f"[build_sts2_boss] provisioning Modal sandbox {spec.name!r} ({spec.accelerators})...")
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
        print(f"\n[build_sts2_boss] remote build exited with code {exit_code}")

        out_dir = args.out.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[build_sts2_boss] syncing {remote_ws} -> {out_dir} ...")
        provider.rsync(
            spec.name,
            remote_ws,
            str(out_dir),
            direction="down",
            excludes=("__pycache__", ".pytest_cache", ".git", "obj", "bin"),
        )
    finally:
        if args.keep_alive:
            print(
                f"[build_sts2_boss] --keep-alive set; tear down manually with: "
                f"uv run vidyagym deploy down {spec.name} --yes"
            )
        else:
            print(f"[build_sts2_boss] tearing down Modal sandbox {spec.name!r}...")
            try:
                provider.down(spec.name)
            except Exception as exc:
                print(f"[build_sts2_boss] warning: teardown failed: {exc}", file=sys.stderr)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
