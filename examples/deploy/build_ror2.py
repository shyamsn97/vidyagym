"""End-to-end fresh Risk of Rain 2 build on a Modal NVIDIA L4 sandbox.

Provisions a Modal L4 sandbox (`modal-ror2`) with the local `/Users/shyam/Code/vidyagym` checkout,
ensures .NET SDK + Claude Code CLI are available (for C# Unity/BepInEx bridge builds), runs the
unified `vidyagym build` pipeline (`build -> verify -> package`), backs up the workspace to
`/mnt/vidyagym/workspaces/ror2`, pulls the built package locally, and always tears down the GPU
sandbox in a `finally` block.

Usage:
    # Requires CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY in your shell environment.
    uv run python examples/deploy/build_ror2.py
"""

from __future__ import annotations

import argparse
import os
import shlex
from pathlib import Path

from vidyagym.deploy.config import ClusterSpec, load_cluster_spec
from vidyagym.deploy.providers.modal_provider import ModalProvider

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "vidyagym" / "deploy" / "configs" / "modal-l4-dev.yaml"
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "examples" / "ror2_modal"
DEFAULT_PROMPT = (
    "Build a general Risk of Rain 2 environment (general game-wide bridge with configurable stage, "
    "survivor, difficulty, enemies, loadout, and timescale speedup; skip splash/intro/menus for fast "
    "boot and reset, and include a default combat/survival task)."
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
            # Ensure .NET SDK is available for C# Unity/BepInEx mods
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
            # Fresh workspace & remove any stale vidyagym BepInEx plugin from prior runs
            'rm -rf "$HOME/.local/share/Steam/steamapps/common/app_632360/BepInEx/plugins/vidyagym" || true',
            f"rm -rf {shlex.quote(remote_ws)} && mkdir -p {shlex.quote(remote_ws)}",
            'echo "[sandbox] starting vidyagym build (Risk of Rain 2)..."',
            "rc=0",
            f"{quoted_cmd} || rc=$?",
            # Backup workspace to persistent Modal volume regardless of rc
            f"mkdir -p {shlex.quote(volume_backup)}",
            f"cp -a {shlex.quote(remote_ws)}/. {shlex.quote(volume_backup)}/ || true",
            'echo "[sandbox] workspace backed up to ' + volume_backup + '"',
            "exit $rc",
        ]
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a fresh Risk of Rain 2 vidyagym build on a Modal L4 sandbox."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cluster", default="modal-ror2")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--harness", default="claude")
    parser.add_argument("--timeout", default="70m")
    parser.add_argument("--sandbox-minutes", type=int, default=90)
    parser.add_argument("--max-repairs", type=int, default=2)
    parser.add_argument("--audit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-budget-usd", type=float, default=5.0)
    parser.add_argument("--keep-alive", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    auth_env = _claude_auth_env()

    base: ClusterSpec = load_cluster_spec(args.config)
    autostop = base.autostop.model_copy(update={"idle_minutes": args.sandbox_minutes})
    spec = base.model_copy(update={"name": args.cluster, "autostop": autostop})
    provider = ModalProvider()

    remote_ws = "/tmp/ror2-ws"
    volume_backup = "/mnt/vidyagym/workspaces/ror2"
    out_local = args.out.expanduser().resolve()

    print(f"[build_ror2] provisioning Modal sandbox {spec.name!r} ({spec.accelerators})...", flush=True)
    provider.up(spec)

    rc = 1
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
        res = provider.launch_job(spec.name, script, env=auth_env, capture_output=False)
        rc = int(res.exit_code)
        print(f"[build_ror2] remote build exited with code {rc}", flush=True)

        out_local.mkdir(parents=True, exist_ok=True)
        print(f"[build_ror2] syncing {remote_ws} -> {out_local} ...", flush=True)
        provider.rsync(
            spec.name,
            remote_ws,
            str(out_local),
            direction="down",
            excludes=("__pycache__", ".pytest_cache", ".git", "obj", "bin"),
        )
    finally:
        if args.keep_alive:
            print(f"[build_ror2] --keep-alive set; tear down with: uv run vidyagym deploy down {spec.name} --yes")
        else:
            print(f"[build_ror2] tearing down Modal sandbox {spec.name!r}...", flush=True)
            provider.down(spec.name)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
