"""Remote VidyaGym execution (`vidyagym deploy run`)."""

from __future__ import annotations

import os
import shlex
import time
from collections.abc import Sequence
from pathlib import Path

from vidyagym.deploy.providers.base import ClusterProvider, JobResult, ProviderError

WORKSPACE_RSYNC_EXCLUDES: tuple[str, ...] = (
    ".git/",
    ".venv/",
    "venv/",
    ".game_data/",
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
    ".ruff_cache/",
    ".DS_Store",
    "*.frames.npz",
)

REMOTE_WORKSPACES_ROOT = "~/vidyagym-workspaces"
VERIFY_RESERVE_SECONDS = 20 * 60


class RemoteExecutionError(RuntimeError):
    """Raised when running a remote VidyaGym job fails."""


def remote_workspace_path(workspace: Path) -> str:
    """Deterministic remote workspace path for a local directory."""
    safe_name = workspace.expanduser().resolve().name or "workspace"
    return f"{REMOTE_WORKSPACES_ROOT}/{safe_name}"


def sync_workspace_up(
    provider: ClusterProvider,
    cluster: str,
    workspace: Path,
    *,
    remote_dir: str | None = None,
) -> str:
    """Rsync a local VidyaGym workspace up to the VM (creating it if missing) and return its remote path."""
    local_dir = workspace.expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    dst = remote_dir or remote_workspace_path(local_dir)
    mkdir_res = provider.exec(cluster, f"mkdir -p {dst}")
    if not mkdir_res.ok:
        raise ProviderError(f"Failed to create remote workspace {dst}: {mkdir_res.stderr}")
    provider.rsync(
        cluster,
        str(local_dir) + "/",
        dst + "/",
        direction="up",
        excludes=WORKSPACE_RSYNC_EXCLUDES,
    )
    return dst


def sync_workspace_down(
    provider: ClusterProvider,
    cluster: str,
    remote_dir: str,
    local_workspace: Path,
) -> Path:
    """Pull the full remote workspace back to `local_workspace` (excluding caches/scratch)."""
    local_root = local_workspace.expanduser().resolve()
    local_root.mkdir(parents=True, exist_ok=True)
    provider.rsync(
        cluster,
        remote_dir.rstrip("/") + "/",
        str(local_root) + "/",
        direction="down",
        excludes=WORKSPACE_RSYNC_EXCLUDES,
    )
    return local_root


def sync_evidence_down(
    provider: ClusterProvider,
    cluster: str,
    remote_dir: str,
    local_workspace: Path,
) -> list[Path]:
    """Pull back any `evidence/` directories created inside `remote_dir` on the VM."""
    local_root = local_workspace.expanduser().resolve()
    probe = provider.exec(
        cluster,
        f"cd {remote_dir} 2>/dev/null && find . -maxdepth 4 -type d -name evidence | sort",
    )
    if not probe.ok or not probe.stdout.strip():
        return []

    pulled: list[Path] = []
    for raw in probe.stdout.splitlines():
        rel = raw.strip().removeprefix("./")
        if not rel:
            continue
        dst = local_root / rel
        dst.mkdir(parents=True, exist_ok=True)
        provider.rsync(cluster, f"{remote_dir}/{rel}/", str(dst) + "/", direction="down")
        pulled.append(dst)
    return pulled


def run_remote_job(
    provider: ClusterProvider,
    cluster: str,
    command: Sequence[str],
    *,
    workspace: Path | None = None,
    sync_workspace: bool = False,
    sync_evidence: bool = True,
    with_steam_auth: bool = False,
    env: dict[str, str] | None = None,
) -> tuple[JobResult, list[Path]]:
    """Sync workspace (optional), run command on the remote GPU host, and always sync results back."""
    remote_ws: str | None = None
    if workspace is not None:
        remote_ws = sync_workspace_up(provider, cluster, workspace)

    remote_steam_dir: str | None = None
    if with_steam_auth:
        from vidyagym.deploy.steam.auth import SteamAuthError, SteamAuthStore

        st = SteamAuthStore().status()
        if not st.logged_in:
            raise SteamAuthError(
                f"No local Steam token at {st.config_path}. Run `vidyagym deploy steam login` first."
            )
        mk = provider.exec(cluster, 'd=$(mktemp -d /tmp/vg-steam-auth-XXXXXX) && chmod 700 "$d" && printf "%s" "$d"')
        if not mk.ok or not mk.stdout.strip():
            raise ProviderError(f"Failed to stage transient Steam auth dir on {cluster!r}: {mk.stderr}")
        remote_steam_dir = mk.stdout.strip()
        provider.rsync(cluster, str(st.config_path), f"{remote_steam_dir}/account.config", direction="up")
        meta = st.config_path.parent / "meta.json"
        if meta.is_file():
            provider.rsync(cluster, str(meta), f"{remote_steam_dir}/meta.json", direction="up")
        provider.exec(cluster, f"chmod 600 {shlex.quote(remote_steam_dir)}/* 2>/dev/null || true")

    cmd_str = " ".join(shlex.quote(arg) for arg in command)
    soft_budget_s: int | None = None
    rem_fn = getattr(provider, "remaining_seconds", None)
    if callable(rem_fn):
        try:
            rem = rem_fn(cluster)
            if isinstance(rem, int) and rem > 0:
                # Leave a 3-minute cushion before hard sandbox termination so workspace sync runs live.
                soft_budget_s = max(60, rem - 180)
        except Exception:
            soft_budget_s = None

    script_lines = [
        "set -euo pipefail",
        'export PATH="$HOME/.local/bin:/usr/local/bin:/root/vidyagym-venv/bin:$PATH"',
        '[ -f "$HOME/.vidyagym-infra/env.sh" ] && source "$HOME/.vidyagym-infra/env.sh"',
        'if [ -f "$HOME/.vidyagym-infra/bootstrap/display.sh" ]; then bash "$HOME/.vidyagym-infra/bootstrap/display.sh"; fi',
    ]
    if soft_budget_s is not None:
        now = int(time.time())
        deadline_epoch = now + soft_budget_s
        # Independent of the sync cushion. Only environment builders use this earlier cutoff.
        optimize_until = max(now, deadline_epoch - VERIFY_RESERVE_SECONDS)
        script_lines.append(f"export VIDYAGYM_DEADLINE_EPOCH={deadline_epoch}")
        script_lines.append(f"export VIDYAGYM_OPTIMIZE_UNTIL_EPOCH={optimize_until}")
        script_lines.append(f"export VIDYAGYM_BUDGET_MINUTES={max(1, soft_budget_s // 60)}")
    if remote_steam_dir is not None:
        script_lines.append(f"export VIDYAGYM_STEAM_AUTH_DIR={shlex.quote(remote_steam_dir)}")
    if remote_ws is not None:
        script_lines.append(f"cd {remote_ws}")
    if soft_budget_s is not None:
        script_lines.append(
            f"if command -v timeout >/dev/null 2>&1; then "
            f"timeout --signal=TERM --kill-after=30 {soft_budget_s} bash -lc {shlex.quote(cmd_str)}; "
            f"else {cmd_str}; fi"
        )
    else:
        script_lines.append(cmd_str)

    forwarded_env: dict[str, str] = {}
    for key in (
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "GEMINI_API_KEY",
        "VIDYAGYM_HARNESS",
        "VIDYAGYM_MAX_BUDGET_USD",
        "CODEX_MODEL",
        "CODEX_REASONING_EFFORT",
        "CLAUDE_MODEL",
        "CLAUDE_EFFORT",
        "WANDB_API_KEY",
        "WANDB_ENTITY",
        "WANDB_PROJECT",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        val = os.environ.get(key)
        if val:
            forwarded_env[key] = val
    if env:
        forwarded_env.update(env)

    pulled: list[Path] = []
    job_exc: BaseException | None = None
    try:
        result = provider.launch_job(
            cluster,
            "\n".join(script_lines),
            env=forwarded_env or None,
            capture_output=False,
        )
    except BaseException as exc:
        job_exc = exc
        raise
    finally:
        if remote_steam_dir is not None:
            try:
                provider.exec(cluster, f"rm -rf {shlex.quote(remote_steam_dir)}")
            except Exception:
                pass
        if workspace is not None and remote_ws is not None:
            try:
                if sync_workspace:
                    pulled = [sync_workspace_down(provider, cluster, remote_ws, workspace)]
                elif sync_evidence:
                    pulled = sync_evidence_down(provider, cluster, remote_ws, workspace)
            except Exception:
                if job_exc is None:
                    raise

    return result, pulled
