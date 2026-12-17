"""First-class Modal GPU provider backed by a real Dockerfile + declarative YAML layers.

All OS/Vulkan WSI/Xorg/gVisor/Wine/DXVK files live cleanly under
`vidyagym/deploy/bootstrap/modal/` and `vidyagym/deploy/bootstrap/wsi/`.
Per-workload packages, commands, and env vars are layered declaratively from
`ClusterSpec` (`apt`, `pip`, `setup`, `env`).
"""

from __future__ import annotations

import base64
import fnmatch
import io
import json
import os
import re
import shlex
import shutil
import tarfile
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from vidyagym.deploy.bootstrap.render import stage_local_vidyagym
from vidyagym.deploy.config import ClusterSpec
from vidyagym.deploy.providers.base import (
    CheckItem,
    CheckReport,
    ClusterInfo,
    ExecResult,
    JobResult,
    ProviderError,
)

BOOTSTRAP_DIR = Path(__file__).resolve().parent.parent / "bootstrap"
WSI_DIR = BOOTSTRAP_DIR / "wsi"
MODAL_DOCKERFILE = BOOTSTRAP_DIR / "modal" / "Dockerfile"
DEFAULT_STATE_FILE = Path("~/.config/vidyagym-infra/modal-sandboxes.json")
DEFAULT_VOLUME_NAME = "vidyagym-steam-cache"


def _import_modal() -> Any:
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    try:
        import modal
    except ImportError as exc:
        raise ProviderError(
            "Modal SDK is not installed. Install with: `uv sync --extra deploy`"
        ) from exc
    return modal


def _remote_shell_path(path: str) -> str:
    """Safely quote a remote path while preserving leading `~/` expansion."""
    cleaned = path.rstrip("/") or "/"
    if cleaned == "~":
        return '"$HOME"'
    if cleaned.startswith("~/"):
        return f'"$HOME"/{shlex.quote(cleaned[2:])}'
    return shlex.quote(cleaned)


def _normalize_modal_gpu(accelerators: str | None) -> str | None:
    """Convert SkyPilot-style `L4:1` accelerator strings to Modal GPU specs (`L4`)."""
    if not accelerators:
        return None
    clean = accelerators.strip()
    if clean.lower() in {"none", "cpu"}:
        return None
    if ":" in clean:
        gpu_type, count = clean.split(":", 1)
        return gpu_type if count.strip() == "1" else clean
    return clean


def _extras_suffix(extras: Sequence[str]) -> str:
    cleaned = [e.strip() for e in extras if e.strip()]
    return f"[{','.join(cleaned)}]" if cleaned else ""


def build_modal_gpu_image(
    modal: Any,
    spec: ClusterSpec | None = None,
    *,
    staged_vidyagym_dir: Path | None = None,
) -> Any:
    """Build the cached Modal Image from `bootstrap/modal/Dockerfile` + declarative YAML layers."""
    if not MODAL_DOCKERFILE.is_file():
        raise ProviderError(f"Missing Modal Dockerfile at {MODAL_DOCKERFILE}")

    image = (
        modal.Image.from_dockerfile(
            MODAL_DOCKERFILE,
            context_dir=BOOTSTRAP_DIR,
            add_python="3.11",
        )
        .pip_install("pillow", "uv")
    )

    # Install core `vidyagym` (+ optional extras + `vidyagym-capture`) into `/root/vidyagym-venv`
    vg_cfg = spec.bootstrap.vidyagym if spec is not None else None
    install_capture = vg_cfg.install_capture if vg_cfg is not None else True
    extras = _extras_suffix(vg_cfg.extras if vg_cfg is not None else ("train",))

    if staged_vidyagym_dir is not None and (staged_vidyagym_dir / "pyproject.toml").is_file():
        image = image.add_local_dir(str(staged_vidyagym_dir), "/root/vidyagym-src", copy=True)
        install_cmds = [
            "uv venv --seed --python 3.11 /root/vidyagym-venv",
            f'CC=gcc LDSHARED="gcc -shared" uv pip install --python /root/vidyagym-venv/bin/python -e "/root/vidyagym-src{extras}" hatchling pytest pillow',
            "ln -sf /root/vidyagym-venv/bin/vidyagym /usr/local/bin/vidyagym",
        ]
        if install_capture and (staged_vidyagym_dir / "capture" / "Cargo.toml").is_file():
            install_cmds.append(
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal "
                '&& export PATH="$HOME/.cargo/bin:$PATH" '
                "&& uv pip install --python /root/vidyagym-venv/bin/python /root/vidyagym-src/capture"
            )
        image = image.run_commands(*install_cmds)
    elif vg_cfg is not None and vg_cfg.mode in {"git", "pypi"}:
        pkg_spec = vg_cfg.git_url if vg_cfg.mode == "git" else f"{vg_cfg.spec}{extras}"
        install_cmds = [
            "uv venv --seed --python 3.11 /root/vidyagym-venv",
            f'CC=gcc LDSHARED="gcc -shared" uv pip install --python /root/vidyagym-venv/bin/python {shlex.quote(pkg_spec)} hatchling pytest pillow',
            "ln -sf /root/vidyagym-venv/bin/vidyagym /usr/local/bin/vidyagym",
        ]
        if install_capture:
            install_cmds.append(
                "uv pip install --python /root/vidyagym-venv/bin/python vidyagym-capture || true"
            )
        image = image.run_commands(*install_cmds)

    # Apply declarative user YAML layers (`apt`, `pip`, `setup`, `env`) cleanly on top of base cache
    if spec is not None:
        if spec.apt:
            image = image.apt_install(*spec.apt)
        if spec.pip:
            pkgs = " ".join(shlex.quote(p) for p in spec.pip)
            image = image.run_commands(f"uv pip install --python /root/vidyagym-venv/bin/python {pkgs}")
        if spec.setup:
            image = image.run_commands(*spec.setup)
        if spec.env:
            image = image.env(spec.env)

    # Snapshot base manual apt packages so `vidyagym package check` catches undeclared session apt installs.
    image = image.run_commands(
        "apt-mark showmanual | sort -u > /etc/vidyagym-base-apt-manual.txt"
    )

    # Preload Ubuntu 24.04 system libfreetype6 AFTER apt/builds so native Source 2 games (CS2)
    # don't deadlock when dlopening system libharfbuzz.so.0.
    return image.env({"LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libfreetype.so.6"})


def _workspace_volume_name(cluster_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", cluster_name).strip("-") or "default"
    return f"vidyagym-ws-{slug[:48]}"


def _workspace_relpath(remote_path: str) -> str | None:
    cleaned = remote_path.strip().rstrip("/")
    for prefix in ("~/vidyagym-workspaces", "/root/vidyagym-workspaces"):
        if cleaned == prefix:
            return ""
        if cleaned.startswith(prefix + "/"):
            return cleaned[len(prefix) + 1 :]
    return None


def _is_modal_regular_file(entry_type: Any) -> bool:
    """Return True iff a Modal Volume `FileEntry.type` denotes a regular file."""
    if entry_type is None:
        return True
    name = getattr(entry_type, "name", None)
    if isinstance(name, str):
        return name.upper() == "FILE"
    if isinstance(entry_type, int):
        return entry_type == 1  # modal.volume.FileEntryType.FILE == 1
    return str(entry_type).upper().endswith("FILE")


def _download_from_modal_volume(
    modal: Any,
    volume_name: str,
    rel_src: str,
    local_dst: Path,
    exclude_set: set[str],
) -> None:
    """Fallback workspace pull directly from Modal Volume when the sandbox is shutting down."""
    vol = modal.Volume.from_name(volume_name)
    prefix = rel_src.strip("/")
    entries = vol.listdir(prefix or "/", recursive=True)
    local_dst.mkdir(parents=True, exist_ok=True)

    def _excluded(rel: Path) -> bool:
        return any(
            any(fnmatch.fnmatch(part, pat) for pat in exclude_set)
            for part in rel.parts
        )

    for entry in entries:
        entry_path = getattr(entry, "path", "").lstrip("/")
        entry_type = getattr(entry, "type", None)
        if not _is_modal_regular_file(entry_type):
            continue
        if prefix and entry_path == prefix:
            rel = Path(Path(entry_path).name)
        elif prefix and entry_path.startswith(prefix + "/"):
            rel = Path(entry_path[len(prefix) + 1 :])
        else:
            rel = Path(entry_path)
        if not rel.parts or _excluded(rel):
            continue
        target = local_dst / rel
        if target.is_dir():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            vol.read_file_into_fileobj(entry_path, f)


class ModalProvider:
    """First-class `ClusterProvider` backed by Modal GPU Sandboxes with Vulkan X11 SHM WSI."""

    def __init__(
        self,
        *,
        app_name: str = "vidyagym-infra",
        state_file: Path | None = None,
        volume_name: str | None = DEFAULT_VOLUME_NAME,
    ) -> None:
        self.app_name = app_name
        self.state_file = (state_file or DEFAULT_STATE_FILE).expanduser()
        self.volume_name = volume_name
        self._sandboxes: dict[str, Any] = {}

    def _load_state(self) -> dict[str, dict[str, Any]]:
        if not self.state_file.is_file():
            return {}
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_state(self, state: dict[str, dict[str, Any]]) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        if os.name == "posix":
            os.chmod(self.state_file, 0o600)

    def has_sandbox(self, name: str) -> bool:
        return name in self._sandboxes or name in self._load_state()

    def _resolve_sandbox(self, name: str) -> Any:
        if name in self._sandboxes:
            return self._sandboxes[name]
        entry = self._load_state().get(name)
        if not entry or not entry.get("object_id"):
            raise ProviderError(
                f"No Modal sandbox tracked under name {name!r}. "
                "Start one with `vidyagym deploy up -n ...`."
            )
        modal = _import_modal()
        sb = modal.Sandbox.from_id(entry["object_id"])
        self._sandboxes[name] = sb
        return sb

    def check(self, project: str | None = None) -> CheckReport:
        checks: list[CheckItem] = []
        try:
            modal = _import_modal()
            checks.append(CheckItem(name="modal_sdk", ok=True, detail=f"modal {getattr(modal, '__version__', 'installed')}"))
        except ProviderError as exc:
            checks.append(CheckItem(name="modal_sdk", ok=False, detail=str(exc), fix="uv sync --extra deploy && modal token new"))

        modal_bin = shutil.which("modal")
        token_file = Path.home() / ".modal.toml"
        checks.append(
            CheckItem(
                name="modal_auth",
                ok=token_file.is_file(),
                detail=f"{token_file} present" if token_file.is_file() else "no ~/.modal.toml token",
                fix="modal token new" if modal_bin else "uv run modal token new",
            )
        )
        wsi_ok = MODAL_DOCKERFILE.is_file() and (WSI_DIR / "vg_wsi_x11.c").is_file()
        checks.append(
            CheckItem(
                name="modal_dockerfile_wsi",
                ok=wsi_ok,
                detail="Dockerfile + vg_wsi_x11.c present" if wsi_ok else "missing Modal bootstrap files",
            )
        )
        return CheckReport(checks=checks)

    def up(
        self,
        spec: ClusterSpec,
        *,
        no_setup: bool = False,
        encrypted_ports: Sequence[int] = (8765,),
        unencrypted_ports: Sequence[int] = (),
        volume_name: str | None = None,
    ) -> ClusterInfo:
        modal = _import_modal()
        app = modal.App.lookup(self.app_name, create_if_missing=True)

        gpu_arg = _normalize_modal_gpu(spec.accelerators)
        timeout_s = max(300, spec.autostop.idle_minutes * 60)
        vol_name = volume_name if volume_name is not None else self.volume_name

        tmp_stage: tempfile.TemporaryDirectory[str] | None = None
        staged_vg: Path | None = None
        try:
            if not no_setup and spec.bootstrap.vidyagym.mode == "local":
                local_path = spec.bootstrap.vidyagym.path.expanduser().resolve()
                if (local_path / "pyproject.toml").is_file():
                    tmp_stage = tempfile.TemporaryDirectory(prefix="vg-modal-src-")
                    staged_vg = stage_local_vidyagym(local_path, Path(tmp_stage.name) / "vidyagym")

            image = (
                modal.Image.from_registry("ubuntu:24.04", add_python="3.11")
                if no_setup
                else build_modal_gpu_image(modal, spec, staged_vidyagym_dir=staged_vg)
            )

            create_kwargs: dict[str, Any] = {
                "app": app,
                "image": image,
                "gpu": gpu_arg,
                "timeout": timeout_s,
            }
            if encrypted_ports:
                create_kwargs["encrypted_ports"] = list(encrypted_ports)
            if unencrypted_ports:
                create_kwargs["unencrypted_ports"] = list(unencrypted_ports)
            volumes: dict[str, Any] = {}
            if vol_name:
                volumes["/mnt/vidyagym"] = modal.Volume.from_name(vol_name, create_if_missing=True)
            ws_vol_name = _workspace_volume_name(spec.name)
            volumes["/root/vidyagym-workspaces"] = modal.Volume.from_name(ws_vol_name, create_if_missing=True)
            create_kwargs["volumes"] = volumes

            entrypoint = ("sleep", "infinity") if no_setup else ("/usr/local/bin/vg-modal-entrypoint",)
            sandbox = modal.Sandbox.create(*entrypoint, **create_kwargs)
        finally:
            if tmp_stage is not None:
                tmp_stage.cleanup()

        obj_id = getattr(sandbox, "object_id", None)
        self._sandboxes[spec.name] = sandbox

        state = self._load_state()
        state[spec.name] = {
            "object_id": obj_id,
            "gpu": gpu_arg or "CPU",
            "autostop_minutes": spec.autostop.idle_minutes,
            "created_at": time.time(),
            "volume": vol_name,
            "workspace_volume": ws_vol_name,
            "encrypted_ports": list(encrypted_ports),
            "unencrypted_ports": list(unencrypted_ports),
        }
        self._save_state(state)

        return ClusterInfo(
            name=spec.name,
            status="UP",
            cloud="Modal",
            accelerators=gpu_arg or "CPU",
            autostop_minutes=spec.autostop.idle_minutes,
            to_down=True,
            resources=f"Modal Sandbox ({gpu_arg or 'CPU'}, Xorg 60Hz + VkLayer_vg_x11_shm)",
            cloud_instance_name=obj_id,
        )

    def tunnels(self, name: str, *, timeout: int = 30) -> dict[int, Any]:
        return dict(self._resolve_sandbox(name).tunnels(timeout=timeout))

    def down(self, name: str) -> None:
        self._resolve_sandbox(name).terminate()
        self._sandboxes.pop(name, None)
        state = self._load_state()
        if name in state:
            state.pop(name, None)
            self._save_state(state)

    def status(self, name: str | None = None, *, refresh: bool = True) -> list[ClusterInfo]:
        state = self._load_state()
        names = [name] if name else sorted(set(state) | set(self._sandboxes))
        out: list[ClusterInfo] = []
        for n in names:
            try:
                sb = self._resolve_sandbox(n)
                poll = sb.poll()
                meta = state.get(n, {})
                out.append(
                    ClusterInfo(
                        name=n,
                        status="UP" if poll is None else "STOPPED",
                        cloud="Modal",
                        accelerators=meta.get("gpu"),
                        autostop_minutes=meta.get("autostop_minutes"),
                        to_down=True,
                        resources=f"Modal ({meta.get('gpu', 'CPU')}, vol={meta.get('volume') or 'none'})",
                        cloud_instance_name=getattr(sb, "object_id", meta.get("object_id")),
                    )
                )
            except Exception:
                continue
        return out

    def _base_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        return {
            "DISPLAY": ":99",
            "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json",
            "VG_X11_SHM_WSI": "1",
            "VG_MODAL_SANDBOX": "1",
            **(extra or {}),
        }

    def exec(self, name: str, command: str, *, env: dict[str, str] | None = None) -> ExecResult:
        proc = self._resolve_sandbox(name).exec("bash", "-lc", command, env=self._base_env(env))
        stdout = proc.stdout.read()
        stderr = proc.stderr.read()
        return ExecResult(returncode=int(proc.wait()), stdout=str(stdout), stderr=str(stderr))

    def launch_job(
        self,
        name: str,
        script: str,
        *,
        workdir: Path | None = None,
        env: dict[str, str] | None = None,
        file_mounts: dict[str, str] | None = None,
        capture_output: bool = False,
    ) -> JobResult:
        remote_wd: str | None = None
        if workdir is not None:
            remote_wd = f"/tmp/vg-job-{os.getpid()}-{int.from_bytes(os.urandom(3), 'big'):x}"
            self.rsync(name, str(workdir), remote_wd, direction="up")
        if file_mounts:
            for remote_dst, local_src in file_mounts.items():
                self.rsync(name, local_src, remote_dst, direction="up")

        full_script = f"cd {shlex.quote(remote_wd)}\n{script}" if remote_wd else script
        if not capture_output:
            full_script = f"(\n{full_script}\n) 2>&1"
        proc = self._resolve_sandbox(name).exec("bash", "-lc", full_script, env=self._base_env(env))
        try:
            proc.stdin.write_eof()
            proc.stdin.drain()
        except Exception:
            pass
        chunks: list[str] = []
        for line in proc.stdout:
            if capture_output:
                chunks.append(line)
            else:
                print(line, end="", flush=True)
        err = proc.stderr.read()
        if err:
            if capture_output:
                chunks.append(err)
            else:
                print(err, end="", flush=True)
        rc = int(proc.wait())
        if remote_wd:
            self.exec(name, f"rm -rf {shlex.quote(remote_wd)}")
        return JobResult(
            job_id=None,
            status="SUCCEEDED" if rc == 0 else "FAILED",
            output="".join(chunks) if capture_output else "",
            exit_code=rc,
        )

    def rsync(
        self,
        name: str,
        src: str,
        dst: str,
        *,
        direction: Literal["up", "down"],
        excludes: Sequence[str] = (),
    ) -> None:
        """Transfer files or directories to/from a Modal Sandbox over tar-via-exec."""
        sb = self._resolve_sandbox(name)
        exclude_set = {e.rstrip("/") for e in excludes}

        if direction == "up":
            src_path = Path(src).expanduser().resolve()
            if not src_path.exists():
                raise ProviderError(f"Local source path does not exist: {src_path}")

            if src_path.is_file():
                dst_clean = dst.rstrip("/")
                q_dir = _remote_shell_path(str(Path(dst_clean).parent))
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                    tf.add(src_path, arcname=Path(dst_clean).name)
                proc = sb.exec("bash", "-lc", f"mkdir -p {q_dir} && tar -xzf - -C {q_dir}")
                proc.stdin.write(buf.getvalue())
                proc.stdin.write_eof()
                proc.stdin.drain()
                rc = int(proc.wait())
                if rc != 0:
                    raise ProviderError(f"Modal file upload to {dst} failed (exit {rc}): {proc.stderr.read()}")
                return

            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                def _excluded(seg: str) -> bool:
                    return any(fnmatch.fnmatch(seg, pat) for pat in exclude_set)

                def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
                    return None if any(_excluded(p) for p in Path(ti.name).parts) else ti

                for child in src_path.iterdir():
                    if not _excluded(child.name):
                        tf.add(child, arcname=child.name, filter=_filter)

            q_dst = _remote_shell_path(dst)
            proc = sb.exec("bash", "-lc", f"mkdir -p {q_dst} && tar -xzf - -C {q_dst}")
            data = buf.getvalue()
            for off in range(0, len(data), 512 * 1024):
                proc.stdin.write(data[off : off + 512 * 1024])
                proc.stdin.drain()
            proc.stdin.write_eof()
            proc.stdin.drain()
            rc = int(proc.wait())
            if rc != 0:
                raise ProviderError(f"Modal dir upload to {dst} failed (exit {rc}): {proc.stderr.read()}")
            return

        local_dst = Path(dst).expanduser().resolve()
        q_src = _remote_shell_path(src)
        try:
            probe = sb.exec("bash", "-lc", f"if [ -f {q_src} ]; then echo FILE; elif [ -d {q_src} ]; then echo DIR; else echo MISSING; fi")
            kind = probe.stdout.read().strip()
            probe.wait()
            if kind == "MISSING":
                raise ProviderError(f"Remote path does not exist on {name!r}: {src}")
            if kind == "FILE":
                proc = sb.exec("bash", "-lc", f"base64 -w0 {q_src}")
                b64 = proc.stdout.read().strip()
                err = proc.stderr.read()
                if int(proc.wait()) != 0:
                    raise ProviderError(f"Modal file download from {src} failed: {err}")
                target = local_dst / Path(src).name if local_dst.is_dir() else local_dst
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(base64.b64decode(b64) if b64 else b"")
                return

            local_dst.mkdir(parents=True, exist_ok=True)
            exclude_flags = " ".join(
                f"--exclude={shlex.quote(pat)}" for pat in sorted(exclude_set) if pat
            )
            tar_cmd = f"tar -czf - {exclude_flags} -C {q_src} . | base64 -w0" if exclude_flags else f"tar -czf - -C {q_src} . | base64 -w0"
            proc = sb.exec("bash", "-lc", tar_cmd)
            b64 = proc.stdout.read().strip()
            err = proc.stderr.read()
            if int(proc.wait()) != 0:
                raise ProviderError(f"Modal download from {src} failed: {err}")
            if b64:
                with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64)), mode="r:gz") as tf:
                    tf.extractall(local_dst)
        except Exception:
            # If the sandbox shut down / hit autostop, pull directly from its isolated workspace volume
            rel = _workspace_relpath(src)
            ws_vol = self._load_state().get(name, {}).get("workspace_volume")
            if rel is not None and ws_vol:
                _download_from_modal_volume(_import_modal(), ws_vol, rel, local_dst, exclude_set)
                return
            raise

    def ssh_target(self, name: str) -> str:
        raise ProviderError("Modal sandboxes do not expose direct SSH; use `exec()` or `tunnels()` instead.")

    def remaining_seconds(self, name: str) -> int | None:
        """Estimated seconds remaining before this Modal sandbox hits its hard timeout."""
        entry = self._load_state().get(name) or {}
        mins = entry.get("autostop_minutes")
        if not mins:
            return None
        total_s = max(300, int(mins) * 60)
        created_at = entry.get("created_at")
        if isinstance(created_at, (int, float)):
            return max(0, int(total_s - (time.time() - float(created_at))))
        return total_s

    def set_autostop(self, name: str, idle_minutes: int, *, down: bool = True) -> None:
        raise ProviderError("Modal sandbox timeout is fixed at creation time via `ClusterSpec.autostop.idle_minutes`.")
