"""`vidyagym install` / `uninstall` / package doctor, with receipts and stable error codes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Any

from vidyagym.package.manifest import Manifest, ManifestError, load_manifest
from vidyagym.paths import installs_dir

# Stable error codes. Each maps to an INSTALLATION.md troubleshooting entry.
ERRORS: dict[str, tuple[str, str]] = {
    "E_MANIFEST_INVALID": (
        "vidyagym.yaml is missing or does not match the schema.",
        "Run `vidyagym package check <dir>` and fix the reported fields.",
    ),
    "E_REQUIREMENT_MISSING": (
        "A host tool listed under `requires` is missing or too old.",
        "Install the tool named in the error (see Prerequisites), open a new shell, and rerun.",
    ),
    "E_PLATFORM_UNSUPPORTED": (
        "This game's platform cannot run on this operating system.",
        "Use a host listed under Prerequisites, or set VIDYAGYM_LAUNCHER to force a launcher.",
    ),
    "E_LAUNCHER_UNAVAILABLE": (
        "The launcher this host needs (CrossOver or Proton) is not installed or configured.",
        "Follow the detail in the error: install CrossOver (macOS) or umu-launcher (Linux).",
    ),
    "E_GAME_NOT_FOUND": (
        "The game installation directory could not be found.",
        "Rerun with `--game-dir /path/to/game` pointing at your installation.",
    ),
    "E_PIP_INSTALL": (
        "Installing the Python package failed.",
        "Read the pip output in the error; usually a Python version or network problem.",
    ),
    "E_BRIDGE_BUILD": (
        "Building the game-side bridge failed.",
        "Read the build log tail in the error; check the required toolchain version.",
    ),
    "E_ARTIFACT_MISSING": (
        "The build finished but the expected bridge artifact was not produced.",
        "Rebuild with `vidyagym install <dir>`; if it persists the package needs fixing.",
    ),
    "E_BRIDGE_NO_HELLO": (
        "The game started but the bridge never answered `hello`.",
        "Check the game log path in the error; confirm the mod loaded and nothing else uses the port.",
    ),
    "E_VERSION_MISMATCH": (
        "The running bridge speaks a different protocol version than this VidyaGym.",
        "Reinstall the package so the bridge and VidyaGym versions match.",
    ),
    "E_NOT_INSTALLED": (
        "This environment has no install receipt on this machine.",
        "Run `vidyagym install <package-dir>` first.",
    ),
}


@dataclass
class InstallError(Exception):
    code: str
    detail: str

    def __str__(self) -> str:
        return f"{self.code}: {self.detail}"

    def to_json(self) -> dict[str, Any]:
        summary, fix = ERRORS[self.code]
        return {
            "ok": False,
            "code": self.code,
            "summary": summary,
            "detail": self.detail,
            "fix": fix,
            "docs": f"INSTALLATION.md#{self.code.lower()}",
        }


def receipt_path(adapter_id: str) -> Path:
    return installs_dir() / f"{adapter_id}.json"


def read_receipt(adapter_id: str) -> dict[str, Any] | None:
    path = receipt_path(adapter_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


_REQ = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*(?:>=\s*([0-9][0-9.]*))?\s*$")


def _major_version(text: str) -> tuple[int, ...] | None:
    match = re.search(r'(?:version\s*"?)?(\d+)(?:\.(\d+))?', text)
    if not match:
        return None
    major, minor = match.group(1), match.group(2)
    value = (int(major), int(minor or 0))
    if value[0] == 1 and minor:
        return (int(minor), 0)
    return value


def check_requirement(requirement: str) -> tuple[bool, str]:
    """Check `tool` or `tool>=N[.M]` on PATH; returns (ok, detail)."""

    match = _REQ.match(requirement)
    if not match:
        return False, f"unparseable requirement {requirement!r}"
    tool, minimum = match.group(1), match.group(2)
    if tool == "python":
        found = f"{sys.version_info.major}.{sys.version_info.minor}"
        executable: str | None = sys.executable
    else:
        executable = shutil.which(tool)
        if tool == "java" and os.environ.get("JAVA_HOME"):
            candidate = Path(os.environ["JAVA_HOME"]) / "bin" / "java"
            executable = str(candidate) if candidate.exists() else executable
        if executable is None:
            return False, f"{tool} not found on PATH"
        flag = "-version" if tool == "java" else "--version"
        try:
            result = subprocess.run(
                [executable, flag], capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"{tool} could not run: {exc}"
        found = (result.stdout + result.stderr).strip().splitlines()[0:1]
        found = found[0] if found else ""
    if minimum is None:
        return True, f"{tool}: {executable}"
    have = _major_version(found)
    want = tuple(int(p) for p in minimum.split("."))
    if have is None:
        return False, f"could not read {tool} version from {found!r}"
    if have[: len(want)] < want:
        return False, f"{tool} {'.'.join(map(str, have))} found, {minimum}+ required"
    return True, f"{tool} {'.'.join(map(str, have))}"


def check_requirements(manifest: Manifest) -> list[tuple[str, bool, str]]:
    return [(req, *check_requirement(req)) for req in manifest.requires]


def _run(command: list[str], cwd: Path, code: str, timeout: float = 3600) -> str:
    try:
        result = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError as exc:
        raise InstallError(code, f"command not found: {command[0]!r} ({exc})") from exc
    except subprocess.TimeoutExpired as exc:
        raise InstallError(
            code, f"{' '.join(command)} timed out after {timeout}s"
        ) from exc
    output = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        tail = "\n".join(output.splitlines()[-40:])
        raise InstallError(
            code, f"`{' '.join(command)}` exited {result.returncode}:\n{tail}"
        )
    return output


def pip_install_editable(root: Path) -> str:
    uv = shutil.which("uv")
    if uv:
        command = [uv, "pip", "install", "--python", sys.executable, "-e", str(root)]
    else:
        command = [sys.executable, "-m", "pip", "install", "-e", str(root)]
    return _run(command, root, "E_PIP_INSTALL", timeout=900)


def _resolve_artifact(manifest: Manifest) -> Path:
    assert manifest.install is not None
    pattern = str(manifest.root / manifest.install.from_)
    matches = [
        Path(p)
        for p in sorted(glob(pattern))
        if not re.search(r"-(sources|javadoc|dev)\.[^.]+$", p)
    ]
    if len(matches) != 1:
        found = ", ".join(m.name for m in matches) or "nothing"
        raise InstallError(
            "E_ARTIFACT_MISSING",
            f"expected exactly one file matching {manifest.install.from_!r}, found {found}",
        )
    return matches[0]


def install(
    package_dir: str | Path,
    *,
    game_dir: str | Path | None = None,
    pip: bool = True,
    build: bool = True,
    verify: bool = False,
    via_host: bool | None = None,
) -> dict[str, Any]:
    """Install an environment package from its source directory; returns the receipt.

    `via_host` (default: whether $VIDYAGYM_HOST_URL is set) builds here and has the host
    service place files in the game, as inside the builder sandbox.
    """

    from vidyagym.launch.launchers import UnsupportedPlatform, select_launcher

    root = Path(package_dir).expanduser().resolve()
    try:
        manifest = load_manifest(root)
    except ManifestError as exc:
        raise InstallError("E_MANIFEST_INVALID", str(exc)) from exc

    missing = [
        f"{req}: {detail}" for req, ok, detail in check_requirements(manifest) if not ok
    ]
    if missing:
        raise InstallError("E_REQUIREMENT_MISSING", "; ".join(missing))

    if via_host is None:
        via_host = bool(os.environ.get("VIDYAGYM_HOST_URL"))
    if via_host:
        return _install_via_host(
            manifest, game_dir=game_dir, pip=pip, build=build, verify=verify
        )

    try:
        launcher = select_launcher(manifest.platform)
    except UnsupportedPlatform as exc:
        raise InstallError("E_PLATFORM_UNSUPPORTED", str(exc)) from exc
    ok, reason = launcher.available()
    if not ok:
        raise InstallError("E_LAUNCHER_UNAVAILABLE", f"{launcher.name}: {reason}")

    resolved_game_dir: Path | None = None
    if game_dir is not None:
        resolved_game_dir = Path(game_dir).expanduser().resolve()
        if not resolved_game_dir.is_dir():
            raise InstallError(
                "E_GAME_NOT_FOUND", f"{resolved_game_dir} is not a directory"
            )
    else:
        resolved_game_dir = manifest.find_game_dir()
    needs_game_dir = manifest.install is not None or any(
        "{game_dir}" in part for part in manifest.launch or []
    )
    if needs_game_dir and resolved_game_dir is None:
        tried = (
            ", ".join(str(p) for p in manifest.game_dir_candidates()) or "no candidates"
        )
        raise InstallError("E_GAME_NOT_FOUND", f"tried {tried}")

    if pip:
        pip_install_editable(root)
    if build and manifest.build:
        _run(manifest.build, root, "E_BRIDGE_BUILD")

    previous = read_receipt(manifest.id) or {}
    previous_files = {item["path"]: item for item in previous.get("files", [])}
    placed: list[dict[str, Any]] = []
    if manifest.install is not None:
        assert resolved_game_dir is not None
        artifact = _resolve_artifact(manifest)
        destination_dir = resolved_game_dir / manifest.install.to
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / artifact.name
        backup = (previous_files.get(str(destination)) or {}).get("backup")
        if destination.exists() and str(destination) not in previous_files:
            backup = destination.with_name(destination.name + ".vidyagym-backup")
            shutil.move(str(destination), str(backup))
        shutil.copy2(artifact, destination)
        placed.append(
            {
                "path": str(destination),
                "sha256": _sha256(destination),
                "backup": str(backup) if backup else None,
            }
        )

    receipt = {
        "id": manifest.id,
        "source": str(root),
        "manifest": str(manifest.path),
        "game_dir": str(resolved_game_dir) if resolved_game_dir else None,
        "launcher": launcher.name,
        "files": placed,
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    receipt_path(manifest.id).write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )

    if verify:
        receipt["verified"] = verify_bridge(manifest)
    return {"ok": True, **receipt}


def _install_via_host(
    manifest: Manifest,
    *,
    game_dir: str | Path | None,
    pip: bool,
    build: bool,
    verify: bool,
) -> dict[str, Any]:
    """Inside the builder sandbox: build here, let the host service place files in the game."""

    from vidyagym.launch.process import HostClient, LaunchError

    root = manifest.root
    if pip:
        pip_install_editable(root)
    if build and manifest.build:
        _run(manifest.build, root, "E_BRIDGE_BUILD")
    if manifest.install is not None:
        _resolve_artifact(manifest)
    try:
        receipt = HostClient().call(
            "POST",
            "/install-mod",
            {"package": manifest.id, "game_dir": str(game_dir) if game_dir else None},
        )
    except LaunchError as exc:
        _, _, detail = str(exc).partition(": ")
        try:
            error = json.loads(detail)
        except ValueError:
            raise InstallError("E_LAUNCHER_UNAVAILABLE", str(exc)) from exc
        raise InstallError(
            error.get("code", "E_LAUNCHER_UNAVAILABLE"), error.get("detail", "")
        ) from exc
    receipt = {**receipt, "via_host": True}
    receipt.pop("ok", None)
    receipt_path(manifest.id).write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    if verify:
        receipt["verified"] = verify_bridge(manifest)
    return {"ok": True, **receipt}


def verify_bridge(manifest: Manifest) -> dict[str, Any]:
    """Launch the game, wait for `hello`, then stop it."""

    from vidyagym.bridge.client import (
        BRIDGE_PROTOCOL_VERSION,
        BridgeClient,
        BridgeError,
    )
    from vidyagym.launch.process import LaunchError, start_game

    try:
        game = start_game(manifest, port=manifest.port)
    except LaunchError as exc:
        raise InstallError("E_LAUNCHER_UNAVAILABLE", str(exc)) from exc
    client = BridgeClient(
        os.environ.get("VIDYAGYM_BRIDGE_HOST", "127.0.0.1"), manifest.port
    )
    try:
        client.connect(manifest.ready_timeout_s, alive=game.alive)
        hello, _ = client.request({"cmd": "hello", "protocol": BRIDGE_PROTOCOL_VERSION})
    except BridgeError as exc:
        raise InstallError(
            "E_BRIDGE_NO_HELLO", f"{exc}\n--- game log tail ---\n{game.log_tail()}"
        ) from exc
    finally:
        try:
            client.request({"cmd": "close"})
        except Exception:
            pass
        client.close()
        game.stop()
    if hello.get("protocol") != BRIDGE_PROTOCOL_VERSION:
        raise InstallError(
            "E_VERSION_MISMATCH",
            f"bridge protocol {hello.get('protocol')!r}, expected {BRIDGE_PROTOCOL_VERSION}",
        )
    return {key: hello.get(key) for key in ("game", "game_version", "bridge_version")}


def uninstall(adapter_id: str, *, pip: bool = True) -> dict[str, Any]:
    receipt = read_receipt(adapter_id)
    if receipt is None:
        raise InstallError(
            "E_NOT_INSTALLED", f"no receipt at {receipt_path(adapter_id)}"
        )
    removed, restored = [], []
    for item in receipt.get("files", []):
        path = Path(item["path"])
        if path.exists():
            path.unlink()
            removed.append(str(path))
        if item.get("backup") and Path(item["backup"]).exists():
            shutil.move(item["backup"], path)
            restored.append(str(path))
    if pip:
        uv = shutil.which("uv")
        name = f"vidyagym-{adapter_id}"
        command = (
            [uv, "pip", "uninstall", "--python", sys.executable, name]
            if uv
            else [sys.executable, "-m", "pip", "uninstall", "-y", name]
        )
        subprocess.run(command, capture_output=True, text=True)
    receipt_path(adapter_id).unlink()
    return {"ok": True, "id": adapter_id, "removed": removed, "restored": restored}


def doctor_package(adapter_id: str) -> dict[str, Any]:
    """Check one installed environment without launching it."""

    checks: list[dict[str, Any]] = []
    receipt = read_receipt(adapter_id)
    if receipt is None:
        return {"ok": False, **InstallError("E_NOT_INSTALLED", adapter_id).to_json()}
    try:
        manifest = load_manifest(receipt["manifest"])
    except ManifestError as exc:
        return {"ok": False, **InstallError("E_MANIFEST_INVALID", str(exc)).to_json()}
    for req, ok, detail in check_requirements(manifest):
        checks.append(
            {"check": f"requires {req}", "ok": ok, "detail": detail}
            | ({} if ok else {"code": "E_REQUIREMENT_MISSING"})
        )
    for item in receipt.get("files", []):
        path = Path(item["path"])
        ok = path.exists() and _sha256(path) == item["sha256"]
        checks.append(
            {"check": f"installed {path.name}", "ok": ok, "detail": str(path)}
            | ({} if ok else {"code": "E_NOT_INSTALLED"})
        )
    from vidyagym.registry import plugins

    registered = adapter_id in plugins()
    checks.append(
        {
            "check": "plugin registered",
            "ok": registered,
            "detail": f"vidyagym-{adapter_id}",
        }
        | ({} if registered else {"code": "E_PIP_INSTALL"})
    )
    return {
        "ok": all(c["ok"] for c in checks),
        "id": adapter_id,
        "source": receipt["source"],
        "checks": checks,
    }
