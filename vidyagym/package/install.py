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

from vidyagym.checks import CheckSuite, Fail, check
from vidyagym.package.manifest import Manifest, ManifestError, load_manifest
from vidyagym.paths import installs_dir
from vidyagym.schemas import Report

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


def pip_command(*args: str) -> list[str]:
    """`pip <args>` for this Python: through uv when it is installed, else `python -m pip`."""

    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", args[0], "--python", sys.executable, *args[1:]]
    if args[0] == "uninstall":
        args = (*args, "-y")
    return [sys.executable, "-m", "pip", *args]


def pip_install_editable(root: Path) -> str:
    return _run(pip_command("install", "-e", str(root)), root, "E_PIP_INSTALL", timeout=900)


def _resolve_artifacts(manifest: Manifest) -> list[tuple[Path, str]]:
    """Each install step's built file and its destination directory under the game."""

    resolved = []
    for step in manifest.install or []:
        matches = [
            Path(p)
            for p in sorted(glob(str(manifest.root / step.from_)))
            if not re.search(r"-(sources|javadoc|dev)\.[^.]+$", p)
        ]
        if len(matches) != 1:
            found = ", ".join(m.name for m in matches) or "nothing"
            raise InstallError(
                "E_ARTIFACT_MISSING",
                f"expected exactly one file matching {step.from_!r}, found {found}",
            )
        resolved.append((matches[0], step.to))
    return resolved


def install(
    package_dir: str | Path,
    *,
    game_dir: str | Path | None = None,
    pip: bool = True,
    build: bool = True,
    verify: bool = False,
) -> dict[str, Any]:
    """Install an environment package from its source directory; returns the receipt.

    Builds here, then `host().install_mod()` places the bridge artifact in the game: on this
    machine, or on the host when running inside the builder sandbox.
    """

    from vidyagym.host import host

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
    if pip:
        pip_install_editable(root)
    if build and manifest.build:
        _run(manifest.build, root, "E_BRIDGE_BUILD")
    _resolve_artifacts(manifest)
    receipt = host().install_mod(manifest, game_dir)
    if verify:
        receipt["verified"] = verify_bridge(manifest)
    return {"ok": True, **receipt}


def place(manifest: Manifest, game_dir: str | Path | None = None) -> dict[str, Any]:
    """Copy the built bridge artifact into the game on this machine and write the receipt."""

    from vidyagym.launch.game import stop_leftovers
    from vidyagym.launch.launchers import UnsupportedPlatform, select_launcher
    from vidyagym.package.package import Package

    try:
        launcher = select_launcher(manifest.platform)
    except UnsupportedPlatform as exc:
        raise InstallError("E_PLATFORM_UNSUPPORTED", str(exc)) from exc
    ok, reason = launcher.available()
    if not ok:
        raise InstallError("E_LAUNCHER_UNAVAILABLE", f"{launcher.name}: {reason}")

    resolved_game_dir = Package(manifest).game_dir(game_dir)
    if game_dir is not None and not resolved_game_dir.is_dir():
        raise InstallError("E_GAME_NOT_FOUND", f"{resolved_game_dir} is not a directory")
    needs_game_dir = bool(manifest.install) or any(
        "{game_dir}" in part for part in manifest.launch or []
    )
    if needs_game_dir and resolved_game_dir is None:
        tried = (
            ", ".join(str(p) for p in manifest.game_dir_candidates()) or "no candidates"
        )
        raise InstallError("E_GAME_NOT_FOUND", f"tried {tried}")

    stopped = stop_leftovers(manifest.id)
    previous = read_receipt(manifest.id) or {}
    previous_files = {item["path"]: item for item in previous.get("files", [])}
    placed: list[dict[str, Any]] = []
    for artifact, to in _resolve_artifacts(manifest):
        assert resolved_game_dir is not None
        destination_dir = resolved_game_dir / to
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
        "source": str(manifest.root),
        "manifest": str(manifest.path),
        "game_dir": str(resolved_game_dir) if resolved_game_dir else None,
        "launcher": launcher.name,
        "files": placed,
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    receipt_path(manifest.id).write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return {**receipt, "stopped": stopped}


def verify_bridge(manifest: Manifest) -> dict[str, Any]:
    """Launch the game, wait for `hello`, then stop it."""

    from vidyagym.bridge.client import BridgeError, BridgeVersionMismatch
    from vidyagym.bridge.connection import BridgeConnection
    from vidyagym.launch.game import LaunchError

    try:
        connection = BridgeConnection.open(manifest, attach=False)
    except LaunchError as exc:
        raise InstallError("E_LAUNCHER_UNAVAILABLE", str(exc)) from exc
    except BridgeVersionMismatch as exc:
        raise InstallError("E_VERSION_MISMATCH", str(exc)) from exc
    except BridgeError as exc:
        raise InstallError("E_BRIDGE_NO_HELLO", str(exc)) from exc
    connection.close()
    hello = connection.hello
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
        command = pip_command("uninstall", f"vidyagym-{adapter_id}")
        subprocess.run(command, capture_output=True, text=True)
    receipt_path(adapter_id).unlink()
    return {"ok": True, "id": adapter_id, "removed": removed, "restored": restored}


def _code(code: str) -> dict[str, str]:
    return {"code": code, "fix": ERRORS[code][1]}


class InstalledChecks(CheckSuite):
    """Is an installed environment still intact? Nothing is launched."""

    receipt: dict[str, Any]
    manifest: Manifest

    def __init__(self, adapter_id: str):
        self.adapter_id = adapter_id

    @check("receipt", name="installed", **_code("E_NOT_INSTALLED"))
    def installed(self) -> str:
        receipt = read_receipt(self.adapter_id)
        if receipt is None:
            raise Fail(f"no receipt at {receipt_path(self.adapter_id)}")
        self.receipt = receipt
        return f"from {receipt['source']}"

    @check("manifest", name="manifest", **_code("E_MANIFEST_INVALID"))
    def manifest_valid(self) -> str:
        self.manifest = load_manifest(self.receipt["manifest"])
        return str(self.manifest.root)

    @check("package", **_code("E_REQUIREMENT_MISSING"))
    def requirements(self) -> str:
        results = check_requirements(self.manifest)
        missing = [f"{req} ({detail})" for req, ok, detail in results if not ok]
        if missing:
            raise Fail(f"missing {', '.join(missing)}")
        return ", ".join(req for req, _, _ in results) or "none declared"

    @check("package", **_code("E_NOT_INSTALLED"))
    def files(self) -> str:
        files = [Path(item["path"]) for item in self.receipt.get("files", [])]
        changed = [
            str(path)
            for path, item in zip(files, self.receipt.get("files", []))
            if not path.exists() or _sha256(path) != item["sha256"]
        ]
        if changed:
            raise Fail(f"changed or missing: {', '.join(changed)}")
        return f"{len(files)} file(s) as installed"

    @check("package", **_code("E_PIP_INSTALL"))
    def plugin_registered(self) -> str:
        from vidyagym.registry import plugins

        if self.adapter_id not in plugins():
            raise Fail(f"vidyagym-{self.adapter_id} is not pip-installed")
        return f"vidyagym-{self.adapter_id}"


def doctor_package(adapter_id: str) -> Report:
    """Check one installed environment without launching it."""

    return InstalledChecks(adapter_id).run()
