"""`vidyagym install` / `uninstall` / package doctor, with receipts and stable error codes.

Delegates receipt I/O to `ReceiptStore` (`receipts.py`) and transactional artifact placement /
rollback / warm-restart diffing to `ModDeployer` (`deployer.py`).
"""

from __future__ import annotations

import importlib
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vidyagym.checks import CheckSuite, Fail, check
from vidyagym.integrity import sha256_file
from vidyagym.package.deployer import (
    ModDeployer,
    install_requires_game_restart,
    resolve_artifacts,
)
from vidyagym.package.manifest import Manifest, ManifestError, load_manifest
from vidyagym.package.receipts import (
    ReceiptStore,
    read_receipt,
    read_typed_receipt,
    receipt_path,
    write_receipt,
)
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
        "Use a host listed under Prerequisites.",
    ),
    "E_LAUNCHER_UNAVAILABLE": (
        "The launcher this host needs is not installed or configured.",
        "Follow the detail in the error; Windows games on Linux require umu-launcher.",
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
    "E_INSTALL_FAILED": (
        "The bridge artifacts could not be installed transactionally.",
        "Fix the reported filesystem error and rerun the install.",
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
        lines = (result.stdout + result.stderr).strip().splitlines()[0:1]
        found = lines[0] if lines else ""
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


# Backwards-compatible aliases delegating to `ModDeployer`
_resolve_artifacts = resolve_artifacts
_install_requires_game_restart = install_requires_game_restart


def place(manifest: Manifest, game_dir: str | Path | None = None) -> dict[str, Any]:
    return ModDeployer().deploy(manifest, game_dir=game_dir)


def finalize_build_run(success: bool, *, reason: str | None = None) -> None:
    ModDeployer().finalize_build_run(success, reason=reason)


def uninstall(adapter_id: str, *, pip: bool = True) -> dict[str, Any]:
    return ModDeployer().detach(adapter_id, pip=pip)


def install(
    package_dir: str | Path,
    *,
    game_dir: str | Path | None = None,
    pip: bool = True,
    build: bool = True,
    verify: bool = False,
) -> dict[str, Any]:
    """Install an environment package from its source directory; returns the receipt."""
    host = importlib.import_module("vidyagym.runtime.host").host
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
        started = time.monotonic()
        try:
            _run(manifest.build, root, "E_BRIDGE_BUILD")
        except InstallError as exc:
            from vidyagym.package.bundle import record_creation_step

            record_creation_step(
                root,
                manifest.id,
                "build",
                "bridge build failed",
                ok=False,
                command=manifest.build,
                duration_s=round(time.monotonic() - started, 3),
                error=exc.detail,
            )
            raise
        from vidyagym.package.bundle import record_creation_step
        from vidyagym.package.fingerprints import artifact_fingerprints

        built = artifact_fingerprints(manifest)
        record_creation_step(
            root,
            manifest.id,
            "build",
            f"built {len(built)} bridge artifact(s)",
            command=manifest.build,
            duration_s=round(time.monotonic() - started, 3),
            artifacts=built,
        )
    resolve_artifacts(manifest)
    receipt = host().install_mod(manifest, game_dir)
    if verify:
        receipt["verified"] = verify_bridge(manifest)
    return {"ok": True, **receipt}


def verify_bridge(manifest: Manifest) -> dict[str, Any]:
    """Launch the game, wait for `hello`, then stop it."""
    from vidyagym.package.plugin import BoundGameOperations
    from vidyagym.runtime.bridge.client import BridgeError, BridgeVersionMismatch
    from vidyagym.runtime.bridge.connection import BridgeConnection
    from vidyagym.runtime.launch.game import LaunchError

    try:
        connection = BridgeConnection.open(
            manifest.bridge_spec(), BoundGameOperations(manifest), attach=False
        )
    except LaunchError as exc:
        raise InstallError("E_LAUNCHER_UNAVAILABLE", str(exc)) from exc
    except BridgeVersionMismatch as exc:
        raise InstallError("E_VERSION_MISMATCH", str(exc)) from exc
    except BridgeError as exc:
        raise InstallError("E_BRIDGE_NO_HELLO", str(exc)) from exc
    connection.close()
    hello = connection.hello
    return {key: hello.get(key) for key in ("game", "game_version", "bridge_version")}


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
            if not path.exists() or sha256_file(path) != item["sha256"]
        ]
        if changed:
            raise Fail(f"changed or missing: {', '.join(changed)}")
        return f"{len(files)} file(s) as installed"

    @check("package", **_code("E_PIP_INSTALL"))
    def plugin_registered(self) -> str:
        from vidyagym.gym.registry import plugins

        if self.adapter_id not in plugins():
            raise Fail(f"vidyagym-{self.adapter_id} is not pip-installed")
        return f"vidyagym-{self.adapter_id}"


def doctor_package(adapter_id: str) -> Report:
    """Check one installed environment without launching it."""
    return InstalledChecks(adapter_id).run()


def format_install(result: dict[str, Any]) -> list[str]:
    """Format an `install()` receipt for human output."""
    lines = [f"installed {result['id']} from {result['source']}"]
    lines.extend(f"  placed {item['path']}" for item in result["files"])
    if result.get("verified"):
        lines.append(f"  bridge answered: {result['verified']}")
    return lines


def format_install_error(exc: InstallError) -> str:
    """Format an `InstallError` for terminal display."""
    data = exc.to_json()
    return f"ERROR {data['code']}: {data['summary']}\n{data['detail']}\nFix: {data['fix']}"


__all__ = [
    "ERRORS",
    "InstallError",
    "InstalledChecks",
    "ModDeployer",
    "ReceiptStore",
    "check_requirement",
    "check_requirements",
    "doctor_package",
    "finalize_build_run",
    "format_install",
    "format_install_error",
    "install",
    "pip_command",
    "pip_install_editable",
    "place",
    "read_receipt",
    "read_typed_receipt",
    "receipt_path",
    "uninstall",
    "verify_bridge",
    "write_receipt",
]
