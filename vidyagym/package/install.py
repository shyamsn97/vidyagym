"""`vidyagym install` / `uninstall` / package doctor, with receipts and stable error codes."""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Any

from vidyagym.checks import CheckSuite, Fail, check
from vidyagym.integrity import sha256_file
from vidyagym.package.manifest import Manifest, ManifestError, load_manifest
from vidyagym.paths import installs_dir
from vidyagym.schemas import Report

from .fingerprints import manifest_game_fingerprint, source_fingerprint
from .receipt import (
    BackupMetadata,
    InstallReceipt,
    OwnershipMarker,
    ReceiptArtifact,
    ReceiptGame,
    ReceiptSource,
)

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


def receipt_path(adapter_id: str) -> Path:
    return installs_dir() / f"{adapter_id}.json"


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_receipt(receipt: InstallReceipt | dict[str, Any]) -> dict[str, Any]:
    """Validate and atomically persist a receipt, returning its JSON representation."""

    typed = (
        receipt
        if isinstance(receipt, InstallReceipt)
        else InstallReceipt.model_validate(receipt)
    )
    data = typed.model_dump(mode="json", by_alias=True)
    _write_json_atomic(receipt_path(typed.adapter_id), data)
    return data


def _backup_root(install_id: str) -> Path:
    return installs_dir() / "backups" / install_id


def _backup_metadata(path: Path) -> BackupMetadata:
    return BackupMetadata(
        path=str(path), sha256=sha256_file(path), size=path.stat().st_size
    )


def _copy_verified(source: Path, destination: Path, expected: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    actual = sha256_file(destination)
    if actual != expected:
        destination.unlink(missing_ok=True)
        raise OSError(
            f"digest mismatch copying {source} to {destination}: "
            f"expected {expected}, got {actual}"
        )


def _legacy_to_v2(data: dict[str, Any]) -> InstallReceipt:
    adapter_id = str(data.get("id") or data.get("adapter_id"))
    install_id = uuid.uuid4().hex
    created_at = str(data.get("installed_at") or _timestamp())
    game_root = Path(data["game_dir"]).resolve() if data.get("game_dir") else None
    artifacts: list[ReceiptArtifact] = []
    compatibility_files: list[dict[str, Any]] = []
    for index, item in enumerate(data.get("files", [])):
        destination = Path(item["path"]).expanduser().resolve()
        digest = str(item.get("sha256") or "")
        size = destination.stat().st_size if destination.is_file() else 0
        backup: BackupMetadata | None = None
        legacy_backup = Path(item["backup"]) if item.get("backup") else None
        if legacy_backup is not None and legacy_backup.is_file():
            external = _backup_root(install_id) / "owned" / f"{index}-{destination.name}"
            _copy_verified(legacy_backup, external, sha256_file(legacy_backup))
            legacy_backup.unlink()
            backup = _backup_metadata(external)
        relative = (
            destination.relative_to(game_root).as_posix()
            if game_root is not None and _contained(destination, game_root)
            else destination.name
        )
        marker = OwnershipMarker(
            adapter_id=adapter_id,
            install_id=install_id,
            artifact_sha256=digest,
        )
        artifact = ReceiptArtifact(
            source=None,
            source_sha256=digest,
            destination=str(destination),
            relative_destination=relative,
            installed_sha256=digest,
            size=size,
            backup=backup,
            owner_marker=marker,
            committed=True,
        )
        artifacts.append(artifact)
        compatibility_files.append(
            {
                "path": str(destination),
                "sha256": digest,
                "backup": backup.path if backup else None,
            }
        )
    snapshot: dict[str, Any] = {}
    manifest_path = data.get("manifest")
    if manifest_path:
        try:
            snapshot = load_manifest(manifest_path).model_dump(mode="json", by_alias=True)
        except ManifestError:
            pass
    return InstallReceipt(
        adapter_id=adapter_id,
        install_id=install_id,
        generation=1,
        state="committed",
        created_at=created_at,
        committed_at=created_at,
        manifest_snapshot=snapshot,
        source_identity=ReceiptSource(display_path=data.get("source")),
        game_identity=ReceiptGame(root=data.get("game_dir")),
        artifacts=tuple(artifacts),
        id=adapter_id,
        source=data.get("source"),
        manifest=manifest_path,
        game_dir=data.get("game_dir"),
        launcher=data.get("launcher"),
        files=tuple(compatibility_files),
        installed_at=created_at,
    )


def read_typed_receipt(adapter_id: str) -> InstallReceipt | None:
    path = receipt_path(adapter_id)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    receipt = (
        InstallReceipt.model_validate(data)
        if data.get("schema") == 2
        else _legacy_to_v2(data)
    )
    if data.get("schema") != 2:
        write_receipt(receipt)
    if receipt.state == "preparing":
        receipt = _rollback_receipt(receipt, "interrupted installation")
    return receipt


def read_receipt(adapter_id: str) -> dict[str, Any] | None:
    receipt = read_typed_receipt(adapter_id)
    return (
        receipt.model_dump(mode="json", by_alias=True)
        if receipt is not None
        else None
    )


def _timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _contained(path: Path, root: Path) -> bool:
    path, root = path.resolve(), root.resolve()
    return path == root or root in path.parents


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
        if not _contained(matches[0], manifest.root):
            raise InstallError(
                "E_MANIFEST_INVALID",
                f"install source escapes the package directory: {step.from_!r}",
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
    _resolve_artifacts(manifest)
    receipt = host().install_mod(manifest, game_dir)
    if verify:
        receipt["verified"] = verify_bridge(manifest)
    return {"ok": True, **receipt}


def place(manifest: Manifest, game_dir: str | Path | None = None) -> dict[str, Any]:
    """Transactionally place built bridge artifacts into the game."""

    from vidyagym.runtime.launch.game import stop_leftovers
    from vidyagym.runtime.launch.launchers import UnsupportedPlatform, select_launcher
    from vidyagym.package.package import Package
    from vidyagym import ownership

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
    previous = read_typed_receipt(manifest.id)
    build_run_id = ownership.active_run_id()
    if build_run_id:
        ownership.begin_install(
            manifest.id,
            previous.model_dump(mode="json", by_alias=True) if previous else None,
        )
        if not ownership.preflight_done(manifest.id):
            _vanilla_preflight(manifest, resolved_game_dir)
    install_id = uuid.uuid4().hex
    generation = (previous.generation if previous else 0) + 1
    created_at = _timestamp()
    root = resolved_game_dir.resolve() if resolved_game_dir else None
    resolved = _resolve_artifacts(manifest)
    source_identity = source_fingerprint(manifest.root)
    game_identity = (
        manifest_game_fingerprint(manifest, game_dir=root) if root is not None else None
    )
    previous_artifacts = {
        item.destination: item for item in previous.artifacts
    } if previous else {}
    staged: list[tuple[Path, Path, str]] = []
    staging_root = installs_dir() / "staging" / install_id

    try:
        for index, (source, to) in enumerate(resolved):
            if root is None:
                raise InstallError("E_GAME_NOT_FOUND", "install requires a game directory")
            destination = _safe_destination(root, to, source.name)
            digest = sha256_file(source)
            staged_path = staging_root / f"{index}-{source.name}"
            _copy_verified(source, staged_path, digest)
            staged.append((source, destination, digest))

        receipt = InstallReceipt(
            adapter_id=manifest.id,
            install_id=install_id,
            generation=generation,
            state="preparing",
            build_run_id=build_run_id,
            created_at=created_at,
            manifest_snapshot=manifest.model_dump(mode="json", by_alias=True),
            source_identity=ReceiptSource(
                fingerprint=source_identity, display_path=str(manifest.root)
            ),
            game_identity=ReceiptGame(
                root=str(root) if root else None, fingerprint=game_identity
            ),
            id=manifest.id,
            source=str(manifest.root),
            manifest=str(manifest.path),
            game_dir=str(root) if root else None,
            launcher=launcher.name,
            installed_at=created_at,
        )
        write_receipt(receipt)

        for index, ((source, destination, digest), (_, staged_path, _)) in enumerate(
            zip(staged, _staged_paths(staged, staging_root))
        ):
            destination.parent.mkdir(parents=True, exist_ok=True)
            rollback_backup = _make_backup(
                destination, _backup_root(install_id) / "rollback" / f"{index}-{destination.name}"
            )
            prior = previous_artifacts.get(str(destination))
            inherited = (
                prior.backup
                if prior is not None
                and destination.is_file()
                and sha256_file(destination) == prior.installed_sha256
                else None
            )
            backup = inherited or (
                _make_backup(
                    destination,
                    _backup_root(install_id) / "owned" / f"{index}-{destination.name}",
                )
                if destination.exists()
                else None
            )
            artifact = ReceiptArtifact(
                source=source.relative_to(manifest.root).as_posix(),
                source_sha256=digest,
                destination=str(destination),
                relative_destination=destination.relative_to(root).as_posix(),
                installed_sha256=digest,
                size=source.stat().st_size,
                backup=backup,
                rollback_backup=rollback_backup,
                owner_marker=OwnershipMarker(
                    adapter_id=manifest.id,
                    install_id=install_id,
                    artifact_sha256=digest,
                ),
            )
            receipt = _with_artifact(receipt, artifact)
            write_receipt(receipt)

            temporary = destination.with_name(
                f".{destination.name}.vidyagym-{install_id}.tmp"
            )
            try:
                _copy_verified(staged_path, temporary, digest)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            artifact = artifact.model_copy(update={"committed": True})
            receipt = _replace_last_artifact(receipt, artifact)
            write_receipt(receipt)

        committed_at = _timestamp() if build_run_id is None else None
        artifacts = tuple(
            item.model_copy(
                update={"rollback_backup": None if build_run_id is None else item.rollback_backup}
            )
            for item in receipt.artifacts
        )
        compatibility_files = tuple(_artifact_alias(item) for item in artifacts)
        receipt = receipt.model_copy(
            update={
                "state": "committed" if build_run_id is None else "provisional",
                "committed_at": committed_at,
                "artifacts": artifacts,
                "files": compatibility_files,
            }
        )
        write_receipt(receipt)
        if build_run_id is None:
            for item in receipt.artifacts:
                rollback = _rollback_path(item, install_id)
                if rollback is not None:
                    rollback.unlink(missing_ok=True)
        else:
            ownership.record_install(
                manifest.id, receipt.model_dump(mode="json", by_alias=True)
            )
        shutil.rmtree(staging_root, ignore_errors=True)
        if manifest.root.is_dir():
            from vidyagym.package.bundle import record_creation_step
            from vidyagym.schemas import ArtifactFingerprint

            record_creation_step(
                manifest.root,
                manifest.id,
                "attach",
                f"attached {len(receipt.artifacts)} mod file(s) ({receipt.state}, gen {receipt.generation})",
                artifacts=tuple(
                    ArtifactFingerprint(
                        path=item.source,
                        sha256=item.installed_sha256,
                        size=item.size,
                    )
                    for item in receipt.artifacts
                ),
                build_run_id=build_run_id,
                game_fp=game_identity,
            )
        return {
            **receipt.model_dump(mode="json", by_alias=True),
            "stopped": stopped,
        }
    except BaseException as exc:
        shutil.rmtree(staging_root, ignore_errors=True)
        current = _read_unrecovered(manifest.id)
        if current is not None and current.install_id == install_id:
            _rollback_receipt(current, f"{type(exc).__name__}: {exc}")
            if previous is not None:
                write_receipt(previous)
        if isinstance(exc, (InstallError, KeyboardInterrupt, SystemExit)):
            raise
        raise InstallError("E_INSTALL_FAILED", str(exc)) from exc


def _vanilla_preflight(manifest: Manifest, game_dir: Path | None) -> None:
    """Bounded, unmodified launch/clean-stop proof before a build run places artifacts."""

    from vidyagym import ownership
    from vidyagym.runtime.launch.game import CLEAN, Game, LaunchError

    if not manifest.launch:
        raise InstallError(
            "E_INSTALL_FAILED",
            f"{manifest.id}: builder-owned install requires a launch command for vanilla preflight",
        )
    handle = None
    try:
        handle = Game(manifest.launch_spec(), game_dir=game_dir).launch()
        deadline = time.monotonic() + min(1.0, manifest.ready_timeout_s)
        while handle.alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        result = handle.stop()
        terminal = result["terminal_state"]
        if terminal != CLEAN:
            ownership.record_preflight(manifest.id, "failed", terminal_state=terminal)
            if manifest.root.is_dir():
                from vidyagym.package.bundle import record_creation_step

                record_creation_step(
                    manifest.root,
                    manifest.id,
                    "preflight",
                    f"vanilla preflight stop ended in {terminal}",
                    ok=False,
                    command=manifest.launch,
                    error=f"terminal_state={terminal}",
                )
            raise InstallError(
                "E_INSTALL_FAILED",
                f"{manifest.id}: vanilla preflight stop ended in {terminal}",
            )
        ownership.record_preflight(manifest.id, "clean", terminal_state=terminal)
        if manifest.root.is_dir():
            from vidyagym.package.bundle import record_creation_step

            record_creation_step(
                manifest.root,
                manifest.id,
                "preflight",
                "vanilla preflight launched and stopped cleanly",
                command=manifest.launch,
            )
    except InstallError:
        raise
    except (LaunchError, OSError) as exc:
        ownership.record_preflight(manifest.id, "failed", error=str(exc))
        if manifest.root.is_dir():
            from vidyagym.package.bundle import record_creation_step

            record_creation_step(
                manifest.root,
                manifest.id,
                "preflight",
                "vanilla preflight failed to launch",
                ok=False,
                command=manifest.launch,
                error=str(exc),
            )
        raise InstallError(
            "E_INSTALL_FAILED", f"{manifest.id}: vanilla preflight failed: {exc}"
        ) from exc


def finalize_build_run(success: bool, *, reason: str | None = None) -> None:
    """Commit or roll back every provisional receipt owned by the active build run."""

    from vidyagym import ownership

    journal = ownership.load()
    if journal is None:
        return
    packages = journal.get("packages", {})
    if success:
        for adapter_id, package in packages.items():
            installs = package.get("installs", [])
            if not installs:
                continue
            latest = InstallReceipt.model_validate(installs[-1])
            current = _read_unrecovered(adapter_id)
            if current is None or current.install_id != latest.install_id:
                raise InstallError(
                    "E_INSTALL_FAILED",
                    f"{adapter_id}: provisional receipt changed before build commit",
                )
            artifacts = tuple(
                item.model_copy(update={"rollback_backup": None})
                for item in current.artifacts
            )
            committed = current.model_copy(
                update={
                    "state": "committed",
                    "committed_at": _timestamp(),
                    "artifacts": artifacts,
                }
            )
            write_receipt(committed)
            source_dir = Path(committed.source) if committed.source else None
            if source_dir is not None and source_dir.is_dir():
                from vidyagym.package.bundle import record_creation_step

                record_creation_step(
                    source_dir,
                    adapter_id,
                    "commit",
                    f"committed provisional install generation {committed.generation}",
                    build_run_id=committed.build_run_id,
                )
            for snapshot in installs:
                provisional = InstallReceipt.model_validate(snapshot)
                for item in provisional.artifacts:
                    rollback = _rollback_path(item, provisional.install_id)
                    if rollback is not None:
                        rollback.unlink(missing_ok=True)
        ownership.mark_finished("committed")
        return

    for adapter_id, package in packages.items():
        installs = package.get("installs", [])
        for snapshot in reversed(installs):
            provisional = InstallReceipt.model_validate(snapshot)
            _rollback_receipt(provisional, reason or "build run failed")
        baseline = package.get("baseline_receipt")
        if baseline is None:
            receipt_path(adapter_id).unlink(missing_ok=True)
        else:
            write_receipt(baseline)
        if installs:
            last = InstallReceipt.model_validate(installs[-1])
            source_dir = Path(last.source) if last.source else None
            if source_dir is not None and source_dir.is_dir():
                from vidyagym.package.bundle import record_creation_step

                record_creation_step(
                    source_dir,
                    adapter_id,
                    "rollback",
                    f"rolled back provisional install ({reason or 'build run failed'})",
                    ok=False,
                    error=reason or "build run failed",
                    build_run_id=last.build_run_id,
                )
    ownership.mark_finished("rolled_back", failure=reason or "build run failed")


def _safe_destination(root: Path, target_dir: str, filename: str) -> Path:
    relative = Path(target_dir)
    if relative.is_absolute():
        raise InstallError(
            "E_MANIFEST_INVALID", f"install destination must be relative: {target_dir!r}"
        )
    destination = (root / relative / filename).resolve()
    if not _contained(destination, root):
        raise InstallError(
            "E_MANIFEST_INVALID",
            f"install destination escapes the game directory: {target_dir!r}",
        )
    return destination


def _staged_paths(
    staged: list[tuple[Path, Path, str]], staging_root: Path
) -> list[tuple[Path, Path, str]]:
    return [
        (source, staging_root / f"{index}-{source.name}", digest)
        for index, (source, _, digest) in enumerate(staged)
    ]


def _make_backup(source: Path, destination: Path) -> BackupMetadata | None:
    if not source.is_file():
        return None
    digest = sha256_file(source)
    _copy_verified(source, destination, digest)
    return _backup_metadata(destination)


def _artifact_alias(artifact: ReceiptArtifact) -> dict[str, Any]:
    return {
        "path": artifact.destination,
        "sha256": artifact.installed_sha256,
        "backup": artifact.backup.path if artifact.backup else None,
    }


def _with_artifact(
    receipt: InstallReceipt, artifact: ReceiptArtifact
) -> InstallReceipt:
    artifacts = (*receipt.artifacts, artifact)
    return receipt.model_copy(
        update={
            "artifacts": artifacts,
            "files": tuple(_artifact_alias(item) for item in artifacts),
        }
    )


def _replace_last_artifact(
    receipt: InstallReceipt, artifact: ReceiptArtifact
) -> InstallReceipt:
    artifacts = (*receipt.artifacts[:-1], artifact)
    return receipt.model_copy(
        update={
            "artifacts": artifacts,
            "files": tuple(_artifact_alias(item) for item in artifacts),
        }
    )


def _read_unrecovered(adapter_id: str) -> InstallReceipt | None:
    path = receipt_path(adapter_id)
    if not path.is_file():
        return None
    return InstallReceipt.model_validate_json(path.read_text(encoding="utf-8"))


def _rollback_path(artifact: ReceiptArtifact, install_id: str) -> Path | None:
    if artifact.rollback_backup is not None:
        return Path(artifact.rollback_backup.path)
    candidate = _backup_root(install_id) / "rollback"
    matches = list(candidate.glob(f"*-{Path(artifact.destination).name}"))
    return matches[0] if len(matches) == 1 else None


def _restore_backup(backup: BackupMetadata, destination: Path) -> bool:
    source = Path(backup.path)
    if not source.is_file() or sha256_file(source) != backup.sha256:
        return False
    temporary = destination.with_name(f".{destination.name}.vidyagym-restore.tmp")
    try:
        _copy_verified(source, temporary, backup.sha256)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def _rollback_receipt(receipt: InstallReceipt, failure: str) -> InstallReceipt:
    for artifact in reversed(receipt.artifacts):
        destination = Path(artifact.destination)
        destination.with_name(
            f".{destination.name}.vidyagym-{receipt.install_id}.tmp"
        ).unlink(missing_ok=True)
        if (
            destination.is_file()
            and sha256_file(destination) == artifact.installed_sha256
        ):
            destination.unlink()
        rollback = artifact.rollback_backup
        if rollback is None:
            path = _rollback_path(artifact, receipt.install_id)
            rollback = _backup_metadata(path) if path and path.is_file() else None
        if rollback is not None and not destination.exists():
            _restore_backup(rollback, destination)
    shutil.rmtree(installs_dir() / "staging" / receipt.install_id, ignore_errors=True)
    failed = receipt.model_copy(update={"state": "failed", "failure": failure})
    write_receipt(failed)
    return failed


def verify_bridge(manifest: Manifest) -> dict[str, Any]:
    """Launch the game, wait for `hello`, then stop it."""

    from vidyagym.runtime.bridge.client import BridgeError, BridgeVersionMismatch
    from vidyagym.runtime.bridge.connection import BridgeConnection
    from vidyagym.runtime.launch.game import LaunchError
    from vidyagym.package.plugin import BoundGameOperations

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


def uninstall(adapter_id: str, *, pip: bool = True) -> dict[str, Any]:
    receipt = read_typed_receipt(adapter_id)
    if receipt is None:
        raise InstallError(
            "E_NOT_INSTALLED", f"no receipt at {receipt_path(adapter_id)}"
        )
    removed, restored, preserved = [], [], []
    for item in receipt.artifacts:
        path = Path(item.destination)
        if path.is_file():
            if sha256_file(path) == item.installed_sha256:
                path.unlink()
                removed.append(str(path))
            else:
                preserved.append(str(path))
        elif path.exists():
            preserved.append(str(path))
        if item.backup is not None:
            if path.exists():
                preserved.append(item.backup.path)
            elif _restore_backup(item.backup, path):
                restored.append(str(path))
                Path(item.backup.path).unlink(missing_ok=True)
    if pip:
        command = pip_command("uninstall", f"vidyagym-{adapter_id}")
        subprocess.run(command, capture_output=True, text=True)
    receipt_path(adapter_id).unlink()
    source_dir = Path(receipt.source) if receipt.source else None
    if source_dir is not None and source_dir.is_dir():
        from vidyagym.package.bundle import record_creation_step

        record_creation_step(
            source_dir,
            adapter_id,
            "detach",
            f"detached mod files (removed={len(removed)}, restored={len(restored)}, preserved={len(preserved)})",
        )
    return {
        "ok": True,
        "id": adapter_id,
        "removed": removed,
        "restored": restored,
        "preserved": sorted(set(preserved)),
    }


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
