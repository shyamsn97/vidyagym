"""Transactional mod-artifact deployment, warm-restart diffing, preflight, and rollback."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
import uuid
from glob import glob
from pathlib import Path
from typing import Any

from vidyagym.integrity import sha256_file
from vidyagym.package.fingerprints import manifest_game_fingerprint, source_fingerprint
from vidyagym.package.manifest import Manifest
from vidyagym.package.receipt import (
    InstallReceipt,
    OwnershipMarker,
    ReceiptArtifact,
    ReceiptGame,
    ReceiptSource,
)
from vidyagym.package.receipts import (
    ReceiptStore,
    artifact_alias,
    backup_root,
    contained,
    copy_verified,
    make_backup,
    restore_backup,
    rollback_path,
    timestamp,
)
from vidyagym.paths import installs_dir

_LAUNCH_RESTART_FIELDS: tuple[str, ...] = (
    "launch",
    "launch_via",
    "launch_headless",
    "port",
    "window",
    "game_writes",
    "settings_dirs",
    "fps_cap_args",
)


def resolve_artifacts(manifest: Manifest) -> list[tuple[Path, str]]:
    """Resolve each install step's built file and relative destination directory."""
    from vidyagym.package.install import InstallError
    from vidyagym.runtime.launch.launchers import host_os

    current_os = host_os()
    resolved: list[tuple[Path, str]] = []
    for step in manifest.install or []:
        if not step.applies_to(current_os):
            continue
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
        if not contained(matches[0], manifest.root):
            raise InstallError(
                "E_MANIFEST_INVALID",
                f"install source escapes the package directory: {step.from_!r}",
            )
        resolved.append((matches[0], step.to))
    return resolved


def _bridge_file_hashes(manifest: Manifest, fp: Any) -> dict[str, str]:
    """Return `{path: sha256}` for bridge files and package-relative paths referenced in `launch`."""
    launch_refs: set[str] = set()
    for token in manifest.launch or ():
        norm = token.replace("\\", "/").lstrip("./")
        if norm and not norm.startswith(("/", "{")) and (manifest.root / norm).is_file():
            launch_refs.add(norm)
    out: dict[str, str] = {}
    for entry in getattr(fp, "files", ()) or ():
        path = getattr(entry, "path", None)
        sha = getattr(entry, "sha256", None)
        if not path or not sha:
            continue
        if path.startswith("bridge/") or path in launch_refs:
            out[path] = sha
    return out


def install_requires_game_restart(
    manifest: Manifest,
    resolved: list[tuple[Path, str]],
    previous: InstallReceipt | None,
    source_identity: Any,
    *,
    needs_preflight: bool = False,
) -> bool:
    """Whether `place()` must stop a running game before updating the receipt.

    Pure Python/task/timing edits on a package with no `game_dir` artifacts, no `build:` step,
    and unchanged launch/bridge files leave a warm game running for fast iteration.
    """
    if previous is None or needs_preflight:
        return True
    if resolved or previous.artifacts:
        return True
    if manifest.build:
        return True
    prev_snap = previous.manifest_snapshot or {}
    cur_snap = manifest.model_dump(mode="json", by_alias=True)
    for field in _LAUNCH_RESTART_FIELDS:
        if prev_snap.get(field) != cur_snap.get(field):
            return True
    prev_fp = getattr(getattr(previous, "source_identity", None), "fingerprint", None)
    if prev_fp is None:
        return True
    return _bridge_file_hashes(manifest, prev_fp) != _bridge_file_hashes(
        manifest, source_identity
    )


def _safe_destination(root: Path, target_dir: str, filename: str) -> Path:
    from vidyagym.package.install import InstallError

    relative = Path(target_dir)
    if relative.is_absolute():
        raise InstallError(
            "E_MANIFEST_INVALID", f"install destination must be relative: {target_dir!r}"
        )
    destination = (root / relative / filename).resolve()
    if not contained(destination, root):
        raise InstallError(
            "E_MANIFEST_INVALID",
            f"install destination escapes the game directory: {target_dir!r}",
        )
    return destination


def _with_artifact(receipt: InstallReceipt, artifact: ReceiptArtifact) -> InstallReceipt:
    artifacts = (*receipt.artifacts, artifact)
    return receipt.model_copy(
        update={
            "artifacts": artifacts,
            "files": tuple(artifact_alias(item) for item in artifacts),
        }
    )


def _replace_last_artifact(
    receipt: InstallReceipt, artifact: ReceiptArtifact
) -> InstallReceipt:
    artifacts = (*receipt.artifacts[:-1], artifact)
    return receipt.model_copy(
        update={
            "artifacts": artifacts,
            "files": tuple(artifact_alias(item) for item in artifacts),
        }
    )


class ModDeployer:
    """Transactionally deploys, commits, rolls back, and detaches game-side bridge artifacts."""

    def __init__(self, receipts: ReceiptStore | None = None) -> None:
        self.receipts = receipts or ReceiptStore()

    def vanilla_preflight(self, manifest: Manifest, game_dir: Path | None) -> None:
        """Bounded, unmodified launch/clean-stop proof before a build run places artifacts."""
        from vidyagym import ownership
        from vidyagym.package.install import InstallError
        from vidyagym.runtime.launch.game import CLEAN, Game, LaunchError

        if not manifest.launch:
            raise InstallError(
                "E_INSTALL_FAILED",
                f"{manifest.id}: builder-owned install requires a launch command for vanilla preflight",
            )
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

    def deploy(
        self, manifest: Manifest, game_dir: str | Path | None = None
    ) -> dict[str, Any]:
        """Transactionally place built bridge artifacts into the game."""
        from vidyagym import ownership
        from vidyagym.package.install import InstallError
        from vidyagym.package.package import Package
        from vidyagym.runtime.launch.game import stop_leftovers
        from vidyagym.runtime.launch.launchers import UnsupportedPlatform, select_launcher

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
            parts = [str(p) for p in manifest.game_dir_candidates()]
            if manifest.steam_app is not None:
                parts.append(f"Steam app {manifest.steam_app}")
            tried = ", ".join(parts) or "no candidates"
            raise InstallError(
                "E_GAME_NOT_FOUND", f"tried {tried}; pass --game-dir <path>"
            )

        previous = self.receipts.read(manifest.id)
        build_run_id = ownership.active_run_id()
        resolved = resolve_artifacts(manifest)
        source_identity = source_fingerprint(manifest.root)
        needs_preflight = bool(build_run_id and not ownership.preflight_done(manifest.id))
        stopped = (
            stop_leftovers(manifest.id)
            if install_requires_game_restart(
                manifest,
                resolved,
                previous,
                source_identity,
                needs_preflight=needs_preflight,
            )
            else []
        )
        if build_run_id:
            ownership.begin_install(
                manifest.id,
                previous.model_dump(mode="json", by_alias=True) if previous else None,
            )
            if needs_preflight:
                self.vanilla_preflight(manifest, resolved_game_dir)

        install_id = uuid.uuid4().hex
        generation = (previous.generation if previous else 0) + 1
        created_at = timestamp()
        root = resolved_game_dir.resolve() if resolved_game_dir else None
        game_identity = (
            manifest_game_fingerprint(manifest, game_dir=root) if root is not None else None
        )
        previous_artifacts = (
            {item.destination: item for item in previous.artifacts} if previous else {}
        )
        staged: list[tuple[Path, Path, Path, str]] = []
        staging_root = installs_dir() / "staging" / install_id

        try:
            for index, (source, to) in enumerate(resolved):
                if root is None:
                    raise InstallError("E_GAME_NOT_FOUND", "install requires a game directory")
                destination = _safe_destination(root, to, source.name)
                digest = sha256_file(source)
                staged_path = staging_root / f"{index}-{source.name}"
                copy_verified(source, staged_path, digest)
                staged.append((source, destination, staged_path, digest))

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
            self.receipts.write(receipt)

            for index, (source, destination, staged_path, digest) in enumerate(staged):
                destination.parent.mkdir(parents=True, exist_ok=True)
                rollback_backup = make_backup(
                    destination,
                    backup_root(install_id) / "rollback" / f"{index}-{destination.name}",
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
                    make_backup(
                        destination,
                        backup_root(install_id) / "owned" / f"{index}-{destination.name}",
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
                self.receipts.write(receipt)

                temporary = destination.with_name(
                    f".{destination.name}.vidyagym-{install_id}.tmp"
                )
                try:
                    copy_verified(staged_path, temporary, digest)
                    os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
                artifact = artifact.model_copy(update={"committed": True})
                receipt = _replace_last_artifact(receipt, artifact)
                self.receipts.write(receipt)

            committed_at = timestamp() if build_run_id is None else None
            artifacts = tuple(
                item.model_copy(
                    update={
                        "rollback_backup": (
                            None if build_run_id is None else item.rollback_backup
                        )
                    }
                )
                for item in receipt.artifacts
            )
            compatibility_files = tuple(artifact_alias(item) for item in artifacts)
            receipt = receipt.model_copy(
                update={
                    "state": "committed" if build_run_id is None else "provisional",
                    "committed_at": committed_at,
                    "artifacts": artifacts,
                    "files": compatibility_files,
                }
            )
            self.receipts.write(receipt)
            if build_run_id is None:
                for item in receipt.artifacts:
                    rb = rollback_path(item, install_id)
                    if rb is not None:
                        rb.unlink(missing_ok=True)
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
            current = self.receipts.read_raw(manifest.id)
            if current is not None and current.install_id == install_id:
                self.receipts.rollback(current, f"{type(exc).__name__}: {exc}")
                if previous is not None:
                    self.receipts.write(previous)
            if isinstance(exc, (InstallError, KeyboardInterrupt, SystemExit)):
                raise
            raise InstallError("E_INSTALL_FAILED", str(exc)) from exc

    def finalize_build_run(self, success: bool, *, reason: str | None = None) -> None:
        """Commit or roll back every provisional receipt owned by the active build run."""
        from vidyagym import ownership
        from vidyagym.package.install import InstallError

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
                known_ids = {
                    InstallReceipt.model_validate(snapshot).install_id
                    for snapshot in installs
                }
                current = self.receipts.read_raw(adapter_id)
                if current is None:
                    continue
                if current.install_id != latest.install_id and current.install_id not in known_ids:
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
                        "committed_at": timestamp(),
                        "artifacts": artifacts,
                    }
                )
                self.receipts.write(committed)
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
                        rb = rollback_path(item, provisional.install_id)
                        if rb is not None:
                            rb.unlink(missing_ok=True)
            ownership.mark_finished("committed")
            return

        for adapter_id, package in packages.items():
            installs = package.get("installs", [])
            for snapshot in reversed(installs):
                provisional = InstallReceipt.model_validate(snapshot)
                self.receipts.rollback(provisional, reason or "build run failed")
            baseline = package.get("baseline_receipt")
            if baseline is None:
                self.receipts.delete(adapter_id)
            else:
                self.receipts.write(baseline)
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

    def detach(self, adapter_id: str, *, pip: bool = True) -> dict[str, Any]:
        from vidyagym.package.install import InstallError, pip_command

        receipt = self.receipts.read(adapter_id)
        if receipt is None:
            raise InstallError(
                "E_NOT_INSTALLED", f"no receipt at {self.receipts.path(adapter_id)}"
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
                elif restore_backup(item.backup, path):
                    restored.append(str(path))
                    Path(item.backup.path).unlink(missing_ok=True)
        if pip:
            command = pip_command("uninstall", f"vidyagym-{adapter_id}")
            subprocess.run(command, capture_output=True, text=True)
        self.receipts.delete(adapter_id)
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


__all__ = [
    "ModDeployer",
    "install_requires_game_restart",
    "resolve_artifacts",
]
