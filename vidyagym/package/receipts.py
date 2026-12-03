"""Atomic persistence, v1->v2 migration, backup restoration, and rollback for install receipts."""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from vidyagym.integrity import sha256_file
from vidyagym.package.manifest import ManifestError, load_manifest
from vidyagym.package.receipt import (
    BackupMetadata,
    InstallReceipt,
    OwnershipMarker,
    ReceiptArtifact,
    ReceiptGame,
    ReceiptSource,
)
from vidyagym.paths import installs_dir


def timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def contained(path: Path, root: Path) -> bool:
    path, root = path.resolve(), root.resolve()
    return path == root or root in path.parents


def backup_root(install_id: str) -> Path:
    return installs_dir() / "backups" / install_id


def backup_metadata(path: Path) -> BackupMetadata:
    return BackupMetadata(
        path=str(path), sha256=sha256_file(path), size=path.stat().st_size
    )


def copy_verified(source: Path, destination: Path, expected: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    actual = sha256_file(destination)
    if actual != expected:
        destination.unlink(missing_ok=True)
        raise OSError(
            f"digest mismatch copying {source} to {destination}: "
            f"expected {expected}, got {actual}"
        )


def make_backup(source: Path, destination: Path) -> BackupMetadata | None:
    if not source.is_file():
        return None
    digest = sha256_file(source)
    copy_verified(source, destination, digest)
    return backup_metadata(destination)


def restore_backup(backup: BackupMetadata, destination: Path) -> bool:
    source = Path(backup.path)
    if not source.is_file() or sha256_file(source) != backup.sha256:
        return False
    temporary = destination.with_name(f".{destination.name}.vidyagym-restore.tmp")
    try:
        copy_verified(source, temporary, backup.sha256)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def rollback_path(artifact: ReceiptArtifact, install_id: str) -> Path | None:
    if artifact.rollback_backup is not None:
        return Path(artifact.rollback_backup.path)
    candidate = backup_root(install_id) / "rollback"
    matches = list(candidate.glob(f"*-{Path(artifact.destination).name}"))
    return matches[0] if len(matches) == 1 else None


def artifact_alias(artifact: ReceiptArtifact) -> dict[str, Any]:
    return {
        "path": artifact.destination,
        "sha256": artifact.installed_sha256,
        "backup": artifact.backup.path if artifact.backup else None,
    }


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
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


class ReceiptStore:
    """Single owner of `~/.vidyagym/installed/<adapter_id>.json` receipts."""

    @staticmethod
    def path(adapter_id: str) -> Path:
        return installs_dir() / f"{adapter_id}.json"

    def write(self, receipt: InstallReceipt | dict[str, Any]) -> dict[str, Any]:
        typed = (
            receipt
            if isinstance(receipt, InstallReceipt)
            else InstallReceipt.model_validate(receipt)
        )
        data = typed.model_dump(mode="json", by_alias=True)
        write_json_atomic(self.path(typed.adapter_id), data)
        return data

    def read_raw(self, adapter_id: str) -> InstallReceipt | None:
        """Read receipt without running interrupted-install rollback recovery."""
        p = self.path(adapter_id)
        if not p.is_file():
            return None
        return InstallReceipt.model_validate_json(p.read_text(encoding="utf-8"))

    def read(self, adapter_id: str) -> InstallReceipt | None:
        """Read typed v2 receipt, migrating legacy v1 and recovering interrupted installs."""
        p = self.path(adapter_id)
        if not p.is_file():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        receipt = (
            InstallReceipt.model_validate(data)
            if data.get("schema") == 2
            else self._migrate_v1(data)
        )
        if data.get("schema") != 2:
            self.write(receipt)
        if receipt.state == "preparing":
            receipt = self.rollback(receipt, "interrupted installation")
        return receipt

    def read_dict(self, adapter_id: str) -> dict[str, Any] | None:
        receipt = self.read(adapter_id)
        return (
            receipt.model_dump(mode="json", by_alias=True)
            if receipt is not None
            else None
        )

    def delete(self, adapter_id: str) -> None:
        self.path(adapter_id).unlink(missing_ok=True)

    def rollback(self, receipt: InstallReceipt, failure: str) -> InstallReceipt:
        """Undo any artifacts placed by `receipt`, restore backups, and mark failed."""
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
                p = rollback_path(artifact, receipt.install_id)
                rollback = backup_metadata(p) if p and p.is_file() else None
            if rollback is not None and not destination.exists():
                restore_backup(rollback, destination)
        shutil.rmtree(installs_dir() / "staging" / receipt.install_id, ignore_errors=True)
        failed = receipt.model_copy(update={"state": "failed", "failure": failure})
        self.write(failed)
        return failed

    @staticmethod
    def _migrate_v1(data: dict[str, Any]) -> InstallReceipt:
        adapter_id = str(data.get("id") or data.get("adapter_id"))
        install_id = uuid.uuid4().hex
        created_at = str(data.get("installed_at") or timestamp())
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
                external = backup_root(install_id) / "owned" / f"{index}-{destination.name}"
                copy_verified(legacy_backup, external, sha256_file(legacy_backup))
                legacy_backup.unlink()
                backup = backup_metadata(external)
            relative = (
                destination.relative_to(game_root).as_posix()
                if game_root is not None and contained(destination, game_root)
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
                snapshot = load_manifest(manifest_path).model_dump(
                    mode="json", by_alias=True
                )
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


def receipt_path(adapter_id: str) -> Path:
    return ReceiptStore.path(adapter_id)


def write_receipt(receipt: InstallReceipt | dict[str, Any]) -> dict[str, Any]:
    return ReceiptStore().write(receipt)


def read_typed_receipt(adapter_id: str) -> InstallReceipt | None:
    return ReceiptStore().read(adapter_id)


def read_receipt(adapter_id: str) -> dict[str, Any] | None:
    return ReceiptStore().read_dict(adapter_id)


__all__ = [
    "ReceiptStore",
    "artifact_alias",
    "backup_metadata",
    "backup_root",
    "contained",
    "copy_verified",
    "make_backup",
    "read_receipt",
    "read_typed_receipt",
    "receipt_path",
    "restore_backup",
    "rollback_path",
    "timestamp",
    "write_json_atomic",
    "write_receipt",
]
