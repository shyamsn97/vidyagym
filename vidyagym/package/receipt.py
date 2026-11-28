"""Typed, source-independent installation receipts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from vidyagym.schemas import GameFingerprint, SourceFingerprint


class ReceiptModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class ReceiptSource(ReceiptModel):
    fingerprint: SourceFingerprint | None = None
    display_path: str | None = None


class ReceiptGame(ReceiptModel):
    root: str | None = None
    fingerprint: GameFingerprint | None = None


class BackupMetadata(ReceiptModel):
    path: str
    sha256: str
    size: int = Field(ge=0)


class OwnershipMarker(ReceiptModel):
    managed_by: Literal["vidyagym"] = "vidyagym"
    adapter_id: str
    install_id: str
    artifact_sha256: str


class ReceiptArtifact(ReceiptModel):
    role: str = "bridge"
    source: str | None = None
    source_sha256: str
    destination: str
    relative_destination: str
    installed_sha256: str
    size: int = Field(ge=0)
    backup: BackupMetadata | None = None
    rollback_backup: BackupMetadata | None = None
    owner_marker: OwnershipMarker
    committed: bool = False


class ReceiptVerification(ReceiptModel):
    bridge_hello: dict[str, Any] | None = None
    qualified: bool = False


class InstallReceipt(ReceiptModel):
    """Receipt v2 plus the flat v1 aliases consumed by existing callers."""

    schema_version: Literal[2] = Field(2, alias="schema", serialization_alias="schema")
    adapter_id: str
    install_id: str
    generation: int = Field(ge=1)
    state: Literal["preparing", "provisional", "committed", "failed"]
    build_run_id: str | None = None
    created_at: str
    committed_at: str | None = None
    failure: str | None = None
    manifest_snapshot: dict[str, Any]
    source_identity: ReceiptSource
    game_identity: ReceiptGame
    artifacts: tuple[ReceiptArtifact, ...] = ()
    verification: ReceiptVerification = Field(default_factory=ReceiptVerification)

    # Compatibility aliases retained for callers that consume receipt dictionaries.
    id: str
    source: str | None = None
    manifest: str | None = None
    game_dir: str | None = None
    launcher: str | None = None
    files: tuple[dict[str, Any], ...] = ()
    installed_at: str


__all__ = [
    "BackupMetadata",
    "InstallReceipt",
    "OwnershipMarker",
    "ReceiptArtifact",
    "ReceiptGame",
    "ReceiptSource",
    "ReceiptVerification",
]
