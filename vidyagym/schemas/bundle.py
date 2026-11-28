"""Clean, typed Pydantic models for an environment bundle, its mod attachment, live game
session, qualification identity, and creation provenance."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .models import (
    ArtifactFingerprint,
    Compatibility,
    GameFingerprint,
    QualificationIdentity,
    SourceFingerprint,
    StrictModel,
)

CreationStage = Literal[
    "scaffold",
    "inspect",
    "build",
    "preflight",
    "attach",
    "detach",
    "launch",
    "bridge_check",
    "play",
    "qualify",
    "commit",
    "rollback",
]
ModFileStatus = Literal["attached", "detached", "modified", "missing_source"]
AttachmentState = Literal["preparing", "provisional", "committed", "failed"]


class ModFile(StrictModel):
    """One bridge/mod artifact declared by an environment bundle and its live state in the game."""

    role: str = "bridge"
    source: str | None = None
    """Path inside the bundle directory (for example `bridge/build/vidyagym_bridge.dll`)."""
    target: str
    """Full destination path inside the game installation."""
    relative_target: str
    """Destination path relative to `game_dir`."""
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    size: int = Field(default=0, ge=0)
    backup: str | None = None
    """Displaced original file backed up outside `game_dir`, if any."""
    status: ModFileStatus

    @property
    def attached(self) -> bool:
        return self.status == "attached"


class ModAttachment(StrictModel):
    """Current attachment of a bundle's mod files into the target game installation."""

    install_id: str
    generation: int = Field(ge=1)
    state: AttachmentState
    game_dir: str | None = None
    launcher: str | None = None
    attached_at: str
    committed_at: str | None = None
    build_run_id: str | None = None
    source_fingerprint: SourceFingerprint | None = None
    game_fingerprint: GameFingerprint | None = None
    files: tuple[ModFile, ...] = ()

    @property
    def provisional(self) -> bool:
        return self.state == "provisional"

    @property
    def is_attached(self) -> bool:
        return bool(self.files) and all(item.attached for item in self.files)

    @property
    def is_clean(self) -> bool:
        return all(item.status != "modified" for item in self.files)


class DetachReport(StrictModel):
    """Outcome of detaching a bundle's mod files from the game directory."""

    adapter_id: str
    removed: tuple[str, ...] = ()
    restored: tuple[str, ...] = ()
    preserved: tuple[str, ...] = ()


class GameSession(StrictModel):
    """Live or most recent managed game process for an environment bundle."""

    run_id: str | None = None
    adapter_id: str
    port: int = Field(ge=1, le=65535)
    pid: int | None = None
    state: str
    alive: bool
    wedged: bool = False
    method: str | None = None
    command: tuple[str, ...] = ()
    log_path: str | None = None


class CreationStep(StrictModel):
    """One recorded step in how an environment bundle was created, attached, or verified."""

    stage: CreationStage
    timestamp: str
    ok: bool = True
    summary: str
    command: tuple[str, ...] = ()
    duration_s: float | None = Field(default=None, ge=0)
    artifacts: tuple[ArtifactFingerprint, ...] = ()
    error: str | None = None


class CreationTrace(StrictModel):
    """Portable provenance stored at `evidence/creation_trace.json` inside a bundle."""

    schema_version: int = 1
    adapter_id: str
    build_run_id: str | None = None
    prompt: str | None = None
    harness: str | None = None
    created_at: str
    updated_at: str
    vidyagym_version: str
    vendor_revision: str
    source_fingerprint: SourceFingerprint | None = None
    game_fingerprint: GameFingerprint | None = None
    steps: tuple[CreationStep, ...] = ()
    qualification_reports: dict[str, str] = Field(default_factory=dict)


class BundleSnapshot(StrictModel):
    """Complete, self-contained view of an environment bundle for users and coding agents."""

    id: str
    display_name: str
    root: str
    game_dir: str | None = None
    tasks: dict[str, str]
    compatibility: Compatibility
    source_fingerprint: SourceFingerprint
    game_fingerprint: GameFingerprint | None = None
    mods: tuple[ModFile, ...] = ()
    attachment: ModAttachment | None = None
    session: GameSession | None = None
    trace: CreationTrace | None = None


__all__ = [
    "AttachmentState",
    "BundleSnapshot",
    "CreationStage",
    "CreationStep",
    "CreationTrace",
    "DetachReport",
    "GameSession",
    "ModAttachment",
    "ModFile",
    "ModFileStatus",
    "QualificationIdentity",
]
