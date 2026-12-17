"""Single source of truth for qualification identity freshness across tasks.

Used identically by `vidyagym package check`, `VerifyGate`, `StructuralCache`, and
`WorkspaceInspector` so qualification validity rules never drift between modules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vidyagym._version import __version__
from vidyagym.integrity import sha256_file
from vidyagym.package.fingerprints import (
    artifact_fingerprints,
    manifest_game_fingerprint,
    source_fingerprint,
)
from vidyagym.package.manifest import qualification_path
from vidyagym.package.package import Package
from vidyagym.package.receipt import InstallReceipt
from vidyagym.schemas import (
    ArtifactFingerprint,
    CORE_PROTOCOL_VERSION,
    GameFingerprint,
    QualificationIdentity,
    SourceFingerprint,
)


@dataclass(frozen=True)
class TaskQualificationStatus:
    """Freshness evaluation of one task's `evidence/qualification/<task>.json`."""

    task: str
    relative_path: Path
    report_path: Path
    exists: bool
    passed: bool
    failed_checks: tuple[str, ...] = ()
    stale_reasons: tuple[str, ...] = ()
    format_error: str | None = None

    @property
    def is_fresh_pass(self) -> bool:
        return (
            self.exists
            and self.passed
            and not self.failed_checks
            and not self.stale_reasons
            and self.format_error is None
        )


class QualificationFreshness:
    """Computes current package identity once and evaluates every task in `manifest.tasks`."""

    def __init__(self, package: Package, *, receipt: InstallReceipt | None = None) -> None:
        self.package = package
        self.manifest = package.manifest
        self.root = package.root
        self._receipt = receipt
        self._receipt_loaded = receipt is not None
        self._source_fp: SourceFingerprint | None = None
        self._artifacts: list[ArtifactFingerprint] | None = None
        self._live_game_fp: GameFingerprint | None = None
        self._live_game_fp_loaded = False

    @property
    def receipt(self) -> InstallReceipt | None:
        if not self._receipt_loaded:
            from vidyagym.package.install import read_typed_receipt

            self._receipt = read_typed_receipt(self.manifest.id)
            self._receipt_loaded = True
        return self._receipt

    @property
    def source_fp(self) -> SourceFingerprint:
        if self._source_fp is None:
            self._source_fp = source_fingerprint(self.root)
        return self._source_fp

    @property
    def artifacts(self) -> list[ArtifactFingerprint]:
        if self._artifacts is None:
            self._artifacts = artifact_fingerprints(self.manifest)
        return self._artifacts

    @property
    def current_artifact_map(self) -> dict[str, str]:
        return {item.path: item.sha256 for item in self.artifacts}

    @property
    def receipt_artifact_map(self) -> dict[str, str]:
        if self.receipt is None:
            return {}
        return {item.source: item.installed_sha256 for item in self.receipt.artifacts}

    @property
    def live_game_fp(self) -> GameFingerprint | None:
        if not self._live_game_fp_loaded:
            game_dir = self.package.game_dir()
            if game_dir is not None and game_dir.is_dir():
                self._live_game_fp = manifest_game_fingerprint(
                    self.manifest, game_dir=game_dir
                )
            self._live_game_fp_loaded = True
        return self._live_game_fp

    def current_identity(self) -> QualificationIdentity:
        """Build the current expected `QualificationIdentity` for this package."""
        game_fp = self.live_game_fp
        if (
            game_fp is None
            and self.receipt is not None
            and self.receipt.game_identity.fingerprint is not None
        ):
            game_fp = self.receipt.game_identity.fingerprint
        return QualificationIdentity(
            vidyagym_version=__version__,
            protocol_version=CORE_PROTOCOL_VERSION,
            source_fingerprint=self.source_fp,
            game_fingerprint=game_fp,
            artifacts=list(self.artifacts),
        )

    def stale_reasons_for_identity(
        self,
        identity: QualificationIdentity,
        *,
        check_receipt: bool = True,
    ) -> list[str]:
        """Compare a recorded `QualificationIdentity` against the current package state."""
        reasons: list[str] = []
        if identity.protocol_version != CORE_PROTOCOL_VERSION:
            reasons.append(
                f"protocol_version {identity.protocol_version} != {CORE_PROTOCOL_VERSION}"
            )
        if identity.vidyagym_version != __version__:
            reasons.append(
                f"vidyagym_version {identity.vidyagym_version!r} != {__version__!r}"
            )
        if (
            identity.source_fingerprint is not None
            and identity.source_fingerprint.sha256 != self.source_fp.sha256
        ):
            reasons.append("source_fingerprint changed since qualification")

        qualified_artifacts = {item.path: item.sha256 for item in identity.artifacts}
        current_artifacts = self.current_artifact_map
        if qualified_artifacts and current_artifacts and qualified_artifacts != current_artifacts:
            reasons.append("built artifact digests changed since qualification")
        if (
            check_receipt
            and self.receipt is not None
            and self.receipt_artifact_map
            and qualified_artifacts != self.receipt_artifact_map
        ):
            reasons.append("attached mod receipt digests differ from qualification")

        if identity.game_fingerprint is not None:
            if (
                check_receipt
                and self.receipt is not None
                and self.receipt.game_identity.fingerprint is not None
                and self.receipt.game_identity.fingerprint.sha256
                != identity.game_fingerprint.sha256
            ):
                reasons.append("attached game_fingerprint differs from qualification")
            elif (
                self.live_game_fp is not None
                and self.live_game_fp.sha256 != identity.game_fingerprint.sha256
            ):
                reasons.append("installed game_fingerprint changed since qualification")
        return reasons

    def structural_matches(self, report: Any) -> bool:
        """True iff a cached structural qualification report still binds to this exact package."""
        if isinstance(report, dict):
            passed = bool(report.get("passed", report.get("ok", False)))
            if not passed:
                return False
            identity_raw = report.get("identity")
            if not isinstance(identity_raw, dict):
                return False
            try:
                identity = QualificationIdentity.model_validate(identity_raw)
            except ValueError:
                return False
        else:
            if not getattr(report, "passed", False):
                return False
            identity = getattr(report, "identity", None)
            if not isinstance(identity, QualificationIdentity):
                return False
        if identity.source_fingerprint is None:
            return False
        if self.stale_reasons_for_identity(identity, check_receipt=False):
            return False
        expected_artifacts = self.current_artifact_map
        cached_artifacts = {item.path: item.sha256 for item in identity.artifacts}
        if expected_artifacts != cached_artifacts:
            return False
        return True

    def evaluate_task(self, task: str) -> TaskQualificationStatus:
        """Evaluate the on-disk qualification report for one task."""
        relative = qualification_path(task)
        path = self.root / relative
        if not path.is_file():
            return TaskQualificationStatus(
                task=task,
                relative_path=relative,
                report_path=path,
                exists=False,
                passed=False,
            )
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return TaskQualificationStatus(
                task=task,
                relative_path=relative,
                report_path=path,
                exists=True,
                passed=False,
                format_error=f"{relative} unreadable: {exc}",
            )
        if (report.get("adapter_id"), report.get("task")) != (self.manifest.id, task):
            return TaskQualificationStatus(
                task=task,
                relative_path=relative,
                report_path=path,
                exists=True,
                passed=False,
                format_error=(
                    f"{relative} is for {report.get('adapter_id')}/{report.get('task')}"
                ),
            )
        failed = tuple(
            c["name"] for c in report.get("checks", []) if c.get("status") == "failed"
        )
        if failed:
            return TaskQualificationStatus(
                task=task,
                relative_path=relative,
                report_path=path,
                exists=True,
                passed=False,
                failed_checks=failed,
            )

        identity_raw = report.get("identity")
        if identity_raw is None:
            if self.receipt is not None or report.get("qualification_schema_version", 1) >= 2:
                return TaskQualificationStatus(
                    task=task,
                    relative_path=relative,
                    report_path=path,
                    exists=True,
                    passed=False,
                    format_error=(
                        f"{task}: qualification report lacks v2 identity binding; "
                        f"rerun `vidyagym qualify {self.manifest.id}/{task} --output {relative}`"
                    ),
                )
            return TaskQualificationStatus(
                task=task,
                relative_path=relative,
                report_path=path,
                exists=True,
                passed=True,
            )

        try:
            identity = QualificationIdentity.model_validate(identity_raw)
        except ValueError as exc:
            return TaskQualificationStatus(
                task=task,
                relative_path=relative,
                report_path=path,
                exists=True,
                passed=False,
                format_error=f"{task}: invalid qualification identity: {exc}",
            )

        stale = self.stale_reasons_for_identity(identity, check_receipt=True)
        if any(
            c.get("name") == "forensics" and c.get("tier") == "required"
            for c in report.get("checks", [])
        ):
            directory = self.root / "evidence" / "forensics"
            if len(self.manifest.tasks) > 1:
                directory /= task
            if not _media_matches(directory, report):
                stale.append("required media missing, changed or mismatched to scored attempt")
        return TaskQualificationStatus(
            task=task,
            relative_path=relative,
            report_path=path,
            exists=True,
            passed=not stale,
            stale_reasons=tuple(stale),
        )

    def evaluate_all(self) -> dict[str, TaskQualificationStatus]:
        return {task: self.evaluate_task(task) for task in self.manifest.tasks}

    def stale_or_missing_tasks(self) -> list[str]:
        return [
            task
            for task, status in self.evaluate_all().items()
            if not status.is_fresh_pass
        ]


def _media_matches(directory: Path, report: dict[str, Any]) -> bool:
    """Check saved evidence without playing another episode or invoking an encoder."""
    try:
        media = report["recording"]
        paths = media["paths"]
        needed = {"mp4", "motion_strip", "contact_sheet", "forensics_path"}
        if media.get("multi_pov"):
            needed.update(("pov_grid", "multiview_mp4"))
        if not media["ok"] or media["partial"] or not needed.issubset(paths):
            return False
        for key in needed:
            path = directory / paths[key]
            if path.parent != directory or path.is_symlink() or not path.is_file():
                return False
            if sha256_file(path) != media["sha256"][key]:
                return False
        stats = json.loads((directory / paths["forensics_path"]).read_text(encoding="utf-8"))
        attempt = report["teacher_attempts"][media["attempt"] - 1]
        return (
            attempt["complete"]
            and media["step_range"] == [0, attempt["steps"]]
            and stats["environment"] == f"{report['adapter_id']}/{report['task']}"
            and stats["identity"] == report["identity"]
            and stats["profile"] == report["profile"]
            and all(stats[k] == media[k] == attempt[k] for k in (
                "attempt", "seed", "steps", "success", "terminated", "truncated", "reason"
            ))
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return False


__all__ = ["QualificationFreshness", "TaskQualificationStatus"]
