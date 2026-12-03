"""Workspace inspection: discover packages, notes, policies, and reference prototypes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vidyagym.package.freshness import QualificationFreshness, TaskQualificationStatus
from vidyagym.package.manifest import ManifestError, load_manifest
from vidyagym.package.package import Package


@dataclass(frozen=True)
class ExistingPackageInfo:
    """Summary of an already-present `vidyagym-<id>/` package inside a builder workspace."""

    package: Package
    relative_dir: str
    tasks: dict[str, str]
    bridge_files: tuple[str, ...]
    task_statuses: dict[str, TaskQualificationStatus]
    policies: tuple[str, ...]
    notes: tuple[str, ...]

    @property
    def id(self) -> str:
        return self.package.id

    def format_summary(self) -> str:
        lines = [
            f"- Package: `{self.relative_dir}` (id=`{self.id}`, platform=`{self.package.manifest.platform.value}`)",
            f"- Tasks ({len(self.tasks)}):",
        ]
        for task_id, desc in self.tasks.items():
            st = self.task_statuses.get(task_id)
            badge = (
                "QUALIFIED (fresh)"
                if (st and st.is_fresh_pass)
                else ("STALE" if (st and st.exists and st.stale_reasons) else "UNQUALIFIED")
            )
            lines.append(f"  - `{self.id}/{task_id}` [{badge}]: {desc}")
        if self.bridge_files:
            lines.append("- Bridge files: " + ", ".join(f"`{f}`" for f in self.bridge_files[:12]))
        if self.policies:
            lines.append("- Workspace policies: " + ", ".join(f"`{p}`" for p in self.policies[:6]))
        if self.notes:
            lines.append("- Workspace notes: " + ", ".join(f"`{n}`" for n in self.notes[:5]))
        return "\n".join(lines)


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """Point-in-time view of a builder workspace before running a stage."""

    workspace: Path
    existing: ExistingPackageInfo | None = None
    notes: tuple[Path, ...] = ()
    prototypes: tuple[dict[str, Any], ...] = ()

    @property
    def is_modify_or_extend(self) -> bool:
        return self.existing is not None


def find_workspace_package(workspace: Path) -> Path | None:
    """Locate the single VidyaGym package directory under `workspace`, if created."""
    if (workspace / "vidyagym.yaml").is_file():
        return workspace
    candidates = sorted(
        p.parent
        for p in workspace.glob("*/vidyagym.yaml")
        if p.is_file() and not p.parent.name.startswith(".")
    )
    return candidates[0] if candidates else None


def discover_workspace_notes(workspace: Path) -> list[Path]:
    """Find optional scratch notes created in `notes/` (or legacy `.vidyagym/*.md`)."""
    found: list[Path] = []
    seen: set[Path] = set()
    candidates = [
        *(p for p in sorted((workspace / "notes").glob("*.md")) if p.name.lower() != "readme.md"),
        *sorted((workspace / ".vidyagym").glob("*.md")),
        *sorted(workspace.glob("*/.vidyagym/*.md")),
    ]
    for path in candidates:
        if path.is_file() and path.resolve() not in seen:
            seen.add(path.resolve())
            found.append(path)
    return found


def discover_workspace_policies(workspace: Path) -> list[Path]:
    """Find baseline policy modules placed under workspace-root `policies/`."""
    policies_dir = workspace / "policies"
    if not policies_dir.is_dir():
        return []
    return sorted(
        p for p in policies_dir.rglob("*.py") if p.is_file() and not p.name.startswith("__")
    )


def discover_prototypes(workspace: Path, *, limit: int = 2) -> list[dict[str, Any]]:
    """Find qualified example packages near `workspace` to use as architectural anchors."""
    roots = [
        workspace.parent,
        Path(__file__).resolve().parents[2] / "examples",
    ]
    seen: set[str] = set()
    found: list[dict[str, Any]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for manifest_path in sorted(root.glob("**/vidyagym.yaml")):
            if workspace in manifest_path.parents:
                continue
            try:
                manifest = load_manifest(manifest_path)
            except Exception:
                continue
            if manifest.id in seen:
                continue
            qual_dir = manifest.root / "evidence" / "qualification"
            if not qual_dir.is_dir() or not any(qual_dir.glob("*.json")):
                continue
            seen.add(manifest.id)
            found.append(
                {
                    "id": manifest.id,
                    "path": str(manifest.root),
                    "platform": manifest.platform.value,
                    "tasks": sorted(manifest.tasks),
                    "timing": manifest.timing,
                }
            )
            if len(found) >= limit:
                return found
    return found


class WorkspaceInspector:
    """Inspects a builder workspace to drive fresh vs modify/extend workflows."""

    def find_package(self, workspace: Path) -> Package | None:
        pkg_dir = find_workspace_package(workspace)
        if pkg_dir is None:
            return None
        try:
            return Package.load(pkg_dir)
        except ManifestError:
            return None

    def inspect(
        self,
        workspace: Path,
        *,
        prototypes: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    ) -> WorkspaceSnapshot:
        ws = Path(workspace).expanduser().resolve()
        notes = tuple(discover_workspace_notes(ws))
        protos = tuple(
            prototypes if prototypes is not None else discover_prototypes(ws)
        )
        pkg = self.find_package(ws)
        if pkg is None:
            return WorkspaceSnapshot(workspace=ws, existing=None, notes=notes, prototypes=protos)

        try:
            rel_dir = str(pkg.root.relative_to(ws))
        except ValueError:
            rel_dir = pkg.root.name
        if rel_dir == ".":
            rel_dir = pkg.root.name

        bridge_dir = pkg.root / "bridge"
        bridge_files: tuple[str, ...] = ()
        if bridge_dir.is_dir():
            bridge_files = tuple(
                str(p.relative_to(pkg.root))
                for p in sorted(bridge_dir.rglob("*"))
                if p.is_file()
                and "__pycache__" not in p.parts
                and p.name != "PROTOCOL.md"
            )

        try:
            task_statuses = QualificationFreshness(pkg).evaluate_all()
        except Exception:
            task_statuses = {}

        policies = tuple(
            str(p.relative_to(ws)) for p in discover_workspace_policies(ws)
        )
        rel_notes = tuple(str(p.relative_to(ws)) for p in notes)

        existing = ExistingPackageInfo(
            package=pkg,
            relative_dir=rel_dir,
            tasks=dict(pkg.manifest.tasks),
            bridge_files=bridge_files,
            task_statuses=task_statuses,
            policies=policies,
            notes=rel_notes,
        )
        return WorkspaceSnapshot(
            workspace=ws,
            existing=existing,
            notes=notes,
            prototypes=protos,
        )


__all__ = [
    "ExistingPackageInfo",
    "WorkspaceInspector",
    "WorkspaceSnapshot",
    "discover_prototypes",
    "discover_workspace_notes",
    "discover_workspace_policies",
    "find_workspace_package",
]
