"""Measured build-progress ledger and automatic last-green snapshot/rollback.

Inspired by Recreate-AAA's `builder_progress` + rollback discipline:
- Gates are recorded by the actual `vidyagym` CLI commands (`bridge check`,
  `timing calibrate`, `bridge send --frame`, `vidyagym run`, offline `pytest`),
  never self-reported by the coding agent.
- Any edit to package source automatically marks previously-passed gates `stale`.
- Whenever `bridge_check` or `smoke_run` passes, the package source is snapshotted
  into `.vidyagym/snapshots/last_green/` so a timeout or broken late edit can be
  rolled back cleanly instead of throwing away the whole build.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BUILD_GATES: tuple[str, ...] = (
    "offline_tests",
    "bridge_check",
    "start_frame",
    "timing_calibrated",
    "smoke_run",
)
REQUIRED_HANDOFF_GATES: tuple[str, ...] = (
    "bridge_check",
    "timing_calibrated",
    "smoke_run",
)
SNAPSHOT_GATES: frozenset[str] = frozenset({"bridge_check", "smoke_run"})
_SOURCE_DIRS: tuple[str, ...] = ("src", "bridge", "tests")
_SOURCE_FILES: tuple[str, ...] = ("vidyagym.yaml", "pyproject.toml")
_IGNORE_PARTS: frozenset[str] = frozenset(
    {"__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache", "evidence"}
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iter_package_source_files(pkg_dir: Path) -> list[Path]:
    files: list[Path] = []
    for name in _SOURCE_FILES:
        p = pkg_dir / name
        if p.is_file():
            files.append(p)
    for dname in _SOURCE_DIRS:
        root = pkg_dir / dname
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(pkg_dir)
            if any(part in _IGNORE_PARTS for part in rel.parts):
                continue
            if p.suffix in (".pyc", ".pyo"):
                continue
            files.append(p)
    return sorted(files, key=lambda p: p.relative_to(pkg_dir).as_posix())


def package_source_sha256(pkg_dir: Path | None) -> str:
    """Deterministic SHA-256 over the package's editable source files."""
    if pkg_dir is None or not pkg_dir.is_dir():
        return ""
    h = hashlib.sha256()
    for path in _iter_package_source_files(pkg_dir):
        rel = path.relative_to(pkg_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        try:
            h.update(path.read_bytes())
        except OSError:
            continue
        h.update(b"\0")
    return h.hexdigest()[:16]


def find_enclosing_workspace(start: Path | None = None) -> Path | None:
    """Locate the build workspace containing `.vidyagym/` or a `vidyagym-*/` package."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / ".vidyagym").is_dir():
            return candidate
    if (cur / "vidyagym.yaml").is_file():
        return cur.parent
    return None


def find_package_in_workspace(workspace: Path) -> Path | None:
    for child in sorted(workspace.iterdir()) if workspace.is_dir() else ():
        if child.is_dir() and (child / "vidyagym.yaml").is_file():
            return child
    if (workspace / "vidyagym.yaml").is_file():
        return workspace
    return None


class ProgressLedger:
    """Persistent, source-hash-aware progress ledger + last-green snapshot store."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace).resolve()
        self.state_dir = self.workspace / ".vidyagym"
        self.path = self.state_dir / "progress.json"
        self.snapshot_dir = self.state_dir / "snapshots" / "last_green"

    def _load_raw(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": 1, "gates": {}, "last_green": None}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("schema", 1)
                data.setdefault("gates", {})
                data.setdefault("last_green", None)
                return data
        except (OSError, ValueError):
            pass
        return {"schema": 1, "gates": {}, "last_green": None}

    def _save_raw(self, data: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def _resolve_pkg(self, pkg_dir: Path | None) -> Path | None:
        if pkg_dir is not None and pkg_dir.is_dir():
            return pkg_dir.resolve()
        return find_package_in_workspace(self.workspace)

    def snapshot_green(self, pkg_dir: Path, *, gate: str, source_sha: str) -> Path:
        """Save a clean copy of the package source as `last_green`."""
        tmp_dir = self.snapshot_dir.parent / ".last_green.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        files_root = tmp_dir / "files"
        files_root.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        for src in _iter_package_source_files(pkg_dir):
            rel = src.relative_to(pkg_dir)
            dst = files_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel.as_posix())
        meta = {
            "package_name": pkg_dir.name,
            "gate": gate,
            "source_sha256": source_sha,
            "captured_at": _now_iso(),
            "files": copied,
        }
        (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if self.snapshot_dir.exists():
            shutil.rmtree(self.snapshot_dir)
        tmp_dir.replace(self.snapshot_dir)
        return self.snapshot_dir

    def has_last_green(self) -> bool:
        return (self.snapshot_dir / "meta.json").is_file() and (
            self.snapshot_dir / "files"
        ).is_dir()

    def last_green_meta(self) -> dict[str, Any] | None:
        meta_path = self.snapshot_dir / "meta.json"
        if not meta_path.is_file():
            return None
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def restore_last_green(self, pkg_dir: Path | None = None) -> tuple[bool, str]:
        """Restore package source from `last_green` if available and different from current."""
        meta = self.last_green_meta()
        files_root = self.snapshot_dir / "files"
        if not meta or not files_root.is_dir():
            return False, "no last_green snapshot available"
        target = self._resolve_pkg(pkg_dir)
        if target is None:
            pkg_name = str(meta.get("package_name") or "").strip()
            if not pkg_name:
                return False, "no target package directory to restore"
            target = self.workspace / pkg_name
            target.mkdir(parents=True, exist_ok=True)
        current_sha = package_source_sha256(target)
        snap_sha = str(meta.get("source_sha256") or "")
        if current_sha and snap_sha and current_sha == snap_sha:
            return False, f"package already matches last_green ({snap_sha})"

        # Remove current editable source files that are not in the snapshot so stale broken
        # files don't linger, then copy the snapshotted files back.
        snap_rels = set(meta.get("files") or [])
        for existing in _iter_package_source_files(target):
            rel = existing.relative_to(target).as_posix()
            if rel not in snap_rels:
                try:
                    existing.unlink()
                except OSError:
                    pass
        for rel in snap_rels:
            src = files_root / rel
            if not src.is_file():
                continue
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        return (
            True,
            f"restored last_green snapshot from gate={meta.get('gate')} "
            f"(sha={snap_sha}, captured={meta.get('captured_at')})",
        )

    def record(
        self,
        gate: str,
        *,
        ok: bool,
        detail: str = "",
        pkg_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Record a tool-measured gate result and auto-snapshot on green bridge/smoke gates."""
        target = self._resolve_pkg(pkg_dir)
        sha = package_source_sha256(target)
        data = self._load_raw()
        entry = {
            "status": "passed" if ok else "failed",
            "detail": detail[:400],
            "source_sha256": sha,
            "updated_at": _now_iso(),
        }
        data["gates"][gate] = entry
        if ok and gate in SNAPSHOT_GATES and target is not None and sha:
            self.snapshot_green(target, gate=gate, source_sha=sha)
            data["last_green"] = {
                "gate": gate,
                "source_sha256": sha,
                "package_name": target.name,
                "captured_at": entry["updated_at"],
            }
        self._save_raw(data)
        return entry

    def status(self, pkg_dir: Path | None = None) -> dict[str, Any]:
        """Return live gate statuses with automatic staleness detection on source edits."""
        target = self._resolve_pkg(pkg_dir)
        current_sha = package_source_sha256(target)
        data = self._load_raw()
        raw_gates = data.get("gates") or {}
        resolved: dict[str, dict[str, Any]] = {}
        for gate in BUILD_GATES:
            rec = raw_gates.get(gate)
            if not isinstance(rec, dict):
                resolved[gate] = {"status": "pending", "detail": ""}
                continue
            st = str(rec.get("status") or "pending")
            rec_sha = str(rec.get("source_sha256") or "")
            if st == "passed" and current_sha and rec_sha and rec_sha != current_sha:
                st = "stale"
            resolved[gate] = {
                "status": st,
                "detail": str(rec.get("detail") or ""),
                "updated_at": rec.get("updated_at"),
            }
        ready_for_verify = all(
            resolved[g]["status"] == "passed" for g in REQUIRED_HANDOFF_GATES
        )
        return {
            "package": target.name if target else None,
            "source_sha256": current_sha,
            "gates": resolved,
            "ready_for_verify": ready_for_verify,
            "last_green": data.get("last_green"),
        }

    def format_compact(self, pkg_dir: Path | None = None) -> str:
        snap = self.status(pkg_dir)
        lines = [
            f"Package: {snap['package'] or '(none)'} (sha={snap['source_sha256'] or '-'})",
            f"Ready for verify: {'YES — stop and hand off now' if snap['ready_for_verify'] else 'no'}",
        ]
        for gate, info in snap["gates"].items():
            detail = f" — {info['detail']}" if info.get("detail") else ""
            lines.append(f"  [{info['status']:7s}] {gate}{detail}")
        lg = snap.get("last_green")
        if isinstance(lg, dict):
            lines.append(
                f"Last green snapshot: gate={lg.get('gate')} sha={lg.get('source_sha256')}"
            )
        return "\n".join(lines)


def record_workspace_progress(
    gate: str,
    *,
    ok: bool,
    detail: str = "",
    pkg_dir: Path | None = None,
    cwd: Path | None = None,
) -> None:
    """Best-effort hook for CLI commands to record measured build progress."""
    try:
        ws = find_enclosing_workspace(pkg_dir or cwd)
        if ws is None:
            return
        ProgressLedger(ws).record(gate, ok=ok, detail=detail, pkg_dir=pkg_dir)
    except Exception:
        return


__all__ = [
    "BUILD_GATES",
    "REQUIRED_HANDOFF_GATES",
    "ProgressLedger",
    "find_enclosing_workspace",
    "package_source_sha256",
    "record_workspace_progress",
]
