"""`EnvBundle`: one clean, Pydantic-backed handle for an environment directory, its mod files,
its game attachment, its live game session, and its creation trace."""

from __future__ import annotations

import os
import subprocess
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vidyagym._version import __version__
from vidyagym.integrity import sha256_file
from vidyagym.paths import games_dir
from vidyagym.schemas import (
    CORE_PROTOCOL_VERSION,
    ArtifactFingerprint,
    BundleSnapshot,
    CreationStage,
    CreationStep,
    CreationTrace,
    DetachReport,
    GameFingerprint,
    GameSession,
    ModAttachment,
    ModFile,
    ModFileStatus,
    QualificationIdentity,
    QualificationReport,
    Report,
    SourceFingerprint,
)
from vidyagym.vendor.universal_modder import REVISION

from .fingerprints import (
    artifact_fingerprints,
    manifest_game_fingerprint,
    source_fingerprint,
)
from .manifest import Manifest, qualification_path
from .package import Package
from .receipt import InstallReceipt

if TYPE_CHECKING:
    from vidyagym.gym.env import VidyaEnv
    from vidyagym.runtime.launch.game import LocalGame

TRACE_REL_PATH = Path("evidence") / "creation_trace.json"


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_trace_atomic(path: Path, trace: CreationTrace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            trace.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def trace_path(root: str | Path) -> Path:
    return Path(root).expanduser().resolve() / TRACE_REL_PATH


def load_creation_trace(root: str | Path) -> CreationTrace | None:
    path = trace_path(root)
    if not path.is_file():
        return None
    return CreationTrace.model_validate_json(path.read_text(encoding="utf-8"))


def record_creation_step(
    root: str | Path,
    adapter_id: str,
    stage: CreationStage,
    summary: str,
    *,
    ok: bool = True,
    command: list[str] | tuple[str, ...] = (),
    duration_s: float | None = None,
    artifacts: tuple[ArtifactFingerprint, ...] = (),
    error: str | None = None,
    build_run_id: str | None = None,
    prompt: str | None = None,
    harness: str | None = None,
    game_fp: GameFingerprint | None = None,
    qualification_report: tuple[str, str] | None = None,
) -> CreationTrace:
    """Append a step to `<bundle>/evidence/creation_trace.json`, creating it if needed."""

    bundle_root = Path(root).expanduser().resolve()
    now = _now_iso()
    existing = load_creation_trace(bundle_root)
    if prompt is None or harness is None or build_run_id is None:
        from vidyagym import ownership

        journal = ownership.load_typed()
        if journal is not None:
            build_run_id = build_run_id or journal.run_id
            if prompt is None and journal.prompt:
                prompt = journal.prompt
            if harness is None and journal.harness:
                harness = journal.harness
    src_fp = source_fingerprint(bundle_root) if (bundle_root / "vidyagym.yaml").is_file() else None
    step = CreationStep(
        stage=stage,
        timestamp=now,
        ok=ok,
        summary=summary,
        command=tuple(command),
        duration_s=duration_s,
        artifacts=artifacts,
        error=error,
    )
    reports = dict(existing.qualification_reports) if existing else {}
    if qualification_report is not None:
        task_name, rel_path = qualification_report
        reports[task_name] = rel_path
    trace = CreationTrace(
        adapter_id=adapter_id,
        build_run_id=build_run_id or (existing.build_run_id if existing else os.environ.get("VIDYAGYM_BUILD_RUN_ID")),
        prompt=prompt if prompt is not None else (existing.prompt if existing else None),
        harness=harness if harness is not None else (existing.harness if existing else None),
        created_at=existing.created_at if existing else now,
        updated_at=now,
        vidyagym_version=__version__,
        vendor_revision=REVISION,
        source_fingerprint=src_fp or (existing.source_fingerprint if existing else None),
        game_fingerprint=game_fp or (existing.game_fingerprint if existing else None),
        steps=(*(existing.steps if existing else ()), step),
        qualification_reports=reports,
    )
    _write_trace_atomic(trace_path(bundle_root), trace)
    return trace


def _file_status(target: Path, expected_sha256: str | None, source_exists: bool) -> ModFileStatus:
    if target.is_file():
        if expected_sha256 is not None and sha256_file(target) == expected_sha256:
            return "attached"
        return "modified"
    if not source_exists and expected_sha256 is None:
        return "missing_source"
    return "detached"


def _attachment_from_receipt(receipt: InstallReceipt) -> ModAttachment:
    files: list[ModFile] = []
    for item in receipt.artifacts:
        target = Path(item.destination)
        status = _file_status(target, item.installed_sha256, source_exists=True)
        files.append(
            ModFile(
                role=item.role,
                source=item.source,
                target=item.destination,
                relative_target=item.relative_destination,
                sha256=item.installed_sha256,
                size=item.size,
                backup=item.backup.path if item.backup else None,
                status=status,
            )
        )
    return ModAttachment(
        install_id=receipt.install_id,
        generation=receipt.generation,
        state=receipt.state,
        game_dir=receipt.game_identity.root or receipt.game_dir,
        launcher=receipt.launcher,
        attached_at=receipt.created_at,
        committed_at=receipt.committed_at,
        build_run_id=receipt.build_run_id,
        source_fingerprint=receipt.source_identity.fingerprint,
        game_fingerprint=receipt.game_identity.fingerprint,
        files=tuple(files),
    )


class EnvBundle:
    """Unified handle to an environment directory, its mod attachment, game session, and trace.

    Examples:
        bundle = vidyagym.bundle("sts2")
        snap = bundle.snapshot()          # Pydantic BundleSnapshot of mods, attachment, session, trace
        bundle.attach()                   # transactionally place mod files in the game
        with bundle.launch() as game:     # verified stop + Guard restore on exit
            env = bundle.make("combat")
        bundle.detach()                   # cleanly remove mod files & restore backups
    """

    def __init__(self, package: Package):
        self._package = package

    @classmethod
    def load(cls, path: str | Path) -> EnvBundle:
        return cls(Package.load(path))

    @classmethod
    def find(cls, ref: str | Path, workspace: str | Path | None = None) -> EnvBundle:
        return cls(Package.find(ref, workspace=workspace))

    @property
    def package(self) -> Package:
        return self._package

    @property
    def manifest(self) -> Manifest:
        return self._package.manifest

    @property
    def id(self) -> str:
        return self.manifest.id

    @property
    def display_name(self) -> str:
        return self.manifest.display_name or self.manifest.id

    @property
    def root(self) -> Path:
        return self.manifest.root

    @property
    def game_dir(self) -> Path | None:
        return self._package.game_dir()

    @property
    def source_fingerprint(self) -> SourceFingerprint:
        return source_fingerprint(self.root)

    @property
    def game_fingerprint(self) -> GameFingerprint | None:
        game_root = self.game_dir
        if game_root is None or not game_root.is_dir():
            return None
        return manifest_game_fingerprint(self.manifest, game_dir=game_root)

    @property
    def attachment(self) -> ModAttachment | None:
        from .install import read_typed_receipt

        receipt = read_typed_receipt(self.id)
        if receipt is None:
            return None
        return _attachment_from_receipt(receipt)

    @property
    def mods(self) -> tuple[ModFile, ...]:
        """Every mod file declared or currently attached for this bundle, checked against disk."""

        active = self.attachment
        if active is not None and active.files:
            return active.files
        game_root = self.game_dir
        built = {item.path: item for item in artifact_fingerprints(self.manifest)}
        from vidyagym.runtime.launch.launchers import host_os

        current_os = host_os()
        declared: list[ModFile] = []
        for step in self.manifest.install or ():
            if not step.applies_to(current_os):
                continue
            matched = [
                fp for rel, fp in built.items() if Path(rel).match(step.from_) or rel == step.from_
            ]
            if matched:
                for fp in matched:
                    filename = Path(fp.path).name
                    rel_target = (Path(step.to) / filename).as_posix()
                    target = (game_root / rel_target) if game_root else Path(rel_target)
                    status = (
                        _file_status(target, fp.sha256, source_exists=True)
                        if game_root is not None
                        else "detached"
                    )
                    declared.append(
                        ModFile(
                            source=fp.path,
                            target=str(target),
                            relative_target=rel_target,
                            sha256=fp.sha256,
                            size=fp.size,
                            status=status,
                        )
                    )
            else:
                filename = Path(step.from_).name
                rel_target = (Path(step.to) / filename).as_posix()
                target = (game_root / rel_target) if game_root else Path(rel_target)
                declared.append(
                    ModFile(
                        source=step.from_,
                        target=str(target),
                        relative_target=rel_target,
                        status="missing_source",
                    )
                )
        return tuple(declared)

    @property
    def session(self) -> GameSession | None:
        """Current or most recent launch session for this bundle."""

        from vidyagym.runtime.launch.game import _is_wedged, _running, state_file
        from vidyagym.runtime.launch.run import RunTransaction

        port = self.manifest.port
        run = RunTransaction.load(state_file(self.id, port, "run.json"))
        pidfile = state_file(self.id, port, "pid")
        if run is None and not pidfile.is_file():
            # Also check any other port run file for this adapter.
            candidates = sorted(games_dir().glob(f"{self.id}-*.run.json"))
            if candidates:
                run = RunTransaction.load(candidates[-1])
        if run is None:
            return None
        pid = run.state.get("pid")
        alive = bool(isinstance(pid, int) and _running(pid))
        wedged = bool(alive and isinstance(pid, int) and _is_wedged(pid))
        return GameSession(
            run_id=run.state.get("run_id"),
            adapter_id=self.id,
            port=int(run.state.get("port") or port),
            pid=pid if isinstance(pid, int) else None,
            state=str(run.state.get("state") or "UNKNOWN"),
            alive=alive,
            wedged=wedged,
            method=run.state.get("method"),
            command=tuple(run.state.get("command") or ()),
            log_path=run.state.get("log"),
        )

    @property
    def trace(self) -> CreationTrace | None:
        return load_creation_trace(self.root)

    def snapshot(self) -> BundleSnapshot:
        """Complete typed snapshot of manifest, fingerprints, mods, attachment, session, and trace."""

        game_root = self.game_dir
        return BundleSnapshot(
            id=self.id,
            display_name=self.display_name,
            root=str(self.root),
            game_dir=str(game_root) if game_root else None,
            tasks=dict(self.manifest.tasks),
            compatibility=self.manifest.compatibility,
            source_fingerprint=self.source_fingerprint,
            game_fingerprint=self.game_fingerprint,
            mods=self.mods,
            attachment=self.attachment,
            session=self.session,
            trace=self.trace,
        )

    def record_step(
        self,
        stage: CreationStage,
        summary: str,
        *,
        ok: bool = True,
        command: list[str] | tuple[str, ...] = (),
        duration_s: float | None = None,
        error: str | None = None,
    ) -> CreationTrace:
        return record_creation_step(
            self.root,
            self.id,
            stage,
            summary,
            ok=ok,
            command=command,
            duration_s=duration_s,
            artifacts=artifact_fingerprints(self.manifest),
            error=error,
            game_fp=self.game_fingerprint,
        )

    def build(self, *, timeout: float = 3600) -> tuple[ArtifactFingerprint, ...]:
        """Compile the bundle's bridge artifacts and record the build in `CreationTrace`."""

        from .install import InstallError

        if not self.manifest.build:
            return artifact_fingerprints(self.manifest)
        started = time.monotonic()
        result = subprocess.run(
            self.manifest.build,
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = round(time.monotonic() - started, 3)
        if result.returncode != 0:
            tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-40:])
            self.record_step(
                "build",
                "bridge build failed",
                ok=False,
                command=self.manifest.build,
                duration_s=elapsed,
                error=tail,
            )
            raise InstallError(
                "E_BRIDGE_BUILD",
                f"`{' '.join(self.manifest.build)}` exited {result.returncode}:\n{tail}",
            )
        built = artifact_fingerprints(self.manifest)
        self.record_step(
            "build",
            f"built {len(built)} bridge artifact(s)",
            command=self.manifest.build,
            duration_s=elapsed,
        )
        return built

    def attach(
        self,
        *,
        game_dir: str | Path | None = None,
        pip: bool = True,
        build: bool = False,
        verify: bool = False,
    ) -> ModAttachment:
        """Transactionally attach this bundle's mod files into the game installation."""

        from .install import install, read_typed_receipt

        install(
            self.root,
            game_dir=game_dir,
            pip=pip,
            build=build,
            verify=verify,
        )
        receipt = read_typed_receipt(self.id)
        assert receipt is not None
        return _attachment_from_receipt(receipt)

    def ensure_built_and_attached(self) -> tuple[ModAttachment | None, bool]:
        """Ensure bridge artifacts are built and attached; returns `(attachment, newly_scoped)`."""

        if not self.manifest.install:
            # No install rules means no declared artifacts to look for, so there is nothing
            # here to tell built from unbuilt; `vidyagym install` builds such packages.
            return None, False
        current = self.attachment
        if current is not None and current.is_attached:
            return current, False
        if self.manifest.build and any(m.status == "missing_source" for m in self.mods):
            self.build()
        return self.attach(pip=False, build=False), True

    def detach(self, *, pip: bool = False) -> DetachReport:
        """Detach this bundle's mod files from the game, restoring any original backups."""

        from .install import uninstall

        result = uninstall(self.id, pip=pip)
        return DetachReport(
            adapter_id=self.id,
            removed=tuple(result.get("removed", ())),
            restored=tuple(result.get("restored", ())),
            preserved=tuple(result.get("preserved", ())),
        )

    @contextmanager
    def attached(
        self,
        *,
        game_dir: str | Path | None = None,
        pip: bool = False,
        build: bool = False,
        temporary: bool = False,
    ) -> Iterator[ModAttachment]:
        """Attach mods for a block; roll back on error, or always detach when `temporary=True`."""

        had_previous = self.attachment is not None
        attachment = self.attach(game_dir=game_dir, pip=pip, build=build)
        try:
            yield attachment
        except BaseException:
            if not had_previous and self.attachment is not None:
                self.detach(pip=False)
            raise
        else:
            if temporary and not had_previous and self.attachment is not None:
                self.detach(pip=False)

    @contextmanager
    def launch(
        self,
        *,
        port: int | None = None,
        launcher: str | None = None,
        via: str | None = None,
        args: tuple[str, ...] | list[str] = (),
        window: str | tuple[int, int] | None = None,
        fps_cap: float | None = None,
    ) -> Iterator[LocalGame]:
        """Launch the game inside a verified stop + Guard-restore context manager."""

        from vidyagym.runtime.launch.game import Game

        game = Game(
            self.manifest.launch_spec(),
            game_dir=self.game_dir,
            launcher=launcher,
            via=via,
            window=window,
            fps_cap=fps_cap,
        )
        with game.launch(port=port, args=args) as handle:
            yield handle

    def stop(self, *, port: int | None = None, timeout: float = 10.0) -> dict[str, Any]:
        from vidyagym.runtime.launch.game import stop_local

        return stop_local(self.id, port or self.manifest.port, timeout=timeout)

    def qualification_identity(self) -> QualificationIdentity:
        active = self.attachment
        artifacts = (
            tuple(
                ArtifactFingerprint(
                    path=item.source or item.relative_target,
                    sha256=item.sha256,
                    size=item.size,
                )
                for item in active.files
                if item.sha256 is not None
            )
            if active is not None and active.files
            else artifact_fingerprints(self.manifest)
        )
        return QualificationIdentity(
            vidyagym_version=__version__,
            protocol_version=CORE_PROTOCOL_VERSION,
            install_id=active.install_id if active else None,
            generation=active.generation if active else None,
            source_fingerprint=self.source_fingerprint,
            game_fingerprint=(active.game_fingerprint if active else None) or self.game_fingerprint,
            artifacts=artifacts,
        )

    def qualify(
        self,
        task: str | None = None,
        *,
        output: Path | None = None,
        **kwargs: Any,
    ) -> QualificationReport:
        """Run qualification bound to this bundle's current source, artifact, and game identity."""

        from vidyagym.gym.qualification.runner import run_qualification

        selected_task = task or next(iter(self.manifest.tasks))
        target = output or (self.root / qualification_path(selected_task))
        started = time.monotonic()
        report = run_qualification(
            f"{self.id}/{selected_task}",
            output=target,
            identity=self.qualification_identity(),
            **kwargs,
        )
        elapsed = round(time.monotonic() - started, 3)
        rel = (
            target.resolve().relative_to(self.root).as_posix()
            if target.resolve().is_relative_to(self.root)
            else str(target)
        )
        record_creation_step(
            self.root,
            self.id,
            "qualify",
            f"qualification {'passed' if report.passed else 'failed'} for {selected_task}",
            ok=report.passed,
            duration_s=elapsed,
            artifacts=artifact_fingerprints(self.manifest),
            game_fp=self.game_fingerprint,
            qualification_report=(selected_task, rel) if report.passed else None,
        )
        return report

    def check(self, *, require_qualification: bool = True) -> Report:
        return self._package.check(require_qualification=require_qualification)

    def make(self, task: str | None = None, **kwargs: Any) -> VidyaEnv:
        from vidyagym.gym.api import make

        selected = task or next(iter(self.manifest.tasks))
        return make(f"{self.id}/{selected}", **kwargs)


def bundle(ref: str | Path, *, workspace: str | Path | None = None) -> EnvBundle:
    """Load an `EnvBundle` by directory path or adapter id (`vidyagym.bundle('sts2')`)."""

    return EnvBundle.find(ref, workspace=workspace)


__all__ = [
    "EnvBundle",
    "TRACE_REL_PATH",
    "bundle",
    "load_creation_trace",
    "record_creation_step",
    "trace_path",
]
