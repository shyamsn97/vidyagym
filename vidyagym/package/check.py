"""`vidyagym package check`: is a generated package complete, consistent, and clean?"""

from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from vidyagym.checks import CheckSuite, Fail, Skip, check
from vidyagym.gym.frames import frame_digest
from vidyagym.gym.traces.io import read_trace
from vidyagym.package.manifest import (
    Manifest,
    ManifestError,
    load_manifest,
)
from vidyagym.package.package import Package
from vidyagym.schemas import Report

IGNORED_DIRS = {
    ".deps",
    ".git",
    ".gradle",
    "build",
    "run",
    "bin",
    "obj",
    ".vidyagym",
    ".venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
}
RETAIL_SUFFIXES = {
    ".exe",
    ".pak",
    ".wad",
    ".iso",
    ".rom",
    ".nes",
    ".sfc",
    ".smc",
    ".gba",
    ".gbc",
    ".n64",
    ".z64",
    ".nds",
    ".3ds",
    ".xci",
    ".nsp",
    ".mca",
    ".bsa",
    ".ba2",
    ".esm",
    ".assets",
    ".ucas",
    ".utoc",
    ".vpk",
    ".gcf",
    ".pck",
    ".nav",
    ".bsp",
    ".vmdl",
    ".vtex",
    ".vmat",
    ".glb",
    ".gltf",
    ".wem",
    ".bnk",
}
MAX_FILE_BYTES = 25 * 1024 * 1024
SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    re.compile(r"sk-[A-Za-z0-9]{32,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]
ABSOLUTE_PATH = re.compile(
    r"(/Users/[^/\s\"']+|/home/[^/\s\"']+|/root/[^/\s\"']+|[A-Za-z]:\\\\?Users\\\\?[^\\\s\"']+)"
)
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".txt",
    ".java",
    ".kt",
    ".gradle",
    ".kts",
    ".cs",
    ".csproj",
    ".lua",
    ".js",
    ".ts",
    ".sh",
    ".ps1",
    ".cfg",
    ".ini",
    ".properties",
}


def _files(root: Path):
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in IGNORED_DIRS for part in relative.parts[:-1]):
            continue
        if path.is_file():
            yield path, relative


def _verify_evidence_frames(path: Path) -> str | None:
    """Verify an evidence `.frames.npz` archive matches its sibling trace frame-for-frame."""
    stem = path.name.removesuffix(".frames.npz")
    parent = next(
        (cand for cand in (path.with_name(f"{stem}.json"), path.with_name(f"{stem}.jsonl")) if cand.is_file()),
        None,
    )
    if parent is None:
        return "orphan .frames.npz with no matching trace file"
    try:
        lines = read_trace(parent)
    except Exception as exc:
        return f"cannot read sibling trace {parent.name}: {exc}"
    expected: set[str] = set()
    for line in lines:
        if not isinstance(line, dict):
            continue
        frame_hash = line.get("frame")
        if isinstance(frame_hash, str):
            expected.add(frame_hash)
        per_agent = line.get("frames")
        if isinstance(per_agent, dict):
            for agent_hash in per_agent.values():
                if isinstance(agent_hash, str):
                    expected.add(agent_hash)
    if not expected:
        return f"sibling trace {parent.name} references no frame hashes"
    try:
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)
            extra = keys - expected
            if extra:
                return f"contains {len(extra)} unreferenced key(s) not in {parent.name}"
            missing = expected - keys
            if missing:
                return f"missing {len(missing)} frame(s) referenced by {parent.name}"
            for key in keys:
                arr = archive[key]
                if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] not in (3, 4):
                    return f"frame {key} is not a uint8 RGB/RGBA image array"
                actual = str(frame_digest(arr, length=16))
                if actual != key:
                    return f"frame {key} digest mismatch (computed {actual})"
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        return f"invalid .frames.npz archive: {exc}"
    return None


def _verify_runs_index(index_path: Path) -> list[str]:
    """Verify every recording listed in `evidence/runs/index.jsonl` matches its SHA-256."""
    from vidyagym.gym.evidence import RunStore

    return RunStore(index_path.parent).verify_integrity()


class PackageChecks(CheckSuite):
    """Is a package folder complete, consistent, and clean? Nothing is launched."""

    manifest: Manifest
    package: Package
    """Set by the manifest check; later stages run only if it passed."""

    def __init__(self, directory: str | Path, *, require_qualification: bool = True):
        self.root = Path(directory).expanduser().resolve()
        self.require_qualification = require_qualification

    @check("manifest", name="manifest")
    def manifest_valid(self) -> str:
        self.manifest = load_manifest(self.root)
        self.package = Package(self.manifest)
        return f"id {self.manifest.id}, tasks {sorted(self.manifest.tasks)}"

    @check("package")
    def layout(self) -> str:
        required = [
            "pyproject.toml",
            f"src/{self.package.module}/__init__.py",
            f"src/{self.package.module}/plugin.py",
            f"src/{self.package.module}/tasks.py",
            "tests",
            "evidence",
        ]
        if self.manifest.build or self.manifest.install:
            required.append("bridge")
        missing = [item for item in required if not (self.root / item).exists()]
        if missing:
            raise Fail(f"missing {missing}")
        return "standard layout"

    @check("package")
    def pyproject(self) -> str:
        project = self.package.pyproject().get("project", {})
        expected = f"vidyagym-{self.manifest.id}"
        if project.get("name") != expected:
            raise Fail(
                f"project.name is {project.get('name')!r}, expected {expected!r}"
            )
        target = self.package.entry_point()
        if target is None:
            raise Fail(
                f'no [project.entry-points."vidyagym.adapters"] {self.manifest.id}'
            )
        return target

    @check("package", name="plugin")
    def plugin_matches(self) -> str:
        from vidyagym.gym.env import require_observations
        from vidyagym.schemas import AdapterConfig

        plugin = self.package.plugin()
        declared = set(plugin.descriptor.tasks)
        if plugin.descriptor.id != self.manifest.id:
            raise Fail(
                f"plugin id {plugin.descriptor.id!r} != {self.manifest.id!r}"
            )
        if declared != set(self.manifest.tasks):
            raise Fail(
                f"plugin tasks {sorted(declared)} != manifest {sorted(self.manifest.tasks)}"
            )
        for task_id in self.manifest.tasks:
            task = plugin.create_task(task_id)
            if getattr(task, "id", None) != task_id:
                raise Fail(
                    f"task class for {task_id!r} has id {getattr(task, 'id', None)!r}"
                )
            config = AdapterConfig(game=self.manifest.id, task=task_id)
            require_observations(plugin.create_adapter(config).observation_space, task)
        return f"{len(declared)} task(s), frames and text in the observation"

    @check("package")
    def clean_content(self) -> str:
        problems = []
        scanned = 0
        for path, relative in _files(self.root):
            scanned += 1
            name = str(relative)
            if path.suffix.lower() in RETAIL_SUFFIXES:
                problems.append(f"{name}: looks like game content ({path.suffix})")
            is_evidence_frames = (
                relative.parts[0] == "evidence" and name.endswith(".frames.npz")
            )
            if is_evidence_frames:
                frame_err = _verify_evidence_frames(path)
                if frame_err is not None:
                    problems.append(f"{name}: {frame_err}")
            elif path.stat().st_size > MAX_FILE_BYTES:
                problems.append(
                    f"{name}: larger than {MAX_FILE_BYTES // (1024 * 1024)} MB"
                )
            if relative.as_posix() == "evidence/runs/index.jsonl":
                problems.extend(_verify_runs_index(path))
            if path.suffix.lower() in TEXT_SUFFIXES or path.name in {
                "Dockerfile",
                "Makefile",
            }:
                text = path.read_text(encoding="utf-8", errors="replace")
                if any(p.search(text) for p in SECRET_PATTERNS):
                    problems.append(
                        f"{name}: contains something that looks like a secret"
                    )
                if relative.parts[0] != "evidence":
                    match = ABSOLUTE_PATH.search(text)
                    if match:
                        problems.append(
                            f"{name}: personal absolute path {match.group(0)!r}"
                        )
        if problems:
            raise Fail("; ".join(problems[:20]))
        return f"{scanned} files scanned"

    @check("package")
    def system_deps(self) -> str:
        snapshot = Path("/etc/vidyagym-base-apt-manual.txt")
        if not snapshot.is_file() or not shutil.which("apt-mark"):
            raise Skip("no container base apt snapshot present")
        base = {
            line.strip()
            for line in snapshot.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip()
        }
        now = {
            line.strip()
            for line in subprocess.check_output(["apt-mark", "showmanual"], text=True).splitlines()
            if line.strip()
        }
        declared = {
            p.split("=", 1)[0].split(":", 1)[0].strip() for p in self.manifest.apt
        }
        undeclared = sorted(now - base - declared)
        if undeclared:
            raise Fail(
                f"undeclared apt package(s) installed during session: {undeclared}; "
                "add them to `apt:` in vidyagym.yaml so `vidyagym install` works on a fresh machine"
            )
        return f"{len(declared)} apt package(s) declared, 0 undeclared"

    @check("package")
    def qualification(self) -> str:
        from vidyagym.package.freshness import QualificationFreshness

        statuses = QualificationFreshness(self.package).evaluate_all()
        problems, passed = [], []
        for task, status in statuses.items():
            if not status.exists:
                if self.require_qualification:
                    problems.append(
                        f"{status.relative_path} missing; run `vidyagym qualify "
                        f"{self.manifest.id}/{task} --output {status.relative_path}`"
                    )
                continue
            if status.format_error is not None:
                problems.append(status.format_error)
                continue
            if status.failed_checks:
                problems.append(f"{task}: qualification failed: {list(status.failed_checks)}")
                continue
            if status.stale_reasons:
                problems.append(
                    f"{task}: stale qualification ({', '.join(status.stale_reasons)}); "
                    f"rerun `vidyagym qualify {self.manifest.id}/{task} --output {status.relative_path}`"
                )
                continue
            passed.append(task)
        if problems:
            raise Fail("; ".join(problems))
        return (
            f"passed for {', '.join(passed)}"
            if passed
            else "not qualified yet (allowed)"
        )


def check_package(directory: str | Path, *, require_qualification: bool = True) -> Report:
    return PackageChecks(directory, require_qualification=require_qualification).run()


__all__ = ["ManifestError", "PackageChecks", "check_package"]
