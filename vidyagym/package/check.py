"""`vidyagym package check`: is a generated package complete, consistent, and clean?"""

from __future__ import annotations

import json
import re
from pathlib import Path

from vidyagym.checks import CheckSuite, Fail, check
from vidyagym.package.manifest import (
    Manifest,
    ManifestError,
    load_manifest,
    qualification_path,
)
from vidyagym.package.package import Package
from vidyagym.schemas import Report

IGNORED_DIRS = {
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
    r"(/Users/[^/\s\"']+|/home/[^/\s\"']+|[A-Za-z]:\\\\?Users\\\\?[^\\\s\"']+)"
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
        from vidyagym.runtime import require_observations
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
            if path.stat().st_size > MAX_FILE_BYTES:
                problems.append(
                    f"{name}: larger than {MAX_FILE_BYTES // (1024 * 1024)} MB"
                )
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
    def docs_current(self) -> str:
        from vidyagym.package.docs import render_docs

        stale = []
        for name, text in render_docs(self.root).items():
            path = self.root / name
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        if stale:
            raise Fail(f"{stale} out of date; run `vidyagym docs {self.root}`")
        return "README.md, INSTALLATION.md, AGENTS.md, EVIDENCE.md current"

    @check("package")
    def qualification(self) -> str:
        problems, passed = [], []
        for task in self.manifest.tasks:
            relative = qualification_path(task)
            path = self.root / relative
            if not path.is_file():
                if self.require_qualification:
                    problems.append(
                        f"{relative} missing; run `vidyagym qualify {self.manifest.id}/{task} "
                        f"--output {relative}`"
                    )
                continue
            report = json.loads(path.read_text(encoding="utf-8"))
            if (report.get("adapter_id"), report.get("task")) != (self.manifest.id, task):
                problems.append(
                    f"{relative} is for {report.get('adapter_id')}/{report.get('task')}"
                )
                continue
            failed = [
                c["name"] for c in report.get("checks", []) if c["status"] == "failed"
            ]
            if failed:
                problems.append(f"{task}: qualification failed: {failed}")
            else:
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
