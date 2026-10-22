"""`vidyagym package check`: is a generated package complete, consistent, and clean?"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vidyagym.package.loader import (
    entry_point,
    load_plugin,
    module_name,
    read_pyproject,
)
from vidyagym.package.manifest import Manifest, ManifestError, load_manifest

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


def check_package(
    directory: str | Path, *, require_qualification: bool = True
) -> list[dict[str, Any]]:
    root = Path(directory).expanduser().resolve()
    results: list[dict[str, Any]] = []
    manifest: Manifest | None = None

    def record(name: str, fn: Callable[[], str | None]) -> bool:
        try:
            detail = fn()
        except Exception as exc:
            results.append(
                {"check": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"}
            )
            return False
        results.append({"check": name, "ok": True, "detail": detail})
        return True

    def manifest_valid() -> str:
        nonlocal manifest
        manifest = load_manifest(root)
        return f"id {manifest.id}, tasks {sorted(manifest.tasks)}"

    if not record("manifest", manifest_valid):
        return results
    assert manifest is not None
    module = module_name(manifest.id)

    def layout() -> str:
        required = [
            "pyproject.toml",
            f"src/{module}/__init__.py",
            f"src/{module}/plugin.py",
            f"src/{module}/tasks.py",
            "tests",
            "evidence",
        ]
        if manifest.build or manifest.install:
            required.append("bridge")
        missing = [item for item in required if not (root / item).exists()]
        if missing:
            raise AssertionError(f"missing {missing}")
        return "standard layout"

    def pyproject() -> str:
        project = read_pyproject(root).get("project", {})
        expected = f"vidyagym-{manifest.id}"
        if project.get("name") != expected:
            raise AssertionError(
                f"project.name is {project.get('name')!r}, expected {expected!r}"
            )
        target = entry_point(root, manifest.id)
        if target is None:
            raise AssertionError(
                f'no [project.entry-points."vidyagym.adapters"] {manifest.id}'
            )
        return target

    def plugin_matches() -> str:
        from vidyagym.runtime import require_observations
        from vidyagym.schemas import AdapterConfig

        plugin = load_plugin(root, manifest.id)
        declared = set(plugin.descriptor.tasks)
        if plugin.descriptor.id != manifest.id:
            raise AssertionError(
                f"plugin id {plugin.descriptor.id!r} != {manifest.id!r}"
            )
        if declared != set(manifest.tasks):
            raise AssertionError(
                f"plugin tasks {sorted(declared)} != manifest {sorted(manifest.tasks)}"
            )
        for task_id in manifest.tasks:
            task = plugin.create_task(task_id)
            if getattr(task, "id", None) != task_id:
                raise AssertionError(
                    f"task class for {task_id!r} has id {getattr(task, 'id', None)!r}"
                )
            config = AdapterConfig(game=manifest.id, task=task_id)
            require_observations(plugin.create_adapter(config).observation_space, task)
        return f"{len(declared)} task(s), frames and text in the observation"

    def clean_content() -> str:
        problems = []
        scanned = 0
        for path, relative in _files(root):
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
            raise AssertionError("; ".join(problems[:20]))
        return f"{scanned} files scanned"

    def docs_current() -> str:
        from vidyagym.package.docs import render_docs

        stale = []
        for name, text in render_docs(root).items():
            path = root / name
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        if stale:
            raise AssertionError(f"{stale} out of date; run `vidyagym docs {root}`")
        return "README.md, INSTALLATION.md, AGENTS.md current"

    def qualification() -> str:
        path = root / "evidence" / "qualification.json"
        if not path.is_file():
            if not require_qualification:
                return "not qualified yet (allowed)"
            raise AssertionError(
                "evidence/qualification.json missing; run `vidyagym qualify <id>/<task> "
                "--output evidence/qualification.json`"
            )
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("adapter_id") != manifest.id:
            raise AssertionError(f"report is for {report.get('adapter_id')!r}")
        failed = [
            c["name"] for c in report.get("checks", []) if c["status"] == "failed"
        ]
        if failed:
            raise AssertionError(f"qualification failed: {failed}")
        return f"passed for task {report.get('task')}"

    record("layout", layout)
    record("pyproject", pyproject)
    record("plugin", plugin_matches)
    record("clean_content", clean_content)
    record("docs_current", docs_current)
    record("qualification", qualification)
    return results


__all__ = ["ManifestError", "check_package"]
