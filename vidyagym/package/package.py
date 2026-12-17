"""An environment package on disk: a folder with vidyagym.yaml, pyproject.toml, and src/."""

from __future__ import annotations

import importlib
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vidyagym.package.manifest import (
    MANIFEST_NAME,
    Manifest,
    ManifestError,
    load_manifest,
)
from vidyagym.gym.registry import ENTRY_POINT_GROUP

if TYPE_CHECKING:
    from vidyagym.gym.contracts import AdapterPlugin
    from vidyagym.schemas import Report

SKIP_DIRS = {".git", ".gradle", "build", "run", "node_modules", ".venv", "__pycache__"}


class PackageNotFound(LookupError):
    pass


def module_name(adapter_id: str) -> str:
    return "vidyagym_" + adapter_id.replace("-", "_")


class Package:
    """The folder around a `Manifest`: its Python module, plugin, install receipt, and game."""

    def __init__(self, manifest: Manifest):
        self.manifest = manifest

    @classmethod
    def load(cls, path: str | Path) -> Package:
        """A package directory, or its vidyagym.yaml."""

        return cls(load_manifest(path))

    @classmethod
    def discover(cls, workspace: str | Path, depth: int = 4) -> dict[str, Package]:
        """Every package declared under `workspace`, by id (the first one wins)."""

        found: dict[str, Package] = {}
        for path in _manifest_paths(Path(workspace).expanduser().resolve(), depth):
            try:
                package = cls.load(path)
            except ManifestError:
                continue
            found.setdefault(package.id, package)
        return found

    @classmethod
    def installed(cls, package_id: str) -> Package | None:
        """The package `vidyagym install` installed under this id, if its source still exists."""

        from vidyagym.package.install import read_receipt

        receipt = read_receipt(package_id)
        if receipt is None:
            return None
        try:
            return cls.load(receipt["manifest"])
        except (KeyError, ManifestError):
            return None

    @classmethod
    def find(cls, ref: str | Path, workspace: str | Path | None = None) -> Package:
        """A package by path, else by id: declared under `workspace` (default: the current
        directory), else installed."""

        path = Path(ref).expanduser()
        if (path / MANIFEST_NAME).is_file() or path.name == MANIFEST_NAME:
            return cls.load(path)
        package_id = str(ref)
        workspace = Path(workspace or Path.cwd())
        package = cls.discover(workspace).get(package_id) or cls.installed(package_id)
        if package is None:
            raise PackageNotFound(
                f"no vidyagym.yaml with id {package_id!r} in {workspace.resolve()} "
                "and no installed package with that id"
            )
        return package

    @property
    def id(self) -> str:
        return self.manifest.id

    @property
    def root(self) -> Path:
        return self.manifest.root

    @property
    def module(self) -> str:
        return module_name(self.id)

    def pyproject(self) -> dict[str, Any]:
        path = self.root / "pyproject.toml"
        if not path.is_file():
            return {}
        return tomllib.loads(path.read_text(encoding="utf-8"))

    def entry_point(self) -> str | None:
        project = self.pyproject().get("project", {})
        return project.get("entry-points", {}).get(ENTRY_POINT_GROUP, {}).get(self.id)

    def plugin(self) -> AdapterPlugin:
        """Import the plugin straight from `src/`, installed or not."""

        target = self.entry_point()
        if target is None:
            raise LookupError(
                f'pyproject.toml has no [project.entry-points."{ENTRY_POINT_GROUP}"] {self.id}'
            )
        module_path, _, attribute = target.partition(":")
        src = str(self.root / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        plugin = getattr(importlib.import_module(module_path), attribute)
        return plugin() if isinstance(plugin, type) else plugin

    def receipt(self) -> dict[str, Any] | None:
        from vidyagym.package.receipts import read_receipt

        return read_receipt(self.id)

    def typed_receipt(self) -> Any:
        from vidyagym.package.receipts import read_typed_receipt

        return read_typed_receipt(self.id)

    def freshness(self) -> Any:
        from vidyagym.package.freshness import QualificationFreshness

        return QualificationFreshness(self)

    def run_store(self) -> Any:
        from vidyagym.gym.evidence import RunStore

        return RunStore(self.root / "evidence" / "runs")

    def game_dir(self, override: str | Path | None = None) -> Path | None:
        """Where the game is installed: `override`, else the install receipt's directory if it
        still exists, else the first existing manifest candidate."""

        if override is not None:
            return Path(override).expanduser().resolve()
        receipt = self.receipt()
        if receipt and receipt.get("game_dir") and Path(receipt["game_dir"]).is_dir():
            return Path(receipt["game_dir"])
        return self.manifest.find_game_dir()

    def install(self, **options: Any) -> dict[str, Any]:
        from vidyagym.package.install import install

        return install(self.root, **options)

    def check(self, *, require_qualification: bool = True) -> Report:
        from vidyagym.package.check import check_package

        return check_package(self.root, require_qualification=require_qualification)


def _manifest_paths(root: Path, depth: int) -> Iterator[Path]:
    if (root / MANIFEST_NAME).is_file():
        yield root / MANIFEST_NAME
    if depth == 0:
        return
    for child in sorted(root.iterdir()):
        if child.is_dir() and child.name not in SKIP_DIRS and not child.is_symlink():
            yield from _manifest_paths(child, depth - 1)


def task_module(env_id: str) -> Any:
    """Locate the task source, not the shared SimplePlugin implementation."""
    from vidyagym.gym.contracts import SimplePlugin
    from vidyagym.gym.registry import get_plugin

    adapter_id, _, task_id = env_id.partition("/")
    plugin = get_plugin(adapter_id)
    if isinstance(plugin, SimplePlugin):
        factory = plugin._tasks.get(task_id or next(iter(plugin._tasks), ""))
        if getattr(factory, "__module__", None):
            return importlib.import_module(factory.__module__)
    return importlib.import_module(type(plugin).__module__)


def package_root(env_id: str) -> Path:
    """Nearest ancestor directory containing `vidyagym.yaml` for `env_id`, else the task directory."""
    mod = task_module(env_id)
    path = Path(getattr(mod, "__file__", ".")).resolve()
    for parent in (path.parent, *path.parents):
        if (parent / MANIFEST_NAME).is_file():
            return parent
    return path.parent


def code_version(env_id: str) -> str:
    """Source tree SHA-256 fingerprint for the package defining `env_id`."""
    from vidyagym.package.fingerprints import source_fingerprint

    return source_fingerprint(package_root(env_id)).sha256
