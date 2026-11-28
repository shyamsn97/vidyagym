"""Environment-package location and source-version helpers."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from vidyagym.gym.registry import resolve_task
from vidyagym.gym.registry import get_plugin

from .manifest import MANIFEST_NAME


def task_module(environment: str) -> str:
    adapter_id, _, task_id = environment.partition("/")
    plugin = get_plugin(adapter_id)
    task_id = resolve_task(plugin, task_id or None)
    return type(plugin.create_task(task_id)).__module__


def package_root(environment: str) -> Path:
    """Directory containing the environment package's manifest, or the current directory."""

    path = Path(sys.modules[task_module(environment)].__file__ or "").resolve()
    for parent in path.parents:
        if (parent / MANIFEST_NAME).is_file():
            return parent
    return Path.cwd()


def code_version(environment: str) -> str:
    """Hash every Python source file that defines an environment package."""

    root = Path(sys.modules[task_module(environment)].__file__ or "").parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + path.read_bytes())
    return digest.hexdigest()[:16]


__all__ = ["code_version", "package_root", "task_module"]
