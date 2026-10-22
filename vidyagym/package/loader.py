"""Load a package's plugin straight from its source directory."""

from __future__ import annotations

import importlib
import sys
import tomllib
from pathlib import Path
from typing import Any

from vidyagym.runtime import AdapterPlugin

ENTRY_POINT_GROUP = "vidyagym.adapters"


def module_name(adapter_id: str) -> str:
    return "vidyagym_" + adapter_id.replace("-", "_")


def read_pyproject(root: Path) -> dict[str, Any]:
    path = root / "pyproject.toml"
    if not path.is_file():
        return {}
    return tomllib.loads(path.read_text(encoding="utf-8"))


def entry_point(root: Path, adapter_id: str) -> str | None:
    project = read_pyproject(root).get("project", {})
    return project.get("entry-points", {}).get(ENTRY_POINT_GROUP, {}).get(adapter_id)


def load_plugin(root: Path, adapter_id: str) -> AdapterPlugin:
    target = entry_point(root, adapter_id)
    if target is None:
        raise LookupError(
            f'pyproject.toml has no [project.entry-points."{ENTRY_POINT_GROUP}"] {adapter_id}'
        )
    module_path, _, attribute = target.partition(":")
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    module = importlib.import_module(module_path)
    plugin = getattr(module, attribute)
    return plugin() if isinstance(plugin, type) else plugin
