"""Trusted package catalogs for local and workspace-scoped host operations."""

from __future__ import annotations

from pathlib import Path

from vidyagym.runtime.catalog import PackageCatalog
from vidyagym.runtime.specs import BridgeSpec, LaunchSpec

from .manifest import Manifest
from .package import Package, PackageNotFound


class WorkspaceCatalog(PackageCatalog):
    """Resolve only manifests declared under one approved workspace."""

    def __init__(self, workspace: str | Path):
        self.workspace = Path(workspace).expanduser().resolve()

    def manifests(self) -> dict[str, Manifest]:
        return {
            package_id: package.manifest
            for package_id, package in Package.discover(self.workspace).items()
        }

    def manifest(self, package_id: str) -> Manifest:
        try:
            return self.manifests()[package_id]
        except KeyError:
            raise PackageNotFound(
                f"no vidyagym.yaml with id {package_id!r} in {self.workspace}"
            ) from None

    def bridge_spec(self, package_id: str) -> BridgeSpec:
        return self.manifest(package_id).bridge_spec()

    def launch_spec(self, package_id: str) -> LaunchSpec:
        return self.manifest(package_id).launch_spec()


__all__ = ["WorkspaceCatalog"]
