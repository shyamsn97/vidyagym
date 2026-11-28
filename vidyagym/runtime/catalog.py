"""Trusted package-spec lookup used by host services."""

from __future__ import annotations

from typing import Protocol

from .specs import BridgeSpec, LaunchSpec


class PackageCatalog(Protocol):
    def bridge_spec(self, package_id: str) -> BridgeSpec: ...

    def launch_spec(self, package_id: str) -> LaunchSpec: ...


__all__ = ["PackageCatalog"]
