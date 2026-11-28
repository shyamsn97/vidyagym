"""Generated environment packages: manifest, scaffolding, checks, docs, install, bundle."""

from .bundle import EnvBundle, bundle, load_creation_trace, record_creation_step
from .fingerprints import (
    artifact_fingerprints,
    game_fingerprint,
    manifest_game_fingerprint,
    source_fingerprint,
)
from .installed import InstalledEnvironment, resolve_installed_environment
from .manifest import MANIFEST_NAME, Manifest, ManifestError, Platform, load_manifest
from .receipt import InstallReceipt

__all__ = [
    "EnvBundle",
    "InstalledEnvironment",
    "InstallReceipt",
    "MANIFEST_NAME",
    "Manifest",
    "ManifestError",
    "Platform",
    "artifact_fingerprints",
    "bundle",
    "game_fingerprint",
    "load_creation_trace",
    "load_manifest",
    "manifest_game_fingerprint",
    "record_creation_step",
    "resolve_installed_environment",
    "source_fingerprint",
]
