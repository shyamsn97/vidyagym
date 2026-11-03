"""Public, versioned schemas for VidyaGym adapters, bridges, and packages."""

from .models import (
    CORE_PROTOCOL_VERSION,
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    CheckResult,
    CheckStatus,
    GameEvent,
    Observed,
    PixelSync,
    QualificationReport,
    Report,
    ResetResult,
    TaskResult,
    Transition,
)

__all__ = [
    "CORE_PROTOCOL_VERSION",
    "AdapterConfig",
    "AdapterDescriptor",
    "CapabilitySet",
    "GameEvent",
    "CheckResult",
    "CheckStatus",
    "Observed",
    "PixelSync",
    "QualificationReport",
    "Report",
    "ResetResult",
    "TaskResult",
    "Transition",
]
