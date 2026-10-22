"""Public, versioned schemas for VidyaGym adapters, bridges, and packages."""

from .models import (
    CORE_PROTOCOL_VERSION,
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    ClockMode,
    GameEvent,
    PixelSync,
    QualificationCheck,
    QualificationReport,
    QualificationStatus,
    ResetResult,
    TaskResult,
    Transition,
)

__all__ = [
    "CORE_PROTOCOL_VERSION",
    "AdapterConfig",
    "AdapterDescriptor",
    "CapabilitySet",
    "ClockMode",
    "GameEvent",
    "PixelSync",
    "QualificationCheck",
    "QualificationReport",
    "QualificationStatus",
    "ResetResult",
    "TaskResult",
    "Transition",
]
