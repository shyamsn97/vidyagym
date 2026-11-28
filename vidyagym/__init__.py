"""VidyaGym: agent-built, qualified Gymnasium environments for games you own."""

from ._version import __version__
from .gym.api import make
from .gym.contracts import (
    AdapterPlugin,
    BundleBinding,
    GameAdapter,
    SimplePlugin,
    Task,
)
from .gym.env import ContractViolation, VidyaEnv
from .gym.timing import Limits, Timing
from .schemas import (
    AdapterConfig,
    AdapterDescriptor,
    BundleSnapshot,
    CapabilitySet,
    CreationStep,
    CreationTrace,
    DetachReport,
    GameEvent,
    GameSession,
    ModAttachment,
    ModFile,
    Observed,
    QualificationIdentity,
    ResetResult,
    TaskResult,
    Transition,
)

__all__ = [
    "AdapterConfig",
    "AdapterDescriptor",
    "AdapterPlugin",
    "BundleBinding",
    "BundleSnapshot",
    "CapabilitySet",
    "ContractViolation",
    "CreationStep",
    "CreationTrace",
    "DetachReport",
    "GameAdapter",
    "GameEvent",
    "GameSession",
    "Limits",
    "ModAttachment",
    "ModFile",
    "Observed",
    "QualificationIdentity",
    "ResetResult",
    "SimplePlugin",
    "Task",
    "TaskResult",
    "Timing",
    "Transition",
    "VidyaEnv",
    "__version__",
    "make",
]
