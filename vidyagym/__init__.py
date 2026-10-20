"""VidyaGym: agent-built, qualified Gymnasium environments for owned games."""

from .api import make
from .runtime import AdapterBuild, AdapterPlugin, ContractViolation
from .schemas import (
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    Evaluation,
    GameEvent,
    TaskSpec,
    TickReceipt,
    TickToken,
)

__version__ = "0.1.0a0"

__all__ = [
    "AdapterBuild",
    "AdapterConfig",
    "AdapterDescriptor",
    "AdapterPlugin",
    "CapabilitySet",
    "ContractViolation",
    "Evaluation",
    "GameEvent",
    "TaskSpec",
    "TickReceipt",
    "TickToken",
    "__version__",
    "make",
]
