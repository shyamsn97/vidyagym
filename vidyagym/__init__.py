"""VidyaGym: agent-built, qualified Gymnasium environments for games you own."""

__version__ = "0.1.0a0"

from .api import make  # noqa: E402
from .runtime import (  # noqa: E402
    AdapterPlugin,
    ContractViolation,
    GameAdapter,
    SimplePlugin,
    Task,
    VidyaEnv,
)
from .schemas import (  # noqa: E402
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    GameEvent,
    ResetResult,
    TaskResult,
    Transition,
)

__all__ = [
    "AdapterConfig",
    "AdapterDescriptor",
    "AdapterPlugin",
    "CapabilitySet",
    "ContractViolation",
    "GameAdapter",
    "GameEvent",
    "ResetResult",
    "SimplePlugin",
    "Task",
    "TaskResult",
    "Transition",
    "VidyaEnv",
    "__version__",
    "make",
]
