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
from .runtime.timing import Limits, Timing  # noqa: E402
from .schemas import (  # noqa: E402
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    GameEvent,
    Observed,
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
    "Limits",
    "Observed",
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
