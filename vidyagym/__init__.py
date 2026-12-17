"""VidyaGym: agent-built, qualified Gymnasium environments for games you own."""

from ._version import __version__
from .data import Dataset, VidyaDataset, collect, record
from ._models import world_model
from .gym.api import make
from .gym.contracts import (
    AdapterPlugin,
    BundleBinding,
    GameAdapter,
    SimplePlugin,
    Task,
)
from .gym.env import ContractViolation, VidyaEnv
from .gym.input_space import (
    STANDARD_ACTION_SPACE,
    STANDARD_CONTROLS,
    STANDARD_KEYS,
    STANDARD_NOOP_ACTION,
    InputConfig,
    standard_action_space,
)
from .gym.timing import Limits, Timing
from .run import play, qualify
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
    "Dataset",
    "DetachReport",
    "GameAdapter",
    "GameEvent",
    "GameSession",
    "InputConfig",
    "Limits",
    "ModAttachment",
    "ModFile",
    "Observed",
    "QualificationIdentity",
    "ResetResult",
    "STANDARD_ACTION_SPACE",
    "STANDARD_CONTROLS",
    "STANDARD_KEYS",
    "STANDARD_NOOP_ACTION",
    "SimplePlugin",
    "Task",
    "TaskResult",
    "Timing",
    "Transition",
    "VidyaDataset",
    "VidyaEnv",
    "__version__",
    "collect",
    "make",
    "play",
    "qualify",
    "record",
    "standard_action_space",
    "world_model",
]
