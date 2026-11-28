"""The VidyaGym bridge protocol: JSON lines over TCP between Python and a game mod."""

from .adapter import BridgeAdapter
from .check import BridgeChecks, check_bridge, check_installed_bridge
from .client import BRIDGE_PROTOCOL_VERSION, BridgeClient, BridgeError, BridgeTimeout
from .codec import BridgeProtocolError, from_wire, to_wire
from .connection import BridgeConnection
from .poll import PollResult, observe_until_applied

__all__ = [
    "BRIDGE_PROTOCOL_VERSION",
    "BridgeAdapter",
    "BridgeClient",
    "BridgeConnection",
    "BridgeError",
    "BridgeTimeout",
    "BridgeProtocolError",
    "BridgeChecks",
    "PollResult",
    "check_bridge",
    "check_installed_bridge",
    "from_wire",
    "observe_until_applied",
    "to_wire",
]
