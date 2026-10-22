"""The VidyaGym bridge protocol: JSON lines over TCP between Python and a game mod."""

from .adapter import BridgeAdapter
from .check import check_bridge
from .client import BRIDGE_PROTOCOL_VERSION, BridgeClient, BridgeError
from .codec import BridgeProtocolError, from_wire, to_wire

__all__ = [
    "BRIDGE_PROTOCOL_VERSION",
    "BridgeAdapter",
    "BridgeClient",
    "BridgeError",
    "BridgeProtocolError",
    "check_bridge",
    "from_wire",
    "to_wire",
]
