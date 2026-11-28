"""Reach the machine games run on directly or through the builder sandbox."""

from .doctor import readiness
from .factory import host, in_sandbox
from .protocol import HOST_TOKEN_ENV, HOST_URL_ENV, Host, HostError, PackageRef

from .local import LocalHost
from .remote import RemoteGame, RemoteHost
from .server import HostServer, auto_approve, prompt_approve

__all__ = [
    "HOST_TOKEN_ENV",
    "HOST_URL_ENV",
    "Host",
    "HostError",
    "HostServer",
    "LocalHost",
    "PackageRef",
    "RemoteGame",
    "RemoteHost",
    "auto_approve",
    "host",
    "in_sandbox",
    "prompt_approve",
    "readiness",
]
