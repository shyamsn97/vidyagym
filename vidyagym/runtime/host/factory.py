"""Local host factory."""

from .protocol import Host


def in_sandbox() -> bool:
    return False


def host() -> Host:
    """Return the local host interface."""

    from .local import LocalHost

    return LocalHost()

