"""Choose the local or sandbox-remote host."""

import os

from .protocol import HOST_URL_ENV, Host


def in_sandbox() -> bool:
    return bool(os.environ.get(HOST_URL_ENV))


def host() -> Host:
    """`RemoteHost` inside the builder sandbox, `LocalHost` everywhere else."""

    if in_sandbox():
        from .remote import RemoteHost

        return RemoteHost()
    from .local import LocalHost

    return LocalHost()

