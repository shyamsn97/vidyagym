#!/bin/sh
# Install the host's VidyaGym (mounted read-only) into the sandbox venv, then run the command.
set -e
if [ -d /opt/vidyagym-src ]; then
    uv pip install --quiet --python /opt/venv/bin/python -e /opt/vidyagym-src
fi
exec "$@"
