#!/usr/bin/env bash
set -euo pipefail

# Generate the Minecraft parkour environment from scratch using VidyaGym.
#
# Usage:
#   ./examples/minecraft/build.sh                    # interactive with claude
#   ./examples/minecraft/build.sh --hands-off        # fully autonomous build
#   ./examples/minecraft/build.sh --harness pi       # use pi instead
#   ./examples/minecraft/build.sh --sandbox          # run inside the Docker sandbox
#   ./examples/minecraft/build.sh --dry-run          # preview workspace + command

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec vidyagym build \
  "make a minecraft parkour environment where everything is configurable through the environment" \
  --dir "${SCRIPT_DIR}" \
  "$@"
