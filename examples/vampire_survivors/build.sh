#!/usr/bin/env bash
set -euo pipefail

# Generate the Vampire Survivors environment from scratch using VidyaGym.
#
# Usage:
#   ./examples/vampire_survivors/build.sh                    # interactive with claude
#   ./examples/vampire_survivors/build.sh --hands-off        # fully autonomous build
#   ./examples/vampire_survivors/build.sh --harness pi       # use pi instead
#   ./examples/vampire_survivors/build.sh --sandbox          # run inside the Docker sandbox
#   ./examples/vampire_survivors/build.sh --dry-run          # preview workspace + command

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec vidyagym build \
  "make a Vampire Survivors environment for surviving and clearing a stage (defaulting to Mad Forest with Antonio, configurable stage/character via task_kwargs)" \
  --dir "${SCRIPT_DIR}" \
  "$@"
