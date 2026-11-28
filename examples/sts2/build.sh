#!/usr/bin/env bash
set -euo pipefail

# Generate the Slay the Spire 2 environment from scratch using VidyaGym.
#
# Usage:
#   ./examples/sts2/build.sh                    # interactive with claude
#   ./examples/sts2/build.sh --harness pi       # use pi instead
#   ./examples/sts2/build.sh --sandbox          # run inside the Docker sandbox
#   ./examples/sts2/build.sh --dry-run          # preview workspace + command

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec vidyagym build \
  "make a slay the spire 2 environment where we face a random boss with a random deck of cards. everything should be configurable through the environment" \
  --dir "${SCRIPT_DIR}" \
  "$@"
