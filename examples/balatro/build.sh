#!/usr/bin/env bash
set -euo pipefail

# Generate the Balatro full-run environment from scratch using VidyaGym.
#
# Usage:
#   ./examples/balatro/build.sh                    # interactive with claude
#   ./examples/balatro/build.sh --hands-off        # fully autonomous build
#   ./examples/balatro/build.sh --harness pi       # use pi instead
#   ./examples/balatro/build.sh --sandbox          # run inside the Docker sandbox
#   ./examples/balatro/build.sh --dry-run          # preview workspace + command

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec vidyagym build \
  "make a Balatro full-run environment that is highly configurable through task_kwargs (deck, stake, starting jokers, blinds, antes, money, hands, discards, consumables, vouchers, etc.) while defaulting to a normal seeded random run starting like any standard Balatro run" \
  --dir "${SCRIPT_DIR}" \
  "$@"
