#!/usr/bin/env bash
# Start with explicit confirmation for each physical target.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec bash experiments/sim2real/start_chat.sh --manual --parcel "$@"
