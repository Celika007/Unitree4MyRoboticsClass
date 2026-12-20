#!/usr/bin/env bash
# OpenMV → Qwen → MuJoCo only. Never start the vendor controller here.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "$HOME/.local/share/z1-open-vla/bin/python" experiments/sim2real/robot_chat.py --sim --parcel "$@"
