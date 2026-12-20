#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="$HOME/.local/share/z1-open-vla/bin/python"
cd "$project_dir"
for option in "$@"; do
    case "$option" in
        -h|--help|--sim)
            # Let argparse print help or reject a mode conflict without starting hardware.
            exec "$python_bin" experiments/sim2real/robot_chat.py --real --rotate180 "$@"
            ;;
    esac
done
if ! pgrep -x z1_ctrl >/dev/null; then
    gnome-terminal --title='Z1 厂家控制器' \
        --working-directory="$project_dir/开发工具/z1_controller-master/build" \
        -- ./z1_ctrl
    sleep 2
fi
exec "$python_bin" experiments/sim2real/robot_chat.py --real --rotate180 "$@"
