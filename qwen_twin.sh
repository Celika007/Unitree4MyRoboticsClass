#!/usr/bin/env bash
# Offline by default. --observe and --home-check --listen never send Z1 commands.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
app="$root/experiments/sim2real"
python="${Z1_TWIN_PYTHON:-$HOME/.local/share/z1-open-vla/bin/python}"
extras="${Z1_TWIN_EXTRAS:-$HOME/.local/share/z1-twin/extras}"
if [[ ! -x "$python" ]]; then
    echo "请设置 Z1_TWIN_PYTHON 指向安装了 MuJoCo 的 Python 解释器" >&2
    exit 1
fi
if [[ "${1:-}" == "--setup" ]]; then
    exec "$python" -m pip install --only-binary=:all: --target="$extras" --no-deps \
        'opencv-contrib-python-headless==4.10.0.84' 'osqp==1.0.5' 'python-fcl==0.7.0.10'
fi
export PYTHONPATH="$extras:$app${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
if [[ "${1:-}" == "--export-camera" ]]; then
    shift
    exec "$python" -u "$app/export_camera.py" "$@"
fi
if [[ "${1:-}" == "--track" ]]; then
    shift
    exec "$python" -u -m twin.track_camera "$@"
fi
if [[ "${1:-}" == "--compare-camera" ]]; then
    shift
    exec "$python" -u "$app/benchmark_cube_tracking.py" "$@"
fi
if [[ "${1:-}" == "--status" ]]; then
    shift
    exec "$python" -u -m twin.status "$@"
fi
if [[ "${1:-}" == "--home-check" ]]; then
    shift
    exec "$python" -u -m twin.home "$@"
fi
if [[ "${1:-}" == "--home-view" ]]; then
    shift
    export MUJOCO_GL=glfw
    if [[ " $* " == *" --render "* ]]; then export MUJOCO_GL=egl; fi
    exec "$python" -u -m twin.home_view "$@"
fi
if [[ "${1:-}" == "--observe" ]]; then
    shift
    export MUJOCO_GL=glfw
    if [[ " $* " == *" --headless "* ]]; then export MUJOCO_GL=egl; fi
    exec "$python" -u -m twin.monitor "$@"
fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if [[ " $* " == *" --viewer "* || ( " $* " == *" --replay "* && " $* " != *" --render "* ) ]]; then
    export MUJOCO_GL=glfw
fi
if [[ "${1:-}" == --check ]]; then
    shift
    cd "$app"
    exec "$python" -m unittest discover -s twin -t . "$@"
fi
if [[ "${1:-}" == --check-all ]]; then
    shift
    cd "$app"
    # Load the chosen OpenCV before legacy modules try the distro build.
    exec "$python" -c 'import cv2, sys, unittest
unittest.main(module=None,argv=["unittest","discover",*sys.argv[1:]])' "$@"
fi
if [[ "${1:-}" == "--field" ]]; then
    shift
    exec "$python" -u -m twin.field "$@"
fi
if [[ "${1:-}" == --evaluate ]]; then
    shift
    exec "$python" -u -m twin.benchmark "$@"
fi
exec "$python" -u -m twin.cli "$@"
