"""Render the measured OpenMV/Z1 layout using native MuJoCo (no robot connection)."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from scene import build
from parcel_scene import show_parcel

HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=HERE / "lab_layout.json")
    parser.add_argument("--output", type=Path, default=HERE / "logs/lab-layout.png")
    parser.add_argument("--feedback", type=Path, help="saved encoder report, does not connect to hardware")
    parser.add_argument("--observation", type=Path, help="saved observe_board scene including a box and optional encoders")
    parser.add_argument("--camera", choices=("overview","openmv","openmv_fit","top","front"), default="overview")
    args = parser.parse_args()
    model = build(lab_layout=args.layout)
    data = mj.MjData(model)
    observation = json.loads(args.observation.read_text()) if args.observation else {}
    if args.observation:
        show_parcel(model,data,observation)
    if args.feedback or "measured_deg" in observation:
        state = json.loads(args.feedback.read_text()) if args.feedback else observation
        q = np.asarray(state["measured_deg"], dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("反馈文件必须包含7个有限角度")
        data.qpos[:] = np.deg2rad(q)
    mj.mj_forward(model, data)
    model.vis.global_.offwidth, model.vis.global_.offheight = 1000, 750
    camera = mj.MjvCamera()
    camera.lookat[:] = [.105,.025,.055]
    camera.distance = 1.66
    camera.azimuth, camera.elevation = -68, -36
    if args.camera in ("top", "front"):
        camera.azimuth = -90
        camera.elevation = -89.99 if args.camera == "top" else -6
        camera.distance = 1.7
    options = mj.MjvOption()
    options.geomgroup[3] = 0  # Show manufacturer visual gripper, not collision slabs.
    options.geomgroup[4] = 1
    if args.camera.startswith("openmv"):
        camera = args.camera
        # Hide the illustrative rays and support in the optical image only.
        for i in range(model.ngeom):
            name = model.geom(i).name
            if name and (name.startswith("camera_frustum") or name in ("camera_support", "camera_housing", "camera_lens")):
                model.geom_rgba[i, 3] = 0
    with mj.Renderer(model, height=750, width=1000) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=options)
        rgb = renderer.render()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    print(args.output)


if __name__ == "__main__":
    main()
