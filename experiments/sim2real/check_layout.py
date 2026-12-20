"""Quantify nominal projection error on the December 16 lab references, without moving Z1."""
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from parcel_scene import Board
from scene import build

HERE = Path(__file__).parent


def main():
    folder = HERE/"logs/board-test-v1"
    layout = folder/"layout.json"
    board = Board(layout)
    state = json.loads((folder/"observed.json").read_text())
    report = json.loads((folder/"summary.json").read_text())
    config = json.loads(layout.read_text())
    model = build()
    data = mj.MjData(model)
    data.qpos[:] = np.deg2rad(state["measured_deg"])
    mj.mj_forward(model,data)
    # Roughly picked board corners, shoulder, jaw pivot, TCP and base on the VGA reference.
    points = np.vstack([np.c_[board.xy,np.full(4,board.floor)], data.body("link02").xpos,
                        data.body("gripperMover").xpos, data.site("tcp").xpos, np.zeros(3)])
    uv = np.vstack([board.pixels,[566,245],[463,151],[382,168],[550,390]])
    offset = points-board.camera

    def project(params):
        yaw,focal,cy = params
        forward = np.array([np.cos(yaw),np.sin(yaw),0])
        right = np.array([np.sin(yaw),-np.cos(yaw),0])
        depth = offset @ forward
        return np.stack([320+focal*(offset@right)/depth,cy-focal*offset[:,2]/depth],axis=1)

    nominal = [np.deg2rad(config["camera_yaw_deg"]),
               240/np.tan(np.deg2rad(config["camera_fovy_deg"]/2)),240]
    fit = least_squares(lambda x:(project(x)-uv).ravel(),nominal)
    def metrics(params):
        error = np.linalg.norm(project(params)-uv,axis=1)
        return {"yaw_deg":float(np.rad2deg(params[0])), "focal_px":params[1], "cy_px":params[2],
                "rms_px":float(np.sqrt(np.mean(error**2))), "residuals_px":error.tolist()}

    # Separate estimate from the phone photo. The visible lid is above the board, so
    # projecting it onto the plane is a consistency check only, not ground truth.
    top_board = np.float32([[581,828],[112,792],[135,267],[589,314]])
    lid = np.float32([[298,610],[389,463],[495,528],[396,680]])
    H = cv2.getPerspectiveTransform(top_board,board.xy)
    xy = cv2.perspectiveTransform(lid[None],H)[0]
    lengths = np.linalg.norm(np.roll(xy,1,axis=0)-xy,axis=1).reshape(2,2).mean(axis=0)
    center = xy.mean(axis=0)*1000
    result = {"calibrated":False, "fit_points_vga_px":uv.tolist(), "nominal":metrics(nominal),
              "display_fit":metrics(fit.x), "overhead_board_px":top_board.tolist(),
              "overhead_lid_px":lid.tolist(), "overhead_center_xy_mm":center.tolist(),
              "overhead_lid_length_width_mm":sorted((lengths*1000).tolist(),reverse=True),
              "view_difference_mm":float(np.linalg.norm(center-report["median_center_mm"][:2]))}
    (folder/"layout-check.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == "__main__":
    main()
