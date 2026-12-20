"""Measured layout visualization, deliberately separate from calibrated perception."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def vector(values):
    return " ".join(f"{value:.9g}" for value in values)


def board_corners(config):
    x = config["base_to_metal_edge_m"] + config["edge_gap_m"]
    y = config["board_near_y_m"]
    w, h = config["operation_surface_size_m"]
    return np.float32([[x, y], [x+w, y], [x+w, y-h], [x, y-h]])


def add_layout(root, path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    world = root.find("worldbody")
    # An mjGEOM_PLANE is infinite even when rendered transparent or with a finite size.
    world.remove(world.find("geom[@type='plane']"))
    def geom(parent, **attrs):
        return ET.SubElement(parent, "geom", contype="0", conaffinity="0", group="4", **attrs)
    edge = config["base_to_metal_edge_m"]
    def surface(**attrs):
        return ET.SubElement(world, "geom", type="box", group="4", **attrs)
    surface(name="base_table_sketch", pos=vector([edge-.23, 0, -.013]),
         size=".23 .51 .013", rgba=".43 .47 .51 1")
    center = board_corners(config).mean(axis=0)
    half = np.array(config["operation_surface_size_m"])/2
    height = config["operation_surface_z_m"]
    surface(name="operation_table_sketch", pos=vector([*center, height-.015]),
         size=vector([*half,.015]), rgba=".10 .40 .80 1")
    surface(name="board_case", pos=vector([*center, height-.115]),
         size=vector([*(half+.024),.085]), rgba=".07 .08 .10 1")
    for axis in (0, 1):
        for d in np.arange(.05, 2*half[axis]-.001, .05):
            p = center.copy()
            p[axis] += d-half[axis]
            size = half.copy()
            size[axis] = .00035
            geom(world, type="box", pos=vector([*p,height+.0001]),
                 size=vector([*size,.0001]), rgba=".60 .82 .99 .65")
    pos = np.asarray(config["camera_position_m"], dtype=float)
    yaw, pitch = np.deg2rad([config["camera_yaw_deg"], config["camera_pitch_deg"]])
    forward = np.array([np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw), np.sin(pitch)])
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.])
    up = np.cross(right, forward)
    basis = np.column_stack([right, up, -forward])
    basis = basis @ Rotation.from_euler("z", config["camera_roll_deg"], degrees=True).as_matrix()
    xyzw = Rotation.from_matrix(basis).as_quat()
    body = ET.SubElement(world, "body", name="openmv_mount", pos=vector(pos), quat=vector(xyzw[[3,0,1,2]]))
    geom(body, name="camera_housing", type="box", pos="0 0 .012", size=".021 .016 .008",
         rgba=".13 .5 .17 1")
    geom(body, name="camera_lens", type="cylinder", pos="0 0 .002", size=".007 .003", rgba=".06 .06 .06 1")
    ET.SubElement(body, "camera", name="openmv", fovy=str(config["camera_fovy_deg"]))
    if "display_fit" in config:
        fit = config["display_fit"]
        angle = np.deg2rad(fit["yaw_deg"]-config["camera_yaw_deg"])
        width, rows = config["camera_resolution"]
        adjusted = Rotation.from_euler("z",angle).as_matrix() @ basis
        ET.SubElement(world, "camera", name="openmv_fit", pos=vector(pos),
                      xyaxes=vector(adjusted[:,:2].T.ravel()), resolution=f"{width} {rows}",
                      sensorsize=f"{width} {rows}", focalpixel=vector([fit["focal_px"]]*2),
                      principalpixel=vector([0,rows/2-fit["cy_px"]]))
    geom(world, name="camera_support", type="capsule", size=".003",
         fromto=vector([pos[0], pos[1], 0., *pos]), rgba=".8 .7 .2 1")
    depth = .26
    half_y = depth*np.tan(np.deg2rad(config["camera_fovy_deg"])/2)
    half_x = half_y*config["camera_resolution"][0]/config["camera_resolution"][1]
    for i, (x,y) in enumerate(((-1,-1),(-1,1),(1,1),(1,-1))):
        end = pos + basis @ np.array([x*half_x,y*half_y,-depth])
        geom(world, name=f"camera_frustum_{i}", type="capsule", size=".0008",
             fromto=vector([*pos,*end]), rgba="1 .75 .15 .35")
    # Observation proxy: mocap adds no actuators, DOFs or contact pairs to the Z1.
    parcel = ET.SubElement(world, "body", name="parcel_proxy", mocap="true", pos="0 0 -1")
    ET.SubElement(parcel, "geom", name="parcel_box", type="box", size=".10 .10 .08",
                  rgba=".76 .45 .16 0", contype="0", conaffinity="0")
    cube = ET.SubElement(world, "body", name="cube_proxy", mocap="true", pos="0 0 -1")
    ET.SubElement(cube, "geom", name="yellow_cube", type="box", size=".025 .025 .025",
                  rgba="1 .85 .05 0", contype="0", conaffinity="0")
