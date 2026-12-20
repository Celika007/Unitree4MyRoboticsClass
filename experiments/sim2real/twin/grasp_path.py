"""Bind archived MPC objectives to a measured cube. No SDK, plant or command output."""
import json
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import transform, validate_pose
from .payload import DESCRIPTION, tcp_from_encoders

ARCHIVE = Path(__file__).resolve().parent.parent/"logs/explicit/live-20261218"


@lru_cache(maxsize=1)
def reference():
    data = json.loads((ARCHIVE/"cube-relative-path.json").read_text())
    rows = json.loads((ARCHIVE/"sim-validation-4b/cube-trace.json").read_text())["control"]
    seeds = {r["phase"]:np.asarray(r["q_ref"][:6]) for r in rows}
    phases = data["phases"]
    if data["length_unit"]!="m" or list(seeds)!=[r["phase"] for r in phases]:
        raise ValueError("归档参考与轨迹的阶段不一致")
    return [(r["phase"], validate_pose(r["T_initial_cube_goal"]), seeds[r["phase"]]) for r in phases]


@lru_cache(maxsize=1)
def bounds():
    arm = ET.parse(DESCRIPTION/"z1.urdf")
    limits = [arm.find(f"joint[@name='joint{i}']/limit") for i in range(1,7)]
    return np.array([[float(limit.get(key)) for limit in limits] for key in ("lower","upper")])


def solve_endpoint(goal, seed):
    """URDF-only version of the translation and rotation residual in World.solve."""
    def residual(q):
        current = tcp_from_encoders(q)
        angle = Rotation.from_matrix(current[:3,:3] @ goal[:3,:3].T).as_rotvec()
        return np.r_[current[:3,3]-goal[:3,3], .1*angle]

    lo,hi = bounds()
    sol = least_squares(residual,np.clip(seed,lo,hi),bounds=(lo,hi),max_nfev=60,gtol=1e-9)
    mm = 1000*np.linalg.norm(sol.fun[:3])
    rad = 10*np.linalg.norm(sol.fun[3:])
    return sol.x,dict(position_error_mm=float(mm),angle_error_deg=float(np.rad2deg(rad)),
                      reachable=bool(sol.success and mm<1 and rad<.015))


def assess_hover(target, measured=None):
    """Endpoint IK only. An archived seed cannot supply a real path's starting pose."""
    goal = transform(target,Rotation.from_euler("z",np.arctan2(target[1],target[0])))
    q = np.asarray(measured,float)
    if q.shape in ((6,),(7,)) and np.isfinite(q[:6]).all():
        _, fit = solve_endpoint(goal,q[:6])
        if fit["reachable"]:
            return fit
    _, fit = solve_endpoint(goal,reference()[0][2])
    return fit


def objectives(item, decision):
    if (item["candidate"]!="yellow_cube" or item["size_m"]!=[.05]*3 or
            item.get("instance_id",item.get("id"))!=decision.instance_id or
            decision.task!="hold" or decision.trigger!="now" or decision.axis not in ("auto","y")
            or decision.cycles not in (0,1,2)):
        raise ValueError("归档路径不适用当前目标、方向或次数")
    pose = transform(item["center_m"],Rotation.from_euler("z",item["yaw_deg"],degrees=True))
    validate_pose(pose)
    for name,local,seed in reference():
        if name.startswith("cycle_") and int(name.split("_")[1])>decision.cycles:
            continue
        yield name,pose@local,seed
