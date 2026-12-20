"""Bind a semantic waypoint path to a single observed object for simulation."""
import re
import time

import numpy as np
from scipy.spatial.transform import Rotation


def locate(scene, object_id, now):
    if (not scene or scene.get("frame") != "z1_base"
            or not 0 <= now-scene["timestamp_monotonic"] <= .5):
        raise ValueError("没有新鲜的基座坐标观测")
    matches = [o for o in scene["objects"] if o["id"] == object_id]
    if len(matches) != 1:
        raise ValueError("目标丢失或 ID 不唯一")
    return matches[0]


def bind_target(plan, question, semantics, scene, started):
    chosen = plan["object"]
    if not semantics or semantics.get("frame") != "z1_base":
        raise ValueError("缺少图像语义复核")
    # The VLM saw the frame at request time. Always re-check against the live tracker.
    old = locate(semantics, chosen, started)
    kind = old["candidate"]
    if not old.get("semantic_match") or old.get("qwen_crop") != kind:
        raise ValueError("Qwen 裁剪复核与几何候选不一致")
    names = []
    if re.search("方块|立方|物块|积木|黄块|黄色", question):
        names.append("yellow_cube")
    if re.search("快递|包裹|箱|纸盒|盒子", question):
        names.append("cardboard_box")
    ids = re.findall(r"(?:cube|parcel)-\d+", question)
    binding = semantics.get("resolved_target")
    if ((ids and ids != [chosen]) or (names and names != [kind]) or
            (not ids and binding != chosen and
             len([o for o in semantics["objects"] if not names or o["candidate"] == kind]) != 1)):
        raise ValueError("目标不唯一或与指定类别不符，请明确指定一个实例 ID")
    current = locate(scene, chosen, time.monotonic())
    center = np.asarray(current["center_m"], dtype=float)
    size = np.asarray(current["size_m"], dtype=float)
    if (center.shape != (3,) or size.shape != (3,) or not np.isfinite([center, size]).all()
            or np.any(size <= 0) or current["candidate"] != kind
            or np.linalg.norm(center-old["center_m"]) > .015):
        raise ValueError("目标位置或类别已变化，请重新规划")
    offset = np.zeros(2)
    if plan.get("side") == "base":
        # Support of the oriented footprint in the horizontal direction toward the base.
        yaw = np.deg2rad(current["yaw_deg"])
        radius = np.linalg.norm(center[:2])
        if radius < .01 or not np.isfinite(yaw):
            raise ValueError("无法确定目标朝基座的方向")
        toward = -center[:2]/radius
        axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        extent = np.abs(toward @ axes) @ (size[:2]/2)
        offset = toward*(extent+.03)
    return dict(id=chosen, kind=kind, center=center, top=center[2]+size[2]/2, offset=offset)


def check_tracking(binding, scene):
    obj = locate(scene, binding["id"], time.monotonic())
    distance = np.linalg.norm(binding["center"]-obj["center_m"])
    if obj["candidate"] != binding["kind"] or not np.isfinite(distance) or distance > .015:
        raise ValueError("目标移动超过 15 mm 或类别改变，需要重新规划")


def alignment_path(plan, binding, start, rotation):
    target = binding["center"].copy()
    target[:2] += binding["offset"]
    target[2] = binding["top"] + plan["cm"] / 100
    yaw = np.arctan2(target[1], target[0])
    down = Rotation.from_euler("z", yaw)
    near = np.linalg.norm(target-start) <= .04 and (down*rotation.inv()).magnitude() <= .015
    if not near and plan["path"] != ["approach", "above"]:
        raise ValueError("当前姿态需要先规划 approach，再到 above")
    if near:
        return [target], down, False
    # Approach 20 mm inward, leaving the final translation to the Cartesian policy.
    approach = target - .02*np.array([np.cos(yaw), np.sin(yaw), 0.])
    return [approach, target], down, True
