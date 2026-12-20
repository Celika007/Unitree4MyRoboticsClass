"""Replay the 19:04 Z1 dialogue using saved OpenMV images. No camera, socket or physical arm."""
import argparse
from copy import deepcopy
import json
import time

import cv2
import numpy as np

from link import Link
from model_lifecycle import model_slot
from replay_session import LOGS, ROOT, simulate
from scene import build
from scene_watch import SceneWatch
from skill_runtime import SkillSession
from task_policy import TaskPolicy

SESSION = LOGS / "chat-20261216-190405.jsonl"
EXPECTED = ["close", "home", "cube-1", "cube-1", "open", -10, "close", 20, 20, "home",
            "parcel-2", "watch", "parcel_absent", "recheck", "location", "inventory"]


def load_frame(event):
    return cv2.cvtColor(cv2.imread(str(LOGS/event["frame_file"])), cv2.COLOR_BGR2RGB)


def signature(plan):
    if not plan:
        return None
    skill = plan["skill"]
    if skill == "align" and plan["cm"] == 8 and not plan.get("side"):
        return plan["object"]
    if skill in ("move", "path"):
        steps = [plan["delta_cm"]] if skill == "move" else plan["steps_cm"]
        if all(s[:2] == [0, 0] and 0 < abs(s[2]) <= 12 for s in steps):
            return sum(s[2] for s in steps)
    return plan.get("action", skill)


def check_query(reply, expected, trace):
    if not isinstance(trace, dict) or trace.get("tool") != "scene_query":
        return False
    if "cube-2" not in reply or "黄色方块" not in reply:
        return False
    if expected == "location":
        return "XYZ" in reply and "未标定" in reply and trace["matched"] == ["cube-2"]
    if "未检测到快递盒" not in reply:
        return False
    if expected == "inventory":
        return "1 个" in reply and trace["current"] == ["cube-2"]
    return (trace["requested"] == ["cardboard_box"] and not trace["matched"]
            and trace["recheck"] == (expected == "recheck"))


def exercise_condition(policy, session, event, q, spec):
    # The log stores one image per question. Reuse frame 13 at synthetic timestamps
    # for the debounce test and re-run inference on that image, without changing IDs.
    scene = deepcopy(event["scene"])
    rgb = load_frame(event)
    watch = SceneWatch(deepcopy(spec), 0.)
    for i in range(1, 15):
        stamp = i / 10
        scene["timestamp_monotonic"] = stamp
        if watch.advance(scene, rgb, stamp):
            break
    else:
        raise ValueError("condition not triggered")
    watch.checking = True
    scene["timestamp_monotonic"] = time.monotonic()
    policy.crop_cache.clear()
    policy.observe_instances(rgb, scene)
    question = spec["action"]
    answer, features, branch = policy.ask_task(rgb, question, dict(
        mode="mujoco_simulated_feedback", scene_estimate=scene, execution="独立条件测试",
        tcp_base_m=session.kin.pose(q)[0].round(4).tolist(), robot_feedback=True,
        group="A2.0", controller="auto", calibrated_camera=False, image_source="OpenMV"))
    plan = answer["plan"]
    watch.verify(question, plan, scene)
    scene["resolved_target"] = policy.last_focus["id"]
    result = simulate(session, q, scene, question, plan, features, branch)
    return dict(frame=event["frame_file"], synthetic_timing=True, frames=watch.frames,
                blue_fraction=watch.clear, plan=plan, **result)


def replay(model_size, *, continuous=False):
    import torch
    rows = []
    model = build(lab_layout=ROOT/"lab_layout.json")
    start = time.monotonic()
    policy = TaskPolicy(model_size=model_size)
    init_s = round(time.monotonic()-start, 3)
    events = [r for r in map(json.loads, SESSION.read_text().splitlines()) if r["kind"] == "scene_input"]
    if len(events) != len(EXPECTED):
        raise ValueError("unexpected number of inputs")
    q = np.deg2rad(events[0]["measured_deg"])
    focus = topic = None
    output = LOGS / ("replay-190405-" + model_size + ("-continuous" if continuous else "") + ".json")
    for event, expected in zip(events, EXPECTED):
        scene = deepcopy(event["scene"])
        question = event["question"]
        rgb = load_frame(event)
        if not continuous:
            q = np.deg2rad(event["measured_deg"])
        session = SkillSession(Link(model.actuator_ctrlrange.copy(), demo=True), model,
                               controller="auto", model_size=model_size)
        row = dict(epoch=event["epoch"], frame=event["frame_file"], question=question, expected=expected,
                   start_deg=np.rad2deg(q).round(4).tolist(), passed=False)
        context = dict(mode="mujoco_simulated_feedback", scene_estimate=scene,
                       execution="按原图回放", focus=focus, scene_topic=topic,
                       tcp_base_m=session.kin.pose(q)[0].round(4).tolist(), robot_feedback=True,
                       group="A2.0", controller="auto", calibrated_camera=False, image_source="OpenMV")
        focus = topic = None
        try:
            start = time.monotonic()
            policy.observe_instances(rgb, scene)
            answer, features, branch = policy.ask_task(rgb, question, context)
            row.update(seconds=round(time.monotonic()-start, 3), answer=answer,
                       trace=policy.last_raw, source=policy.last_source_plan,
                       crops={o["id"]: o["qwen_crop"] for o in scene["objects"]})
            plan = answer["plan"]
            focus, topic = policy.last_focus, policy.last_topic
            if plan:
                if signature(plan) != expected:
                    raise ValueError("intent mismatch")
                if focus:
                    scene["resolved_target"] = focus["id"]
                result = simulate(session, q.copy(), scene, question, plan, features, branch)
                row.update(result)
                q = np.deg2rad(result["final_deg"])
            elif expected == "watch" and policy.last_watch:
                spec = policy.last_watch
                row["watch"] = spec
                if spec["source_id"] != "parcel-2" or spec["target_id"] != "cube-2":
                    raise ValueError("watch mismatch")
                row["condition"] = exercise_condition(policy, session, events[12], q.copy(), spec)
                q = np.deg2rad(row["condition"]["final_deg"])
            elif not check_query(answer["reply"], expected, policy.last_raw):
                raise ValueError("answer mismatch")
            row["passed"] = True
        except (TypeError, ValueError, KeyError) as exc:
            row.update(error=str(exc))
        rows.append(row)
        print(row["epoch"], question, row["passed"], row.get("error", ""), flush=True)
        output.write_text(json.dumps(dict(model=model_size, continuous=continuous, real=False,
            init_s=init_s, peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
            frozen_observations=True, results=rows), ensure_ascii=False, indent=2)+"\n")
    return all(row["passed"] for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="2b", choices=["2b", "4b"])
    parser.add_argument("--continuous", action="store_true",
                        help="start each task from prior success, including retries")
    args = parser.parse_args()
    with model_slot():
        if not replay(args.model, continuous=args.continuous):
            raise SystemExit(1)
