"""A2 simulation regression on recorded scene estimates and a separate saved RGB image."""
import json
from pathlib import Path
import time
from unittest.mock import patch

import cv2
import numpy as np

from link import JOINTCTRL, Link
from model_lifecycle import model_slot
from scene import build
from skill_runtime import SkillSession
from task_policy import TaskPolicy

ROOT = Path(__file__).parent
LOGS = ROOT/"logs"
SOURCE = LOGS/"chat-20261216-162622.jsonl"
IMAGE = LOGS/"board-test-v2/observed.png"
EXPECTED = [
    ("home",), ("close",), ("front","cube-1"), ("align","parcel-1"), ("align","parcel-1"),
    ("move",10), ("delta",30), ("move",10), ("close",), ("move",-5),
    ("align","parcel-36"), ("align","cube-7"), ("align","cube-7"), ("absolute",40),
    *([("close",)] * 6)
]


def expected_signature(plan):
    if not plan:
        return ("none",)
    if plan["skill"] == "gripper":
        if "action" in plan:
            return (plan["action"],)
        if "opening_deg" in plan:
            return ("absolute",plan["opening_deg"])
        return ("delta",plan["delta_opening_deg"])
    if plan["skill"] == "align":
        return ("front" if plan.get("side") else "align",plan["object"])
    if plan["skill"] == "move" and plan["delta_cm"][:2] == [0,0]:
        return ("move",plan["delta_cm"][2])
    return (plan["skill"],)


def trials():
    for line in SOURCE.read_text().splitlines():
        event = json.loads(line)
        if event["kind"] in ("initial_feedback", "execution"):
            origin = np.deg2rad(event["measured_deg"])
        if event["kind"] == "message" and event["role"] == "你":
            question = event["message"]
        if event["kind"] == "scene_input":
            yield question,event["scene"],origin.copy()


def simulate(session, q, scene, question, plan, embedding, branch):
    link = session.link
    now = time.monotonic()
    with patch("time.monotonic", side_effect=lambda: now):
        scene["timestamp_monotonic"] = now
        session.scene = scene
        link.update(q, JOINTCTRL, now)
        link.snapshot()
        report = session.propose_plan(plan,embedding,branch,q.copy(),now,0.,question,scene)
        session.apply(0.)
        for i in range(25000):
            now += .004
            scene["timestamp_monotonic"] = now
            if link.demo_reset is not None:
                q[:] = link.demo_reset
                link.demo_reset = None
            link.update(q, JOINTCTRL, now)
            if link.goal is not None:
                q += .15*(link.reference-q)
            if i % 6 == 0:
                result = session.poll(0.)
                if result:
                    if "中止" in result:
                        raise ValueError(result)
                    return dict(result=result, report=report, metrics=session.last_metrics,
                                final_deg=np.rad2deg(q).tolist())
        session.hold()
        raise ValueError("simulation timeout")


def main():
    policy = TaskPolicy()
    rgb = cv2.imread(str(IMAGE))[:,:,::-1].copy()
    model = build(lab_layout=ROOT/"lab_layout.json")
    session = SkillSession(Link(model.actuator_ctrlrange.copy(),demo=True),model,controller="auto")
    q = np.array([0.,1.45,-1.1,-.35,0.,0.,-.4])
    cases = list(trials())
    assert len(cases) == len(EXPECTED)
    rows = []
    for (question, scene, origin), expected in zip(cases,EXPECTED):
        row = dict(question=question,expected=expected,passed=False)
        try:
            policy.observe_instances(rgb,scene)
            context = dict(mode="mujoco_simulated_feedback", scene_estimate=scene,
                           tcp_base_m=session.kin.pose(q)[0].round(4).tolist(),
                           robot_feedback=True, execution=session.last_result, group="A2.0",
                           controller="auto",calibrated_camera=False,image_source="OpenMV")
            answer, features, branch = policy.ask_task(rgb, question, context)
            plan = answer["plan"]
            row.update(answer=answer,source=policy.last_source_plan,policy_input=policy.last_policy_input)
            if expected_signature(plan) != expected:
                raise ValueError("intent mismatch")
            row["intent_ok"] = True
            isolated = SkillSession(Link(model.actuator_ctrlrange.copy(),demo=True),model,controller="auto")
            try:
                row["from_logged_pose"] = simulate(isolated,origin,scene,question,plan,features,branch)
            except ValueError as exc:
                row["from_logged_pose"] = {"error": str(exc)}
            row.update(simulate(session,q,scene,question,plan,features,branch))
            row["passed"] = True
        except (ValueError,TypeError,KeyError) as exc:
            row.update(error=str(exc),raw=getattr(policy,"last_raw",None))
        print(len(rows)+1,question,row["passed"],row.get("error",""),row.get("raw",""),flush=True)
        rows.append(row)
        (LOGS/"session-162622-replay.json").write_text(json.dumps(dict(
            source=SOURCE.name, replacement_rgb="board-test-v2/observed.png", frozen_scene_per_request=True,
            real=False,results=rows),ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    with model_slot():
        main()
