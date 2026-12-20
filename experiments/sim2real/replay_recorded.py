"""Re-evaluate recorded language, exact OpenMV frames and measured poses offline."""
from pathlib import Path
import json
import cv2
import numpy as np

from replay_session import LOGS, ROOT, simulate
from scene import build
from link import Link
from skill_runtime import SkillSession
from task_policy import TaskPolicy
from model_lifecycle import model_slot

# Expectations are independent of Qwen and the planner.
CASES = {
    "183031": ["close","cube","open","home"],
    "183336": ["close","cube","cube","cube"],
    "183521": ["close","cube",-10,"cube","cube","where","cube","home","cube","parcel",
               "30deg","parcel",-6,4,"close","cube","60deg",-10,-2,-3,-2,"close","reject","reject"],
}


def matches(expected, plan, scene, focus):
    if expected == "reject":
        return plan is None and not focus
    if expected == "where":
        return not plan and focus and focus["id"].startswith("cube-")
    if not plan:
        return False
    if expected in ("cube","parcel"):
        return (plan["skill"] == "align" and plan["object"].startswith(expected+"-")
                and plan["cm"] == 8 and "side" not in plan and
                any(o["id"] == plan["object"] and o["semantic_match"] for o in scene["objects"]))
    if expected == "home":
        return plan == {"skill":"home"}
    if type(expected) is int:
        return plan == {"skill":"move","delta_cm":[0,0,expected]}
    if expected.endswith("deg"):
        return plan == {"skill":"gripper","opening_deg":int(expected[:-3])}
    return plan == {"skill":"gripper","action":expected}


def main(policy=None, output=LOGS):
    policy = policy or TaskPolicy()
    model = build(lab_layout=ROOT/"lab_layout.json")
    results = []
    for clock, labels in CASES.items():
        focus = None
        policy.history.clear()
        policy.crop_cache.clear()
        log = LOGS/f"chat-20261216-{clock}.jsonl"
        rows = [r for r in map(json.loads,log.open()) if r["kind"]=="scene_input"]
        assert len(rows) == len(labels)
        for event,expected in zip(rows,labels):
            question, scene = event["question"], event["scene"]
            rgb = cv2.cvtColor(cv2.imread(str(LOGS/event["frame_file"])),cv2.COLOR_BGR2RGB)
            q = np.deg2rad(event["measured_deg"])
            session = SkillSession(Link(model.actuator_ctrlrange.copy(),demo=True),model,controller="auto",
                                   model_size=policy.model_size)
            row = dict(frame=event["frame_file"],question=question,expected=expected,passed=False)
            previous, focus = focus, None
            try:
                policy.observe_instances(rgb,scene)
                context = dict(mode="mujoco_simulated_feedback",scene_estimate=scene,focus=previous,
                    execution="独立回放",tcp_base_m=session.kin.pose(q)[0].round(4).tolist(),
                    robot_feedback=True,calibrated_camera=False,group="A2.0",controller="auto",image_source="OpenMV")
                answer,features,branch = policy.ask_task(rgb,question,context)
                plan = answer["plan"]
                row.update(answer=answer,selection=policy.last_raw,policy_input=policy.last_policy_input)
                if policy.last_program or policy.last_watch or not matches(expected,plan,scene,policy.last_focus):
                    raise ValueError("intent mismatch")
                row["intent_ok"] = True
                if policy.last_focus:
                    scene["resolved_target"] = policy.last_focus["id"]
                if plan:
                    row.update(simulate(session,q,scene,question,plan,features,branch))
                focus = policy.last_focus
                row["passed"] = True
            except (ValueError,TypeError,KeyError) as exc:
                row.update(error=str(exc),selection=policy.last_raw)
            print(clock,event["epoch"],question,row["passed"],row.get("error",""),flush=True)
            results.append(row)
            (output/"replay-183521.json").write_text(json.dumps(
                dict(real=False,frozen_frame=True,results=results),ensure_ascii=False,indent=2)+"\n")
    if not all(row["passed"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    with model_slot():
        main()
