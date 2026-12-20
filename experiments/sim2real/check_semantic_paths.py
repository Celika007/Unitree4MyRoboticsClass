"""Replay the reported instructions on a saved OpenMV image with local Qwen, no devices."""
import json
from pathlib import Path
import time

import cv2

from check_task_language import CASES
from model_lifecycle import model_slot
from task_policy import TaskPolicy, skill_branch

LOGS = Path(__file__).parent/"logs"
TESTS = [
    ("恢复到0位", {"skill":"home"}),
    ("其他关节也恢复到0位", {"skill":"home"}),
    ("把夹爪对准物块", {"skill":"align","object":"cube-1"}),
    ("把夹爪对准纸盒", {"skill":"align","object":"parcel-1"}),
    ("不要回零", None),
    ("夹爪对准方块了吗", None),
]


def main(policy=None, output=LOGS):
    folder = LOGS/"board-test-v2"
    rgb = cv2.imread(str(folder/"observed.png"))[:, :, ::-1].copy()
    scene = json.loads((folder/"observed.json").read_text())
    policy = policy or TaskPolicy()
    policy.observe_instances(rgb, scene)
    context = dict(mode="mujoco_simulated_feedback", scene_estimate=scene, execution="尚未执行",
                   robot_feedback=True, calibrated_camera=False, tcp_base_m=[.17,0,.172])
    results = []
    for question, expected in TESTS+CASES:
        start = time.monotonic()
        row = dict(question=question, expected=expected, passed=False)
        try:
            answer, features, _ = policy.ask_task(rgb, question, context)
            actual = answer["plan"]
            row.update(answer=answer, source=policy.last_source_plan)
            if expected and expected["skill"] == "align":
                row["passed"] = (actual is not None and actual["skill"] == "align"
                                 and actual["object"] == expected["object"]
                                 and actual["cm"] == 8 and actual["path"] == ["approach","above"])
            else:
                row["passed"] = actual == expected
            if policy.last_program or policy.last_watch:
                row.update(passed=False, error="unexpected contact or event task")
            if features is not None:
                row.update(embedding=features.tolist(), branch=skill_branch(policy.weights, features))
        except (ValueError, TypeError) as exc:
            row.update(error=str(exc), raw=policy.last_raw)
        row["seconds"] = round(time.monotonic()-start, 3)
        results.append(row)
        print(question, row["passed"], row.get("source"), row.get("error",""), flush=True)
        (output/"semantic-path-replay.json").write_text(json.dumps(
            dict(image="board-test-v2/observed.png", scene=scene, results=results),
            ensure_ascii=False, indent=2)+"\n")
    if not all(r["passed"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    with model_slot():
        main()
