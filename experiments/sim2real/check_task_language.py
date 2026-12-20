"""Run local Qwen regressions against a saved image; never connects to the robot."""
import argparse
import json
from pathlib import Path
import time

import cv2

from task_policy import TaskPolicy

CASES = [
    ("夹爪张开25度", {"skill":"gripper","delta_opening_deg":25}),
    ("夹爪张开到25度", {"skill":"gripper","opening_deg":25}),
    ("夹爪再张开15度", {"skill":"gripper","delta_opening_deg":15}),
    ("夹爪合拢10度", {"skill":"gripper","delta_opening_deg":-10}),
    ("夹爪合拢", {"skill":"gripper","action":"close"}),
    ("末端沿z轴上移5cm", {"skill":"move","delta_cm":[0,0,5]}),
    ("先沿基座Z轴正方向移动5厘米，再沿Z轴负方向移动5厘米。",
     {"skill":"path","steps_cm":[[0,0,5],[0,0,-5]]}),
    ("不要把夹爪张开25度，描述一下图像", None),
    ("你看见什么？", None),
    ("夹爪恢复原位", None),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "logs/language-regression-20261216.json")
    args = p.parse_args()
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise SystemExit("无法读取图片")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    policy = TaskPolicy()
    rows = []
    for question, expected in CASES:
        row = {"question":question, "expected":expected}
        started = time.monotonic()
        try:
            answer, embedding, branch = policy.ask_task(rgb, question, {
                "execution":"尚未执行任务", "robot_feedback":True,
                "tcp_base_m":[.167,-.01,.212], "gripper_opening_deg":30.,
                "calibrated_camera":False})
            row.update(answer=answer, source_plan=policy.last_source_plan,
                       passed=answer["plan"] == expected,
                       embedding=None if embedding is None else embedding.tolist())
        except Exception as exc:
            row.update(error=str(exc), raw=getattr(policy,"last_raw",None), passed=False)
        row["seconds"] = round(time.monotonic()-started, 3)
        rows.append(row)
        print(json.dumps({k:v for k,v in row.items() if k != "embedding"}, ensure_ascii=False), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"motor_commands_sent":False, "image":str(args.image), "cases":rows},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
