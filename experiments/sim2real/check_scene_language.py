"""Challenge unlogged phrasings and absent targets on the same saved camera frame."""
import json
from pathlib import Path

import cv2

from model_lifecycle import model_slot
from task_policy import TaskPolicy

LOGS = Path(__file__).parent/"logs"
CASES = [
    ("劳驾让手爪悬在包裹上空", "parcel-1"),
    ("能不能告诉我黄色积木的位置？", None),
    ("把末端送过去，就停在它的上面", "cube-1"),
    ("让末端去纸箱顶上等着", "parcel-1"),
    ("请让夹持器悬在那块黄色积木上面", "cube-1"),
    ("把机械臂恢复到初始姿态", "home"),
    ("指向桌上的水瓶", None),
    ("把机器人指向红色圆球", None),
    ("把机械臂指向旁边的杯子", None),
    ("看一下桌上的快递盒", None),
    ("你看到了什么", None),
    ("这儿有几个方块", None),
    ("这个黄色物块真好看", None),
    ("不要把机械臂移到箱子上面", None),
    ("把夹爪移到那里", None),
    ("让机械臂稍微往下挪一点", None),
    ("把黄色方块推到纸盒旁边", None),
    ("对准目标", None),
]


def main(policy=None, output=LOGS):
    policy = policy or TaskPolicy()
    event = next(r for r in map(json.loads,(LOGS/"chat-20261216-183521.jsonl").read_text().splitlines())
                 if r["kind"] == "scene_input")
    rgb = cv2.cvtColor(cv2.imread(str(LOGS/event["frame_file"])),cv2.COLOR_BGR2RGB)
    scene = event["scene"]
    policy.observe_instances(rgb,scene)
    rows = []
    focus = None
    for question, expected in CASES:
        row = dict(question=question,expected=expected)
        try:
            answer,_,_ = policy.ask_task(rgb,question,dict(mode="mujoco_simulated_feedback",
                scene_estimate=scene,execution="尚未执行",focus=focus,robot_feedback=True))
            plan = answer["plan"] or {}
            got = plan.get("object",plan.get("skill"))
            row.update(answer=answer,passed=(expected == got and not policy.last_program and not policy.last_watch))
            focus = policy.last_focus
        except ValueError as exc:
            focus = None
            row.update(error=str(exc),passed=False)
        row["selection"] = policy.last_raw
        print(question,row["passed"],row.get("answer",{}).get("plan"),row.get("error",""),flush=True)
        rows.append(row)
    (output/"challenge-183521.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    with model_slot():
        main()
