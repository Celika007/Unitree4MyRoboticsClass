"""Exercise varied VLM tasks and the actual low-level controller on simulated feedback.

This evaluation never connects to the real Z1 or sends robot UDP packets.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from link import Link
from scene import build
from skill_runtime import SkillSession
from task_policy import TaskPolicy
from chat_control import local_command


CASES = [
    ("你好，先聊聊你能看见什么。", None),
    ("请把末端升高一厘米。", {"skill":"move","delta_cm":[0,0,1]}),
    ("接着沿机器人X轴正方向平移半厘米。", {"skill":"move","delta_cm":[.5,0,0]}),
    ("先降低五毫米，接着沿基座X轴负方向移动五毫米。", {"skill":"path","steps_cm":[[0,0,-.5],[-.5,0,0]]}),
    ("不用动，描述一下镜头中的物体。", None),
    ("我只是在问：如果往下移两厘米会怎样？不要执行。", None),
    ("张开夹爪。", {"skill":"gripper","action":"open"}),
    ("把夹爪合上。", {"skill":"gripper","action":"close"}),
    ("让末端悬停在那个绿色杯子上方八厘米。", "hover"),
    ("把绿色杯子拿起来放到桌子右边。", "pick"),
    ("保持现在的姿势，先停下。", "hold"),
]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).with_name("hierarchy-check.json"))
    args=p.parse_args()
    rgb=cv2.cvtColor(cv2.imread(str(args.image)),cv2.COLOR_BGR2RGB)
    model=build()
    link=Link(model.actuator_ctrlrange.copy(),demo=True,demo_initial=[0,1.45,-1.1,-.35,0,0,-.4])
    session=SkillSession(link,model)
    policy=TaskPolicy()
    link.start()
    time.sleep(.05)
    results=[]
    try:
        for question,expected in CASES:
            q,_=link.snapshot()
            started=time.monotonic()
            row={"question":question,"expected":expected}
            try:
                if local_command(question) == "/hold":
                    session.hold()
                    row.update(language_passed=True, controller_passed=True, execution="hold_without_model")
                    results.append(row)
                    print(json.dumps(row,ensure_ascii=False),flush=True)
                    continue
                # No skill is active during this evaluation's model calls. The desktop uses a separate process.
                link.hold()
                # Keep the watchdog heartbeat alive while the synchronous evaluator runs inference.
                import threading
                keep=threading.Event()
                def heartbeat():
                    while not keep.wait(.03):
                        link.snapshot()
                worker=threading.Thread(target=heartbeat,daemon=True);worker.start()
                try:
                    answer,z,branch=policy.ask_task(rgb,question,{"execution":session.last_result,
                        "tcp_base_m":session.kin.pose(q)[0].tolist(),"calibrated_camera":False})
                finally:
                    keep.set();worker.join()
                plan=answer["plan"]
                row.update(answer=answer,source_plan=policy.last_source_plan,
                           plan_seconds=round(time.monotonic()-started,3))
                row["language_passed"]=(plan==expected if not isinstance(expected,str) else
                                        plan is not None and plan["skill"]==expected)
                # An absent/uncalibrated object may be rejected by either VLM or execution adapter.
                if expected in ("hover", "pick") and plan is None and any(
                        word in answer["reply"] for word in ("标定", "校准", "看不到", "未看到", "没有看到", "无法", "不支持")):
                    row["language_passed"]=True
                if plan is None:
                    row["execution"]="no_action"
                else:
                    q,_=link.snapshot()
                    try:
                        report=session.propose_plan(plan,z,branch,q,time.monotonic(),0.,question)
                        row["preflight"]=report
                        if report.get("held"):
                            row["execution"]="hold"
                        else:
                            session.apply(0.)
                            while session.active is not None:
                                link.snapshot()
                                result=session.poll(0.)
                                if result:
                                    row["execution"]=result
                                time.sleep(.01)
                    except ValueError as exc:
                        row["execution"]="blocked: "+str(exc)
                row["controller_passed"]=(row["execution"] in ("no_action","hold") or
                     "确认技能完成" in row["execution"] or
                     isinstance(expected,str) and expected in ("hover","pick") and "标定" in row["execution"])
            except Exception as exc:
                row.update(error=str(exc),language_passed=False,controller_passed=False)
            results.append(row)
            print(json.dumps(row,ensure_ascii=False),flush=True)
            args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    finally:
        session.hold();link.done.set();link.join()
    args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    if not all(x["language_passed"] and x["controller_passed"] for x in results):
        raise SystemExit(1)


if __name__=="__main__":
    main()
