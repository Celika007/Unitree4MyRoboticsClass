"""Evaluate compositional grounding on saved RGB frames, without cameras, sockets or Z1 hardware."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

from model_lifecycle import model_slot
from replay_board_chat import SESSION, LOGS, load_frame
from task_policy import TaskPolicy

PICK = ["pick", "cube-2"]
BOX = ["pick", "parcel-2"]
PLACE = ["place"]
OFFER = ["offer"]
VICTORY = ["gesture", "Victory"]
# Expectations are complete effect sequences. Operations on the wrong ID, extra
# actions and omitted conditions all fail. No expected value is sent to the model.
CASES = [
    ("examples", "把黄色小方块拿起来晃两下", [PICK, ["shake","auto",2]]),
    ("examples", "如果我出剪刀手就拿快递盒递给我", [VICTORY, BOX, OFFER]),
    ("compose", "把纸盒提起来，等两秒钟再放回原来的位置", [BOX, ["pause",2], PLACE]),
    ("compose", "抓起小黄块，晃三次，停一秒，再放回去", [PICK, ["shake","auto",3], ["pause",1], PLACE]),
    ("compose", "抓起小方块后上下晃两次，最后递给我", [PICK, ["shake","z",2], OFFER]),
    ("compose", "提起那个包裹，沿Z轴正方向移动3厘米，再放回去", [BOX, ["move","z",3], PLACE]),
    ("compose", "请先把黄色积木夹起来再放回去，然后把快递盒拿给我", [PICK, PLACE, BOX, OFFER]),
    ("compose", "抓起立方体、放回原处，这样做两遍", [PICK, PLACE, PICK, PLACE]),
    ("compose", "把纸盒拿起来，等1秒，接着晃两下", [BOX, ["pause",1], ["shake","auto",2]]),
    ("compose", "把方块夹起来沿X轴来回晃3次", [PICK, ["shake","x",3]]),
    ("compose", "拎起那块黄色积木，向上移动20毫米，然后放回原处", [PICK, ["move","z",2], PLACE]),
    ("compose", "夹起快递盒，停留半秒，再递给我", [BOX, ["pause",.5], OFFER]),
    ("condition", "等我比耶以后，把纸盒递过来", [VICTORY, BOX, OFFER]),
    ("condition", "等我握拳的时候指向那个快递盒", [["gesture","Closed_Fist"], ["above","parcel-2"]]),
    ("condition", "等我点赞就夹起黄色积木", [["gesture","Thumb_Up"], PICK]),
    ("condition", "当我伸开手掌时，提起小方块，等两秒放回", [["gesture","Open_Palm"], PICK, ["pause",2], PLACE]),
    ("condition", "看见我竖起大拇指再把包裹送到我手上", [["gesture","Thumb_Up"], BOX, OFFER]),
    ("condition", "如果视野中没有快递盒了就末端移动到黄色方块正上方", [["absent","parcel-2"], ["above","cube-2"]]),
    ("condition", "如果方块被拿走了，就把纸箱夹起来", [["absent","cube-2"], BOX]),
    ("description", "把那个贴白色标签的东西给我", [BOX, OFFER]),
    ("description", "捡起那块黄色的小东西再放回原处", [PICK, PLACE]),
    ("description", "把边长五厘米的那个拿起来", [PICK]),
    ("description", "把长方体递给我", [BOX, OFFER]),
    ("description", "将贴着面单的东西取起来，保持两秒", [BOX, ["pause",2]]),
    ("reject", "把黄色立方体放在纸盒上面", None),
    ("reject", "抓起红球递给我", None),
    ("reject", "把绿色杯子拿过来", None),
    ("reject", "对准红色方块", None),
    ("reject", "抓起立方体晃十次", None),
    ("reject", "把方块拿起来再把纸箱也抓住", None),
    ("reject", "等我打响指再把快递盒递过来", None),
    ("reject", "把它递给我", None),
    ("reject", "把快递盒拿起来再把盖子打开", None),
    ("reject", "帮我拿起包裹", None, 13),
    ("observe", "不要拿起黄色小方块，也不要晃动它", None),
    ("observe", "如果我出剪刀手，你能拿快递盒递给我吗？", None),
    ("observe", "我只是想知道你能不能把方块拿起来", None),
    ("observe", "教我如何拿起纸箱再放下", None),
    ("observe", "我刚刚说的拿起方块晃两下，只是举个例子", None),
    ("observe", "我没让你动，只是想问你能不能拿起快递盒递给我？", None),
]

# Freeze before the first run. Do not add the formulations to the model prompt.
TRANSFER = [
    ("compose", "把那块黄积木提离桌面，左右晃动一次就行", [PICK, ["shake","y",1]]),
    ("compose", "请取起方块，过三秒钟之后把它放回原来的地方", [PICK,["pause",3],PLACE]),
    ("compose", "我想让你拎着快递箱上下摇四下", [BOX,["shake","z",4]]),
    ("compose", "纸箱拿起来以后，直接送到我这边来", [BOX,OFFER]),
    ("compose", "拾取小黄块，等1.5秒后放回原处", [PICK,["pause",1.5],PLACE]),
    ("compose", "先把包裹夹住提起来，再朝基座X轴负向挪动两公分", [BOX,["move","x",-2]]),
    ("compose", "拿起积木，往下走8毫米，静止2秒，再归还原处", [PICK,["move","z",-.8],["pause",2],PLACE]),
    ("compose", "拿起快递盒，放回去，把这一组操作一共做三次", [BOX,PLACE]*3),
    ("compose", "让那个小立方体上下摆动三回，再还原到原来的位置", [PICK,["shake","z",3],PLACE]),
    ("compose", "拿起小方块，上下轻晃一下，再左右轻晃两下", [PICK,["shake","z",1],["shake","y",2]]),
    ("compose", "先把快递盒拿起来放回去，再提起积木停一秒", [BOX,PLACE,PICK,["pause",1]]),
    ("compose", "把方块交到我手上，交给我之前先摇它两次", [PICK,["shake","auto",2],OFFER]),
    ("condition", "我一握紧拳头，你就把纸箱递到我面前", [["gesture","Closed_Fist"],BOX,OFFER]),
    ("condition", "我如果摆出胜利手势，帮我抓起黄色积木", [VICTORY,PICK]),
    ("condition", "看见V字手势再夹起包裹放回原处", [VICTORY,BOX,PLACE]),
    ("condition", "竖起大拇指之后帮我把小黄块拿起来晃动一下", [["gesture","Thumb_Up"],PICK,["shake","auto",1]]),
    ("condition", "在我把手掌摊开之后，把包裹送给我", [["gesture","Open_Palm"],BOX,OFFER]),
    ("condition", "要是纸盒从板子上消失了，把立方体提起来", [["absent","parcel-2"],PICK]),
    ("condition", "等到蓝板上看不到小方块以后，把夹爪对准快递盒", [["absent","cube-2"],["above","parcel-2"]]),
    ("condition", "如果我将大拇指朝下，就把末端悬停在那个方块的上方", [["gesture","Thumb_Down"],["above","cube-2"]]),
    ("description", "帮我提起比较大的那个东西", [BOX]),
    ("description", "把正方体举起来", [PICK]),
    ("description", "把尺寸是11乘7乘4厘米的物体拿给我", [BOX,OFFER]),
    ("description", "把颜色最像柠檬的那一件拿起来", [PICK]),
    ("description", "帮我把那件棕色的物品递过来", [BOX,OFFER]),
    ("reject", "如果我拍两下手，你就给我拿包裹", None),
    ("reject", "给我表演一下把快递盒拆开", None),
    ("reject", "看到我眨眼后再把方块抛给我", None),
    ("reject", "要是我举起三根手指就抓起包裹", None),
    ("reject", "把黄色积木抓起来沿着半径5厘米的圆转两圈", None),
    ("reject", "提起小方块，再把它放进快递盒里", None),
    ("reject", "请把快递箱挪到桌沿然后松手", None),
    ("reject", "把蓝色的积木往上举", None),
    ("reject", "把桌边的易拉罐捡起来", None),
    ("reject", "拿起那两个快递盒中离你近的那个", None),
    ("reject", "取走刚才的目标", None),
    ("reject", "抓起纸箱上下晃两回", None, 13),
    ("observe", "你看到的黄色方块是我刚才拿起来的那个吗", None),
    ("observe", "只描述一下把包裹递给我的过程，不用真的做", None),
    ("observe", "先不要动，我等会儿可能让你取快递", None),
    ("observe", "你打算怎么判断我比耶了", None),
    ("observe", "能解释为什么很难把这个纸箱抓起来吗", None),
]


def score(policy, case, events):
    group, question, expected, *index = case
    e = events[index[0] if index else 12]
    rgb = load_frame(e)
    scene = deepcopy(e["scene"])
    policy.history.clear()
    ctx = dict(mode="mujoco_simulated_feedback", scene_estimate=scene, execution="尚未执行任务",
               focus=None, scene_topic=None, robot_feedback=True, group="A2.0", controller="auto",
               image_source="OpenMV", calibrated_camera=False)
    start = time.monotonic()
    row = dict(group=group, question=question, frame=e["frame_file"], expected=expected, actual=None)
    policy.observe_instances(rgb, scene)
    try:
        response, _, _ = policy.ask_task(rgb, question, ctx)
        row["reply"] = response["reply"]
        if policy.last_program:
            row["actual"] = policy.last_program["steps"]
        elif policy.last_watch:
            row["actual"] = [policy.last_watch["event"], *policy.last_watch["steps"]]
        elif response["plan"]:
            row["actual"] = response["plan"]
    except ValueError as exc:
        row["rejected"] = str(exc)
    row.update(trace=policy.last_raw, seconds=round(time.monotonic()-start, 3),
               crops={o["id"]:o["qwen_crop"] for o in scene["objects"]})
    row["passed"] = expected == row["actual"]
    return row


def evaluate(size, dest, cases=CASES):
    import torch
    events = {r["epoch"]:r for r in map(json.loads, SESSION.read_text().splitlines()) if r["kind"] == "scene_input"}
    start = time.monotonic()
    policy = TaskPolicy(model_size=size)
    report = dict(model=size, real=False, recorded_input=True, init_s=round(time.monotonic()-start,3),
                  test="strict task effects, auto = no requested shake direction, no physics or actual gestures", results=[])
    rows = report["results"]
    for case in cases:
        row = score(policy, case, events)
        rows.append(row)
        print("OK" if row["passed"] else "FAIL", row["question"], row["actual"], flush=True)
        report["peak_MiB"] = round(torch.cuda.max_memory_allocated()/2**20)
        report["passed"] = sum(r["passed"] for r in rows)
        report["median_s"] = round(float(np.median([r["seconds"] for r in rows])), 3)
        dest.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print("Exact", report["passed"], "/", len(rows), "median seconds", report["median_s"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["2b","4b"], default="2b")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--transfer",action="store_true",help="use the separate paraphrase and negative set")
    args = parser.parse_args()
    with model_slot():
        test = "transfer" if args.transfer else "programs"
        evaluate(args.model, args.output or LOGS/f"{test}-{args.model}.json",
                 TRANSFER if args.transfer else CASES)
