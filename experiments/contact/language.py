"""Offline supervised skill router for this tabletop task vocabulary."""
import argparse
import csv
from contextlib import ExitStack

import cv2
import mujoco as mj
import sys

import numpy as np
import torch
from torch import nn

from run import Camera, PUSH, episode, initialize, make_model

# Training phrases. Test phrases are separate; colours identify the two fixtures.
TRAIN = {
    "pick": ["抓起红块放入目标区", "把方块拿起来再放下", "拾取红色方块", "夹起移动的方块并放好",
             "将静止的红块抓起放到蓝圈", "拿起方块放进蓝色区域", "抓住方块送入放置区"],
    "push": ["把T块推到黄色轮廓", "推动绿色T形块", "推一下T形物体", "将绿块推入目标区",
             "推动桌面上的T字块", "把绿色物体推到标记上"],
    "auto": ["把眼前物体移到目标区", "完成桌面上的搬运任务", "将当前物体移入标记区域"],
    "reject": ["停止操作", "不要移动", "取消任务", "保持原位"],
}
TEST = {
    "pick": ["请抓起方块，再放到蓝圈里", "把运动中的红块夹起并放好", "请将传送中的红色积木拾起送到圆圈"],
    "push": ["请把这个T形块推入黄框", "把绿块推动到轮廓里面"],
    "auto": ["请将眼前物体移入目标区"],
    "reject": ["请停止操作"],
}



def expected(intent, visible):
    if visible == "both":
        return intent if intent in ("pick","push") else "reject"
    if intent == visible or intent == "auto" and visible != "empty":
        return visible
    return "reject"


def training_phrases():
    train = {label:list(phrases) for label,phrases in TRAIN.items()}
    for action in ("抓起", "拾取", "夹起", "拿起"):
        for obj in ("红色积木","运动中的方块","静止的红块","桌上的方块"):
            for dest in ("再放进蓝圈","送到目标区","并放到标记处"):
                train["pick"].append(action+obj+dest)
    for action in ("推动","推一下","推"):
        for obj in ("绿色物体","T形积木","桌上的T块"):
            for dest in ("进入黄框","到目标区","对齐轮廓"):
                train["push"].append(action+obj+dest)
    return train


class Router:
    def __init__(self):
        torch.manual_seed(14)
        torch.set_num_threads(1)
        train = training_phrases()
        phrases = [s for group in train.values() for s in group]
        self.vocab = sorted(set.union(*(self.tokens(s) for s in phrases)))
        self.labels = list(train)
        x = torch.tensor(np.asarray([self.features(s) for s in phrases]))
        y = torch.tensor([i for i,group in enumerate(train.values()) for _ in group])
        self.net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.Tanh(), nn.Linear(48, len(train)))
        opt = torch.optim.Adam(self.net.parameters(), lr=.02)
        for _ in range(240):
            opt.zero_grad()
            nn.functional.cross_entropy(self.net(x), y).backward()
            opt.step()

    @staticmethod
    def tokens(phrase):
        return set(phrase) | {phrase[i:i+2] for i in range(len(phrase)-1)}

    def features(self, phrase):
        tokens = self.tokens(phrase)
        return np.asarray([word in tokens for word in self.vocab],dtype=np.float32)

    def select(self, phrase, rgb):
        r, g, b = rgb.astype(float).transpose(2,0,1)
        marks = [((r>60)&(r>2*g)&(r>2*b)).sum()>10,
                 ((g>60)&(g>2*r)&(g>2*b)).sum()>10]
        feature = self.features(phrase)
        if not any(marks) or not np.any(feature):
            return "reject"
        visible = "both" if all(marks) else ("pick" if marks[0] else "push")
        with torch.no_grad():
            intent = self.labels[self.net(torch.tensor(feature)).argmax().item()]
            return expected(intent, visible)


def execute_skill(model,task,policy,seed,camera,video=None,telemetry=None):
    if policy not in ("hybrid_mpc","neural_mpc","annealed_mppi","rotation_mpc"):
        return episode(model,task,policy,seed,camera=camera,video=video,telemetry=telemetry)[0]
    from push_planner import HERE, network, trial
    net=network()
    net.load_state_dict(torch.load(HERE/"stroke_unitree.pt",weights_only=True))
    data,goal=initialize(model,PUSH,seed)
    if telemetry is not None:
        origin=data.body("cube").xpos[:2].copy()
        telemetry["other_peak_xy_m"]=0.
    def record(d):
        if video:
            viewer,writer=video
            viewer.update_scene(d,camera="observer")
            writer.write(cv2.cvtColor(viewer.render(),cv2.COLOR_RGB2BGR))
        if telemetry is not None:
            shift=np.linalg.norm(d.body("cube").xpos[:2]-origin)
            telemetry["other_peak_xy_m"]=max(telemetry["other_peak_xy_m"],shift)
    log,dist,touched=trial(model,net,camera,policy,seed,False,frame=record,fallback=True,initial=(data,goal))
    return int(log[-1][1]>=.8 and dist>.02 and touched)


def select_skill(router, phrase, image, camera, data, second_view):
    skill = router.select(phrase, image)
    if skill == "reject" and second_view:
        camera.renderer.update_scene(data, camera="front_observer")
        skill = router.select(phrase, camera.renderer.render())
    return skill


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--second-view",action="store_true",help="retry rejected skills on the front camera")
    parser.add_argument("--instruction", help="执行一条中文指令；省略则评估留出指令")
    parser.add_argument("--scene", choices=["moving_pick","static_pick",PUSH,"mixed"], default="moving_pick")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--video", help="record the commanded episode as an MP4")
    parser.add_argument("--paired",action="store_true",help="run both commands from identical mixed scenes")
    parser.add_argument("--seeds",type=int,default=10,help="number of paired scenes")
    parser.add_argument("--pick-policy", choices=["carrier_fusion","feedback","cube_tracker","watch_then_track","dual_feedback","dual_tracker"],
                        default="carrier_fusion")
    parser.add_argument("--gripper", choices=["parallel","unitree"], default="parallel")
    parser.add_argument("--router",choices=["baseline","learned"],default="baseline")
    parser.add_argument("--push-policy",choices=["mppi","hybrid_mpc","neural_mpc","annealed_mppi","rotation_mpc"],default="mppi")
    args = parser.parse_args()
    if args.push_policy!="mppi" and args.gripper!="unitree":
        parser.error("the stroke predictor was trained on the unitree gripper")
    if args.video and not args.instruction:
        parser.error("--video requires --instruction")
    if args.router == "learned":
        from learned_router import load_router
        router = load_router()
    else:
        router = Router()
    out = csv.writer(sys.stdout)
    if args.paired:
        model = make_model(PUSH,mixed=True,gripper=args.gripper)
        camera = Camera(model)
        out.writerow(["seed","instruction","expected","selected","task_success","other_peak_xy_m"])
        try:
            for seed in range(args.seed,args.seed+args.seeds):
                data,_ = initialize(model,PUSH,seed)
                camera.renderer.update_scene(data,camera="observer")
                image = camera.renderer.render()
                for label,phrase in [("pick","把红块抓起放入蓝圈"),("push","把T块推入黄色轮廓")]:
                    skill = select_skill(router,phrase,image,camera,data,args.second_view)
                    metric = {}
                    success = 0
                    if skill in ("pick","push"):
                        task = PUSH if skill=="push" else "static_pick"
                        policy = args.push_policy if skill=="push" else args.pick_policy
                        result = execute_skill(model,task,policy,seed,camera,telemetry=metric)
                        success = int(skill==label and result)
                    out.writerow([seed,phrase,label,skill,success,metric.get("other_peak_xy_m")])
        finally:
            camera.renderer.close()
        return
    out.writerow(["scene","instruction","expected_skill","selected_skill","physical_success"])
    for task in ([args.scene] if args.instruction else ["static_pick","moving_pick",PUSH,"mixed"]):
        m = make_model(task,mixed=task=="mixed",gripper=args.gripper)
        if args.pick_policy!="carrier_fusion" and task!=PUSH:
            m.site("carrier_dot").rgba[3] = 0
        d, _ = initialize(m, task, args.seed)
        camera = Camera(m)
        try:
            camera.renderer.update_scene(d, camera="observer")
            rgb = camera.renderer.render()
            visible = "both" if task=="mixed" else ("push" if task == PUSH else "pick")
            phrases = [("",args.instruction)] if args.instruction else [
                (expected(intent,visible),p) for intent,group in TEST.items() for p in group]
            for label, phrase in phrases:
                skill = select_skill(router,phrase,rgb,camera,d,args.second_view)
                success = None
                if args.instruction and skill != "reject":
                    if visible != "both" and skill != visible:
                        raise RuntimeError("Selected skill has no object in this scene")
                    policy = args.pick_policy if skill == "pick" else args.push_policy
                    with ExitStack() as stack:
                        video = None
                        if args.video:
                            viewer = stack.enter_context(mj.Renderer(m,height=400,width=600))
                            writer = cv2.VideoWriter(args.video,cv2.VideoWriter_fourcc(*"mp4v"),
                                                     25 if policy in ("hybrid_mpc","neural_mpc","annealed_mppi","rotation_mpc") else 20,(600,400))
                            if not writer.isOpened():
                                raise RuntimeError("Cannot open video output")
                            stack.callback(writer.release)
                            video = (viewer,writer)
                        execution_task = (PUSH if skill=="push" else "static_pick") if task=="mixed" else task
                        success = execute_skill(m,execution_task,policy,args.seed,camera,video=video)
                out.writerow([task,phrase,label,skill,success])
        finally:
            camera.renderer.close()


if __name__ == "__main__":
    main()
