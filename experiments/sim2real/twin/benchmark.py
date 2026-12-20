"""Offline Z1 evaluation. No hardware, ROS topics or arm drivers."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
from time import perf_counter

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from . import evaluate
from .evaluate import save, stats
from .experiment import Trial
from .geometry import transform
from .kinematics import ContactPolicy, Infeasible
from .language import Decision, local_model
from .registration import Registry, Request, catalog
from .simulator import LOGS, TABLE, Simulation, desk


class SlidingTarget(Simulation):
    """An exogenous 36 mm table motion for a non-contact tracking test only."""
    def step(self,q):
        super().step(q)
        obj = self.objects[0]
        center = np.array(obj["center_m"])
        u = np.clip((self.data.time-.15)/1.3,0.,1.)
        center[1] += .036*(3*u*u-2*u*u*u)
        self.set_fixture(obj["id"],transform(center,Rotation.from_euler("z",obj["yaw_deg"],degrees=True)))


def collision_witness(sim, samples, ids):
    """Would the unobstructed hover come into contact with this obstacle?"""
    policy = ContactPolicy(sim.model,ids)
    test = mj.MjData(sim.model)
    for idx,pose in enumerate(samples):
        test.qpos[:] = pose
        mj.mj_forward(sim.model,test)
        try:
            policy.check(test)
        except Infeasible as exc:
            return dict(knot=idx,pair=str(exc))
    return None


def run_one(name, decision, *, model=None, objects=None, obstacles=(), moving=False, tactile=True,
            blackout=None, samples=None, record=True, width=640, title=None):
    if moving and decision.task!="above":
        raise ValueError("移动测试只验证非接触悬停")
    cls = SlidingTarget if moving else Simulation
    start = perf_counter()
    with cls(objects,obstacles=obstacles,width=width,height=width*3//4) as sim:
        inventory = catalog(sim.objects)
        reg = Registry(sim.camera,inventory,support_z=TABLE,model=model)
        rgb = sim.image()
        reg.register(rgb,0.,resting=True)
        if reg.failures:
            return dict(name=name,fixture=sim.objects,status="registration",failures=reg.failures,
                        physical_success=False)
        trial = Trial(sim,reg,tactile=tactile,obstacles=obstacles,blackout=blackout)
        req = Request(decision,reg.keys,title or ("预置语义目标 · "+name))
        status = trial.run(req)
        if blackout and status in ("low_visibility","pose_timeout","ask","lost"):
            trial.observe_after_stop(2.2,resting=decision.task=="above")
        path = LOGS/"control"/name
        r = trial.save(path) if record else trial.report()
        r.update(name=name,offline=True,fixture=sim.objects,moving_fixture=moving,width=width,
                 model=None if model is None else model.size,elapsed_s=round(perf_counter()-start,3))
        if model is not None:
            r.update(calls=model.calls)
        if samples is not None:
            r["unmodified_path_contact"] = collision_witness(sim,samples,inventory)
        if record:
            save(path.with_suffix(".json"),r)
        for k in ("states","request","calls","completed"):
            r.pop(k,None)
        return r


HOVER = Decision("above","I1")
HOLD = Decision("hold","I1")
CASES = [
    ("hover",HOVER,{}),
    ("moving",HOVER,dict(moving=True)),
    ("short",HOVER,dict(blackout=(.5,.8))),
    ("long",HOVER,dict(blackout=(.5,1.5))),
    ("detour",HOVER,dict(obstacles=[([.55,-.235,.21],[.028,.028,.06])])),
    ("narrow",HOVER,dict(obstacles=[([.50,-.16,.22],[.028,.028,.05])])),
    ("blocked",HOVER,dict(obstacles=[([.373,-.139,.067],[.028,.03,.022])])),
    ("vision_only",HOLD,dict(tactile=False)),
    ("hold",HOLD,{}),
    ("shake",Decision("hold","I1",cycles=2),{}),
    ("x",Decision("hold","I1",cycles=1,axis="x"),{}),
    ("z",Decision("hold","I1",cycles=1,axis="z"),{}),
    ("restore",Decision("restore","I1"),{}),
    ("restore_box",Decision("restore","I2"),{}),
    ("present",Decision("present","I2"),{}),
    ("occluded_held",HOLD,dict(blackout=(5.,6.6))),
]


def controls():
    rows = []
    nominal = None
    for name,d,kwargs in CASES:
        r = run_one(name,d,samples=nominal if "obstacles" in kwargs else None,**kwargs)
        if name=="hover" and r["status"]=="completed":
            with np.load(LOGS/"control/hover.npz") as trace:
                nominal = trace["qpos"]
        rows.append(r)
        save(LOGS/"control.json",rows)
        print(name,r["status"],r.get("physical_success"),r.get("unmodified_path_contact"),
              r.get("stop"),flush=True)


def routing_demo(render=False):
    """Compare language-selectable controllers and parameter presets offline."""
    cases = [
        ("mpc_default", HOVER, {}, "慢而精地对准黄色方块上方 · MPC"),
        ("mpc_h16_hz20", Decision("above","I1",controller="mpc",params={"horizon":16}), {},
         "MPC 预测窗口 16 步 · 对准黄色方块上方"),
        ("mpc_auto_hz30", Decision("above","I1",controller="mpc",params={"control_hz":30}), {},
         "MPC 控制频率 30 Hz · 对准黄色方块上方"),
        ("mppi_default", Decision("above","I1",controller="mppi"), {},
         "快而不精地对准黄色方块上方 · MPPI"),
        ("mppi_h16_hz30_s128", Decision("above","I1",controller="mppi",
                                        params={"horizon":16,"control_hz":30,"samples":128}), {},
         "MPPI 16 步 × 128 采样 / 30 Hz"),
        ("moving_mpc", HOVER, dict(moving=True), "动态追踪移动黄色方块 · MPC"),
        ("moving_mppi", Decision("above","I1",controller="mppi"), dict(moving=True),
         "快而不精地动态追踪移动黄色方块 · MPPI"),
        ("mpc_hold", HOLD, {}, "把黄色小方块拿起来 · 静态抓取 MPC"),
        ("mppi_hold", Decision("hold","I1",controller="mppi"), {},
         "把黄色小方块拿起来 · MPPI"),
        ("mpc_shake", Decision("hold","I1",cycles=2), {},
         "把黄色小方块拿起来晃两下 · MPC"),
        ("mpc_restore", Decision("restore","I1"), {},
         "把黄色小方块拿起来再放回原处 · MPC"),
    ]
    rows = []
    for name, decision, options, title in cases:
        start = perf_counter()
        result = run_one("routing_"+name, decision, record=render, title=title, **options)
        result.update(name=name, wall_s=round(perf_counter()-start,3))
        rows.append(result)
        print(name, result["status"], result.get("physical_success"),
              result.get("controller"), result.get("controller_config"),
              result.get("steps"), result.get("wall_s"), flush=True)
        if render and result.get("status") == "completed":
            from .playback import render as render_video
            path = LOGS/"control"/("routing_"+name)
            render_video(path)
            print("视频", path.with_suffix(".mp4"), flush=True)
        save(LOGS/"routing.json", rows)
    return rows


def robustness(seed=20261218, count=12, width=640):
    """Perturb the two initial poses jointly. Preserve failures in the denominator."""
    if count<1:
        raise ValueError("需要至少一个场景")
    output = LOGS/(f"robustness-{width}.json" if seed==20261218 else f"robustness-{width}-{seed}.json")
    rng = np.random.default_rng(seed)
    rows = []
    for idx in range(count):
        items = desk()
        for obj in items:
            xyz = np.array(obj["center_m"])
            xyz += rng.uniform([-.028,-.016,0],[.028,.012,0])
            obj.update(center_m=xyz.tolist(),yaw_deg=obj["yaw_deg"]+rng.uniform(-14,14))
        for task in (Decision("hold","I1",cycles=2),Decision("present","I2")):
            key = f"{idx:02d}_{task.instance_id}"
            r = run_one(key,task,objects=items,width=width,record=False)
            rows.append(r)
            results = {}
            for ident in ("I1","I2"):
                subset = [s for s in rows if s["name"].endswith(ident)]
                results[ident] = dict(trials=len(subset),status=Counter(s["status"] for s in subset),
                    successful=sum(s.get("physical_success",False) for s in subset),
                    peak_mm=stats([s["peak_rise_mm"] for s in subset if "peak_rise_mm" in s]))
            save(output,dict(seed=seed,requested=count,
                 resolution=[width,width*3//4],results=results,rows=rows))
            print(key,r["status"],r["physical_success"],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite",choices=("perception","control","routing","robustness","language","validation",
                                    "phrasing","reidentify","examples"))
    p.add_argument("--model",choices=("2b","4b"),default="4b")
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--seed",type=int,default=20261218)
    p.add_argument("--width",type=int,default=640,choices=(640,1280))
    p.add_argument("--render",action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.suite=="perception":
        return evaluate.main()
    if args.suite=="control":
        return controls()
    if args.suite=="routing":
        return routing_demo(render=args.render)
    if args.suite=="robustness":
        return robustness(count=args.count,width=args.width,seed=args.seed)
    with local_model(args.model) as model:
        if args.suite=="language":
            from .check_language import check
            for transfer in (False,True):
                model.calls.clear()
                check(model,transfer=transfer)
        elif args.suite in ("validation","phrasing"):
            from .validation import run
            if args.suite=="phrasing":
                from .field import DEFAULT
                run(model,source=DEFAULT.parent/"livepreview",fresh=True)
            else:
                run(model)
        elif args.suite=="reidentify":
            r = run_one("reregister-"+args.model,HOVER,model=model,blackout=(.5,1.5))
            print(r.get("stop"),flush=True)
        elif args.suite=="examples":
            from .cli import execute, parse_args, playback
            from .check_language import CASES
            for index,example in [(0,"cube"),(1,"parcel")]:
                path = LOGS/(example+"-"+args.model)
                opts = parse_args(["--question",CASES[index][0],"--gesture-sample","--output",str(path)])
                opts.render = args.render
                path,r = execute(opts,model,opts.question,interactive=False)
                if r["status"]!="completed" or not r.get("physical_success"):
                    raise SystemExit(f"未通过 {example}")
                playback(opts,path)


if __name__=="__main__":
    main()
