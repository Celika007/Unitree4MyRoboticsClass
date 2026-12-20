"""Execute separate Chinese pick and place commands in one continuous Z1 scene."""
import argparse
import csv
import sys

import mujoco as mj
import numpy as np

from run import Arm, Camera, CubeTracker, initialize, make_model, pick_goal

ZONES = {"左": np.array([.395,.112]), "右": np.array([.485,.07])}


class PickPlace:
    def __init__(self,model,camera,seed,moving):
        self.m = model
        self.d,_ = initialize(model,"moving_pick" if moving else "static_pick",seed)
        self.arm = Arm(model,self.d)
        self.camera = camera
        self.moving = moving
        self.held = False
        self.pickup = None
        self.origin = self.d.body("cube").xpos.copy()
        self.m.site("carrier_dot").rgba[3] = 0

    def step(self,target,gap,belt):
        self.arm.command(np.asarray(target))
        self.d.ctrl[6] = -.8 if gap else 0
        self.d.ctrl[-1] = belt
        for _ in range(10):
            self.d.qfrc_applied[:6] = self.d.qfrc_bias[:6]
            mj.mj_step(self.m,self.d)
            mj.mj_forward(self.m,self.d)

    def pick(self):
        tracker=CubeTracker()
        peaks=np.ones(2)
        xy=np.array([.4,-.1])
        speed=np.zeros(2)
        heights=[]
        contact_sides=set()
        block=self.m.geom("block").id
        for k in range(178):
            t=.02*k
            if t<=1.65:
                measured=[self.camera.observe_cube(self.d,.335,c) for c in ("observer","front_observer")]
                sizes=np.array([sample[1] for sample in measured])
                peaks=np.maximum(peaks,sizes)
                best=np.argmax(np.where([v[0] is not None for v in measured],sizes/peaks,-1))
                estimate=tracker.update(t,measured[best][0],sizes[best]/peaks[best])
                if estimate is not None:
                    xy,speed=estimate
                captured,stamp=xy.copy(),t
            elif t<2.30:
                xy=captured+speed*(t-stamp)
            xyz,gap=pick_goal(min(t,2.99),xy)
            self.step(xyz,gap,.035 if self.moving and t<2.25 else 0.)
            if t>=2.85:
                heights.append(self.d.body("cube").xpos[2]-self.origin[2])
                sides=set()
                for c in self.d.contact:
                    if block in (c.geom1,c.geom2):
                        name=self.m.geom(c.geom2 if c.geom1==block else c.geom1).name
                        for prefix in ("fixed_jaw","moving_jaw"):
                            if name.startswith(prefix):
                                sides.add(prefix)
                if len(sides)==2:
                    contact_sides=sides
        self.pickup=xy
        self.held=bool(min(heights)>=.045 and len(contact_sides)==2)
        return self.held,1000*min(heights)

    def place(self,zone):
        self.d.mocap_pos[0,:2]=zone
        stable=[]
        for k in range(150):
            t=k*.02
            if t<1.2:
                target=[*zone,.419]; gap=0
            elif t<1.9:
                target=[*zone,.327]; gap=0
            elif t<2.3:
                target=[*zone,.327]; gap=.032
            else:
                target=[*zone,.405]; gap=.032
            self.step(target,gap,0.)
            if t>=2.62:
                stable.append(self.d.body("cube").xpos.copy())
        stable=np.array(stable)
        err=np.linalg.norm(stable[:,:2]-zone,axis=1).max()
        self.held=False
        return bool(err<=.032 and np.all(abs(stable[:,2]-.315)<.003)),1000*err

    def execute(self,command):
        if any(s in command for s in ("不要","停止","取消")):
            return "reject",False,None
        if any(s in command for s in ("抓起","拿起","拾取","夹起")) and not self.held:
            return ("pick",*self.pick())
        if "放" in command and self.held:
            zones=[v for k,v in ZONES.items() if k in command]
            if len(zones)==1:
                return ("place",*self.place(zones[0]))
        return "reject",False,None


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--command",action="append")
    p.add_argument("--moving",action="store_true")
    p.add_argument("--seed",type=int,default=610)
    p.add_argument("--n",type=int,default=1)
    args=p.parse_args()
    model=make_model("moving_pick" if args.moving else "static_pick",gripper="unitree")
    cam=Camera(model)
    out=csv.writer(sys.stdout)
    out.writerow(["seed","moving","command","skill","success","height_or_error_mm","sim_time"])
    try:
        for seed in range(args.seed,args.seed+args.n):
            world=PickPlace(model,cam,seed,args.moving)
            commands=args.command or ["放到左边","抓起红色方块","放到"+("左" if seed%2 else "右")+"边"]
            for command in commands:
                out.writerow([seed,int(args.moving),command,*world.execute(command),world.d.time])
    finally:
        cam.renderer.close()
