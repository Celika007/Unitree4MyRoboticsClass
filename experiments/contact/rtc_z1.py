"""Fixed-delay RTC adaptation on Z1 with a local conditional flow action head."""
import argparse
import csv
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
import torch
from torch import nn

from run import Arm, Camera, CubeTracker, initialize, make_model

HERE=Path(__file__).resolve().parent
H,S=16,8
DT=.02
SCALE=.05


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(H*2+5+1,128),nn.SiLU(),nn.Linear(128,128),
                               nn.SiLU(),nn.Linear(128,H*2))

    def forward(self,x,condition,t):
        inp=torch.cat([x.flatten(1),condition,t.reshape(-1,1)],dim=1)
        return self.net(inp).reshape(-1,H,2)


def train():
    torch.manual_seed(19)
    model=Flow()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    offsets=torch.arange(1,H+1)[None,:,None]*DT
    # Analytic task-space tracking demonstrations. The arm is evaluated in MuJoCo.
    for _ in range(2200):
        batch=128
        rel=torch.rand(batch,2)*2-1
        velocity=torch.rand(batch,2)*2-1
        follow=torch.randint(2,(batch,1)).float()
        cond=torch.cat([rel,velocity,follow],1)
        demo=(rel[:,None]+velocity[:,None]*offsets*.08/SCALE)*follow[:,:,None]
        noise=torch.randn_like(demo)
        t=torch.rand(batch,1,1)
        loss=nn.functional.mse_loss(model((1-t)*noise+t*demo,cond,t),demo-noise)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.save(model.state_dict(),HERE/"z1_tracking_flow.pt")


def sample(model,cond,origin,generator,overlap,delay):
    x=torch.randn((1,H,2),generator=generator)
    cond=torch.tensor(cond,dtype=torch.float32)[None]
    mask=np.zeros(H)
    mask[:delay]=1
    for i in range(delay,H-S):
        c=(H-S-i)/(H-S-delay+1)
        mask[i]=c*np.expm1(c)/np.expm1(1)
    if overlap is not None:
        y=torch.zeros_like(x)
        y[0,:len(overlap)]=torch.tensor((overlap-origin)/SCALE)
    for k in range(6):
        t=k/6
        x=x.detach().requires_grad_(overlap is not None)
        v=model(x,cond,torch.tensor([t]))
        if overlap is not None:
            clean=x+(1-t)*v
            residual=(y-clean).detach()*torch.tensor(mask,dtype=x.dtype)[None,:,None]
            gradient=torch.autograd.grad(clean,x,grad_outputs=residual)[0]
            r2=(1-t)**2/(t*t+(1-t)**2)
            v=v+min(5.,(1-t)/(max(t,1e-8)*r2))*gradient
        x=x+v.detach()/6
    return origin+x.detach().numpy()[0]*SCALE


def trial(m,camera,model,method,delay,seed):
    data,_=initialize(m,"moving_pick",seed)
    arm=Arm(m,data)
    def advance(xy,belt):
        arm.command(np.r_[xy,.419])
        data.ctrl[6:]=[-.8,belt]
        for _ in range(10):
            data.qfrc_applied[:6]=data.qfrc_bias[:6]
            mj.mj_step(m,data);mj.mj_forward(m,data)
    for _ in range(70):
        advance([.40,-.10],0.)
    tracker=CubeTracker()
    peaks=np.ones(2)
    xy=np.array([.40,-.10])
    speed=np.zeros(2)
    generator=torch.Generator().manual_seed(seed)
    rng=np.random.default_rng(seed)
    reversal=rng.uniform(1.05,1.55)
    belt=rng.uniform(.032,.065)
    active=pending=None
    start=pending_start=0
    due=-1
    command=data.site("tcp").xpos[:2].copy()
    errors,acc,history=[],[],[]
    count=0
    for tick in range(155):
        obs=[camera.observe_cube(data,.335,c) for c in ("observer","front_observer")]
        pixels=np.array([x[1] for x in obs]);peaks=np.maximum(peaks,pixels)
        j=np.argmax(np.where([v[0] is not None for v in obs],pixels/peaks,-1))
        estimate=tracker.update(tick*DT,obs[j][0],pixels[j]/peaks[j])
        if estimate is not None:
            xy,speed=estimate
        if method=="servo":
            command=xy
        elif method=="interleaved":
            # Share the follow intent across ticks, refresh motion cues for each
            # integration step. Execute the previous tick's one-step prediction.
            phase=tick%6
            if phase==0:
                origin=data.site("tcp").xpos[:2].copy()
                latent=torch.randn((1,H,2),generator=generator)
                count+=1
            condition=np.r_[np.clip((xy-origin)/SCALE,-2,2),np.clip(speed/.08,-1.5,1.5),1.]
            with torch.inference_mode():
                v=model(latent,torch.tensor(condition,dtype=torch.float32)[None],torch.tensor([phase/6]))
                clean=latent+(1-phase/6)*v
                latent=latent+v/6
            if pending is not None:
                command=pending
            pending=origin+SCALE*clean[0,0].numpy()
        else:
            if pending is not None and tick==due:
                active,start=pending,pending_start
                pending=None
            if tick%S==0:
                origin=data.site("tcp").xpos[:2].copy()
                cond=np.r_[np.clip((xy-origin)/SCALE,-2,2),np.clip(speed/.08,-1.5,1.5),1.]
                overlap=None
                if method=="rtc" and active is not None:
                    overlap=active[tick-start:]
                chunk=sample(model,cond,origin,generator,overlap,delay)
                count+=1
                if tick==0:  # prefill initial chunk for all schedules
                    active,start=chunk,tick
                else:
                    pending,pending_start,due=chunk,tick,tick+delay
            if not (method=="sync" and pending is not None):
                command=active[min(H-1,tick-start)]
        advance(command,belt if tick*DT<reversal else -belt)
        if tick>=15:
            errors.append(np.linalg.norm(data.site("tcp").xpos[:2]-data.body("cube").xpos[:2]))
            acc.append(data.qacc[:6].copy())
            history.append(command.copy())
    assert np.isfinite(data.qpos).all() and not data.warning.number.any()
    return [1000*np.sqrt(np.mean(np.square(errors))), np.sqrt(np.mean(np.square(acc))),
            1000*np.max(np.linalg.norm(np.diff(history,axis=0),axis=1)),count]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["train","evaluate"])
    p.add_argument("--delay",type=int,choices=[2,4,7],default=4)
    p.add_argument("--start",type=int,default=650)
    p.add_argument("--n",type=int,default=10)
    p.add_argument("--method",choices=["servo","sync","async","rtc","interleaved"])
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.command=="train":
        train()
    else:
        model=Flow()
        model.load_state_dict(torch.load(HERE/"z1_tracking_flow.pt",weights_only=True))
        m=make_model("moving_pick",gripper="unitree")
        cam=Camera(m)
        w=csv.writer(sys.stdout)
        w.writerow(["seed","delay_ms","method","tracking_rmse_mm","joint_acc_rms","max_command_jump_mm","inferences"])
        try:
            for seed in range(args.start,args.start+args.n):
                for method in ([args.method] if args.method else ("servo","sync","async","rtc","interleaved")):
                    w.writerow([seed,args.delay*20,method,*trial(m,cam,model,method,args.delay,seed)])
        finally:
            cam.renderer.close()
