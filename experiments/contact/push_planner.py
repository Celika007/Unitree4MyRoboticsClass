"""Learn a Z1 contact-stroke model and compare planners on the same six-axis arm."""
import argparse
from copy import copy
import csv
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
import torch
from torch import nn

from run import Arm, Camera, PUSH, coverage, initialize, make_model, pose2, rectangles

HERE = Path(__file__).resolve().parent
PARK = np.array([.36, -.13, .425])
HEIGHT = .316
DT = .02
LIMIT = 6


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def move(m, d, servo, point, orientation=None):
    servo.command(point, orientation=orientation)
    d.qfrc_applied[:6] = d.qfrc_bias[:6]
    mj.mj_step(m, d, nstep=10)
    mj.mj_forward(m, d)


def park(m, d):
    servo = Arm(m, d)
    d.ctrl[6:] = 0.
    for _ in range(60):
        move(m, d, servo, PARK)


def stroke_points(pose, action):
    angle, offset, travel = action
    axis = np.array([np.cos(angle), np.sin(angle)])
    side = np.array([-axis[1], axis[0]])
    points = np.vstack(rectangles(pose)) - pose[:2]
    start = pose[:2]+axis*(np.min(points@axis)-.033)+side*offset
    finish = start+axis*travel
    for i in range(100):
        if i<18:
            xyz = [*start,.410]
        elif i<35:
            xyz = [*start,HEIGHT]
        elif i<71:
            xy = start+(finish-start)*min(1., (i-35)/30)
            xyz = [*xy,HEIGHT]
        elif i<82:
            xyz = [*finish,.425]
        else:
            xyz = PARK
        yield xyz


def stroke(m, d, pose, action, frame=None, observe_contact=None):
    servo = Arm(m,d)
    for i,xyz in enumerate(stroke_points(pose,action)):
        move(m,d,servo,xyz)
        if observe_contact is not None:
            observe_contact(d)
        if frame and i%2==0:
            frame(d)
    return pose2(d)


def features(pose, actions):
    n = len(actions)
    theta, offset, travel = actions.T
    pose = np.broadcast_to(pose,(n,3))
    return np.column_stack(((pose[:,0]-.42)*15,pose[:,1]*15,
                            np.cos(theta),np.sin(theta),np.cos(theta-pose[:,2]),
                            np.sin(theta-pose[:,2]),offset/.04,(travel-.055)/.045))


def effect(before, after, angle):
    dx,dy = after[:2]-before[:2]
    return [25*(dx*np.cos(angle)+dy*np.sin(angle)),25*(-dx*np.sin(angle)+dy*np.cos(angle)),
            wrap(after[2]-before[2])]


def predicted_poses(network, pose, actions):
    with torch.inference_mode():
        delta = network(torch.as_tensor(features(pose,actions),dtype=torch.float32)).numpy()
    c,s = np.cos(actions[:,0]),np.sin(actions[:,0])
    return pose+np.column_stack((c*delta[:,0]-s*delta[:,1],s*delta[:,0]+c*delta[:,1],
                                  25*delta[:,2]))/25


def network():
    return nn.Sequential(nn.Linear(8,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,3))


def random_actions(rng,n):
    return rng.uniform([-np.pi,-.043,.022],[np.pi,.043,.109],(n,3))


def collect(gripper, num, seed, dest):
    m = make_model(PUSH,gripper=gripper)
    rng = np.random.default_rng(seed)
    x,y = [],[]
    for i in range(num):
        d,_ = initialize(m,PUSH,seed+i)
        q = d.joint("tee_free").qpos
        q[:2] = rng.uniform([.365,-.055],[.505,.055])
        yaw = rng.uniform(-1.8,1.8)
        q[3:] = [np.cos(yaw/2),0,0,np.sin(yaw/2)]
        mj.mj_forward(m,d)
        park(m,d)
        pose = pose2(d)
        action = random_actions(rng,1)[0]
        after = stroke(m,d,pose,action)
        x.append(features(pose,action[None])[0])
        y.append(effect(pose,after,action[0]))
    np.savez_compressed(dest,x=x,y=y)


def train(gripper, paths):
    torch.manual_seed(731)
    rng = np.random.default_rng(731)
    sets = [np.load(p) for p in paths]
    x,y = [torch.from_numpy(np.concatenate([d[key] for d in sets])).float() for key in ('x','y')]
    order = rng.permutation(len(x))
    hold,fit = order[:len(order)//8],order[len(order)//8:]
    net = network()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    for _ in range(1600):
        ids=rng.choice(fit,64)
        loss=nn.functional.smooth_l1_loss(net(x[ids]),y[ids],beta=.13)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.save(net.state_dict(),HERE/f"stroke_{gripper}.pt")
    with torch.no_grad():
        err = (net(x[hold])-y[hold]).numpy()
        print("holdout",len(err),"translation_rmse_mm",40*np.sqrt(np.mean(np.sum(err[:,:2]**2,axis=1))),
              "yaw_rmse_deg",np.rad2deg(np.sqrt(np.mean(err[:,2]**2))))


def score(poses,goal):
    return np.linalg.norm(poses[...,:2]-goal[:2],axis=-1)*35 + .55*np.abs(wrap(poses[...,2]-goal[2]))


def proposals(net,pose,goal,rng):
    # Cross-entropy method over direction, contact offset and stroke length.
    actions = random_actions(rng,768)
    for _ in range(3):
        cost=score(predicted_poses(net,pose,actions),goal)
        elite=actions[np.argsort(cost)[:48]]
        pool=elite[rng.integers(48,size=512)] + rng.normal(0,[.22,.004,.007],(512,3))
        pool[:,0]=wrap(pool[:,0])
        pool[:,1:]=np.clip(pool[:,1:],[-.043,.022],[.043,.109])
        actions=np.vstack((elite,pool,random_actions(rng,208)))
    order=np.argsort(score(predicted_poses(net,pose,actions),goal))
    diverse=[]
    for a in actions[order]:
        if all(abs(wrap(a[0]-b[0]))>.21 or abs(a[1]-b[1])>.005 or abs(a[2]-b[2])>.008 for b in diverse):
            diverse.append(a)
            if len(diverse)==8:
                break
    return np.array(diverse)


def estimated_state(m,d,pose):
    sim=copy(d)
    sim.joint("tee_free").qpos[:]=[*pose[:2],.308,np.cos(pose[2]/2),0,0,np.sin(pose[2]/2)]
    sim.joint("tee_free").qvel[:]=0
    sim.qacc_warmstart[:]=0
    mj.mj_forward(m,sim)
    return sim


def annealed_action(net, pose, goal, rng, anneal):
    # Three future Z1 contact strokes. Multiple modes prevent averaging opposing
    # pushes. Each method uses 4 x 64 samples, four refinements and the same net.
    modes, samples, horizon = 4,64,3
    base=random_actions(rng,modes*horizon).reshape(modes,horizon,3)
    base[:,0,0]=np.arctan2(goal[1]-pose[1],goal[0]-pose[0])+np.arange(modes)*np.pi/2
    best_loss=float("inf")
    best=None
    for iteration in range(4):
        scale=.67**iteration if anneal else 1.
        temporal=np.array([.75,1.,1.25]) if anneal else np.ones(horizon)
        noise=rng.normal(size=(modes,samples,horizon,3))*[1.05,.018,.030]
        sequences=base[:,None]+noise*scale*temporal[None,None,:,None]
        sequences[:,:,:,0]=wrap(sequences[:,:,:,0])
        sequences[:,:,:,1:]=np.clip(sequences[:,:,:,1:],[-.043,.022],[.043,.109])
        forecast=np.broadcast_to(pose,(modes*samples,3))
        cost=np.zeros(modes*samples)
        for k in range(horizon):
            forecast=predicted_poses(net,forecast,sequences[:,:,k].reshape(-1,3))
            cost+=score(forecast,goal)*(.2 if k<horizon-1 else 1.)
        cost=cost.reshape(modes,samples)
        m,j=np.unravel_index(cost.argmin(),cost.shape)
        if cost[m,j]<best_loss:
            best_loss=cost[m,j]
            best=sequences[m,j,0].copy()
        weights=np.exp(-(cost-cost.min(axis=1,keepdims=True))/.10)
        weights/=weights.sum(axis=1,keepdims=True)
        w=weights[:,:,None]
        base[:,:,0]=np.arctan2((w*np.sin(sequences[:,:,:,0])).sum(1),
                               (w*np.cos(sequences[:,:,:,0])).sum(1))
        base[:,:,1:]=(w[:,:,:,None]*sequences[:,:,:,1:]).sum(1)
    return best


def choose(m,d,net,pose,goal,method,rng):
    if method in ("rotation_mpc", "rotation_16", "hybrid_40"):
        # Reserve lateral room to rotate the T before centroid alignment.
        base = estimated_state(m, d, pose)
        learned = proposals(net, pose, goal, rng)
        count = 16 if method == "rotation_16" else 24
        candidates = np.vstack((learned, random_actions(rng, count - len(learned))))
        def objective(action):
            endpoint = stroke(m, copy(base), pose, action)
            yaw_error = abs(wrap(endpoint[2] - goal[2]))
            xy_error = np.linalg.norm(endpoint[:2] - goal[:2])
            if method == "hybrid_40":
                return score(endpoint, goal) + .8 * (1 - coverage(endpoint, goal))
            return 18 * xy_error + 1.8 * yaw_error + .45 * (1 - coverage(endpoint, goal))
        losses = np.array([objective(a) for a in candidates])
        if method == "rotation_16":
            return candidates[np.argmin(losses)]
        elite = candidates[np.argsort(losses)[:4]]
        local = np.repeat(elite, 4, axis=0) + rng.normal(0, [.17, .003, .006], (16, 3))
        local[:, 1:] = np.clip(local[:, 1:], [-.043, .016], [.043, .109])
        pool = np.vstack((candidates, local))
        return pool[np.argmin(np.r_[losses, [objective(a) for a in local]])]
    if method in ('chunk_mppi','annealed_mppi'):
        return annealed_action(net,pose,goal,rng,method=='annealed_mppi')
    if method=='random_mpc':
        actions=random_actions(rng,16)
    else:
        actions=proposals(net,pose,goal,rng)
        if method=='neural_mpc':
            return actions[0]
        actions=np.vstack((actions,random_actions(rng,16-len(actions))))
    base=estimated_state(m,d,pose)
    predictions=np.array([stroke(m,copy(base),pose,a) for a in actions])
    loss=score(predictions,goal)+.8*np.array([1-coverage(p,goal) for p in predictions])
    if np.min(loss) >= score(pose,goal)+.8*(1-coverage(pose,goal)) and coverage(pose,goal)>=.84:
        return None
    return actions[np.argmin(loss)]


def trial(m, net, camera, method, seed, hard, frame=None, fallback=False, initial=None, silhouette=False, command_goal=None):
    d, goal=initialize(m,PUSH,seed) if initial is None else initial
    if hard:
        sign=1 if seed%2 else -1
        goal=goal+[0,sign*.03,sign*.65]
        d.mocap_pos[0,:2]=goal[:2]
        d.mocap_quat[0]=[np.cos(goal[2]/2),0,0,np.sin(goal[2]/2)]
    park(m,d)
    vision = None
    planner_goal = goal if command_goal is None else command_goal
    if silhouette:
        from tee_vision import SilhouettePose
        vision=SilhouettePose(camera)
        planner_goal=vision.observe(d,"goal")
    rng=np.random.default_rng(seed+25000)
    log=[]
    initial=pose2(d)
    tee_geoms = {m.geom(name).id for name in ("bar", "stem")}
    jaws = {i for i in range(m.ngeom) if m.geom(i).name.startswith(
        ("fixed_jaw_", "moving_jaw_")) or m.geom(i).name in ("left_pad", "right_pad")}
    touched = False

    def observe_contact(data):
        nonlocal touched
        if not touched:
            touched = any((c.geom1 in jaws and c.geom2 in tee_geoms) or
                          (c.geom2 in jaws and c.geom1 in tee_geoms) for c in data.contact)

    for step in range(LIMIT+1):
        true=pose2(d)
        obs=vision.observe(d,"object") if vision else (camera.observe_tee(d) if camera else true.copy())
        if obs is None and fallback and not vision:
            obs=camera.observe_tee(d,"front_observer")
        overlap=coverage(true,goal) if abs(d.body("tee").xpos[2]-.308)<.003 and d.body("tee").xmat[8]>.98 else 0.
        vals=[step,overlap,1000*np.linalg.norm(true[:2]-goal[:2]),np.rad2deg(abs(wrap(true[2]-goal[2]))),
              None if obs is None else 1000*np.linalg.norm(obs[:2]-true[:2]),
              None if obs is None else np.rad2deg(abs(wrap(obs[2]-true[2]))),0.]
        log.append(vals)
        if obs is None or planner_goal is None or coverage(obs,planner_goal)>=.88 or step==LIMIT:
            break
        tic=perf_counter()
        action=choose(m,d,net,obs,planner_goal,method,rng)
        vals[-1]=perf_counter()-tic
        if action is None:
            break
        stroke(m,d,obs,action,frame,observe_contact)
    assert np.isfinite(d.qpos).all() and not d.warning.number.any()
    return log, np.linalg.norm(pose2(d)[:2]-initial[:2]), touched


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["collect","train","evaluate"])
    p.add_argument("--gripper",choices=["parallel","unitree"],default="unitree")
    p.add_argument("--start",type=int,default=600)
    p.add_argument("--n",type=int,default=10)
    p.add_argument("--data",nargs="+")
    p.add_argument("--method",choices=["random_mpc","neural_mpc","hybrid_mpc","chunk_mppi","annealed_mppi","rotation_mpc","rotation_16","hybrid_40"],default="hybrid_mpc")
    p.add_argument("--rgb",action="store_true")
    p.add_argument("--hard",action="store_true")
    p.add_argument("--fallback",action="store_true",help="use front view if first view loses either marker")
    p.add_argument("--silhouette",action="store_true")
    args=p.parse_args()
    if args.silhouette and not args.rgb:
        p.error("--silhouette requires --rgb")
    torch.set_num_threads(1)
    if args.command=="collect":
        collect(args.gripper,args.n,args.start,args.data[0]); return
    if args.command=="train":
        train(args.gripper,args.data); return
    net=network()
    if args.method!="random_mpc":
        net.load_state_dict(torch.load(HERE/f"stroke_{args.gripper}.pt",weights_only=True))
    m=make_model(PUSH,gripper=args.gripper)
    if args.silhouette:
        for name in ("tail_dot","front_dot"):
            m.site(name).rgba[3]=0
    camera=Camera(m) if args.rgb else None
    import sys
    w=csv.writer(sys.stdout)
    w.writerow(["gripper","sensor","hard","method","seed","stroke","coverage","xy_mm","yaw_deg","sensor_mm","sensor_deg","plan_s","final","success","contact"])
    try:
        for seed in range(args.start,args.start+args.n):
            log,dist,touched=trial(m,net,camera,args.method,seed,args.hard,fallback=args.fallback,silhouette=args.silhouette)
            for i,row in enumerate(log):
                final=i==len(log)-1
                w.writerow([args.gripper,"rgb" if camera else "state",int(args.hard),args.method,seed,*row,
                            int(final),int(final and row[1]>=.8 and dist>.02 and touched),int(touched) if final else ""])
    finally:
        if camera:
            camera.renderer.close()


if __name__=="__main__":
    main()
