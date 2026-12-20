"""Run the learned/physics hybrid stroke planner on seven ROS simulation joints."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import mujoco as mj
import numpy as np
import rclpy
import torch
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from scipy.spatial.transform import Rotation

from push_planner import HERE, LIMIT, PARK, choose, network, stroke_points
from run import Arm, PUSH, coverage, initialize, make_model


def trial(seed):
    m=make_model(PUSH,gripper="unitree")
    d,goal=initialize(m,PUSH,seed)
    arm=Arm(m,d)
    net=network()
    net.load_state_dict(torch.load(HERE/"stroke_unitree.pt",weights_only=True))
    rng=np.random.default_rng(seed+25000)
    names=[f"joint{i}" for i in range(1,7)]+["jointGripper"]
    rclpy.init()
    node=rclpy.create_node("z1_course_native_push")
    samples={}
    def joint(msg):
        if set(names).issubset(msg.name):
            ix=[msg.name.index(n) for n in names]
            samples["q"]=np.array(msg.position)[ix]
            samples["v"]=np.array(msg.velocity)[ix]
            samples["joint_time"]=time.monotonic()
    def odom(msg):
        if msg.child_frame_id=="tee":
            p=msg.pose.pose.position
            r=msg.pose.pose.orientation
            rot=Rotation.from_quat([r.x,r.y,r.z,r.w])
            samples["pose"]=np.r_[p.x,p.y,rot.as_euler("xyz")[2]]
            samples["table"]=abs(p.z-.308)<.003 and rot.as_matrix()[2,2]>.98
            samples["odom_time"]=time.monotonic()
    node.create_subscription(JointState,"/joint_states",joint,1)
    node.create_subscription(Odometry,"/z1_course_sim/tee",odom,1)
    pub=node.create_publisher(Float64MultiArray,"/position_controller/commands",1)
    end=time.monotonic()+20
    while "q" not in samples or "pose" not in samples or not pub.get_subscription_count():
        rclpy.spin_once(node,timeout_sec=.03)
        if time.monotonic()>end:
            raise TimeoutError("No matching Z1 simulation state or controller")
    sent=0
    def issue(xyz):
        nonlocal sent
        until=time.monotonic()+.02
        d.qpos[:7],d.qvel[:7]=samples["q"],samples["v"]
        mj.mj_forward(m,d)
        arm.command(np.asarray(xyz))
        cmd=np.clip(d.ctrl[:6]+d.qfrc_bias[:6]/210,*m.jnt_range[:6].T)
        d.ctrl[6]=0.
        pub.publish(Float64MultiArray(data=[*cmd,0.]))
        sent+=1
        while time.monotonic()<until:
            rclpy.spin_once(node,timeout_sec=.002)
    for _ in range(65):
        issue(PARK)
    start=samples["pose"].copy()
    log=[]
    for i in range(LIMIT+1):
        p=samples["pose"].copy()
        value=coverage(p,goal) if samples["table"] else 0.
        log.append(dict(stroke=i,coverage=value,pose=p.tolist()))
        if value>=.88 or i==LIMIT:
            break
        tick=time.monotonic()
        act=choose(m,d,net,p,goal,"hybrid_mpc",rng)
        log[-1]["plan_s"]=time.monotonic()-tick
        if act is None:
            break
        for xyz in stroke_points(p,act):
            issue(xyz)
    result=dict(seed=seed,commands=sent,goal=goal.tolist(),trajectory=log,
                success=bool(log[-1]["coverage"]>=.8 and np.linalg.norm(p[:2]-start[:2])>.02))
    node.destroy_node();rclpy.shutdown()
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=100)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    os.environ.update(ROS_LOCALHOST_ONLY="1",ROS_DOMAIN_ID="98")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["ROS_LOG_DIR"]=tmp
        with open(Path(tmp)/"bridge.log","w+") as f:
            bridge=subprocess.Popen([sys.executable,str(HERE/"ros_sim.py"),"--gripper","unitree","--seed",str(args.seed)],
                                    stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                args.output.write_text(json.dumps(trial(args.seed),indent=2)+"\n")
            except Exception:
                f.seek(0); print(f.read()[-4500:],file=sys.stderr)
                raise
            finally:
                if bridge.poll() is None:
                    os.killpg(bridge.pid,signal.SIGINT)
                    try:
                        bridge.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(bridge.pid,signal.SIGTERM)
                        bridge.wait(timeout=5)
