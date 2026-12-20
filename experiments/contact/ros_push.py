"""Run a Push-T trial via ROS 2 commands and observed simulated joint/tee states."""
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
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from ros_sim import NAMES
from run import Arm, PUSH, corrective_stroke, coverage, initialize, make_model, plan_push, push_goal, stroke_point


def trial(policy,seed,output):
    rclpy.init()
    node = rclpy.create_node("z1_course_sim_trial")
    m = make_model(PUSH)
    d, goal = initialize(m,PUSH,seed)
    servo = Arm(m,d)
    d.ctrl[6:8] = 0.
    samples = {}

    def on_joint(msg):
        if set(NAMES).issubset(msg.name):
            ix = [msg.name.index(n) for n in NAMES]
            samples["q"] = np.array(msg.position)[ix]
            samples["dq"] = np.array(msg.velocity)[ix]

    def on_tee(msg):
        if msg.child_frame_id != "tee":
            return
        p, r = msg.pose.pose.position, msg.pose.pose.orientation
        samples["tee"] = np.array([p.x,p.y,Rotation.from_quat([r.x,r.y,r.z,r.w]).as_euler("xyz")[2]])
        samples["z"] = p.z

    node.create_subscription(JointState,"/joint_states",on_joint,1)
    node.create_subscription(Odometry,"/z1_course_sim/tee",on_tee,1)
    pub = node.create_publisher(Float64MultiArray,"/position_controller/commands",1)
    deadline = time.monotonic()+20
    while len(samples)<4 or not pub.get_subscription_count():
        rclpy.spin_once(node,timeout_sec=.05)
        if time.monotonic()>deadline:
            raise TimeoutError("No live simulation state/command subscriber")
    initial = samples["tee"].copy()
    rng = np.random.default_rng(seed+10000) if policy=="mppi" else None
    action = np.zeros(2)
    tic = time.monotonic()
    last_send = next_plan = 0.
    sent = 0
    horizon = .20
    correction = 0
    stroke = None
    next_stroke = 5.
    end = 6.2
    while (t := time.monotonic()-tic) < end:
        rclpy.spin_once(node,timeout_sec=.003)
        if t-last_send<.018:
            continue
        d.qpos[:8], d.qvel[:8] = samples["q"],samples["dq"]
        mj.mj_forward(m,d)
        xyz = push_goal(t,initial,samples["tee"],goal,"open")
        if 1.8 <= t < 4.6:
            if t >= next_plan:
                anchor,action = plan_push(m,d,goal,samples["tee"],rng,action)
                plan_time, next_plan = t, t+horizon
            xyz = [*(anchor + action*min(horizon,t-plan_time+.12)), .316]
        elif t>=4.6:
            xyz = [*anchor,.39]
        if policy == "recontact_mpc" and t>=5.:
            if correction<4 and t >= next_stroke and (correction==0 or coverage(samples["tee"],goal)<.88):
                stroke = corrective_stroke(m,d,samples["tee"],goal) if coverage(samples["tee"],goal)<.92 else None
                stroke_start = time.monotonic()-tic
                next_stroke = stroke_start+2.
                end = next_stroke+.35
                correction += 1
                hold = d.site("tcp").xpos.copy()
                hold[2] = .393
            xyz = stroke_point(stroke,time.monotonic()-tic-stroke_start) if stroke else hold
        servo.command(np.asarray(xyz))
        reference = np.clip(d.ctrl[:6]+d.qfrc_bias[:6]/210., *m.jnt_range[:6].T)
        pub.publish(Float64MultiArray(data=[*reference,0.,0.]))
        last_send = t
        sent += 1

    final = samples["tee"]
    score = coverage(final,goal) if abs(samples["z"]-.308)<.003 else 0.
    result = json.dumps(dict(seed=seed,policy=policy,commands=sent,correction_stages=correction,initial_pose=initial.tolist(),
                          final_pose=final.tolist(),goal=goal.tolist(),coverage=score,
                          displacement_m=float(np.linalg.norm(final[:2]-initial[:2])),
                          success=bool(score>=.8)),indent=2)
    print(result)
    if output:
        output.write_text(result+"\n")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy",choices=["shooting_mpc","mppi","recontact_mpc"],default="shooting_mpc")
    parser.add_argument("--seed",type=int,default=100)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    os.environ["ROS_DOMAIN_ID"] = "97"
    with tempfile.TemporaryDirectory(prefix="z1_ros_log_") as tmp:
        os.environ["ROS_LOG_DIR"] = tmp
        with open(Path(tmp)/"bridge.log","w+") as log:
            bridge = subprocess.Popen([sys.executable, str(Path(__file__).with_name("ros_sim.py")),"--seed",str(args.seed)],
                                      stdout=log, stderr=subprocess.STDOUT,start_new_session=True)
            try:
                trial(args.policy,args.seed,args.output)
            except Exception:
                log.seek(0)
                print(log.read()[-4500:],file=sys.stderr)
                raise
            finally:
                if bridge.poll() is None:
                    os.killpg(bridge.pid,signal.SIGINT)
                    try:
                        bridge.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(bridge.pid,signal.SIGTERM)
                        bridge.wait(timeout=5)
