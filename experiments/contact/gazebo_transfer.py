"""Replay a MuJoCo-planned Z1 joint sequence in Gazebo Classic's ODE engine."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import torch

from push_planner import HERE, LIMIT, PARK, choose, move, network, stroke_points
from run import Arm, PUSH, URDF, coverage, initialize, make_model, pose2


def robot_description(tmp, binary):
    package = URDF.parent.parent
    xacro = tmp / "robot.xacro"
    xacro.write_text((package / "xacro/robot.xacro").read_text().replace("$(find z1_description)", str(package)))
    text = subprocess.check_output(["xacro", xacro, "UnitreeGripper:=true"], text=True)
    assets = tmp / "z1_description"
    assets.symlink_to(package, target_is_directory=True)
    robot = ET.fromstring(text.replace("package://z1_description", assets.as_uri()))
    for tag in robot.findall("gazebo"):
        if tag.find("plugin") is not None:
            robot.remove(tag)
    robot.find("joint[@name='base_static_joint']/origin").set("xyz", "0 0 .30")
    path = tmp / "robot.urdf"
    ET.ElementTree(robot).write(path)
    return ET.fromstring(subprocess.check_output([binary, "--convert", path])).find("model")


def world_file(tmp, robot, start):
    world = ET.fromstring("""<sdf version="1.6"><world name="z1_transfer">
      <physics type="ode" name="ode"><max_step_size>0.002</max_step_size></physics>
      <model name="table"><static>true</static><link name="surface"><collision name="box">
      <pose>.43 0 .285 0 0 0</pose><geometry><box><size>.410 .500 .030</size></box></geometry>
      </collision></link></model>
      <model name="tee"><pose/><link name="body"><inertial><pose>.0056 0 0 0 0 0</pose>
      <mass>.075</mass><inertia><ixx>.0000171</ixx><iyy>.0000297</iyy><izz>.0000436</izz></inertia>
      </inertial></link></model></world></sdf>""")
    tee = world.find(".//model[@name='tee']")
    tee.find("pose").text = f"{start[0]} {start[1]} .309 0 0 {start[2]}"
    for name, x, size in [("bar", .021, ".018 .066 .016"), ("stem", -.012, ".048 .018 .016")]:
        collision = ET.SubElement(tee.find("link"), "collision", name=name)
        ET.SubElement(collision, "pose").text = f"{x} 0 0 0 0 0"
        ET.SubElement(ET.SubElement(ET.SubElement(collision, "geometry"), "box"), "size").text = size
    world.find("world").append(robot)
    path = tmp / "replay.world"
    ET.ElementTree(world).write(path)
    return path


def replay(model, net, robot, seed, binary, tmp):
    d, goal = initialize(model, PUSH, seed)
    start = pose2(d)
    refs = [d.qpos[:7].copy()]
    servo = Arm(model, d)
    rng = np.random.default_rng(seed + 25000)
    d.ctrl[6] = 0
    def record(point):
        bias = d.qfrc_bias[:6].copy()
        move(model, d, servo, point)
        refs.append(np.r_[d.ctrl[:6]+bias/210, d.ctrl[6]])
    for _ in range(60):
        record(PARK)
    for _ in range(LIMIT):
        pose = pose2(d)
        if coverage(pose, goal) >= .88:
            break
        action = choose(model, d, net, pose, goal, "hybrid_mpc", rng)
        if action is None:
            break
        for point in stroke_points(pose, action):
            record(point)
    ref_path = tmp / "refs.txt"
    np.savetxt(ref_path, refs)
    out = subprocess.check_output([binary, world_file(tmp, robot, start), ref_path], text=True, timeout=50)
    line = next(line for line in out.splitlines() if line.startswith("TEE "))
    x,y,z,roll,pitch,yaw = map(float,line.split()[1:])
    flat = abs(z-.308)<.003 and np.cos(roll)*np.cos(pitch)>.98
    return [seed, len(refs)-1, coverage(pose2(d),goal), x,y,z,yaw,
            coverage([x,y,yaw],goal) if flat else 0, np.linalg.norm(start[:2]-[x,y])]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--n", type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(1)
    model = make_model(PUSH, gripper="unitree")
    net = network()
    net.load_state_dict(torch.load(HERE/"stroke_unitree.pt",weights_only=True))
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        os.environ.update(GAZEBO_MASTER_URI="http://127.0.0.1:11598", GAZEBO_MODEL_DATABASE_URI="")
        robot = robot_description(tmp, a.binary.resolve())
        w = csv.writer(sys.stdout)
        w.writerow(["seed","commands","mujoco_coverage","gazebo_x","gazebo_y","gazebo_z","gazebo_yaw","gazebo_coverage","gazebo_travel_m"])
        for seed in range(100,100+a.n):
            w.writerow(replay(model,net,robot,seed,a.binary.resolve(),tmp))
