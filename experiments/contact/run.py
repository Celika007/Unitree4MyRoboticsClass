"""Z1 contact tasks with a simplified parallel jaw tool and physical free objects."""
import argparse
from collections import deque
from copy import copy
import csv
import math
from pathlib import Path
import sys
from time import perf_counter
import xml.etree.ElementTree as ET

from perception import Camera, CubeTracker
from unitree_tool import attach_gripper

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from z1_tracking import URDF

STEP = .002
PUSH = "push_t"
HOME = [0, 1.45, -1.1, -.35, 0, 0]
CUBE_GOAL = np.array([.395, .112])
SHAPES = [(-.012, .024, .009), (.021, .009, .033)]


def make_model(task, mixed=False, gripper="parallel"):
    arm = ET.parse(URDF).getroot()
    for link in arm.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    root = ET.fromstring(mj.MjSpec.from_string(ET.tostring(arm, encoding="unicode")).to_xml())
    root.find("compiler").set("discardvisual", "false")
    options = ET.SubElement(root, "option", timestep=str(STEP), integrator="implicitfast")
    if gripper == "unitree":
        options.set("cone","elliptic")
        options.set("impratio","10")
    world = root.find("worldbody")
    flange = world.find(".//body[@name='link06']")
    if gripper == "unitree":
        mount = ET.Element("body", name="z1_mount", pos="0 0 .30")
        for item in list(world):
            world.remove(item)
            mount.append(item)
        world.append(mount)
        attach_gripper(root, flange, URDF.parent.parent)
    else:
        flange.append(ET.parse(HERE / "tool.xml").getroot())
    for element in ET.parse(HERE / "scene.xml").getroot().find("worldbody"):
        name = element.get("name")
        if not mixed and ((task == PUSH and name in ("cube", "carrier")) or (task != PUSH and name == "tee")):
            continue
        if name == "target" and task != PUSH and not mixed:
            for geom in list(element):
                element.remove(geom)
            ET.SubElement(element, "geom", type="cylinder", size=".032 .0003",
                          contype="0", conaffinity="0", rgba=".2 .4 .9 1")
        world.append(element)
    if mixed:
        ET.SubElement(world,"geom",name="drop_zone",type="cylinder",size=".032 .0003",
                      pos=".395 .112 .3006",contype="0",conaffinity="0",rgba=".2 .4 .9 1")
    actuators = ET.SubElement(root, "actuator")
    for i, limit in enumerate([30, 60, 30, 30, 30, 30], 1):
        joint = root.find(f".//joint[@name='joint{i}']")
        joint.set("armature", ".015")
        ET.SubElement(actuators, "position", joint=f"joint{i}", kp="210", kv="12",
                      forcerange=f"-{limit} {limit}")
    if gripper == "unitree":
        ET.SubElement(actuators, "position", joint="jointGripper", kp="18", kv="1.3",
                      forcerange="-4 4")
    else:
        for side in ("left", "right"):
            ET.SubElement(actuators, "position", joint=side+"_slide", kp="1400", kv="4",
                          forcerange="-3 3")
    if task != PUSH or mixed:
        ET.SubElement(actuators, "velocity", joint="carrier_y", kv="25", forcerange="-15 15")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def pose2(data):
    body = data.body("tee")
    return np.r_[body.xpos[:2], math.atan2(body.xmat[3], body.xmat[0])]


def rectangles(pose):
    x, y, angle = pose
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return [((np.array([[c-a,-b],[c+a,-b],[c+a,b],[c-a,b]]) @ rot.T)
             + [x, y]).astype(np.float32) for c, a, b in SHAPES]


def coverage(pose, goal):
    # OpenCV tests edge intersections with an absolute tolerance. In metres,
    # nearly aligned edges of these centimetre-scale rectangles become degenerate.
    # Evaluate in the goal frame and use millimetres for the clipping operation.
    delta = pose[:2]-goal[:2]
    c,s = np.cos(goal[2]),np.sin(goal[2])
    local = np.array([c*delta[0]+s*delta[1],-s*delta[0]+c*delta[1],pose[2]-goal[2]])
    target = [rect*1000 for rect in rectangles(np.zeros(3))]
    current = [rect*1000 for rect in rectangles(local)]
    area = sum(cv2.contourArea(rect) for rect in target)
    intersection = sum(cv2.intersectConvexConvex(a,b)[0] for a in current for b in target)
    return float(np.clip(intersection / area, 0., 1.))


class Arm:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.jp = np.zeros((3, model.nv))
        self.jr = self.jp.copy()
        self.site = model.site("tcp").id

    def command(self, goal, yaw=0, orientation=None):
        m, d = self.model, self.data
        mj.mj_jacSite(m, d, self.jp, self.jr, self.site)
        j = np.vstack((self.jp[:, :6], self.jr[:, :6]))
        actual = Rotation.from_matrix(d.site_xmat[self.site].reshape(3, 3))
        desired = Rotation.from_rotvec([0, 0, yaw]) if orientation is None else orientation
        rot = desired * actual.inv()
        error = np.r_[goal - d.site_xpos[self.site], rot.as_rotvec()]
        delta = j.T @ np.linalg.solve(j @ j.T + .018**2 * np.eye(6), error)
        d.ctrl[:6] = np.clip(d.qpos[:6] + np.clip(delta, -.19, .19), *m.jnt_range[:6].T)


def initialize(model, task, seed):
    d = mj.MjData(model)
    d.qpos[:6] = HOME
    d.ctrl[:6] = HOME
    if mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,"jointGripper")>=0:
        d.qpos[6] = d.ctrl[6] = -.8
    else:
        d.qpos[6:8] = .032
        d.ctrl[6:8] = .032
    # Generate both layouts independently so two commands see identical mixed scenes.
    tee_goal = None
    for obj in ("cube","tee"):
        if mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,obj)<0:
            continue
        rng = np.random.default_rng(seed)
        q = d.joint(obj+"_free").qpos
        q[:2] += rng.uniform(-.009, .009, 2)
        yaw = rng.uniform(-.18, .18)
        q[3:] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        if obj=="tee":
            tee_goal = np.r_[q[:2]+[.072,rng.uniform(-.012,.012)],rng.uniform(-.18,.18)]
    drop_goal = np.r_[CUBE_GOAL,0.]
    goal = tee_goal if task==PUSH else drop_goal
    rendered_goal = drop_goal if tee_goal is None else tee_goal
    d.mocap_pos[0] = [*rendered_goal[:2], .3006]
    d.mocap_quat[0] = [np.cos(rendered_goal[2]/2),0,0,np.sin(rendered_goal[2]/2)]
    mj.mj_forward(model, d)
    return d, goal


def pick_goal(t, xy, destination=CUBE_GOAL):
    if t < .8:
        return [*xy, .412], .032
    if t < 1.65:
        return [*xy, max(.334, .412 - .14*(t-.8))], .032
    if t < 2.15:
        return [*xy, .334], 0
    if t < 3:
        return [*xy, min(.419, .334+.14*(t-2.15))], 0
    if t < 4.4:
        return [*destination, .419], 0
    if t < 5.1:
        return [*destination, .327], 0
    if t < 5.5:
        return [*destination, .327], .032
    return [*destination, .405], .032


def push_goal(t, initial, estimate, goal, policy):
    direction = goal[:2] - initial[:2]
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    start = initial[:2] - .055*direction
    z = .316
    if t < 1:
        return [*start, .37]
    if t < 1.7:
        return [*start, z]
    travel = np.clip(.043*(t-1.7), 0, np.linalg.norm(goal[:2]-initial[:2])+.014)
    xy = start + travel*direction
    if policy == "feedback":
        # A lateral offset at the back of the stem applies a corrective moment.
        lateral = (estimate[:2]-initial[:2]) @ normal
        xy += normal * np.clip(lateral + .032*(estimate[2]-goal[2]), -.014, .014)
        if (goal[:2]-estimate[:2]) @ direction < .001:
            xy = estimate[:2] - .050*direction
    if t > 4.6:
        return [*xy, .39]
    return [*xy, z]


def plan_push(model, d, goal, estimate=None, sampler=None, previous=None):
    # Roll out candidate contact motions in cloned MuJoCo states every 0.20 s.
    start = d.site("tcp").xpos.copy()
    if estimate is not None:
        d = copy(d)
        q = d.joint("tee_free").qpos
        q[:] = [*estimate[:2],.308,np.cos(estimate[2]/2),0,0,np.sin(estimate[2]/2)]
        d.joint("tee_free").qvel[:] = 0
        d.qacc_warmstart[:] = 0
        mj.mj_forward(model, d)
    current = pose2(d)
    direction = goal[:2] - current[:2]
    direction /= max(.008, np.linalg.norm(direction))
    normal = np.array([-direction[1], direction[0]])
    if sampler is None:
        actions = [forward*direction + lateral*normal for forward,lateral in
                   [(0,0), (.04,0), (.075,0), (.04,-.035), (.04,.035),
                    (.025,-.07), (.025,.07), (-.018,-.04), (-.018,.04)]]
    else:
        # A single 320 ms control block; execute 200 ms before re-planning.
        nominal = .5*previous + .025*direction
        sigma = .038
        actions = np.clip(nominal + sampler.normal(0,sigma,(16,2)), -.10,.10)
    costs = []
    for velocity in actions:
        predicted = copy(d)
        servo = Arm(model, predicted)
        for j in range(160):
            if j % 10 == 0:
                servo.command(np.r_[start[:2]+velocity*(j+10)*STEP, .316])
            predicted.qfrc_applied[:6] = predicted.qfrc_bias[:6]
            mj.mj_step(model, predicted)
        mj.mj_forward(model, predicted)
        pose = pose2(predicted)
        cost = (1-coverage(pose,goal)) + 18*np.linalg.norm(pose[:2]-goal[:2])
        cost += .25*abs(np.arctan2(np.sin(pose[2]-goal[2]),np.cos(pose[2]-goal[2])))
        costs.append(cost)
    if sampler is None:
        return start[:2], actions[np.argmin(costs)]
    temperature = .035
    costs = np.array(costs) + temperature*((actions-nominal) @ nominal)/sigma**2
    weights = np.exp(-(costs-costs.min())/temperature)
    return start[:2], np.average(actions, axis=0, weights=weights)



def stroke_point(stroke, elapsed):
    start, move = stroke
    if elapsed < .48:
        return np.r_[start, .393]
    if elapsed < .98:
        return np.r_[start, .316]
    if elapsed < 1.75:
        return np.r_[start+min(1., (elapsed-.98)/.55)*move, .316]
    return np.r_[start+move, .393]


def corrective_stroke(model, data, pose, goal):
    # Evaluate a second contact on different faces of the T. The real controller
    # follows exactly the lift, approach, push and retract used in each rollout.
    base = copy(data)
    q = base.joint("tee_free").qpos
    q[:] = [*pose[:2], .308, np.cos(pose[2]/2), 0, 0, np.sin(pose[2]/2)]
    base.joint("tee_free").qvel[:] = 0
    base.qacc_warmstart[:] = 0
    mj.mj_forward(model,base)
    theta = pose[2]
    rot = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    faces = []
    for sign in (-1,1):
        for x in (-.023,.022):
            y = .009 if x<0 else .033
            faces.append(([x,sign*y],[0,-sign]))
        for y in (-.022,.022):
            x = .012 if sign<0 else .030
            faces.append(([x,y],[-sign,0]))
    faces.extend([([-.036,0],[1,0]),([.030,0],[-1,0])])
    best = None
    best_score = coverage(pose,goal)
    for surface,local_dir in faces:
        direction = rot@local_dir
        start = pose[:2]+rot@surface-.022*direction
        for distance in (.017,.031):
            stroke = start, direction*distance
            sim = copy(base)
            servo = Arm(model,sim)
            for i in range(1000):
                if i%10==0:
                    servo.command(stroke_point(stroke,i*STEP))
                sim.qfrc_applied[:6] = sim.qfrc_bias[:6]
                mj.mj_step(model,sim)
            mj.mj_forward(model,sim)
            score = coverage(pose2(sim),goal)
            if score>best_score+.001:
                best,best_score = stroke,score
    return best


def episode(model, task, policy, seed, debug=False, camera=None, challenging=False, video=None, motion="steady", identification=None, delay_ms=0, compensate=False, telemetry=None, pick_trace=None, push_metrics=None, pick_destination=None, frame=None):
    d, goal = initialize(model, task, seed)
    if challenging and task == PUSH:
        goal[:2] += [0,.030 if seed % 2 else -.030]
        goal[2] += .65 if seed % 2 else -.65
        d.mocap_pos[0,:2] = goal[:2]
        d.mocap_quat[0] = [np.cos(goal[2]/2),0,0,np.sin(goal[2]/2)]
        mj.mj_forward(model,d)
    arm = Arm(model, d)
    pushing = task == PUSH
    body = d.body("tee" if pushing else "cube")
    if telemetry is not None:
        other = d.body("cube" if pushing else "tee")
        other_start = other.xpos.copy()
        telemetry["other_peak_xy_m"] = 0.
    init = pose2(d) if pushing else body.xpos.copy()
    obs = init.copy()
    last_xy = None
    speed = np.zeros(2)
    last_seen = None
    pending = deque()
    tracker = CubeTracker() if policy in ("cube_tracker", "watch_then_track", "dual_tracker") else None
    peak_pixels = {"observer": 1, "front_observer": 1}
    missed = 0
    camera_reads = 0
    if camera is not None:
        obs = np.array([.39,0.,0.]) if pushing else np.array([.40,-.10,.332])  # nominal feeder location
    offsets = []
    planning_ms = []
    recontact = policy == "recontact_mpc"
    predictive = recontact or policy in ("shooting_mpc","mppi")
    sampler = np.random.default_rng(10000+seed) if policy == "mppi" else None
    action = np.zeros(2)
    initial_tcp = d.site("tcp").xpos.copy()
    lifts = []
    rest = []
    visual_error = []
    both = False
    contact_seen = False
    unitree = mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,"jointGripper")>=0
    if unitree:
        pad_side = {geom: name for geom in range(model.ngeom) for name in ("fixed_jaw","moving_jaw")
                    if model.geom(geom).name.startswith(name+"_")}
    else:
        pad_side = {model.geom(name).id:name for name in ("left_pad","right_pad")}
    pad_ids = set(pad_side)
    object_ids = {model.geom(n).id for n in (("bar","stem") if pushing else ("block",))}
    for i in range(4600 if recontact else 3000):
        t = i*STEP
        if i % (250 if policy == "slow" else 10) == 0 and (pushing or t <= 1.65):
            if camera is None:
                obs = pose2(d) if pushing else body.xpos.copy()
                xy = obs[:2]
            else:
                if pushing:
                    measured_pose = camera.observe_tee(d)
                    xy = None if measured_pose is None else measured_pose[:2]
                    if measured_pose is not None:
                        obs[2] = measured_pose[2]
                    if i == 0:
                        if xy is not None:
                            obs[:2] = xy
                        init = obs.copy()
                else:
                    xy, pixels = camera.observe_cube(d, .335)
                    peak_pixels["observer"] = max(peak_pixels["observer"], pixels)
                    visible_fraction = pixels / peak_pixels["observer"]
                    if policy in ("dual_feedback", "dual_tracker"):
                        front_xy, front_pixels = camera.observe_cube(d, .335, "front_observer")
                        peak_pixels["front_observer"] = max(peak_pixels["front_observer"], front_pixels)
                        front_fraction = front_pixels / peak_pixels["front_observer"]
                        if front_xy is not None and (xy is None or front_fraction > visible_fraction):
                            xy, visible_fraction = front_xy, front_fraction
                    if policy == "carrier_fusion":
                        carrier = camera.observe_carrier(d)
                        if carrier is not None:
                            if t < .65 and xy is not None and np.linalg.norm(xy-carrier)<.02:
                                offsets.append(xy-carrier)
                            offset = np.median(offsets,axis=0) if offsets else np.zeros(2)
                            xy = carrier+offset
                camera_reads += 1
                missed += xy is None
            if delay_ms:
                pending.append((i, None if xy is None else xy.copy()))
                xy = None
                if pending and (i-pending[0][0])*STEP >= delay_ms/1000-1e-9:
                    _,xy = pending.popleft()
            if tracker is not None:
                if delay_ms:
                    raise ValueError("cube_tracker expects current camera frames")
                estimate = tracker.update(t, xy, visible_fraction)
                if estimate is not None:
                    obs[:2], speed = estimate
            elif xy is not None:
                if last_xy is not None:
                    measured = np.clip((xy-last_xy)/(t-last_seen), -.08, .08)
                    speed = .8*speed + .2*measured
                last_xy, last_seen = xy.copy(), t
                obs[:2] = xy+speed*delay_ms/1000 if compensate else xy
            if push_metrics is not None and pushing and camera is not None:
                visual_error.append(np.linalg.norm(obs[:2]-pose2(d)[:2]))
            if pick_trace is not None:
                pick_trace.append((t, float(np.linalg.norm(obs[:2]-body.xpos[:2]))))
        if i % 10 == 0:
            if pushing:
                xyz = push_goal(t, init, obs, goal, policy)
                if predictive and 1.8 <= t < 4.6:
                    if i % 100 == 0:
                        tic = perf_counter()
                        plan_model = identification.model if identification else model
                        anchor, action = plan_push(plan_model, d, goal, obs if camera else None, sampler, action)
                        planning_ms.append(1000*(perf_counter()-tic))
                    xyz = [*(anchor + action*((i%100)+10)*STEP), .316]
                if predictive and t >= 4.6:
                    xyz = [*anchor, .39]
                if recontact and i >= 2500:
                    if i in (2500,3500):
                        tic = perf_counter()
                        stroke = corrective_stroke(model,d,obs,goal) if coverage(obs,goal)<.92 else None
                        planning_ms.append(1000*(perf_counter()-tic))
                        hold = d.site("tcp").xpos.copy()
                        hold[2] = .393
                    xyz = stroke_point(stroke, ((i-2500)%1000)*STEP) if stroke and i<4500 else hold
                gap = 0.
            else:
                if t <= 1.65:
                    pickup = obs[:2].copy()
                    capture_xy, capture_time = pickup.copy(), t
                elif t < 2.3:
                    pickup = capture_xy + speed * (t-capture_time)
                xyz, gap = pick_goal(t, pickup, CUBE_GOAL if pick_destination is None else pick_destination)
                if policy == "watch_then_track" and t < .40:
                    xyz = initial_tcp
                belt_speed = .06 if motion == "fast" else .035
                if motion == "reverse" and t >= 1.16:
                    belt_speed = -.035
                d.ctrl[-1] = belt_speed if task == "moving_pick" and t < 2.25 else 0.
            arm.command(np.asarray(xyz))
            if unitree:
                d.ctrl[6] = -.8 if gap else 0.
            else:
                d.ctrl[6:8] = gap
        if identification is not None:
            identification.update(i,d)
        d.qfrc_applied[:6] = d.qfrc_bias[:6]
        mj.mj_step(model, d)
        mj.mj_forward(model, d)
        if telemetry is not None:
            motion_xy = np.linalg.norm(other.xpos[:2]-other_start[:2])
            telemetry["other_peak_xy_m"] = max(telemetry["other_peak_xy_m"],motion_xy)
        contacts = set()
        for c in d.contact:
            pair = {c.geom1, c.geom2}
            if pair & object_ids:
                contacts.update(pad_side[geom] for geom in pair & pad_ids)
        contact_seen |= bool(contacts)
        both |= len(contacts) == 2
        if 2.85 < t < 3.45:
            lifts.append(body.xpos[2] - init[2])
        if t >= 5.65:
            rest.append(body.xpos.copy())
        if frame and i % 20 == 0:
            frame(d)
        if video and i % 25 == 0:
            renderer, writer = video
            renderer.update_scene(d, camera="observer")
            writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
        if debug and i%250 == 0:
            print(t,d.site("tcp").xpos.round(3),body.xpos.round(3),file=sys.stderr)
    assert np.isfinite(d.qpos).all() and not np.any(d.warning.number)
    if pushing:
        on_table = abs(body.xpos[2]-.308)<.003 and body.xmat[8]>.98
        score = coverage(pose2(d), goal) if on_table else 0.
        if push_metrics is not None:
            pose = pose2(d)
            push_metrics.update(
                final_x=pose[0], final_y=pose[1], final_yaw=pose[2],
                goal_x=goal[0],goal_y=goal[1],goal_yaw=goal[2],on_table=int(on_table),
                xy_mm=float(1000*np.linalg.norm(pose[:2]-goal[:2])),
                yaw_deg=float(np.rad2deg(abs(np.arctan2(np.sin(pose[2]-goal[2]),np.cos(pose[2]-goal[2]))))),
                correct_xy=coverage(np.r_[goal[:2],pose[2]],goal),
                correct_yaw=coverage(np.r_[pose[:2],goal[2]],goal),
                vision_rmse_mm=1000*np.sqrt(np.mean(np.square(visual_error))) if visual_error else None,
            )
        return [int(contact_seen and score >= .80), score, None, None, int(contact_seen),missed,camera_reads, round(max(planning_ms),2) if planning_ms else None]
    rest = np.array(rest)
    error = np.max(np.linalg.norm(rest[:,:2]-goal[:2],axis=1))
    held = min(lifts)
    success = both and held >= .045 and error <= .032 and np.all(abs(rest[:,2]-.315)<.003)
    return [int(success), None, held, error, int(both),missed,camera_reads, round(max(planning_ms),2) if planning_ms else None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--camera", action="store_true", help="use calibrated RGB observations")
    parser.add_argument("--task", choices=["static_pick","moving_pick",PUSH])
    parser.add_argument("--challenge", action="store_true", help="increase Push-T lateral and angular offsets")
    parser.add_argument("--policy", choices=["open","slow","feedback","shooting_mpc","mppi","carrier_fusion","recontact_mpc","cube_tracker","watch_then_track","dual_feedback","dual_tracker"])
    parser.add_argument("--motion", choices=["steady","fast","reverse"],default="steady")
    parser.add_argument("--delay-ms",type=int,default=0,help="delay pick observations in simulation time")
    parser.add_argument("--compensate",action="store_true",help="extrapolate delayed positions")
    parser.add_argument("--gripper", choices=["parallel","unitree"], default="parallel")
    args = parser.parse_args()
    if args.gripper == "unitree" and args.task not in ("static_pick","moving_pick"):
        parser.error("the unitree tool is configured for the pick tasks")
    if args.delay_ms<0 or args.delay_ms and args.task not in ("static_pick","moving_pick"):
        parser.error("a positive delay requires a pick task")
    if args.compensate and not args.delay_ms:
        parser.error("--compensate requires a positive delay")
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.motion != "steady" and args.task != "moving_pick":
        parser.error("--motion fast/reverse requires --task moving_pick")
    if args.policy in ("cube_tracker","watch_then_track","dual_feedback","dual_tracker") and (not args.camera or args.task not in ("moving_pick","static_pick") or args.delay_ms):
        parser.error("direct cube tracking requires a camera pick task with current frames")
    if args.policy == "carrier_fusion" and not args.camera:
        parser.error("--policy carrier_fusion requires --camera")
    if args.challenge and args.task != PUSH:
        parser.error("--challenge requires --task push_t")
    out = csv.writer(sys.stdout)
    out.writerow(["task","policy","seed","success","coverage","min_lift_m","max_place_error_m","contact","missed_frames","camera_frames","max_plan_ms"])
    for task in ("static_pick","moving_pick",PUSH):
        if args.task and task != args.task:
            continue
        model = make_model(task,gripper=args.gripper)
        camera = Camera(model) if args.camera else None
        policies = ["slow", "feedback"]
        if task == PUSH:
            policies = ["open", "feedback", "shooting_mpc", "mppi", "recontact_mpc"]
        elif camera:
            policies.append("carrier_fusion")
            if args.policy in ("cube_tracker","watch_then_track","dual_feedback","dual_tracker"):
                policies.append(args.policy)
        for seed in range(args.start,args.start+args.seeds):
            for policy in policies:
                if args.policy and policy != args.policy:
                    continue
                out.writerow([task,policy,seed,*episode(model,task,policy,seed,args.debug,camera,args.challenge,motion=args.motion,delay_ms=args.delay_ms,compensate=args.compensate)])
        if camera:
            camera.renderer.close()


if __name__ == "__main__":
    main()
