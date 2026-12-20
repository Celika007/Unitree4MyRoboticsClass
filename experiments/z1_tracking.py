"""Paired Z1 endpoint tracking benchmark. Run with system Python and MuJoCo."""
import argparse
import csv
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "开发工具/unitree_ros-master/robots/z1_description/xacro/z1.urdf"
STEP = 0.002
TCP = np.array([0.051, 0, 0])  # Nominal flange tool offset, metres.


def load_model(camera=False):
    robot = ET.parse(URDF).getroot()
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)  # The supplied DAE visuals are unnecessary for dynamics.
    spec = mj.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))
    if camera:
        spec.compiler.discardvisual = False
        spec.worldbody.add_camera(name="overhead", pos=[0, 0, 1], fovy=65)
        marker = spec.worldbody.add_body(name="marker", mocap=True)
        marker.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER, size=[0.013, 0.001, 0],
                        rgba=[1, 0, 0, 1], contype=0, conaffinity=0)
    model = spec.compile()
    model.opt.timestep = STEP
    assert model.nq == model.nv == 6
    return model


def endpoint(data):
    body = data.body("link06")
    return body.xpos + body.xmat.reshape(3, 3) @ TCP


def sample_velocity(point, observation, velocity, nominal, sampler):
    """Task-space MPPI with an integrator rollout and constant-velocity target."""
    dt = 0.02
    steps = len(nominal)
    noise = sampler.normal(0, 0.07, (128, steps, 3))
    candidates = np.clip(nominal + noise, -0.35, 0.35)
    positions = point + dt * np.cumsum(candidates, axis=1)
    targets = observation + dt * np.arange(1, steps + 1)[:, None] * velocity
    errors = (positions - targets) / 0.02
    cost = np.sum(errors**2, axis=(1, 2))
    cost += 0.15 * np.sum(nominal * noise / 0.07**2, axis=(1, 2))
    weights = np.exp(-(cost - cost.min()) / 0.15)
    updated = np.average(candidates, axis=0, weights=weights)
    nominal[:-1] = updated[1:]
    nominal[-1] = updated[-1]
    return updated[0]


def locate_marker(renderer, model, data, plane_z):
    renderer.update_scene(data, camera="overhead")
    rgb = renderer.render().astype(float)
    red, green, blue = rgb.transpose(2, 0, 1)
    rows, cols = np.where((red > 55) & (red > 2 * green) & (red > 2 * blue))
    if not len(rows):
        return None
    height, width = red.shape
    scale = 2 * (1 - plane_z) * np.tan(np.deg2rad(model.cam_fovy[0] / 2)) / height
    return np.array([(cols.mean() - (width - 1) / 2) * scale,
                     ((height - 1) / 2 - rows.mean()) * scale, plane_z])


def trial(model, seed, moving, policy, renderer=None):
    rng = np.random.default_rng(seed)
    data = mj.MjData(model)
    data.qpos[:] = [0, 1.45, -1.1, -0.25, 0, 0]
    mj.mj_forward(model, data)
    center = endpoint(data) + rng.uniform(-0.025, 0.025, 3)
    phase = rng.uniform(-np.pi, np.pi)
    reference = data.qpos.copy()
    sampler = np.random.default_rng(seed + 1000)
    nominal = np.zeros((10, 3))
    torque = np.empty(6)
    jac = np.zeros((3, 6))
    observation = None
    velocity = np.zeros(3)
    errors, accelerations = [], []
    last_seen = None
    misses = 0
    for i in range(2000):
        t = i * STEP
        target = center.copy()
        if moving:
            target[1] += 0.055 * np.sin(2 * np.pi * 0.6 * t + phase)
        if i % 10 == 0:  # 50 Hz ground-truth sensor
            measurement = target.copy()
            if renderer is not None:
                data.mocap_pos[0] = target
                mj.mj_forward(model, data)
                measurement = locate_marker(renderer, model, data, center[2])
            if measurement is None:
                misses += 1
                velocity[:] = 0
                if observation is None:
                    observation = endpoint(data).copy()
            else:
                if last_seen is not None:
                    velocity = (measurement - observation) / (t - last_seen)
                observation = measurement
                last_seen = t
        if i % (250 if policy == "goal_2hz" else 10) == 0:
            goal = observation.copy()
            if policy == "predict_50hz":
                goal += 0.09 * velocity
        point = endpoint(data)
        if i % 5 == 0:  # Identical 100 Hz damped least-squares servo
            mj.mj_jac(model, data, jac, None, point, model.body("link06").id)
            twist = 10 * (goal - point)
            if policy == "mppi_50hz":
                if i % 10 == 0:
                    command = sample_velocity(point, observation, velocity, nominal, sampler)
                twist = command
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.025**2 * np.eye(3), twist)
            reference = np.clip(data.qpos + 0.05 * np.clip(dq, -1.5, 1.5),
                                *model.jnt_range.T)
        acceleration = 900 * (reference - data.qpos) - 35 * data.qvel
        mj.mj_mulM(model, data, torque, acceleration)
        torque += data.qfrc_bias
        limits = np.array([30, 60, 30, 30, 30, 30])
        data.qfrc_applied[:] = np.clip(torque, -limits, limits)
        mj.mj_step(model, data)
        if i >= 250:
            errors.append(np.linalg.norm(target - point))
            accelerations.append(data.qacc.copy())
        mj.mj_forward(model, data)  # Refresh Cartesian state after integration.
    assert np.isfinite(errors).all() and np.isfinite(accelerations).all()
    return np.sqrt(np.mean(np.square(errors))) * 1000, np.sqrt(np.mean(np.square(accelerations))), misses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", action="store_true", help="track a red marker on a known plane from RGB")
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    model = load_model(args.camera)
    renderer = mj.Renderer(model, height=160, width=240) if args.camera else None
    writer = csv.writer(sys.stdout)
    writer.writerow(["task", "seed", "policy", "rmse_mm", "joint_acc_rms_rad_s2", "missed_frames"])
    for moving in (False, True):
        for seed in range(args.seeds):
            for policy in ("goal_2hz", "feedback_50hz", "predict_50hz", "mppi_50hz"):
                metrics = trial(model, seed, moving, policy, renderer)
                writer.writerow(["moving" if moving else "static", seed, policy,
                                 *(round(v, 4) for v in metrics)])
    if renderer is not None:
        renderer.close()
