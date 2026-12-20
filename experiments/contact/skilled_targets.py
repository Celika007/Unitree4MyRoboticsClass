"""Fit compact dual-camera goal pose regressors for the Z1 D group."""

import argparse
import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from run import PUSH, Camera, initialize, make_model

WEIGHTS = Path(__file__).with_name("skilled_targets.npz")
VIEWS = ("observer", "front_observer")


def mask_features(images, kind):
    features = [1.0]
    for image in images:
        r, g, b = image.astype(float).transpose(2, 0, 1)
        mask = (
            (r > 55) & (g > 0.55 * r) & (g < 1.05 * r) & (b < 0.3 * g)
            if kind == "push"
            else (b > 55) & (g > 0.33 * b) & (g < 0.78 * b) & (r < 0.72 * g)
        )
        y, x = np.nonzero(mask)
        if len(x) < 6:
            return None
        x, y = x / image.shape[1], y / image.shape[0]
        features.extend(
            (x.mean(), y.mean(), x.var(), y.var(), np.mean((x - x.mean()) * (y - y.mean())))
        )
    return np.array(features)


def views(camera, data):
    images = []
    for name in VIEWS:
        camera.renderer.update_scene(data, camera=name)
        images.append(camera.renderer.render().copy())
    return images


def examples(kind, seeds, rng):
    task = PUSH if kind == "push" else "static_pick"
    model = make_model(task, gripper="unitree")
    cam = Camera(model)
    try:
        for seed in seeds:
            data, goal = initialize(model, task, seed)
            xy = goal[:2] + rng.uniform(-0.033, 0.033, 2)
            yaw = rng.uniform(-0.45, 0.45) if kind == "push" else 0.0
            data.mocap_pos[0, :2] = xy
            data.mocap_quat[0] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            mj.mj_forward(model, data)
            yield seed, mask_features(views(cam, data), kind), np.r_[xy, yaw]
    finally:
        cam.renderer.close()


def fit():
    rng = np.random.default_rng(156)
    weights = {}
    for kind in ("pick", "push"):
        samples = [(x, y) for _, x, y in examples(kind, range(220), rng) if x is not None]
        if len(samples) < 100:
            raise RuntimeError(f"Insufficient visible {kind} goals: {len(samples)}")
        features, labels = zip(*samples)
        weights[kind] = np.linalg.lstsq(features, labels, rcond=1e-7)[0]
    np.savez(WEIGHTS, **weights)


def evaluate():
    rng = np.random.default_rng(8117)
    weights = np.load(WEIGHTS)
    out = csv.writer(sys.stdout)
    out.writerow(["kind", "seed", "center_error_mm", "yaw_error_deg"])
    for kind in ("pick", "push"):
        for seed, feature, target in examples(kind, range(3000, 3100), rng):
            if feature is None:
                out.writerow([kind, seed, None, None])
                continue
            error = feature @ weights[kind] - target
            yaw = np.rad2deg(abs(error[2])) if kind == "push" else None
            out.writerow([kind, seed, 1000 * np.linalg.norm(error[:2]), yaw])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    if parser.parse_args().evaluate:
        evaluate()
    else:
        fit()
