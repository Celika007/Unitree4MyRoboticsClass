"""Stress a planned Z1 pickup under object pose and mass mismatch. Never touches hardware."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
from functools import lru_cache
import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from board_physics import BoardRollout, ASSUMED_MASS

LOGS = Path(__file__).parent/"logs"
RECORDED = next(e for e in map(json.loads, (LOGS/"chat-20261216-190405.jsonl").read_text().splitlines())
                if e["kind"] == "scene_input" and e["epoch"] == 12)


@lru_cache(maxsize=1)
def distant_observation():
    session = LOGS/"compositions/gui-2b-openmv/chat-20261216-202529.jsonl"
    return next(e for e in map(json.loads,session.read_text().splitlines()) if e["kind"]=="scene_input")


def trial(case):
    seed, kind, noise_mm, *variant = case
    distant = bool(variant and variant[0])
    vary_grip = bool(variant and variant[1])
    rng = np.random.default_rng(seed)
    observed = (distant_observation() if distant else RECORDED)["scene"]["objects"]
    target = next(o for o in observed if o["candidate"] == kind)
    name = target["id"]
    scale = rng.uniform(.7,1.3)
    changed = rng.uniform(-1,1,3)
    q = np.deg2rad(RECORDED["measured_deg"]) if seed % 2 else [0,1.45,-1.1,-.35,0,0,-.4]
    wrist = variant[2] if len(variant) > 2 and variant[2] else ("inward" if distant else "standard")
    model = BoardRollout(observed,q,mass_scale=scale,wrist=wrist)
    # Jaw geoms take priority over object friction on these contact pairs.
    mu = float(rng.uniform(.45,1.35)) if vary_grip else 1.2
    for geom in range(model.model.ngeom):
        if model.model.geom(geom).name.startswith(("fixed_jaw_","moving_jaw_")):
            model.model.geom_friction[geom,0] = mu
    # Move only the simulated item. The grasp is planned on the original image coordinates.
    state = model.data.joint(name+"_pose").qpos
    state[:2] += changed[:2]*noise_mm/1000
    yaw_error = changed[2]*min(noise_mm,5)
    yaw = np.deg2rad(target["yaw_deg"]+yaw_error)
    state[3:] = Rotation.from_rotvec([0,0,yaw]).as_quat()[[3,0,1,2]]
    mj.mj_forward(model.model,model.data)
    calls = [["pick",name], ["shake","y",2] if kind == "yellow_cube" else ["offer"]]
    result = dict(seed=seed, kind=kind, wrist=wrist, jaw_friction=mu, distant=distant,
                  perturbation_mm=noise_mm, xy_offset_mm=(changed[:2]*noise_mm).tolist(),
                  yaw_offset_deg=yaw_error, assumed_mass_kg=scale*ASSUMED_MASS[kind], passed=False)
    try:
        result.update(metrics=model.execute(calls),passed=True)
    except ValueError as exc:
        result.update(reason=str(exc))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=900)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--distant", action="store_true", help="use the second real desk arrangement and inward wrist")
    parser.add_argument("--vary-grip", action="store_true", help="vary jaw friction in addition to object mass and pose")
    parser.add_argument("--wrist", choices=("standard","inward","tilted"), help="compare approaches on identical trials")
    args = parser.parse_args()
    cases = [(seed,kind,noise,args.distant,args.vary_grip,args.wrist) for kind in ASSUMED_MASS for noise in (0,2,5,10)
             for seed in range(args.start,args.start+args.seeds)]
    tag = ("-far" if args.distant else "") + ("-friction" if args.vary_grip else "")
    if args.wrist:
        tag += "-" + args.wrist
    output = LOGS/f"board-contact-{args.start}{tag}.json"
    if args.seeds <= 0 or args.jobs <= 0:
        parser.error("--seeds and --jobs must be positive")
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for item in pool.map(trial,cases):
            results.append(item)
            if len(results)%args.seeds == 0:
                success = sum(r["passed"] for r in results[-args.seeds:])
                print(item["kind"], item["perturbation_mm"], success, "/", args.seeds, flush=True)
                output.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    main()
