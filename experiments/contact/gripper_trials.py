"""Measure pick transfer to the hinged Unitree jaw and friction solver sensitivity."""
import argparse
import csv
import sys

import mujoco as mj
from run import Camera, episode, make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=["static_pick","moving_pick"],required=True)
    parser.add_argument("--sensor",choices=["state","rgb"],required=True)
    parser.add_argument("--start",type=int,default=300)
    parser.add_argument("--seeds",type=int,default=10)
    parser.add_argument("--cross",action="store_true",help="test the two crossed cone/impedance configurations")
    args = parser.parse_args()
    if args.seeds<1:
        parser.error("--seeds must be positive")
    configurations = (("pyramidal",10),("elliptic",1)) if args.cross else (("pyramidal",1),("elliptic",10))
    model = make_model(args.task,gripper="unitree")
    model.site("carrier_dot").rgba[3] = 0
    camera = Camera(model) if args.sensor=="rgb" else None
    policy = "dual_tracker" if camera else "feedback"
    writer = csv.writer(sys.stdout)
    writer.writerow(["seed","task","sensor","policy","cone","impratio","success","min_lift_m",
                     "max_place_error_m","both_jaws_contact","misses","frames"])
    try:
        for seed in range(args.start,args.start+args.seeds):
            for cone,ratio in configurations:
                model.opt.cone = (mj.mjtCone.mjCONE_ELLIPTIC if cone=="elliptic"
                                  else mj.mjtCone.mjCONE_PYRAMIDAL)
                model.opt.impratio = ratio
                result = episode(model,args.task,policy,seed,camera=camera)
                writer.writerow([seed,args.task,args.sensor,policy,cone,ratio,result[0],*result[2:7]])
    finally:
        if camera:
            camera.renderer.close()


if __name__=="__main__":
    main()
