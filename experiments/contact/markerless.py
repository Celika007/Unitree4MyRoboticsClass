"""Compare red-object tracking policies on paired marker-free Z1 contact scenes."""
import argparse
import csv
import sys

import numpy as np

from run import Camera, episode, make_model


class TrialCamera(Camera):
    def __init__(self, model, dropout):
        super().__init__(model)
        self.dropout = dropout

    def observe_cube(self, data, z, camera="observer"):
        xy, area = super().observe_cube(data, z, camera)
        if self.dropout and 1.06 <= data.time < 1.36:
            return None, 0
        return xy, area


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", choices=["steady","fast","reverse"], required=True)
    parser.add_argument("--dropout", action="store_true")
    parser.add_argument("--start", type=int, default=300)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--policy", choices=["feedback","cube_tracker","watch_then_track","dual_feedback","dual_tracker"])
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    model = make_model("moving_pick")
    model.site("carrier_dot").rgba[3] = 0
    camera = TrialCamera(model, args.dropout)
    out = csv.writer(sys.stdout)
    out.writerow(["seed","motion","dropout","policy","success","min_lift_m",
                  "max_place_error_m","misses","frames","approach_rmse_mm","preclose_error_mm"])
    try:
        for seed in range(args.start, args.start+args.seeds):
            for policy in ([args.policy] if args.policy else ("feedback","cube_tracker","watch_then_track","dual_feedback","dual_tracker")):
                trace = []
                result = episode(model, "moving_pick", policy, seed, camera=camera,
                                 motion=args.motion, pick_trace=trace)
                errors = np.array([err for _,err in trace])
                out.writerow([seed,args.motion,int(args.dropout),policy,result[0],*result[2:4],
                              *result[5:7],1000*np.sqrt(np.mean(errors**2)),1000*errors[-1]])
    finally:
        camera.renderer.close()


if __name__=="__main__":
    main()
