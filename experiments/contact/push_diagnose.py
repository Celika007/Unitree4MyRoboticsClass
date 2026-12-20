"""Measure final position/rotation errors and isolated geometric corrections."""
import argparse
import csv
import sys
from unittest.mock import patch
import cv2
import numpy as np
from run import rectangles, coverage


def archived_overlap(pose,goal):
    target=rectangles(goal)
    return min(1.,sum(cv2.intersectConvexConvex(a,b)[0] for a in rectangles(pose) for b in target)
               / sum(cv2.contourArea(b) for b in target))


from run import Camera, PUSH, episode, make_model


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gripper",choices=["unitree","parallel"],default="unitree")
    p.add_argument("--policy",choices=["mppi","shooting_mpc","open"],default="mppi")
    p.add_argument("--rgb",action="store_true")
    p.add_argument("--start",type=int,default=100)
    p.add_argument("--n",type=int,default=10)
    p.add_argument("--archived",action="store_true")
    a=p.parse_args()
    m=make_model(PUSH,gripper=a.gripper)
    camera=Camera(m) if a.rgb else None
    writer=csv.writer(sys.stdout)
    writer.writerow(["gripper","sensor","policy","seed","success","coverage","contact","misses","frames",
                     "final_x","final_y","final_yaw","goal_x","goal_y","goal_yaw","on_table","xy_mm","yaw_deg","correct_xy","correct_yaw","vision_rmse_mm","rescored","archived"])
    try:
        for seed in range(a.start,a.start+a.n):
            metrics={}
            with patch("run.coverage",archived_overlap if a.archived else coverage):
                result=episode(m,PUSH,a.policy,seed,camera=camera,push_metrics=metrics)
            pose=np.array([metrics[k] for k in ("final_x","final_y","final_yaw")])
            goal=np.array([metrics[k] for k in ("goal_x","goal_y","goal_yaw")])
            metrics["correct_xy"]=coverage(np.r_[goal[:2],pose[2]],goal)
            metrics["correct_yaw"]=coverage(np.r_[pose[:2],goal[2]],goal)
            corrected=coverage(pose,goal) if metrics["on_table"] else 0.
            writer.writerow([a.gripper,"rgb" if camera else "state",a.policy,seed,*result[:2],*result[4:7],*metrics.values(),corrected,int(a.archived)])
    finally:
        if camera:
            camera.renderer.close()
