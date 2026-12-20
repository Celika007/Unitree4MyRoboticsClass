"""Read-only encoder/camera capture and task reachability report; never applies a goal."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from link import Link, JOINTCTRL
from openmv_camera import OpenMVCamera
from viewer import JointBridge
from skill_runtime import SkillSession


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--image",type=Path)
    args=parser.parse_args()
    bridge=JointBridge()
    model=bridge.model
    link=Link(model.actuator_ctrlrange.copy())
    bridge.link=link
    link.start()
    try:
        bridge.wait_for_feedback(2.)
        q,status,rejected=bridge.measured,bridge.status,bridge.rejected
        result={"timestamp":time.time(),"status":status,"mode":link.mode,
                "measured_deg":None if q is None else np.rad2deg(q).tolist(),
                "rejected_deg":None if rejected is None else np.rad2deg(rejected).tolist(),
                "motor_commands_sent":False,
                "rendered_deg":None if q is None and rejected is None else np.rad2deg(bridge.data.qpos).tolist(),
                "render_feedback_error_deg":None if q is None else
                    float(np.rad2deg(np.max(np.abs(bridge.data.qpos-q))))}
    finally:
        link.done.set();link.join()
    if q is not None:
        # Planning only against a disconnected demo object, not the hardware socket.
        demo=Link(model.actuator_ctrlrange.copy(),demo=True)
        session=SkillSession(demo,model)
        result["tcp_base_m"]=session.kin.pose(q)[0].tolist()
        result["plans"]=[]
        for plan in ({"skill":"move","delta_cm":[0,0,5]},
                     {"skill":"path","steps_cm":[[0,0,5],[0,0,-5]]}):
            demo.update(q,JOINTCTRL,time.monotonic())
            try:
                report=session.propose_plan(plan,np.r_[0,0,0,1,0,0,np.zeros(128)],None,
                                            q,time.monotonic(),0.,"执行已授权任务")
                result["plans"].append({"plan":plan,"accepted":True,**report})
            except ValueError as exc:
                result["plans"].append({"plan":plan,"accepted":False,"reason":str(exc)})
    if args.image:
        camera=OpenMVCamera("/dev/ttyACM0")
        try:
            result["camera_firmware"]=camera.version()
            camera.start()
            rgb=cv2.rotate(camera.frame(),cv2.ROTATE_180)
            cv2.imwrite(str(args.image),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        finally:
            camera.close()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
