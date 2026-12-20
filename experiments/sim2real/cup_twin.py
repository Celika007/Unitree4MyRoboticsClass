"""Z1 native joint controls and live thermos tracking (no motor commands)."""
import argparse
import json
import math
import threading
import time

import glfw
import mujoco as mj
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import cup_pose as pose
    from .scene import build
else:
    import cup_pose as pose
    from scene import build
cv2=pose.cv2
ANCHOR=np.array([.42,0,.07])
DISPLAY_R=np.array([[0,0,1],[-1,0,0],[0,-1,0]])


def silhouette(frame, K, previous):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(30,22,22),(99,255,255))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    choices=[]
    for contour in contours:
        (u,v),(a,b),angle=cv2.minAreaRect(contour)
        w,h=sorted((a,b))
        x,y,bw,bh=cv2.boundingRect(contour)
        if min(x,y)<2 or x+bw>=frame.shape[1]-1 or y+bh>=frame.shape[0]-1:
            continue
        if w<10 or not 1.45<h/w<3 or cv2.contourArea(contour)<.52*w*h:
            continue
        z=K[0,0]*.06/w
        center=np.array([(u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z])
        theta=np.deg2rad(angle+(90 if b>a else 0))
        axis=np.array([np.cos(theta),np.sin(theta),0.])
        ref=np.array([0,-1,0]) if previous is None else previous[:3,2]
        if axis@ref<0:
            axis=-axis
        normal=np.array([0.,0.,-1.])
        choices.append(pose.transform(np.column_stack((normal,np.cross(axis,normal),axis)),center))
    return choices[0] if len(choices)==1 else None


def display(model,data,T):
    data.qpos[:]=data.ctrl
    model.geom("thermos_shell").rgba[3]=float(T is not None)
    if T is not None:
        idx=model.body("thermos").mocapid[0]
        data.mocap_pos[idx]=T[:3,3]
        data.mocap_quat[idx]=np.roll(Rotation.from_matrix(T[:3,:3]).as_quat(),1)
    mj.mj_forward(model,data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera",type=int,default=0)
    p.add_argument("--hfov",type=float,default=60.)
    p.add_argument("--markers",action="store_true")
    p.add_argument("--calibration",help="JSON with size, K, D and optional T_base_ref")
    p.add_argument("--poses",help="write timestamped JSON lines to a new file")
    p.add_argument("--debug",action="store_true",help="show the camera and detected marker corners")
    args=p.parse_args()
    if not 1<args.hfov<179:
        p.error("invalid hfov")
    cfg={}
    if args.calibration:
        with open(args.calibration) as f:
            cfg=json.load(f)
    base_ref=np.asarray(cfg["T_base_ref"],float) if "T_base_ref" in cfg else None
    if base_ref is not None:
        if (base_ref.shape!=(4,4) or not np.isfinite(base_ref).all() or
            not np.allclose(base_ref[3],[0,0,0,1]) or
            not np.allclose(base_ref[:3,:3].T@base_ref[:3,:3],np.eye(3),atol=1e-5) or
            abs(np.linalg.det(base_ref[:3,:3])-1)>1e-5):
            p.error("invalid T_base_ref")
    model=build(cup=True)
    data=mj.MjData(model)
    data.ctrl[:]=np.deg2rad([0,65,-55,-10,0,0,-20])
    display(model,data,None)
    cap=cv2.VideoCapture(args.camera,cv2.CAP_V4L2)
    if not cap.isOpened():
        p.exit(1,"无法打开摄像头设备\n")
    reset=threading.Event()
    output=None
    try:
        output=open(args.poses,'x',buffering=1) if args.poses else None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,cfg.get('size',[640,480])[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,cfg.get('size',[640,480])[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        tracker=pose.StablePose()
        reference=pose.StablePose()
        origin=None
        with mj.viewer.launch_passive(model,data,key_callback=lambda k:reset.set() if k==glfw.KEY_O else None) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:]=[.3,0,.18]
                viewer.cam.distance=1.15
                viewer.cam.azimuth,viewer.cam.elevation=120,-18
            while viewer.is_running():
                viewer.sync()
                ok,frame=cap.read()
                now=time.monotonic()
                if not ok:
                    raise SystemExit("相机读取中断")
                h,w=frame.shape[:2]
                if cfg and cfg['size']!=[w,h]:
                    raise SystemExit("分辨率与标定不一致")
                f=w/(2*math.tan(math.radians(args.hfov)/2))
                K=np.asarray(cfg.get('K',[[f,0,w/2],[0,f,h/2],[0,0,1]]),float)
                D=np.asarray(cfg.get('D',[0]*5),float)
                if reset.is_set():
                    origin=None
                    tracker=pose.StablePose()
                    reference=pose.StablePose()
                    reset.clear()
                corners=pose.observe(frame) if args.markers else {}
                if args.markers:
                    candidate=pose.estimate(corners,K,D,tracker.pose)
                else:
                    candidate=silhouette(frame,K,tracker.pose)
                T=tracker.update(candidate,now)
                coord='camera_optical'
                if base_ref is not None and args.markers:
                    ref=reference.update(pose.single(corners[0],.05,K,D,reference.pose) if 0 in corners else None,now)
                    T=base_ref@np.linalg.inv(ref)@T if T is not None and ref is not None else None
                    coord='z1_base'
                vis=None
                if T is not None:
                    if origin is None:
                        origin=T[:3,3].copy()
                    vis=T if coord=='z1_base' else pose.transform(DISPLAY_R@T[:3,:3],ANCHOR+DISPLAY_R@(T[:3,3]-origin))
                if output:
                    print(json.dumps(dict(host_monotonic_s=now,frame=coord,valid=T is not None,
                        method='markers' if args.markers else 'silhouette_2d',
                        calibrated=bool(cfg),T_frame_cup=None if T is None else T.tolist())),file=output)
                with viewer.lock():
                    display(model,data,vis)
                viewer.set_texts((None,None,coord if args.markers else 'Silhouette | image-plane tilt only',
                                  'Tracking' if vis is not None else 'No reliable pose'))
                if args.debug:
                    for i,uv in corners.items():
                        pts=uv.astype(np.int32)
                        cv2.polylines(frame,[pts],True,(0,255,255),2)
                        cv2.putText(frame,str(i),tuple(pts[0]),0,.6,(255,0,255),2)
                    if not args.markers:
                        mask=cv2.inRange(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),(30,22,22),(99,255,255))
                        frame=cv2.bitwise_and(frame,frame,mask=mask)
                    cv2.imshow('Cup observations',frame)
                    cv2.waitKey(1)
    finally:
        cap.release()
        if output:
            output.close()
        if args.debug:
            cv2.destroyAllWindows()


if __name__=="__main__":
    main()
