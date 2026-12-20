"""Passive evidence for a yellow cube. No commands and no assumptions about finger force."""
from collections import deque
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import transform, iou

DESCRIPTION = Path(__file__).resolve().parents[3]/"开发工具/unitree_ros-master/robots/z1_description/xacro"


@lru_cache(maxsize=1)
def arm_chain():
    """Read the same vendor joint frames as scene.py, without launching a simulator."""
    xml = ET.parse(DESCRIPTION/"z1.urdf")
    joints = []
    for i in range(1, 7):
        j = xml.find(f"joint[@name='joint{i}']")
        origin = j.find("origin")
        xyz = np.fromstring(origin.get("xyz"), sep=" ")
        rpy = np.fromstring(origin.get("rpy"), sep=" ")
        axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
        joints.append((transform(xyz, Rotation.from_euler("xyz",rpy)), axis))
    stator = ET.parse(DESCRIPTION/"robot.xacro").find(".//joint[@name='gripperStator']/origin")
    offset = np.fromstring(stator.get("xyz"), sep=" ")
    # Same gripperStator -> tcp transform as contact/unitree_tool.py.
    return joints, transform(offset+[.132,0,.012], Rotation.from_euler("y",-np.pi/2))


def tcp_from_encoders(q):
    joints, tool = arm_chain()
    T = np.eye(4)
    for (origin, axis), angle in zip(joints, q[:6]):
        T = T @ origin @ transform([0,0,0],Rotation.from_rotvec(axis*angle))
    return T @ tool


def yellow_roi(rgb, prior, area, *, partial_size=None):
    """Use pixels inside the previous neighborhood, never a projected center as a detection."""
    side = np.sqrt(area)
    x,y,u,v = np.rint(np.clip(prior+np.array([-1,-1,1,1])*.8*side,
                              0,[rgb.shape[1],rgb.shape[0]]*2)).astype(int)
    if min(u-x,v-y) < 5:
        return None
    r,g,b = rgb[y:v,x:u].astype(np.int16).transpose(2,0,1)
    mask = ((r>b+40)&(g>b+42)&(r>80)&(g>80)&(abs(r-g)<42)).astype(np.uint8)
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    _,_,stats,_ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for a,c,w,h,pixels in stats[1:]:
        solid = pixels > .42*w*h
        partial = False
        if partial_size is not None and not solid:
            # The stator can obscure the upper-right portion of the block.
            # Require independent bottom and side support spanning most of the
            # original extent. No predicted pixels are inserted into the mask.
            ratio = np.array([w,h])/partial_size
            if np.all((ratio>=.72)&(ratio<=1.28)) and pixels>.24*w*h:
                patch = mask[c:c+h,a:a+w]
                bottom = np.any(patch[-max(3,h//4):],axis=0).sum()
                n = max(3,w//4)
                side_rows = max(np.any(edge,axis=1).sum() for edge in (patch[:,:n],patch[:,-n:]))
                partial = bottom>.58*w and side_rows>.62*h
        if .22*area < pixels < 1.8*area and .45 < w/h < 2.1 and (solid or partial):
            box = np.array([x+a,y+c,x+a+w,y+c+h],float)
            if iou(prior,box) > .12:
                candidates.append(box)
    return candidates[0] if len(candidates)==1 else None


class PayloadObserver:
    """Accumulate independent visual and J7 evidence, for recording only."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.key = self.box = self.origin = self.last = None
        self.history = deque(maxlen=24)
        self.anchor = self.high_center = None
        self.agree = 0
        self.beat = 0

    def update(self, rgb, frame, camera, row):
        stamp = frame["timestamp"]
        out = dict(state="unknown", is_grasped=None, cycles=0, control_valid=False,
                   j7_tau_nm=None, j7_speed_rad_s=None)
        def lost(reason):
            self.reset()
            return dict(out, state=reason, is_grasped=None, cycles=0)

        if not row or row.get("q") is None or abs(stamp-row["t"])>.001:
            return lost("missing_feedback")
        q = np.asarray(row["q"],float)
        tau, speed = row.get("j7_tau_nm"), row.get("j7_speed_rad_s")
        if (q.shape!=(7,) or tau is None or speed is None or row.get("age_ms") is None
                or not np.isfinite([*q,tau,speed,row["age_ms"]]).all() or abs(row["age_ms"])>55):
            return lost("unpaired")
        out.update(j7_tau_nm=tau, j7_speed_rad_s=speed, j7_deg=float(np.rad2deg(q[6])),q_rad=q.tolist(),
                   age_ms=row["age_ms"], mode=row["mode"])
        if not frame["fixed_reference"] or not (frame.get("alignment") or {}).get("accepted"):
            return lost("missing_fixture")
        if self.last is not None and not 0 < stamp-self.last < .35:
            self.reset()
        self.last = stamp
        tcp = tcp_from_encoders(q)
        jaw = camera.roi(tcp,[.095,.04,.045])
        if jaw is None:
            return lost("jaw_outside_frame")
        tip = camera.project(tcp[None,:3,3])[0]
        out.update(jaw_xyxy=jaw.tolist(), tcp_m=tcp[:3,3].tolist(),tcp_px=tip.tolist())
        items = [o for o in frame["objects"] if o["candidate"]=="yellow_cube" and o["measured"]]
        if self.key is None:
            if (len(items)!=1 or items[0].get("visibility")!="high" or items[0].get("held")):
                return lost("await_cube")
            o = items[0]
            self.key = (o["id"],o["generation"])
            self.box = np.array(o["bbox_xyxy"],float)
            self.area = float(np.prod(self.box[2:]-self.box[:2]))
            self.origin = np.asarray(o["center_m"])
        elif items and (len(items)!=1 or (items[0]["id"],items[0]["generation"])!=self.key):
            return lost("instance_changed")
        box = yellow_roi(rgb,self.box,self.area)
        if box is None:
            return lost("cube_occluded_or_ambiguous")
        self.box = box
        center = (box[:2]+box[2:])*.5
        overlap = iou(box,jaw)
        out.update(instance_id=self.key[0],generation=self.key[1],cube_xyxy=box.tolist(),
                   jaw_iou=round(float(overlap),3))
        if row["mode"]!=2:
            self.reset()
            return dict(out,state="passive" if row["mode"]==1 else "other_mode")
        if self.anchor is None:
            if overlap<.10 or np.linalg.norm(tcp[:3,3]-self.origin)>.065:
                self.history.clear()
                return dict(out,state="separate")
            self.history.append((stamp,q[6],tau,speed))
            moving = [r for r in self.history if r[3]>.08 and r[1]<q[6]-.035 and stamp-r[0]<1.5]
            settling = [r for r in self.history if stamp-r[0]<.3]
            # A change relative to free closing, away from the fully shut stop.
            # These are signal heuristics, not a calibrated force limit or a grasp bit.
            if (len(moving)<2 or len(settling)<3 or stamp-settling[0][0]<.14
                    or np.ptp([r[1] for r in settling])>.012 or q[6]>-.1
                    or max(abs(r[3]) for r in settling)>.12):
                return dict(out,state="near_jaw")
            free = np.median([r[2] for r in moving])
            load = np.median([r[2] for r in settling])-free
            if abs(load)<.45:
                return dict(out,state="no_load_change")
            self.anchor = (tcp[:3,3].copy(),tip,center,q[6],free,np.sign(load))
        start,tip0,center0,opening,free,sign = self.anchor
        delta = tcp[:3,3]-start
        moved = center-center0
        drift = np.linalg.norm(moved-(tip-tip0))
        out.update(tcp_rise_mm=float(delta[2]*1000),roi_drift_px=float(drift),
                   observed_dy_px=float(moved[1]),j7_load_change_nm=float(tau-free))
        if (overlap<.10 or abs(q[6]-opening)>.055 or sign*(tau-free)<.22 or
                drift>max(8.,.22*np.sqrt(self.area))):
            return lost("slip_or_uncertain")
        if delta[2]<.018 or moved[1]>-10 or tip[1]-tip0[1]>-10:
            if self.agree>=3:
                return lost("lift_no_longer_visible")
            self.agree = 0
            return dict(out,state="contact_candidate")
        self.agree += 1
        if self.agree<3:
            return dict(out,state="checking_motion")
        # A full cycle crosses both extrema and returns to the center.
        # The two archived cube plans both use base Y. Check independent image motion too.
        if delta[2]>.08 and self.beat<6:
            if self.beat==0 and abs(delta[1])<.005:
                self.high_center = center.copy()
            if self.high_center is not None:
                axis = camera.project(np.array([tcp[:3,3],tcp[:3,3]+[0,.018,0]]))
                step = axis[1]-axis[0]
                pixels = np.linalg.norm(step)
                fraction = np.dot(center-self.high_center,step)/max(pixels**2,1.e-6)
                stage = self.beat%3
                if pixels>=4 and ((stage==0 and delta[1]>.010 and fraction>.45)
                        or (stage==1 and delta[1]<-.010 and fraction<-.45)
                        or (stage==2 and abs(delta[1])<.006 and abs(fraction)<.45)):
                    self.beat += 1
        # Co-motion alone cannot establish a firm grip. Keep is_grasped unknown.
        return dict(out,state="co_motion",cycles=self.beat//3)
