"""Sparse registration, local tracking and switchable object-to-end-effector constraints."""
from collections import deque
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import difference, invert, iou, pad, validate_pose
from .markers import Observation


class Visibility(str, Enum):
    HIGH = "high"
    PARTIAL = "partial"
    SEVERE = "severe"
    LOST = "lost"


@dataclass(frozen=True)
class Gripper:
    T_base_tcp: np.ndarray
    roi: object = None
    closed: bool = False
    dual_contact: object = None  # optional bilateral tactile proxy, never an object pose
    releasing: bool = False


@dataclass(frozen=True)
class Estimate:
    instance_id: str
    generation: int
    stamp: float
    visibility: Visibility
    T_base_object: object
    velocity: np.ndarray
    confidence: float
    is_grasped: bool
    grasp_confidence: float
    grasp_offset_T: object
    source: str
    roi: object
    measurement_iou: object
    pose_age: float
    alarm: str
    ask: bool
    rms_px: object

    @property
    def key(self):
        return self.instance_id,self.generation

    def record(self):
        return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in vars(self).items()}


class LocalFlow:
    """Short-lived forward/backward optical flow. A weak ROI never yields a 6D fix."""
    def __init__(self):
        self.prev = None

    def track(self, rgb, window, last_box):
        if window is None or last_box is None or self.prev is None:
            return None
        x,y,u,v = np.rint(window).astype(int)
        if min(u-x,v-y)<14:
            return None
        a = cv2.cvtColor(self.prev[y:v,x:u],cv2.COLOR_RGB2GRAY)
        b = cv2.cvtColor(rgb[y:v,x:u],cv2.COLOR_RGB2GRAY)
        mask = np.zeros_like(a)
        p,q,r,s = np.rint(last_box).astype(int)
        mask[max(0,q-y+2):max(0,s-y-2), max(0,p-x+2):max(0,r-x-2)] = 255
        pts = cv2.goodFeaturesToTrack(a,32,.03,3,mask=mask,blockSize=3)
        if pts is None or len(pts)<5:
            return None
        opts = dict(winSize=(11,11),maxLevel=2)
        new,ok,err = cv2.calcOpticalFlowPyrLK(a,b,pts,None,**opts)
        back,rev,_ = cv2.calcOpticalFlowPyrLK(b,a,new,None,**opts)
        use = (ok.ravel()>0)&(rev.ravel()>0)&(err.ravel()<18)
        use &= np.linalg.norm((back-pts).reshape(-1,2),axis=1) < 1.1
        if use.sum()<5:
            return None
        delta = (new-pts).reshape(-1,2)[use]
        med = np.median(delta,axis=0)
        if (np.linalg.norm(delta-med,axis=1)<2.0).sum()<5:
            return None
        return last_box + np.tile(med,2)


class Tracker:
    """Track one registered instance. All update timestamps are seconds from one clock."""
    def __init__(self, camera, instance_id, code, size, *, free_timeout=.72, held_timeout=1.35):
        self.camera = camera
        self.instance_id = instance_id
        self.code = code
        self.size = np.asarray(size,dtype=float)
        self.free_timeout = free_timeout
        self.held_timeout = held_timeout
        self.generation = 0
        self.flow = LocalFlow()
        self.state = None
        self.last = None
        self.offset = None
        self.trusted_roi = self.local_roi = None
        self.misses = self.mismatch = self.evidence = 0
        self.contact_start = None
        self.relative_history = deque(maxlen=12)
        self.uncertain = False
        self.alarm = ""
        self.last_rgb_stamp = None

    def check_measurement(self, obs):
        """Report an identity conflict separately from a weak measurement."""
        wrong = obs.inconsistent or obs.template_id is not None or any(i//5 != self.code for i in obs.ids)
        f = obs.fix
        good = (not wrong and f is not None and bool(obs.ids) and
                0 <= f.rms_px <= 2. and 4 <= f.inliers <= f.total)
        return wrong,good

    def register(self, stamp, obs, *, semantic_id, rgb=None):
        """Only the external low-rate registrar can explicitly reacquire a lost track."""
        if (semantic_id != self.instance_id or not np.isfinite(stamp)
                or (self.state and (self.state.visibility != Visibility.LOST or stamp <= self.state.stamp))
                or not self.check_measurement(obs)[1]):
            raise ValueError("注册需要新时间戳、语义匹配和有效的 PnP 观测")
        T = validate_pose(obs.fix.T_base_object)
        box = self.camera.roi(T,self.size)
        if box is None:
            raise ValueError("物体投影或实例编号不一致")
        self.generation += 1
        self.last = self.trusted = T.copy()
        self.stamp = self.strong_stamp = float(stamp)
        self.velocity = np.zeros(3)
        self.angular = np.zeros(3)
        self.trusted_roi = self.local_roi = box.copy()
        self.offset = self.contact_start = None
        self.misses = self.mismatch = self.evidence = 0
        self.alarm = ""
        self.uncertain = False
        self.flow.prev = None if rgb is None else rgb.copy()
        self.last_rgb_stamp = stamp
        self.relative_history.clear()
        return self._report(stamp,Visibility.HIGH if not obs.fix.planar else Visibility.PARTIAL,
                            "registration",1.,0.,None,obs.fix.rms_px)

    def _report(self, stamp, visibility, source, confidence, grasp, overlap, rms):
        self.stamp = float(stamp)
        self.state = Estimate(self.instance_id,self.generation,self.stamp,visibility,
            None if visibility==Visibility.LOST else self.last.copy(),self.velocity.copy(),
            float(confidence),self.offset is not None,float(grasp),
            None if self.offset is None else self.offset.copy(),source,
            None if visibility==Visibility.LOST else self.camera.roi(self.last,self.size),
            overlap,self.stamp-self.strong_stamp,self.alarm,bool(self.uncertain),rms)
        return self.state

    def _lose(self, stamp, reason):
        self.alarm = reason
        self.uncertain = True
        self.offset = self.trusted_roi = self.local_roi = self.flow.prev = self.contact_start = None
        self.velocity[:] = 0
        self.angular[:] = 0
        self.evidence = 0
        return self._report(stamp,Visibility.LOST,"reregister",0.,0.,None,None)

    def _predict(self, stamp, gripper):
        if self.state is None or self.state.visibility == Visibility.LOST:
            raise ValueError("未注册或已丢失。等待低频重识别，禁止自动全图搜索")
        if not np.isfinite(stamp) or stamp <= self.stamp:
            raise ValueError("过期帧或重复帧")
        dt = stamp-self.stamp
        if self.offset is not None:
            if gripper is None:
                return self.last.copy()
            return validate_pose(gripper.T_base_tcp) @ self.offset
        T = self.last.copy()
        T[:3,3] += self.velocity*min(dt,.2)
        T[:3,:3] = Rotation.from_rotvec(self.angular*min(dt,.2)).as_matrix() @ T[:3,:3]
        return T

    def window(self, prediction):
        """Union of prior local and model projections, clipped to a local search budget."""
        if self.local_roi is None:
            return None
        old = self.local_roi
        predicted = self.camera.roi(prediction,self.size)
        side = np.maximum(12.,old[2:]-old[:2])
        box = old.copy()
        if predicted is not None:
            box[:2] = np.minimum(box[:2],predicted[:2])
            box[2:] = np.maximum(box[2:],predicted[2:])
        # During a dropout allow local FK following but never inflate into full-image detection.
        box = np.clip(box, np.tile(old[:2]-.8*side,2),np.tile(old[2:]+.8*side,2))
        return self.camera.clip(pad(box,max(8.,.36*max(side))))

    def observe(self, frontend, rgb, stamp, gripper=None, *, support_z=None, resting=False):
        if resting and self.offset is not None:
            raise ValueError("夹持中的物体不能约束在桌面上")
        predicted = self._predict(stamp,gripper)
        window = self.window(predicted)
        obs = frontend.observe(rgb,self.code,self.size,window,prior=predicted,support_z=support_z,
                               resting=resting)
        if obs.fix is None and obs.roi is None and not obs.inconsistent:
            flow = self.flow.track(rgb,window,self.local_roi)
            if flow is not None:
                obs = Observation(roi=self.camera.clip(flow),source="local_flow",search_roi=window)
        result = self.update(stamp,obs,gripper)
        if result.visibility != Visibility.LOST:
            self.flow.prev = rgb.copy()
        return result,obs

    def _grip_evidence(self, stamp, gripper, observed_box, fix):
        """Require geometric co-motion or contact. Overlap alone never proves a grasp."""
        if gripper is None or not gripper.closed or gripper.releasing or gripper.dual_contact is False:
            self.evidence = 0
            self.relative_history.clear()
            self.contact_start = None
            self.uncertain = False
            return 0.
        close = np.linalg.norm(gripper.T_base_tcp[:3,3]-self.last[:3,3]) < .065
        overlap = iou(gripper.roi,observed_box)
        bilateral = gripper.dual_contact is True
        if not close or (overlap < .10 and not bilateral):
            self.evidence = 0
            self.contact_start = None
            self.relative_history.clear()
            self.uncertain = False
            return 0.
        rel = invert(gripper.T_base_tcp) @ self.last
        if self.contact_start is None:
            self.contact_start = (stamp,gripper.T_base_tcp.copy(),rel)
        t0 = self.contact_start[0]
        matches = 0
        if fix is not None:
            for t,tcp,old in self.relative_history:
                travel = difference(tcp,gripper.T_base_tcp)[0]
                drift,turn = difference(old,rel)
                if (.06 < stamp-t < .75 and travel > .018
                        and drift < min(.014,.45*travel) and turn < .30):
                    matches += 1
            self.relative_history.append((stamp,gripper.T_base_tcp.copy(),rel.copy()))
        co_motion = matches >= 2
        if bilateral or co_motion:
            self.evidence += 1
        elif fix is not None:
            self.evidence = 0
        confidence = .25 + min(.2,overlap) + (.45 if bilateral else .42 if co_motion else 0.)
        self.uncertain = stamp-t0>.25 and self.evidence < 2 and not bilateral
        if (self.evidence >= 2 and stamp-t0 >= .06 and fix is not None
                and confidence >= .72 and self.camera.roi(self.last,self.size) is not None):
            self.offset = rel
            self.uncertain = False
        return confidence

    def update(self, stamp, obs, gripper=None):
        prediction = self._predict(stamp,gripper)
        dt = stamp-self.stamp
        age = stamp-self.strong_stamp
        bound = self.offset is not None
        limit = self.held_timeout if bound else self.free_timeout
        if age > limit:
            return self._lose(stamp,"pose_timeout")
        if bound and gripper is None:
            return self._lose(stamp,"missing_encoder")
        if bound and gripper.releasing:
            self.offset = self.contact_start = None
            self.evidence = self.mismatch = 0
            self.uncertain = False
            bound = False
        wrong,good = self.check_measurement(obs)
        fix = obs.fix if good else None
        predicted_box = self.camera.roi(prediction,self.size)
        overlap = iou(predicted_box,obs.roi) if obs.roi is not None and not wrong else None
        distant = False
        if fix is not None:
            displacement,angle = difference(prediction,validate_pose(fix.T_base_object))
            distant = displacement > (.035 if bound else .025+.26*age) or angle > (.48 if bound else .38+1.5*age)
        released = bound and (not gripper.closed or gripper.dual_contact is False)
        inconsistent = wrong or released or distant or (bound and overlap is not None and overlap < .45)
        self.mismatch = self.mismatch+1 if inconsistent else 0
        if self.mismatch >= 3:
            return self._lose(stamp,"slip_or_release" if bound else "association_mismatch")
        if inconsistent:
            fix = None
        if fix is not None:
            self.misses = 0
            gap = stamp-self.strong_stamp
            new = fix.T_base_object
            estimate = (new[:3,3]-self.trusted[:3,3])/gap
            omega = Rotation.from_matrix(new[:3,:3]@self.trusted[:3,:3].T).as_rotvec()/gap
            self.velocity = .65*self.velocity + .35*np.clip(estimate,-.45,.45)
            self.angular = .75*self.angular + .25*np.clip(omega,-1.6,1.6)
            self.trusted = new.copy()
            self.strong_stamp = stamp
            self.trusted_roi = self.camera.roi(new,self.size)
            self.local_roi = self.trusted_roi
            if self.trusted_roi is None:
                return self._lose(stamp,"outside_view")
            visibility = Visibility.PARTIAL if fix.planar or fix.inliers<6 else Visibility.HIGH
            source = "fk_checked" if bound else "pnp"
            confidence = (.84 if fix.planar else .98) * np.exp(-.12*fix.rms_px)
        else:
            self.misses += 1
            self.velocity *= np.exp(-dt/.32)
            self.angular *= np.exp(-dt/.32)
            weak = not inconsistent and overlap is not None and overlap > .45
            visibility = Visibility.PARTIAL if weak and self.misses <= 3 else Visibility.SEVERE
            if weak:
                self.local_roi = np.asarray(obs.roi)
            elif bound and predicted_box is not None and not inconsistent:
                self.local_roi = predicted_box
            source = "fk_only" if bound else "inertial"
            confidence = (.78 if bound else .58) * np.exp(-age/limit)
        if bound:
            self.velocity = (prediction[:3,3]-self.last[:3,3])/dt
        self.last = prediction if bound or fix is None else fix.T_base_object.copy()
        if bound:
            self.uncertain = bool(inconsistent or (gripper.dual_contact is None and age > .35))
            grasp = .95 if gripper.dual_contact else .84*np.exp(-age/limit)
        else:
            grasp = self._grip_evidence(stamp,gripper,obs.roi,fix)
        if inconsistent:
            self.uncertain = True
        return self._report(stamp,visibility,source,confidence,grasp,overlap,
                            None if fix is None else fix.rms_px)
