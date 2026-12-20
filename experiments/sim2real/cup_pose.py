"""Registered multi-face markers on a 60 x 140 mm cylinder. Lengths in metres."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# Ubuntu's python3-opencv includes ArUco. A pip wheel without contrib can shadow it.
dist = "/usr/lib/python3/dist-packages"
if "cv2" not in sys.modules and list(Path(dist).glob(f"cv2.cpython-{sys.version_info.major}{sys.version_info.minor}*.so")):
    sys.path.insert(0, dist)
    try:
        import cv2
    finally:
        sys.path.pop(0)
else:
    import cv2


def transform(r=np.eye(3), t=(0,0,0)):
    T = np.eye(4)
    T[:3,:3], T[:3,3] = r, t
    return T


def square(size):
    return np.array([[-1,1,0],[1,1,0],[1,-1,0],[-1,-1,0]], np.float64)*size/2


# Transform from marker frame to cup frame. +Z points from bottom to lid.
FACES = {1: transform(t=(0,0,.07)),
         2: transform(np.diag([1,-1,-1]), (0,0,-.07)),
         3: transform(Rotation.from_euler('x',90,degrees=True).as_matrix(), (0,-.03,0))}


def fit(obj, uv, K, D, method):
    results = cv2.solvePnPGeneric(obj, uv, K, D, flags=method)
    poses = []
    for rv,tv in zip(results[1], results[2]):
        R = cv2.Rodrigues(rv)[0]
        if np.min((obj@R.T + tv.ravel())[:,2]) <= 0:
            continue
        projected = cv2.projectPoints(obj,rv,tv,K,D)[0].reshape(-1,2)
        err = np.sqrt(np.mean(np.sum((projected-uv)**2,axis=1)))
        if err <= 2.5:
            poses.append((float(err),transform(R,tv.ravel())))
    return sorted(poses,key=lambda item:item[0])


def rotation_gap(a,b):
    return Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude()


def single(uv, size, K, D, prior=None):
    poses = fit(square(size),uv,K,D,cv2.SOLVEPNP_IPPE_SQUARE)
    if not poses:
        return None
    # Nearly indistinguishable planar projections can yield opposite tilt.
    candidates = [T for e,T in poses if e <= poses[0][0]+.45]
    if len(candidates)>1 and rotation_gap(*candidates[:2])>.35:
        if prior is None:
            return None
        return min(candidates,key=lambda T:rotation_gap(T,prior))
    return poses[0][1]


def observe(frame):
    if not hasattr(cv2,'aruco'):
        raise RuntimeError("需要带 aruco 的 OpenCV，如 Ubuntu 的 python3-opencv")
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params=cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco,'DetectorParameters_create') else cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    if hasattr(cv2.aruco,'ArucoDetector'):
        corners,ids,_=cv2.aruco.ArucoDetector(dictionary,params).detectMarkers(gray)
    else:
        corners,ids,_=cv2.aruco.detectMarkers(gray,dictionary,parameters=params)
    if ids is None:
        return {}
    return {int(i):c.reshape(4,2).astype(float) for i,c in zip(ids.ravel(),corners)
            if np.sum(ids==i)==1 and abs(cv2.contourArea(c))>=150}


def estimate(corners,K,D,prior=None):
    faces=[i for i in corners if i in FACES]
    if len(faces)==1:
        i=faces[0]
        pose=single(corners[i],.035,K,D,None if prior is None else prior@FACES[i])
        return None if pose is None else pose@np.linalg.inv(FACES[i])
    # Non-coplanar correspondences resolve the single-square ambiguity.
    if len(faces)>1:
        obj=np.concatenate([square(.035)@FACES[i][:3,:3].T+FACES[i][:3,3] for i in faces])
        uv=np.concatenate([corners[i] for i in faces])
        poses=fit(obj,uv,K,D,cv2.SOLVEPNP_ITERATIVE)
        if poses:
            return poses[0][1]
    return None


class StablePose:
    def __init__(self):
        self.pose=None
        self.stamp=0.
        self.pending=None
        self.count=0

    def update(self, candidate, now):
        if now-self.stamp>.30:
            self.pose=None
        if candidate is None:
            self.pending=None
            self.count=0
            return None
        if self.pose is None or np.linalg.norm(candidate[:3,3]-self.pose[:3,3])>.07 or rotation_gap(candidate,self.pose)>.65:
            consistent=(self.pending is not None and
                        np.linalg.norm(candidate[:3,3]-self.pending[:3,3])<.035 and
                        rotation_gap(candidate,self.pending)<.35)
            self.count=self.count+1 if consistent else 1
            self.pending=candidate
            if self.count<3:
                return None
            self.pose=candidate.copy()
        else:
            alpha=1-np.exp(-max(.001,now-self.stamp)/.045)
            rot=Slerp([0,1],Rotation.from_matrix([self.pose[:3,:3],candidate[:3,:3]]))([alpha]).as_matrix()[0]
            self.pose=transform(rot,(1-alpha)*self.pose[:3,3]+alpha*candidate[:3,3])
        self.pending=None
        self.count=0
        self.stamp=now
        return self.pose.copy()
