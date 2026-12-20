"""Metric projective geometry. T_A_B maps column points in B into frame A."""
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def transform(position, rotation=None):
    T = np.eye(4)
    T[:3,3] = position
    if rotation is not None:
        T[:3,:3] = rotation.as_matrix() if isinstance(rotation, Rotation) else rotation
    return T


def invert(T):
    R = T[:3,:3].T
    return transform(-R @ T[:3,3], R)


def validate_pose(T):
    T = np.asarray(T, dtype=float)
    if (T.shape != (4,4) or not np.isfinite(T).all() or not np.allclose(T[3], [0,0,0,1])
            or not np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(T[:3,:3]), 1, atol=1e-5)):
        raise ValueError("需要有效的 SE(3) 变换矩阵")
    return T.copy()


def apply(T, points):
    return np.asarray(points) @ T[:3,:3].T + T[:3,3]


def difference(T1, T2):
    distance = np.linalg.norm(T1[:3,3]-T2[:3,3])
    angle = Rotation.from_matrix(T1[:3,:3].T @ T2[:3,:3]).magnitude()
    return float(distance), float(angle)


def corners(size):
    sides = np.asarray(size, dtype=float)
    if sides.shape != (3,) or not np.all(np.isfinite(sides) & (sides > 0)):
        raise ValueError("物体需要明确的三维尺寸")
    return np.array(list(product((-.5,.5),repeat=3))) * sides


def rect(uv):
    xmin,ymin = uv.min(axis=0)
    xmax,ymax = uv.max(axis=0)
    return np.array([xmin,ymin,xmax,ymax])


def pad(box, margin):
    return np.asarray(box) + np.array([-1,-1,1,1])*margin


def iou(a, b):
    if a is None or b is None:
        return 0.
    overlap = np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])
    inter = np.prod(np.maximum(0.,overlap))
    size = lambda r: np.prod(np.maximum(0.,r[2:]-r[:2]))
    return float(inter / max(1.e-9, size(a)+size(b)-inter))


@dataclass(frozen=True)
class Camera:
    """OpenCV convention, metres, principal point in pixel centre coordinates."""
    K: np.ndarray
    dist: np.ndarray
    T_base_camera: np.ndarray
    width: int
    height: int
    source: str

    def __post_init__(self):
        K = np.array(self.K, dtype=float)
        D = np.array(self.dist,dtype=float).ravel()
        if (K.shape != (3,3) or self.width < 2 or self.height < 2 or not np.isfinite(K).all()
                or min(K[0,0],K[1,1]) <= 0 or not np.allclose(K[2], [0.,0.,1.])
                or D.size not in (4,5,8,12,14) or not np.isfinite(D).all()
                or not 0 <= K[0,2] < self.width or not 0 <= K[1,2] < self.height):
            raise ValueError("无效的相机参数")
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "dist", D)
        object.__setattr__(self, "T_base_camera", validate_pose(self.T_base_camera))

    @classmethod
    def from_sim(cls, model, data, name="openmv", width=640, height=480):
        idx = model.camera(name).id
        if np.any(model.cam_sensorsize[idx]):
            raise ValueError("需要居中、由 fovy 指定的虚拟相机")
        f = .5*height/np.tan(.5*np.deg2rad(model.cam_fovy[idx]))
        K = [[f,0,(width-1)/2],[0,f,(height-1)/2],[0,0,1]]
        # MuJoCo looks down -Z with +Y up, OpenCV down +Z with +Y down.
        R = data.cam_xmat[idx].reshape(3,3) @ np.diag([1,-1,-1])
        return cls(K, np.zeros(5), transform(data.cam_xpos[idx],R), width,height,"simulation")

    @classmethod
    def from_file(cls, path):
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        if (spec.get("calibrated") is not True or spec.get("units") != "m"
                or spec.get("frame") != "z1_base" or spec.get("source") != "measured"):
            raise ValueError("需要实测标定文件，不能将示意布局或仿真相机作为实机标定")
        return cls(spec["K"],spec["distortion"],spec["T_base_camera"],
                   *spec["resolution_wh"],"measured")

    def project(self, points_base):
        camera = apply(invert(self.T_base_camera), points_base)
        if camera.ndim != 2 or camera.shape[1] != 3 or not np.isfinite(camera).all() or np.any(camera[:,2] < .01):
            raise ValueError("投影点无效或在相机后方")
        uv,_ = cv2.projectPoints(camera, np.zeros(3),np.zeros(3),self.K,self.dist)
        return uv.reshape(-1,2)

    def clip(self, box):
        box = np.clip(box,0,[self.width,self.height]*2)
        if not np.isfinite(box).all() or np.any(box[2:]-box[:2] < 2):
            return None
        return box

    def roi(self, T, size):
        try:
            return self.clip(rect(self.project(apply(T,corners(size)))))
        except ValueError:
            return None


@dataclass(frozen=True)
class Fix:
    T_base_object: np.ndarray
    rms_px: float
    inliers: int
    total: int
    planar: bool


def solve_pose(camera, points, pixels, prior=None, *, max_rms=2.0, support_z=None, size=None,
               resting=False):
    """Resolve planar PnP ambiguity with a prior or known support plane. Fail closed on ties."""
    xyz, uv = np.asarray(points, np.float64), np.asarray(pixels, np.float64)
    if resting and (support_z is None or size is None):
        raise ValueError("平面约束需要已知支撑面高度和物体尺寸")
    if xyz.ndim != 2:
        return None
    n = len(xyz)
    if (n < 4 or xyz.shape != (n,3) or uv.shape != (n,2) or not np.isfinite(xyz).all()
            or not np.isfinite(uv).all() or (uv < 0).any() or (uv >= [camera.width,camera.height]).any()
            or len(np.unique(uv,axis=0)) != n or cv2.contourArea(cv2.convexHull(uv.astype(np.float32))) < 30):
        return None
    rank = np.linalg.matrix_rank(xyz-xyz.mean(axis=0),tol=1.e-7)
    if rank < 2 or (rank == 3 and n < 6):
        return None
    try:
        subset = np.arange(n)
        if rank == 2:
            ok, rvecs,tvecs,_ = cv2.solvePnPGeneric(xyz,uv,camera.K,camera.dist,flags=cv2.SOLVEPNP_IPPE)
            candidates = list(zip(rvecs,tvecs)) if ok else []
        else:
            ok,r,t,good = cv2.solvePnPRansac(xyz,uv,camera.K,camera.dist,iterationsCount=120,
                reprojectionError=2.6, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
            if not ok or good is None or good.size < max(6,.7*n):
                return None
            subset = good.ravel()
            candidates = [(r,t)]
        results = []
        for r,t in candidates:
            r,t = cv2.solvePnPRefineLM(xyz[subset],uv[subset],camera.K,camera.dist,r,t)
            T = camera.T_base_camera @ transform(t.ravel(),cv2.Rodrigues(r)[0])
            if not np.isfinite(T).all() or np.min(apply(invert(camera.T_base_camera) @ T,xyz)[:,2]) <= .02:
                continue
            error = camera.project(apply(T,xyz))-uv
            rms = np.sqrt(np.mean(np.sum(error[subset]**2,axis=1)))
            if not rms <= max_rms:
                continue
            cost = rms
            if support_z is not None:
                dz = abs(np.min(apply(T,corners(size))[:,2])-support_z)
                if dz > .035 or T[2,2] < .75:
                    continue
                cost += 100*dz + 4*(1-T[2,2])
            if prior is not None:
                dist,ang = difference(T,prior)
                cost += 32*dist + 1.2*ang
            results.append((cost, Fix(T,float(rms),len(subset),n,rank==2)))
        results.sort(key=lambda x:x[0])
        if len(results)>1 and results[1][0]-results[0][0]<.15:
            delta,theta = difference(results[0][1].T_base_object,results[1][1].T_base_object)
            if delta > .005 or theta > .14:
                return None
        if not results:
            return None
        fix = results[0][1]
        if not resting:
            return fix
        # A separate 3-DOF fit is admissible only where an upright, table-supported
        # object is known a priori. Never clamp the z of a held object.
        raw = fix.T_base_object
        if raw[2,2] < .94:
            return None
        z = support_z + size[2]/2
        x0 = [raw[0,3],raw[1,3],np.arctan2(raw[1,0],raw[0,0])]

        def upright(p):
            return transform([p[0],p[1],z],Rotation.from_euler("z",p[2]))

        def residual(p):
            return (camera.project(apply(upright(p),xyz[subset]))-uv[subset]).ravel()

        sol = least_squares(residual,x0,loss="soft_l1",f_scale=.8,max_nfev=25)
        rms = np.linalg.norm(sol.fun)/np.sqrt(len(subset))
        if not sol.success or rms > max_rms or rms > fix.rms_px+1.:
            return None
        return Fix(upright(sol.x),float(rms),len(subset),n,fix.planar)
    except (cv2.error,ValueError,np.linalg.LinAlgError):
        return None
