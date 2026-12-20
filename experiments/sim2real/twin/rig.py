"""Estimate the fixed OpenMV pose from the optical breadboard, not the movable blue mat."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import Camera, apply, invert, transform


HERE = Path(__file__).resolve().parent
LAYOUT = HERE.parent/"lab_layout.json"
REFERENCE = HERE/"lab_reference.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def grid_points(reference):
    pitch = reference["grid_pitch_mm"]*.001
    if not np.isfinite(pitch) or pitch<=0:
        raise ValueError("需要实际孔距")
    pairs = [([-i*pitch,j*pitch,0.], point)
             for i,row in enumerate(reference["grid_rows_uv"])
             for j,point in enumerate(row) if point is not None]
    xyz,uv = [np.asarray(k,float) for k in zip(*pairs)]
    if (len(xyz)<6 or np.linalg.matrix_rank(xyz-xyz.mean(axis=0))<2 or
            uv.shape!=(len(xyz),2) or not np.isfinite(uv).all()):
        raise ValueError("孔阵列对应点不足")
    return xyz,uv


def rms(delta):
    return float(np.linalg.norm(delta)/np.sqrt(len(delta)))


def table_pnp(xyz, uv, K, dist):
    ok, rvec, t = cv2.solvePnP(xyz,uv,K,dist,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("台面 PnP 失败")
    rvec,t = cv2.solvePnPRefineLM(xyz,uv,K,dist,rvec,t)
    orientation = cv2.Rodrigues(rvec)[0]
    origin = -orientation.T @ t.ravel()
    delta = cv2.projectPoints(xyz,rvec,t,K,dist)[0].reshape(-1,2)-uv
    if (not np.isfinite(origin).all() or origin[2]<=0 or
            np.min(xyz @ orientation[2]+t[2,0])<=.02 or rms(delta)>2.5):
        raise ValueError("台面 PnP 解不可信")
    return rvec.ravel(),origin,rms(delta)


def anchors(model, reference):
    """Only use the base and the shoulder in the reference image. Never use the wrist."""
    if model is None:
        return None,np.asarray(reference["base_mm"],float)*.001
    import mujoco as mj
    data = mj.MjData(model)
    data.qpos[:2] = np.deg2rad(reference["shoulder_angles_deg"])
    mj.mj_forward(model,data)
    angle = np.arange(9)*np.pi/8
    radius = reference["shoulder_ring_radius_mm"]*.001
    y = reference["shoulder_face_y_mm"]*.001
    ring = np.c_[radius*np.cos(angle),np.full(9,y),radius*np.sin(angle)]
    b = data.body("link02")
    return (ring @ b.xmat.reshape(3,3).T+b.xpos,np.array(reference["base_mm"])*.001)


def estimate_camera(model, reference, layout, intrinsics=None, *, fixed_only=False):
    """Grid coordinates are metric. Their offset to the Z1 is a fitted nuisance parameter.

    In live mode only the hole array and the fixed mount constrain translation.
    Sparse mounting landmarks and nominal optics give an estimate, not a survey.
    """
    width,height = layout["camera_resolution"]
    if intrinsics is None:
        f = .5*height/np.tan(.5*np.deg2rad(layout["camera_fovy_deg"]))
        K = np.array([[f,0,(width-1)/2],[0,f,(height-1)/2],[0,0,1.]])
        dist = np.zeros(5)
    else:
        if list(intrinsics["size"]) != [width,height]:
            raise ValueError("标定分辨率与当前 OpenMV 不同")
        if intrinsics.get("rotation_deg") not in (None,180):
            raise ValueError("当前 OpenMV 使用旋转 180° 的图像，请用相同方向的图像标定")
        K = np.array(intrinsics["K"],float)
        dist = np.array(intrinsics["D"],float).ravel()
    Camera(K,dist,np.eye(4),width,height,"estimated")
    xyz,uv = grid_points(reference)
    rv,C,rms_grid = table_pnp(xyz,uv,K,dist)
    ring,base = anchors(None if fixed_only else model,reference)
    if fixed_only:
        # The grid is indexed relative to the mount. Estimate its translation
        # from the projection of the base itself, without a ruler-based prior.
        init = np.r_[rv,C,np.zeros(4)]
    else:
        prior = np.asarray(reference["grid_origin_prior_mm"])*.001
        sigma = np.asarray(reference["grid_origin_sigma_mm"])*.001
        pose_prior = np.array(layout["camera_position_m"])
        init = np.r_[rv,C,prior,0.]

    def frames(p):
        # T_grid_camera, T_z1_grid
        grid_camera = transform(p[3:6],cv2.Rodrigues(p[:3])[0].T)
        arm_grid = transform(p[6:9],Rotation.from_euler("z",p[9]))
        return grid_camera,arm_grid

    def project(T, points):
        points_camera = apply(invert(T),points)
        xy = cv2.projectPoints(points_camera,np.zeros(3),np.zeros(3),K,dist)[0]
        return xy.reshape(-1,2)

    def residual(p):
        local,arm_grid = frames(p)
        T = arm_grid @ local
        shoulder = [] if ring is None else ((project(T,ring)-reference["shoulder_uv"])/2).ravel()
        # The nominal yaw follows the row/column indexing of the mounting grid.
        terms = [((project(local,xyz)-uv)/1.25).ravel(),shoulder,
                 ((project(T,base)-reference["base_uv"])/4).ravel(),[p[9]/.055]]
        if not fixed_only:
            terms.extend([(T[:3,3]-pose_prior)/[.03,.025,.015],(p[6:9]-prior)/sigma])
        return np.concatenate(terms)

    solution = least_squares(residual,init,loss="soft_l1",f_scale=2,max_nfev=120)
    local,arm_grid = frames(solution.x)
    camera = Camera(K,dist,arm_grid @ local,width,height,"estimated_optical_table")
    errors = dict(grid_initial=rms_grid,grid=rms(project(local,xyz)-uv),
                  shoulder=None if ring is None else rms(camera.project(ring)-reference["shoulder_uv"]),
                  base=rms(camera.project(base)-reference["base_uv"]))
    if (not solution.success or errors["grid"]>2.5 or errors["base"]>16
            or (ring is not None and errors["shoulder"]>6) or camera.T_base_camera[2,3]<=0):
        raise ValueError(f"相机姿态无法通过一致性检查 {errors}")
    report = dict(frame="z1_base",units="m",source=camera.source,calibrated=False,
        control_valid=False,resolution_wh=[width,height],K=K,distortion=dist,
        intrinsics_source="reference_fovy" if intrinsics is None else "supplied",
        T_base_camera=camera.T_base_camera,T_base_grid=arm_grid,grid_points=len(xyz),
        pitch_mm=reference["grid_pitch_mm"],rms_px=errors,
        excluded_from_fit=["wrist","blue_mat","objects","measured_edge_distances"])
    if ring is None:
        report["excluded_from_fit"].append("shoulder")
    if fixed_only:
        report["excluded_from_fit"].extend(["camera_position_m","grid_origin_prior_mm",
                                             "operation_surface_z_m"])
    return camera,report


def on_plane(camera, uv, z):
    uv = np.asarray(uv,float).reshape(-1,1,2)
    xy = cv2.undistortPoints(uv,camera.K,camera.dist).reshape(-1,2)
    T = camera.T_base_camera
    rays = np.c_[xy,np.ones(len(xy))] @ T[:3,:3].T
    if not np.isfinite(rays).all() or np.any(rays[:,2]>=-.05) or z>=T[2,3]:
        raise ValueError("视线与操作面无可靠交点")
    return T[:3,3]+rays*((z-T[2,3])/rays[:,2,None])


@dataclass(frozen=True)
class Mat:
    """Fit two visible edges independently for evaluation. Square only for display."""
    edges: dict
    center: np.ndarray
    yaw: float
    skew_deg: float

    def offsets_mm(self, position):
        result = {}
        for side,(a,b) in self.edges.items():
            dx,dy = b-a
            x,y = np.asarray(position)[:2]-a
            result[side] = 1000.*(dx*y-dy*x)/np.hypot(dx,dy)
        return result


def locate_mat(camera, edges, layout):
    z = layout["operation_surface_z_m"]
    lines = {name:on_plane(camera,edges[name],z)[:,:2] for name in ("arm","camera")}
    a,b = lines["arm"]
    c,d = lines["camera"]
    axis = np.stack([b-a,d-c])
    if min(np.linalg.norm(axis,axis=1))<.08:
        raise ValueError("板边太短")
    if abs(np.linalg.det(axis))<.005:
        raise ValueError("无法确定板边交点")
    delta = np.linalg.solve(np.column_stack([b-a,c-d]),c-a)
    corner = a+delta[0]*(b-a)
    across = np.array([-(b-a)[1],(b-a)[0]])
    across /= np.linalg.norm(across)
    away = (c-d)/np.linalg.norm(c-d)
    skew = np.rad2deg(np.arccos(np.clip(across@away,-1,1)))
    if skew>25:
        raise ValueError("板边投影与矩形不相符")
    yaw = np.arctan2((across+away)[1],(across+away)[0])
    side = np.array(layout["operation_surface_size_m"])
    xy = corner+Rotation.from_euler("z",yaw).as_matrix()[:2,:2] @ (side*[.5,-.5])
    return Mat(lines,xy,float(yaw),float(skew))


def find_edges(rgb):
    """Re-observe the blue mat. Never use yesterday's corners for object positioning."""
    top = rgb.shape[0]//2
    gray = cv2.cvtColor(rgb[top:],cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector(0).detect(gray)[0]
    best = {}
    if lines is None:
        return {}
    for segment in lines.reshape(-1,2,2):
        a,b = sorted(segment+[0,top],key=lambda p:p[0])
        dx,dy = b-a
        if dx<80 or b[1]>=rgb.shape[0]-5 or a[1]>=rgb.shape[0]-5:
            continue
        slope = dy/dx
        if -.85<slope<-.22:
            name = "arm"
        elif .21<slope<.65:
            name = "camera"
        else:
            continue
        x,y = np.rint(np.linspace(a,b,16)[2:-2]).astype(int).T
        r,g,blue = np.median(rgb[y-4,x],axis=0)
        br,bg,bb = np.median(rgb[y+3,x],axis=0)
        if blue<85 or blue-r<28 or blue-g<10 or bb-br<20 or g-bg<12:
            continue
        if name not in best or dx>best[name][0]:
            best[name] = dx,np.array([a,b])
    return {k:v[1] for k,v in best.items()}


def set_projection(model, camera):
    i = model.camera("openmv_fit").id
    T = camera.T_base_camera
    model.cam_pos[i] = T[:3,3]
    model.cam_quat[i] = np.roll(Rotation.from_matrix(T[:3,:3] @ np.diag([1,-1,-1])).as_quat(),1)
    K = camera.K
    model.cam_intrinsic[i] = [K[0,0],K[1,1],K[0,2]-(camera.width-1)/2,(camera.height-1)/2-K[1,2]]


def move_mat(model, mat):
    """Reposition only the visual mat and grid in a fresh observation model."""
    center = model.geom("operation_table_sketch").pos[:2].copy()
    R = Rotation.from_euler("z",mat.yaw)
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.bodyid[0]!=0 or g.group[0]!=4 or g.name=="base_table_sketch":
            continue
        if g.name not in ("operation_table_sketch","board_case",""):
            continue
        g.pos[:2] = mat.center+R.as_matrix()[:2,:2] @ (g.pos[:2]-center)
        g.quat[:] = np.roll(R.as_quat(),1)
