"""MuJoCo RGB sensor and instrumented rigid-body plant. Offline only."""
from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

if "." in __package__:
    from ..board_dynamics import LAYOUT, STEP, contact_model, jaw_contacts
    from ..lab_layout import vector
else:
    from board_dynamics import LAYOUT, STEP, contact_model, jaw_contacts
    from lab_layout import vector

from .geometry import Camera, transform, validate_pose
from .markers import FACES, dictionary, panels


ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT/"logs"/"explicit"
CONFIG = json.loads(LAYOUT.read_text())
SIZES = CONFIG["object_sizes_m"]
TABLE = CONFIG["operation_surface_z_m"]
HOME = np.array([0.,1.45,-1.1,-.35,0.,0.,-.4])


def specimen(name, kind, code, x, y, yaw):
    size = SIZES[kind]
    return dict(id=name, candidate=kind, code=code, center_m=[x,y,TABLE+size[2]/2],
                size_m=size, yaw_deg=yaw)


def desk():
    return [specimen("I1","yellow_cube",1,.372,-.136,3.),
            specimen("I2","cardboard_box",2,.464,-.018,167.)]


def tag_model(root, obj):
    body = root.find(".//body[@name='"+obj["id"]+"']")
    for panel in panels(obj["code"],obj["size_m"]):
        # Inertial properties and contacts are unchanged by these optical surfaces.
        normal, u, v = np.abs(FACES[panel.face])
        def square(side, center, material):
            halfsize = .5*panel.cell*side*(u+v)+normal*.000035
            ET.SubElement(body,"geom",type="box",material=material,size=vector(halfsize),
                          pos=vector(center),mass="0",contype="0",conaffinity="0",group="1")
        square(8,panel.local(0,0,-.00010),"tag_white")
        bits = cv2.aruco.generateImageMarker(dictionary(),panel.id,6)
        for y,x in zip(*np.where(bits==0)):
            square(1.015,panel.local(x-2.5,y-2.5),"tag_black")


def place_fixtures(root, setup):
    """Compile the recorded mat and camera into both the plant and planning scenes."""
    center = np.asarray(setup["mat_center_m"],float)
    yaw = float(setup["mat_yaw_rad"])
    if center.shape!=(2,) or not np.isfinite([*center,yaw]).all():
        raise ValueError("操作面参数无效")
    world = root.find("worldbody")
    old = np.fromstring(world.find("geom[@name='operation_table_sketch']").get("pos"),sep=" ")[:2]
    turn = Rotation.from_euler("z",yaw)
    for g in world.findall("geom"):
        if g.get("group")!="4" or g.get("name") not in (None,"operation_table_sketch","board_case"):
            continue
        xyz = np.fromstring(g.get("pos"),sep=" ")
        xyz[:2] = center+turn.as_matrix()[:2,:2] @ (xyz[:2]-old)
        g.set("pos",vector(xyz))
        g.set("quat",vector(np.roll(turn.as_quat(),1)))
    T = validate_pose(setup["T_base_camera"])
    mount = world.find("body[@name='openmv_mount']")
    mount.set("pos",vector(T[:3,3]))
    R = T[:3,:3] @ np.diag([1,-1,-1])
    mount.set("quat",vector(np.roll(Rotation.from_matrix(R).as_quat(),1)))
    mount.find("camera").set("fovy",str(float(setup["fovy_deg"])))


def make_scene(objects, width=640, height=480, *, tagged=True, obstacles=(), setup=None):
    def decorate(root):
        if setup is not None:
            place_fixtures(root,setup)
        visual = root.find("visual")
        ET.SubElement(visual,"global",offwidth=str(max(960,width)),offheight=str(max(720,height)))
        visual.find("map").set("znear",".003")
        ET.SubElement(visual,"quality",offsamples="4",shadowsize="1024")
        if tagged:
            for name,rgba in (("white",".98 .98 .98 1"),("black",".003 .003 .003 1")):
                ET.SubElement(root.find("asset"),"material",name="tag_"+name,rgba=rgba,
                              emission="1",specular="0",shininess="0")
            for o in objects:
                tag_model(root,o)
        for i,(xyz,half) in enumerate(obstacles):
            ET.SubElement(root.find("worldbody"),"geom",name=f"obstacle_{i}",type="box",
                          pos=vector(xyz),size=vector(half),rgba=".7 .15 .21 1")
    return contact_model(objects, decorate=decorate)


def tcp_pose(data):
    tip = data.site("tcp")
    return transform(tip.xpos,tip.xmat.reshape(3,3))


class Simulation:
    """Physics and rendering. The estimator receives pixels and encoder-derived poses only."""
    def __init__(self, objects=None, *, width=640, height=480, tagged=True, obstacles=(), start=HOME,
                 setup=None):
        self.objects = desk() if objects is None else objects
        self.setup = setup
        self.model = m = make_scene(self.objects,width,height,tagged=tagged,obstacles=obstacles,setup=setup)
        self.data = d = mj.MjData(m)
        d.qpos[:7] = start
        d.ctrl[:] = start
        mj.mj_forward(m,d)
        self.camera = Camera.from_sim(m,d,width=width,height=height)
        self.renderer = None

    def image(self, *, camera="openmv", show_tags=True):
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model,self.camera.height,self.camera.width,max_geom=2000)
        opt = mj.MjvOption()
        opt.geomgroup[1] = int(show_tags)
        opt.geomgroup[3] = 0
        opt.geomgroup[4] = 1
        self.renderer.update_scene(self.data,camera=camera,scene_option=opt)
        return self.renderer.render().copy()

    def truth(self, obj_id):
        """Evaluation only. No control or estimation function consumes this transform."""
        obj = self.data.body(obj_id)
        return transform(obj.xpos,obj.xmat.reshape(3,3))

    def set_fixture(self, obj_id, T):
        """Set a scripted calibration test fixture, never an object during a grasp."""
        joint = self.data.joint(obj_id+"_pose")
        joint.qpos[:3] = T[:3,3]
        joint.qpos[3:] = Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]
        joint.qvel[:] = 0.
        mj.mj_forward(self.model,self.data)

    def step(self,q):
        m,d = self.model,self.data
        if not (np.isfinite(q).all() and np.all(q>=m.actuator_ctrlrange[:,0]-1e-7)
                and np.all(q<=m.actuator_ctrlrange[:,1]+1e-7)):
            raise ValueError("仿真关节参考越界")
        d.ctrl[:] = q
        d.qfrc_applied[:6] = d.qfrc_bias[:6]
        mj.mj_step(m,d)
        if np.any(d.warning.number) or not np.isfinite(d.qpos).all():
            raise ValueError("仿真不稳定")

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()


class SlidingTarget(Simulation):
    """A randomised multi-waypoint table motion for a non-contact tracking test."""
    def __init__(self, objects=None, *, motion_seconds=10., motion_seed=20261221, **kwargs):
        super().__init__(objects, **kwargs)
        if not np.isfinite(motion_seconds) or motion_seconds < 2.:
            raise ValueError("motion_seconds 至少为 2 秒")
        self.motion_seconds = float(motion_seconds)
        self.motion_seed = int(motion_seed)
        self.motion_start = .15
        obj = self.objects[0]
        self._center = np.array(obj["center_m"][:2], dtype=float)
        self._waypoints, self._times = self._plan_motion()
        self.motion_end = self.motion_start+self.motion_seconds

    def _plan_motion(self):
        rng = np.random.default_rng(self.motion_seed)
        count = max(6, int(round(self.motion_seconds/1.25)))
        durations = rng.uniform(.8, 1.3, count)
        durations = durations/durations.sum()*self.motion_seconds
        times = np.r_[0., np.cumsum(durations)]
        waypoints = [self._center.copy()]
        parcel = np.array([.464, -.018])
        for index in range(count):
            if index == count-1:
                waypoints.append(self._center.copy())
                continue
            for _ in range(200):
                candidate = self._center+rng.uniform([-.035, -.050], [.030, .025])
                if (np.linalg.norm(candidate-parcel) > .105
                        and np.linalg.norm(candidate-waypoints[-1]) > .022):
                    break
            waypoints.append(candidate)
        return np.asarray(waypoints), times

    def _target_xy(self, t):
        tau = t-self.motion_start
        if tau <= 0.:
            return self._waypoints[0].copy()
        if tau >= self.motion_seconds:
            return self._waypoints[-1].copy()
        index = int(np.searchsorted(self._times, tau, side="right")-1)
        index = min(max(index, 0), len(self._times)-2)
        span = self._times[index+1]-self._times[index]
        u = np.clip((tau-self._times[index])/span, 0., 1.)
        s = u*u*u*(u*(6*u-15)+10)  # quintic smoothstep, zero speed at waypoints
        return self._waypoints[index]*(1-s)+self._waypoints[index+1]*s

    def step(self,q):
        super().step(q)
        obj = self.objects[0]
        center = np.array(obj["center_m"], dtype=float)
        center[:2] = self._target_xy(self.data.time)
        self.set_fixture(obj["id"],transform(center,Rotation.from_euler("z",obj["yaw_deg"],degrees=True)))
