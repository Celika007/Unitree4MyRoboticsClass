"""Static Z1 route screening for a manually surveyed, clear pickup area.

No SDK imports, physics rollout or controller commands. The camera may suggest a
preview. A survey is an independent position in the arm base frame, never a
boolean that promotes a monocular estimate to a calibrated measurement.
"""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

import protections

if __package__:
    from .chat_control import PathCheck
    from .scene import description, NAMES
    from .twin.grasp_path import objectives, solve_endpoint
    from .twin.payload import tcp_from_encoders
else:
    from chat_control import PathCheck
    from scene import description, NAMES
    from twin.grasp_path import objectives, solve_endpoint
    from twin.payload import tcp_from_encoders


LAYOUT = Path(__file__).with_name("lab_layout.json")
AREA_HALF = np.array([.100, .060])
OPEN = np.deg2rad(-65.)
HOVER_Z = .120
# Extra closing command after first contact for a firmer grasp (degrees).
GRIP_SQUEEZE_DEG = 15.0
# No more than the archived open reference. Contact is found from the real
# finger surfaces, not by replaying its simulated closed position or gains.
PHASES = dict(hover="高位对准并停住", approach="到方块上方并张开", descend="竖直下探", seat="侧向靠近",
              close="慢速合拢", proof="试提 22 mm", lift="抬到持物高度",
              shake="小幅往返", lower="竖直放回", release="张开释放", unseat="撤离侧面",
              withdraw="沿原路抬离")


def finite_vector(value, count, label):
    a = np.array(value, dtype=float)
    if a.shape != (count,) or not np.isfinite(a).all():
        raise ValueError(f"{label}缺失或无效")
    return a


@dataclass(frozen=True)
class PickPose:
    """Cube bottom center and yaw. A visual estimate does not specify a workbench."""
    x: float
    y: float
    z: float
    yaw: float

    def __post_init__(self):
        finite_vector([self.x,self.y,self.z,self.yaw],4,"工位")

    @staticmethod
    def camera_estimate(item):
        x,y,z = finite_vector(item["center_m"],3,"方块中心")
        return PickPose(x,y,z-.025,(item["yaw_deg"]+45)%90-45)

    @property
    def rotation(self):
        return Rotation.from_euler("z",self.yaw,degrees=True)

    @property
    def center(self):
        return np.array([self.x,self.y,self.z+.025])

    def numbers(self):
        return [*np.round(np.array([self.x,self.y,self.z])*1000,2).tolist(),round(self.yaw,2)]

    def rectangle(self):
        corners = np.array([[-1,1],[1,1],[1,-1],[-1,-1],[-1,1]])*AREA_HALF
        return self.rotation.apply(np.c_[corners,np.zeros(5)]) + [self.x,self.y,self.z]

    def agrees(self, item):
        distance = np.linalg.norm(self.center-finite_vector(item.get("center_m"),3,"目标坐标"))
        angle = abs((item["yaw_deg"]-self.yaw+45)%90-45)
        if not (distance <= .015 and angle <= 10):
            raise ValueError(f"实测工位与当前方块相差 {distance*1000:.1f} mm、{angle:.1f}°，请核对摆位")


@dataclass(frozen=True)
class Station(PickPose):
    """Independently surveyed work area for physical operation."""
    def __post_init__(self):
        super().__post_init__()
        # Check units here. Actual height comes from the station and is screened
        # by the IK and the finite lab geometry, not a prior about the blue board.
        if not (.20 < self.x < .60 and abs(self.y)<.35 and abs(self.z)<1.
                and abs(self.yaw)<=45):
            raise ValueError("请检查基座系工位。底面中心坐标用毫米，边角在 ±45° 内")

    @classmethod
    def parse(cls, text):
        try:
            values = text.replace("−","-").replace("，"," ").replace(","," ").removesuffix("°")
            x,y,z,yaw = map(float,values.split())
        except (TypeError,ValueError) as exc:
            raise ValueError("格式为 /工位 X Y Z 偏角，填写独立实测的方块底面中心（mm）和边角（°）") from exc
        return cls(x/1000,y/1000,z/1000,yaw)


def _numbers(v):
    return " ".join(format(x,".10g") for x in v)


def _model(station, obstacles, *, high_only=False):
    """Finite base table, work surface, target patch and observed obstacles."""
    xml = description(lab_layout=LAYOUT)
    world = xml.find("worldbody")

    def box(name, xyz, size, rot):
        ET.SubElement(world,"geom",type="box",name=name,pos=_numbers(xyz),
                      size=_numbers(size),quat=_numbers(rot.as_quat()[[3,0,1,2]]))

    if not high_only:
        # A different location of the block does not translate the entire bench.
        # Only the height of the support is specified by the bottom of the cube.
        board = world.find("geom[@name='operation_table_sketch']")
        dz = station.z - (float(board.get("pos").split()[2])+float(board.get("size").split()[2]))
        for name in ("operation_table_sketch","board_case"):
            geom = world.find(f"geom[@name='{name}']")
            geom.set("pos",_numbers(np.fromstring(geom.get("pos"),sep=" ")+[0,0,dz]))
        box("pick_support",[station.x,station.y,station.z-.015],
            [*AREA_HALF,.015],station.rotation)
    for i,obstacle in enumerate(obstacles):
        xyz = finite_vector(obstacle.get("center_m"),3,"障碍位置")
        half = finite_vector(obstacle.get("size_m"),3,"障碍尺寸")/2
        yaw = float(obstacle["yaw_deg"])
        if np.any(half<=0) or not np.isfinite(yaw):
            raise ValueError("障碍物尺寸或角度不符")
        box(f"obstacle_{i}",xyz,half+.015,Rotation.from_euler("z",yaw,degrees=True))
    m = mj.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode"))
    if m.nq!=7 or m.nu!=7 or [m.joint(i).name for i in range(7)]!=NAMES:
        raise ValueError("Z1 关节索引不符")
    return m


class BenchCheck(PathCheck):
    """Sampled kinematic screening. The target cube is checked separately from obstacles."""
    def __init__(self, station, obstacles, q, *, high_only=False):
        super().__init__(_model(station,obstacles,high_only=high_only))
        self.high_only = high_only
        m = self.model
        self.station = station
        self.cube = m.geom("yellow_cube").id
        self.cube_body = int(m.body("cube_proxy").mocapid[0])
        self.data.mocap_quat[self.cube_body] = station.rotation.as_quat()[[3,0,1,2]]
        self.data.mocap_pos[self.cube_body] = station.center
        self.fixed = [m.geom(f"fixed_jaw_{i}").id for i in range(10)]
        self.moving = [m.geom(f"moving_jaw_{i}").id for i in range(10)]
        self.obstacles = [i for i in range(m.ngeom) if m.geom(i).name.startswith("obstacle_")]
        self.arm = [i for i in range(m.ngeom) if m.body(int(m.geom_bodyid[i])).name in
                    ("link02","link03","link04","link05","link06")]
        self.lo,self.hi = m.actuator_ctrlrange.T
        if protections.ENFORCE_COLLISION_AND_LIMITS and (np.any(q<self.lo-.03) or np.any(q>self.hi+.03)):
            raise ValueError("起点编码器超过关节范围")
        self.baseline = self.contacts(q)
        self.start_contacts = self.baseline.copy()
        self.fingers = self.fixed+self.moving
        self.profiles,self.indices = self._profiles()
        self.axes = station.rotation.as_matrix()
        self.surfaces = [(m.geom(name).pos.copy(),m.geom(name).size.copy()) for name in
                         ("base_table_sketch","operation_table_sketch","board_case")]
        angles = np.deg2rad(np.arange(0,180,5))
        self.normals = np.c_[np.cos(angles),np.zeros_like(angles),np.sin(angles)].T
        self.radius = .025*np.abs(self.normals).sum(axis=0)
        self.fold = {}
        for pair,depth in self.baseline.items():
            name = self.pair_name(pair)
            if protections.ENFORCE_COLLISION_AND_LIMITS and (not self._folded(pair) or depth>.013):
                raise ValueError("起点存在额外接触 " + name)
            self.fold[name] = round(depth*1000,3)

    def _folded(self, pair):
        bodies = {self.model.body(int(self.model.geom_bodyid[i])).name for i in pair}
        return (bodies=={"link00","link01"} or
                any(bodies=={"link02",b} for b in ("link04","link05","link06")))

    def _profiles(self):
        # Each manufacturer's convex finger section is contained in the extrusion
        # of its XZ hull along the hinge axis. Retain the ten separate sections.
        vertices, indices = [], []
        m,d = self.model,self.data
        for i in self.fingers:
            indices.append(len(vertices))
            mesh = m.geom_dataid[i]
            start = m.mesh_vertadr[mesh]
            points = m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
            body = m.geom_bodyid[i]
            p = points @ d.geom_xmat[i].reshape(3,3).T
            p = (p+d.geom_xpos[i]-d.xpos[body]) @ d.xmat[body].reshape(3,3)
            hull = p[ConvexHull(p[:,[0,2]]).vertices]
            for width in (p[:,1].min(),p[:,1].max()):
                hull[:,1] = width
                vertices.extend(hull.copy())
        return np.array(vertices),np.array(indices)

    def _vertices(self):
        mid = self.indices[10]
        def local(part, name):
            body = self.data.body(name)
            return part @ (body.xmat.reshape(3,3).T @ self.axes) + (
                body.xpos-self.station.center) @ self.axes
        return np.vstack((local(self.profiles[:mid],"gripperStator"),
                          local(self.profiles[mid:],"gripperMover")))

    def _gaps(self, vertices):
        # Separating-axis lower bounds. A zero from a distance solver on a
        # different section cannot mask a proven separating plane.
        lo = np.minimum.reduceat(vertices,self.indices,axis=0)
        hi = np.maximum.reduceat(vertices,self.indices,axis=0)
        gaps = np.maximum(lo,-hi).max(axis=1)-.025
        for i in np.flatnonzero(gaps<.015):
            start = self.indices[i]
            end = self.indices[i+1] if i+1<len(self.indices) else len(vertices)
            projected = vertices[start:end] @ self.normals
            sep = np.maximum(projected.min(axis=0),-projected.max(axis=0))-self.radius
            gaps[i] = max(gaps[i],sep.max())
        return gaps[:10].min(),gaps[10:].min()

    def distance(self, group, target):
        return min(mj.mj_geomDistance(self.model,self.data,i,target,.01,None) for i in group)

    def finger_gaps(self, q):
        self.contacts(q)
        return self._gaps(self._vertices())

    def _margins(self, vertices):
        # Section-wise AABB separation from the finite metal deck and board.
        # A finger beyond the metal edge can be below its top without touching it.
        world = vertices @ self.axes.T + self.station.center
        lo = np.minimum.reduceat(world,self.indices,axis=0)
        hi = np.maximum.reduceat(world,self.indices,axis=0)
        edge = min(np.max(np.maximum(lo-center,center-hi)-half,axis=1).min()
                   for center,half in self.surfaces)
        gap = vertices[:,2].min()+.025
        if self.high_only:
            # The empty approach clears the block. Its final TCP is still +120 mm.
            return gap-.05,edge
        # Only work close to the block within the reviewed contact patch.
        # Its rim ends at the block top, independent of the base elevation.
        inset = (AREA_HALF-np.abs(vertices[:,:2])).min(axis=1)
        rim = np.maximum(np.minimum.reduceat(inset,self.indices),
                         np.minimum.reduceat(vertices[:,2],self.indices)-.025).min()
        edge = min(edge,rim)
        return gap,edge

    def monitor(self, measured):
        """Check actual feedback separately from the nominal sample points."""
        actual = self.contacts(measured)
        check = protections.ENFORCE_COLLISION_AND_LIMITS
        for pair,depth in actual.items():
            if check and (pair not in self.start_contacts or depth>self.start_contacts[pair]+.0001):
                raise ValueError("编码器姿态新增或加深模型接触 "+self.pair_name(pair))
        self.start_contacts = {k:min(self.start_contacts[k],v) for k,v in actual.items()}
        gap,edge = self._margins(self._vertices())
        if check and (gap<.003 or edge<.002):
            raise ValueError(f"实测指尖间隙不足，垂直 {gap*1000:.1f} mm，周边 {edge*1000:.1f} mm")
        return np.round([gap*1000,edge*1000],2).tolist()

    def screen(self, q, phase, carry_delta=None, *, initial=None):
        check = protections.ENFORCE_COLLISION_AND_LIMITS
        lo = self.lo if initial is None else np.minimum(initial,self.lo)
        hi = self.hi if initial is None else np.maximum(initial,self.hi)
        if check and (np.any(q<lo-1.e-8) or np.any(q>hi+1.e-8)):
            raise ValueError(f"{phase} 关节超过标称范围")
        carrying = carry_delta is not None
        self.data.mocap_pos[self.cube_body] = self.station.center + (carry_delta if carrying else 0.)
        contacts = self.contacts(q)
        for pair, depth in contacts.items():
            if check and (not self._folded(pair) or depth>self.baseline.get(pair,-1.)+.0001):
                raise ValueError(f"{phase} 出现新增或加深接触 {self.pair_name(pair)}")
        # Once the folded meshes separate, re-entering them is not allowed.
        self.baseline = {k:min(self.baseline.get(k,d),d) for k,d in contacts.items()}
        for i in self.obstacles:
            if check and self.distance([self.cube]+self.arm+self.fingers,i)<.005:
                raise ValueError(f"{phase} 连杆或物块靠近其他物体")
        vertices = self._vertices()
        gap,edge = self._margins(vertices)
        if check and (gap<.009 or edge<.005):
            raise ValueError(f"{phase} 指尖与物体、台面或边缘间隙不足，垂直 {gap*1000:.1f} mm，周边 {edge*1000:.1f} mm")
        if check and self.distance(self.arm,self.cube)<.006:
            raise ValueError(f"{phase} 连杆过于接近方块")
        f,m = self._gaps(vertices-(carry_delta @ self.axes if carrying else 0.))
        if not carrying and check:
            # The last millimetres of a slow seating move and closing are intentional.
            contact = phase in ("close","release")
            near = contact or phase in ("seat","unseat")
            if f < (.0003 if near else .007) or m < (-.004 if contact else .007):
                raise ValueError(f"{phase} 夹爪过早接触，固定指 {f*1000:.1f} mm，活动指 {m*1000:.1f} mm")
        if phase!="approach":
            jac = np.zeros((6,7))
            mj.mj_jacSite(self.model,self.data,jac[:3],jac[3:],self.model.site("tcp").id)
            jac[3:] *= .1
            if check and np.linalg.svd(jac[:,:6],compute_uv=False)[-1]<.008:
                raise ValueError(f"{phase} 距奇异位形过近")
        return self.data.site("tcp").xpos.copy(),np.array([gap,edge,f,m])


@dataclass
class Segment:
    name: str
    q: np.ndarray
    xyz: np.ndarray
    min_mm: np.ndarray
    timing: np.ndarray

    @property
    def duration(self):
        return float(self.timing[-1])

    def at(self, elapsed):
        return np.array([np.interp(elapsed,self.timing,axis) for axis in self.q.T])

    def report(self):
        return dict(phase=self.name,samples=len(self.q),seconds=round(self.duration,2),
                    tcp_end_mm=np.round(self.xyz[-1]*1000,2).tolist(),
                    end_deg=np.round(np.rad2deg(self.q[-1]),3).tolist(),
                    min_mm=dict(zip(("desk","edge","fixed_cube","moving_cube"),
                                    self.min_mm.round(3).tolist())))


@dataclass
class Route:
    segments: list
    station: PickPose
    folded_mm: dict
    contact_deg: float
    first_touch_deg: float
    checker: BenchCheck

    def report(self):
        return dict(frame="z1_base",station_mm_deg=self.station.numbers(),folded_mm=self.folded_mm,
                    first_touch_opening_deg=round(self.first_touch_deg,2),
                    seated_opening_deg=round(self.contact_deg,2),
                    segments=[s.report() for s in self.segments],
                    path_samples=sum(len(s.q) for s in self.segments),hardware_commands=0,
                    screening="sampled_fk_geometry",grasp_verified=False)

    def line(self):
        return np.vstack([s.xyz[np.linspace(0,len(s.xyz)-1,min(len(s.xyz),32),dtype=int)]
                          for s in self.segments])


@dataclass(frozen=True)
class HoverRoute:
    """One empty alignment segment. No grasp or J7 command."""
    stage: Segment
    station: PickPose
    checker: BenchCheck

    @property
    def segments(self):
        return (self.stage,)

    def line(self):
        return self.stage.xyz[np.linspace(0,len(self.stage.xyz)-1,64,dtype=int)]

    @property
    def min_finger_z(self):
        return self.station.z+.05+self.stage.min_mm[0]*.001

    def report(self):
        return dict(frame="z1_base",motion="high_hover",target_source="OpenMV",
                    tcp_end_mm=(self.stage.xyz[-1]*1000).round(2).tolist(),
                    max_travel_deg=float(np.rad2deg(np.ptp(self.stage.q,axis=0).max())),
                    seconds=round(self.stage.duration,2),min_finger_z_mm=round(self.min_finger_z*1000,3),
                    min_above_cube_mm=float(self.stage.min_mm[0]),
                    min_surface_clearance_mm=float(self.stage.min_mm[1]),
                    hardware_commands=0,grasp_verified=False)


def _approach_path(checker, q, end):
    """Share the unfolding sequence across empty alignment and open-jaw approach."""
    samples = max(2,int(np.ceil(max(abs(end-q))/np.deg2rad(.16)))+1)
    path = np.linspace(q,end,samples)
    if any("link02" in pair for pair in checker.fold):
        # Unfold the elbow before the wrist turns toward link02. Blend the
        # wrist rate up continuously after J3 has moved 4 degrees away.
        travel = np.rad2deg(q[2]-path[:,2])
        if travel[-1]<=10:
            raise ValueError("折叠起点没有足够的展肘空间")
        x = np.maximum(0.,travel-4.)
        blend = np.where(x<6.,x*x/12.,x-3.)
        path[:,3] = q[3]+(end[3]-q[3])*blend/blend[-1]
    return path


def plan_high_hover(pose, item, decision, measured, obstacles=()):
    """Hold the current jaw angle and approach the observed XY at a fixed base height."""
    if (decision.task!="above" or decision.instance_id!=item["instance_id"]
            or decision.trigger!="now" or decision.cycles or item["geometry"]!="grid_base_pnp"
            or item["candidate"]!="yellow_cube" or pose!=PickPose.camera_estimate(item)):
        raise ValueError("高位对准需要当前画面中的唯一黄块")
    if not (.20<pose.x<.60 and abs(pose.y)<.35):
        raise ValueError("黄块不在水平操作区")
    q = finite_vector(measured,7,"Z1 起点")
    checker = BenchCheck(pose,obstacles,q,high_only=True)
    target = np.eye(4)
    target[:3,3] = [pose.x,pose.y,HOVER_Z]
    target[:3,:3] = Rotation.from_euler("z",np.arctan2(pose.y,pose.x)).as_matrix()
    arm,fit = solve_endpoint(target,q[:6])
    end = np.r_[arm,q[6]]
    if not fit["reachable"] or np.max(abs(end-q))>np.deg2rad(135.):
        raise ValueError("高位对准目标超出本段可达范围")
    if not checker.lo[6]<=q[6]<=checker.hi[6]:
        raise ValueError("当前开度不能原样保持")
    path = _approach_path(checker,q,end)
    points,gaps = zip(*(checker.screen(sample,"approach",initial=q) for sample in path))
    xyz = np.array(points)
    stage = Segment("hover",path,xyz,np.min(gaps,axis=0)*1000,_retime(path,xyz,"hover"))
    # Keep an independent history for the corrected references at runtime.
    checker.baseline = checker.start_contacts.copy()
    return HoverRoute(stage,pose,checker)


def _retime(path, xyz, phase):
    """Per-step travel bounds and an acceleration envelope in path time."""
    joint_speed = np.deg2rad(4. if phase in ("close","release") else 6.)
    tcp_speed = .004 if phase in ("seat","proof","unseat") else .012
    dt = np.maximum(np.max(abs(np.diff(path,axis=0)),axis=1)/joint_speed,
                    np.linalg.norm(np.diff(xyz,axis=0),axis=1)/tcp_speed)
    dt = np.maximum(dt,.001)
    # Forward and backward bounds on path speed, stopping at direction changes.
    speed = np.ones(len(path))
    speed[[0,-1]] = 0.
    tangent = np.diff(path,axis=0)/dt[:,None]
    speed[1:-1][abs(np.diff(tangent,axis=0)).max(axis=1)>.15*joint_speed] = 0.
    for i,t in enumerate(dt):
        speed[i+1] = min(speed[i+1],np.sqrt(speed[i]**2+4*t))
    for i in reversed(range(len(dt))):
        speed[i] = min(speed[i],np.sqrt(speed[i+1]**2+4*dt[i]))
    dt = np.maximum(dt,2*dt/np.maximum(speed[1:]+speed[:-1],np.minimum(np.sqrt(dt*2),1.)))
    actual = np.diff(path,axis=0)/dt[:,None]
    accel = abs(np.diff(actual,axis=0,prepend=np.zeros((1,7)),append=np.zeros((1,7))))
    peak = (accel.max(axis=1)/((np.r_[0.,dt]+np.r_[dt,0.])*.5)).max()
    dt *= max(1.,np.sqrt(peak/np.deg2rad(18.)))
    return np.r_[0.,np.cumsum(dt)]


def plan_route(station, item, decision, measured, obstacles=()):
    """Compute a bounded proposal. No actuator can consume it without a separate local review."""
    q = finite_vector(measured,7,"实测七轴")
    station.agrees(item)
    item = dict(item,center_m=station.center.tolist(),yaw_deg=station.yaw)
    goals = {name:goal for name,goal,_ in objectives(item,decision)}
    check = BenchCheck(station,obstacles,q)
    routes = []
    offset = station.rotation.apply([-.010,0.,0.])
    # Keep two different horizontal poses: wide clearance during descent, then
    # a short open-jaw translation to seat the block at the fixed finger.
    seat_offset = station.rotation.apply([.0012,0.,0.])
    hover = goals["clearance"].copy()
    seat = goals["contact"].copy()
    seat[2,3] += .006
    proof = seat.copy()
    proof[2,3] += .022
    down = seat.copy()
    down[:3,3] += offset
    seat[:3,3] += seat_offset
    proof[:3,3] += seat_offset
    for key,goal in goals.items():
        if key=="lift" or key.startswith("cycle_"):
            goal[:3,3] += seat_offset
    over = hover.copy()
    over[:3,3] += offset

    def inverse(goal, seed):
        angles,fit = solve_endpoint(goal,seed[:6])
        if not fit["reachable"]:
            raise ValueError(f"抓取路径逆解不通过，位置残差 {fit['position_error_mm']:.2f} mm")
        return np.r_[angles,seed[6]]

    def segment(name, path, carrying=False):
        nonlocal q
        if len(path)==1:
            return
        points, gaps = [], []
        for i,sample in enumerate(path):
            change = tcp_from_encoders(sample)[:3,3]-seat[:3,3] if carrying else None
            if carrying and change[2]<-.0002:
                raise ValueError("携物下探越过原始抓取高度")
            point,metrics = check.screen(sample,name,change,initial=q if name=="approach" else None)
            points.append(point)
            gaps.append(metrics)
        path = np.array(path)
        points = np.array(points)
        routes.append(Segment(name,path,points,np.min(gaps,axis=0)*1000,
                              _retime(path,points,name)))
        q = path[-1]

    def interpolate(name, knots, carrying=False):
        path = [q]
        for knot in knots:
            delta = knot-path[-1]
            travel = np.max(np.abs(delta))
            if travel<1.e-10:
                continue
            if np.max(np.abs(delta[:6]))>np.deg2rad(6.):
                raise ValueError(f"{name} 逆解跳变")
            count = int(np.ceil(travel/np.deg2rad(.16)))
            path.extend(np.linspace(path[-1],knot,count+1)[1:])
        segment(name,path,carrying)

    def linear(name, targets, carrying=False):
        start = tcp_from_encoders(q)[:3,3]
        knots = []
        for target in targets:
            n = max(1,int(np.ceil(np.linalg.norm(target[:3,3]-start)/.006)))
            for p in np.linspace(start,target[:3,3],n+1)[1:]:
                goal = target.copy()
                goal[:3,3] = p
                knots.append(inverse(goal,knots[-1] if knots else q))
            start = target[:3,3]
        interpolate(name,knots,carrying)

    # Never replay archived joint references. Join the signed measured pose to
    # this station. The rate limiter handles any small inward boundary correction.
    above = inverse(over,q)
    above[6] = OPEN
    if np.max(abs(q[:6]-above[:6]))>np.deg2rad(135.):
        raise ValueError("接近需要过大关节转动，请核对初始位姿和工位")
    if np.max(abs(above-q))>1.e-10:
        segment("approach",_approach_path(check,q,above))
    linear("descend",[down])
    linear("seat",[seat])
    # Find first possible contact against the measured 50 mm block. Allow only
    # a small additional position reference and stop earlier on sustained load.
    fixed_gap,_ = check.finger_gaps(q)
    def first_touch(shift):
        # A block pushed towards the stator by 'shift' sees both finger
        # profiles displaced in the positive local X direction.
        def moving_gap(angle):
            check.contacts(np.r_[q[:6],angle])
            return check._gaps(check._vertices()+[shift,0,0])[1]
        return brentq(moving_gap,OPEN,np.deg2rad(-32.),xtol=1.e-5)

    first = first_touch(0.)
    contact = first_touch(fixed_gap)
    if not 36 < -np.rad2deg(contact) < 48:
        raise ValueError("几何接触开度与 5 cm 方块不符")
    close = q.copy()
    close[6] = contact+np.deg2rad(2.)
    interpolate("close",[close])
    linear("proof",[proof],True)
    linear("lift",[goals["lift"]],True)
    cycles = [goal for name,goal in goals.items() if name.startswith("cycle_")]
    if cycles:
        linear("shake",cycles,True)
    # Return is always an independent operator choice, never part of an implicit pick.
    linear("lower",[seat],True)
    interpolate("release",[np.r_[q[:6],OPEN]])
    linear("unseat",[down])
    linear("withdraw",[over])
    # The online screen starts at the first pose, not the final withdrawal.
    check.baseline = check.start_contacts.copy()
    return Route(routes,station,check.fold,float(-np.rad2deg(contact)),float(-np.rad2deg(first)),check)
