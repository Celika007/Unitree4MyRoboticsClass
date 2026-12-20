"""Offline MuJoCo dynamics of the measured board. No hardware/SDK bindings."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .board_dynamics import ASSUMED_MASS, LAYOUT, STEP, contact_model, jaw_contacts
    from .scene import build
    from .skill_runtime import Kinematics
else:
    from board_dynamics import ASSUMED_MASS, LAYOUT, STEP, contact_model, jaw_contacts
    from scene import build
    from skill_runtime import Kinematics


OFFER = np.array([.335, .005, .11])


class BoardRollout:
    def __init__(self, objects, start_q, layout=LAYOUT, *, clearance=.13, wrist="standard", **settings):
        self.objects = {o["id"]: o for o in objects}
        self.clearance = clearance
        self.wrist = wrist
        self.model = contact_model(objects, layout, **settings)
        self.data = d = mj.MjData(self.model)
        self.kin = Kinematics(build(lab_layout=layout))
        self.q = np.array(start_q, dtype=float)
        if (self.q.shape != (7,) or not np.all(np.isfinite(self.q)) or
                np.any(self.q < self.model.actuator_ctrlrange[:,0]-1e-6)
                or np.any(self.q > self.model.actuator_ctrlrange[:,1]+1e-6)):
            raise ValueError("仿真起始关节角无效")
        d.qpos[:7] = self.q
        d.ctrl[:] = self.q
        mj.mj_forward(self.model, d)
        self.frames = [("start", 0., d.qpos.copy(), {})]
        self.steps = 0
        self.held = None
        self.target = None
        self.metrics = []
        self.allowed = {}
        m = self.model
        # The vendor convex hulls overlap at the exact simulated six-axis reset.
        # Keep their contact forces. Only the pairs present at reset may separate,
        # and only at the very start. A new pair or re-entry is always rejected.
        self.separating = {}
        self.separation_s = None
        if np.max(np.abs(self.q[:6])) < 1e-7:
            for c in d.contact:
                links = sorted(m.body(m.geom_bodyid[g]).name for g in c.geom)
                if links[0] == "link02" and links[1] in ("link04","link05","link06"):
                    self.separating[tuple(sorted(map(int,c.geom)))] = -float(c.dist)
        table = m.geom("operation_table_sketch").id
        for name in self.objects:
            gid = m.geom(name).id
            self.allowed[tuple(sorted((gid,table)))] = None
            for i in range(m.ngeom):
                if m.geom(i).name.startswith(("fixed_jaw_", "moving_jaw_")):
                    self.allowed[tuple(sorted((gid,i)))] = name

    def tick(self, q, phase):
        m, d = self.model, self.data
        d.ctrl[:] = q
        d.qfrc_applied[:6] = d.qfrc_bias[:6]
        mj.mj_step(m, d)
        self.steps += 1
        remaining = {} if self.separating else None
        for k, (i, j) in enumerate(d.contact.geom):
            pair = (min(i,j),max(i,j))
            if pair in self.separating:
                depth = -float(d.contact[k].dist)
                if (phase != "unfold" or d.time > .30
                        or depth > self.separating[pair]+.0005):
                    raise ValueError("仿真折叠姿态未能正常展开")
                remaining[pair] = min(self.separating[pair], depth)
                continue
            owner = self.allowed.get(pair, "forbidden")
            if owner is not None and owner != self.target:
                names = [m.geom(g).name or m.body(m.geom(g).bodyid[0]).name for g in (i,j)]
                raise ValueError(f"{phase} 有意外接触 {' / '.join(names)}，未播放")
        if remaining is not None:
            self.separating = remaining
            if not remaining:
                self.separation_s = round(d.time,3)
        if self.steps % 10 == 0:
            mj.mj_forward(m, d)
            if (not np.all(np.isfinite(d.qpos)) or np.any(d.warning.number)
                    or np.any(d.qpos[:7] < m.actuator_ctrlrange[:,0]-.01)
                    or np.any(d.qpos[:7] > m.actuator_ctrlrange[:,1]+.01)):
                raise ValueError(f"{phase} 仿真不稳定或超出关节范围")
            self.frames.append((phase, d.time, d.qpos.copy(),
                                {obj_id:jaw_contacts(m,d,obj_id) for obj_id in self.objects}))

    def move(self, xyz, rot, grip, seconds, phase, joint=False):
        n = int(round(seconds/(STEP*10)))
        before = self.q.copy()
        start, orientation = self.kin.pose(before)
        if joint:
            goal = self.kin.solve(xyz, before, rot)
            goal[6] = grip
        for i in range(1,n+1):
            u = i/n
            u = u*u*(3-2*u)
            if joint:
                target = before + (goal-before)*u
            else:
                point = start + (xyz-start)*u
                turn = Rotation.from_rotvec((rot*orientation.inv()).as_rotvec()*u)*orientation
                target = self.kin.solve(point,self.q,turn)
                target[6] = before[6] + u*(grip-before[6])
            for fraction in range(1,11):
                self.tick(self.q + (target-self.q)*(fraction/10), phase)
            self.q = target.copy()

    def rest(self, seconds, phase):
        for _ in range(int(round(seconds/STEP))):
            self.tick(self.q,phase)

    def unfold(self):
        start = self.q.copy()
        clear = start.copy()
        clear[1:4] = [.18,-.16,-.035]
        n = round(.35/STEP)
        for i in range(1,n+1):
            u = i/n
            self.tick(start + (clear-start)*u*u*(3-2*u), "unfold")
        self.q = clear
        self.rest(.17,"unfold")
        if self.separating:
            raise ValueError("起始模型碰撞仍未消失")

    def grasp(self, obj_id, *, shift=0., height=.024, angle=0., closing=0., opening=-1.14, flip=False):
        self.target = obj_id
        obj = self.objects[obj_id]
        origin = np.array(obj["center_m"])
        radius = min(obj["size_m"][:2])/2
        yaw = np.deg2rad(obj["yaw_deg"])
        period = np.pi/2 if obj["candidate"] == "yellow_cube" else np.pi
        yaw += 0 if obj["candidate"] == "yellow_cube" else np.pi/2
        yaw += round((np.arctan2(origin[1], origin[0])-yaw)/period)*period
        if flip:
            yaw += np.pi if yaw < 0 else -np.pi
        # Tilt around the closing axis for a wide item. This keeps the jaw
        # span aligned with the short side while bringing the wrist inwards.
        roll = 0.
        if self.wrist != "standard":
            if obj["candidate"] == "cardboard_box":
                azimuth = np.arctan2(origin[1],origin[0])
                tilt = .32 if self.wrist == "inward" else .46
                roll = -np.copysign(tilt,np.sin(yaw-azimuth))
            else:
                angle = 0. if self.wrist == "inward" else -.12
        rot = Rotation.from_euler("ZYX", [yaw,angle,roll])
        self.grasp_angles = np.rad2deg([yaw,angle,roll]).round(2).tolist()
        pos = origin.copy()
        pos[:2] += (shift+.021-radius)*np.array([np.cos(yaw), np.sin(yaw)])
        pos[2] += height-obj["size_m"][2]/2
        above = pos+[0,0,self.clearance]
        self.move(above,rot,opening,2.2,"approach",joint=True)
        self.rest(.25,"approach")
        self.move(pos,rot,opening,self.clearance*10,"lower")
        self.rest(.25,"lower")
        self.move(pos,rot,closing,.35,"close")
        self.rest(.35,"close")
        self.move(pos+[0,0,.13],rot,closing,1.25,"lift")
        self.rest(.25,"lift")
        self.held = obj_id
        self.start_pos = pos
        self.rot = rot
        self.grip = closing
        self.opening = opening

    def shake(self, axis, count):
        if axis not in ("x","y","z"):
            raise ValueError("动力学仿真前需要解析具体晃动方向")
        vector = np.eye(3)["xyz".index(axis)]*.018
        center = self.kin.pose(self.q)[0]
        for cycle in range(count):
            for sign,duration in ((1,.28),(-1,.56),(0,.28)):
                self.move(center+sign*vector,self.rot,self.grip,duration,f"shake-{cycle+1}")
        self.rest(.3,"hold")

    def offer(self):
        self.move(OFFER,self.rot,self.grip,1.8,"offer")
        self.rest(.5,"hold")

    def place(self):
        self.move(self.start_pos+[0,0,.09], self.rot, self.grip, 1.2, "return")
        self.move(self.start_pos, self.rot, self.grip, 1.0, "set_down")
        self.move(self.start_pos, self.rot, self.opening, .5, "release")
        self.move(self.start_pos+[0,0,.13], self.rot, self.opening, 1.3, "retract")
        self.held = self.target = None

    def above(self, obj_id):
        obj = self.objects[obj_id]
        point = np.array(obj["center_m"])
        point[2] += .08 + obj["size_m"][2]/2
        yaw = np.arctan2(point[1], point[0])
        self.move(point, Rotation.from_euler("z",yaw), self.q[6], 2.2, "above", joint=True)
        self.rest(.3, "above")
        if np.linalg.norm(self.data.site("tcp").xpos-point) > .004:
            raise ValueError("上方悬停误差过大")

    def execute(self, steps):
        if self.separating:
            self.unfold()
        for op, *args in steps:
            index = len(self.frames)
            previous = self.held
            if op == "pick":
                wide = self.objects[args[0]]["candidate"] == "cardboard_box"
                # Leave clearance at the stationary finger during descent. The
                # opposite finger closes in an arc and centres the object.
                settings = (dict(height=.017,angle=.32,shift=-.004,closing=-.72) if wide
                            else dict(height=.022,angle=.16,shift=-.010,closing=-.45))
                self.grasp(args[0], **settings)
            elif op == "shake":
                self.shake(*args)
            elif op == "above":
                self.above(args[0])
            elif op == "pause":
                self.rest(args[0], op)
            elif op == "offer":
                self.offer()
            elif op == "move":
                point, orientation = self.kin.pose(self.q)
                point["xyz".index(args[0])] += args[1]/100
                self.move(point, orientation, self.q[6], max(.5,abs(args[1])*.14), "translate")
                self.rest(.25, "translate")
                if np.linalg.norm(self.data.site("tcp").xpos-point) > .005:
                    raise ValueError("组合任务位移误差过大")
            elif op == "place":
                self.place()
            else:
                raise ValueError(f"未知动力学步骤 {op}")
            metrics = {"operation":op, "end_s":round(self.data.time,3)}
            if not self.metrics and self.separation_s is not None:
                metrics["initial_contact_cleared_s"] = self.separation_s
            if self.held or previous:
                name = self.held or previous
                origin = np.asarray(self.objects[name]["center_m"])
                adr = self.model.joint(name+"_pose").qposadr[0]
                samples = self.frames[index:]
                if op == "pick":
                    samples = [f for f in samples if f[0]=="lift"]
                    metrics["jaw_zyx_deg"] = self.grasp_angles
                xyz = np.array([f[2][adr:adr+3] for f in samples])
                dual = np.array([{"moving","fixed"} <= f[3][name] for f in samples])
                lift = xyz[:,2]-origin[2]
                metrics.update(object=name, lift_mm=round(float(lift[-1])*1000,2),
                               dual_contact_fraction=round(float(dual.mean()),4),
                               xyz_m=xyz[-1].round(5).tolist())
                if self.held and (not dual[-1] or dual.mean() < .90 or lift[-1] < .06):
                    raise ValueError(f"{op} 未保持双指接触或物体未有效离台，不能算作抓取")
                if op == "shake":
                    metrics["axis"] = args[0]
                    axis = "xyz".index(args[0])
                    spans = [np.ptp(xyz[[i for i,f in enumerate(samples) if f[0]==f"shake-{c+1}"],axis])
                             for c in range(args[1])]
                    metrics["cycle_spans_mm"] = np.round(np.array(spans)*1000,2).tolist()
                    if not dual.all() or min(spans) < .024 or min(lift) < .04:
                        raise ValueError("物体往返幅度或夹持接触不足")
                if op == "offer":
                    metrics["offer_error_mm"] = round(float(np.linalg.norm(xyz[-1]-OFFER))*1000,2)
                    if metrics["offer_error_mm"] > 40 or not dual.all():
                        raise ValueError("物品未能稳定送到虚拟交接区")
                if op == "place":
                    metrics["place_error_mm"] = round(float(np.linalg.norm(xyz[-1]-origin))*1000,2)
                    if metrics["place_error_mm"] > 18 or dual[-1] or abs(lift[-1]) > .004:
                        raise ValueError("松开后物体未稳定放回原处")
            self.metrics.append(metrics)
        return self.metrics

    def recording(self):
        if self.frames[-1][1] < self.data.time - 1e-8:
            self.frames.append((self.frames[-1][0],self.data.time,self.data.qpos.copy(),{}))
        resume = None
        if self.held and self.metrics[-1]["operation"] != "offer":
            state_kind = mj.mjtState.mjSTATE_INTEGRATION
            state = np.empty(mj.mj_stateSize(self.model,state_kind))
            mj.mj_getState(self.model,self.data,state,state_kind)
            resume = dict(state=state, command=self.q.copy(), held=self.held,
                          objects=list(self.objects.values()), grasp_origin=self.start_pos.copy(),
                          grip=self.grip, opening=self.opening, rotation=self.rot.as_quat(),
                          wrist=self.wrist, clearance=self.clearance)
        return dict(seconds=round(self.data.time,3), metrics=self.metrics,
                    samples=np.array([f[2] for f in self.frames]), dt=STEP*10,
                    phases=[f[0] for f in self.frames], objects=list(self.objects.values()),
                    held=self.held, resume=resume)

    def restore_grasp(self, snapshot):
        """Continue a paused simulation, including velocities and solver state."""
        m,d = self.model,self.data
        state_kind = mj.mjtState.mjSTATE_INTEGRATION
        state = snapshot["state"]
        if (snapshot["held"] not in self.objects or state.shape != (mj.mj_stateSize(m,state_kind),)
                or not np.isfinite(state).all()):
            raise ValueError("续接的仿真状态无效")
        mj.mj_setState(m,d,state,state_kind)
        d.time = 0.
        mj.mj_forward(m,d)
        self.held = self.target = snapshot["held"]
        if not {"moving","fixed"} <= jaw_contacts(m,d,self.held):
            raise ValueError("仿真中双指已经失去接触")
        self.q = snapshot["command"].copy()
        self.rot = Rotation.from_quat(snapshot["rotation"])
        self.grip, self.opening = snapshot["grip"],snapshot["opening"]
        self.start_pos = snapshot["grasp_origin"].copy()
        self.frames = [("hold",0.,d.qpos.copy(),{})]
        self.separating = {}
