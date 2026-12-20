"""Closed-loop simulation harness. State estimation only sees RGB, encoders and optional contact bits."""
from dataclasses import asdict
from time import perf_counter

import mujoco as mj
import numpy as np

from .control import build_controller
from .evaluate import jaw_box, save, stats
from .geometry import difference
from .kinematics import ContactPolicy, Infeasible, World
from .mpc import MPC, gate
from .objectives import boundaries, hover
from .simulator import STEP, jaw_contacts, tcp_pose
from .tracking import Gripper, Visibility


class Trial:
    def __init__(self, plant, registry, *, obstacles=(), tactile=True, blackout=None):
        self.plant = plant
        self.registry = registry
        self.world = World(registry.inventory,obstacles,setup=plant.setup)
        self.obstacles = obstacles
        self.phase_timeout = max(5., getattr(plant,"motion_end",0.)+4.)
        self.mpc = MPC(self.world)
        self.policy = ContactPolicy(plant.model,registry.inventory)
        self.tactile = tactile
        self.blackout = blackout
        self.reference = plant.data.ctrl.copy()
        self.rate = np.zeros(7)
        self.rows = []
        self.knots = []
        self.history = []
        self.sensor_rows = []
        self.horizons = []
        self.stop = None
        self.axis_costs = {}
        self.status = "unstarted"
        self.id = None
        self.axis = None
        self.start = float(plant.data.time)
        self._sample("start")

    @property
    def now(self):
        return round(self.plant.data.time-self.start,6)

    def _sample(self, phase):
        # Full state is recorded solely for post-run scoring and playback.
        self.history.append((self.now,phase,self.plant.data.qpos.copy()))

    def _contact(self):
        return {"fixed","moving"} <= jaw_contacts(self.plant.model,self.plant.data,self.id)

    def sense(self, phase):
        sim = self.plant
        mj.mj_forward(sim.model,sim.data)
        rgb = sim.image()
        if self.blackout and self.blackout[0] <= self.now < self.blackout[1]:
            rgb[:] = 0
        tcp = tcp_pose(sim.data)
        gripper = Gripper(tcp,jaw_box(sim.camera,tcp),closed=bool(sim.data.qpos[6]>-1.11),
                          dual_contact=self._contact() if self.tactile else None,
                          releasing=phase in ("release","separate","withdraw"))
        for k,track in self.registry.tracks.items():
            if track.state is None or track.state.visibility == Visibility.LOST:
                continue
            # An explicit supported-object assumption applies before finger closure only.
            target = k == self.id
            on_table = (not target or phase in ("above","clearance","contact","separate","withdraw")
                        or (phase=="closure" and not track.state.is_grasped))
            state,obs = track.observe(self.registry.frontend,rgb,self.now,
                                      gripper if target and (not on_table or phase=="closure") else None,
                                      support_z=self.registry.support_z if on_table else None,
                                      resting=on_table)
            self.sensor_rows.append(dict(phase=phase,window=obs.search_roi,markers=obs.ids,
                                         observed_by=obs.source,**state.record()))
        return rgb

    def _advance(self, phase, goal, q, v):
        sim = self.plant
        n = int(round(self.mpc.dt/STEP))
        for tick in range(1,n+1):
            sim.step(self.reference+(q-self.reference)*(tick/n))
            self.policy.check(sim.data,self.id if goal.allow_touch else None)
            if np.any(sim.data.qpos[:7]<self.world.limits[:,0]-.005) or np.any(
                    sim.data.qpos[:7]>self.world.limits[:,1]+.005):
                raise Infeasible("encoder_limit")
        mj.mj_forward(sim.model,sim.data)
        self.policy.check(sim.data,self.id if goal.allow_touch else None)
        self.reference = q.copy()
        self.rate = v.copy()
        self._sample(phase)

    def _score(self, phase, goal, horizon, elapsed):
        sim = self.plant
        tcp = tcp_pose(sim.data)
        pos,ang = difference(tcp,goal.T_base_tcp)
        state = self.registry.states[self.id]
        truth = sim.truth(self.id)
        propagated = state.T_base_object.copy()
        if state.is_grasped:
            propagated = tcp @ state.grasp_offset_T
        else:
            propagated[:3,3] += state.velocity*min(self.now-state.stamp,.2)
        self.rows.append(dict(t=self.now,phase=phase,stamp=state.stamp,
                              target=self.id,generation=state.generation,visibility=state.visibility,
                              is_grasped=state.is_grasped,contact=self._contact(),
                              T_goal=goal.T_base_tcp, T_tcp=tcp,
                              object_truth=truth,tracking_mm=1000*difference(state.T_base_object,truth)[0],
                              propagated_mm=1000*difference(propagated,truth)[0],
                              location_error_mm=1000*pos,angle_error_deg=np.rad2deg(ang),
                              q_ref=self.reference,q_measured=sim.data.qpos[:7].copy(),velocity=self.rate,
                              step_ms=elapsed*1000,sigma_min=horizon.sigma_min,
                              iterations=horizon.iterations,planes=horizon.constraints))
        return pos,ang

    def run(self, request, *, gesture=None, verbose=False):
        if self.status!="unstarted":
            raise ValueError("每次试验只接受一个新请求")
        decision = request.decision
        self.request = request
        if not decision.executable:
            self.status = decision.task
            return self.status
        if (request.keys != self.registry.keys or decision.instance_id not in self.registry.states or
                decision.instance_id not in {k for k,_ in request.keys}):
            self.status = "instance_changed"
            return self.status
        if decision.trigger != "now":
            if gesture is None or not gesture.consume(request):
                self.status = "await_gesture"
                return self.status
        try:
            self.mpc = build_controller(self.world, decision)
        except ValueError as exc:
            self.status = "invalid_controller"
            self.stop = dict(t=0., reason=str(exc), issued=0)
            return self.status
        self.controller = self.mpc.name
        self.id = decision.instance_id
        state = self.registry.states[self.id]
        self.origin = state.T_base_object.copy()
        self.size = self.registry.tracks[self.id].size
        self.status = "running"
        try:
            self._loop(request,verbose)
            self.status = "completed"
        except Infeasible as exc:
            self.status = str(exc)
            self.stop = dict(t=self.now,reason=self.status,issued=len(self.rows))
        return self.status

    def observe_after_stop(self, duration, *, resting):
        """Collect fresh evidence while holding, never reuse any part of the old plan."""
        if self.stop is None or self.status not in ("low_visibility","pose_timeout","ask","lost"):
            raise ValueError("仅用于视觉中断后的离线观测")
        sim = self.plant
        registry = self.registry
        before = registry.keys
        phase = self.rows[-1]["phase"] if self.rows else "above"
        lost_at = recovery = None
        for _ in range(round(duration/.1)):
            for _ in range(round(.1/STEP)):
                sim.step(self.reference)
                self.policy.check(sim.data,self.id if phase not in ("above","clearance") else None)
            rgb = self.sense(phase)
            if any(s.visibility==Visibility.LOST for s in registry.states.values()):
                if lost_at is None:
                    lost_at = self.now
                # Suppress repeated scans on empty frames. One explicit re-registration
                # attempt after usable RGB returns. No motion resumes after this call.
                if np.std(rgb) > 3.:
                    registry.register(rgb,self.now,resting=resting)
                    if not registry.failures:
                        recovery = self.now
                    break
            elif gate(self.request.key,registry.states,self.now) is None:
                recovery = self.now
                break
        self.stop.update(lost_at=lost_at,recovered_at=recovery,old_keys=before,
                         new_keys=registry.keys,stale_request=before!=registry.keys,
                         planned_steps_after_stop=len(self.rows)-self.stop["issued"])
        return self.stop

    def _choose_boundaries(self, d):
        """Check all terminal poses before the first step. Compare feasible swing axes."""
        states = self.registry.states
        w = self.world
        w.update(states)
        axes = ("y","x","z") if d.cycles and d.axis=="auto" else (d.axis if d.cycles else None,)
        feasible = []
        failure = "no_valid_endpoint"
        for axis in axes:
            plans = boundaries(d,states[self.id],self.size,self.reference[6],axis=axis)
            q = self.reference
            score = 0.
            try:
                for boundary in plans:
                    goal = boundary.goal
                    end = w.solve(goal.T_base_tcp,q,goal.jaw)
                    w.set_scene(end)
                    w.policy.check(w.data,self.id if goal.allow_touch else None)
                    sigma = np.linalg.svd(w.jacobian(),compute_uv=False)[-1]
                    if sigma<self.mpc.min_sigma:
                        raise Infeasible("singular_endpoint")
                    score += np.linalg.norm((end-q)/self.mpc.vmax)+.0005/sigma
                    q = end
            except Infeasible as exc:
                failure = "endpoint_"+str(exc)
                self.axis_costs[axis or "default"] = failure
                continue
            self.axis_costs[axis or "default"] = float(score)
            feasible.append((score,axis,plans))
        if not feasible:
            raise Infeasible(failure)
        _,self.axis,plans = min(feasible,key=lambda p:p[0])
        return plans

    def _loop(self, request, verbose):
        issue = gate(request.key,self.registry.states,self.now)
        if issue:
            raise Infeasible(issue)
        plans = self._choose_boundaries(request.decision)
        sim = self.plant
        for boundary in plans:
            phase = boundary.name
            start = self.now
            settled = 0
            while self.now-start < self.phase_timeout:
                if self.now > 0 and not (len(self.history)-1)%2:
                    self.sense(phase)
                states = self.registry.states
                if request.keys != self.registry.keys:
                    raise Infeasible("instance_changed")
                state = states[self.id]
                goal = boundary.goal
                issue = gate(request.key,states,self.now,require_grasp=goal.require_grasp)
                if issue is not None:
                    raise Infeasible(issue)
                if phase=="above":
                    goal = hover(state,self.size[2],goal.jaw)
                if phase in ("clearance","contact"):
                    drift,turn = difference(self.origin,state.T_base_object)
                    if drift>.007 or turn>.12:
                        raise Infeasible("target_moved")
                before = perf_counter()
                h = self.mpc.solve(goal,states,self.now,self.reference,self.rate,sim.data.qpos[:7])
                duration = perf_counter()-before
                self.horizons.append(h.positions)
                self._advance(phase,goal,h.positions[0],h.velocities[0])
                pos,ang = self._score(phase,goal,h,duration)
                steady = np.max(np.abs(self.rate)) < .025
                close = pos < (.007 if goal.require_grasp else .004) and ang < .035
                if (phase=="above" and hasattr(sim,"motion_end")
                        and self.now < sim.motion_end):
                    # Keep tracking through the whole scripted table motion.
                    close = False
                if phase=="closure":
                    # The payload resists the position servo. Resolve contact by
                    # attachment evidence and measured jaw settling, not free-space IK.
                    close = (state.is_grasped and state.grasp_confidence >= .72
                             and abs(sim.data.qvel[6])<.04 and pos<min(self.size[:2])*.25
                             and ang<.05)
                    if self.now-start>2.3 and not state.is_grasped:
                        raise Infeasible("ask_grasp")
                grip = (goal.require_grasp or phase=="closure" or
                        abs(sim.data.qpos[6]-goal.jaw)<.03)
                settled = settled+1 if steady and close and grip else 0
                if settled*self.mpc.dt >= boundary.dwell+.05-1e-6:
                    if phase=="release" and state.is_grasped:
                        raise Infeasible("release_uncertain")
                    if verbose:
                        print(f"{self.now:.2f} {phase} {pos*1000:.2f} mm",flush=True)
                    self.knots.append(dict(phase=phase,t=self.now,tcp_error_mm=pos*1000))
                    break
            else:
                raise Infeasible("timeout_"+phase)

    def report(self):
        rows = self.rows
        velocities = np.vstack([np.zeros(7),*[r["velocity"] for r in rows]])
        states = self.registry.states
        report = dict(status=self.status,request=asdict(self.request),tactile_proxy=self.tactile,
                      stop=self.stop,obstacles=self.obstacles,setup=self.plant.setup,
                      blackout=self.blackout,id=self.id,simulated_s=self.now,completed=self.knots,
                      axis=self.axis,axis_costs=self.axis_costs,steps=len(rows),dt=self.mpc.dt,horizon=self.mpc.n,
                      controller=self.mpc.name,controller_config=self.mpc.config,
                      global_scans=self.registry.frontend.full_scans,
                      local_scans=self.registry.frontend.local_scans,
                      scale_retries=self.registry.frontend.scale_retries,
                      scale_recoveries=self.registry.frontend.scale_recoveries,
                      interior_recoveries=self.registry.frontend.interior_recoveries,
                      states={k:v.record() for k,v in states.items()},
                      qp_and_validation_ms=stats([r["step_ms"] for r in rows]),physical_success=False,
                      propagated_mm=stats([r["propagated_mm"] for r in rows]))
        if rows:
            carried = [r for r in rows if r["phase"]=="lift" or r["phase"]=="presentation"
                       or r["phase"].startswith("cycle_")]
            first = self.history[0][-1]
            adr = self.plant.model.jnt_qposadr[self.plant.model.joint(self.id+"_pose").id]
            origin = first[adr:adr+3]
            heights = [1000*(r["object_truth"][2,3]-origin[2]) for r in rows]
            measured = np.array([r["q_measured"] for r in rows])
            tracking = [r["tracking_mm"] for r in carried]
            report.update(max_velocity_ratio=np.max(np.abs(velocities)/self.mpc.vmax),
                max_acceleration_ratio=np.max(np.abs(np.diff(velocities,axis=0))/self.mpc.dt/self.mpc.amax),
                min_sigma=min(r["sigma_min"] for r in rows),peak_rise_mm=max(0.,max(heights)),
                held_tracking_mm=stats(tracking),held_propagated_mm=stats([r["propagated_mm"] for r in carried]),
                max_arm_servo_lag_rad=np.max(np.abs(
                    measured[:,:6]-np.array([r["q_ref"][:6] for r in rows]))),
                final_rise_mm=heights[-1],final_tcp_error_mm=rows[-1]["location_error_mm"],
                carried_samples=len(carried),bilateral_samples=sum(r["contact"] for r in carried),
                final_displacement_mm=1000*np.linalg.norm(rows[-1]["object_truth"][:3,3]-origin),
                peak_to_peak_mm=[])
            if self.axis:
                for i in range(self.request.decision.cycles):
                    values = [r["object_truth"]["xyz".index(self.axis),3] for r in rows
                              if r["phase"].startswith(f"cycle_{i+1}_")]
                    if values:
                        report["peak_to_peak_mm"].append(1000*np.ptp(values))
            decision = self.request.decision
            if decision.task=="above":
                tip = rows[-1]["T_tcp"][:3,3]
                desired = rows[-1]["object_truth"][:3,3]+[0,0,self.size[2]/2+.08]
                report["hover_error_mm"] = 1000*np.linalg.norm(tip-desired)
                physical = report["hover_error_mm"]<5 and not any(r["contact"] for r in rows)
            else:
                physical = (len(carried)>0 and all(r["contact"] for r in carried)
                            and report["peak_rise_mm"]>80
                            and len(report["peak_to_peak_mm"])==decision.cycles
                            and all(28<v<45 for v in report["peak_to_peak_mm"]))
                if decision.task=="restore":
                    physical &= (not rows[-1]["contact"] and report["final_displacement_mm"]<10.)
                else:
                    physical &= heights[-1]>80.
            report["physical_success"] = bool(physical and self.status=="completed")
        return report

    def save(self, path):
        path.parent.mkdir(parents=True,exist_ok=True)
        report = self.report()
        save(path.with_suffix(".json"),report)
        save(path.with_name(path.name+"-trace.json"),dict(sensor=self.sensor_rows,control=self.rows))
        ts,phases,frames = zip(*self.history)
        np.savez_compressed(path.with_suffix(".npz"),t=ts,phases=phases,qpos=frames,horizons=self.horizons)
        return report
