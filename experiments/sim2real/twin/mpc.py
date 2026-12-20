"""Finite-horizon joint-velocity MPC with nonlinear MuJoCo rollout checks.

The trajectory is a sampled reference, not a torque solution. At most one
interval is consumed before re-estimating the world and solving again.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from .geometry import validate_pose
from .kinematics import Infeasible
from .tracking import Visibility


def osqp_backend():
    """Use the same solver installation as qwen_twin.sh, without changing OpenCV."""
    try:
        import osqp
    except ModuleNotFoundError as exc:
        if exc.name != "osqp":
            raise
        extras = Path(os.environ.get("Z1_TWIN_EXTRAS",Path.home()/".local/share/z1-twin/extras"))
        if not (extras/"osqp").is_dir():
            raise RuntimeError("未找到 OSQP，先运行 ./qwen_twin.sh --setup") from exc
        sys.path.append(str(extras))
        try:
            import osqp
        finally:
            sys.path.remove(str(extras))
    return osqp


def horizon_matrices(horizon, channels, step):
    """Stacked rate, integrated displacement and first-difference operators."""
    I = np.eye(horizon*channels)
    L = np.kron(np.tril(np.ones((horizon,horizon)))*step,np.eye(channels))
    return I,L,I-np.eye(horizon*channels,k=-channels)


@dataclass(frozen=True)
class Goal:
    key: tuple
    T_base_tcp: np.ndarray
    jaw: float
    allow_touch: bool = False
    require_grasp: bool = False
    precision: bool = False


@dataclass(frozen=True)
class Horizon:
    positions: np.ndarray
    velocities: np.ndarray
    step: float
    sigma_min: float
    constraints: int
    iterations: int
    objective: float


def gate(key, states, now, *, require_grasp=False, max_age=.16):
    """A newer registration cannot authorize the continuation of an old motion."""
    if (not isinstance(key,tuple) or len(key)!=2 or key[0] not in states or
            states[key[0]] is None or states[key[0]].key != key):
        return "instance_changed"
    for name,s in states.items():
        if s is None:
            return "lost"
        if s.visibility == Visibility.LOST or s.T_base_object is None:
            return s.alarm or "lost"
        if (name != s.instance_id or not np.isfinite([now,s.stamp,s.pose_age,max_age]).all()
                or s.pose_age < 0 or not 0 <= now-s.stamp <= max_age or not 0 <= s.confidence <= 1
                or np.shape(s.velocity)!=(3,) or not np.isfinite(s.velocity).all()):
            return "stale_state"
        if s.visibility not in (Visibility.HIGH,Visibility.PARTIAL,Visibility.SEVERE):
            return "low_visibility"
        try:
            validate_pose(s.T_base_object)
            if s.is_grasped:
                validate_pose(s.grasp_offset_T)
        except (TypeError,ValueError):
            return "grasp_uncertain" if s.is_grasped else "stale_state"
        if s.ask or s.alarm:
            return "ask"
        # Simulation timestamps are floats. Exactly three 100 ms intervals are admissible.
        if s.visibility == Visibility.SEVERE or s.confidence < .50 or s.pose_age > .3+1e-9:
            return "low_visibility"
        if s.is_grasped and (s.key != key or not .65 <= s.grasp_confidence <= 1):
            return "grasp_uncertain"
    if require_grasp and not states[key[0]].is_grasped:
        return "not_grasped"
    return None


class MPC:
    """Optimize seven reference channels, including aperture, in radians."""
    name = "mpc"
    vmax = np.array([1.,1.,1.1,1.3,1.25,1.35,1.15])
    amax = np.array([2.8,2.8,3.,3.5,3.,3.5,3.5])
    min_sigma = .0015

    def __init__(self, world, *, step=.05, horizon=12):
        self.osqp = osqp_backend()
        self.world = world
        self.n = horizon
        self.dt = step
        if horizon < 3 or step <= 0 or step*horizon < .5:
            raise ValueError("预测域不足以减速至停止")
        self.times = np.arange(1,horizon+1)*step
        self.I,self.L,self.D = horizon_matrices(horizon,7,step)
        self.config = dict(name=self.name, control_hz=round(1./step, 6), dt=step, horizon=horizon)
        self.terminal = self.I[-7:]
        self.previous = None
        self.previous_goal = None
        self.nominal = None

    def validate(self, positions, q, v, allowed):
        w = self.world
        if (positions.shape != (self.n,7) or not np.isfinite(positions).all()
                or np.any(positions<w.limits[:,0]-1e-7) or np.any(positions>w.limits[:,1]+1e-7)):
            raise Infeasible("joint_bounds")
        velocities = np.diff(np.vstack([q,positions]),axis=0)/self.dt
        accelerations = np.diff(np.vstack([v,velocities]),axis=0)/self.dt
        if (np.any(np.abs(velocities)>self.vmax+1e-5) or
                np.any(np.abs(accelerations)>self.amax+1e-4)
                or np.max(np.abs(velocities[-1])) > 1e-4):
            raise Infeasible("rate_bounds")
        sigma = np.inf
        for qi,t in zip(positions,self.times):
            w.set_scene(qi,t)
            w.policy.check(w.data,allowed)
            sigma = min(sigma,np.linalg.svd(w.jacobian(),compute_uv=False)[-1])
        if sigma < self.min_sigma:
            raise Infeasible("singularity")
        return velocities,float(sigma)

    def solve(self, goal, states, now, q, v, encoder):
        reason = gate(goal.key,states,now,require_grasp=goal.require_grasp)
        if reason:
            raise Infeasible(reason)
        w = self.world
        state = states[goal.key[0]]
        w.update(states,attached=state.instance_id if state.is_grasped else None)
        q,v,encoder = [np.asarray(x,dtype=float) for x in (q,v,encoder)]
        if any(x.shape != (7,) or not np.isfinite(x).all() for x in (q,v,encoder)):
            raise Infeasible("invalid_feedback")
        if np.max(np.abs(q[:6]-encoder[:6])) > .15:
            raise Infeasible("servo_lag")
        if not w.limits[6,0] <= goal.jaw <= w.limits[6,1]:
            raise Infeasible("jaw_bounds")
        allowed = state.instance_id if goal.allow_touch else None
        T = validate_pose(goal.T_base_tcp)
        previous = self.previous_goal
        if (previous is None or previous.key != goal.key or
                np.max(np.abs(previous.T_base_tcp-T))>1e-7 or previous.jaw != goal.jaw):
            self.nominal = w.solve(T,q,goal.jaw)
            self.previous_goal = goal
        planes = w.clearances(q,allowed)
        J = w.jacobian()
        _,s,Vt = np.linalg.svd(J,full_matrices=False)
        if s[-1] < self.min_sigma:
            raise Infeasible("singularity")
        # Penalize motions in ill-conditioned singular directions (damped inverse).
        R = np.eye(7)*.011
        R[:6,:6] += .006*Vt.T@np.diag((.035/s)**2)@Vt
        # Favour TCP error over joint error in the vicinity of the goal.
        W = np.diag([1.,1.,1.,1.,1.,1.,1.])
        W[:6,:6] += (6. if goal.precision else 1.)*J.T@J
        weights = np.ones(self.n)
        weights[-1] = 3.
        Q = np.kron(np.diag(weights),W)
        dv0 = np.r_[v,np.zeros(7*(self.n-1))]
        reference = np.tile(self.nominal-q,self.n)
        # P and g define 0.5 u'Pu + g'u for u = [v_1,...,v_N].
        P = self.L.T@Q@self.L + np.kron(np.eye(self.n),R) + .025*self.D.T@self.D
        g = -self.L.T@Q@reference - .025*self.D.T@dv0
        A = [self.I,self.L,self.D,self.terminal]
        max_v = np.tile(self.vmax*(.43 if goal.precision else 1.)-1e-4,self.n)
        dv = np.tile((self.amax-.001)*self.dt,self.n)
        lower = [-max_v,np.tile(w.limits[:,0]+.0001-q,self.n),dv0-dv,np.zeros(7)]
        upper = [max_v,np.tile(w.limits[:,1]-.0001-q,self.n),dv0+dv,np.zeros(7)]
        for slope,offset,approach in planes:
            A.append(np.kron(np.eye(self.n),slope)@self.L)
            lower.append(offset+np.minimum(self.times,.25)*approach)
            upper.append(np.full(self.n,np.inf))
        warm = None if self.previous is None else np.r_[self.previous[7:],np.zeros(7)]
        total_iterations = 0
        for _ in range(6):
            solver = self.osqp.OSQP()
            solver.setup(P=sparse.csc_matrix(np.triu(P)), q=g, A=sparse.csc_matrix(np.vstack(A)),
                         l=np.concatenate(lower), u=np.concatenate(upper),verbose=False,
                         eps_abs=1e-6,eps_rel=1e-6,polishing=True,max_iter=30000)
            if warm is not None:
                solver.warm_start(x=warm)
            result = solver.solve(raise_error=False)
            if result.info.status != "solved" or result.x is None:
                raise Infeasible("qp_"+result.info.status.replace(" ","_"))
            total_iterations += result.info.iter
            warm = result.x
            positions = q + (self.L@result.x).reshape(-1,7)
            cuts = list(w.obstacle_cuts(positions)) if w.obstacles else []
            if not cuts:
                break
            for idx,slope,correction in cuts:
                A.append((slope@self.L[7*idx:7*idx+7])[None,:])
                lower.append([correction + slope@(positions[idx]-q)])
                upper.append([np.inf])
        else:
            raise Infeasible("clearance_not_converged")
        velocities,sigma = self.validate(positions,q,v,allowed)
        self.previous = result.x
        return Horizon(positions,velocities,self.dt,sigma,len(A)-4,total_iterations,result.info.obj_val)
