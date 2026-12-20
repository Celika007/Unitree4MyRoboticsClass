"""Constrained path-speed MPC for empty, operator-reviewed Z1 approaches.

Keep the checked joint curve q(s) fixed. The decision variable is ds/dt, where
s is nominal path time. Only the first interval leaves the optimizer. No socket,
simulation, joint torque or gripper command is used by this module.
"""
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from .mpc import horizon_matrices, osqp_backend
from .payload import arm_chain, tcp_from_encoders
import protections


# Real Z1 servos show ~0.6-0.8 deg (5-6 mm) steady following error on J3.
# The old 5.2 mm lead budget froze the reference on that lag, which then
# tripped the stall timer. Keep a usable margin above normal servo error.
LEAD_MM = 25.
HARD_MM = 35.
HARD_DEG = 8.
SOFT_LEAD_MM = 10.
_CORNERS = (np.arange(64)[:,None] >> np.arange(6)) & 1


class JointLead:
    """Bound TCP lead as the six axes reach a reference at different times.

    For monotone, independent catch-up, the residual joint error is in a box.
    A linear TCP displacement has maximum norm at one of its 64 corners.
    For a link of length L, partial second derivatives w.r.t. pairs of
    upstream angles have norm <= L (unit revolute axes). Integrating from
    the measured configuration bounds its remainder by L*sum(|dq|)^2/2.
    Recompute from every measurement. This does not predict overshoot.
    """
    def __init__(self, measured, position_mm=None):
        q = np.asarray(measured,dtype=float)
        if q.shape!=(7,) or not np.isfinite(q).all():
            raise ValueError("缺少有效的七轴实测角")
        self.q = q[:6].copy()
        tip = (tcp_from_encoders(q)[:3,3] if position_mm is None else
               np.asarray(position_mm,dtype=float)*.001)
        if tip.shape!=(3,) or not np.isfinite(tip).all():
            raise ValueError("缺少有效的末端位置")
        joints,tool = arm_chain()
        frame = np.eye(4)
        jacobian = []
        for (origin,axis),angle in zip(joints,self.q):
            frame = frame @ origin
            jacobian.append(np.cross(frame[:3,:3] @ axis,tip-frame[:3,3]))
            frame[:3,:3] = frame[:3,:3] @ Rotation.from_rotvec(axis*angle).as_matrix()
        self.jac_mm = np.array(jacobian)*1000.
        offsets = [origin[:3,3] for origin,_ in joints[1:]]+[tool[:3,3]]
        self.length_mm = np.linalg.norm(offsets,axis=1)*1000.

    def bound_mm(self, target):
        delta = np.asarray(target,dtype=float)[:6]-self.q
        if delta.shape!=(6,) or not np.isfinite(delta).all():
            raise ValueError("关节参考角无效")
        residual = (_CORNERS*delta) @ self.jac_mm
        remainder = .5*self.length_mm @ (np.cumsum(abs(delta))**2)
        return float(np.linalg.norm(residual,axis=1).max()+remainder)


class PathMPC:
    n = 12
    step = .05
    cruise = .90
    slew = 2.0
    # q(s) is retimed for 4 deg/s, 12 deg/s², 8 mm/s before it reaches us.
    # The nominal slope/curvature budget is 4*1.45 + 12*.70² < 12 deg/s².

    def __init__(self):
        self.backend = osqp_backend()
        self.I,self.L,self.D = horizon_matrices(self.n,1,self.step)
        self.reset()

    def reset(self):
        self.rate = 0.
        self.previous = None
        self.measured = None
        self.velocity = np.zeros(3)

    def _velocity(self, position, dt):
        if self.measured is not None:
            velocity = (position-self.measured)/dt
            # Estimate translation from encoders, not a single noisy speed packet.
            self.velocity += (1.-np.exp(-dt/.12))*(velocity-self.velocity)
        self.measured = position.copy()

    def solve(self, stage, elapsed, dt, position_mm, reference_mm, command_mm, joint_gap_deg,
              *, envelope_mm=0.):
        """Predict along-track and lateral errors against a local path linearization.

        Positions are in base-frame mm. Velocity persistence decays over the
        horizon. The first move must fit even if the arm stops at the observation.
        """
        start = perf_counter()
        if not (0.<dt<=self.step and 0.<=elapsed<stage.duration and
                np.isfinite([elapsed,dt,joint_gap_deg,envelope_mm]).all() and
                joint_gap_deg>=0 and envelope_mm>=0):
            raise ValueError("MPC 时间或反馈无效")
        points = np.array([position_mm,reference_mm,command_mm],float)
        if points.shape!=(3,3) or not np.isfinite(points).all():
            raise ValueError("MPC 缺少有限的末端反馈")
        actual,reference,command = points
        self._velocity(actual,dt)
        gap = reference-actual
        lead = max(np.linalg.norm(gap),np.linalg.norm(command-actual))
        if protections.ENFORCE_STALL_STOP and (lead>HARD_MM or joint_gap_deg>HARD_DEG):
            raise ValueError("MPC 跟踪偏差过大")
        # A large prediction slows the path clock. It is not a measured fault.
        lead = max(lead,envelope_mm)
        # A variable first interval avoids advancing by 50 ms on a 20 ms tick.
        L = self.L.copy()
        L[:,0] = dt
        times = L.sum(axis=1)
        nominal = elapsed + self.cruise*np.r_[0.,times[:-1]]
        indices = np.clip(np.searchsorted(stage.timing,nominal,side="right")-1,0,len(stage.timing)-2)
        spans = stage.timing[indices+1]-stage.timing[indices]
        slopes = (stage.xyz[indices+1]-stage.xyz[indices])*1000/spans[:,None]
        tangent = slopes[0]/max(1.e-9,np.linalg.norm(slopes[0]))
        along = float(tangent@gap)
        cross = float(np.linalg.norm(gap-tangent*along))
        # Local constant-direction approximation. Reward progress along the
        # path. Penalize lateral error more strongly than ordinary servo lag.
        normal = np.eye(3)-np.outer(tangent,tangent)
        W = np.eye(3)/3.**2 + normal*(1./1.5**2-1./3.**2)
        B = L[:,None,:]*slopes.T[None,:,:]
        speed = np.clip(self.velocity@tangent,0.,8.)
        travel = .2*(1.-np.exp(-times/.2))*speed
        travel[0] = 0.
        bias = gap-travel[:,None]*tangent
        if not protections.ENFORCE_STALL_STOP:
            # Ignore along-path lag in the cost: keep the path clock advancing
            # at cruise even if a real axis (e.g. J3) is still catching up.
            bias = bias-tangent*(bias@tangent)[:,None]
        Bw = B.reshape(-1,self.n)
        Q = np.kron(self.I,W)
        v0 = np.zeros(self.n)
        v0[0] = self.rate
        # Reward cumulative progress at every node, so an active horizon
        # bound cannot keep pushing all travel into the last (unused) move.
        # Lateral deviations carry a higher speed cost than along-path lag.
        if protections.ENFORCE_STALL_STOP:
            speed_cost = 4. + (cross/1.5)**2 + (max(0.,along)/2.5)**2
            speed_cost += 4.*max(0.,lead-SOFT_LEAD_MM)**2
        else:
            speed_cost = 4.
        P = Bw.T@Q@Bw + speed_cost*self.I + 2.*self.D.T@self.D
        g = Bw.T@Q@bias.ravel() - 4.*self.cruise - 2.*self.D.T@v0 - 5.*L.sum(axis=0)

        # Constrain all predicted cumulative advances. Keep a rest point in
        # the horizon, even during acceleration. Never request backward travel.
        remaining = stage.duration-elapsed
        budget = np.full(self.n,remaining)
        if protections.ENFORCE_STALL_STOP:
            budget = np.minimum(budget,np.maximum(0.,LEAD_MM-lead+travel)/8.)
            budget = np.minimum(budget,max(0.,HARD_DEG-joint_gap_deg)/4.)
        ramp = self.slew*np.r_[dt,np.full(self.n-1,self.step)]
        brake = np.maximum(0.,self.rate-np.cumsum(ramp))
        # If a new observation leaves too little braking room, braking takes
        # precedence over smooth deceleration. Rising slew is always bounded.
        down = v0-ramp
        if np.any(L@brake>budget):
            down[0] = 0.
        # Nonnegative rates already imply forward-only progress. With a
        # nondecreasing budget, only the last row of each plateau is binding.
        # Remove redundant rows so the active set remains well conditioned at
        # the endpoint. Scale integrated time to units of one nominal step.
        binding = np.r_[budget[1:]>budget[:-1]+1.e-12,True]
        A = np.vstack([self.I,L[binding]/self.step,self.D])
        lower = np.r_[np.zeros(self.n),np.full(binding.sum(),-np.inf),down]
        upper = np.r_[np.full(self.n-1,self.cruise),0.,budget[binding]/self.step,v0+ramp]
        try:
            solver = self.backend.OSQP()
            solver.setup(P=sparse.csc_matrix(np.triu(P)),q=g,A=sparse.csc_matrix(A),
                         l=lower,u=upper,verbose=False,eps_abs=1.e-6,eps_rel=1.e-6,
                         rho=2.,adaptive_rho_interval=25,max_iter=3000,polishing=True)
            if self.previous is not None:
                solver.warm_start(x=np.r_[self.previous[1:],0.])
            result = solver.solve(raise_error=False)
        except self.backend.interface.OSQPException as exc:
            raise RuntimeError("路径 MPC 求解器异常") from exc
        if result.info.status!="solved" or result.x is None or not np.isfinite(result.x).all():
            raise RuntimeError("路径 MPC 未收敛，"+result.info.status)
        bounds = A@result.x
        if np.any(bounds>upper+1.e-5) or np.any(bounds<lower-1.e-5):
            raise RuntimeError("路径 MPC 解越界")
        rates = np.clip(result.x,0.,self.cruise)
        self.previous = rates
        self.rate = min(float(rates[0]),float(budget[0]/dt),self.rate+self.slew*dt)
        if self.rate<1.e-6:
            self.rate = 0.
        advance = min(remaining,self.rate*dt)
        # Quantize a sub-micron remainder to the exact endpoint. Never mark
        # the motion complete here: that requires a settled encoder reading.
        if remaining-advance<=1.e-5 and budget[0]>=remaining:
            advance = remaining
            self.rate = advance/dt
        info = dict(controller="path_mpc",horizon=self.n,step_s=self.step,
                    along_mm=round(along,3),cross_mm=round(cross,3),
                    envelope_mm=round(float(envelope_mm),3),
                    observed_mm_s=round(float(speed),3),rate=round(self.rate,4),
                    horizon_advance_s=round(float((L@rates)[-1]),5),
                    iterations=int(result.info.iter),solve_ms=round((perf_counter()-start)*1000,3))
        return advance,info

    def limit_advance(self, stage, elapsed, dt, advance, lead):
        """Shorten only this interval on the checked curve, preserving MPC history."""
        if not protections.ENFORCE_STALL_STOP:
            return advance
        if advance<=0. or lead.bound_mm(stage.at(elapsed+advance))<=LEAD_MM:
            return advance
        lo,hi = 0.,advance
        for _ in range(12):
            mid = (lo+hi)*.5
            if lead.bound_mm(stage.at(elapsed+mid))<=LEAD_MM:
                lo = mid
            else:
                hi = mid
        self.rate = lo/dt
        return lo
