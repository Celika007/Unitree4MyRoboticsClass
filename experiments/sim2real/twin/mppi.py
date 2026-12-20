"""Sampling-based joint-velocity MPPI behind the same Goal/World interface as MPC.

The controller is intentionally coarse and fast: it samples joint-velocity
sequences, rolls them out through the kinematic planning model, scores TCP pose
error plus linearized clearance and joint limits, and returns the weighted mean
first step. Every returned first step is re-checked against the planning scene
and rate limits before it can reach the plant.
"""
import numpy as np

from .geometry import validate_pose
from .kinematics import Infeasible
from .mpc import Horizon, gate


class MPPI:
    """Sampling MPC (MPPI) over seven joint velocity channels."""

    name = "mppi"
    vmax = np.array([1.,1.,1.1,1.3,1.25,1.35,1.15])
    amax = np.array([2.8,2.8,3.,3.5,3.,3.5,3.5])
    min_sigma = .0015

    def __init__(self, world, *, step=.05, horizon=10, samples=64, temperature=.5, seed=0):
        if (horizon < 4 or step <= 0 or samples < 8 or temperature <= 0
                or not np.isfinite([step, temperature]).all() or horizon*step < .15):
            raise ValueError("MPPI 参数无效")
        self.world = world
        self.dt = float(step)
        self.n = int(horizon)
        self.samples = int(samples)
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(seed)
        self.previous = None
        self.previous_goal = None
        self.nominal = None
        self.config = dict(name=self.name, control_hz=round(1./self.dt, 6), dt=self.dt,
                           horizon=self.n, samples=self.samples, temperature=self.temperature)

    @staticmethod
    def _errors(T, goal):
        position = float(np.linalg.norm(T[:3, 3]-goal[:3, 3]))
        R = T[:3, :3] @ goal[:3, :3].T
        angle = float(np.arccos(np.clip((np.trace(R)-1.)*.5, -1., 1.)))
        return position, angle

    def _first_step(self, action, q, v, allowed):
        w = self.world
        low, high = w.limits[:, 0]+1e-7, w.limits[:, 1]-1e-7
        velocity = np.clip(action, -self.vmax, self.vmax)
        velocity = np.clip(velocity, v-self.amax*self.dt, v+self.amax*self.dt)
        p0 = np.clip(q+velocity*self.dt, low, high)
        velocity = (p0-q)/self.dt
        w.set_scene(p0)
        w.policy.check(w.data, allowed)
        sigma = float(np.linalg.svd(w.jacobian(), compute_uv=False)[-1])
        if sigma < self.min_sigma:
            raise Infeasible("singularity")
        return p0, velocity, sigma

    def solve(self, goal, states, now, q, v, encoder):
        reason = gate(goal.key, states, now, require_grasp=goal.require_grasp)
        if reason:
            raise Infeasible(reason)
        w = self.world
        state = states[goal.key[0]]
        w.update(states, attached=state.instance_id if state.is_grasped else None)
        q, v, encoder = [np.asarray(x, dtype=float) for x in (q, v, encoder)]
        if any(x.shape != (7,) or not np.isfinite(x).all() for x in (q, v, encoder)):
            raise Infeasible("invalid_feedback")
        if np.max(np.abs(q[:6]-encoder[:6])) > .15:
            raise Infeasible("servo_lag")
        if not w.limits[6, 0] <= goal.jaw <= w.limits[6, 1]:
            raise Infeasible("jaw_bounds")
        allowed = state.instance_id if goal.allow_touch else None
        target = validate_pose(goal.T_base_tcp)
        previous = self.previous_goal
        if (previous is None or previous.key != goal.key or
                np.max(np.abs(previous.T_base_tcp-target)) > 1e-7 or previous.jaw != goal.jaw):
            self.nominal = w.solve(target, q, goal.jaw)
            self.previous_goal = goal
            self.previous = None
        planes = w.clearances(q, allowed)
        sigma = float(np.linalg.svd(w.jacobian(), compute_uv=False)[-1])
        if sigma < self.min_sigma:
            raise Infeasible("singularity")

        # A stabilizing feedback sequence is the nominal mean. MPPI samples
        # around it instead of relying on a shifted previous plan, which keeps
        # long horizons from retaining stale velocity near the goal.
        gain = .30 if not goal.precision else .18
        feedback = np.clip((self.nominal-q)/self.dt*gain, -.5*self.vmax, .5*self.vmax)
        base = np.tile(feedback, (self.n, 1))
        if self.previous is not None:
            base = .5*base+.5*np.vstack([self.previous[1:], self.previous[-1:]])
        # Coarse exploration far from the goal, fine refinement near it. The
        # uncertainty shrinks with the measured pose error instead of using one
        # fixed covariance for both approach and settling.
        position_now, angle_now = self._errors(w.pose(q), target)
        ceiling = .45 if goal.precision else 1.
        factor = float(np.clip(max(position_now/.08, angle_now/.40), .04, ceiling))
        noise = self.rng.normal(size=(self.samples, self.n, 7))
        scale = .30*factor*np.sqrt(self.temperature/.5)*self.vmax
        scale[6] *= .6
        actions = np.clip(base[None]+noise*scale[None, None, :], -self.vmax, self.vmax)
        actions[0] = np.clip(base, -self.vmax, self.vmax)

        S = self.samples
        Q = np.repeat(q[None], S, axis=0)
        cost = np.zeros(S)
        previous_action = np.repeat(v[None], S, axis=0)
        low, high = w.limits[:, 0]+1e-7, w.limits[:, 1]-1e-7
        dv = self.amax*self.dt
        precision = 2.0 if goal.precision else 1.0
        for k in range(self.n):
            u = np.clip(actions[:, k], previous_action-dv, previous_action+dv)
            u = np.clip(u, -self.vmax, self.vmax)
            actions[:, k] = previous_action = u
            raw = Q+u*self.dt
            clipped = np.clip(raw, low, high)
            cost += 1e3*np.sum((raw-clipped)**2, axis=1)
            Q = clipped
            for s in range(S):
                position, angle = self._errors(w.pose(Q[s]), target)
                cost[s] += .35*((position/.035)**2+(angle/.18)**2)
                if k == self.n-1:
                    cost[s] += precision*((position/.012)**2+(angle/.06)**2)
                jaw = abs(Q[s, 6]-goal.jaw)
                cost[s] += (.5 if k < self.n-1 else 2.)*(jaw/.08)**2
            cost += .08*np.sum((u/self.vmax)**2, axis=1)
            shift = Q-q
            for slope, offset, approach in planes:
                required = offset+min((k+1)*self.dt, .25)*approach
                violation = np.maximum(0., required-shift@slope)
                cost += 5e3*violation**2

        if not np.isfinite(cost).any():
            raise Infeasible("mppi_cost")
        cost = np.where(np.isfinite(cost), cost, 1e12)
        best = float(cost.min())
        temperature = max(self.temperature*(.20+.80*factor), 1e-6)
        weights = np.exp(-(cost-best)/temperature)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0:
            mean = actions[int(cost.argmin())].copy()
        else:
            mean = np.tensordot(weights/total, actions, axes=(0, 0))
        self.previous = mean

        attempts = (mean[0], actions[int(cost.argmin()), 0], base[0], np.zeros(7))
        failure = "mppi_safety"
        for attempt in attempts:
            try:
                p0, velocity, sigma = self._first_step(attempt, q, v, allowed)
                break
            except Infeasible as exc:
                failure = str(exc)
        else:
            raise Infeasible(failure)
        positions = np.empty((self.n, 7))
        positions[0] = p0
        for k in range(1, self.n):
            step = np.clip(mean[k], -self.vmax, self.vmax)
            positions[k] = np.clip(positions[k-1]+step*self.dt, low, high)
        velocities = np.diff(np.vstack([q, positions]), axis=0)/self.dt
        return Horizon(positions, velocities, self.dt, sigma, len(planes), 1, best)
