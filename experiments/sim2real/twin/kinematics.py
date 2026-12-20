"""Kinematic and collision queries for a world populated only from estimates."""
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .geometry import corners, validate_pose
from .simulator import make_scene, tcp_pose


class Infeasible(RuntimeError):
    """No checked reference is available. The caller must not apply a partial solution."""


class ContactPolicy:
    """Allow table support and optionally finger contact on the selected item only."""
    def __init__(self, model, names):
        self.model = model
        self.names = {model.geom(k).id:k for k in names}
        self.table = model.geom("operation_table_sketch").id
        self.jaws = {i for i in range(model.ngeom)
                     if model.geom(i).name.startswith(("fixed_jaw_", "moving_jaw_"))}

    def check(self, d, grasp_target=None):
        for pair in d.contact.geom:
            i,j = map(int,pair)
            if j in self.names:
                i,j = j,i
            if i in self.names and (j == self.table or
                    (j in self.jaws and self.names[i] == grasp_target)):
                continue
            m = self.model
            a,b = [m.geom(k).name or m.body(m.geom_bodyid[k]).name for k in (i,j)]
            raise Infeasible(f"unexpected_contact {a} / {b}")


class World:
    """Separate untagged planning scene. Never receives the plant MjData."""
    def __init__(self, inventory, obstacles=(), *, setup=None):
        # Even the initial qpos of the planner must not leak plant object positions.
        objects = [dict(id=k, candidate=o["candidate"],size_m=o["size_m"],
                        center_m=[-5-i,0,0],yaw_deg=0)
                   for i,(k,o) in enumerate(inventory.items())]
        self.model = m = make_scene(objects,tagged=False,obstacles=obstacles,setup=setup)
        self.data = mj.MjData(m)
        self.limits = m.actuator_ctrlrange.copy()
        self.tip = m.site("tcp").id
        self.policy = ContactPolicy(m,inventory)
        self.joints = {k:self.data.joint(k+"_pose") for k in inventory}
        self.poses = {}
        self.offset = None
        self.held = None
        active = np.flatnonzero(m.geom_contype)
        self.arm = [g for g in active if m.body(m.geom_bodyid[g]).name.startswith(
            ("link0","gripper")) and m.body(m.geom_bodyid[g]).name != "link00"]
        self.environment = [g for g in active if m.geom_bodyid[g] == 0 or g in self.policy.names]
        self.obstacles = [m.geom(f"obstacle_{i}").id for i in range(len(obstacles))]
        self.vertices = {}
        self.hulls = {}
        for i in self.arm+list(self.policy.names):
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[i]
                start = m.mesh_vertadr[mid]
                self.vertices[i] = m.mesh_vert[start:start+m.mesh_vertnum[mid]].astype(float)
            elif m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
                self.vertices[i] = corners(2*m.geom_size[i])

    def support_plane(self, i, j):
        """Certify a lower bound by projecting all vertices onto the box face normals."""
        m,d = self.model,self.data
        if i not in self.vertices or m.geom_type[j] != mj.mjtGeom.mjGEOM_BOX:
            raise Infeasible("unresolved_clearance")
        xyz = self.vertices[i]@d.geom_xmat[i].reshape(3,3).T + d.geom_xpos[i]
        axes = d.geom_xmat[j].reshape(3,3)
        local = (xyz-d.geom_xpos[j])@axes
        sides = np.column_stack((local,-local))-np.tile(m.geom_size[j],2)
        axis = np.argmax(sides.min(axis=0))
        k = np.argmin(sides[:,axis])
        gap = sides[k,axis]
        normal = axes[:,axis%3] * (1 if axis<3 else -1)
        return gap,xyz[k],normal

    def separating_plane(self,i,j,proposal=None):
        """Verify oblique separation against every vertex, including edge-edge axes.

        A zero mj_geomDistance can accompany a nonzero witness segment. The segment
        is only a proposed direction. Its length is never used as a clearance.
        """
        m,d = self.model,self.data
        if i not in self.vertices or m.geom_type[j]!=mj.mjtGeom.mjGEOM_BOX:
            raise Infeasible("unsupported_clearance")
        R = d.geom_xmat[i].reshape(3,3)
        xyz = self.vertices[i]@R.T+d.geom_xpos[i]
        axes = d.geom_xmat[j].reshape(3,3)
        local = xyz-d.geom_xpos[j]

        def evaluate(normals):
            best = (-np.inf,None,None)
            for start in range(0,len(normals),128):
                ns = normals[start:start+128]
                norms = np.linalg.norm(ns,axis=1)
                valid = np.isfinite(norms)&(norms>1.e-10)
                if not valid.any():
                    continue
                ns = ns[valid]/norms[valid,None]
                proj = local@ns.T
                radius = np.abs(ns@axes)@m.geom_size[j]
                gap = proj.min(axis=0)-radius
                col = np.argmax(gap)
                if gap[col]>best[0]:
                    best = gap[col],xyz[np.argmin(proj[:,col])],ns[col].copy()
            return best

        if proposal is not None:
            trial = evaluate(np.array([proposal[:3]-proposal[3:],d.geom_xpos[i]-d.geom_xpos[j]]))
            if trial[0]>.006:
                return trial
        if i not in self.hulls:
            verts = self.vertices[i]
            hull = ConvexHull(verts)
            triangles = hull.simplices
            edges = np.c_[triangles.ravel(),np.roll(triangles,-1,axis=1).ravel()]
            a,b = np.unique(np.sort(edges,axis=1),axis=0).T
            self.hulls[i] = (hull.equations[:,:3].copy(),verts[a]-verts[b])
        normals,edges = self.hulls[i]
        cross = np.cross((edges@R.T)[:,None,:],axes.T[None,:,:]).reshape(-1,3)
        ns = np.vstack([axes.T,normals@R.T,cross])
        return evaluate(np.concatenate([ns,-ns]))

    def box_gap(self, i, j,proposal=None):
        gap,point,normal = self.support_plane(i,j)
        if gap<.006:
            gap,point,normal = self.separating_plane(i,j,proposal)
        if not gap > 0:
            raise Infeasible("unresolved_clearance")
        return gap,np.r_[point,point-gap*normal]

    def obstacle_cuts(self, sequence, margin=.008):
        """Cut a colliding candidate horizon using supporting planes of known boxes."""
        m,d = self.model,self.data
        moving = list(self.arm)
        if self.held:
            moving.append(m.geom(self.held).id)
        moving = np.asarray(moving)
        for step,qi in enumerate(sequence):
            self.set_scene(qi)
            for j in self.obstacles:
                nearby = np.linalg.norm(d.geom_xpos[moving]-d.geom_xpos[j],axis=1)
                relevant = moving[nearby < m.geom_rbound[moving]+m.geom_rbound[j]+margin]
                worst = {}
                for i in relevant:
                    gap,point,n = self.support_plane(i,j)
                    if gap > margin-.0005:
                        continue
                    link = m.site_bodyid[self.tip] if i in self.policy.names else m.geom_bodyid[i]
                    side = (link,int(np.argmax(abs(n))),int(np.sign(n.sum())))
                    if side not in worst or gap<worst[side][0]:
                        worst[side] = gap,point,n
                for (link,_,_),(gap,point,normal) in worst.items():
                    J = np.zeros((3,m.nv))
                    mj.mj_jac(m,d,J,None,point,link)
                    yield step,normal@J[:,:7],margin-gap

    def update(self, estimates, *, attached=None):
        if set(estimates) != set(self.joints):
            raise Infeasible("incomplete_inventory")
        self.held = attached
        self.offset = None
        for key,state in estimates.items():
            if (key != state.instance_id or state.T_base_object is None
                    or state.is_grasped != (attached == key)):
                raise Infeasible("inconsistent_world")
            self.poses[key] = validate_pose(state.T_base_object),np.asarray(state.velocity)
            if attached == key:
                self.offset = validate_pose(state.grasp_offset_T)

    def pose(self, q):
        d,m = self.data,self.model
        d.qpos[:7] = q
        mj.mj_fwdKinematics(m,d)
        return tcp_pose(d)

    def jacobian(self):
        p,r = np.zeros((2,3,self.model.nv))
        mj.mj_jacSite(self.model,self.data,p,r,self.tip)
        return np.vstack((p[:,:6],.1*r[:,:6]))

    def solve(self, goal, seed, grip):
        """Produce a nominal posture for the QP, never a command for the plant."""
        goal = validate_pose(goal)
        q = np.r_[seed[:6],grip]

        def error(joints):
            q[:6] = joints
            current = self.pose(q)
            dr = Rotation.from_matrix(current[:3,:3] @ goal[:3,:3].T).as_rotvec()
            return np.r_[current[:3,3]-goal[:3,3],.1*dr]

        low,high = self.limits[:6].T
        sol = least_squares(error,np.clip(q[:6],low,high),bounds=(low,high),
                            jac=lambda x:self.jacobian(),max_nfev=55,gtol=1.e-9)
        q[:6] = sol.x
        if np.linalg.norm(sol.fun[:3]) > .001 or np.linalg.norm(sol.fun[3:]) > .0015:
            raise Infeasible(f"unreachable {np.linalg.norm(sol.fun[:3])*1000:.2f}mm")
        return q

    def set_scene(self, q, ahead=0.):
        if len(self.poses) != len(self.joints):
            raise Infeasible("unregistered_obstacle")
        tcp = self.pose(q)
        for key,joint in self.joints.items():
            T,v = self.poses[key]
            if key == self.held:
                T = tcp @ self.offset
                joint.qpos[:3] = T[:3,3]
            else:
                joint.qpos[:3] = T[:3,3] + v*min(ahead,.25)
            joint.qpos[3:] = Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]
        mj.mj_fwdPosition(self.model,self.data)

    def clearances(self, q, grasp_target, *, margin=.006, activation=.09):
        """Linearize nearby link-environment distances about the current reference."""
        self.set_scene(q)
        m,d = self.model,self.data
        self.policy.check(d,grasp_target)
        lines = []
        # Keep one active plane per rigid-link / obstacle pair.
        moving = list(self.arm)
        if self.held:
            moving.append(m.geom(self.held).id)
        for j in self.environment:
            target = self.policy.names.get(j)
            if target and target == self.held:
                continue
            nearest = {}
            for i in moving:
                carrying = i in self.policy.names
                if carrying and j == self.policy.table:
                    continue  # object-table touch at pickup is expected
                if target and target == grasp_target and i in self.policy.jaws:
                    continue
                link = m.geom_bodyid[i]
                # J1 only yaws. Its height above the base plate is invariant.
                # The contact validator still checks it at every knot.
                if m.body(link).name == "link01" and m.geom(j).name == "base_table_sketch":
                    continue
                if np.linalg.norm(d.geom_xpos[i]-d.geom_xpos[j]) > m.geom_rbound[i]+m.geom_rbound[j]+activation:
                    continue
                pair = np.zeros(6)
                dist = mj.mj_geomDistance(m,d,i,j,activation,pair)
                if dist < activation and (dist<=0 or abs(np.linalg.norm(pair[:3]-pair[3:])-dist)>1.e-5):
                    dist,pair = self.box_gap(i,j,pair)
                if dist < activation and (link not in nearest or dist < nearest[link][0]):
                    nearest[link] = (dist,pair,carrying)
            for link,(dist,pair,carrying) in nearest.items():
                if dist <= .000001:
                    raise Infeasible("nonpositive_clearance")
                # Some low-profile objects require close jaw-table clearance.
                clearance = .001 if j == self.policy.table else margin
                normal = (pair[:3]-pair[3:])/dist
                jac = np.zeros((3,m.nv))
                mj.mj_jac(m,d,jac,None,pair[:3],m.site_bodyid[self.tip] if carrying else link)
                slope = normal @ jac[:,:7]
                obstacle_v = self.poses[target][1] if target else np.zeros(3)
                if np.linalg.norm(slope) > 1.e-5:
                    lines.append((slope,clearance-dist,normal@obstacle_v))
        return lines
