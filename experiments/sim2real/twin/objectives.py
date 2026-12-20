"""Translate object-level outcomes into terminal constraints for a single optimizer."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import transform
from .kinematics import Infeasible
from .mpc import Goal


@dataclass(frozen=True)
class Boundary:
    name: str
    goal: Goal
    dwell: float = .10


def hover(state, height, jaw):
    # Short prediction of a moving target, bounded to one control interval.
    p = state.T_base_object[:3,3]+.05*state.velocity + [0,0,height/2+.08]
    R = Rotation.from_euler("z",np.arctan2(p[1],p[0]))
    return Goal(state.key,transform(p,R),jaw)


def finger_frame(T, size):
    """Geometric grasp prior for the two measured cuboids and asymmetric Z1 jaws."""
    x,y,z = size
    wide = not np.isclose(x,y)
    if z > .065 or min(x,y) > .071 or T[2,2]<.98:
        raise Infeasible("unsupported_grasp_geometry")
    p = T[:3,3].copy()
    azimuth = np.arctan2(p[1],p[0])
    yaw = np.arctan2(T[1,0],T[0,0]) + (np.pi/2 if x>y else 0.)
    period = np.pi if wide else np.pi/2
    yaw += round((azimuth-yaw)/period)*period
    pitch = .32 if wide else 0.
    roll = -np.copysign(.32,np.sin(yaw-azimuth)) if wide else 0.
    p[:2] += ((.017 if wide else .019)-min(x,y)/2)*np.array([np.cos(yaw),np.sin(yaw)])
    p[2] += (.022 if wide else .024)-z/2
    return transform(p,Rotation.from_euler("ZYX",[yaw,pitch,roll])),(-.80 if wide else -.59)


def shift(T, delta):
    result = T.copy()
    result[:3,3] += delta
    return result


def boundaries(decision, state, size, jaw, *, axis=None):
    """Specify contact-mode transitions and terminal poses, never joint trajectories."""
    if not decision.executable or state.instance_id != decision.instance_id:
        raise Infeasible("unbound_goal")
    if decision.task=="above":
        return [Boundary("above",hover(state,size[2],jaw))]
    contact,closed = finger_frame(state.T_base_object,size)
    clearance = shift(contact,[0.,0.,.13])
    approach = Goal(state.key,clearance,-1.14)
    touch = Goal(state.key,contact,-1.14,allow_touch=True,precision=True)
    bound = Goal(state.key,clearance,closed,allow_touch=True,require_grasp=True,precision=True)
    constraints = [Boundary("clearance",approach),Boundary("contact",touch),
                   Boundary("closure",replace(touch,jaw=closed),.20),Boundary("lift",bound)]
    if decision.cycles:
        direction = decision.axis if decision.axis!="auto" else axis or "y"
        delta = np.eye(3)["xyz".index(direction)]*.018
        for cycle in range(decision.cycles):
            for sign in (1,-1,0):
                goal = replace(bound,T_base_tcp=shift(clearance,delta*sign))
                constraints.append(Boundary(f"cycle_{cycle+1}_{sign:+}",goal,.0))
    if decision.task=="present":
        station = clearance.copy()
        station[:3,3] = [.335,.005,.11]
        constraints.append(Boundary("presentation",replace(bound,T_base_tcp=station),.20))
    elif decision.task=="restore":
        # The stationary finger can remain against a short cube after release.
        # Request lateral clearance along the jaw normal before lifting the wrist.
        gap = -contact[:3,0]*.012 if np.isclose(size[0],size[1]) else np.zeros(3)
        constraints += [Boundary("return",replace(bound,T_base_tcp=contact)),
                        Boundary("release",touch,.20)]
        if np.any(gap):
            constraints.append(Boundary("separate",replace(touch,T_base_tcp=shift(contact,gap))))
        constraints.append(Boundary("withdraw",replace(approach,T_base_tcp=shift(clearance,gap),
                                                       allow_touch=True,precision=True)))
    return constraints
