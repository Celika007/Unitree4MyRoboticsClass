"""Calibrated oblique RGB camera. Blobs are projected to their known top plane."""
import mujoco as mj
import numpy as np


class Camera:
    def __init__(self, model):
        self.model = model
        self.blue_green_ratio = .32 if mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "drop_zone")>=0 else .5
        self.renderer = mj.Renderer(model, height=160, width=224)

    def observe_cube(self, d, z, camera="observer"):
        self.renderer.update_scene(d, camera=camera)
        image = self.renderer.render()
        r, g, b = image.astype(float).transpose(2, 0, 1)
        mask = (r > 58) & (r > 2.1*g) & (r > 2.1*b)
        return self.project(d, mask, z, camera), int(mask.sum())

    def observe(self, d, z):
        xy, _ = self.observe_cube(d, z)
        return xy

    def observe_carrier(self, d):
        self.renderer.update_scene(d, camera="observer")
        r,g,b = self.renderer.render().astype(float).transpose(2,0,1)
        xy = self.project(d, (g>70)&(b>70)&(r<.20*g)&(abs(g-b)<.18*g), .3175)
        return None if xy is None else xy-np.array([.043,-.025])

    def observe_tee(self, d, camera="observer"):
        self.renderer.update_scene(d, camera=camera)
        r, g, b = self.renderer.render().astype(float).transpose(2, 0, 1)
        tail = self.project(d, (r>60)&(b>60)&(g<.45*r)&(g<.45*b), .3166, camera)
        front = self.project(d, (b>70)&(r<.4*b)&(g<self.blue_green_ratio*b), .3166, camera)
        if tail is None or front is None:
            return None
        vector = front-tail
        if not .035 < np.linalg.norm(vector) < .060:
            return None
        return np.r_[tail+(.026/.047)*vector, np.arctan2(vector[1],vector[0])]

    def project(self, d, mask, z, camera="observer"):
        v, u = np.nonzero(mask)
        if len(v) < 4:
            return None
        h, w = mask.shape
        index = self.model.camera(camera).id
        f = .5*h / np.tan(np.deg2rad(self.model.cam_fovy[index]/2))
        ray = np.array([(u.mean()-(w-1)/2)/f, ((h-1)/2-v.mean())/f, -1.])
        ray = d.cam_xmat[index].reshape(3, 3) @ ray
        return (d.cam_xpos[index] + ray * ((z-d.cam_xpos[index,2])/ray[2]))[:2]

class CubeTracker:
    """Constant-velocity Kalman filter using red area to reject partial silhouettes."""

    def __init__(self):
        self.state = None
        self.covariance = np.diag([.003**2, .003**2, .08**2, .08**2])
        self.time = None

    def update(self, t, xy, visible_fraction):
        if self.state is None:
            if xy is None:
                return None
            self.state = np.r_[xy, 0., 0.]
            self.time = t
        dt = t - self.time
        self.time = t
        transition = np.eye(4)
        transition[:2, 2:] = np.eye(2) * dt
        acceleration = np.vstack((np.eye(2) * dt**2 / 2, np.eye(2) * dt))
        self.state = transition @ self.state
        self.covariance = (transition @ self.covariance @ transition.T
                           + .25**2 * acceleration @ acceleration.T)
        if xy is not None and visible_fraction >= .68:
            innovation = xy - self.state[:2]
            variance = self.covariance[:2, :2] + np.eye(2) * .003**2
            gain = np.linalg.solve(variance, self.covariance[:2]).T
            self.state += gain @ innovation
            self.covariance -= gain @ self.covariance[:2]
        return self.state[:2].copy(), self.state[2:].copy()
