"""Gesture-triggered return to the recorded startup joint pose on the real Z1.

J1-J6 move to the first encoder pose seen by Link (same reference used by the
existing real joint_home skill); the gripper opening is held at its current
value. Motion uses Link.retarget() with the same bounded rate/acceleration
limiter as following.
"""
import numpy as np

if __package__:
    from .link import DT, JOINTCTRL
else:
    from link import DT, JOINTCTRL


class JointReturn:
    def __init__(self, link, record=None, *, rate_deg=20.):
        rate_deg = float(rate_deg)
        if not np.isfinite(rate_deg) or not 2. <= rate_deg <= 40.:
            raise ValueError("回原位速度需在 2–40°/s 之间")
        self.link = link
        self.record = record or (lambda *args, **kwargs: None)
        self.rate_deg = rate_deg
        self.rate = np.deg2rad(rate_deg)
        self.accel = np.deg2rad(rate_deg*3.)
        self.active = False
        self.state = "idle"
        self.message = "未在回原位"
        self.target = None
        self.tick = None
        self.error_deg = None
        self.started = None

    def start(self, q, target, now):
        if self.active:
            return "正在回到原位"
        q = np.asarray(q, dtype=float)
        target = np.asarray(target, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("需要有效的七轴实测反馈")
        if target.shape not in ((6,), (7,)) or not np.isfinite(target).all():
            raise ValueError("没有可用的原位目标")
        low = self.link.limits[:6, 0]+1e-4
        high = self.link.limits[:6, 1]-1e-4
        arm = np.clip(target[:6], low, high)
        self.target = np.r_[arm, q[6]]
        self.link.apply(q.copy())
        self.active = True
        self.state = "engaging"
        self.tick = None
        self.started = float(now)
        self.error_deg = float(np.max(np.abs(q[:6]-arm))*180./np.pi)
        self.message = "回到原位：等待 JOINTCTRL 后开始运动。"
        self.record("home_started", start_deg=np.rad2deg(q).tolist(),
                    target_deg=np.rad2deg(self.target).tolist(), rate_deg=self.rate_deg)
        return self.message

    def update(self, now):
        if not self.active:
            return
        q, status = self.link.snapshot()
        if q is None or not np.isfinite(q).all():
            self.stop("编码器反馈中断："+status, hold=False)
            return
        if self.link.mode != JOINTCTRL:
            self.state = "engaging"
            return
        if self.link.goal is None or self.target is None:
            self.stop("关节控制已中断", hold=False)
            return
        if self.state == "engaging":
            self.state = "returning"
            self.record("home_engaged", measured_deg=np.rad2deg(q).tolist(),
                        target_deg=np.rad2deg(self.target).tolist())
        if abs(self.target[6]-self.link.goal[6]) > 1e-6:
            self.stop("夹爪开度在回原位中发生变化")
            return
        error_deg = float(np.max(np.abs(q[:6]-self.target[:6]))*180./np.pi)
        self.error_deg = error_deg
        if error_deg <= .5:
            self.link.hold()
            self.active = False
            self.state = "idle"
            self.message = "已回到原位（J1–J6 初始位置，夹爪开度保持）"
            self.tick = None
            self.record("home_reached", measured_deg=np.rad2deg(q).tolist(),
                        error_deg=round(error_deg, 3))
            return
        dt = DT if self.tick is None else float(np.clip(now-self.tick, DT, .05))
        self.tick = now
        try:
            self.link.retarget(self.target, hover_dt=dt, rate=self.rate, accel=self.accel)
        except ValueError as exc:
            self.stop(str(exc))
            return
        self.message = f"回到原位 · 剩余关节误差 {error_deg:.1f}°"

    def stop(self, reason="", *, hold=True):
        if not self.active:
            return
        if hold:
            try:
                self.link.hold()
            except (ValueError, OSError, RuntimeError):
                pass
        self.active = False
        self.state = "holding" if hold else "idle"
        self.message = reason or "已停止回到原位"
        self.tick = None
        self.record("home_stopped", reason=reason,
                    error_deg=None if self.error_deg is None else round(self.error_deg, 3))
