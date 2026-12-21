"""Closed-loop real-Z1 high hover following a moving yellow cube.

The follower consumes the same OpenMV scene used by the manual entry, converts
the measured six-vertex cube centre into a base-frame high-hover TCP target,
solves the URDF endpoint IK at camera rate, and sends joint setpoints through
Link.retarget() with the existing 250 Hz rate limiter. It does not open
sockets or devices by itself; all commands go through the existing Link.
"""
from time import perf_counter
import re
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .link import DT, JOINTCTRL
    from .pick_path import HOVER_Z
    from .twin.geometry import transform
    from .twin.grasp_path import solve_endpoint
    from .twin.payload import tcp_from_encoders
else:
    from link import DT, JOINTCTRL
    from pick_path import HOVER_Z
    from twin.geometry import transform
    from twin.grasp_path import solve_endpoint
    from twin.payload import tcp_from_encoders

WORKSPACE_X = (.20, .60)
WORKSPACE_Y = (-.35, .35)
DEFAULT_RATE_DEG = 20.
_REASON_TEXT = {
    "no_frame": "无相机画面", "fixed_reference_missing": "固定参考未就绪",
    "reference_not_fixed": "固定参考未就绪", "ambiguous_cube": "黄色方块六点定位丢失",
    "no_pnp_pose": "黄色方块位姿不可用", "no_six_vertices": "黄色方块六点定位丢失",
    "invalid_pose": "黄色方块位姿无效", "out_of_workspace": "超出跟随工作区",
    "unreachable": "末端逆解不可达", "joint_limit": "关节限位", "ik_failed": "末端逆解失败",
}

_FOLLOW_VERB = re.compile(r"跟随|跟踪|跟着|跟住|追上|追着|盯住|follow|track", re.I)
_YELLOW = re.compile(r"黄色|黄块|黄小|小黄|yellow", re.I)
_FOLLOW_STOP = re.compile(
    r"(?:停止|停下|停住|结束|取消|关闭|别|不要|不用|不需)\s*(?:再)?\s*"
    r"(?:跟随|跟踪|跟着|跟住|跟了|跟着它|跟|追)|"
    r"\b(?:stop|quit)\s+(?:following|tracking|follow|track)\b", re.I)
_FOLLOW_NEGATIVE = re.compile(
    r"[?？]|吗\s*[。！!]?$|能否|是否|怎么|如何|为什么|不要|别|不用|禁止|停止|取消|结束", re.I)
_FOLLOW_BARE = re.compile(r"^(?:请|帮我|可以)?\s*(?:开始|启动)?\s*(?:跟随|跟踪)\s*$", re.I)


def follow_intent(text):
    """Small start/stop intent parser for the follow mode; returns start/stop/None."""
    if not isinstance(text, str):
        return None
    value = text.strip()
    if not value:
        return None
    if value == "/follow":
        return "start"
    if _FOLLOW_STOP.search(value):
        return "stop"
    if _FOLLOW_NEGATIVE.search(value):
        return None
    if _FOLLOW_VERB.search(value) and (_YELLOW.search(value) or _FOLLOW_BARE.fullmatch(value)):
        return "start"
    return None


def cube_observation(scene):
    """Return (xy, reason) from a generated scene; only six-vertex PnP is usable."""
    if not scene or scene.get("frame") != "z1_base":
        return None, "no_frame"
    if not scene.get("fixed_reference"):
        reason = scene.get("reference_reason")
        return None, reason if reason and reason != "optical_table_pnp" else "fixed_reference_missing"
    if (scene.get("geometry_source") != "mount_and_hole_pnp"
            or scene.get("reference_reason") != "optical_table_pnp"):
        return None, "reference_not_fixed"
    view = scene.get("cube_view") or {}
    cubes = [o for o in scene.get("objects", []) if o.get("candidate") == "yellow_cube"]
    if len(cubes) != 1 or len(view.get("boxes", [])) != 1:
        return None, "ambiguous_cube"
    cube = cubes[0]
    if (cube.get("geometry") != "grid_base_pnp" or cube.get("display_only")
            or cube.get("held") or cube.get("is_grasped")
            or cube.get("visibility") not in (None, "high")):
        return None, "no_pnp_pose"
    if view.get("corner_status") != "six_vertices" or view.get("points") != 6:
        return None, "no_six_vertices"
    xyz = np.asarray(cube.get("center_m"), dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        return None, "invalid_pose"
    return xyz[:2].copy(), None


class FollowCube:
    """Camera-rate visual servo with link-rate-limited joint setpoints."""

    def __init__(self, link, record=None, *, rate_deg=DEFAULT_RATE_DEG,
                 height=HOVER_Z, lookahead=.08):
        rate_deg = float(rate_deg)
        if not np.isfinite(rate_deg) or not 2. <= rate_deg <= 40.:
            raise ValueError("跟随速度需在 2–40°/s 之间")
        self.link = link
        self.record = record or (lambda *args, **kwargs: None)
        self.rate_deg = rate_deg
        self.rate = np.deg2rad(rate_deg)
        self.accel = np.deg2rad(rate_deg*3.)
        self.height = float(height)
        self.lookahead = float(lookahead)
        self.active = False
        self.state = "idle"
        self.message = "尚未开始跟随"
        self.tracking = {}
        self.command_q = None
        self.jaw_ref = None
        self.target_xy = None
        self.filtered_xy = None
        self.last_raw_xy = None
        self.velocity = np.zeros(2)
        self.last_frame = None
        self.last_seen = None
        self.held_for_wait = False
        self.last_reason = ""
        self.tick = None
        self.last_log = 0.
        self.ik_ms = None

    def _goal_pose(self, xy=None):
        x, y = self.target_xy if xy is None else xy
        R = Rotation.from_euler("z", float(np.arctan2(y, x))).as_matrix()
        return transform([float(x), float(y), self.height], R)

    def _solve_target(self, xy, seed):
        if not (WORKSPACE_X[0] <= xy[0] <= WORKSPACE_X[1]
                and WORKSPACE_Y[0] <= xy[1] <= WORKSPACE_Y[1]):
            return None, "out_of_workspace"
        pose = self._goal_pose(xy)
        start = perf_counter()
        try:
            q, fit = solve_endpoint(pose, np.asarray(seed, float)[:6])
        except (ValueError, np.linalg.LinAlgError, TypeError):
            return None, "ik_failed"
        finally:
            self.ik_ms = round(1000*(perf_counter()-start), 2)
        if not fit.get("reachable"):
            return None, "unreachable"
        limits = self.link.limits[:6]
        if np.any(q < limits[:, 0]-1e-6) or np.any(q > limits[:, 1]+1e-6):
            return None, "joint_limit"
        return np.asarray(q, float), None

    def start(self, q, scene, now):
        if self.active:
            return "已经在跟随黄色方块"
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("需要有效的七轴实测反馈")
        xy, reason = cube_observation(scene)
        if xy is None:
            raise ValueError("当前没有可用的黄色方块六点定位："+reason)
        target_q, failure = self._solve_target(xy, q[:6])
        if target_q is None:
            raise ValueError("高位目标不可用："+failure)
        self.link.apply(q.copy())
        self.active = True
        self.state = "engaging"
        self.command_q = target_q.copy()
        self.jaw_ref = float(q[6])
        self.target_xy = xy.copy()
        self.filtered_xy = xy.copy()
        self.last_raw_xy = None
        self.velocity[:] = 0.
        stamp = scene.get("timestamp_monotonic")
        self.last_frame = float(stamp) if isinstance(stamp, (int, float)) and np.isfinite(stamp) else None
        self.last_seen = float(now)
        self.held_for_wait = False
        self.last_reason = ""
        self.tick = None
        self.last_log = 0.
        self.tracking = dict(state=self.state, visible=True,
                             target_mm=np.round(self.target_xy*1000, 2).tolist(),
                             error_mm=None, rate_deg=self.rate_deg,
                             ik_ms=self.ik_ms)
        self.message = "已请求 JOINTCTRL，进入控制模式后持续跟随黄色方块。"
        self.record("follow_started", start_deg=np.rad2deg(q).tolist(),
                    target_mm=self.tracking["target_mm"], target_deg=np.rad2deg(target_q).round(2).tolist(),
                    rate_deg=self.rate_deg, accel_deg=round(float(np.rad2deg(self.accel)), 2),
                    ik_ms=self.ik_ms)
        return self.message

    def observe(self, scene, now):
        if not self.active:
            return
        xy, reason = cube_observation(scene)
        if xy is None:
            self.last_reason = reason
            self.state = "waiting"
            age = None if self.last_seen is None else now-self.last_seen
            self.tracking.update(state=self.state, visible=False, reason=reason,
                                 target_age_s=None if age is None else round(age, 3))
            self.message = f"等待黄色方块重新检测（{_REASON_TEXT.get(reason, reason)}）· 保持原位"
            return
        stamp = scene.get("timestamp_monotonic")
        if not isinstance(stamp, (int, float)) or not np.isfinite(stamp):
            stamp = now
        if self.last_frame is not None and stamp <= self.last_frame+1e-9:
            return
        dt = .13 if self.last_frame is None else float(np.clip(stamp-self.last_frame, .02, .5))
        if self.last_raw_xy is not None:
            raw = np.clip((xy-self.last_raw_xy)/dt, -.4, .4)
            self.velocity += (1.-np.exp(-dt/.25))*(raw-self.velocity)
        self.last_raw_xy = xy.copy()
        alpha = 1.-np.exp(-dt/.12)
        self.filtered_xy += alpha*(xy-self.filtered_xy)
        predicted = self.filtered_xy+self.velocity*self.lookahead
        if not (WORKSPACE_X[0] <= predicted[0] <= WORKSPACE_X[1]
                and WORKSPACE_Y[0] <= predicted[1] <= WORKSPACE_Y[1]):
            self.last_reason = "out_of_workspace"
            self.last_frame = float(stamp)
            self.last_seen = float(now)
            self.state = "waiting"
            self.tracking.update(state=self.state, visible=True, reason=self.last_reason,
                                 target_age_s=0., target_mm=np.round(predicted*1000, 2).tolist())
            self.message = f"等待黄色方块回到跟随范围（{_REASON_TEXT[self.last_reason]}）· 保持原位"
            return
        target_q, failure = self._solve_target(predicted, self.command_q)
        if target_q is None:
            self.last_reason = failure
            self.last_frame = float(stamp)
            self.last_seen = float(now)
            self.state = "waiting"
            self.tracking.update(state=self.state, visible=True, reason=failure,
                                 target_age_s=0., ik_ms=self.ik_ms)
            self.message = f"等待黄色方块重新可跟随（{_REASON_TEXT.get(failure, failure)}）· 保持原位"
            return
        self.last_frame = float(stamp)
        self.last_seen = float(now)
        self.last_reason = ""
        self.command_q = target_q
        self.target_xy = predicted
        if self.state in ("waiting", "resuming"):
            self.state = "resuming"
            self.record("follow_resumed", target_mm=np.round(self.target_xy*1000, 2).tolist(),
                        reason=self.last_reason)
        elif self.state != "engaging":
            self.state = "following"
        self.tracking.update(state=self.state, visible=True, reason="",
                             target_mm=np.round(self.target_xy*1000, 2).tolist(),
                             target_age_s=0., ik_ms=self.ik_ms)

    def _step(self, now):
        q, status = self.link.snapshot()
        if q is None or not np.isfinite(q).all():
            self.stop("编码器反馈中断："+status, hold=False)
            return
        if self.link.mode != JOINTCTRL:
            self.state = "engaging"
            self.tracking.update(state=self.state, measured_deg=np.rad2deg(q[:6]).round(2).tolist())
            return
        if self.link.goal is None or self.command_q is None or self.target_xy is None:
            self.stop("关节控制已中断", hold=False)
            return
        if self.state == "waiting":
            if not self.held_for_wait:
                try:
                    self.link.hold()
                except (ValueError, OSError, RuntimeError) as exc:
                    self.stop("请求保持失败："+str(exc), hold=False)
                    return
                self.held_for_wait = True
                self.jaw_ref = float(q[6])
                self.command_q = q[:6].copy()
                self.tick = now
                self.record("follow_holding", reason=self.last_reason,
                            measured_deg=np.rad2deg(q).tolist())
            self.tracking.update(state="waiting", reason=self.last_reason,
                                 measured_deg=np.rad2deg(q[:6]).round(2).tolist(),
                                 target_age_s=None if self.last_seen is None else round(now-self.last_seen, 3))
            return
        if self.state == "engaging":
            self.state = "following"
            self.record("follow_engaged", measured_deg=np.rad2deg(q).tolist(),
                        target_mm=np.round(self.target_xy*1000, 2).tolist())
        elif self.state == "resuming":
            self.state = "following"
            self.held_for_wait = False
        dt = DT if self.tick is None else float(np.clip(now-self.tick, DT, .05))
        self.tick = now
        target = np.r_[self.command_q, self.jaw_ref]
        if abs(target[6]-self.link.goal[6]) > 1e-6:
            self.stop("夹爪开度在跟随中发生变化")
            return
        try:
            self.link.retarget(target, hover_dt=dt, rate=self.rate, accel=self.accel)
        except ValueError as exc:
            self.stop(str(exc))
            return
        tcp = tcp_from_encoders(q)
        goal = self._goal_pose()
        position_error = float(np.linalg.norm(goal[:3, 3]-tcp[:3, 3])*1000)
        self.tracking = dict(state=self.state, visible=self.last_reason == "",
                             target_mm=np.round(self.target_xy*1000, 2).tolist(),
                             tcp_mm=np.round(tcp[:3, 3]*1000, 2).tolist(),
                             error_mm=round(position_error, 2), rate_deg=self.rate_deg,
                             ik_ms=self.ik_ms,
                             target_age_s=None if self.last_seen is None else round(now-self.last_seen, 3),
                             command_deg=np.rad2deg(self.command_q).round(2).tolist(),
                             measured_deg=np.rad2deg(q[:6]).round(2).tolist(),
                             reason=self.last_reason)
        self.message = (f"跟随中 · 末端误差 {position_error:.1f} mm · "
                        f"观测延迟 {now-self.last_seen:.2f} s")
        if now-self.last_log >= .5:
            self.record("follow_telemetry", **self.tracking)
            self.last_log = now

    def update(self, scene, now):
        if not self.active:
            return
        self.observe(scene, now)
        if self.active:
            self._step(now)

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
        self.message = reason or "已停止跟随"
        self.last_reason = reason
        self.target_xy = None
        self.filtered_xy = None
        self.last_raw_xy = None
        self.held_for_wait = False
        self.velocity[:] = 0.
        self.tick = None
        self.tracking.update(state=self.state, active=False, reason=reason)
        self.record("follow_stopped", reason=reason)
