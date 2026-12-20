"""Local SDK-mode connection to z1_controller-master (classic packed protocol)."""
from collections import deque
import socket
import struct
import threading
import time

import numpy as np

import protections

# Layouts of SendCmd, JointCmd, RecvState and JointState in arm_common.h.
HEADER = b"\xfe\xff"
JOINTCTRL = 2
STATE_PREFIX = struct.Struct("<2si")
JOINT_STATE = struct.Struct("<4fbBBbBB")
JOINT_CMD = struct.Struct("<5f")
STATE_SIZE = STATE_PREFIX.size + 7 * JOINT_STATE.size + 6 * 8
DT = .004
FRESH = .20
RATE = np.deg2rad(8.)
APPROACH_RATE = np.deg2rad(6.)
APPROACH_ACCEL = np.deg2rad(18.)
TRACKING_ERROR_LIMIT = np.deg2rad(10.)
FEEDBACK_TOLERANCE = .03
CAMERA_SKEW = .055


def validate_target(target, current, limits):
    """Allow a stationary encoder just outside nominal limits, never motion outward."""
    if target.shape != (7,) or not np.isfinite(target).all():
        raise ValueError("目标必须为七个有限角度")
    if not protections.ENFORCE_COLLISION_AND_LIMITS:
        return
    outside = (target < limits[:, 0]) | (target > limits[:, 1])
    stationary = np.abs(target-current) < 1e-4
    tolerated = (target >= limits[:, 0]-FEEDBACK_TOLERANCE) & (
        target <= limits[:, 1]+FEEDBACK_TOLERANCE)
    if np.any(outside & ~(stationary & tolerated)):
        raise ValueError("目标超出关节范围")


def read_state(packet, *, telemetry=False, arm_telemetry=False):
    if len(packet) != STATE_SIZE:
        raise ValueError("反馈长度与经典版 Z1 控制器不符")
    header, mode = STATE_PREFIX.unpack_from(packet)
    if header != HEADER or mode not in range(1, 17):
        raise ValueError("反馈帧头或控制模式无效")
    positions = []
    torque, velocity = [], []
    for i in range(7):
        joint = JOINT_STATE.unpack_from(packet, STATE_PREFIX.size + i*JOINT_STATE.size)
        if not np.isfinite(joint[3]):
            raise ValueError("关节角无效")
        if any(error & ~0x40 for error in (joint[5], joint[8])) or (joint[6] | joint[9]) >> 6:
            raise ValueError(f"第 {i+1} 轴报告电机或通信故障")
        positions.append(joint[3])
        if arm_telemetry:
            torque.append(joint[0] if np.isfinite(joint[0]) else None)
            velocity.append(joint[1] if np.isfinite(joint[1]) else None)
    state = np.array(positions), mode
    if arm_telemetry:
        return (*state, torque, velocity)
    if telemetry:
        # Last JointState is J7. T, W, Acc, Pos precede the two motor states.
        tau, speed = joint[:2]
        return (*state, float(tau) if np.isfinite(tau) else None,
                float(speed) if np.isfinite(speed) else None)
    return state


def command(q, track, qd=None):
    return struct.pack("<2si?", HEADER, JOINTCTRL, track) + b"".join(
        JOINT_CMD.pack(0., qd[i] if track and qd is not None and i<6 else 0., value, 0., 0.)
        for i,value in enumerate(q))


class Link(threading.Thread):
    def __init__(self, limits, demo=False, demo_initial=None):
        super().__init__(daemon=True)
        self.limits = limits
        self.demo = demo
        self.demo_initial = np.zeros(7) if demo_initial is None else np.array(demo_initial, dtype=float)
        self.initial = self.demo_initial.copy() if demo else None
        self.demo_reset = None
        self.synchronized = False
        self.path_remaining = None
        self.path_rate = None
        self.path_accel = None
        self.holding = False
        self.sent_velocity = np.zeros(7)
        self.motor_feedback = None
        self.lock = threading.Lock()
        self.packet_ready = threading.Condition(self.lock)
        self.done = threading.Event()
        self.measured = self.reference = self.goal = None
        self.rejected = None
        self.gripper_samples = deque(maxlen=128)
        self.stamp = self.heartbeat = self.request_time = 0.
        self.mode = 0
        self.status = "等待第一帧反馈"
        self.port = None
        if not demo:
            self.port = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                self.port.bind(("127.0.0.1", 8072))
                self.port.connect(("127.0.0.1", 8071))
                # Linux timestamps prevent queued packets from refreshing a dead link.
                self.port.setsockopt(socket.SOL_SOCKET, 35, 1)  # SO_TIMESTAMPNS
                self.port.setblocking(False)
            except OSError:
                self.port.close()
                raise

    def snapshot(self, *, include_rejected=False):
        with self.lock:
            self.heartbeat = time.monotonic()
            fresh = self.measured is not None and self.heartbeat-self.stamp < FRESH
            result = (self.measured.copy() if fresh else None), self.status
            if include_rejected:
                rejected = self.rejected if self.heartbeat-self.stamp < FRESH else None
                return (*result, None if rejected is None else rejected.copy())
            return result

    def target_from_feedback(self, q):
        return np.clip(q, self.limits[:, 0], self.limits[:, 1])

    def gripper_near(self, stamp):
        """Pair an OpenMV host-receipt time with the nearest physical packet."""
        with self.lock:
            if self.demo or not self.gripper_samples or self.measured is None:
                return None
            t, q, mode, tau, speed = min(self.gripper_samples, key=lambda row: abs(row[0]-stamp))
            if abs(t-stamp) > CAMERA_SKEW or time.monotonic()-stamp > .5:
                return None
            return dict(t=stamp, q=q.tolist(), mode=mode, age_ms=(stamp-t)*1000,
                        j7_tau_nm=tau, j7_speed_rad_s=speed)

    def camera_feedback(self, stamp):
        """Only the camera thread may wait for a packet just after the frame.

        A passive controller can send samples less often than the camera loop
        expects. Do not widen the pairing tolerance or delay the servo thread.
        """
        deadline = stamp+CAMERA_SKEW+DT
        with self.packet_ready:
            while (not self.demo and self.measured is not None and self.gripper_samples
                   and self.gripper_samples[-1][0] < stamp-CAMERA_SKEW):
                remaining = deadline-time.monotonic()
                if remaining <= 0 or not self.packet_ready.wait(remaining):
                    break
        return self.gripper_near(stamp)

    def gripper_window(self, now):
        """Read the recent physical J7 stream independently of the camera cadence."""
        with self.lock:
            if self.demo or self.measured is None:
                return []
            return [(t,float(q[6]),tau,speed) for t,q,mode,tau,speed in self.gripper_samples
                    if mode==JOINTCTRL and 0 <= now-t <= .25]

    def reset_sim_arm(self):
        """Reset simulated J1–J6 to the startup pose as a state edit. No controller packet."""
        with self.lock:
            if not self.demo or self.port is not None or self.measured is None:
                raise ValueError("只允许在仿真中复位六轴")
            self.goal = self.reference = None
            self.demo_reset = self.measured.copy()
            self.demo_reset[:6] = self.initial[:6]

    def apply(self, target, *, synchronized=False):
        with self.lock:
            if synchronized and not self.demo:
                raise ValueError("同步关节插值仅用于仿真接近段")
            now = time.monotonic()
            if self.measured is None or now-self.stamp >= FRESH or self.mode not in (1, JOINTCTRL):
                raise ValueError("需要新鲜反馈，控制器须处于 PASSIVE 或 JOINTCTRL")
            validate_target(target, self.measured, self.limits)
            self.reference = self.measured.copy()
            self.synchronized = synchronized
            self.path_remaining = None
            self.path_rate = None
            self.path_accel = None
            self.holding = False
            self.sent_velocity.fill(0.)
            self.goal = target.copy()
            self.request_time = now
            self.status = "正在跟随"

    def hold(self):
        with self.lock:
            if self.goal is not None and self.measured is not None and not self.holding:
                self.goal = self.measured.copy()
                self.reference = self.measured.copy()
                self.holding = True
                self.path_remaining = None
                self.path_rate = None
                self.path_accel = None
                self.sent_velocity.fill(0.)
                self.status = "保持当前位置"

    def retarget(self, target, *, hover_dt=None, approach_dt=None, rate=None, accel=None):
        """Update a closed-loop setpoint without resetting the 250 Hz speed limiter.

        `rate` and `accel` optionally override the approach defaults (rad/s,
        rad/s²) for closed-loop following. They remain bounded to avoid
        unbounded targets from a faulty caller.
        """
        with self.lock:
            if (self.measured is None or time.monotonic()-self.stamp >= FRESH
                    or self.goal is None or self.mode != JOINTCTRL):
                raise ValueError("闭环控制失去有效反馈或 JOINTCTRL 状态")
            validate_target(target, self.measured, self.limits)
            path_rate = APPROACH_RATE if rate is None else float(rate)
            path_accel = APPROACH_ACCEL if accel is None else float(accel)
            if (not np.isfinite([path_rate, path_accel]).all()
                    or not 0 < path_rate <= np.deg2rad(45.)
                    or not 0 < path_accel <= np.deg2rad(180.)):
                raise ValueError("跟随速度或加速度超出允许范围")
            interval = hover_dt if hover_dt is not None else approach_dt
            if interval is not None:
                if self.demo or not DT<=interval<=.05:
                    raise ValueError("实机接近路径需要有效的采样间隔")
                if hover_dt is not None and (approach_dt is not None or
                                             abs(target[6]-self.goal[6])>1.e-6):
                    raise ValueError("空载对准需要保持夹爪开度")
                # q and qd describe the same short, bounded segment, as in
                # Unitree's highcmd_development.cpp. Never extrapolate beyond it.
                interval = max(interval, float(np.max(abs(target-self.reference)))/path_rate)
            self.path_remaining = interval
            self.path_rate = path_rate
            self.path_accel = path_accel
            self.holding = False
            self.synchronized = False
            self.goal = target.copy()
            self.status = "正在跟随"

    def diagnostics(self):
        with self.lock:
            if self.measured is None or self.motor_feedback is None:
                return None
            torque, velocity = self.motor_feedback
            return dict(tau_nm=torque, speed_rad_s=velocity,
                        command_rad_s=self.sent_velocity.tolist(), mode=self.mode)

    def invalidate(self, message):
        self.gripper_samples.clear()
        self.reference = self.goal = self.measured = None
        self.path_remaining = self.motor_feedback = None
        self.path_rate = self.path_accel = None
        self.holding = False
        self.sent_velocity.fill(0.)
        self.rejected = None
        self.stamp = 0.
        self.status = message

    def update(self, q, mode, now):
        # Called with the lock held, once for each fresh state.
        outside = np.flatnonzero((q < self.limits[:, 0] - FEEDBACK_TOLERANCE) |
                                 (q > self.limits[:, 1] + FEEDBACK_TOLERANCE))
        if protections.ENFORCE_COLLISION_AND_LIMITS and outside.size:
            names = ", ".join("夹爪" if i == 6 else f"J{i+1}" for i in outside)
            self.invalidate(f"反馈超出模型关节范围（{names}）")
            self.rejected, self.stamp = q.copy(), now
            return None
        if self.measured is not None and now-self.stamp >= FRESH:
            self.invalidate("反馈曾中断，请重新应用目标")
        self.rejected = None
        if self.initial is None:
            self.initial = q.copy()
        self.measured, self.mode, self.stamp = q.copy(), mode, now
        if self.goal is None:
            self.status = "已连接 · 仅观察"
            return None
        if now-self.heartbeat > 2. or mode not in (1, JOINTCTRL):
            self.invalidate("界面超时或控制模式变化，已撤销跟随")
            return None
        if mode != JOINTCTRL:
            self.sent_velocity.fill(0.)
            if now-self.request_time > 1.5:
                self.invalidate("控制器未进入 JOINTCTRL")
                return None
            return command(q, False)
        if protections.ENFORCE_STALL_STOP and np.max(np.abs(q-self.reference)) > TRACKING_ERROR_LIMIT:
            self.invalidate("跟踪偏差过大，已撤销跟随")
            return None
        delta = self.goal-self.reference
        if self.path_remaining is not None:
            rate = self.path_rate or APPROACH_RATE
            accel = self.path_accel or APPROACH_ACCEL
            remaining = max(DT, self.path_remaining, float(np.max(abs(delta)))/rate)
            # Limit the velocity ramp, including entry from a slightly
            # negative J2 encoder reading to its first in-range setpoint.
            # A stopped axis must never coast beyond its screened target.
            speed = self.sent_velocity[:6]
            change = accel*DT
            speed += np.clip(delta[:6]/remaining-speed,-change,change)
            speed[:] = np.clip(speed,np.minimum(0.,delta[:6]/DT),np.maximum(0.,delta[:6]/DT))
            self.reference[:6] += speed*DT
            # J7 is position-only. A reviewed approach may open it along the
            # screened curve. Empty high alignment always has zero J7 delta.
            self.reference[6] += delta[6]*(DT/remaining)
            self.sent_velocity[6] = 0.
            self.path_remaining = max(0., remaining-DT)
            return command(self.reference, True, self.sent_velocity)
        self.sent_velocity.fill(0.)
        if self.demo and self.synchronized:
            self.reference += delta * (RATE*DT/max(RATE*DT, np.max(np.abs(delta))))
        else:
            self.reference += np.clip(delta, -RATE*DT, RATE*DT)
        return command(self.reference, True)

    def latest(self):
        latest = None
        for _ in range(128):
            try:
                packet, ancillary, _, _ = self.port.recvmsg(2048, 128)
            except BlockingIOError:
                break
            timestamps = [struct.unpack("@ll", v) for level, kind, v in ancillary
                          if level == socket.SOL_SOCKET and kind == 35]
            if timestamps:
                sec, ns = timestamps[0]
                age = time.time()-(sec+ns*1e-9)
                if 0 <= age < FRESH:
                    latest = (*read_state(packet, arm_telemetry=True), time.monotonic()-age)
        return latest

    def run(self):
        demo_q = self.demo_initial.copy()
        try:
            while not self.done.is_set():
                now = time.monotonic()
                try:
                    state = (demo_q, JOINTCTRL) if self.demo else self.latest()
                    with self.lock:
                        if self.demo and self.demo_reset is not None:
                            demo_q, self.demo_reset = self.demo_reset, None
                            state = demo_q, JOINTCTRL
                        if state is None:
                            if self.stamp and now-self.stamp >= FRESH:
                                self.invalidate("反馈超时，已撤销跟随")
                        else:
                            output = self.update(state[0], state[1], now)
                            if not self.demo and self.measured is not None:
                                q, mode, tau, speed, received = state
                                self.motor_feedback = tau, speed
                                self.gripper_samples.append((received, q, mode, tau[6], speed[6]))
                                self.packet_ready.notify()
                            if output is not None:
                                if self.demo:
                                    demo_q += .15*(self.reference-demo_q)
                                else:
                                    self.port.send(output)
                except (OSError, ValueError) as exc:
                    with self.lock:
                        self.invalidate(str(exc))
                self.done.wait(max(0., DT-(time.monotonic()-now)))
        finally:
            if self.port is not None:
                self.port.close()
