"""A2/D downstream action-head + damped IK + encoder-feedback execution.

The VLM supplies only task-space goals; this module produces joint setpoints.
No simulated object pose is ever exported to the real arm.
"""
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

CONTACT = Path(__file__).resolve().parents[1] / "contact"
sys.path.insert(0, str(CONTACT))
from run import Arm
from z1_vla_heads import load_heads, action_features, skill_branch

if __package__:
    from .chat_control import PathCheck, NEGATION
    from .link import JOINTCTRL, RATE
    from .task_policy import validate_plan, verify_gripper, verify_intent
    from .visual_path import alignment_path, bind_target, check_tracking
else:
    from chat_control import PathCheck, NEGATION
    from link import JOINTCTRL, RATE
    from task_policy import validate_plan, verify_gripper, verify_intent
    from visual_path import alignment_path, bind_target, check_tracking


class Kinematics:
    """Reuse the original A2.0 damped Jacobian controller, without stepping simulation."""
    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.arm = Arm(model, self.data)

    def pose(self, q):
        self.data.qpos[:] = q
        mj.mj_forward(self.model, self.data)
        site = self.data.site("tcp")
        return site.xpos.copy(), Rotation.from_matrix(site.xmat.reshape(3, 3))

    def solve(self, target, q, rotation):
        self.pose(q)
        for _ in range(100):
            actual = self.data.site("tcp")
            position_error = np.linalg.norm(target-actual.xpos)
            orientation_error = (rotation*Rotation.from_matrix(actual.xmat.reshape(3, 3)).inv()).magnitude()
            if position_error < .0006 and orientation_error < .015:
                return self.data.qpos.copy()
            self.arm.command(target, orientation=rotation)
            self.data.qpos[:6] = self.data.ctrl[:6]
            mj.mj_forward(self.model, self.data)
        raise ValueError(f"目标当前不可达/接近奇异位形（逆解残差 {position_error*1000:.1f} mm），未执行")


class SkillSession:
    def __init__(self, link, model, *, controller="action-head", group="A2.0", model_size="2b"):
        self.link, self.model = link, model
        self.kin = Kinematics(model)
        self.checker = PathCheck(model)
        hardware = not link.demo or link.port is not None
        if hardware and model_size != "2b" and (model_size, controller, group) != ("4b", "servo", "A2.0"):
            raise ValueError("实机 4B 只提供任务参数，位移由解析伺服执行")
        self.weights = None if hardware and controller == "servo" else load_heads(model_size)
        self.controller, self.group = controller, group
        if controller == "auto" and not link.demo:
            raise ValueError("自动模式切换仅供仿真")
        self.pending = self.active = None
        self.last_result = "尚未执行任务"
        self.speed = .012  # 12 mm/s task-space cap; joint-space limiter remains 8 deg/s.
        self.last_tick = 0.
        self.settled = None
        self.last_plan = None
        self.last_metrics = None
        self.scene = None
        # Observed unloaded gripper steady error is 0.48--0.84 deg. Do not add
        # squeeze effort to chase it: report a 1 deg encoder tolerance explicitly.
        self.gripper_tolerance = np.deg2rad(1.)

    def cancel_pending(self):
        self.pending = None

    def hold(self):
        self.pending = self.active = None
        self.link.hold()
        self.last_result = "已请求低层保持当前位置"

    def preview_goal(self):
        if self.pending is not None:
            return self.pending[0]
        if self.active is not None:
            return self.active["final_q"]
        return None

    def propose_plan(self, plan, embedding, branch, base, started, camera_age, question, semantics=None):
        validate_plan(plan)
        verify_gripper(question, plan)
        skill = plan["skill"]
        if skill in ("home", "align", "gripper"):
            verify_intent(question, plan, grounded=self.link.demo and skill in ("home","align"))
        if skill == "align" and (not self.link.demo or self.link.port is not None):
            raise ValueError("该技能只开放仿真。实机视觉标定尚未验证")
        if skill == "home" and self.link.initial is None:
            raise ValueError("尚未记录上电初始位置，不能回到原位")
        if plan["skill"] == "hold":
            self.hold()
            return {"held": True}
        if NEGATION.search(question):
            raise ValueError("否定、条件或疑问表达只对话，不启动技能")
        if plan["skill"] in ("pick", "push", "hover"):
            raise ValueError("已识别视觉任务，但缺少OpenMV内外参、基座坐标目标及实机技能标定；保留任务，未下发")
        if self.active is not None:
            raise ValueError("当前技能执行中，请先停止后再下新动作；普通对话可以继续")
        q, _ = self.link.snapshot()
        if q is None or base is None or camera_age > 1 or time.monotonic()-started > 30:
            raise ValueError("反馈失效或高层任务已过期")
        if np.max(np.abs(q-base)) > np.deg2rad(1):
            raise ValueError("推理期间机械臂已移动，请重新指定任务")
        if self.group == "D" and plan["skill"] in ("move", "path") and branch != "direct":
            raise ValueError(f"D组训练技能头与VLM不一致（{branch}），保持原位")
        start, rotation = self.kin.pose(q)
        targets = []
        final_q = q.copy()
        joint_travel = 0.
        baseline = self.checker.contacts(q)
        approach_q = binding = None
        modes = []
        if skill == "home":
            final_q[:6] = self.link.initial[:6]
            samples = 0
            if self.link.demo:
                modes = ["sim_reset"]
            else:
                modes = ["joint_home"]
                report = self.checker.check(q, final_q)
                samples = report["samples"]
                joint_travel = np.max(np.abs(final_q-q))
        elif skill == "gripper":
            modes = ["gripper_position"]
            if "opening_deg" in plan:
                final_q[6] = -np.deg2rad(plan["opening_deg"])
            elif "delta_opening_deg" in plan:
                final_q[6] = q[6]-np.deg2rad(plan["delta_opening_deg"])
            else:
                final_q[6] = -.8 if plan["action"] == "open" else 0.
            report = self.checker.check(q, final_q)
            joint_travel = np.max(np.abs(final_q-q))
            samples = report["samples"]
        else:
            if self.weights is not None and (embedding is None or np.asarray(embedding).shape != (134,)
                                             or not np.isfinite(embedding).all()):
                raise ValueError("缺少有效的Qwen多模态特征，不能调用动作头")
            current = start.copy()
            samples = 0
            if skill == "align" or self.controller == "auto":
                branch = skill_branch(self.weights, embedding)
                if branch != "direct":
                    raise ValueError(f"下层技能头选择了 {branch}，与当前运动任务冲突，保持原位")
            if skill == "align":
                binding = bind_target(plan, question, semantics, self.scene, started)
                targets, rotation, needs_approach = alignment_path(plan, binding, start, rotation)
                if needs_approach:
                    approach_q = self.kin.solve(targets[0], q, rotation)
                    samples = self.checker.check(q, approach_q, synchronized=True)["samples"]
                    joint_travel = np.max(np.abs(approach_q-q))
                    modes.append("joint_approach")
                    final_q = approach_q.copy()
                    current = targets[0]
            else:
                steps = [plan["delta_cm"]] if skill == "move" else plan["steps_cm"]
                targets = start + np.cumsum(np.asarray(steps, dtype=float), axis=0)/100
            for target in targets[len(modes):]:
                modes.append(self.controller)
                count = max(2, int(np.ceil(np.linalg.norm(target-current)/.002))+1)
                for point in np.linspace(current, target, count)[1:]:
                    next_q = self.kin.solve(point, final_q, rotation)
                    self.checker.check(final_q, next_q)
                    self._check_baseline(next_q, baseline)
                    joint_travel += np.max(np.abs(next_q-final_q))
                    final_q = next_q
                    samples += 1
                current = target
        cartesian_start = 1 if approach_q is not None else 0
        distance = sum(np.linalg.norm(x) for x in
                       np.diff(np.vstack([start, *targets])[cartesian_start:], axis=0))
        payload = {"plan": plan, "targets": targets, "rotation": rotation,
                   "modes": modes, "binding": binding, "approach_q": approach_q,
                   "embedding": embedding, "final_q": final_q, "baseline": baseline,
                   "timeout": max(joint_travel/RATE, distance/self.speed)+15}
        self.pending = (final_q, q.copy(), time.monotonic()+30, payload)
        self.last_plan = plan
        return {"controller": self.controller, "group": self.group,
                "relation": plan.get("side"),
                "control_modes": modes, "lower_branch": branch,
                "path_samples": samples, "tcp_start_m": start.tolist(),
                "tcp_waypoints_m": np.asarray(targets).tolist(),
                "joint_goal_deg": np.rad2deg(final_q).tolist(),
                **({"gripper_start_opening_deg": float(-np.rad2deg(q[6])),
                    "gripper_target_opening_deg": float(-np.rad2deg(final_q[6]))}
                   if plan["skill"] == "gripper" else {})}

    def _check_baseline(self, q, baseline):
        for pair, depth in self.checker.contacts(q).items():
            if depth > baseline.get(pair, 0.)+.002:
                raise ValueError(f"预测出现新的/更深的模型接触 {self.checker.pair_name(pair)}，低层拒绝执行")

    def apply(self, camera_age):
        if self.pending is None:
            raise ValueError("没有待执行技能")
        goal, base, deadline, payload = self.pending
        q, _ = self.link.snapshot()
        if (q is None or camera_age > 1 or time.monotonic() > deadline
                or np.max(np.abs(q-base)) > np.deg2rad(.5)):
            self.pending = None
            raise ValueError("预览过期或起始状态改变，请重新指定任务")
        if payload["binding"] is not None:
            try:
                check_tracking(payload["binding"], self.scene)
            except ValueError:
                self.cancel_pending()
                raise
        if payload["plan"]["skill"] == "home":
            goal[6] = q[6]
            if self.link.demo:
                self.link.reset_sim_arm()
            else:
                goal = q.copy()
                goal[:6] = self.link.initial[:6]
                payload["final_q"] = goal
                self.link.apply(goal)
        elif payload["approach_q"] is not None:
            self.checker.check(q, payload["approach_q"], synchronized=True)
            self.link.apply(payload["approach_q"], synchronized=True)
        elif payload["plan"]["skill"] == "gripper":
            goal = q.copy()
            goal[6] = payload["final_q"][6]
            payload["final_q"] = goal
            self.link.apply(goal)
        else:
            self.link.apply(q.copy())  # Enter JOINTCTRL at the encoder pose first.
        reference, _ = self.kin.pose(q)
        self.active = dict(payload, reference=reference, start_position=reference.copy(),
                           current_mode=payload["modes"][0], mode_history=[],
                           index=0, chunk=[], started=time.monotonic(),
                           correction=np.zeros(7))
        self.pending = None
        self.last_tick = 0.
        self.settled = None
        self.last_result = "下层技能执行中，等待编码器/TCP反馈"
        self.last_metrics = None
        return goal

    def cartesian_step(self, job, error, tracking, mode):
        """Evaluate the trained displacement against remaining travel each control tick."""
        if mode == "servo" or (mode == "auto" and np.linalg.norm(error) <= .005):
            job["chunk"] = []
            return "servo", error.copy()
        if not job["chunk"]:
            features = action_features(error, job["embedding"], tracking)
            job["chunk"] = list((features @ self.weights["action_chunk"]).reshape(4,3))
        delta = job["chunk"].pop(0)
        if not np.isfinite(delta).all():
            raise ValueError("低层动作头输出无效")
        bounded = np.clip(delta, np.minimum(error, 0.), np.maximum(error, 0.))
        if mode == "auto" and (np.dot(delta, error) <= 0 or
                               np.linalg.norm(error-bounded) >= np.linalg.norm(error)):
            job["chunk"] = []
            return "servo", error.copy()
        return "action-head", bounded

    def poll(self, camera_age):
        now = time.monotonic()
        if self.pending is not None and (camera_age > 1 or now > self.pending[2]):
            self.pending = None
        if self.active is None or now-self.last_tick < .02:
            return None
        dt = .02 if not self.last_tick else min(.05, now-self.last_tick)
        self.last_tick = now
        q, status = self.link.snapshot()
        job = self.active
        try:
            mode = job["modes"][job["index"]]
            if mode != "auto" and "paused" not in job:
                job["current_mode"] = mode
                if job["mode_history"][-1:] != [mode]:
                    job["mode_history"].append(mode)
            if q is None or (self.link.goal is None and mode != "sim_reset"):
                raise ValueError("机械臂反馈/控制丢失："+status)
            if camera_age > 1:
                raise ValueError("相机反馈中断")
            if now-job["started"] > job["timeout"]:
                raise ValueError("技能执行超时")
            if self.link.mode != JOINTCTRL:
                return None
            if job["binding"] is not None:
                # Never drive toward interpolated display coordinates. On an outlier
                # pause the simulated reference immediately and await a real detection.
                try:
                    check_tracking(job["binding"], self.scene)
                except ValueError as exc:
                    if "paused" not in job:
                        self.link.hold()
                        self.settled = None
                        job["paused"] = now
                        job["current_mode"] = "vision_hold"
                        job["mode_history"].append("vision_hold")
                        self.last_result = "目标观测异常，仿真已暂停，等待同一实例恢复"
                    if now-job["paused"] > .32:
                        raise ValueError(f"观测连续异常超过 320 ms，{exc}") from exc
                    job["current_mode"] = "vision_hold"
                    return None
                if "paused" in job:
                    if now-job.pop("paused") > .32:
                        raise ValueError("目标恢复超时，请重新规划")
                    if mode == "joint_approach":
                        self.checker.check(q, job["approach_q"], synchronized=True)
                        self.link.apply(job["approach_q"], synchronized=True)
                    job["chunk"] = []
                    job["reference"] = self.kin.pose(q)[0]
                    job["correction"][:] = 0.
                    self.last_result = "同一目标观测恢复，继续仿真"
            if mode == "sim_reset":
                error = np.max(np.abs(q-job["final_q"]))
                self.last_metrics = {"mode": mode, "max_error_deg": float(np.rad2deg(error)),
                                     "measured_deg": np.rad2deg(q).tolist()}
                reached = error < 1e-6
            elif mode == "joint_home":
                error = np.max(np.abs(q[:6]-job["final_q"][:6]))
                self.last_metrics = {"mode": mode, "max_error_deg": float(np.rad2deg(error)),
                                     "measured_deg": np.rad2deg(q).tolist(),
                                     "initial_deg": np.rad2deg(job["final_q"]).tolist()}
                reached = error < np.deg2rad(1.)
            elif mode == "gripper_position":
                error = abs(q[6]-job["final_q"][6])
                self.last_metrics = {"target_joint_deg": float(np.rad2deg(job["final_q"][6])),
                                     "measured_joint_deg": float(np.rad2deg(q[6])),
                                     "error_deg": float(np.rad2deg(error)), "tolerance_deg": 1.}
                reached = error < self.gripper_tolerance
            elif mode == "joint_approach":
                error = np.max(np.abs(job["approach_q"]-q))
                reached = error < np.deg2rad(.05)
                self.last_metrics = {"mode": mode, "max_error_deg": float(np.rad2deg(error))}
                if not reached:
                    self.settled = None
                    return None
            else:
                position, rotation = self.kin.pose(q)
                target = job["targets"][job["index"]]
                self.last_metrics = {"tcp_target_m": target.tolist(), "tcp_measured_m": position.tolist(),
                                     "tcp_error_mm": float(np.linalg.norm(position-target)*1000),
                                     "tcp_delta_mm": ((position-job["start_position"])*1000).tolist()}
                tolerance = .001 if mode == "auto" else .002
                reached = (np.linalg.norm(position-target) < tolerance and
                           (job["rotation"]*rotation.inv()).magnitude() < .04)
                if not reached:
                    self.settled = None
                    # Wait for measured TCP to catch up; do not accumulate invisible reference motion.
                    waiting = np.linalg.norm(job["reference"]-position) > .004
                    error = target-job["reference"]
                    selected, delta = self.cartesian_step(job, error, job["reference"]-position, mode)
                    job["current_mode"] = selected
                    if job["mode_history"][-1:] != [selected]:
                        job["mode_history"].append(selected)
                    delta *= min(1., self.speed*dt/max(np.linalg.norm(delta), 1e-12))
                    if waiting:
                        delta[:] = 0.
                        job["chunk"] = []  # Discard actions predicted before this feedback pause.
                    reference = job["reference"]+delta
                    next_q = self.kin.solve(reference, q, job["rotation"])
                    # Bounded integral correction for steady encoder tracking offset.
                    # Even while reference advance is paused, feedback control must continue.
                    job["correction"][:6] = np.clip(job["correction"][:6] +
                        .8*dt*(next_q[:6]-q[:6]), -np.deg2rad(1), np.deg2rad(1))
                    if mode != "auto":
                        next_q[:6] += job["correction"][:6]
                    next_q[:6] = np.clip(next_q[:6], self.model.actuator_ctrlrange[:6,0],
                                         self.model.actuator_ctrlrange[:6,1])
                    self._check_baseline(next_q, job["baseline"])
                    self.link.retarget(next_q)
                    job["reference"] = reference
                    return None
            if reached:
                if self.settled is None:
                    self.settled = now
                if now-self.settled < .35:
                    return None
                if job["plan"]["skill"] != "gripper" and job["index"]+1 < len(job["targets"]):
                    job["index"] += 1
                    job["reference"] = self.kin.pose(q)[0]
                    job["chunk"] = []
                    self.settled = None
                    return None
                self.active = None
                self.last_metrics["mode_history"] = job["mode_history"]
                if mode == "sim_reset":
                    self.last_result = "模拟反馈确认 J1–J6 已回到上电初始位置，夹爪开度保持不变。仅重置仿真状态。"
                    return self.last_result
                if mode == "joint_home":
                    self.last_result = "编码器反馈确认 J1–J6 已回到上电初始位置，夹爪开度保持不变。"
                    return self.last_result
                if job["binding"] is not None:
                    relation = "靠基座侧边界外 3 cm" if job["plan"].get("side") else "中心正上方"
                    self.last_result = (f"仿真已对准 {job['binding']['id']} 的{relation}，高于顶面 {job['plan']['cm']} cm，"
                                        f"相对模型目标误差 {self.last_metrics['tcp_error_mm']:.2f} mm，未开合夹爪。")
                    return self.last_result
                self.last_result = "编码器反馈确认技能完成" + (
                    f"（夹爪开度目标 {-self.last_metrics['target_joint_deg']:.2f}°，实测 "
                    f"{-self.last_metrics['measured_joint_deg']:.2f}°，误差 {self.last_metrics['error_deg']:.2f}°，尚未验证抓取）"
                    if job["plan"]["skill"] == "gripper" else
                    f"（模型末端 XYZ 位移 {np.round(self.last_metrics['tcp_delta_mm'], 2).tolist()} mm，"
                    f"终点误差 {self.last_metrics['tcp_error_mm']:.2f} mm，尚无外部测量验证）")
                return self.last_result
            self.settled = None
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.hold()
            self.last_result = "技能已中止并请求保持：" + str(exc)
            return self.last_result
        return None
