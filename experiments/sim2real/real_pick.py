"""Locally reviewed real pickup. Model output has no access to Link.apply."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

import protections

if __package__:
    from .link import JOINTCTRL, validate_target
    from .pick_evidence import (CubeEvidence, contact_candidate, current_target, load_stats,
                                hover_drift, matched_scene, paired_feedback, request_hover, request_target)
    from .pick_path import GRIP_SQUEEZE_DEG, PHASES, HoverRoute, PickPose, Station, plan_high_hover, plan_route
    from .twin.grasp_path import objectives
    from .twin.path_mpc import HARD_DEG, HARD_MM, LEAD_MM, JointLead, PathMPC
    from .twin.payload import tcp_from_encoders
else:
    from link import JOINTCTRL, validate_target
    from pick_evidence import (CubeEvidence, contact_candidate, current_target, load_stats,
                               hover_drift, matched_scene, paired_feedback, request_hover, request_target)
    from pick_path import GRIP_SQUEEZE_DEG, PHASES, HoverRoute, PickPose, Station, plan_high_hover, plan_route
    from twin.grasp_path import objectives
    from twin.path_mpc import HARD_DEG, HARD_MM, LEAD_MM, JointLead, PathMPC
    from twin.payload import tcp_from_encoders


SURVEY = ("现场独立测量方块底面中心和边角，输入 /工位 X Y Z 偏角（基座系 mm、°）。"
          "沿方块边以中心留出 20×12 cm 平整净区，确认整臂路径清空。勿抄相机估计。")
CARRY = {"proof","lift","shake","lower"}
FREE_APPROACH = {"hover","approach"}
HOVER_START_LIMIT_M = .040
OBSERVATION_LOSS_S = 2.0
STALL_S = 8.0
REACHED_MM = 2.5
REACHED_DEG = .65
RELAXED_REACHED_MM = 12.0
RELAXED_REACHED_DEG = 2.0
ORIGIN_DEG = .4
J7_STAGE_TOL_DEG = 2.5
J7_LIVE_TOL_DEG = 25.0


def tcp_gap(q, other):
    return float(np.linalg.norm(tcp_from_encoders(q)[:3,3]-tcp_from_encoders(other)[:3,3]))


def hover_start_text(report):
    q = np.deg2rad(report["measured_deg"])
    flat = np.deg2rad(report["targets"]["startFlat"]["target_deg"])
    return (f"实测末端距厂家 startFlat {tcp_gap(q,flat)*1000:.1f} mm。"
            "从当前七轴姿态生成高位路径，无需先回零。未下发运动。")


def collision_notice():
    path = Path(__file__).resolve().parents[2]/"开发工具/z1_controller-master/config/config.xml"
    try:
        flag = ET.parse(path).findtext("collision/open","").strip()
    except (OSError,ET.ParseError):
        flag = ""
    if flag=="N":
        return "本机厂家配置文件里碰撞检测为关。运行状态需现场核实，请由熟悉 Z1 的人员调试。"
    return "请现场核实控制器碰撞保护和急停可用。配置文件不能证明当前运行状态。"
FAULTS = (ValueError,RuntimeError,OSError,IndexError,KeyError,TypeError,np.linalg.LinAlgError)


def hover_frame(scene):
    """Wait briefly for a usable frame without reusing the previous pose."""
    return bool(scene and scene.get("reference_reason")=="optical_table_pnp"
                and scene.get("position_source")=="grid_base_pnp"
                and (scene.get("cube_view") or {}).get("corner_status")=="six_vertices"
                and any(o["candidate"]=="yellow_cube" and not o.get("display_only")
                        for o in scene.get("objects",[])))


class RealPick:
    """One manual consent per phase. A worker can only build geometric candidates."""
    def __init__(self, link, record, *, hover_only=False):
        if link.demo or link.port is None:
            raise ValueError("仅限实机手动入口")
        self.link,self.record = link,record
        self.hover_only = hover_only
        self.mpc = PathMPC() if hover_only else None
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="z1-geometry")
        self.station = self.future = self.route = self.evidence = None
        self.waypoints = None
        self.state,self.message = "idle",""
        self.token = self.index = 0
        self.engaged = self.reviewed = False
        self.grip = None
        self.encoder_gaps = None
        self.tracking = None
        self.last_stop = ""

    def shutdown(self):
        self.cancel()
        self.pool.shutdown(wait=False,cancel_futures=True)

    @property
    def pending(self):
        return self.state=="ready"

    @property
    def high_hover(self):
        return self.hover_only and isinstance(self.route,HoverRoute) and self.route.stage.name=="hover"

    @property
    def can_review(self):
        return (self.state=="preview" and self.route is not None and not self.hover_only
                and not self.engaged and not self.reviewed)

    @property
    def can_confirm(self):
        if not (self.pending and (self.high_hover if self.hover_only else self.reviewed)
                and self.evidence is not None):
            return False
        if not protections.ENFORCE_VISION_PAIRING:
            return True
        return (self.lost_since is None and self.evidence.count>=3
                and self.evidence.last_good>self.stage_stamp)

    @property
    def occupied(self):
        return self.state in ("acquiring","calculating","ready","following")

    @property
    def segment(self):
        return self.route.segments[self.index]

    @property
    def button(self):
        if self.state=="preview":
            return "仅显示目标点" if self.route is None else "仅预览 · 视觉估计"
        if self.state=="acquiring":
            return "等待黄块角点"
        if self.state=="calculating":
            return "检查路径中…"
        if self.state=="following":
            return "执行中 · "+PHASES[self.segment.name]
        if self.pending and not self.can_confirm:
            return "等待画面与编码器配对"
        if self.hover_only:
            return "执行 · 仅高位对准"
        return "执行 · "+PHASES[self.segment.name] if self.pending else "执行预览目标"

    def execution_hint(self, phrase):
        """Execution requests in chat must not replace the path or press its button."""
        text = phrase.strip().rstrip("。！!")
        if text=="/apply" and self.state=="idle":
            return None
        if text not in ("/apply","/执行","执行","直接执行","确认执行","开始执行","执行路径","执行这条路径"):
            return None
        if self.hover_only:
            return ("请在现场点击「执行 · 仅高位对准」。" if self.can_confirm else
                    self.message or "请先生成高位路径。")
        if self.state=="idle":
            return "当前没有有效抓取路径。请重新发送「夹起黄色方块」。"
        if self.state=="preview":
            return self.message
        if self.can_confirm:
            return f"请先核对当前路径和现场，再点「{self.button}」。文字不会启动抓取。"
        return self.button+"。"+self.message

    def cancel(self):
        if self.future is not None:
            self.future.cancel()
        if self.engaged:
            self.link.hold()
        self.route = self.future = self.evidence = self.waypoints = None
        self.start_scene = None
        self.grip = None
        self.encoder_gaps = None
        self.reviewed = False
        self.state,self.message,self.engaged = "idle","",False
        self.token += 1

    def survey(self, text, now):
        if self.hover_only:
            raise ValueError("仅高位对准，使用 OpenMV 的水平坐标，不接受手量工位")
        if not text:
            return SURVEY
        if self.engaged:
            raise ValueError("抓取过程中不能更换工位")
        if self.state!="idle":
            raise ValueError("已有任务，不能登记下一次夹取工位")
        self.station = None
        point = Station.parse(text)
        self.station = point
        self.survey_time = now
        self.record("pick_station",bottom_mm_yaw_deg=point.numbers(),source="operator_survey")
        return f"本次工位 {point.numbers()}，仅供下一次夹取预览。确认摆位后再发抓取指令。"

    def _feedback(self):
        q,status = self.link.snapshot()
        if q is None or not np.isfinite(q).all() or self.link.mode not in (1,JOINTCTRL):
            raise ValueError("Z1 编码器反馈中断或控制模式变化，"+status)
        return q

    def propose(self, response, scene, now):
        if self.engaged or self.state=="calculating":
            raise ValueError("已有抓取任务")
        self.cancel()
        if not 0<=now-response["started"]<30:
            raise ValueError("语义请求已过期")
        if self.hover_only:
            if response["answer"].get("pick_request") is not None:
                raise ValueError("当前窗口仅开放空载高位对准")
            item,decision = request_hover(response["question"],response["answer"].get("hover_request"),
                                          response["semantics"])
            if not hover_frame(scene):
                self.item,self.decision = item,decision
                self.state,self.deadline = "acquiring",now+1.5
                self.message = "等待 OpenMV 确认当前黄块角点。"
                return self.message
            station = None
        else:
            item,decision = request_target(response["question"],response["answer"]["pick_request"],
                                           response["semantics"])
            station = self.station if self.station is not None and 0<=now-self.survey_time<=300 else None
        self.station = None
        return self._plan(item,decision,station,scene,now)

    def review_preview(self, token, text, scene, now):
        """Replan the selected instance from fresh measurements. Never start motion."""
        if not self.can_review or token!=self.token:
            raise ValueError("预览已更换或取消，请核对当前路径")
        if now>self.deadline:
            self.cancel()
            raise ValueError("预览已过期，请重新发送夹取指令")
        station = Station.parse(text)
        # A measurement belongs to this preview only, never to the next request.
        try:
            result = self._plan(self.item,self.decision,station,scene,now)
        except FAULTS:
            self.cancel()
            raise
        self.record("pick_station",bottom_mm_yaw_deg=station.numbers(),source="operator_survey",
                    target=self.item["id"],preview_token=token)
        return result

    def _plan(self, item, decision, station, scene, now, *, rebase=False):
        if not scene or (protections.ENFORCE_VISION_PAIRING and not 0<=now-scene["timestamp_monotonic"]<.5):
            raise ValueError("OpenMV 画面过期")
        if self.hover_only:
            if decision.task!="above" or station is not None:
                raise ValueError("仅允许生成高位对准路径")
            actual = current_target(item,scene)
            if rebase:
                # Refresh only the start. The approved object and nominal XY
                # may not drift cumulatively as new frames arrive.
                hover_drift(item,scene,PickPose.camera_estimate(item))
                actual = item
            station = PickPose.camera_estimate(actual)
            q = self._feedback()
            if not rebase:
                self.preview_start = q.copy()
            elif tcp_gap(q,self.preview_start)>HOVER_START_LIMIT_M+1.e-9:
                raise ValueError("预览起点变化超过 40 mm，请从当前位置重新规划")
            self.tracking = None
            self.evidence = None
            self.start_scene = scene
        elif station is None:
            actual = current_target(item,scene)
            station = PickPose.camera_estimate(actual)
            if protections.ENFORCE_SURVEYED_STATION:
                # Only a preview. The camera frame need not carry a joint packet.
                q,_ = self.link.snapshot()
                if q is None:
                    self.waypoints = np.array([goal[:3,3] for _,goal,_ in objectives(actual,decision)])
                    self.item,self.decision = actual,decision
                    self.state,self.deadline = "preview",now+45
                    self.message = "已标出方块附近的目标点。Z1 暂无反馈，未计算机械臂起点或下发运动。"
                    return self.message
            else:
                # Protection bypass: use the OpenMV estimate as the work station.
                q = self._feedback()
        else:
            q = self._feedback()
            if protections.ENFORCE_SURVEYED_STATION and self.state=="preview" and np.max(abs(q-self.origin))>np.deg2rad(ORIGIN_DEG):
                raise ValueError("预览后七轴起点已改变，请重新发送夹取指令")
            try:
                actual = matched_scene(item,scene,station,q)
            except ValueError:
                if protections.ENFORCE_VISION_PAIRING:
                    raise
                actual = item
        obstacles = [o for o in scene["objects"] if o["instance_id"]!=item["instance_id"]]
        self.obstacles = {o["id"]:np.asarray(o["center_m"]) for o in obstacles}
        self.origin = q.copy()
        self.item,self.decision = actual,decision
        self.reviewed = isinstance(station,Station) or not protections.ENFORCE_SURVEYED_STATION
        discrepancy = scene["cube_view"].get("pnp_vs_surface_mm")
        self.discrepancy = None if discrepancy is None else round(float(np.linalg.norm(discrepancy[:2])),1)
        self.route = None
        self.token += 1
        self.index = 0
        self.deadline = now+20
        planner = plan_high_hover if self.hover_only else plan_route
        self.future = self.pool.submit(planner,station,actual,decision,q,obstacles)
        self.state = "calculating"
        self.message = ("已读取 Z1 当前姿态，正在生成空载高位对准路径。" if self.hover_only else
                        "已自动读取 Z1 当前姿态，正在规划抓取路径。")
        return self.message

    def _refresh_start(self, q, scene, now):
        """Replace a drifting start before a click, without issuing any motion."""
        if not protections.ENFORCE_VISION_PAIRING and scene is None:
            return None
        shift = tcp_gap(q,self.preview_start)
        if shift>HOVER_START_LIMIT_M+1.e-9:
            raise ValueError(f"预览起点变化 {shift*1000:.1f} mm，超过 40 mm，请从当前位置重新规划")
        if np.max(abs(q-self.origin))<=np.deg2rad(.4) and tcp_gap(q,self.origin)<=.0025:
            return None
        self.record("pick_rebase",offset_mm=round(shift*1000,2),start_deg=np.rad2deg(q).tolist())
        self._plan(self.item,self.decision,None,scene,now,rebase=True)
        self.message = f"起点变化 {shift*1000:.1f} mm，正在从实测姿态更新同一高位目标的路径。"
        return self.message

    def _arm(self, now):
        self.tracking = None
        self.state = "ready"
        self.deadline = now+45
        self.stage_stamp = now if self.high_hover else self.evidence.last_good
        self.token += 1
        phase = self.segment.name
        prompt = {"hover":"夹爪保持开度，不下探。请确认整臂范围清空、急停可用后再点击。",
                  "approach":"确认整臂扫掠范围已清空、工位与摆放一致，急停在手边。",
                  "descend":"请从工作区外确认目标位于张开的两指之间，指尖下方无障碍。",
                  "seat":"请确认两指均已越过方块顶面，未碰桌。",
                  "close":"请确认只有方块位于两指之间。",
                  "proof":"仅检测到可能接触。目视确认两指夹住方块后才可试提。",
                  "lift":"已见方块随动。目视确认未滑动后才可继续抬升。",
                  "shake":"确认夹持稳定且周边清空后才可小幅往返。",
                  "lower":"当前保持夹持。需要放回时，请确认原位置空闲。",
                  "release":"请确认方块已由板面支撑后再张开。",
                  "unseat":"确认已松开且无卡滞。",
                  "withdraw":"确认向上撤离路径通畅。"}[phase]
        estimate = (f"路径 MPC，最快约 {self.segment.duration/self.mpc.cruise:.0f} 秒。"
                    if phase in FREE_APPROACH else f"预计 {self.segment.duration:.1f} 秒。")
        self.message = f"待确认 · {PHASES[phase]}，"+estimate+prompt
        return self.message

    def _finish_plan(self, now, scene, rgb):
        route = self.future.result()
        self.future = None
        self.route = route
        self.record("pick_preflight",**route.report(),surveyed=self.reviewed,
                    target=self.item["id"],decision=vars(self.decision),pnp_vs_surface_xy_mm=self.discrepancy,
                    other_detected_objects=list(self.obstacles))
        if self.hover_only and (not self.high_hover or np.any(route.stage.q[:,6]!=self.origin[6])):
            raise ValueError("只接受保持原开度的单段高位路径")
        if self.segment.name in FREE_APPROACH and (self.high_hover or self.reviewed):
            # Check the optimizer before the operator can confirm the approach.
            if self.mpc is None:
                self.mpc = PathMPC()
            position = tcp_from_encoders(self.origin)[:3,3]*1000
            self.mpc.reset()
            _,info = self.mpc.solve(self.segment,0.,self.mpc.step,position,position,position,0.)
            self.record("pick_mpc_ready",**info)
            self.mpc.reset()
        if self.hover_only:
            self.evidence = CubeEvidence(self.item,self.start_scene,route.station,
                                         min_finger_z=route.min_finger_z)
            self.lost_since = None
            report = route.report()
            detail = (f"基座系末端目标 {report['tcp_end_mm']} mm，"
                      f"最大关节行程 {report['max_travel_deg']:.1f}°。")
            return detail + self._arm(now)
        down = next(s for s in route.segments if s.name=="descend")
        detail = (f"下探段指尖离板最小值 {down.min_mm[0]:.1f} mm，"
                  f"固定指离方块 {down.min_mm[2]:.1f} mm。")
        mismatch = (f"两种视觉定位水平差 {self.discrepancy:g} mm。"
                    if self.discrepancy is not None and self.discrepancy>10 else "")
        if not self.reviewed:
            self.state = "preview"
            self.deadline = now+45
            self.message = (mismatch+"黄线为视觉估计路径，仅供预览。缺少独立实测工位。"
                            "已有独立实测值时可用 /工位 X Y Z 偏角 重新算路。未下发。")
            return self.message
        q = self._feedback()
        if not scene:
            raise ValueError("缺少预检后的相机帧")
        try:
            matched_scene(self.item,scene,route.station,q)
        except ValueError:
            if protections.ENFORCE_VISION_PAIRING:
                raise
        self.evidence = CubeEvidence(self.item,scene,route.station)
        if not self.evidence.observe(scene,rgb,now,self.segment.name) and protections.ENFORCE_VISION_PAIRING:
            raise ValueError("预检后缺少对应的实拍目标")
        if np.max(abs(self.origin-q))>np.deg2rad(ORIGIN_DEG):
            raise ValueError("规划期间起点变化，请重新发出指令")
        self.lost_since = None
        self.grip = None
        return mismatch+detail+self._arm(now)

    def _visible(self, scene, rgb, now):
        if scene and protections.ENFORCE_COLLISION_AND_LIMITS:
            for o in scene["objects"]:
                if o["candidate"]=="yellow_cube":
                    continue
                if o["id"] not in self.obstacles or np.linalg.norm(
                        self.obstacles[o["id"]]-o["center_m"])>.012:
                    raise ValueError("工作区其他物体出现或移动")
        if self.evidence.observe(scene,rgb,now,self.segment.name):
            self.lost_since = None
            return True
        if self.lost_since is None:
            self.lost_since = now
        if not protections.ENFORCE_VISION_PAIRING:
            return True
        if now-self.lost_since>OBSERVATION_LOSS_S:
            cause = self.evidence.missing or "方块局部跟踪中断"
            raise ValueError(f"观测连续丢失 {now-self.lost_since:.2f} 秒，最后一帧{cause}")
        return False

    def confirm(self, token, scene, rgb, now):
        if not self.pending or token!=self.token or not (self.high_hover if self.hover_only else self.reviewed):
            raise ValueError("没有对应的可执行预览")
        if now>self.deadline:
            self.cancel()
            raise ValueError("预览已过期")
        q = self._feedback()
        stage = self.segment
        if not self._visible(scene,rgb,now) or not self.can_confirm:
            raise ValueError("等待连续画面与编码器配对")
        if not self.engaged:
            if self.high_hover:
                if scene is not None:
                    try:
                        hover_drift(self.item,scene,self.route.station,min_finger_z=self.route.min_finger_z)
                    except ValueError:
                        if protections.ENFORCE_VISION_PAIRING:
                            raise
                    paired_feedback(scene,q)
                refresh = self._refresh_start(q,scene,now)
                if refresh:
                    return refresh
            else:
                if scene is not None:
                    try:
                        matched_scene(self.item,scene,self.route.station,q)
                    except ValueError:
                        if protections.ENFORCE_VISION_PAIRING:
                            raise
            if np.max(abs(q-self.origin))>np.deg2rad(ORIGIN_DEG):
                raise ValueError("起点已改变，请重新规划")
            if self.high_hover:
                if protections.ENFORCE_COLLISION_AND_LIMITS and not self.link.limits[6,0]<=q[6]<=self.link.limits[6,1]:
                    raise ValueError("无法保持当前夹爪开度")
                self.hover_opening = q[6]
        else:
            if self.link.mode!=JOINTCTRL or self.link.goal is None:
                raise ValueError("关节控制已经中断")
            self._within(q,stage.q[0],settled=True)
            if stage.name not in CARRY|{"release"} and abs(q[6]-stage.q[0,6])>np.deg2rad(J7_STAGE_TOL_DEG):
                raise ValueError("夹爪开度与该阶段起点不一致")
            if stage.name in CARRY:
                self._gripping(q,now)
                if protections.ENFORCE_VISION_PAIRING and stage.name!="proof" and self.evidence.rises<3:
                    raise ValueError("缺少连续的方块随动图像")
        self.encoder_gaps = self.route.checker.monitor(q)
        if protections.ENFORCE_VISION_PAIRING and stage.name=="release" and abs(self.evidence.details.get("tcp_rise_mm",1e3))>3:
            raise ValueError("放回高度未通过核对")
        if protections.ENFORCE_VISION_PAIRING and stage.name in ("seat","close") and self.evidence.details.get("jaw_iou",0)<.10:
            raise ValueError("方块与夹爪的位置尚未对齐")
        if not self.engaged:
            self.link.apply(q.copy())
            self.engaged = True
        self.state = "following"
        self.elapsed = 0.
        self.started = self.tick = now
        self.settled = self.contact_since = None
        self.command = stage.q[0].copy()
        if stage.name in FREE_APPROACH:
            self.mpc.reset()
            self.command = q.copy()
            self.hover_correction = np.zeros(6)
            self.progress_q = q.copy()
            self.lag_since = np.full(6,np.nan)
            self.follow_credit = 0.
            self.last_credit = now
            self.last_stop = ""
            self.tracking = None
        if stage.name in CARRY|{"release"}:
            self.command[6] = self.hold_ref
        self.message = f"执行中 · {PHASES[stage.name]}。停止按钮可中断。"
        self.record("pick_started",phase=stage.name,operator_confirmed=True,
                    start_deg=np.rad2deg(q).tolist(),target_deg=np.rad2deg(stage.q[-1]).tolist())
        return self.message

    def _within(self, q, reference, *, settled=False):
        arm = np.max(abs(q[:6]-reference[:6]))
        tcp = tcp_gap(q,reference)
        if protections.ENFORCE_STALL_STOP and (arm>np.deg2rad(HARD_DEG) or tcp>HARD_MM*.001):
            raise ValueError(f"跟踪偏差过大，末端 {tcp*1000:.1f} mm，关节 {np.rad2deg(arm):.2f}°")
        if protections.ENFORCE_STALL_STOP:
            reach_deg, reach_mm = REACHED_DEG, REACHED_MM
        else:
            reach_deg, reach_mm = RELAXED_REACHED_DEG, RELAXED_REACHED_MM
        reached = arm<=np.deg2rad(reach_deg) and tcp<=reach_mm*.001
        if settled and not reached and protections.ENFORCE_STALL_STOP:
            raise ValueError("编码器尚未稳定到预览起点")
        return reached

    def _gripping(self, q, now):
        try:
            stats = load_stats(self.link.gripper_window(now),now)
        except ValueError:
            if protections.ENFORCE_VISION_PAIRING:
                raise
            return dict(opening_deg=float(-np.rad2deg(q[6])),tau_nm=0.,span_deg=0.,speed=0.)
        if (self.grip is None or abs(q[6]-self.grip)>.08 or
                stats["tau_nm"]<.10 or stats["span_deg"]>2.5):
            if protections.ENFORCE_VISION_PAIRING:
                raise ValueError("夹爪负载或开度变化，夹持待核查")
        return stats

    def _watch_lag(self, q, now, error, axis, distance, done):
        """Credit measured progress of a late joint, never another motor's travel."""
        gap = abs(error)
        # Reference motion, FK cancellation and timestamp noise do not count.
        # The 19:00 J3 plateaus span <0.015 degrees per attempt.
        active = gap>=max(np.deg2rad(.15),.8*gap[axis])
        if done or distance>=.001:
            active[axis] = True
        toward = (q[:6]-self.progress_q[:6])*np.sign(error)
        moving = toward>=np.deg2rad(.005)
        fresh = np.isnan(self.lag_since)
        age = np.where(fresh,0.,now-self.lag_since)
        if active[axis] and moving[axis] and not fresh[axis] and not done:
            # Give back time spent waiting on a demonstrably slow encoder.
            # Never extend an unresponsive or settling pose indefinitely.
            credit = min(max(0.,now-self.last_credit),age[axis],2.)
            self.follow_credit = min(self.segment.duration,self.follow_credit+credit)
            self.last_credit = now
        reset = ~active | moving | fresh
        self.progress_q[:6][reset] = q[:6][reset]
        self.lag_since[reset] = now
        self.lag_since[~active] = np.nan
        waiting = np.where(reset,0.,age)
        late = int(np.argmax(waiting))
        self.tracking.update(wait_s=round(float(waiting[late]),3),
                             credit_s=round(float(self.follow_credit),3))
        if protections.ENFORCE_STALL_STOP and waiting[late]>STALL_S:
            raise ValueError(f"{PHASES[self.segment.name]}跟随停滞，J{late+1} 连续 {waiting[late]:.2f} 秒未向目标推进，"
                             f"偏差 {np.rad2deg(gap[late]):.2f}°，末端误差 {distance*1000:.1f} mm")

    def _approach_step(self, q, now, dt):
        """One clock for both empty approaches. Only the pick path may open J7."""
        stage = self.segment
        ref = stage.at(self.elapsed)
        position = tcp_from_encoders(q)[:3,3]*1000
        reference = tcp_from_encoders(ref)[:3,3]*1000
        command = tcp_from_encoders(self.command)[:3,3]*1000
        distance = float(np.linalg.norm(reference-position))*.001
        applied = float(np.linalg.norm(command-position))*.001
        error = self.command[:6]-q[:6]
        arm = abs(error)
        axis = int(np.argmax(arm))
        lead = JointLead(q,position)
        envelope = max(lead.bound_mm(self.command),lead.bound_mm(ref))
        self.tracking = dict(seconds=round(self.elapsed,3),duration_s=round(stage.duration,3),
                             reference_mm=round(distance*1000,3),command_mm=round(applied*1000,3),
                             remaining_mm=round(float(np.linalg.norm(stage.xyz[-1]*1000-position)),2),
                             axis=f"J{axis+1}",axis_deg=round(float(np.rad2deg(arm[axis])),3),
                             envelope_mm=round(envelope,3),rate=0.,wait_s=0.,catching_up=False)
        self._within(q,self.command)
        reached = self._within(q,ref)
        done = self.elapsed>=stage.duration
        opening = self.hover_opening if self.high_hover else stage.q[-1,6]
        if done and reached and abs(q[6]-opening)<=np.deg2rad(J7_STAGE_TOL_DEG):
            if self.settled is None:
                self.settled = now
            if now-self.settled>=.25:
                return self._advance(q,now,None)
            return None
        self.settled = None
        self._watch_lag(q,now,error,axis,applied,done)

        if dt<=0:
            return None
        elapsed = self.elapsed
        correction = self.hover_correction.copy()
        if not done:
            advance,info = self.mpc.solve(stage,self.elapsed,dt,position,reference,command,
                                          float(np.rad2deg(arm[axis])),envelope_mm=envelope)
            advance = self.mpc.limit_advance(stage,self.elapsed,dt,advance,lead)
            self.tracking.update(info)
            self.tracking["rate"] = round(self.mpc.rate,4)
            if advance<=0.:
                self.tracking["catching_up"] = True
                return None
            elapsed = min(stage.duration,self.elapsed+advance)
        elif self.high_hover and not reached:
            self.tracking["controller"] = "endpoint_trim"
            bound = np.deg2rad(1.5)
            correction = np.clip(correction+.8*dt*(ref[:6]-q[:6]),-bound,bound)
        else:
            # Wait for the reviewed open pose. Never trim a pick trajectory
            # beyond that endpoint or transition into descent during catch-up.
            self.tracking["catching_up"] = True
            return None
        cmd = stage.at(elapsed)
        cmd[:6] += correction
        if self.high_hover:
            cmd[6] = self.hover_opening
        cmd = np.clip(cmd,self.link.limits[:,0],self.link.limits[:,1])
        if protections.ENFORCE_STALL_STOP and (lead.bound_mm(cmd)>LEAD_MM or tcp_gap(q,cmd)*1000>LEAD_MM):
            self.mpc.rate = 0.
            self.tracking.update(rate=0.,catching_up=True)
            return None
        validate_target(cmd,q,self.link.limits)
        self._within(q,cmd)
        self.route.checker.screen(cmd,"approach",initial=self.origin)
        if self.high_hover:
            self.link.retarget(cmd,hover_dt=dt)
        else:
            self.link.retarget(cmd,approach_dt=dt)
        self.elapsed,self.hover_correction = elapsed,correction
        self.command = cmd
        return None

    def _advance(self, q, now, stats):
        name = self.segment.name
        self.record("pick_phase",phase=name,measured_deg=np.rad2deg(q).tolist(),
                    tcp_m=tcp_from_encoders(q)[:3,3].tolist(),load=stats,vision=self.evidence.details,
                    encoder_desk_and_edge_mm=self.encoder_gaps)
        result = PHASES[name]+"阶段结束。"
        if name=="hover":
            xyz = (tcp_from_encoders(q)[:3,3]*1000).round(1).tolist()
            self.cancel()
            return f"已到高位并请求保持。编码器末端 {xyz} mm。未下探或抓取。"
        if name=="close":
            try:
                self.evidence.anchor_contact()
            except ValueError:
                if protections.ENFORCE_VISION_PAIRING:
                    raise
            self.grip = q[6]
            # Keep the checked close endpoint for contact evidence, then squeeze
            # GRIP_SQUEEZE_DEG tighter while carrying the block.
            self.hold_ref = self.command[6]+np.deg2rad(GRIP_SQUEEZE_DEG)
        if name=="proof":
            result = "已记录短距离试提及连续方块随动。"
        if name=="lift":
            result = "已到持物高度，仍观察到方块跟随。"
        if name=="shake":
            result = f"轨迹结束，实拍与编码器共同确认 {self.evidence.beats//3}/{self.decision.cycles} 次往返。"
        if name=="release":
            self.grip = None
            self.evidence.anchor = None
        self.index += 1
        if self.index==len(self.route.segments):
            self.cancel()
            return result+"已停止推进，核对实拍确认方块落位。"
        return result+self._arm(now)

    def _follow(self, q, now):
        stage = self.segment
        name = stage.name
        dt = min(.05,now-self.tick)
        self.tick = now
        credit = self.follow_credit if name in FREE_APPROACH else 0.
        if protections.ENFORCE_STALL_STOP and now-self.started > 2.5*stage.duration+15.+credit:
            raise ValueError(f"{PHASES[name]}超时")
        if self.link.mode!=JOINTCTRL:
            if self.index==0 and now-self.started<1.2:
                return None
            raise ValueError("未保持 JOINTCTRL")
        if abs(q[6]-self.command[6])>np.deg2rad(J7_LIVE_TOL_DEG):
            raise ValueError("J7 偏差过大，停止推进")
        if name in FREE_APPROACH:
            return self._approach_step(q,now,max(0.,dt))
        arm_ready = self._within(q,self.command)
        stats = None
        if name in CARRY:
            stats = self._gripping(q,now)
        elif name in ("close","release"):
            stats = load_stats(self.link.gripper_window(now),now)
        if name=="close":
            if contact_candidate(stats,-np.rad2deg(self.command[6]),self.route.contact_deg):
                if self.contact_since is None:
                    self.contact_since = now
                if now-self.contact_since>=.25:
                    return self._advance(q,now,stats)
                return None
            self.contact_since = None
        if self.elapsed<stage.duration:
            if not arm_ready:
                return None
            self.elapsed = min(stage.duration,self.elapsed+max(0.,dt))
            cmd = stage.at(self.elapsed)
            if name in CARRY:
                cmd[6] = self.hold_ref
            if name=="release":
                cmd[6] = min(cmd[6],self.hold_ref)
            # Near a nominal boundary advance only towards the permitted interval.
            cmd = np.clip(cmd,self.link.limits[:,0],self.link.limits[:,1])
            validate_target(cmd,q,self.link.limits)
            self.link.retarget(cmd)
            self.command = cmd
            return None
        if self.settled is None:
            self.settled = now
        if name=="close":
            if now-self.settled>3.0:
                if protections.ENFORCE_VISION_PAIRING:
                    raise ValueError("合拢后无持续负载和开度受阻证据，未试提")
                return self._advance(q,now,stats)
            return None
        if not arm_ready or (name not in CARRY and abs(q[6]-self.command[6])>np.deg2rad(J7_STAGE_TOL_DEG)):
            self.settled = now
            return None
        if now-self.settled<.25:
            return None
        if protections.ENFORCE_VISION_PAIRING and name in ("proof","lift","shake") and self.evidence.rises<3:
            if now-self.settled>3.0:
                raise ValueError("未见连续随动，不能确认方块离台")
            return None
        return self._advance(q,now,stats)

    def poll(self, scene, rgb, now):
        if self.state=="idle":
            return None
        if self.state=="preview":
            if now>self.deadline:
                self.cancel()
                return "估计路径已过期，未下发。请重新发送夹取指令。"
            return None
        try:
            if self.state=="acquiring":
                if now>self.deadline:
                    raise ValueError("没有清晰的黄块新帧，请重新生成高位路径")
                if hover_frame(scene):
                    return self._plan(self.item,self.decision,None,scene,now)
                return None
            if self.state=="calculating":
                if now>self.deadline:
                    raise ValueError("几何预检超时")
                if self.future.done():
                    return self._finish_plan(now,scene,rgb)
                return None
            q = self._feedback()
            if self.engaged:
                self.encoder_gaps = self.route.checker.monitor(q)
            if self.engaged and self.link.goal is None:
                raise ValueError("跟随已撤销")
            if self.pending and now>self.deadline:
                raise ValueError("阶段确认已过期")
            if self.engaged and self.pending and self.link.mode!=JOINTCTRL:
                raise ValueError("关节控制模式变化")
            if not self._visible(scene,rgb,now):
                if self.engaged and self.segment.name in FREE_APPROACH:
                    self.mpc.reset()
                self.tick = now
                return None
            if self.pending:
                if self.high_hover:
                    return self._refresh_start(q,scene,now)
                if self.grip is not None and self.segment.name in CARRY:
                    self._gripping(q,now)
                if not protections.REQUIRE_PHASE_CONFIRM and self.can_confirm:
                    return self.confirm(self.token,scene,rgb,now)
                return None
            if now-self.tick>=.018:
                return self._follow(q,now)
        except FAULTS as exc:
            label = "已请求保持，停止推进" if self.engaged else "未下发"
            phase = self.segment.name if self.route else "planning"
            resume = self.high_hover and self.engaged
            if resume:
                self.last_stop = str(exc)
            self.record("pick_stopped",phase=phase,reason=str(exc),tracking=self.tracking)
            self.cancel()
            hint = "。排除原因后可点「从当前位置重规划」，再点击执行。" if resume else ""
            return f"{label}。{exc}"+hint
        return None
