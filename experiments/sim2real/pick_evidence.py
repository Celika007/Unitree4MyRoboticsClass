"""Evidence for a supervised 5 cm block pickup, independent of model prose."""
import json
import re

import numpy as np
from scipy.spatial.transform import Rotation

import protections

if __package__:
    from .pick_path import finite_vector
    from .scene_planner import ASK, CONFLICT, INVALID, confirmed, mentioned_kinds
    from .twin.geometry import iou, invert, transform
    from .twin.language import Decision, Identity, parse
    from .twin.payload import tcp_from_encoders, yellow_roi
    from .twin.semantics import veto,verify
else:
    from pick_path import finite_vector
    from scene_planner import ASK, CONFLICT, INVALID, confirmed, mentioned_kinds
    from twin.geometry import iou, invert, transform
    from twin.language import Decision, Identity, parse
    from twin.payload import tcp_from_encoders, yellow_roi
    from twin.semantics import veto,verify


def unique_cube(scene):
    if not scene or scene.get("frame")!="z1_base" or not scene.get("fixed_reference") or (
            scene.get("geometry_source")!="mount_and_hole_pnp" or
            scene.get("reference_reason")!="optical_table_pnp"):
        raise ValueError("底座孔阵参考缺失")
    cubes = [o for o in scene["objects"] if o["candidate"]=="yellow_cube"]
    if len(cubes)!=1 or len(scene["cube_view"]["boxes"])!=1:
        raise ValueError("需要一块在画面中可独立定位的黄色方块")
    cube = cubes[0]
    source = scene.get("position_source","untagged_resting_estimate")
    if (source not in ("untagged_resting_estimate","grid_base_pnp") or cube.get("geometry")!=source
            or cube.get("held") or
            cube.get("display_only") or cube["size_m"]!=[.05]*3 or
            not 0 <= cube["fit_rms_vga_px"] <= 8 or cube.get("is_grasped")):
        raise ValueError("需要当前帧的五厘米方块角点测量")
    if source=="grid_base_pnp" and (scene["cube_view"].get("points")!=6
            or scene["cube_view"].get("corner_status")!="six_vertices"):
        raise ValueError("轮廓估计仅用于显示")
    return cube


def request_target(question, request, semantics):
    item = unique_cube(semantics)
    key = item["instance_id"]
    if item not in confirmed(semantics):
        raise ValueError("缺少该实例的 Qwen 图像复核")
    identity = Identity(key,item["candidate"],item["bbox_xywh_px"][0],item["generation"])
    decision = parse(json.dumps(request),[key])
    if (veto(question,[identity]) or verify(question,decision,identity) or
            re.search(r"放下|放回|递给|交给|不要|别抓|别夹|不抓|不夹|先不|禁止",question)
            or decision.task!="hold" or decision.trigger!="now" or
            decision.axis not in ("auto","y") or decision.cycles not in (0,1,2)):
        raise ValueError("当前工位只支持明确拿起同一黄色方块，可附带一或两次小幅左右往返")
    return item,decision


def request_hover(question, key, semantics):
    """Bind a single high alignment to an explicitly selected OpenMV instance."""
    item = unique_cube(semantics)
    if (item not in confirmed(semantics) or key!=item["id"] or item["geometry"]!="grid_base_pnp"
            or mentioned_kinds(question)!=["yellow_cube"] or not re.search("高位|高处|高空",question)
            or not re.search("对准|对齐|正上方|悬停|指向",question)
            or any(p.search(question) for p in (ASK,CONFLICT,INVALID))
            or re.search(r"别|不|禁止|取消|停下|停止|如果|假如|等到|下探|下降|晃|摇|张开|合拢|闭合|归零|[0-9?？]",question)):
        raise ValueError("仅支持对当前唯一黄块做空载高位对准。")
    return item,Decision("above",item["instance_id"])


def current_target(item, scene):
    """Resolve the selected object on the latest frame, independent of arm telemetry."""
    fresh = unique_cube(scene)
    if any(fresh[k]!=item[k] for k in ("instance_id","generation","id","geometry")):
        raise ValueError("方块已重新注册，请用新画面重新发出指令")
    return fresh


HOVER_XY_LIMIT_M = .040


def hover_drift(item, scene, pose, *, min_finger_z=None):
    """A fixed, empty high approach never follows depth noise or commands contact."""
    fresh = current_target(item,scene)
    xyz = finite_vector(fresh["center_m"],3,"黄块坐标")
    delta = float(np.linalg.norm(pose.center[:2]-xyz[:2]))
    if fresh["geometry"]!="grid_base_pnp":
        raise ValueError("需要 OpenMV 黄块观测")
    if min_finger_z is not None and min_finger_z-(xyz[2]+.025)<.003:
        raise ValueError("黄块顶面与预览夹爪路径间隙不足")
    if delta>HOVER_XY_LIMIT_M+1.e-9:
        raise ValueError(f"黄块位置发生变化，水平偏差 {delta*1000:.1f} mm，请重新生成路径")
    return delta


def paired_feedback(scene, q):
    if not protections.ENFORCE_VISION_PAIRING:
        return
    paired = scene.get("payload") or {}
    arm = finite_vector(paired.get("q_rad"),7,"图像配对关节")
    if (not abs(paired.get("age_ms",np.inf))<=120 or paired["mode"] not in (1,2)
            or np.max(abs(q-arm))>np.deg2rad(2.)):
        raise ValueError("最新图像与当前七轴反馈不一致")


def matched_scene(item, scene, station, q):
    fresh = current_target(item,scene)
    if protections.ENFORCE_VISION_PAIRING and np.linalg.norm(np.subtract(item["center_m"],fresh["center_m"]))>.020:
        raise ValueError("方块在等待期间发生位移")
    if protections.ENFORCE_SURVEYED_STATION:
        station.agrees(fresh)
    paired_feedback(scene,q)
    return fresh


def load_stats(samples, now):
    """250 Hz packet evidence. Neither a motor torque peak nor a closed angle is a grip."""
    rows = np.asarray(samples,float)
    if (rows.ndim!=2 or rows.shape[1]!=4 or len(rows)<10 or not np.isfinite(rows).all()
            or not 0<=now-rows[-1,0]<.10 or not .10<=np.ptp(rows[:,0])<=.30
            or np.any(np.diff(rows[:,0])<=0) or np.max(np.diff(rows[:,0]))>.12):
        raise ValueError("J7 反馈缺失或不连续")
    angle,tau,speed = np.median(rows[:,1:],axis=0)
    # Operational stop on an unexplained sustained load. This is a signal check,
    # not a calibrated contact force or a replacement for the robot's protections.
    if np.max(abs(rows[:,2]))>8. or np.median(abs(rows[-8:,2]))>6.:
        raise ValueError("J7 力矩异常，停止推进")
    return dict(opening_deg=float(-np.rad2deg(angle)),tau_nm=float(tau),
                span_deg=float(np.rad2deg(np.ptp(rows[:,1]))),speed=float(speed))


def contact_candidate(stats, opening_ref, expected):
    """Require a stalled closing jaw near the geometric contact, before the empty stop."""
    observed = stats["opening_deg"]
    return (abs(observed-expected)<5. and .4<=observed-opening_ref<=30. and
            stats["span_deg"]<1.0 and abs(stats["speed"])<.15 and stats["tau_nm"]>=.20)


class CubeEvidence:
    """Local yellow pixels follow the same block when resting-plane PnP is occluded."""
    def __init__(self, item, scene, station, *, min_finger_z=None):
        self.item = item
        self.station = station
        self.min_finger_z = min_finger_z
        x,y,w,h = scene["cube_view"]["boxes"][0]
        self.box = np.array([x,y,x+w,y+h],float)
        self.area = w*h
        self.start = self.box.copy()
        self.anchor = None
        self.last = self.last_good = None
        self.count = self.rises = 0
        self.offset = self.shake_origin = None
        self.beats = 0
        self.carried = False
        self.details = {}
        self.missing = ""

    def _missing(self,reason):
        self.missing = reason
        return False

    def anchor_contact(self):
        if self.count<3 or self.details.get("jaw_iou",0)<.10:
            raise ValueError("夹爪与方块的图像位置未能相互验证")
        self.anchor = (self.center.copy(),self.tip.copy(),self.tcp.copy())
        if self.station is not None:
            self.offset = invert(tcp_from_encoders(self.joints)) @ transform(
                self.station.center,self.station.rotation)
        self.rises = 0

    def display(self, sample, measured, now):
        """A rigid hypothesis for the viewer only, never a control observation."""
        if (not self.carried or self.anchor is None or self.offset is None or
                measured is None or self.last!=self.last_good or not 0<=now-self.last_good<.5):
            return sample
        T = tcp_from_encoders(measured) @ self.offset
        quat = Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]
        cube = dict(self.item,center_m=T[:3,3].tolist(),quat_wxyz=quat.tolist(),
                    display_only=True,control_valid=False,geometry="observed_co_motion_fk")
        others = [o for o in sample["objects"] if o["candidate"]!="yellow_cube"]
        return dict(sample,objects=others+[cube])

    def _beat(self):
        if self.shake_origin is None:
            self.shake_origin = self.tcp.copy(),self.tip.copy(),self.center.copy()
        tcp,tip,center = self.shake_origin
        expected,visible = self.tip-tip,self.center-center
        travel = self.tcp[1]-tcp[1]
        k = self.beats%3
        if k==2:
            passed = abs(travel)<.005 and np.linalg.norm(visible)<6
        else:
            passed = ((travel if not k else -travel)>.010 and np.linalg.norm(expected)>4
                      and np.dot(expected,visible)>.45*np.dot(expected,expected))
        if passed:
            self.beats += 1

    def observe(self, scene, rgb, now, phase):
        if not scene or rgb is None:
            return self._missing("没有新的 OpenMV 画面")
        if not scene.get("fixed_reference"):
            return self._missing("底座及孔阵正在重定位")
        stamp = scene["timestamp_monotonic"]
        if not 0<=now-stamp<=.5:
            return self._missing("画面时间戳已失效")
        if scene.get("reference_reason")!="optical_table_pnp":
            return self._missing("固定参考不完整")
        if self.last is not None and stamp<=self.last:
            return stamp==self.last_good
        self.missing = ""
        self.last = stamp
        if protections.ENFORCE_VISION_PAIRING and len(scene["cube_view"]["boxes"])>1:
            raise ValueError("出现多个黄色候选")
        cube_items = [o for o in scene["objects"] if o["candidate"]=="yellow_cube"]
        if protections.ENFORCE_VISION_PAIRING and len(cube_items)>1:
            raise ValueError("目标不唯一")
        if phase=="hover":
            # The only target observation is the cube on the current OpenMV
            # image. Feedback timestamps are checked separately from its pose.
            view = scene["cube_view"]
            if (not cube_items or not view["boxes"] or view.get("corner_status")!="six_vertices"
                    or cube_items[0].get("display_only") or cube_items[0].get("held")):
                reason = {"no_outline":"局部未见黄块","ambiguous":"黄块轮廓不唯一",
                          "flow_mismatch":"黄块位移未通过光流复核",
                          "weak_edges":"黄块边缘不清","insufficient_vertices":"黄块六边不完整",
                          "pose_rejected":"黄块位姿拟合未通过","waiting":"等待黄块重新注册"
                          }.get(view.get("corner_status"),"黄块跟踪未确认")
                return self._missing(reason)
            delta = hover_drift(self.item,scene,self.station,min_finger_z=self.min_finger_z)
            paired = scene.get("payload") or {}
            if protections.ENFORCE_VISION_PAIRING and (
                    paired.get("q_rad") is None or paired.get("mode") not in (1,2)
                    or not abs(paired.get("age_ms",np.inf))<=120):
                return self._missing("图像未配到有效编码器反馈")
            if paired.get("q_rad") is not None:
                finite_vector(paired["q_rad"],7,"配对关节")
            self.details = dict(frame_stamp=stamp,xy_drift_mm=round(float(delta)*1000,2),
                                is_grasped=None,source="grid_base_pnp",edge_source=view.get("edge_source"))
            self.last_good = stamp
            self.count += 1
            return True
        if phase=="approach":
            if not cube_items:
                return False
            current = cube_items[0]
            if protections.ENFORCE_VISION_PAIRING and any(current[k]!=self.item[k] for k in ("instance_id","generation")):
                raise ValueError("接近时目标已经重新注册")
            if protections.ENFORCE_SURVEYED_STATION:
                self.station.agrees(current)
        # Once the tool covers the top face, the table estimator can no longer
        # supply the target. Keep the original ROI; never switch to a new box.
        size = self.start[2:]-self.start[:2]
        box = yellow_roi(rgb,self.box,self.area,partial_size=size if phase!="approach" else None)
        if box is None:
            return False
        if not np.all((box[2:]-box[:2])>=.70*size):
            return False
        payload = scene.get("payload") or {}
        if (payload.get("tcp_px") is None or payload.get("jaw_xyxy") is None
                or (protections.ENFORCE_VISION_PAIRING and abs(payload.get("age_ms",np.inf))>120)):
            return False
        self.tip = finite_vector(payload["tcp_px"],2,"夹爪投影")
        self.tcp = finite_vector(payload["tcp_m"],3,"末端位置")
        if self.station is not None:
            self.joints = finite_vector(payload.get("q_rad"),7,"配对关节")
        jaw = finite_vector(payload["jaw_xyxy"],4,"夹爪框")
        # Track the observed lower edge. A descending finger changing the top
        # of the visible silhouette must not count as upward block travel.
        self.center = np.array([.5*(box[0]+box[2]),box[3]])
        overlap = iou(box,jaw)
        delta_px = float(np.linalg.norm(self.center-[.5*(self.start[0]+self.start[2]),self.start[3]]))
        self.details = dict(jaw_iou=round(overlap,3),cube_xyxy=box.tolist(),frame_stamp=stamp,
                            displacement_px=round(delta_px,2),is_grasped=None)
        if phase in ("seat","close","proof","lift","shake","lower") and overlap<.10:
            return False
        if self.anchor is None:
            if protections.ENFORCE_VISION_PAIRING and phase in ("approach","descend") and delta_px>9:
                raise ValueError("下探前方块已移动或被遮挡")
            if protections.ENFORCE_VISION_PAIRING and phase in ("seat","close") and delta_px>13:
                raise ValueError("夹爪靠近时方块偏移")
        else:
            center0,tip0,tcp0 = self.anchor
            observed = self.center-center0
            predicted = self.tip-tip0
            drift = np.linalg.norm(observed-predicted)
            rise = (self.tcp[2]-tcp0[2])*1000
            if protections.ENFORCE_VISION_PAIRING and drift>max(14.,.32*np.sqrt(self.area)):
                raise ValueError("实拍方块未跟随夹爪或已经滑动")
            lifted = rise>=12 and observed[1]<=-8 and predicted[1]<=-8
            self.rises = self.rises+1 if lifted else 0
            if self.rises>=3:
                self.carried = True
                if phase=="shake":
                    self._beat()
            self.details.update(tcp_rise_mm=round(float(rise),2),roi_drift_px=round(float(drift),2),
                                observed_dy_px=round(float(observed[1]),2),co_motion_frames=self.rises,
                                observed_cycles=self.beats//3)
        self.count += 1
        self.box,self.last_good = box,stamp
        return True
