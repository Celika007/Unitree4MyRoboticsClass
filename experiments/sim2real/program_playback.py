"""Preflight a task by simulating contact, then play only that verified trajectory in MuJoCo."""
import time

import numpy as np

PHASE = {"start":"准备", "unfold":"展开", "approach":"接近", "lower":"下探", "close":"夹紧",
         "lift":"提起", "offer":"移向虚拟交接区", "hold":"保持夹持", "release":"松开",
         "set_down":"放回", "return":"返回", "retract":"撤离", "pause":"等待", "translate":"平移",
         "above":"移到目标上方"}


def phase_name(phase):
    if phase.startswith("shake-"):
        return "第 " + phase.split("-")[1] + " 次往返"
    return PHASE.get(phase,phase)


def preflight(program, context, q, layout, *, policy=None, question=""):
    if context.get("mode") != "mujoco_simulated_feedback" or program.get("event") or q is None:
        raise ValueError("接触预演仅接受已触发的仿真任务")
    if __package__:
        from .board_physics import BoardRollout
        from .scene_planner import choose, confirmed
        from .task_program import render_steps, validate_tree
    else:
        from board_physics import BoardRollout
        from scene_planner import choose, confirmed
        from task_program import render_steps, validate_tree
    scene = context["scene_estimate"]
    objects = confirmed(scene)
    if (scene.get("status") != "observed" or not objects or len(objects) != len(scene["objects"])
            or scene.get("detection_status") in ("ambiguous","acquiring","board_missing")):
        raise ValueError("预演需要先确认场景中的所有候选物体")
    checked = validate_tree(program["tree"], objects)
    if checked != program:
        raise ValueError("任务结构与待预演步骤不一致")
    # Generate distinct approaches, never substitute another goal for a failed one.
    pickup = any(call[0] == "pick" for call in checked["steps"])
    candidates, failures, options = [], [], []
    # Prefer the wrist which retained contact best across the two observed
    # layouts. Keep alternative approaches for IK, collision or slip failures.
    routes = [(.13,"inward"),(.10,"tilted"),(.13,"standard"),(.10,"standard")]
    first_free = next((i for i,c in enumerate(checked["steps"]) if c[:2] == ["shake","auto"]),None)
    axes = ("y","x","z") if first_free is not None else (None,)
    # Bound the search. An approach which already failed before the first
    # free-direction step cannot be repaired by changing that step's axis.
    bad_approaches = set()
    for height,wrist,axis in [(h,w,a) for h,w in (routes if pickup else routes[:1]) for a in axes]:
        if (height,wrist) in bad_approaches:
            continue
        if len(candidates) == 2:
            break
        sim = BoardRollout(objects, q, layout, clearance=height, wrist=wrist)
        concrete = [["shake",axis,c[2]] if c[:2] == ["shake","auto"] else c
                    for c in checked["steps"]]
        try:
            sim.execute(concrete)
        except ValueError as exc:
            if first_free is not None and len(sim.metrics) < first_free:
                bad_approaches.add((height,wrist))
            failures.append(dict(approach_m=height, wrist=wrist, free_axis=axis, reason=str(exc)))
            continue
        data = sim.recording()
        index = len(candidates)
        candidates.append(data)
        approach = f"从抓取点上方 {height*100:g} cm 接近" if pickup else "空夹爪悬停"
        posture = {"standard":"常规腕姿","inward":"腕部内收","tilted":"倾斜腕姿"}[wrist]
        data["resolved_steps"] = concrete
        data["free_axis"] = axis
        direction = ""
        if axis is not None:
            spans = [s for m in data["metrics"] for s in m.get("cycle_spans_mm", [])]
            direction = f"，自由晃动沿 {axis.upper()} 轴，物体实际往返幅度 {spans} mm"
        options.append((f"{approach}，{posture}{direction}，整条轨迹已通过仿真，耗时 {data['seconds']:g} 秒。",index,None))
        data["approach_m"] = height if pickup else None
        data["wrist"] = wrist
    if not candidates:
        raise ValueError("所有候选路径均失败。" + "。".join(dict.fromkeys(f["reason"] for f in failures)))
    selection = None
    index = 0
    if policy is not None and pickup:
        options.append(("没有符合任务的路径，拒绝预演。", None, None))
        (_, index, _), selection = choose(policy, None,
            f"原指令 {question}\n已核准的任务 {render_steps(checked)}", options,
            "选择一个执行全部已核准步骤的仿真方案。触发条件已由独立模块验证。"
            "方案只改变接近方式、腕姿和用户未指定的晃动方向。方向不限时，选择任一通过检查的自然动作。"
            "按用户请求选路径，没有偏好时选择从较高处接近。只输出一个大写字母。")
        if index is None:
            raise ValueError("Qwen 在检查候选路径后拒绝预演")
    selected = candidates[index]
    selected["route"] = dict(feasible=[dict(approach_m=c["approach_m"], wrist=c["wrist"], free_axis=c["free_axis"], seconds=c["seconds"])
                                       for c in candidates], rejected=failures, selected=index,
                              model_selection=selection)
    return selected


def same_scene(objects, scene, now):
    if (not scene or scene.get("frame") != "z1_base" or scene.get("status") != "observed"
            or not -.02 <= now - scene["timestamp_monotonic"] <= .5):
        raise ValueError("相机或目标观测失效")
    live = {o["id"]:o for o in scene["objects"]}
    if len(live) != len(objects) or scene.get("detection_status") in ("ambiguous","acquiring","board_missing"):
        raise ValueError("预演期间物体数量或跟踪状态已改变")
    for obj in objects:
        cur = live.get(obj["id"])
        if not cur or cur["candidate"] != obj["candidate"]:
            raise ValueError("目标已丢失或切换")
        dist = np.linalg.norm(np.asarray(cur["center_m"])-obj["center_m"])
        period = 90 if obj["candidate"] == "yellow_cube" else 180
        yaw = abs((cur["yaw_deg"]-obj["yaw_deg"]+period/2)%period-period/2)
        if not dist <= .012 or not yaw <= 12:
            raise ValueError("预演期间物体移动，请重新规划")


class Playback:
    """Uses only the native viewer overlay. Never sends a target, even to the demo link."""
    def __init__(self):
        self.pending = self.active = self.last = None
        self.summary = ""

    def propose(self, link, response, scene, now):
        if not link.demo or link.port is not None:
            raise ValueError("接触预演没有实机接口")
        if self.active:
            raise ValueError("当前预演还在播放")
        recording = response["recording"]
        if not 0 <= now-response["started"] <= 30:
            raise ValueError("任务已过期")
        same_scene(recording["objects"],scene,now)
        self.pending = dict(data=recording, base=response["base"], deadline=now+30)
        self.last = None
        self.summary = ""
        return recording["metrics"]

    def apply(self, link, scene):
        now = time.monotonic()
        job = self.pending
        self.pending = None
        if (not job or not link.demo or link.port is not None or now > job["deadline"]
                or self.active is not None):
            raise ValueError("没有可播放的仿真轨迹")
        measured, _ = link.snapshot()
        if measured is None or not np.max(np.abs(measured-job["base"])) <= np.deg2rad(.5):
            raise ValueError("起始关节姿态已经变化")
        same_scene(job["data"]["objects"], scene, now)
        self.active = job
        self.active["start"] = now
        self.last = None

    def clear(self):
        self.pending = self.active = self.last = None
        self.summary = ""

    def status(self):
        if self.pending:
            return "仿真轨迹已通过检查，等待确认，尚未播放。"
        if self.active:
            current = phase_name(self.last["phase"]) if self.last else "准备"
            return f"正在播放 MuJoCo 接触仿真，当前阶段为{current}。"
        return self.summary

    def sample(self, now):
        job = self.active
        if not job:
            return self.last, None
        data = job["data"]
        t = max(0, now-job["start"])
        idx = min(len(data["samples"])-1, int(t/data["dt"]))
        sample = data["samples"][idx]
        objects = []
        for j, obj in enumerate(data["objects"]):
            start = 7+7*j
            objects.append(dict(obj, center_m=sample[start:start+3],
                                quat_wxyz=sample[start+3:start+7]))
        self.last = dict(q=sample[:7], scene={"objects":objects}, phase=data["phases"][idx])
        if t < data["seconds"]:
            return self.last, None
        self.active = None
        return self.last, data["metrics"]
