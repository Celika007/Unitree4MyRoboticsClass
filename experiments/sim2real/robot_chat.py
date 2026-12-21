"""Desktop Qwen conversation, real Z1 control and synchronized MuJoCo viewer."""
import argparse
import json
import hashlib
import os
from pathlib import Path
from queue import Empty, Queue
import threading
import time
import signal
import tkinter as tk
from tkinter.scrolledtext import ScrolledText

import glfw
import mujoco as mj
import mujoco.viewer
import numpy as np
from PIL import Image, ImageTk

if __package__:
    from .chat_control import PROMPT, MotionSession, action_target, local_command
    from .link import Link
    from .viewer import JointBridge, native_viewer
    from .parcel_scene import DisplayBuffer, ParcelTracker, RealParcelTracker, show_parcel
    from .demo_video import DemoVideo
    from .board_access import handoff_observer
    from .model_lifecycle import ModelWorker, cuda_oom, follow_parent, model_slot
    from .scene_watch import GestureSource, SceneWatch
    from .program_playback import Playback, preflight
    from .vision_chat import FrameRate, VisionModel, camera_loop
else:
    from chat_control import PROMPT, MotionSession, action_target, local_command
    from link import Link
    from viewer import JointBridge, native_viewer
    from parcel_scene import DisplayBuffer, ParcelTracker, RealParcelTracker, show_parcel
    from demo_video import DemoVideo
    from board_access import handoff_observer
    from model_lifecycle import ModelWorker, cuda_oom, follow_parent, model_slot
    from scene_watch import GestureSource, SceneWatch
    from program_playback import Playback, preflight
    from vision_chat import FrameRate, VisionModel, camera_loop


def infer_answer(model, request):
    question = request["question"] + "\n程序执行反馈（历史动作）：" + request["execution"]
    for attempt in range(3):
        try:
            answer = model.ask(request["rgb"], question, request["base"])
            action_target(answer, request["base"], request["limits"], request["question"])
            break
        except (ValueError, TypeError) as exc:
            if attempt == 2:
                raise
            question = (request["question"] + "\n上次输出未执行，原因：" + str(exc) +
                        "。重新输出正确JSON。转到/回到用target_deg，delta_deg=null；"
                        "相对转动用delta_deg，target_deg=null。数组必须七项。不要声称已执行。")
    if (any(x != 0 for x in (answer.get("delta_deg") or []))
            or any(x is not None for x in (answer.get("target_deg") or []))):
        answer["reply"] = "已理解关节指令，交给控制程序检查目标与执行条件。"
        model.history[-1]["content"][0]["text"] = json.dumps(answer, ensure_ascii=False)
    return answer


def model_worker(requests, responses, group, diagnostics, model_size="2b"):
    """CUDA and tokenizer never share the control loop's Python interpreter."""
    try:
        follow_parent()
        with model_slot():
            serve_model(requests, responses, group, diagnostics, model_size)
    except Exception as exc:
        responses.put({"kind": "fatal", "message": str(exc), "oom": cuda_oom(exc)})


def serve_model(requests, responses, group, diagnostics, model_size="2b"):
    if diagnostics:
        model = VisionModel(prompt=PROMPT)
    else:
        if __package__:
            from .task_policy import TaskPolicy, direct_real_request
        else:
            from task_policy import TaskPolicy, direct_real_request
        model = TaskPolicy(group=group, model_size=model_size)
    responses.put({"kind": "ready"})
    while True:
        request = requests.get()
        if request is None:
            return
        try:
            embedding = branch = program = recording = None
            if diagnostics:
                answer = infer_answer(model, request)
            else:
                if direct_real_request(request["question"], request["context"]):
                    # Keep the fresh camera frame and arm feedback, omit table coordinates.
                    request["context"].pop("scene_estimate", None)
                scene = request["context"].get("scene_estimate")
                if scene is not None:
                    if request["context"].get("event_recheck"):
                        model.crop_cache.clear()
                    model.observe_instances(request["rgb"], scene)
                answer, embedding, branch = model.ask_task(request["rgb"], request["question"],
                                                          request["context"])
                program = model.last_program
                if program is not None:
                    recording = preflight(program, request["context"], request["base"], request["layout"],
                                          policy=model, question=request["question"])
                if scene is not None and model.last_focus:
                    scene["resolved_target"] = model.last_focus["id"]
            responses.put({"kind": "answer", "epoch": request["epoch"],
                           "semantics":request["context"].get("scene_estimate"),
                           "answer": answer, "base": request["base"],
                           "embedding": embedding, "branch": branch,
                           "source_plan": None if diagnostics else model.last_source_plan,
                           "policy_input": None if diagnostics else model.last_policy_input,
                           "model_raw": None if diagnostics else model.last_raw,
                           "focus": None if diagnostics else model.last_focus,
                           "scene_topic": None if diagnostics else model.last_topic,
                           "watch": None if diagnostics else model.last_watch,
                           "program": program, "recording": recording,
                           "question": request["question"], "started": request["started"]})
        except Exception as exc:
            if cuda_oom(exc):
                raise
            responses.put({"kind": "error", "epoch": request["epoch"], "message": str(exc),
                           "model_raw": getattr(model, "last_raw", None)})


class ChatWindow:
    def __init__(self, commands, real, automatic, diagnostics=False, *, manual_only=False,
                 hover_only=False, follow_yellow=False):
        self.root = tk.Tk()
        self.root.title("Qwen · Z1 机械臂对话" + ("（实机）" if real else "（模拟反馈）"))
        if hover_only:
            self.root.title("Qwen · Z1 实机（路径 MPC · 仅空载高位对准）")
        if follow_yellow:
            self.root.title("Qwen · Z1 实机（连续跟随黄色方块）")
        self.root.geometry("690x830+20+40")
        self.root.protocol("WM_DELETE_WINDOW", lambda: commands.put("/quit"))
        self.status = tk.StringVar(value="正在连接设备、加载 Qwen…")
        tk.Label(self.root, textvariable=self.status, justify="left", anchor="w",
                 wraplength=660).pack(fill="x", padx=10, pady=8)
        self.camera = tk.Canvas(self.root, width=320, height=240, highlightthickness=0)
        self.camera.pack()
        self.text = ScrolledText(self.root, height=15, wrap="word", font=("Sans", 11))
        self.text.pack(fill="both", expand=True, padx=10, pady=8)
        self.text.configure(state="disabled")
        self.entry = tk.Entry(self.root, font=("Sans", 13))
        self.entry.pack(fill="x", padx=10)
        def submit(event=None):
            phrase = self.entry.get().strip()
            if phrase:
                commands.put(phrase)
                self.entry.delete(0, "end")
        self.entry.bind("<Return>", submit)
        row = tk.Frame(self.root)
        row.pack(fill="x", padx=10, pady=10)
        tk.Button(row, text="发送", command=submit).pack(side="left", padx=3)
        self.reload = tk.Button(row, text="重载 Qwen", state="disabled",
                                command=lambda: commands.put("/reload"))
        self.reload.pack(side="left")
        tk.Button(row, text="停止 / 保持", bg="#b62828", fg="white",
                  command=lambda: commands.put("/hold")).pack(side="left", padx=8)
        self.pick_token = None
        self.apply_button = tk.Button(row, text="执行预览目标", state="disabled",
                                      command=lambda: commands.put("/apply" if self.pick_token is None
                                                                   else ("pick",self.pick_token)))
        self.apply_button.pack(side="left")
        self.auto = tk.BooleanVar(value=automatic)
        if real:
            row = tk.Frame(self.root)
            row.pack(fill="x", padx=10)
        if hover_only:
            self.apply_button.configure(takefocus=False)
            self.apply_button.bind("<KeyPress>",lambda _event:"break")
        self.follow_button = None
        if hover_only:
            self.hover_plan = tk.Button(row,text="生成高位路径",command=lambda:commands.put("高位对准黄色方块"))
            self.hover_plan.pack(side="left")
            tk.Label(row,text="仅对准 · 基座面上方 120 mm · 夹爪保持").pack(side="left")
        elif follow_yellow:
            self.follow_button = tk.Button(row,text="开始跟随黄块",command=lambda:commands.put("/follow"))
            self.follow_button.pack(side="left")
            tk.Label(row,text="连续高位跟随 · 点红色停止键保持").pack(side="left")
        elif manual_only:
            tk.Label(row, text="4B 实机 · 夹取路径通过后，点「执行」启动当前段").pack(side="left")
        else:
            tk.Checkbutton(row, text="检查通过后自动执行", variable=self.auto,
                           command=lambda: commands.put("/auto" if self.auto.get() else "/manual")).pack(side="left")
        if real:
            self.video = tk.Button(row, text="开始录像", command=lambda: commands.put("/video"))
            self.video.pack(side="right")
        examples = ("例：第一关节正向转2度  ·  J1回到零度" if diagnostics else
                    "仿真例句  把黄色方块拿起来晃两下再放回去  ·  /live 返回相机画面" if not real else
                    "高位对准黄色方块  ·  黄色方块在哪  ·  /status" if hover_only else
                    "开始跟随黄色方块  ·  如果我出剪刀手就指向黄色方块  ·  /status" if follow_yellow else
                    "夹起黄色方块  ·  拿起黄色方块晃两下  ·  /status" if manual_only else
                    "看一下黄色方块在哪  ·  末端沿 Z 轴向上移动 5 毫米  ·  /status")
        tk.Label(self.root, text=examples + "\n"
                 "灰色实体：编码器实测  /  蓝线：实时下发指令  /  橙线：最终目标\n"
                 "黄色路径仅供预览，绿色路径按阶段执行。停止按钮依赖通信。",
                 justify="left", fg="#555").pack(padx=10, pady=5, anchor="w")
        self.entry.focus_set()

    def update_follow(self, follower, enabled):
        if self.follow_button is None:
            return
        if follower is not None and follower.active:
            self.follow_button.configure(text="跟随中 · 停止请点停止键", state="disabled")
        else:
            self.follow_button.configure(text="开始跟随黄块",
                                         state="normal" if enabled else "disabled")

    def update_actions(self, pick, pending, enabled):
        self.pick_token = pick.token if pick and pick.pending else None
        if pick and pick.hover_only:
            replanning = pick.state=="idle" and pick.link.goal is not None
            self.hover_plan.configure(text="从当前位置重规划" if replanning else "生成高位路径",
                                      state="normal" if enabled and pick.state in ("idle","ready") else "disabled")
        if pick and pick.state!="idle":
            pending = pick.can_confirm
        self.apply_button.configure(state="normal" if enabled and pending else "disabled",
                                    text=pick.button if pick else "执行预览目标")

    def say(self, role, message):
        self.text.configure(state="normal")
        self.text.insert("end", f"{role}：{message}\n\n")
        self.text.see("end")
        self.text.configure(state="disabled")
        print(f"{role}：{message}", flush=True)

    def frame(self, rgb, scene=None):
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.camera.delete("all")
        self.camera.configure(width=self.photo.width(), height=self.photo.height())
        self.camera.create_image(0, 0, image=self.photo, anchor="nw")
        view = (scene or {}).get("cube_view")
        if view is None:
            return
        # Only the Tk display is downsampled. Keep the model and archive pixels untouched.
        cubes = [o for o in scene["objects"] if o["candidate"]=="yellow_cube"]
        registered = cubes if len(view["boxes"])==1 else []
        boxes = [o["bbox_xywh_px"] for o in registered] or view["boxes"]
        for x,y,w,h in boxes:
            self.camera.create_rectangle(x/2,y/2,(x+w)/2,(y+h)/2,
                                         outline="#6effbc" if registered else "#ffde50", width=2)
        method = {"lk_edges":"光流引导六边","wide_lk_edges":"光流重定位","support_edges":"轮廓引导六边"}.get(
            view.get("edge_source"), f"{view.get('points','')} 点定位")
        label = (f"黄块 · {method}" if registered else "黄块 · 多个候选" if len(boxes)>1 else
                 "黄块 · 轮廓估计" if view["proxy"] else "黄色候选 · 仅图像" if boxes else "未见黄块")
        self.camera.create_rectangle(0, 0, 175, 24, fill="#152332", outline="")
        self.camera.create_text(6, 12, text=label, fill="white", anchor="w")
        if scene.get("position_source")=="grid_base_pnp":
            for u,v in scene["reference_pixels"]:
                self.camera.create_oval(u/2-1.5,v/2-1.5,u/2+1.5,v/2+1.5,outline="#38cfff")
            for u,v in view.get("vertices_px",[]) if registered else ():
                self.camera.create_oval(u/2-2,v/2-2,u/2+2,v/2+2,fill="orange",outline="")
            if registered:
                x,y,z = np.asarray(registered[0]["center_m"])*1000
                info = f"基座系估计  X {x:.0f}   Y {y:.0f}   Z {z:.0f} mm"
            else:
                info = "等待方块角点" if scene["fixed_reference"] else "等待固定孔阵和底座"
            self.camera.create_rectangle(0,24,320,46,fill="#152332",outline="")
            self.camera.create_text(6,35,text=info,fill="white",anchor="w")


class CommandOverlay:
    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.fingers = [[model.geom(f"{jaw}_jaw_{i}").id for i in range(10)]
                        for jaw in ("fixed","moving")]

    def update(self, scene, reference, goal, route=None, region=None, *, high_hover=False):
        scene.ngeom = 0
        def line(points, width, color):
            if points is None:
                return
            for a,b in zip(points[:-1],points[1:]):
                if scene.ngeom>=scene.maxgeom:
                    break
                if np.linalg.norm(a-b)<1.e-6:
                    continue
                geom = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),
                               np.eye(3).ravel(),np.array(color))
                mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_CAPSULE,width,a,b)
                scene.ngeom += 1

        for q, color, width in ((goal, [1., .55, .08, .7], .004),
                                (reference, [.05, .7, 1., 1.], .006)):
            if q is None:
                continue
            self.data.qpos[:] = q
            mj.mj_forward(self.model, self.data)
            for body in range(2, self.model.nbody):
                if self.model.body(body).name in ("openmv_mount", "parcel_proxy", "cube_proxy"):
                    continue
                parent = self.model.body_parentid[body]
                a, b = self.data.xpos[parent], self.data.xpos[body]
                line((a,b),width,color)
            # The J7 hinge position is invariant to opening. Draw the finger
            # sections as well so an opening change is visible before confirming.
            for ids in self.fingers:
                line(self.data.geom_xpos[ids],.003,color)
        line(route,.0017,[.08,.9,.42,.8] if region is not None or high_hover else [1.,.82,.06,.85])
        line(region,.0016,[.12,.89,1.,.9])


def degrees(q):
    return None if q is None else np.rad2deg(q).round(4).tolist()


def playback_result(metrics):
    details = []
    for step in metrics:
        if step["operation"] == "pick":
            details.append(f"{step['object']} 离台 {step['lift_mm']:.1f} mm")
        if "cycle_spans_mm" in step:
            spans = step["cycle_spans_mm"]
            axis = step.get("axis","").upper()
            details.append(f"沿 {axis} 轴往返 {len(spans)} 次，每次峰峰值 {spans} mm")
        if "place_error_mm" in step:
            details.append(f"已在模拟中松开放回，中心偏差 {step['place_error_mm']:.1f} mm")
        if "offer_error_mm" in step:
            details.append("已到虚拟交接区并保持夹持，未交到人手里")
    return "MuJoCo 接触预演结束。" + ("，".join(details) + "。" if details else "")


def preview_text(report):
    if report["control_modes"] == ["sim_reset"]:
        return "重置模拟 J1–J6 至上电初始位置，保持夹爪开度。仅改变仿真状态。"
    if report["control_modes"] == ["joint_home"]:
        goal = np.round(report["joint_goal_deg"][:6],2).tolist()
        return f"J1–J6 回到上电初始位置 {goal}°，夹爪保持当前开度。"
    if "gripper_target_opening_deg" in report:
        return (f"夹爪编码器开度 {report['gripper_start_opening_deg']:.2f}° → "
                f"{report['gripper_target_opening_deg']:.2f}°，完成容差 1°。")
    points = np.vstack([report["tcp_start_m"], *report["tcp_waypoints_m"]]) * 1000
    steps = " → ".join(str(v) for v in np.diff(points, axis=0).round(2).tolist())
    side = "目标在靠基座侧边界外 3 cm。" if report.get("relation") == "base" else ""
    return (side + f"基座系 XYZ（mm）途经点间位移 {steps}，"
            f"末端起点 {points[0].round(2).tolist()}，终点 {points[-1].round(2).tolist()}。")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sim", action="store_true", help="MuJoCo with simulated encoder feedback, no Z1 connection")
    mode.add_argument("--real", action="store_true", help="connect to the physical Z1")
    parser.add_argument("--manual", action="store_true", help="require Apply/Enter after preview")
    parser.add_argument("--hover-only",action="store_true",
                        help="physical 4B manual session restricted to one empty high alignment per click")
    parser.add_argument("--follow-yellow",action="store_true",
                        help="physical manual session: close-loop high hover following the yellow cube")
    parser.add_argument("--follow-rate",type=float,default=20.,
                        help="joint speed limit for yellow-cube following, deg/s (2-40, default 20)")
    parser.add_argument("--group", choices=("A2.0", "D"), default="A2.0")
    parser.add_argument("--model", choices=("2b", "4b"), default="2b",
                        help="Qwen3-VL size. Real 4b uses NF4, manual preview and Cartesian servo")
    parser.add_argument("--controller", choices=("auto", "action-head", "servo"),
                        help="auto selects the simulated Cartesian controller using feedback")
    parser.add_argument("--joint-diagnostics", action="store_true", help="legacy joint-only diagnostic interface")
    parser.add_argument("--instruction", help="one user-supplied natural-language task after devices are ready")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--rotate180", action="store_true")
    parser.add_argument("--lab-layout", type=str, help="measured layout JSON (not a camera calibration)")
    parser.add_argument("--intrinsics",type=Path,help="OpenMV VGA lens calibration for the rotated real image")
    parser.add_argument("--parcel", action="store_true", help="observe tabletop objects with VGA OpenMV")
    parser.add_argument("--camera-rgb", action="store_true",
                        help="use VGA RGB565 instead of JPEG for object tracking (lower frame rate)")
    parser.add_argument("--record", action="store_true", help="record real OpenMV and feedback from first input (hover-only: execution click)")
    parser.add_argument("--save-frames", action="store_true", help="save only the OpenMV image used for each submitted question")
    parser.add_argument("--self-test", action="store_true", help="Qwen J1 +2deg then return; MOVES real arm with --real")
    parser.add_argument("--exit-after-test", action="store_true")
    parser.add_argument("--self-test-return-deg", type=float, help="only return J1 to this angle in self-test")
    parser.add_argument("--log-dir", type=Path, default=Path(__file__).parent / "logs")
    args = parser.parse_args(argv)
    if args.hover_only and not (args.real and args.manual and args.parcel and args.model=="4b"):
        parser.error("空载高位对准请使用 ./qwen_real.sh --model 4b --hover-only --record")
    if args.follow_yellow and args.hover_only:
        parser.error("--follow-yellow 与 --hover-only 不能同时使用")
    if args.follow_yellow and not (args.real and args.manual and args.parcel):
        parser.error("连续跟随黄色方块请使用 ./qwen_real.sh --model 4b --follow-yellow --record")
    if args.follow_yellow and not 2. <= args.follow_rate <= 40.:
        parser.error("--follow-rate 需在 2–40°/s 之间")
    if args.record and not args.real:
        parser.error("--record 仅录制实机窗口的 OpenMV 和编码器反馈")
    if args.self_test:
        args.joint_diagnostics = True
    if args.model == "4b" and args.joint_diagnostics:
        parser.error("关节调试使用 2B，4B 提供自然语言任务接口")
    if args.real and args.model == "4b":
        if not args.manual or args.group != "A2.0" or args.controller not in (None, "servo"):
            parser.error("4B 实机使用手动预览和末端伺服，请运行 ./qwen_real.sh --model 4b")
        args.controller = "servo"
    if args.follow_yellow and args.controller is None:
        args.controller = "servo"
    if args.controller is None:
        args.controller = "action-head" if args.real else "auto"
    if args.real and args.controller == "auto":
        parser.error("自动切换末端控制器目前只在仿真开放")
    if args.parcel:
        args.lab_layout = args.lab_layout or str(Path(__file__).with_name("lab_layout.json"))
        args.rotate180 = True
    return args


def main():
    args = parse_args()
    # Check before opening the camera or replacing a running window's status.json.
    # The worker takes the long-lived lock separately, before loading CUDA.
    try:
        with model_slot():
            pass
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    run_chat(args)


def run_chat(args):
    if __package__:
        from .real_pick import collision_notice
    else:
        from real_pick import collision_notice
    args.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = (args.log_dir / f"chat-{stamp}.jsonl").open("a", encoding="utf-8", buffering=1)
    journal = (args.log_dir / f"chat-{stamp}.md").open("a", encoding="utf-8", buffering=1)
    control_name = ("follow_cube" if args.follow_yellow else
                    "path_mpc" if args.hover_only else args.controller)
    journal.write(f"# Z1 对话与执行记录 {stamp}\n\n模式：{'实机' if args.real else '模拟反馈'}；分组：{args.group}；下层：{control_name}。\n\n")
    def record(kind, **fields):
        log.write(json.dumps({"time": time.time(), "kind": kind, **fields}, ensure_ascii=False) + "\n")
        clock = time.strftime("%H:%M:%S")
        if kind == "message":
            journal.write(f"**{clock} {fields['role']}**：{fields['message']}\n\n")
        elif kind.startswith(("pick_", "follow_", "real_gesture_")) or kind in ("startup", "initial_feedback", "model_answer", "skill_preflight", "skill_started",
                      "watch_started", "watch_triggered", "watch_cancelled", "program_preflight",
                      "program_started", "program_finished", "model_rejected", "execution", "rejected", "closed"):
            journal.write(f"### {clock} {kind}\n\n```json\n{json.dumps(fields,ensure_ascii=False,indent=2)}\n```\n\n")
    worker = ModelWorker(model_worker, args.group, args.joint_diagnostics, args.model)
    commands, keys = Queue(), Queue()
    done, lock = threading.Event(), threading.Lock()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    shared = {}
    record("startup", source_sha256={name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
           for name in ("robot_chat.py", "model_lifecycle.py", "vision_chat.py", "skill_runtime.py",
                        "visual_path.py", "task_policy.py", "scene_planner.py", "scene_queries.py",
                        "scene_watch.py", "task_program.py", "program_evidence.py", "board_physics.py", "program_playback.py",
                        "parcel_scene.py", "link.py", "viewer.py", "demo_video.py",
                        "scene.py", "lab_layout.py", "chat_control.py", "real_pick.py",
                        "pick_path.py", "pick_evidence.py", "follow_cube.py",
                        "twin/mpc.py", "twin/path_mpc.py",
                        "twin/cube_view.py", "twin/tabletop.py", "twin/tracking.py", "twin/fixture.py")},
           controller=control_name,
           real=args.real, lab_layout=args.lab_layout, model_size=args.model, hover_only=args.hover_only)
    bridge = JointBridge(lab_layout=args.lab_layout, hardware_guard=args.real)
    demo_initial = None if args.joint_diagnostics else [0, 1.45, -1.1, -.35, 0, 0, -.4]
    if args.real and args.port == "/dev/ttyACM0":
        handoff_observer()
    try:
        bridge.link = Link(bridge.model.actuator_ctrlrange.copy(), demo=not args.real, demo_initial=demo_initial)
    except OSError as exc:
        import errno
        if exc.errno != errno.EADDRINUSE:
            raise
        message = ("UDP 8072 已被另一个 Z1 客户端占用。请关闭旧 viewer、观察或对话窗口，"
                   "保留 z1_ctrl。可用 ss -uanp 'sport = :8072' 查看占用者。")
        record("rejected", reason=message)
        log.close()
        journal.close()
        raise SystemExit(message) from None
    if args.joint_diagnostics:
        motion = MotionSession(bridge.link, bridge.model)
    else:
        if __package__:
            from .skill_runtime import SkillSession
        else:
            from skill_runtime import SkillSession
        motion = SkillSession(bridge.link, bridge.model, controller=args.controller, group=args.group,
                              model_size=args.model)
    overlay = CommandOverlay(bridge.model)
    display = DisplayBuffer()
    tracker = None
    if args.parcel:
        tracker = (RealParcelTracker(args.lab_layout, bridge.link.camera_feedback,
                                     grid_only=True,intrinsics=args.intrinsics)
                   if args.real else ParcelTracker(args.lab_layout))
    camera = threading.Thread(target=camera_loop,
                              args=(args.port, shared, lock, done, args.rotate180, tracker,
                                    not args.camera_rgb), daemon=True)
    manual_only = args.real and args.model == "4b" and not args.follow_yellow
    pick = None
    if manual_only and args.parcel and args.manual and not args.joint_diagnostics:
        # Limit contention with path screening and the feedback thread. Long
        # inter-frame gaps invalidate the fixed landmarks and object identity.
        import cv2
        cv2.setNumThreads(1)
        if __package__:
            from .real_pick import RealPick,hover_frame,hover_start_text
        else:
            from real_pick import RealPick,hover_frame,hover_start_text
        pick = RealPick(bridge.link,record,hover_only=args.hover_only)
    follower = None
    home_return = None
    follow_intent = gesture_request = gesture_cancel = None
    cube_observation = GESTURE_CN = ACTION_CN = None
    real_gesture = None
    gesture_pending = None
    if (args.real and args.manual and args.parcel and not args.joint_diagnostics
            and not args.hover_only):
        import cv2
        cv2.setNumThreads(1)
        if __package__:
            from .follow_cube import FollowCube, follow_intent, cube_observation
            from .real_gesture import (RealGestureTrigger, gesture_request, gesture_cancel,
                                       GESTURE_CN, ACTION_CN)
            from .real_home import JointReturn
        else:
            from follow_cube import FollowCube, follow_intent, cube_observation
            from real_gesture import (RealGestureTrigger, gesture_request, gesture_cancel,
                                      GESTURE_CN, ACTION_CN)
            from real_home import JointReturn
        follower = FollowCube(bridge.link, record, rate_deg=args.follow_rate)
        home_return = JointReturn(bridge.link, record, rate_deg=args.follow_rate)
    ui = ChatWindow(commands, args.real, not args.manual, args.joint_diagnostics,
                    manual_only=manual_only,hover_only=args.hover_only,
                    follow_yellow=args.follow_yellow)
    video = None
    record_hover = args.hover_only and args.record
    record_follow = args.record and follower is not None
    finishing = []
    instruction, caption = "等待输入", ""

    def say(role, message):
        nonlocal caption
        if role != "你" and message != "本轮仅对话，未下发运动指令。":
            caption = role + "    " + message
        ui.say(role, message)
        record("message", role=role, message=message)

    def toggle_video():
        nonlocal video
        args.record = False
        if video is None:
            path = args.log_dir / f"real-{stamp}-{time.time_ns()}.mp4"
            video = DemoVideo(path)
            archive = video.archive

            def save_frame(rgb, camera_stamp, payload):
                if payload and payload.get("q_rad") is not None:
                    feedback = {k: payload[k] for k in ("age_ms","mode","j7_tau_nm","j7_speed_rad_s")}
                    feedback["q"] = payload["q_rad"]
                else:
                    feedback = bridge.link.gripper_near(camera_stamp)
                archive.offer(rgb, camera_stamp, feedback, payload, instruction)

            with lock:
                shared["frame_sink"] = save_frame
            ui.video.configure(text="结束录像", fg="#b62828")
            record("video_start", file=path.name, archive=archive.directory.name)
        else:
            with lock:
                shared.pop("frame_sink", None)
            video.done.set()
            finishing.append(video)
            video = None
            ui.video.configure(text="开始录像", fg="black")
    bridge.link.start()
    camera.start()
    epoch, ready, busy = 0, False, False
    focus = scene_topic = None
    watch = gesture_source = None
    player = Playback()
    waiting = None
    failure = None

    def cancel_watch(reason):
        nonlocal watch, epoch, waiting
        if watch is None:
            return
        if watch.checking:
            epoch += 1  # invalidate even a late re-plan already in the model worker
            waiting = None
            motion.cancel_pending()
            player.pending = None
        record("watch_cancelled", reason=reason)
        say("程序", f"{reason}，已取消条件任务。")
        watch = None

    def play_program(scene):
        nonlocal watch
        if args.real or motion.active is not None or motion.pending is not None:
            raise ValueError("仅空闲仿真可以播放接触轨迹")
        player.apply(bridge.link, scene)
        watch = None
        record("program_started", epoch=epoch, seconds=player.active["data"]["seconds"])
        say("程序", "正在播放 MuJoCo 接触仿真。不会下发关节指令。按停止或输入 /live 可退出。")

    def cancel_gesture(reason):
        nonlocal real_gesture
        if real_gesture is not None:
            real_gesture.close()
            real_gesture = None
            record("real_gesture_cancelled", reason=reason)

    def start_gesture_point(world, camera_age):
        nonlocal gesture_pending
        if home_return is not None and home_return.active:
            home_return.stop("开始指向黄色方块", hold=True)
        if follower is None or follower.active:
            gesture_pending = None
            return True
        if bridge.measured is None or camera_age > .5 or world is None:
            return False
        if cube_observation is None or cube_observation(world)[0] is None:
            return False
        try:
            if pick:
                pick.cancel()
            message = follower.start(bridge.measured, world, time.monotonic())
            if record_follow and video is None:
                toggle_video()
            record("follow_requested", question="剪刀手手势触发", **follower.tracking)
            say("下层", "已识别剪刀手，"+message)
            say("程序", "已识别剪刀手，开始指向黄色方块上方并保持跟随。")
            gesture_pending = None
            return True
        except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
            say("程序", "手势触发但未开始指向："+str(exc))
            gesture_pending = None
            return True

    def current_activity():
        if home_return is not None and home_return.active:
            return home_return.message
        if gesture_pending is not None:
            return "已识别手势，等待黄色方块六点定位后指向"
        if real_gesture is not None:
            return real_gesture.description
        if follower is not None and follower.state != "idle" and follower.message:
            return follower.message
        if pick and pick.message:
            return pick.message
        return watch.description if watch and not player.pending else player.status() or motion.last_result

    def fail_model(reason):
        nonlocal ready, busy, failure, waiting, epoch, focus, scene_topic
        cancel_watch("模型不可用")
        focus = scene_topic = None
        failure, ready, busy, waiting = reason, False, False, None
        epoch += 1
        args.instruction, args.self_test = None, False
        if pick:
            pick.cancel()
        motion.cancel_pending()
        player.clear()
        ui.reload.configure(state="normal")
        record("model_failed", pid=worker.process.pid, reason=reason)
        say("程序", f"Qwen 不可用。{reason} 已清除待执行目标。可点「重载 Qwen」后重新输入。")

    def start_model():
        nonlocal failure
        worker.start()
        failure = None
        ui.reload.configure(state="disabled")
        record("model_start", pid=worker.process.pid)
    auto = not args.manual
    frame_deadline = 0.
    last_frame = last_status = 0.
    last_payload_stamp = None
    last_gesture_probe = 0.
    viewer_rate = FrameRate()
    test_stage, test_origin, test_expected, test_deadline = 0, None, None, time.monotonic()+120
    test_finish = None
    say("程序", "实机模式：VLM任务通过检查后由低层执行。" if args.real and auto else
        "MuJoCo 仿真 · 使用 OpenMV 图像和模拟关节反馈，不连接 Z1 实机。" if not args.real else
        "实机模式：目标需点击执行。")
    if pick:
        say("程序","相机按固定孔阵和底座定位。输入「黄色方块在哪」查看最新估计。定位结果不直接启动运动。")
        if args.hover_only:
            say("程序","Qwen 选择黄块，路径 MPC 用实测角度在线调整推进速度，Z1 跟随关节参考。")
            say("程序","点击「生成高位路径」或输入「高位对准黄色方块」。仅点击执行按钮才上力，保持开度，到位停住。")
        say("程序",collision_notice())
    if args.follow_yellow and follower:
        say("程序","连续跟随：用固定孔阵+黄块六点 PnP 估计基座系位置，末端保持在基座面上方 120 mm 跟随黄色方块。")
        say("程序","输入自然语言（如「跟着黄色方块」）或用按钮启动；也可以说「如果我出剪刀手就指向黄色方块」「如果我握拳就回到原位」进入手势等待。停止键、H/空格、/hold 或「停止跟随」请求保持。夹爪开度保持不变。")
        say("程序",collision_notice())
    elif not pick and not args.joint_diagnostics:
        if args.real:
            say("程序", "可执行夹爪开度和基座系末端位移。视觉对准、抓取和晃动仅显示目标与可达性，不下发动作。")
        else:
            say("程序", f"{args.group} · Qwen 规划任务路径 → 下层技能选择与关节控制（末端 {args.controller}）→ 反馈确认。")
    if args.record:
        say("程序", ("点击执行时" if args.hover_only else "首条输入")+
            "开始录制实拍和编码器读数。点击「结束录像」保存 MP4。")
    try:
        start_model()
        if not bridge.wait_for_feedback(5.):
            raise RuntimeError("没有收到有效Z1反馈，未打开零位模型；检查z1_ctrl及8072端口后重试")
        record("initial_feedback", measured_deg=degrees(bridge.measured), rejected_deg=degrees(bridge.rejected),
               startup_check=bridge.startup_check,
               rendered_deg=degrees(bridge.data.qpos), status=bridge.status, motor_commands_sent=False)
        if args.real and bridge.startup_check:
            if __package__:
                from .twin.commission import startup_text
            else:
                from twin.commission import startup_text
            describe = hover_start_text if args.hover_only else startup_text
            summary = bridge.startup_check.get("error") or describe(bridge.startup_check)
            say("程序", summary)
        with native_viewer(bridge.model, bridge.data, key_callback=keys.put,
                           show_left_ui=False, show_right_ui=False) as window:
            with window.lock():
                window.cam.lookat[:] = [.13, 0, .24]
                window.cam.distance = 1.12
                window.cam.azimuth, window.cam.elevation = 113, -20
                if args.lab_layout:
                    window.opt.geomgroup[4] = 1
                    window.cam.lookat[:] = [.105,.025,.055]
                    window.cam.distance = 1.66
                    window.cam.azimuth, window.cam.elevation = -90,-36
            while window.is_running() and not done.is_set():
                now = time.monotonic()
                loop_stats = viewer_rate.sample(now)
                with lock:
                    rgb, camera_stamp = shared.get("rgb"), shared.get("stamp", 0.)
                    world = shared.get("scene")
                    camera_stats = shared.get("camera_stats")
                    camera_error = shared.get("camera_error")
                camera_age = now-camera_stamp
                if camera_age > .5:
                    world = None
                if follower is not None:
                    was_active = follower.active
                    try:
                        follower.update(world, now)
                    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
                        follower.stop(str(exc), hold=True)
                        say("程序", "跟随中止："+str(exc))
                    else:
                        if was_active and not follower.active:
                            say("程序", follower.message)
                if gesture_pending is not None:
                    if now > gesture_pending:
                        gesture_pending = None
                        say("程序", "手势已识别，但等待黄色方块六点定位超时，未运动。")
                        record("real_gesture_point_timeout")
                    else:
                        start_gesture_point(world, camera_age)
                if home_return is not None and home_return.active:
                    was_home = home_return.active
                    try:
                        home_return.update(now)
                    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
                        home_return.stop(str(exc), hold=True)
                        say("程序", "回到原位中止："+str(exc))
                    else:
                        if was_home and not home_return.active and "已回到原位" in home_return.message:
                            say("程序", home_return.message)
                if real_gesture is not None:
                    description = real_gesture.description
                    try:
                        event = real_gesture.advance(world, rgb, now)
                    except (ValueError, RuntimeError, OSError) as exc:
                        cancel_gesture("手势识别错误："+str(exc))
                        say("程序", "手势识别出错，已取消等待："+str(exc))
                        event = None
                    if real_gesture is not None and now-last_gesture_probe >= .5:
                        last_gesture_probe = now
                        record("real_gesture_probe", label=real_gesture.label,
                               confidence=round(real_gesture.confidence, 3),
                               source=real_gesture.source_kind,
                               hits=real_gesture.frames, hand=real_gesture.hand_detected)
                    if event == "timeout":
                        cancel_gesture("等待超时")
                        say("程序", "手势等待超时，未运动。请重新说手势指令。")
                    elif event == "trigger":
                        action = real_gesture.action
                        gesture_name = real_gesture.gesture
                        gesture_cn = GESTURE_CN.get(gesture_name, gesture_name)
                        say("程序", f"识别到{gesture_cn}。")
                        record("real_gesture_triggered", description=description,
                               gesture=gesture_name, action=action,
                               measured_deg=degrees(bridge.measured))
                        cancel_gesture("已触发")
                        if action == "hold":
                            if pick:
                                pick.cancel()
                            if follower is not None and follower.active:
                                follower.stop("手势保持", hold=False)
                            if home_return is not None and home_return.active:
                                home_return.stop("手势保持", hold=False)
                            try:
                                bridge.link.hold()
                                say("程序", f"已识别{gesture_cn}，保持当前位置。")
                            except (ValueError, OSError, RuntimeError) as exc:
                                say("程序", "保持失败："+str(exc))
                        elif action == "home":
                            if bridge.measured is None or camera_age > .5:
                                say("程序", "已识别手势，但当前缺少有效七轴反馈，未运动。")
                            else:
                                try:
                                    if pick:
                                        pick.cancel()
                                    if follower is not None and follower.active:
                                        follower.stop("手势回到原位", hold=True)
                                    initial = bridge.link.initial
                                    if initial is None:
                                        raise ValueError("尚未记录上电初始位置")
                                    message = home_return.start(bridge.measured, initial, time.monotonic())
                                    if record_follow and video is None:
                                        toggle_video()
                                    record("home_requested", question=f"{gesture_name}手势触发")
                                    say("下层", f"已识别{gesture_cn}，"+message)
                                except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                                    say("程序", "手势触发但未开始回到原位："+str(exc))
                        else:
                            if not start_gesture_point(world, camera_age):
                                say("程序", "已识别手势，等待黄色方块六点定位后自动指向。")
                                gesture_pending = now+10.
                payload = (world or {}).get("payload") if args.real else None
                evidence_text = ""
                if payload:
                    torque = payload.get("j7_tau_nm")
                    label = {"passive":"被动", "separate":"分离", "near_jaw":"夹爪邻近",
                             "contact_candidate":"接触待证", "checking_motion":"核对随动",
                             "co_motion":"随动候选", "slip_or_uncertain":"疑似滑脱或跟踪失配",
                             "cube_occluded_or_ambiguous":"目标遮挡或不唯一"}.get(payload["state"], "夹持未知")
                    if torque is not None:
                        evidence_text = f"J7 {torque:+.2f} N·m    "
                    evidence_text += label if args.hover_only else label + f"    往返 {payload.get('cycles',0)}/2"
                    if camera_stamp != last_payload_stamp:
                        last_payload_stamp = camera_stamp
                        record("payload", camera_stamp=camera_stamp, evidence=payload,
                               camera_stats=camera_stats,viewer_loop=loop_stats,
                               fixed_reference=world.get("reference_reason") if world else None,
                               cube_observation={k:(world.get("cube_view") or {}).get(k)
                                                 for k in ("corner_status","edge_source","track_alarm","boxes")}
                                                if world else None,
                               video=video.path.name if video is not None else None)
                if not args.joint_diagnostics:
                    motion.scene = world
                with window.lock():
                    bridge.update()
                watch_ready = False
                if watch:
                    try:
                        watch_ready = watch.advance(world, rgb, now)
                        if watch.checking and not busy and motion.pending is None and player.pending is None:
                            cancel_watch("条件预览已失效")
                    except (ValueError, RuntimeError) as exc:
                        cancel_watch(str(exc))
                while not keys.empty():
                    key = keys.get_nowait()
                    if key in (glfw.KEY_H, glfw.KEY_SPACE):
                        commands.put("/hold")
                    elif key == glfw.KEY_ENTER and not args.hover_only:
                        commands.put("/apply")
                while not commands.empty():
                    phrase = commands.get_nowait()
                    if isinstance(phrase,tuple) and phrase[0]=="pick":
                        if (not pick or busy or not ready or not worker.process.is_alive() or auto
                                or (args.hover_only and not pick.high_hover)
                                or motion.active is not None or motion.pending is not None):
                            say("程序","当前不能操作抓取路径，请检查模型状态和进行中的任务。")
                            continue
                        try:
                            if record_hover and video is None and pick.can_confirm and phrase[1]==pick.token:
                                toggle_video()
                            say("程序",pick.confirm(phrase[1],world,rgb,time.monotonic()))
                        except (ValueError,KeyError,TypeError,RuntimeError,OSError) as exc:
                            say("程序","本阶段未启动。"+str(exc))
                        continue
                    if args.real and phrase == "/video":
                        toggle_video()
                        continue
                    if follower is not None and isinstance(phrase, str):
                        request = gesture_request(phrase)
                        if request is not None:
                            if follower.active:
                                say("程序", "当前正在跟随，请先停止再设置手势触发。")
                                continue
                            if bridge.measured is None or camera_age > .5 or rgb is None:
                                say("程序", "等待有效的七轴反馈和 OpenMV 画面。")
                                continue
                            if home_return is not None and home_return.active:
                                home_return.stop("重新登记手势", hold=True)
                                say("程序", "已停止回到原位。")
                            cancel_gesture("重新登记手势")
                            gesture_pending = None
                            try:
                                if __package__:
                                    from .real_gesture import RealGestureTrigger
                                else:
                                    from real_gesture import RealGestureTrigger
                                real_gesture = RealGestureTrigger(
                                    time.monotonic(), gesture=request["gesture"], action=request["action"])
                            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                                say("程序", "无法加载手势识别模型："+str(exc))
                                continue
                            say("你", phrase)
                            say("程序", f"已进入手势等待：稳定识别到{GESTURE_CN[request['gesture']]}后执行「{ACTION_CN[request['action']]}」。说「取消」或其他指令可取消。")
                            record("real_gesture_armed", question=phrase, gesture=request["gesture"],
                                   action=request["action"], timeout=120.)
                            continue
                    if (real_gesture is not None or gesture_pending is not None) and isinstance(phrase, str) and phrase != "/status":
                        if phrase in ("/hold", "/quit"):
                            cancel_gesture("收到停止或退出指令")
                            gesture_pending = None
                            say("程序", "已取消手势等待，未运动。")
                        elif gesture_cancel(phrase):
                            say("你", phrase)
                            cancel_gesture("用户取消")
                            gesture_pending = None
                            say("程序", "已取消手势等待，未运动。")
                            continue
                        else:
                            cancel_gesture("收到其他指令")
                            gesture_pending = None
                            say("程序", "收到其他指令，已取消手势等待。")
                    if follower is not None and isinstance(phrase, str):
                        exact = phrase in ("/follow", "开始跟随黄色方块", "开始跟随黄块", "跟随黄色方块")
                        intent = follow_intent(phrase)
                        if exact:
                            intent = "start"
                        if intent == "stop":
                            say("你", phrase)
                            if home_return is not None and home_return.active:
                                home_return.stop("手动停止", hold=True)
                                say("程序", home_return.message)
                            elif follower.active:
                                follower.stop("自然语言停止", hold=True)
                                say("程序", follower.message)
                            else:
                                motion.hold()
                                say("程序", "当前未在跟随。"+motion.last_result)
                            continue
                        if intent == "start":
                            if home_return is not None and home_return.active:
                                home_return.stop("开始跟随", hold=True)
                                say("程序", "已停止回到原位。")
                            if follower.active:
                                say("程序", "已经在跟随黄色方块。")
                                continue
                            if bridge.measured is None or camera_age > .5 or world is None:
                                say("程序", "等待有效的七轴反馈和 OpenMV 黄色方块六点定位。")
                                continue
                            try:
                                say("你", phrase)
                                if pick:
                                    pick.cancel()
                                message = follower.start(bridge.measured, world, time.monotonic())
                                if record_follow and video is None:
                                    toggle_video()
                                record("follow_requested", question=phrase, **follower.tracking)
                                say("下层", message)
                            except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                                say("程序", "未开始跟随。"+str(exc))
                            continue
                    command = local_command(phrase)
                    say("你", phrase)
                    if follower is not None and follower.active and command not in ("/hold", "/quit", "/status"):
                        follower.stop("收到其他指令", hold=True)
                        say("程序", "已停止跟随黄色方块，继续处理本条指令。")
                    if home_return is not None and home_return.active and command not in ("/hold", "/quit", "/status"):
                        home_return.stop("收到其他指令", hold=True)
                        say("程序", "已停止回到原位，继续处理本条指令。")
                    if pick:
                        hint = pick.execution_hint(phrase)
                        if hint:
                            say("程序",hint)
                            continue
                    if phrase == "/live" and not args.real:
                        cancel_watch("退出仿真预演")
                        epoch += 1
                        waiting = None
                        player.clear()
                        motion.cancel_pending()
                        say("程序", "已回到实时相机和模拟关节反馈。")
                        continue
                    if command == "/status":
                        source = "预演" if player.last else "编码器" if args.real else "模拟反馈"
                        angles = degrees(player.last["q"] if player.last else bridge.measured)
                        say("程序", f"{current_activity()} {source}关节角（度）{angles}")
                        continue
                    if command == "/apply":
                        if args.hover_only:
                            say("程序","此窗口仅接受现场点击「执行 · 仅高位对准」。")
                            continue
                        if not ready or not worker.process.is_alive():
                            say("程序", "Qwen 未就绪，不能执行预览。")
                            continue
                        if motion.pending is None and player.pending is None:
                            say("程序", "没有待执行的目标。")
                            continue
                        try:
                            if player.pending is not None:
                                play_program(world)
                                continue
                            target = motion.apply(camera_age)
                            if watch and watch.checking:
                                watch = None
                            record("applied", target_deg=degrees(target), source="manual")
                            say("程序", "已下发目标，等待编码器确认。")
                        except ValueError as exc:
                            cancel_watch("预览已失效")
                            say("程序", str(exc))
                        continue
                    if watch and (command is not None or watch.checking or "取消" in phrase):
                        cancel_watch("收到新操作")
                        if "取消" in phrase and command is None:
                            continue
                    if phrase == "/reload":
                        if failure is None or motion.active is not None:
                            say("程序", "仅在模型失败且无动作执行时允许重载。")
                        else:
                            start_model()
                            say("程序", "正在重载 Qwen，之前的指令不会重放。")
                        continue
                    if phrase.split(maxsplit=1)[:1]==["/工位"]:
                        if not pick:
                            say("程序","实测工位请使用 ./qwen_real.sh --model 4b --record")
                        elif not phrase[len("/工位"):].strip():
                            say("程序",pick.survey("",time.monotonic()))
                        elif (pick.occupied or motion.active is not None or busy or auto
                              or not ready or not worker.process.is_alive()):
                            say("程序","有任务进行中，不能更改工位。")
                        else:
                            epoch += 1
                            waiting = None
                            motion.cancel_pending()
                            try:
                                measurement = phrase[len("/工位"):].strip()
                                if pick.state=="preview":
                                    say("程序",pick.review_preview(pick.token,measurement,world,time.monotonic()))
                                else:
                                    say("程序",pick.survey(measurement,time.monotonic()))
                            except (ValueError,KeyError,TypeError,RuntimeError,OSError) as exc:
                                say("程序",str(exc))
                        continue
                    if pick and pick.engaged and command not in ("/hold","/quit"):
                        say("程序","抓取期间请用当前阶段按钮、/status 或停止键。")
                        continue
                    if pick:
                        pick.cancel()
                    epoch += 1
                    waiting = None
                    motion.cancel_pending()
                    player.pending = None
                    if command in ("/hold", "/quit"):
                        focus = scene_topic = None
                        player.clear()
                        if follower is not None and follower.active:
                            follower.stop("手动停止" if command == "/hold" else "退出", hold=False)
                        if home_return is not None and home_return.active:
                            home_return.stop("手动停止" if command == "/hold" else "退出", hold=False)
                        motion.hold()
                        say("程序", motion.last_result)
                        if command == "/quit":
                            done.set()
                    elif command in ("/auto", "/manual"):
                        auto = command == "/auto" and not manual_only
                        ui.auto.set(auto)
                        say("程序", "自动执行已开启。" if auto else "已切换为预览后手动执行。")
                    elif failure is not None:
                        say("程序", "Qwen 不可用，本次输入已丢弃，请重载后重新输入。")
                    else:
                        instruction, caption = phrase, "等待 Qwen 回复"
                        if args.record and not args.hover_only:
                            toggle_video()
                        waiting = (epoch, phrase)
                        frame_deadline = time.monotonic()+(6. if args.hover_only else 1.5)
                        if busy:
                            say("程序", "正在处理上一轮；其未执行目标已取消，将回答本轮输入。")
                if (watch and watch_ready and not watch.checking and ready and not busy
                        and waiting is None and motion.active is None and motion.pending is None
                        and player.active is None and player.pending is None):
                    watch.checking = True
                    epoch += 1
                    waiting = (epoch, watch.spec["action"])
                    record("watch_triggered", epoch=epoch, frames=watch.frames, event=watch.spec["event"],
                           gesture=watch.gesture_label, confidence=watch.confidence,
                           seconds=watch.last_stamp-watch.absent_since, blue_fraction=watch.clear)
                    say("程序", "条件持续满足，正在用当前画面重新确认目标和路径。")
                wait_for_cube = (args.hover_only and waiting is not None and "高位" in waiting[1]
                                 and now<frame_deadline and not hover_frame(world))
                if ready and not busy and waiting is not None and not wait_for_cube:
                    version, phrase = waiting
                    if rgb is None or camera_age > 1 or (args.parcel and not args.real and world is None):
                        say("程序", "等待 OpenMV 新鲜画面，请稍后重试。")
                        waiting = None
                    else:
                        frame_file = None
                        if args.save_frames:
                            frame = args.log_dir/f"chat-{stamp}-frames"/f"{version:04d}.png"
                            try:
                                frame.parent.mkdir(exist_ok=True)
                                Image.fromarray(rgb).save(frame)
                                frame_file = str(frame.relative_to(args.log_dir))
                            except OSError as exc:
                                record("frame_save_failed", epoch=version, reason=str(exc))
                        if args.parcel or args.save_frames:
                            record("scene_input", epoch=version, question=phrase, scene=world,
                                   measured_deg=degrees(bridge.measured), frame_file=frame_file)
                        recheck = bool(watch and watch.checking)
                        worker.requests.put({"epoch": version, "question": phrase, "rgb": rgb,
                                      "layout": args.lab_layout,
                                      "base": bridge.measured, "started": now,
                                      "limits": bridge.model.actuator_ctrlrange.copy(),
                                      "context": {"execution": current_activity(),
                                          "simulation_playback": player.status(),
                                          "event_recheck": recheck,
                                          "resume_steps": (watch.spec["steps"] if recheck and
                                                           watch.spec["expected"] is None else None),
                                          "focus": focus,
                                          "scene_topic": scene_topic,
                                          "mode": "real_z1" if args.real else "mujoco_simulated_feedback",
                                          "image_source": "OpenMV",
                                          **({"scene_estimate": world} if args.parcel else {}),
                                          "robot_feedback": bridge.measured is not None,
                                          "tcp_base_m": (None if args.joint_diagnostics or bridge.measured is None else
                                                         motion.kin.pose(bridge.measured)[0].round(4).tolist()),
                                          "calibrated_camera": False, "group": args.group,
                                          "controller": args.controller,"hover_only":args.hover_only},
                                      "execution": motion.last_result})
                        focus = scene_topic = None
                        busy, waiting = True, None
                while failure is None:
                    try:
                        response = worker.responses.get_nowait()
                    except Empty:
                        if not worker.process.is_alive():
                            fail_model(f"模型进程已退出（退出码 {worker.process.exitcode}）。")
                        break
                    kind = response["kind"]
                    if kind == "ready":
                        ready = True
                        say("程序", f"Qwen3-VL {args.model.upper()} {'NF4' if args.model == '4b' else 'BF16'} 已加载，可以输入自然语言。")
                    elif kind == "fatal":
                        record("model_exception", **{k: v for k, v in response.items() if k != "kind"})
                        fail_model("CUDA 显存不足，请先关闭占用显存的旧窗口。" if response.get("oom")
                                   else response["message"])
                    elif kind == "error":
                        busy = False
                        record("model_rejected", epoch=response["epoch"], reason=response["message"],
                               model_raw=response.get("model_raw"))
                        if response["epoch"] == epoch:
                            cancel_watch("模型复核未通过")
                            say("程序", "本轮未执行。" + response["message"])
                    elif kind == "answer":
                        busy = False
                        if response["epoch"] != epoch:
                            record("discarded", reason="superseded", epoch=response["epoch"])
                            continue
                        answer = response["answer"]
                        focus = response.get("focus")
                        scene_topic = response.get("scene_topic")
                        raw = response.get("model_raw")
                        gate = isinstance(raw, dict) and raw.get("tool") == (
                            "real_hover" if args.hover_only else "real_contact_gate")
                        say("程序" if gate else "Qwen", answer["reply"])
                        record("model_answer", answer=answer, question=response["question"],
                               epoch=response["epoch"],
                               model_raw=response.get("model_raw"),
                               semantics=response.get("semantics"),
                               policy_input=response.get("policy_input"),
                               source_plan=response.get("source_plan"), watch=response.get("watch"),
                               program=response.get("program"))
                        try:
                            if not args.joint_diagnostics:
                                plan = answer["plan"]
                                program = response.get("program")
                                request_key = "hover_request" if args.hover_only else "pick_request"
                                if gate and answer.get(request_key) is not None:
                                    if not pick or auto:
                                        raise ValueError("分段预览请使用 ./qwen_real.sh --model 4b --record")
                                    if (plan or program or response.get("watch") or
                                            motion.active is not None or motion.pending is not None):
                                        raise ValueError("请等其他动作结束再预览")
                                    say("下层",pick.propose(response,world,time.monotonic()))
                                    continue
                                if args.hover_only:
                                    if plan or program or response.get("watch") or answer.get("pick_request"):
                                        say("程序","当前窗口只允许手动点击空载高位对准。")
                                    continue
                                if player.active and (plan or program or response.get("watch")):
                                    raise ValueError("接触仿真正在播放，请先停止或等待结束")
                                if watch and watch.checking:
                                    watch.verify(response["question"], plan, response["semantics"], program)
                                elif response.get("watch"):
                                    cancel_watch("收到新条件")
                                    if (args.real or not bridge.link.demo or bridge.link.port is not None
                                            or not args.parcel or motion.active is not None or plan or program
                                            or time.monotonic()-response["started"] > 30):
                                        raise ValueError("只能在空闲且有效的蓝板仿真中监测")
                                    if response["watch"]["event"][0] == "gesture" and gesture_source is None:
                                        try:
                                            gesture_source = GestureSource()
                                        except (ImportError, OSError, RuntimeError, ValueError) as exc:
                                            raise ValueError(f"无法启动手势识别器，未登记任务。{exc}") from exc
                                    player.clear()
                                    watch = SceneWatch(response["watch"], time.monotonic(),
                                                       gesture_source=gesture_source)
                                    record("watch_started", spec=watch.spec)
                                    say("程序", watch.description + "。仅仿真，最多等 120 秒。停止键可取消。")
                                    continue
                                elif plan is not None or program:
                                    cancel_watch("收到新动作")
                                if program:
                                    if args.real or plan is not None or motion.active is not None:
                                        raise ValueError("仅可在空闲仿真中检查组合任务")
                                    metrics = player.propose(bridge.link, response, world, time.monotonic())
                                    route = response["recording"]["route"]
                                    record("program_preflight", epoch=epoch, program=program, metrics=metrics,
                                           route=route, resolved_steps=response["recording"]["resolved_steps"])
                                    if route["model_selection"]:
                                        height = response["recording"]["approach_m"]
                                        axis = response["recording"].get("free_axis")
                                        note = f" 晃动选用 {axis.upper()} 轴。" if axis else ""
                                        say("下层", f"有 {len(route['feasible'])} 条轨迹通过动力学检查。"
                                            f"Qwen 选择从抓取点上方 {height*100:g} cm 接近。{note}")
                                    if auto:
                                        play_program(world)
                                    else:
                                        say("程序", "整条接触轨迹预检通过。点击执行预览目标或按 Enter 播放。")
                                    continue
                                if plan is None:
                                    if not gate:
                                        say("程序", "本轮仅对话，未下发运动指令。")
                                    continue
                                player.clear()
                                report = motion.propose_plan(plan, response["embedding"], response["branch"],
                                                             response["base"], response["started"], camera_age,
                                                             response["question"], response.get("semantics"))
                                record("skill_preflight", plan=plan, branch=response["branch"], **report)
                                if report.get("held"):
                                    say("程序", motion.last_result)
                                    continue
                                labels = {"auto": "下层自动选择动作头或精调伺服",
                                          "joint_approach": "关节空间接近", "action-head": "VLA 动作头 + 逆解",
                                          "servo": "解析伺服 + 逆解", "sim_reset": "仿真回到上电初始位置",
                                          "joint_home": "关节回到上电初始位置",
                                          "gripper_position": "夹爪位置控制"}
                                routing = " → ".join(labels[m] for m in report["control_modes"])
                                say("下层", routing + "。" + preview_text(report))
                                if auto:
                                    target = motion.apply(camera_age)
                                    if watch and watch.checking:
                                        watch = None
                                    record("skill_started", plan=plan, controller=args.controller,
                                           joint_goal_deg=degrees(target))
                                    say("程序", "低层开始执行；执行期间仍可聊天或输入停止。")
                                else:
                                    say("程序", "请点击执行预览目标，或在MuJoCo按Enter。")
                                continue
                            target = action_target(answer, response["base"],
                                                   bridge.model.actuator_ctrlrange, response["question"])
                            if isinstance(target, str):
                                motion.hold()
                                say("程序", motion.last_result)
                            elif target is not None:
                                if args.self_test and (test_expected is None or
                                        abs(target[0]-test_expected[0]) > np.deg2rad(.05) or not np.allclose(
                                            target[1:], response["base"][1:], atol=1e-7)):
                                    raise ValueError("自检模型输出不等于预定 J1 小幅目标，拒绝执行")
                                report = motion.propose(target, response["base"], response["started"], camera_age)
                                record("preflight", target_deg=degrees(target), **report)
                                say("程序", f"MuJoCo 路径检查通过，目标（度）{degrees(target)}")
                                if auto:
                                    target = motion.apply(camera_age)
                                    record("applied", target_deg=degrees(target), source="auto")
                                    say("程序", "已下发目标，速度上限每轴 5°/s；等待编码器确认。")
                                else:
                                    say("程序", "请点击执行预览目标，或在 MuJoCo 按 Enter。")
                        except ValueError as exc:
                            cancel_watch("条件任务未通过预检")
                            motion.cancel_pending()
                            player.pending = None
                            focus = None
                            say("程序", "未执行：" + str(exc))
                            record("rejected", reason=str(exc))
                if pick:
                    notice = pick.poll(world,rgb,time.monotonic())
                    if pick.evidence and pick.engaged:
                        seen = pick.evidence
                        force = (payload or {}).get("j7_tau_nm")
                        evidence_text = "" if force is None else f"J7 {force:+.2f} N·m    "
                        if pick.lost_since is not None:
                            evidence_text += (seen.missing or "观测中断")+"，暂停推进"
                        elif pick.high_hover or (pick.segment.name=="approach" and pick.tracking):
                            evidence_text += f"路径 MPC  {pick.elapsed/pick.segment.duration:.1%}"
                            if pick.tracking:
                                t = pick.tracking
                                if "remaining_mm" in t:
                                    evidence_text += f"  距本段终点 {t['remaining_mm']:.1f} mm"
                                if "along_mm" in t:
                                    evidence_text += f"  沿程 {t['along_mm']:+.1f} mm  横向 {t['cross_mm']:.1f} mm"
                                evidence_text += f"  {t['axis']} 差 {t['axis_deg']:.2f}°"
                                if t.get("catching_up"):
                                    evidence_text += f"  等待追上 {t['wait_s']:.1f}s，保留路径"
                                else:
                                    evidence_text += f"  速率 {t['rate']:.0%}"
                        elif seen.anchor is not None:
                            evidence_text += ("已观察随动" if seen.rises>=3 else "夹持待核对")
                            evidence_text += f"    实测末端升高 {seen.details.get('tcp_rise_mm',0):.1f} mm"
                            if pick.decision.cycles:
                                evidence_text += f"    往返 {seen.beats//3}/{pick.decision.cycles}"
                        else:
                            evidence_text += "实拍局部跟踪"
                    if notice:
                        say("下层",notice)
                        if pick.state=="idle":
                            motion.last_result = notice
                result = motion.poll(camera_age)
                if result:
                    say("程序", result)
                    record("execution", result=result, measured_deg=degrees(bridge.measured))
                    if not args.joint_diagnostics:
                        record("execution_metrics", **(motion.last_metrics or {}))
                with bridge.link.lock:
                    reference = None if bridge.link.reference is None else bridge.link.reference.copy()
                    goal = None if bridge.link.goal is None else bridge.link.goal.copy()
                if motion.pending is not None:
                    goal = motion.pending[0]
                if not args.joint_diagnostics and motion.preview_goal() is not None:
                    goal = motion.preview_goal()
                line = pick.waypoints if pick else None
                region = None
                if pick and pick.route:
                    line = pick.route.line()
                    if pick.reviewed:
                        region = pick.route.station.rectangle()
                    goal = pick.segment.q[-1].copy()
                    if pick.grip is not None and pick.segment.name!="release":
                        goal[6] = pick.hold_ref
                preview, finished = player.sample(time.monotonic())
                if finished:
                    record("program_finished", metrics=finished, rendered_deg=degrees(preview["q"]))
                    player.summary = playback_result(finished)
                    say("程序", player.summary + "当前显示末帧。输入 /live 或下达新运动指令可返回原模拟关节状态。")
                with window.lock():
                    bridge.mirror = True
                    if args.parcel and not preview:
                        sample = display.sample(world,now)
                        if pick and pick.evidence:
                            sample = pick.evidence.display(sample,bridge.measured,now)
                        show_parcel(bridge.model, bridge.data, sample)
                    bridge.update()
                    if preview:
                        bridge.data.qpos[:] = preview["q"]
                        show_parcel(bridge.model, bridge.data, preview["scene"])
                        mj.mj_forward(bridge.model, bridge.data)
                        window.user_scn.ngeom = 0
                    else:
                        overlay.update(window.user_scn,reference,goal,line,region,
                                       high_hover=bool(pick and pick.high_hover))
                header = (("REAL Z1" if args.real else "SIM ONLY") +
                          (" | encoder feedback" if bridge.measured is not None else " | CONTROL LOCKED"))
                hint = ("REC   " if video is not None else "") + "Blue: command   Orange: goal   H/Space: hold"
                if line is not None:
                    header += " | "+("REVIEW "+pick.segment.name.upper() if pick.pending else pick.state.upper())
                    label = ("Green: high hover only" if pick.high_hover else
                             "Green: path  Cyan: survey" if region is not None else
                             "Yellow: object goals only" if pick.route is None else "Yellow: preview only")
                    hint = ("REC   " if video is not None else "")+label+"  H/Space: hold"
                if preview:
                    header = "SIM CONTACT | " + (preview["phase"] if player.active else "final frame")
                    hint = "H/Space: return to live view"
                window.set_texts((None, None, header, hint))
                sync_start = time.monotonic()
                window.sync()
                loop_stats["sync_ms"] = round(1000*(time.monotonic()-sync_start),2)
                if video is not None:
                    if video.error or video.archive.error:
                        toggle_video()
                    else:
                        paired = (payload or {}).get("q_rad")
                        if paired is None and rgb is not None and camera_age < .5:
                            paired = (bridge.link.gripper_near(camera_stamp) or {}).get("q")
                        video.offer(now, rgb if camera_age < .5 else None, degrees(paired),
                                    f"Z1 实机    /    OpenMV     ·     Qwen3-VL {args.model.upper()}     ·     {bridge.status}",
                                    instruction, caption, evidence_text)
                for clip in finishing[:]:
                    if not clip.is_alive():
                        finishing.remove(clip)
                        record("video_closed", file=clip.path.name, error=clip.error)
                        say("程序", f"录像失败，{clip.error}" if clip.error else f"录像已保存到 {clip.path}")
                if now-last_frame > .1 and rgb is not None:
                    ui.frame(rgb[::2,::2] if args.parcel else rgb, world)
                    last_frame = now
                if args.hover_only:
                    ui.update_actions(pick,False,ready and not busy)
                if args.follow_yellow:
                    ui.update_follow(follower, bridge.measured is not None and camera_age < .5)
                if now-last_status > .2:
                    angles = degrees(bridge.measured)
                    pending = motion.pending is not None or player.pending is not None or bool(pick and pick.pending)
                    if not args.hover_only:
                        ui.update_actions(pick, pending, ready and not busy)
                    activity = "仿真预演末帧，/live 退出" if player.summary else current_activity()
                    if follower is not None and follower.active:
                        activity = follower.message
                    if pick and (pick.state=="preview" or pick.pending):
                        remaining = max(0, int(np.ceil(pick.deadline-time.monotonic())))
                        activity = f"{pick.item['id']} · 剩余 {remaining} 秒 · {activity}"
                    if evidence_text:
                        activity = evidence_text + "    " + activity
                    rates = (f" · 采集 {camera_stats['fps']:.1f} / 主循环 {loop_stats['fps']:.1f} Hz"
                             if camera_stats and (args.hover_only or args.follow_yellow) else "")
                    ui.status.set(f"{'实机' if args.real else '模拟'} · {args.model.upper()}/{control_name} · {bridge.status} · "
                                  f"{'Qwen不可用' if failure else 'Qwen思考中' if busy else 'Qwen就绪' if ready else 'Qwen加载中'}{rates}\n"
                                  f"相机{'在线' if camera_age < 1 else '重连中 ' + camera_error[:56] if camera_error else '等待图像'} · {activity}\n"
                                  f"{'预演' if preview else '实测' if args.real else '模拟'}角度（度）：{degrees(preview['q']) if preview else angles}")
                    state = {"timestamp": time.time(), "pid": os.getpid(), "model_size": args.model,
                             "watch": watch.spec if watch else None,
                             **({"scene_estimate": world} if args.parcel else {}),
                             "real": args.real, "ready": ready, "busy": busy,"hover_only":args.hover_only,
                             "follow_yellow": args.follow_yellow, "follow_rate_deg": args.follow_rate,
                             "controller":control_name,
                             "model_pid": worker.process.pid, "model_error": failure, "camera_error": camera_error,
                             "status": bridge.status, "camera_age": camera_age,
                             "camera_stats": camera_stats, "viewer_loop": loop_stats,
                             "measured_deg": angles, "command_deg": degrees(reference),
                             "rendered_deg": degrees(bridge.data.qpos),
                             "contact_preview": preview["phase"] if preview else None,
                             "preview_running": player.active is not None, "preview_pending": player.pending is not None,
                             "render_feedback_error_deg": (None if preview or bridge.measured is None else
                                 float(np.rad2deg(np.max(np.abs(bridge.data.qpos-bridge.measured))))),
                             "goal_deg": degrees(goal), "execution": current_activity(),
                             "active": motion.active is not None, "pending": pending, "auto": auto,
                             "video": video.path.name if video is not None else None}
                    if args.hover_only:
                        state.update(motors=bridge.link.diagnostics(),hover_tracking=pick.tracking,
                                     hover_stop=pick.last_stop,
                                     holding=goal is not None and pick.state=="idle")
                    if follower is not None:
                        state.update(follow_active=follower.active, follow_state=follower.state,
                                     follow_message=follower.message, follow_tracking=follower.tracking,
                                     holding=goal is not None and not follower.active)
                    if home_return is not None:
                        state.update(home_active=home_return.active, home_state=home_return.state,
                                     home_message=home_return.message, home_error_deg=home_return.error_deg)
                    if real_gesture is not None:
                        state.update(real_gesture_armed=True, real_gesture_label=real_gesture.label,
                                     real_gesture_confidence=real_gesture.confidence,
                                     real_gesture_frames=real_gesture.frames,
                                     real_gesture_hand=real_gesture.hand_detected,
                                     gesture_pending=gesture_pending is not None)
                    else:
                        state.update(real_gesture_armed=False, gesture_pending=gesture_pending is not None)
                    if pick and pick.state!="idle":
                        state.update(pick_state=pick.state,pick_phase=pick.segment.name if pick.route else None,
                                     active=pick.state=="following",surveyed=pick.reviewed,
                                     pick_target=pick.item["id"],pick_can_confirm=pick.can_confirm,
                                     encoder_desk_and_edge_mm=pick.encoder_gaps,
                                     pick_evidence=pick.evidence.details if pick.evidence else None)
                        if pick.engaged:
                            record("telemetry", **state)
                    if not args.joint_diagnostics:
                        state.update(group=args.group, controller=control_name,
                                     plan=motion.last_plan, tcp_base_m=(None if bridge.measured is None else
                                         motion.kin.pose(bridge.measured)[0].tolist()))
                        if motion.active is not None:
                            state.update(waypoint_index=motion.active["index"],
                                         control_mode=motion.active["current_mode"],
                                         tcp_reference_m=motion.active["reference"].tolist())
                            record("telemetry", **state)
                    temporary = args.log_dir / "status.tmp"
                    temporary.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
                    temporary.replace(args.log_dir / "status.json")
                    last_status = now
                ui.root.update()
                if (args.instruction is not None and ready and not busy and waiting is None
                        and bridge.measured is not None and camera_age < 1):
                    commands.put(args.instruction)
                    args.instruction = None
                if args.self_test:
                    if now > test_deadline and test_finish is None:
                        raise RuntimeError("自检超时，检查日志；未确认完成")
                    if test_stage == 0 and ready and bridge.measured is not None and camera_age < 1:
                        test_origin = bridge.measured.copy()
                        test_expected = test_origin.copy()
                        if args.self_test_return_deg is None:
                            test_expected[0] += np.deg2rad(2)
                            commands.put("请让第一关节沿正方向转动2度，其他关节保持不动。")
                            test_stage = 1
                        else:
                            test_expected[0] = np.deg2rad(args.self_test_return_deg)
                            commands.put(f"请把J1转到{args.self_test_return_deg:.4f}度，其他关节保持不动。")
                            test_stage = 2
                    elif result and "确认动作完成" in result:
                        if test_stage == 1:
                            test_expected = bridge.measured.copy()
                            test_expected[0] = test_origin[0]
                            commands.put(f"请把J1转到{np.rad2deg(test_origin[0]):.4f}度，其他关节保持不动。")
                            test_stage = 2
                        elif test_stage == 2:
                            record("self_test_passed", origin_deg=degrees(test_origin),
                                   final_deg=degrees(bridge.measured))
                            say("程序", "小幅往返自检通过，程序保持运行，可继续对话。")
                            test_finish = now
                            args.self_test = False
                            if args.exit_after_test:
                                done.set()
                done.wait(.015)
    finally:
        if pick:
            pick.shutdown()
        if real_gesture is not None:
            real_gesture.close()
        if home_return is not None and home_return.active:
            home_return.stop("程序退出", hold=False)
        if follower:
            follower.stop("程序退出", hold=False)
        motion.hold()
        done.set()
        bridge.link.done.set()
        bridge.link.join(timeout=2)
        if video is not None:
            with lock:
                shared.pop("frame_sink", None)
            video.done.set()
            finishing.append(video)
        worker.close()
        if gesture_source:
            gesture_source.close()
        camera.join(timeout=4)
        for clip in finishing:
            clip.close()
            record("video_closed", file=clip.path.name, error=clip.error)
            print(f"录像失败，{clip.error}" if clip.error else f"录像已保存到 {clip.path}", flush=True)
        status = args.log_dir / "status.json"
        if status.is_file() and json.loads(status.read_text(encoding="utf-8")).get("pid") == os.getpid():
            last = dict(timestamp=time.time(), pid=os.getpid(), real=args.real, ready=False,
                        active=False, pending=False, busy=False, status="对话窗口已关闭")
            temporary = status.with_suffix(".tmp")
            temporary.write_text(json.dumps(last, ensure_ascii=False), encoding="utf-8")
            temporary.replace(status)
        record("closed")
        log.close()
        journal.close()
        ui.root.destroy()


if __name__ == "__main__":
    main()
