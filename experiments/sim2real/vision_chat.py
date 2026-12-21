"""Continuous OpenMV/Qwen conversation with reviewed Z1 joint targets."""

import argparse
from collections import deque
import json
import struct
import threading
import time
from pathlib import Path
from queue import Empty, Queue

import cv2
import glfw
import mujoco.viewer
import numpy as np
if __package__:
    from .link import Link
    from .openmv_camera import OpenMVCamera
    from .viewer import JointBridge
else:
    from link import Link
    from openmv_camera import OpenMVCamera
    from viewer import JointBridge

PROMPT = """你是实验室Z1助手。根据最新图像、当前七轴角度及对话回答。
输出单个JSON，字段 reply 是简短中文回答，delta_deg 是 null 或七个关节相对位移的度数数组。
数组顺序J1,J2,J3,J4,J5,J6,夹爪。只有用户明确要求某个关节按明确方向和角度移动时才给数组。
观察、问答、否定、停止、模糊方向都用null。当前相机未做手眼标定，视觉抓物或笛卡尔移动应说明需要标定，delta_deg用null。
所有动作只生成预览目标，用户在MuJoCo按Enter后才执行。你没有动作完成的证据，不能声称执行完成。
观察模式只描述可见变化，不提议动作。不要从单目图猜测真实距离。
夹爪使用第七维角度，模型范围-90到0度，负方向张开，正方向闭合，0度为闭合标称位置。
对于只说打开或关闭而没有明确角度的请求，请询问目标角度。"""


def validate_answer(raw):
    answer = json.loads(
        raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    )
    if not isinstance(answer, dict) or not isinstance(answer.get("reply"), str):
        raise TypeError("模型输出缺少文本 reply")
    delta = answer.get("delta_deg")
    if isinstance(delta, list) and len(delta) == 7 and all(x is None for x in delta):
        answer["delta_deg"] = delta = None
    if delta is not None:
        if (
            not isinstance(delta, list)
            or len(delta) != 7
            or any(type(x) not in (int, float) for x in delta)
        ):
            raise ValueError("关节位移必须为七个数")
        if not np.isfinite(delta).all():
            raise ValueError("无效角度")
    return answer


class VisionModel:
    def __init__(self, prompt=PROMPT):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        torch.set_num_threads(1)
        path = Path.home() / ".cache/z1-models/Qwen3-VL-2B-Instruct"
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                path, dtype=torch.bfloat16, local_files_only=True
            )
            .to("cuda")
            .eval()
        )
        self.history = []
        self.prompt = prompt

    def ask(self, rgb, question, q, watch=False):
        from PIL import Image

        angles = None if q is None else np.rad2deg(q).round(2).tolist()
        text = f"模式={'观察' if watch else '对话'}。当前关节度数={angles}。用户：{question}"
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.prompt}]},
            *self.history,
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": Image.fromarray(rgb)},
                    {"type": "text", "text": text},
                ],
            },
        ]
        batch = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        with self.torch.inference_mode():
            output = self.model.generate(
                **batch,
                max_new_tokens=220,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        raw = self.processor.decode(output[0, batch.input_ids.shape[1] :], skip_special_tokens=True)
        self.last_raw = raw
        answer = validate_answer(raw)
        if watch:
            answer["delta_deg"] = None
        else:
            self.history.extend(
                [
                    {"role": "user", "content": [{"type": "text", "text": question}]},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": json.dumps(answer, ensure_ascii=False)}
                        ],
                    },
                ]
            )
            self.history = self.history[-12:]
        return answer


class FrameRate:
    """Measure each producer independently. Avoid assuming every frame is drawn."""
    def __init__(self):
        self.times = deque(maxlen=32)
        self.count = 0
        self.max_gap = 0.

    def sample(self, stamp):
        gap = stamp-self.times[-1] if self.times else 0.
        self.max_gap = max(self.max_gap,gap)
        self.times.append(stamp)
        self.count += 1
        span = self.times[-1]-self.times[0]
        return dict(count=self.count,fps=round((len(self.times)-1)/span,2) if span>0 else 0.,
                    gap_ms=round(1000*gap,2),max_gap_ms=round(1000*self.max_gap,2))


def camera_loop(port, shared, lock, done, rotate180, tracker=None, jpeg=True):
    while not done.is_set():
        try:
            capture_frames(port, shared, lock, done, rotate180, tracker, jpeg)
        except (OSError, ValueError, RuntimeError, struct.error, cv2.error) as exc:
            with lock:
                shared.pop("rgb", None)
                shared.pop("stamp", None)
                shared.pop("scene", None)
                shared.pop("camera_stats", None)
                shared["camera_error"] = str(exc)
            done.wait(2)


def capture_frames(port, shared, lock, done, rotate180, tracker, jpeg=True):
    camera = None
    rate = FrameRate()
    observed = 0
    try:
        camera = OpenMVCamera(port)
        print("OpenMV firmware", camera.version(), flush=True)
        camera.start(vga=tracker is not None, jpeg=tracker is not None and jpeg)
        while not done.is_set():
            rgb = camera.frame()
            stamp = time.monotonic()
            if rotate180:
                rgb = cv2.rotate(rgb, cv2.ROTATE_180)
            with lock:
                sink = shared.get("frame_sink")
            scene = None if tracker is None else tracker.update(rgb, stamp)
            stats = rate.sample(stamp)
            stats["processing_ms"] = round(1000*(time.monotonic()-stamp),2)
            if scene and scene.get("position_source")=="grid_base_pnp":
                view = scene["cube_view"]
                if (scene.get("reference_reason")=="optical_table_pnp" and len(view["boxes"])==1
                        and view.get("corner_status")=="six_vertices"
                        and any(o["candidate"]=="yellow_cube" for o in scene["objects"])):
                    observed += 1
                stats["full_cube_frames"] = observed
            with lock:
                shared["rgb"], shared["stamp"], shared["scene"] = rgb, stamp, scene
                shared["camera_stats"] = stats
                shared.pop("camera_error", None)
                if sink is not None and shared.get("frame_sink") is sink:
                    sink(rgb, stamp, (scene or {}).get("payload"))
    finally:
        if camera:
            camera.close()


def model_loop(shared, lock, requests, responses, done, interval):
    try:
        model = VisionModel()
        print("Qwen已加载。输入问题或明确关节指令；/hold 保持，/quit 退出。", flush=True)
        last = 0.0
        while not done.is_set():
            try:
                epoch, question = requests.get(timeout=0.1)
                watch = False
            except Empty:
                if time.monotonic() - last < interval:
                    continue
                epoch, question, watch = None, "描述当前画面，最多两句话。", True
            with lock:
                rgb, stamp, q = shared.get("rgb"), shared.get("stamp", 0), shared.get("q")
            if rgb is None or time.monotonic() - stamp > 1 or q is None:
                if not watch:
                    print("等待新鲜相机和关节反馈，请稍后重试。", flush=True)
                done.wait(0.2)
                continue
            started = time.monotonic()
            try:
                answer = model.ask(rgb, question, q, watch)
                if watch:
                    with lock:
                        shared["observation"] = answer["reply"]
                        shared["observation_stamp"] = time.monotonic()
                else:
                    responses.put((epoch, answer, q, started, watch))
            except (OSError, ValueError, RuntimeError, TypeError) as exc:
                print("模型本次响应失败：", exc, flush=True)
            last = time.monotonic()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print("模型加载失败：", exc, flush=True)
        done.set()


def terminal_loop(commands, done):
    while not done.is_set():
        try:
            phrase = input().strip()
        except EOFError:
            commands.put("/quit")
            return
        if phrase:
            commands.put(phrase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real", action="store_true", help="use real Z1 feedback and Enter-to-apply"
    )
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument(
        "--rotate180", action="store_true", help="rotate camera image for an upside-down mount"
    )
    parser.add_argument(
        "--interval", type=float, default=5.0, help="seconds between silent visual observations"
    )
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be at least 1 second")
    bridge = JointBridge()
    bridge.link = Link(bridge.model.actuator_ctrlrange.copy(), demo=not args.real)
    done, lock = threading.Event(), threading.Lock()
    shared = {}
    commands, requests, responses, keys = Queue(), Queue(), Queue(), Queue()
    workers = [
        threading.Thread(
            target=camera_loop, args=(args.port, shared, lock, done, args.rotate180), daemon=True
        ),
        threading.Thread(
            target=model_loop,
            args=(shared, lock, requests, responses, done, args.interval),
            daemon=True,
        ),
        threading.Thread(target=terminal_loop, args=(commands, done), daemon=True),
    ]
    bridge.link.start()
    bridge.wait_for_feedback()
    for worker in workers:
        worker.start()
    epoch, pending_until = 0, 0.0
    print("模式：" + ("实机，Enter提交预览目标" if args.real else "模拟反馈"), flush=True)
    try:
        with mujoco.viewer.launch_passive(
            bridge.model, bridge.data, key_callback=keys.put
        ) as window:
            window.cam.lookat[:] = [0.13, 0, 0.24]
            window.cam.distance = 1.12
            while window.is_running() and not done.is_set():
                window.sync()
                with window.lock():
                    bridge.update()
                    while not commands.empty():
                        phrase = commands.get_nowait()
                        epoch += 1
                        pending_until = 0
                        if phrase in ("/quit", "/hold", "停止", "停下"):
                            bridge.link.hold()
                            if phrase == "/quit":
                                done.set()
                        else:
                            requests.put((epoch, phrase))
                    while not responses.empty():
                        version, answer, base, started, watch = responses.get_nowait()
                        if not watch and version != epoch:
                            continue
                        print("Qwen：" + answer["reply"], flush=True)
                        delta = answer.get("delta_deg")
                        if delta is None or watch:
                            continue
                        target = bridge.link.target_from_feedback(base) + np.deg2rad(delta)
                        limits = bridge.model.actuator_ctrlrange
                        if (
                            bridge.measured is None
                            or time.monotonic() - started > 30
                            or np.max(np.abs(bridge.measured - base)) > 0.03
                            or np.any(target < limits[:, 0])
                            or np.any(target > limits[:, 1])
                        ):
                            print("目标已过期、反馈变化或超出限位，请重新提问。", flush=True)
                            continue
                        bridge.data.ctrl[:] = target
                        bridge.mirror = False
                        pending_until = time.monotonic() + 30
                        print(
                            "目标角度：",
                            np.rad2deg(target).round(2).tolist(),
                            "，窗口Enter提交。",
                            flush=True,
                        )
                    while not keys.empty():
                        key = keys.get_nowait()
                        with lock:
                            camera_age = time.monotonic() - shared.get("stamp", 0)
                        if key == glfw.KEY_ENTER and (
                            time.monotonic() >= pending_until or camera_age > 1
                        ):
                            print("没有待提交的语言目标，请重新输入指令。", flush=True)
                            continue
                        try:
                            bridge.update([key])
                            if key in (glfw.KEY_ENTER, glfw.KEY_H):
                                pending_until = 0
                        except ValueError as exc:
                            print(exc, flush=True)
                    bridge.update()
                    with lock:
                        shared["q"] = None if bridge.measured is None else bridge.measured.copy()
                        rgb, stamp = shared.get("rgb"), shared.get("stamp", 0)
                label = "REAL" if args.real else "DEMO"
                label += " | Encoder pose" if bridge.mirror else " | Target preview"
                if bridge.measured is None:
                    label += " | NO VALID ROBOT FEEDBACK"
                if time.monotonic() - stamp > 1:
                    label += " | CAMERA STALE"
                    pending_until = 0
                window.set_texts((None, None, label, "Enter: apply proposal  H: hold  M: view"))
                if rgb is not None:
                    cv2.imshow("OpenMV live", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    cv2.waitKey(1)
                done.wait(0.02)
    finally:
        done.set()
        bridge.link.done.set()
        bridge.link.join()
        workers[0].join(timeout=12)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
