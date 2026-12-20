"""Recorded OpenMV → Qwen → event verification → MuJoCo. Never opens the camera or SDK."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import cv2
import numpy as np

from board_physics import LAYOUT, ASSUMED_MASS, OFFER
from model_lifecycle import model_slot
from program_playback import preflight
from replay_board_chat import SESSION, LOGS, load_frame
from scene_watch import GestureSource, SceneWatch
from task_policy import TaskPolicy


EXAMPLES = {
    "cube": ("把黄色小方块拿起来晃两下", [["pick","cube-2"],["shake","auto",2]]),
    "parcel": ("如果我出剪刀手就拿快递盒递给我", [["pick","parcel-2"],["offer"]]),
}
DEMO_Q = np.array([0.,1.45,-1.1,-.35,0.,0.,-.4])
GESTURE_DIR = Path.home()/".cache/z1-models/gestures"


def replay_gesture(spec, scene, board_rgb):
    """Feed real static recognition samples with synthetic timing, separate from the archived RGB."""
    source = GestureSource()
    watch = SceneWatch(deepcopy(spec), 0., gesture_source=source)
    inputs = [("no_hand", board_rgb)]
    for name in ("fist", "thumb_up", "victory"):
        frame = cv2.imread(str(GESTURE_DIR/(name+".jpg")))
        if frame is None:
            raise ValueError(f"缺少离线手势测试样本 {name}")
        inputs.append((name, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    log = []
    try:
        for name, rgb in inputs:
            for _ in range(4):
                t = (len(log)+1)*.1
                scene["timestamp_monotonic"] = t
                trigger = watch.advance(scene, rgb, t)
                log.append(dict(t=round(t,2), sample=name, label=watch.gesture_label,
                                score=round(watch.confidence,4), frames=watch.frames, trigger=trigger))
                if trigger:
                    if name != "victory" or watch.gesture_label != "Victory":
                        raise ValueError("错误的手势触发")
                    watch.checking = True
                    return watch, log
        raise ValueError("剪刀手样本没有触发监测器")
    finally:
        source.close()


def run(policy, which, dest, *, zero=False):
    question, expected = EXAMPLES[which]
    event = next(r for r in map(json.loads, SESSION.read_text().splitlines())
                 if r["kind"] == "scene_input" and r["epoch"] == 12)
    rgb = load_frame(event)
    q = np.zeros(7) if zero else DEMO_Q.copy()
    scene = deepcopy(event["scene"])
    context = dict(mode="mujoco_simulated_feedback", scene_estimate=scene,
                   execution="尚未执行任务", image_source="recorded OpenMV",
                   controller="auto", calibrated_camera=False, group="A2.0")
    report = dict(question=question, model=policy.model_size, real=False, recorded=event["frame_file"],
                  start_q_rad=q.tolist(), assumed_masses_kg=ASSUMED_MASS, friction=1.,
                  simulated_offer_m=OFFER.tolist(), live_handover=False)
    policy.history.clear()
    policy.crop_cache.clear()
    start = time.monotonic()
    policy.observe_instances(rgb, scene)
    reply, _, _ = policy.ask_task(rgb, question, context)
    report.update(reply=reply, trace=policy.last_raw, inference_s=round(time.monotonic()-start,3))
    if which == "parcel":
        spec = policy.last_watch
        if (not spec or spec["event"] != ["gesture","Victory"] or spec["steps"] != expected
                or policy.last_program or reply["plan"]):
            raise ValueError(f"手势条件没有完整登记 {reply}")
        watch, log = replay_gesture(spec, scene, rgb)
        report.update(watch=spec, synthetic_timing=True, separate_gesture_samples=True, gesture_log=log)
        # Replay the recorded desktop for the fresh spatial check. No real webcam is being used.
        scene["timestamp_monotonic"] = time.monotonic()
        policy.crop_cache.clear()
        policy.observe_instances(rgb, scene)
        context["resume_steps"] = spec["steps"]
        reply, _, _ = policy.ask_task(rgb, spec["action"], context)
        watch.verify(spec["action"], reply["plan"], scene, policy.last_program)
    elif policy.last_watch:
        raise ValueError("不应为直接请求注册条件")
    program = policy.last_program
    if not program or program["steps"] != expected:
        raise ValueError(f"任务不匹配 {reply}")
    start = time.monotonic()
    data = preflight(program, context, q, LAYOUT, policy=policy, question=question)
    report.update(program=program, route=data["route"], resolved_steps=data["resolved_steps"],
                  preflight_s=round(time.monotonic()-start,3),
                  metrics=data["metrics"], objects=data["objects"], dt=data["dt"], seconds=data["seconds"])
    basename = dest/(which+"-"+policy.model_size+("-zero" if zero else ""))
    basename.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    np.savez_compressed(basename.with_suffix(".npz"), samples=data["samples"], phases=data["phases"])
    print(basename, report["metrics"], flush=True)
    return basename


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["2b","4b"], default="2b")
    parser.add_argument("--zero", action="store_true")
    parser.add_argument("--output", type=Path, default=LOGS/"compositions")
    parser.add_argument("--render", action="store_true", help="also render MP4 using MuJoCo")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    with model_slot():
        model = TaskPolicy(model_size=args.model)
        paths = [run(model, name, args.output, zero=args.zero) for name in EXAMPLES]
        del model
    if args.render:
        from render_composition import render
        for path in paths:
            render(path)
