"""Exercise Tk, native MuJoCo and the actual Qwen worker using recorded camera/gesture samples."""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import cv2
import numpy as np

import robot_chat as chat
from scene_watch import GestureSource
from replay_composition import EXAMPLES, GESTURE_DIR, LOGS


def replay_camera(port, shared, lock, done, rotate180, tracker):
    rgb = cv2.cvtColor(cv2.imread(str(LOGS/"chat-20261216-190405-frames/0012.png")),cv2.COLOR_BGR2RGB)
    while not done.is_set():
        now = time.monotonic()
        scene = tracker.update(rgb, now)
        with lock:
            shared.update(rgb=rgb, stamp=now, scene=scene)
        done.wait(.07)


def exercise(size, dest, *, live_board=False):
    dest.mkdir(parents=True, exist_ok=True)
    status = dest/"status.json"
    args = chat.parse_args(["--sim","--parcel","--manual","--model",size,"--log-dir",str(dest)])
    args.instruction = EXAMPLES["cube"][0]
    log = []
    started = time.time()
    phase = 0
    negatives = 0
    since = time.monotonic()
    failures = []
    gallery = {s:cv2.cvtColor(cv2.imread(str(GESTURE_DIR/(s+".jpg"))),cv2.COLOR_BGR2RGB)
               for s in ["victory","fist"]}

    class SampleGestures(GestureSource):
        def __call__(self, rgb):
            # Deliberately separate from the archived board. This checks the
            # recognizer, latch and fresh recheck, not a live person in the image.
            nonlocal negatives
            result = super().__call__(gallery["victory" if phase >= 7 else "fist"])
            if phase < 7 and result[0] == "Closed_Fist":
                negatives += 1
            return result

    class TestWindow(chat.ChatWindow):
        def __init__(self, commands, *options):
            super().__init__(commands,*options)
            self.commands = commands
            self.root.after(100,self.tick)

        def tick(self):
            nonlocal phase,since
            def send(command):
                nonlocal phase,since
                self.commands.put(command)
                log.append(dict(stage=phase, command=command, t=round(time.time()-started,2)))
                phase += 1
                since = time.monotonic()

            try:
                if time.time()-started > 135 or time.monotonic()-since > 50:
                    raise RuntimeError(f"GUI test timed out at stage {phase}")
                if status.is_file():
                    s = json.loads(status.read_text())
                    if s["timestamp"] >= started:
                        if s["real"] or s["model_error"] or s["active"] or s["goal_deg"]:
                            raise RuntimeError("unexpected motor goal or model failure")
                        elapsed = time.monotonic()-since
                        if phase == 0 and s["preview_pending"]:
                            send("/apply")
                        elif phase == 1 and s["preview_running"] and elapsed > .65:
                            if np.allclose(s["rendered_deg"], s["measured_deg"]):
                                raise RuntimeError("preview did not animate")
                            send("/hold")
                        elif phase == 2 and not s["preview_running"] and s["contact_preview"] is None:
                            send("/auto")
                        elif phase == 3 and s["auto"]:
                            send(EXAMPLES["cube"][0])
                        elif phase == 4 and s["contact_preview"] and not s["preview_running"]:
                            send("/live")
                        elif phase == 5 and not s["contact_preview"]:
                            send(EXAMPLES["parcel"][0])
                        elif phase == 6 and s["watch"] and not s["busy"] and negatives >= 5:
                            send("/status")
                        elif phase == 7 and s["preview_running"]:
                            send("/status")
                        elif phase == 8 and s["contact_preview"] and not s["preview_running"]:
                            send("/live")
                        elif phase == 9 and not s["contact_preview"] and not s["watch"]:
                            if s["render_feedback_error_deg"] != 0:
                                raise RuntimeError("did not return to encoder display")
                            send("/quit")
                            return
            except Exception as exc:
                failures.append(str(exc))
                self.commands.put("/quit")
                return
            self.root.after(100,self.tick)

    capture = chat.camera_loop if live_board else replay_camera
    with patch.object(chat,"ChatWindow",TestWindow), patch.object(chat,"camera_loop",capture), \
            patch.object(chat,"GestureSource",SampleGestures):
        chat.run_chat(args)
    log_path = max(dest.glob("chat-*.jsonl"),key=lambda p:p.stat().st_mtime)
    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    kinds = [e["kind"] for e in events]
    triggered = [e for e in events if e["kind"]=="watch_triggered"]
    finished = [e for e in events if e["kind"]=="program_finished"]
    checks = dict(completed=phase==10, started=kinds.count("program_started")==3,
                  finished=len(finished)==2, rejected_fists=negatives >= 5,
                  one_victory=len(triggered)==1 and triggered[0]["gesture"]=="Victory",
                  no_motor_commands=not any(k in kinds for k in ("applied","skill_started","execution","telemetry")),
                  no_failures=not failures)
    result = dict(passed=all(checks.values()), checks=checks, failures=failures, model=size,
                  recorded_input=not live_board, synthetic_gesture_timing=True, log=log_path.name, stages=log)
    (dest/"check.json").write_text(json.dumps(result, ensure_ascii=False,indent=2)+"\n")
    print(result["checks"], failures)
    return result["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["2b","4b"],default="2b")
    parser.add_argument("--live-board",action="store_true",help="use live OpenMV board frames, still use separate gesture samples")
    args = parser.parse_args()
    dest = LOGS/"compositions"/("gui-"+args.model+("-openmv" if args.live_board else ""))
    if not exercise(args.model,dest,live_board=args.live_board):
        raise SystemExit(1)
