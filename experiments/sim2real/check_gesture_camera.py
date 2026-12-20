"""Observe OpenMV frame timing and static gestures locally. No image files, SDK or actions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from openmv_camera import OpenMVCamera
from parcel_scene import ParcelTracker
from scene_watch import GestureSource


def bench(port, seconds, *, start=False):
    tracker = ParcelTracker(Path(__file__).with_name("lab_layout.json"))
    labels, items, states = Counter(), Counter(), Counter()
    frames, latencies = [], []
    source = GestureSource()
    camera = None
    longest, streak = 0, 0
    try:
        camera = OpenMVCamera(port)
        version = camera.version()
        if start:
            camera.start(vga=True)
        while not frames or monotonic() - frames[0] < seconds:
            rgb = cv2.rotate(camera.frame(timeout=4),cv2.ROTATE_180)
            if rgb.shape != (480,640,3):
                raise ValueError("VGA mode required for the measured board. Use --start.")
            stamp = monotonic()
            frames.append(stamp)
            world = tracker.update(rgb,stamp)
            states[world["status"]] += 1
            items.update(x["candidate"] for x in world["objects"])
            begin = monotonic()
            label, score = source(rgb)
            latencies.append(monotonic()-begin)
            labels[label if score >= .65 else "unconfirmed"] += 1
            streak = streak+1 if label == "Victory" and score >= .65 else 0
            longest = max(longest,streak)
    finally:
        if camera:
            camera.close()
        source.close()
    intervals = np.diff(frames)
    return dict(source="OpenMV", firmware=list(version), duration_s=round(frames[-1]-frames[0],2),
                frames=len(frames), fps=round(1/float(intervals.mean()),2) if intervals.size else None,
                max_gap_ms=round(float(intervals.max())*1000,2) if intervals.size else None,
                gesture_cpu_median_ms=round(float(np.median(latencies))*1000,2),
                gesture_counts=dict(labels), board_status=dict(states), object_frames=dict(items),
                longest_victory_streak=longest, saved_images=0, robot_connected=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",default="/dev/ttyACM0")
    parser.add_argument("--seconds",type=float,default=10.)
    parser.add_argument("--start",action="store_true",help="load the same VGA RAM script as qwen_sim.sh")
    args = parser.parse_args()
    print(json.dumps(bench(args.port,args.seconds,start=args.start),ensure_ascii=False,indent=2))
