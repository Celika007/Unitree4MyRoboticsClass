"""OpenMV board observation and optional read-only Z1 mirror. No action interface."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import time
import threading

import cv2
import numpy as np

from link import Link
from board_access import observation_slot
from vision_chat import camera_loop
from parcel_scene import DisplayBuffer, ParcelTracker, show_parcel
from viewer import JointBridge, native_viewer

HERE = Path(__file__).parent


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def summary(rows, elapsed):
    report = {"frames":len(rows), "visible":sum(bool(row["objects"]) for row in rows), "seconds":elapsed,
              "processed_fps":len(rows)/elapsed, "status_counts":dict(Counter(s["status"] for s in rows)),
              "motor_commands_sent":False, "calibrated":False}
    report["per_class"] = {}
    for kind in ("cardboard_box","yellow_cube"):
        instances = [obj for row in rows for obj in row["objects"] if obj["candidate"] == kind]
        stats = {"detected_frames":len(instances)}
        if instances:
            centers = np.array([o["center_m"] for o in instances])*1000
            stats.update(median_center_mm=np.median(centers,axis=0).tolist(),
                         measured_size_mm=(np.array(instances[0]["size_m"])*1000).tolist(),
                         center_std_mm=centers.std(axis=0).tolist(),
                         median_fit_rms_px=float(np.median([o["fit_rms_vga_px"] for o in instances])))
        report["per_class"][kind] = stats
    report["both_detected_frames"] = sum(len(r["objects"])==2 for r in rows)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--layout", type=Path, default=HERE/"lab_layout.json")
    p.add_argument("--out", type=Path, default=HERE/"logs"/time.strftime("board-%Y%m%d-%H%M%S"))
    p.add_argument("--frames", type=int, default=0, help="0 keeps streaming")
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--encoders", action="store_true", help="mirror Z1 feedback, never apply a target")
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    bridge = JointBridge(lab_layout=args.layout)
    tracker = ParcelTracker(args.layout)
    rows = []
    with ExitStack() as stack:
        request = stack.enter_context(observation_slot())
        shared, lock, done = {}, threading.Lock(), threading.Event()
        worker = threading.Thread(target=camera_loop,
                                  args=(args.port,shared,lock,done,True,tracker),daemon=True)
        display = DisplayBuffer()
        if args.encoders:
            link = Link(bridge.model.actuator_ctrlrange.copy())
            bridge.link = link
            link.start()
            stack.callback(link.join)
            stack.callback(link.done.set)
            if not bridge.wait_for_feedback():
                raise SystemExit("无编码器反馈。请检查 z1_ctrl 或省略 --encoders 单独观察桌面。")
        window = None
        if args.viewer:
            window = stack.enter_context(native_viewer(bridge.model,bridge.data,
                                                        show_left_ui=False, show_right_ui=False))
            with window.lock():
                window.cam.lookat[:] = [.105,.025,.055]
                window.cam.distance = 1.65
                window.cam.azimuth, window.cam.elevation = -90,-36
                window.opt.geomgroup[4] = 1
        log = stack.enter_context((args.out/"frames.jsonl").open("w",buffering=1))
        print(args.out, flush=True)
        worker.start()
        stack.callback(worker.join, 5.)
        stack.callback(done.set)
        started = time.monotonic()
        previous_stamp = None
        renders = 0
        snapshot = None
        frame_index = 0
        try:
            while not args.frames or len(rows)<args.frames:
                if window is not None and not window.is_running():
                    break
                if request.exists():
                    break
                if not worker.is_alive():
                    raise SystemExit("相机采集线程已退出，请检查 OpenMV 连接或串口占用。")
                with lock:
                    rgb,scene = shared.get("rgb"),shared.get("scene")
                now = time.monotonic()
                if scene is None:
                    started = now
                    time.sleep(.01)
                    continue
                stamp = scene["timestamp_monotonic"]
                if window is not None:
                    sample = display.sample(scene,now)
                    with window.lock():
                        show_parcel(bridge.model,bridge.data,sample)
                        bridge.update()
                    label = " + ".join(obj["id"]+(" (held)" if obj["held"] else "")
                                       for obj in sample["objects"])
                    window.set_texts((None,None,"OBSERVE ONLY | "+(label or "no target"),
                                      "Z1 feedback" if bridge.measured is not None else "No live Z1 pose"))
                    window.sync()
                    renders += 1
                if stamp == previous_stamp:
                    time.sleep(.012 if window else .003)
                    continue
                previous_stamp = stamp
                scene = dict(scene,frame_index=frame_index,capture_time=time.time()-(now-stamp))
                frame_index += 1
                if window is None:
                    show_parcel(bridge.model,bridge.data,scene)
                    bridge.update()
                if bridge.measured is not None:
                    scene["measured_deg"] = np.rad2deg(bridge.measured).tolist()
                if scene["objects"]:
                    snapshot = (rgb,scene)
                rows.append(scene)
                log.write(json.dumps(scene)+"\n")
                write_json(args.out/"latest.json", scene)
                if not args.frames and len(rows)>600:
                    rows.pop(0)
        except KeyboardInterrupt:
            pass
        finally:
            elapsed = time.monotonic()-started
            if not args.frames and rows:
                elapsed = time.monotonic()-rows[0]["timestamp_monotonic"]
            if snapshot is not None:
                rgb, scene = snapshot
                cv2.imwrite(str(args.out/"observed.png"),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                write_json(args.out/"observed.json",scene)
            report = summary(rows,elapsed)
            report["total_samples"] = frame_index
            report["viewer_syncs"] = renders
            if args.frames and window:
                report["viewer_sync_hz"] = renders/elapsed
            write_json(args.out/"summary.json",report)
            write_json(args.out/"latest.json",{"status":"offline","objects":[],"control_valid":False})
            print(json.dumps(report,ensure_ascii=False))


if __name__ == "__main__":
    main()
