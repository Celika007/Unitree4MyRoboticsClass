"""Reproduce the 18 December kinematic review. No device, viewer or dynamics."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from parcel_scene import RealParcelTracker
from pick_evidence import CubeEvidence,request_target,unique_cube
from pick_path import LAYOUT,Station,plan_route
from twin.grasp_path import ARCHIVE


CHAT = LAYOUT.parent/"logs/chat-20261218-152643.jsonl"
FRAMES = ARCHIVE/"cube-visibility/paired-corners"


def optics():
    samples = json.loads((FRAMES/"frames.json").read_text())["rows"]
    tracker = RealParcelTracker(LAYOUT,{r["t"]:r for r in samples}.get,grid_only=False)
    offsets,xy = [],[]
    evidence = None
    for row in samples:
        rgb = cv2.imread(str(FRAMES/row["file"]))[:,:,::-1].copy()
        scene = tracker.update(rgb,row["t"])
        if not scene.get("fixed_reference"):
            continue
        obj = unique_cube(scene)
        if evidence is None:
            evidence = CubeEvidence(obj,scene,Station.camera_estimate(obj))
        evidence.observe(scene,rgb,row["t"]+.1,"approach")
        offsets.append(scene["cube_view"]["pnp_vs_surface_mm"])
        xy.append(np.array(obj["center_m"][:2])*1000)
    return dict(source=str(FRAMES.relative_to(LAYOUT.parent)),received=len(samples),
                usable=len(xy),tracked=evidence.count,
                surface_xy_span_mm=np.ptp(xy,axis=0).round(3).tolist(),
                pnp_vs_surface_xy_norm_mm=np.percentile(np.linalg.norm(np.array(offsets)[:,:2],axis=1),
                                                        [0,50,100]).round(2).tolist(),
                registered=[o["candidate"] for o in scene["objects"]],
                warning="The cardboard box visible in the recording is missing from the registered objects.")


def limits(route):
    results = []
    for s in route.segments:
        dt = np.diff(s.timing)
        v = np.diff(s.q,axis=0)/dt[:,None]
        accel = np.diff(v,axis=0,prepend=np.zeros((1,7)),append=np.zeros((1,7)))
        accel /= ((np.r_[0.,dt]+np.r_[dt,0.])*.5)[:,None]
        cart = np.linalg.norm(np.diff(s.xyz,axis=0),axis=1)/dt
        results.append([np.rad2deg(abs(v).max()),np.rad2deg(abs(accel).max()),cart.max()*1000])
    return dict(zip(("peak_deg_s","peak_deg_s2","peak_tcp_mm_s"),np.max(results,axis=0).round(3).tolist()))


def review():
    with CHAT.open() as file:
        rows = [json.loads(line) for line in file]
    calls = [r for r in rows if r["kind"]=="model_answer" and isinstance(r.get("model_raw"),dict)
             and r["model_raw"].get("tool")=="real_contact_gate"]
    events = []
    for i,row in enumerate(calls):
        scene = row["semantics"]
        item,decision = request_target(row["question"],row["model_raw"]["decision"],scene)
        q = np.array(scene["payload"]["q_rad"])
        for comparison in ([False,True] if i==0 else [False]):
            intent = replace(decision,cycles=2) if comparison else decision
            route = plan_route(Station.camera_estimate(item),item,intent,q,
                               [o for o in scene["objects"] if o is not item])
            result = dict(epoch=row["epoch"],question=row["question"] if not comparison else None,
                          label="additional_two_cycle_geometry" if comparison else "archived_request",
                          instance=item["id"],surveyed=False,paired_age_ms=scene["payload"]["age_ms"],
                          initial_deg=np.rad2deg(q).round(4).tolist(),**limits(route),**route.report())
            if not events:
                signals = [r["evidence"] for r in rows if r["kind"]=="payload" and
                           r["camera_stamp"]>=scene["timestamp_monotonic"] and "q_rad" in r["evidence"]]
                gaps = [route.checker.monitor(np.array(s["q_rad"])) for s in signals]
                feedback = dict(frames=len(gaps),posture="folded_and_unloaded_gripper",
                                abs_peak_j7_Nm=max(abs(s["j7_tau_nm"]) for s in signals),
                                max_pair_age_ms=max(abs(s["age_ms"]) for s in signals))
            events.append(result)
    return dict(source=CHAT.name,kind="offline_static_geometry",hardware_commands=0,
                calibrated=False,real_grasp_verified=False,feedback=feedback,
                optics=optics(),routes=events,
                caveat=("Archive-based estimates only. Negative moving_cube clearance after intentional "
                        "closing refers to the unloaded reference, not physical penetration or measured force."))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    report = json.dumps(review(),indent=2,ensure_ascii=False,allow_nan=False)
    if args.out:
        with args.out.open("x",encoding="utf-8") as output:
            print(report,file=output)
    else:
        print(report)
