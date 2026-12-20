"""Reproducible offline perception checks on physically rendered RGB and scripted faults."""
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import apply, difference, invert, rect, transform
from .markers import RgbFrontend, Observation
from .simulator import LOGS, ROOT, TABLE, Simulation, desk, jaw_contacts, tcp_pose
from .tracking import Gripper, Tracker, Visibility


def save(path, report):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False,
                               default=lambda x:x.tolist())+"\n", encoding="utf-8")


def stats(numbers):
    if not numbers:
        return {"n":0}
    p = np.percentile(numbers,[50,95,100]).round(3)
    return dict(n=len(numbers),median=p[0],p95=p[1],maximum=p[2])


def jaw_box(camera, tcp):
    # Estimate the aperture region in the TCP frame. Does not query the item.
    return camera.roi(tcp,[.095,.04,.045])


def tracker_for(camera, item):
    return Tracker(camera,item["id"],item["code"],item["size_m"])


def register(frontend,rgb,tracker,stamp):
    obs = frontend.observe(rgb,tracker.code,tracker.size,registration=True,support_z=TABLE)
    return tracker.register(stamp,obs,semantic_id=tracker.instance_id,rgb=rgb)


def grid(seed=20261217, n=24, *, width=640):
    rows = []
    rng = np.random.default_rng(seed)
    with Simulation(width=width,height=width*3//4) as sim:
        sensor = RgbFrontend(sim.camera)
        for index in range(n):
            for item in sim.objects:
                xyz = np.array(item["center_m"]) + rng.uniform([-.045,-.025,0],[.045,.014,0])
                rot = Rotation.from_euler("Z",rng.uniform(-np.pi,np.pi))
                sim.set_fixture(item["id"], transform(xyz,rot))
            rgb = sim.image()
            if index == 0:
                LOGS.mkdir(exist_ok=True,parents=True)
                cv2.imwrite(str(LOGS/f"registration-{width}.png"),rgb[:,:,::-1])
            hits = sensor.detect(rgb,registration=True)
            for obj in sim.objects:
                result = sensor.observe(rgb,obj["code"],obj["size_m"],registration=True,
                                        support_z=TABLE,detections=hits)
                r = dict(index=index,instance_id=obj["id"],corners=result.points,ids=result.ids)
                if result.fix:
                    distance, angle = difference(result.fix.T_base_object,sim.truth(obj["id"]))
                    r.update(mm=distance*1000,deg=np.rad2deg(angle),rms=result.fix.rms_px)
                on_plane = sensor.observe(rgb,obj["code"],obj["size_m"],registration=True,
                                          support_z=TABLE,resting=True,detections=hits)
                if on_plane.fix:
                    distance,angle = difference(on_plane.fix.T_base_object,sim.truth(obj["id"]))
                    r.update(plane_mm=distance*1000,plane_deg=np.rad2deg(angle),plane_rms=on_plane.fix.rms_px)
                rows.append(r)
    return dict(seed=seed,width=width,trials=len(rows),fixes=sum("mm" in r for r in rows),
                mm=stats([r["mm"] for r in rows if "mm" in r]),
                deg=stats([r["deg"] for r in rows if "deg" in r]),
                within_10mm_10deg=sum(r.get("mm",99)<10 and r.get("deg",99)<10 for r in rows),
                plane_mm=stats([r["plane_mm"] for r in rows if "plane_mm" in r]),
                plane_deg=stats([r["plane_deg"] for r in rows if "plane_deg" in r]),
                plane_within_10mm_10deg=sum(r.get("plane_mm",99)<10 and r.get("plane_deg",99)<10 for r in rows),
                rows=rows)


def motion_replay(which, *, width=640, tactile=False, blackout=None):
    """Replay previously simulated joints and object physics only into the renderer and scorer."""
    base = ROOT/f"logs/compositions/{which}-2b"
    config = json.loads(base.with_suffix(".json").read_text())
    items = config["objects"]
    for obj in items:
        obj["code"] = 1 if obj["candidate"] == "yellow_cube" else 2
    target = config["metrics"][0]["object"]
    obj = next(o for o in items if o["id"] == target)
    with np.load(base.with_suffix(".npz")) as archive:
        frames,phases = archive["samples"],archive["phases"]
    rows = []
    with Simulation(items,width=width,height=width*3//4) as sim:
        track = tracker_for(sim.camera,obj)
        sensor = RgbFrontend(sim.camera)
        for i in range(0,len(frames),5):
            stamp = i*config["dt"]
            sim.data.qpos[:] = frames[i]
            mj.mj_forward(sim.model,sim.data)
            rgb = sim.image()
            # Test sensor dropout without synthesizing a 'truth ROI'.
            if blackout and blackout[0] <= stamp < blackout[1]:
                rgb = np.zeros_like(rgb)
            tcp = tcp_pose(sim.data)
            contact = {"fixed","moving"} <= jaw_contacts(sim.model,sim.data,target)
            gripper = Gripper(tcp,jaw_box(sim.camera,tcp),closed=bool(frames[i,6]>-1.11),
                              dual_contact=contact if tactile else None)
            before = time.perf_counter()
            found = []
            if i == 0:
                state = register(sensor,rgb,track,stamp)
            elif track.state.visibility != Visibility.LOST:
                state,obs = track.observe(sensor,rgb,stamp,gripper)
                found = obs.ids
            else:
                state = track.state
            r = dict(t=stamp,phase=str(phases[i]),ids=found,
                     sensor_ms=1000*(time.perf_counter()-before),
                     contact_truth=bool(contact), **state.record())
            if state.T_base_object is not None:
                dist,angle = difference(state.T_base_object,sim.truth(target))
                r.update(mm=dist*1000,deg=np.rad2deg(angle))
            rows.append(r)
    summary = dict(which=which, width=width, tactile_proxy=tactile,blackout=blackout,
                   frames=len(rows),global_scans=sensor.full_scans,local_scans=sensor.local_scans,
                   visibility=Counter(r["visibility"] for r in rows),
                   sources=Counter(r["source"] for r in rows),
                   first_held=next((r["t"] for r in rows if r["is_grasped"]),None),
                   held_while_no_contact=sum(r["is_grasped"] and not r["contact_truth"] for r in rows),
                   last_held=rows[-1]["is_grasped"],last_alarm=rows[-1]["alarm"],
                   mm=stats([r["mm"] for r in rows if "mm" in r]),
                   held_mm=stats([r["mm"] for r in rows if r["is_grasped"]]),
                   local_ms=stats([r["sensor_ms"] for r in rows[1:] if r["visibility"]!=Visibility.LOST]))
    return dict(**summary,rows=rows)


def main():
    cv2.setNumThreads(1)
    summary = []
    for width in (320,640,1280):
        result = grid(width=width)
        save(LOGS/f"grid-{width}.json",result)
        result.pop("rows")
        print(result,flush=True)
        summary.append(result)
    for kind in ("cube","parcel"):
        for tactile,blackout in ((False,None),(True,None),(True,(6.3,6.9)),(True,(6.3,8.1))):
            result = motion_replay(kind,tactile=tactile,blackout=blackout)
            tag = "touch" if tactile else "rgb"
            if blackout:
                tag += "-short" if blackout[1]<7 else "-long"
            save(LOGS/f"track-{kind}-{tag}.json",result)
            result.pop("rows")
            print(result,flush=True)
            summary.append(result)
    save(LOGS/"perception.json",summary)


if __name__ == "__main__":
    main()
