"""Offline OpenMV replay. Measure fresh object poses, alternate outlines and track gaps."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np

from parcel_scene import RealParcelTracker
from pick_evidence import CubeEvidence, unique_cube
from pick_path import PickPose
from twin.cube_view import candidates, contour_pose, silhouette_3d
from twin.geometry import iou
from twin.rig import LAYOUT


def read_frames(directory):
    manifest = directory/"frames.json"
    if manifest.exists():
        rows = json.loads(manifest.read_text())["rows"]
    else:
        rows = [json.loads(line) for line in (directory/"frames.jsonl").read_text().splitlines()]
    if not rows or not all(a["t"]<b["t"] for a,b in zip(rows,rows[1:])):
        raise ValueError(f"缺少图像记录或时间戳无序 {directory}")
    return rows


def bounds(box):
    x,y,w,h = box
    return np.array([x,y,x+w,y+h])


class CorrelationFilter:
    """Seed CSRT once from a unique yellow component. Never use its box for pose."""
    def __init__(self):
        if not hasattr(cv2,"TrackerCSRT_create"):
            raise RuntimeError("CSRT 需要 opencv-contrib，请使用 qwen_twin.sh --compare-camera")
        self.model = None

    def update(self, bgr, detected):
        if self.model is None:
            if detected is None:
                return None
            self.model = cv2.TrackerCSRT_create()
            self.model.init(bgr,tuple(detected))
            return detected
        ok,box = self.model.update(bgr)
        return list(box) if ok else None


def replay(directory, csrt=False):
    rows = read_frames(directory)
    paired = {r["t"]:r for r in rows if r.get("q") is not None}
    tracker = RealParcelTracker(LAYOUT,paired.get if paired else None,grid_only=True)
    if tracker.table is None:
        raise ValueError(tracker.error)
    correlation = CorrelationFilter() if csrt else None
    evidence = None
    for row in rows:
        stamp = row["t"]
        path = directory/row["file"]
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise OSError(f"无法读取 {path}")
        rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        start = time.perf_counter()
        scene = tracker.update(rgb,stamp)
        elapsed = 1000*(time.perf_counter()-start)
        view = scene["cube_view"]
        boxes = view["boxes"]
        box = boxes[0] if len(boxes)==1 else None
        result = dict(i=row["index"],t=stamp,processing_ms=round(elapsed,3),
                      ref=scene.get("reference_reason"),boxes=boxes,
                      stage=view.get("corner_status"),edge=view.get("edge_source"),
                      alarm=view.get("track_alarm"),rms_px=view.get("rms_pnp_px"))
        try:
            item = unique_cube(scene)
        except ValueError:
            item = None
        if item:
            result.update(id=item["id"],xyz=item["center_m"])
            if paired and evidence is None:
                evidence = CubeEvidence(item,scene,PickPose.camera_estimate(item))
        # Check logged, paired observations against the first selected target.
        # Do not rebind after a generation change or synthesize encoder samples.
        if evidence is not None:
            try:
                result["paired_hover"] = bool(evidence.observe(scene,rgb,stamp,"hover"))
            except ValueError as exc:
                result.update(paired_hover=False,issue=str(exc))
        if scene.get("reference_reason")=="optical_table_pnp" and box:
            # The alternate route shares only fixed-camera extrinsics and the
            # raw component. No measured or predicted 3D object pose is supplied.
            (_,hull), = candidates(rgb,separate=True)
            proxy = silhouette_3d(tracker.table.camera,tracker.table.layout["object_sizes_m"]["yellow_cube"],hull)
            if proxy is not None:
                result.update(outline=proxy["center_m"],outline_rms_px=proxy["fit_rms_px"])
                start = time.perf_counter()
                fit = contour_pose(rgb,tracker.table.camera,proxy["size_m"],proxy)
                if fit is not None:
                    result.update(contour=fit["center_m"],contour_rms_px=fit["fit_rms_px"],
                                  refinement_ms=round(1000*(time.perf_counter()-start),3))
        if correlation is not None:
            start = time.perf_counter()
            tracked = correlation.update(bgr,box)
            result.update(csrt=tracked,csrt_ms=round((time.perf_counter()-start)*1000,3))
            if box and tracked:
                result["box_iou"] = iou(bounds(box),bounds(tracked))
        yield result


def percentile(values,p=95):
    return round(float(np.percentile(values,p)),3) if len(values) else None


def coverage(rows,key):
    """No accuracy claim. Spread measures repeatability only on a static sequence."""
    measured = [r for r in rows if r.get(key) is not None]
    if not measured:
        return dict(frames=0)
    x = np.array([r[key] for r in measured])*1000
    center = np.median(x,axis=0)
    gaps = np.diff([r["t"] for r in measured])
    return dict(frames=len(measured),median_mm=center.round(2).tolist(),
                deviation_p95_mm=percentile(np.linalg.norm(x-center,axis=1)),
                max_interval_ms=percentile(1000*gaps,100))


def summarize(rows):
    pairs = [1000*np.linalg.norm(np.subtract(r["xyz"],r["outline"]))
             for r in rows if r.get("xyz") and r.get("outline")]
    refined = [1000*np.linalg.norm(np.subtract(r["xyz"],r["contour"]))
               for r in rows if r.get("xyz") and r.get("contour")]
    ids = [r["id"] for r in rows if r.get("id")]
    result = dict(frames=len(rows),duration_s=round(rows[-1]["t"]-rows[0]["t"],3),
                  references=dict(Counter(r["ref"] for r in rows)),
                  single_box=sum(len(r["boxes"])==1 for r in rows),
                  measured=coverage(rows,"xyz"),outline=coverage(rows,"outline"),
                  contour=coverage(rows,"contour"),contour_pairs=len(refined),
                  contour_difference_median_mm=percentile(refined,50),
                  contour_difference_p95_mm=percentile(refined),
                  refinement_p95_ms=percentile([r["refinement_ms"] for r in rows if r.get("contour")]),
                  id_changes=sum(x!=y for x,y in zip(ids,ids[1:])),
                  sources=dict(Counter(r["edge"] for r in rows if r.get("xyz"))),
                  failures=dict(Counter((r["alarm"] if r["stage"]=="six_vertices" else r["stage"])
                                        or r["ref"] for r in rows if not r.get("xyz"))),
                  position_difference_median_mm=percentile(pairs,50),
                  reprojection_p95_px=percentile([r["rms_px"] for r in rows if r.get("xyz")]),
                  processing_p95_ms=percentile([r["processing_ms"] for r in rows]))
    if any("paired_hover" in r for r in rows):
        result["first_instance_paired_hover_frames"] = sum(r.get("paired_hover",False) for r in rows)
    if "csrt" in rows[0]:
        overlaps = [r["box_iou"] for r in rows if "box_iou" in r]
        result.update(csrt_frames=sum(r["csrt"] is not None for r in rows),
                      box_iou_p05=percentile(overlaps,5),box_iou_median=percentile(overlaps,50),
                      csrt_p95_ms=percentile([r["csrt_ms"] for r in rows]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories",nargs="+",type=Path)
    parser.add_argument("--out",type=Path,required=True,help="新建输出目录，保留每帧来源及拒绝原因")
    parser.add_argument("--csrt",action="store_true",help="可选的二维相关滤波对照，只比较检测框一致性")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    report = dict(opencv=cv2.__version__,hardware_commands=0,sequences={})
    for directory in args.directories:
        tag = directory.name.removesuffix(".frames")
        with (args.out/f"{tag}.jsonl").open("x",encoding="utf-8") as stream:
            results = []
            for r in replay(directory,args.csrt):
                results.append(r)
                print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=stream)
        stats = summarize(results)
        report["sequences"][tag] = stats
        print(tag,stats["measured"]["frames"],"/",stats["frames"],
              "换号",stats["id_changes"],"粗轮廓",stats["outline"]["frames"],
              "六维轮廓",stats["contour"]["frames"],flush=True)
    with (args.out/"summary.json").open("x",encoding="utf-8") as out:
        json.dump(report,out,indent=2,ensure_ascii=False,allow_nan=False)


if __name__=="__main__":
    main()
