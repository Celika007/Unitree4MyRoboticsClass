"""Live OpenMV measurements. No SDK, robot socket, language model or physics."""
import argparse
from contextlib import ExitStack
from itertools import islice
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

if "." in __package__:
    from ..demo_video import font
    from ..parcel_scene import RealParcelTracker
else:
    from demo_video import font
    from parcel_scene import RealParcelTracker
from .passive import latest, stream
from .cube_view import candidates, contour_pose, silhouette_3d
from .fixture import FixtureAlignment
from .rig import LAYOUT, REFERENCE, estimate_camera, read


class OutlineOnly:
    """Independent RGB silhouette baseline. Only fixed landmarks use PnP."""
    def __init__(self, intrinsics=None):
        ref,layout = read(REFERENCE),read(LAYOUT)
        camera,rig = estimate_camera(None,ref,layout,read(intrinsics) if intrinsics else None,
                                     fixed_only=True)
        self.alignment = FixtureAlignment(camera,ref,rig,partial_view=True)
        self.pitch = rig["pitch_mm"]
        self.size = layout["object_sizes_m"]["yellow_cube"]

    def update(self,rgb,stamp):
        camera,ref = self.alignment.estimate(rgb,stamp)
        matches = list(candidates(rgb,separate=True))
        obj = None
        if camera is not None and len(matches)==1:
            coarse = silhouette_3d(camera,self.size,matches[0][1])
            obj = contour_pose(rgb,camera,self.size,coarse) or coarse
        return dict(frame="z1_base",timestamp_monotonic=stamp,control_valid=False,
                    position_source="silhouette_free_depth",fixed_reference=camera is not None,
                    reference_reason=ref.get("reason"),reference_pitch_mm=self.pitch,
                    reference_pixels=ref.get("holes_uv",[]) if camera is not None else [],
                    cube_view=dict(boxes=[box for box,_ in matches],proxy=obj,control_valid=False),
                    objects=[])


def target(scene):
    """Return a fresh estimate or nothing. Never reuse a coordinate across a gap."""
    view = scene["cube_view"]
    if not scene["fixed_reference"] or len(view["boxes"])!=1:
        return None
    cubes = [o for o in scene["objects"] if o["candidate"]=="yellow_cube"]
    return cubes[0] if len(cubes)==1 else view["proxy"] if not cubes else None


def overlay(rgb, scene, fps):
    page = Image.new("RGB",(640,592),"#10202a")
    page.paste(Image.fromarray(rgb),(0,40))
    draw = ImageDraw.Draw(page)
    def label(x,y,text,size=16,fill="#f0f6fd"):
        draw.text((x,y),text,fill=fill,font=font(size),anchor="lm")
    obj = target(scene)
    view = scene["cube_view"]
    measured = obj and obj["geometry"]=="grid_base_pnp"
    color = "#51ffd6" if measured else "#ffc75a"
    for x,y in scene.get("reference_pixels",[]):
        draw.ellipse((x-3,y+37,x+3,y+43),outline="#44ccff",width=2)
    for x,y,w,h in view["boxes"]:
        draw.rectangle((x,40+y,x+w,40+y+h),outline=color,width=2)
    if measured:
        for x,y in view["vertices_px"]:
            draw.ellipse((x-2,y+38,x+2,y+42),fill="#ff9330")
    partial = scene.get("reference_reason")=="partial_mount_pnp"
    label(12,20,"OpenMV    /    Z1 基座系    ·    "+("底座部分遮挡" if partial else "仅观察"),17)
    pitch = scene.get("reference_pitch_mm")
    pitch_text = f"{pitch:g} mm" if pitch is not None else "待定位"
    label(345,20,f"固定孔  {len(scene.get('reference_pixels',[]))}    ·    {pitch_text}",15,"#84deff")
    label(555,20,f"{fps:.1f} fps",15)
    note = "按 Q 或 Esc 退出"
    if obj:
        xyz = np.asarray(obj["center_m"])*1000.
        method = {"silhouette_tilted":"倾斜轮廓估计",
                  "silhouette_normals_6d":"六维轮廓拟合"}.get(obj["geometry"],"轮廓粗估")
        measured_label = {"lk_edges":"光流引导六边","wide_lk_edges":"光流重定位","support_edges":"轮廓引导六边"}
        label(12,542,measured_label.get(view.get("edge_source"),"六点 PnP") if measured else method,18,color)
        label(149,542,"    ".join(f"{k}  {v:+.0f}" for k,v in zip("XYZ",xyz))+"    mm",19)
        label(12,575,f"方块中心估计    ·    图像拟合残差 {obj['fit_rms_vga_px'] if measured else obj['fit_rms_px']:.2f} px",15,"#bad2e1")
    else:
        message = ("未锁定底座与孔阵" if not scene["fixed_reference"] else
                   "多个黄色候选" if len(view["boxes"])>1 else
                   "仅有二维轮廓" if view["boxes"] else "未见黄色方块")
        label(12,542,message,18,color)
        label(12,575,"当前帧没有三维坐标",15,"#bad2e1")
    label(492,575,note,14,"#bad2e1")
    return page


def run(args):
    cv2.setNumThreads(1)
    if args.outline_only:
        tracker = OutlineOnly(args.intrinsics)
    else:
        tracker = RealParcelTracker(LAYOUT,grid_only=True,intrinsics=args.intrinsics)
        if tracker.table is None:
            raise ValueError(tracker.error)
    with ExitStack() as stack:
        done = False
        if not args.headless:
            import tkinter as tk
            from PIL import ImageTk
            root = tk.Tk()
            stack.callback(root.destroy)
            root.title("OpenMV · 黄块实时定位")
            def stop(*_):
                nonlocal done
                done = True
            root.protocol("WM_DELETE_WINDOW",stop)
            for key in ("<Escape>","q","Q"):
                root.bind(key,stop)
            panel = tk.Label(root,borderwidth=0)
            panel.pack()
        frames,meta = stack.enter_context(stream(port=args.port,camera_only=True,reuse_only=args.reuse_camera))
        frames = stack.enter_context(latest(frames,meta))
        log = stack.enter_context(args.log.open("x",encoding="utf-8")) if args.log else None
        first = previous = None
        count = seen = full = 0
        fps = 0.
        for rgb,row in islice(frames,args.frames or None):
            stamp = row["t"]
            if first is None:
                first = stamp
            started = time.perf_counter()
            scene = tracker.update(rgb,stamp)
            scene["processing_ms"] = round((time.perf_counter()-started)*1000,3)
            scene["frame_gap_ms"] = None if previous is None else round((stamp-previous)*1000,3)
            previous = stamp
            obs = target(scene)
            count += 1
            seen += int(obs is not None)
            full += int(obs is not None and obs["geometry"]=="grid_base_pnp")
            fps = (count-1)/max(.001,stamp-first)
            if log:
                log.write(json.dumps(scene,ensure_ascii=False,allow_nan=False)+"\n")
                log.flush()
            if not args.headless:
                panel.photo = ImageTk.PhotoImage(overlay(rgb,scene,fps))
                panel.configure(image=panel.photo)
                root.update()
                if done:
                    break
        print(f"相机 {count} 帧，{fps:.2f} FPS，六点定位 {full} 帧，轮廓估计 {seen-full} 帧，"
              f"跳过旧帧 {meta['superseded']}，未连接机械臂。")


def main():
    parser = argparse.ArgumentParser(description="只读 OpenMV，蓝板和目标均可移动。")
    parser.add_argument("--port",default="/dev/ttyACM0")
    parser.add_argument("--reuse-camera",action="store_true",help="只读现有图像流")
    parser.add_argument("--headless",action="store_true")
    parser.add_argument("--outline-only",action="store_true",
                        help="只拟合黄块的三维轮廓，物体不做 PnP，孔阵仍用于相机定位")
    parser.add_argument("--frames",type=int,default=0,help="默认持续到退出")
    parser.add_argument("--log",type=Path,help="逐帧保存到新的 JSONL 文件")
    parser.add_argument("--intrinsics",type=Path)
    args = parser.parse_args()
    if args.frames<0:
        parser.error("帧数不能为负")
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    except (OSError,RuntimeError,ValueError) as exc:
        raise SystemExit(f"无法继续相机观察。{exc}") from exc


if __name__=="__main__":
    main()
