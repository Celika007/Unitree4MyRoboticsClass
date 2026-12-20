"""Render a recorded Z1 physics rollout with two MuJoCo views and a measured object trace."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from board_physics import contact_model, jaw_contacts
from program_playback import phase_name


WIDTH, HEIGHT = 1440, 864
FPS = 25
WHITE, MUTED, ACCENT = "#f7fafb", "#b4c7d9", "#64ead4"


@lru_cache(maxsize=12)
def font(size):
    path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    return ImageFont.truetype(path, size, index=2)


def camera(azimuth, elevation, distance, lookat):
    cam = mj.MjvCamera()
    cam.lookat[:] = lookat
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    return cam


def label(draw, xy, text, size=21, color=WHITE, anchor="lm"):
    draw.text(xy, text, fill=color, font=font(size), anchor=anchor)


def plot(draw, index, values, caption):
    lo, hi = min(-2., min(values)), max(2., max(values))
    xs = np.linspace(500,1404,len(values))
    ys = 790 - 78*(values-lo)/(hi-lo)
    label(draw,(500,685),caption,21,MUTED)
    label(draw,(1404,684),f"{values[index]:+.1f} mm",22,ACCENT,"rm")
    draw.line((500,790+78*lo/(hi-lo),1404,790+78*lo/(hi-lo)),fill="#506578",width=2)
    pts = list(zip(xs,ys))
    draw.line(pts,fill="#30495a", width=2)
    draw.line(pts[:index+1],fill=ACCENT,width=4)
    x,y = pts[index]
    draw.ellipse((x-6,y-6,x+6,y+6),fill=WHITE)


def render(path, *, still=False):
    path = Path(path)
    report = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        samples, phases = f["samples"], f["phases"]
    m = contact_model(report["objects"])
    m.vis.global_.offwidth, m.vis.global_.offheight = 840, 504
    d = mj.MjData(m)
    obj = report["metrics"][0]["object"]
    cube = obj.startswith("cube-")
    adr = m.joint(obj+"_pose").qposadr[0]
    xyz = samples[:,adr:adr+3]
    lift = 1000*(xyz[:,2]-xyz[0,2])
    axis = next((m["axis"].upper() for m in report["metrics"] if "axis" in m), "Y" if cube else "X")
    component = "XYZ".index(axis)
    offset = 1000*(xyz[:,component]-xyz[0,component])
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    opt.geomgroup[4] = 1
    wide = camera(106,-19,1.065,[.25,-.065,.18])
    close = camera(-46,-22,.46,[.37,-.112,.036]) if cube else camera(122,-18,.52,[.397,-.012,.048])
    frames = list(range(0,len(samples),2))
    if frames[-1] != len(samples)-1:
        frames.append(len(samples)-1)
    note = ("蓝板场景取自已保存的 OpenMV 图像。曲线为仿真物体中心相对初始位置的位移。" if cube else
            "剪刀手来自独立测试图片，触发时序为模拟。交接区固定，未跟踪人手，夹爪不松开。")
    writer = None
    if still:
        frames = [int(np.flatnonzero(phases=="close")[-1]), len(samples)-1]
    else:
        writer = imageio_ffmpeg.write_frames(str(path.with_suffix(".mp4")), (WIDTH,HEIGHT), fps=FPS,
            codec="libx264", quality=8, output_params=["-movflags","+faststart","-threads","4"])
        writer.send(None)
    try:
        with mj.Renderer(m,height=504,width=840) as renderer:
            for idx in frames:
                d.qpos[:] = samples[idx]
                mj.mj_forward(m,d)
                image = Image.new("RGB",(WIDTH,HEIGHT),"#101c29")
                draw = ImageDraw.Draw(image)
                label(draw,(32,33),"UNITREE Z1    /    MUJOCO     ·     " + report["model"].upper() +
                      "     ·     接触仿真",20,ACCENT)
                label(draw,(32,86),report["question"],36)
                label(draw,(1404,84),f"{idx*report['dt']:.2f}  /  {report['seconds']:.2f} s",25,MUTED,"rm")
                for cam,x,caption in ((wide,28,"机械臂全景"),(close,884,"夹爪接触")):
                    renderer.update_scene(d,camera=cam,scene_option=opt)
                    view = renderer.render()
                    if cam is close:
                        view = view[:,156:-156]
                    image.paste(Image.fromarray(view), (x,128))
                    draw.rounded_rectangle((x+8,137,x+118,176),radius=4,fill="#101c29")
                    label(draw,(x+16,156),caption,19,MUTED)
                phase = phases[idx]
                name = phase_name(phase)
                label(draw,(32,690),name,28)
                fingers = jaw_contacts(m,d,obj) & {"moving","fixed"}
                label(draw,(32,743),f"物体抬升    {max(0,lift[idx]):.1f} mm",23,MUTED)
                label(draw,(32,784),f"接触物体的夹指    {len(fingers)} / 2",22,ACCENT if len(fingers)==2 else MUTED)
                plot(draw,idx,offset,f"物体沿基座 {axis} 轴的位移")
                label(draw,(32,835),note,19,MUTED)
                if still or idx==frames[-1]:
                    name = "end" if idx == frames[-1] else "contact"
                    image.save(path.with_name(path.stem+"-"+name+".png"))
                if writer is not None:
                    data = np.asarray(image).tobytes()
                    writer.send(data)
                    if idx == frames[-1]:
                        for _ in range(FPS):
                            writer.send(data)
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--still", action="store_true")
    args = parser.parse_args()
    for name in args.paths:
        render(name, still=args.still)
