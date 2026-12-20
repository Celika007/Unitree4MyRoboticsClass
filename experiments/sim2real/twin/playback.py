"""Native passive viewer and an annotated, fully offline MuJoCo replay."""
from functools import lru_cache
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from .simulator import Simulation


def load(path):
    path = Path(path)
    report = json.loads(path.with_suffix(".json").read_text())
    if report.get("offline") is not True:
        raise ValueError("只允许回放离线孪生记录")
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as raw:
        t,q,phases = raw["t"],raw["qpos"],raw["phases"]
    if (len(t)<2 or len(t)!=len(q) or len(t)!=len(phases) or not np.isfinite(q).all()
            or not np.isfinite(t).all() or t[0]!=0 or not np.all(np.diff(t)>0)):
        raise ValueError("没有可回放的完整时间序列")
    return report,t,q,phases


def set_camera(cam):
    cam.lookat[:] = [.245,-.065,.17]
    cam.azimuth,cam.elevation,cam.distance = 106,-19,1.08


def viewer(path):
    """Replay once in MuJoCo's native viewer and close it at the end."""
    if "." in __package__:
        from ..viewer_context import native_viewer
    else:
        from viewer_context import native_viewer
    report,t,q,phases = load(path)
    with Simulation(report["fixture"],obstacles=report.get("obstacles",()),setup=report.get("setup")) as sim:
        m,d = sim.model,sim.data
        d.qpos[:] = q[0]
        mj.mj_forward(m,d)
        with native_viewer(m,d,show_left_ui=False,show_right_ui=False) as gui:
            set_camera(gui.cam)
            gui.opt.geomgroup[4] = True
            gui.opt.geomgroup[3] = False
            gui.set_texts((None,None,"SIMULATION ONLY  |  Z1","Replay  |  no robot commands"))
            gui.sync()
            start = time.monotonic()
            for stamp,pose in zip(t,q):
                if not gui.is_running():
                    return
                time.sleep(max(0,start+stamp-time.monotonic()))
                with gui.lock():
                    d.qpos[:] = pose
                    d.time = stamp
                    mj.mj_forward(m,d)
                gui.sync()
            time.sleep(.5)


def render(path):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    path = Path(path)
    report,t,q,phases = load(path)
    trace = json.loads(path.with_name(path.name+"-trace.json").read_text())
    states = [v for v in trace["sensor"] if v["instance_id"]==report["id"]]
    motion = trace["control"]
    decision = report["request"]["decision"]
    accent = "#65ebc4"
    muted = "#a2b0c5"
    background = "#101b2b"
    names = {"start":"初始注册","above":"目标正上方","clearance":"接近目标","contact":"对准抓取面",
             "closure":"合拢并核验夹持","lift":"抬升","presentation":"虚拟交接区 · 保持夹持",
             "return":"回到操作面","release":"松开","separate":"固定指撤离","withdraw":"抬起夹爪"}
    visibility = {"high":"高可见","partial":"部分可见","severe":"严重遮挡","lost":"实例丢失"}

    @lru_cache(maxsize=8)
    def font(size):
        return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",size,index=2)

    def label(x,y,s,size=20,fill="#f5f8fc",anchor="lm"):
        draw.text((x,y),s,font=font(size),fill=fill,anchor=anchor)

    cam = mj.MjvCamera()
    set_camera(cam)
    fps = round(1/report["dt"])
    writer = imageio_ffmpeg.write_frames(str(path.with_suffix(".mp4")),(1440,864),fps=fps,
                codec="libx264",quality=8,output_params=["-movflags","+faststart","-threads","3"])
    writer.send(None)
    try:
        with Simulation(report["fixture"],obstacles=report.get("obstacles",()),setup=report.get("setup")) as sim:
            m,d = sim.model,sim.data
            adr = m.jnt_qposadr[m.joint(report["id"]+"_pose").id]
            xyz = (q[:,adr:adr+3]-q[0,adr:adr+3])*1000
            axis = ("xyz".index(report["axis"]) if report["axis"]
                    else int(np.argmax(np.ptp(xyz,axis=0))))
            values = xyz[:,axis]
            times = np.array([s["stamp"] for s in states])
            controller = str(report.get("controller","mpc")).upper()
            config = report.get("controller_config") or {}
            frequency = config.get("control_hz",1/report["dt"])
            steps = config.get("horizon",report.get("horizon",0))
            if controller == "MPPI":
                loop = f"MPPI {frequency:g} Hz · {config.get('samples',64)} 采样 × {steps} 步"
            else:
                loop = f"MPC {frequency:g} Hz · {steps} 步预测"
            moving_note = "     ·     移动目标" if report.get("moving_fixture") else ""
            model_name = report.get("model")
            chosen = decision.get("controller", "auto")
            chosen = f"自动→{controller}" if chosen == "auto" else chosen.upper()
            chosen_params = decision.get("params") or {}
            if chosen_params:
                params_text = "  ".join(f"{k}={v}" for k, v in sorted(chosen_params.items()))
            else:
                params_text = f"默认配置 {steps} 步 / {frequency:g} Hz"
            for i,(stamp,pose,phase) in enumerate(zip(t,q,phases)):
                d.qpos[:] = pose
                mj.mj_forward(m,d)
                frame = Image.new("RGB",(1440,864),background)
                draw = ImageDraw.Draw(frame)
                source = (f"QWEN3-VL {model_name.upper()}" if model_name else "控制器对照")
                label(32,35,f"Z1    /    MUJOCO     +     {source}     /     显式数字孪生",21,accent)
                title = report["request"]["text"]
                label(32,82,title[:56],28 if len(title)<=36 else 21)
                label(1404,35,f"离线仿真     ·     视觉 10 Hz     /     {loop}{moving_note}",19,muted,"rm")
                label(1404,84,f"{stamp:.2f}   /   {t[-1]:.2f} s",25,anchor="rm")
                if model_name:
                    label(32,110,f"Qwen 自主解析 → {chosen}    {params_text}",16,accent)
                else:
                    label(32,110,"控制器对照 · 语义目标预置",16,muted)
                view = Image.fromarray(sim.image(camera=cam)).resize((704,528),Image.Resampling.LANCZOS)
                frame.paste(view,(32,126))
                sensor = Image.fromarray(sim.image())
                frame.paste(sensor,(768,126))
                j = np.searchsorted(times,stamp+.00001,side="right")-1
                state = states[j] if j>=0 else None
                if state and state["roi"] is not None:
                    x,y,u,v = state["roi"]
                    draw.rectangle((x+768,y+126,u+768,v+126),outline=accent,width=2)
                    draw.rectangle((x+768,y+97,x+817,y+126),fill=accent)
                    label(x+775,y+111,report["id"],18,background)
                for x,caption in [(48,"Z1 物理仿真"),(784,"模拟相机   /   实例投影")]:
                    draw.rounded_rectangle((x,143,x+236,183),radius=4,fill=background)
                    label(x+10,163,caption,19)
                status = (visibility[state["visibility"]]+"   /   "+state["source"]
                          if state else "初始注册")
                label(768,636,status,20,muted)
                bound = "末端刚性绑定" if state and state["is_grasped"] else "自由刚体"
                label(1406,636,bound,20,accent,"rm")
                name = names.get(phase,"第 "+phase.split("_")[1]+" 次往返" if phase.startswith("cycle_") else phase)
                label(32,698,name,25)
                label(32,751,f"物体抬升    {xyz[i,2]:+.1f} mm",21,muted)
                contacts = bool(i and motion[i-1]["contact"])
                label(32,796,"双指均接触" if contacts else "未确认双指接触",21,accent if contacts else muted)
                lo,hi = min(-2.,min(values)),max(2.,max(values))
                xs = 458+948*t/t[-1]
                ys = 796-65*(values-lo)/(hi-lo)
                label(458,697,f"物体沿基座 {'XYZ'[axis]} 轴的实际位移",21,muted)
                label(1406,697,f"{values[i]:+.1f} mm",22,accent,"rm")
                pts = list(zip(xs,ys))
                draw.line(pts,fill="#34465a",width=2)
                if i:
                    draw.line(pts[:i+1],fill=accent,width=4)
                draw.ellipse((xs[i]-5,ys[i]-5,xs[i]+5,ys[i]+5),fill="#ffffff")
                note = "曲线使用仿真真值评分。视觉定位只用带标记的模拟相机图像。"
                if decision["trigger"]=="victory":
                    note = ("相机序列中的手势只触发仿真，未向实机发送动作。"
                            if report.get("gesture_source")=="observed"
                            else "手势由独立静态样本触发，未跟踪真实人手。")
                label(32,837,note,18,muted)
                if i==len(t)-1:
                    frame.save(path.with_name(path.name+"-end.png"))
                payload = np.asarray(frame).tobytes()
                writer.send(payload)
            for _ in range(fps):
                writer.send(payload)
    finally:
        writer.close()
