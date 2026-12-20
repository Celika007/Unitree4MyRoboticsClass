"""Replay a completed home audit in native MuJoCo. No serial or robot access."""
from argparse import ArgumentParser
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from .commission import model, read


def load(directory, variant):
    initial = read(directory/"startup.json")
    paths = read(directory/"paths.json")
    if (initial.get("control_valid") is not False or paths.get("control_valid") is not False
            or paths["backend"]["network"]!="isolated"):
        raise ValueError("只接受离线回位检查的记录")
    with np.load(directory/"reference.npz",allow_pickle=False) as data:
        trace = data[str(variant)]
    if (trace.ndim!=2 or trace.shape[1]!=9 or len(trace)<2 or not np.isfinite(trace).all()
            or not np.all(np.diff(trace[:,0])>0) or not 0<=trace[0,0]<trace[-1,0]<12):
        raise ValueError("轨迹格式或时序无效")
    q = np.deg2rad(initial["measured_deg"])
    zero = np.deg2rad(initial["targets"]["zero"]["target_deg"])
    check = paths["tests"]["vendor_"+str(variant)]
    if (q.shape!=(7,) or zero.shape!=(7,) or not np.isfinite([q,zero]).all()
            or not np.allclose(np.rad2deg(trace[-1,2:]),check["endpoint_deg"])
            or not np.allclose(np.rad2deg(trace[0,2:]-q),check["first_reference_jump_deg"])):
        raise ValueError("起止关节与离线报告不符")
    return q,zero,trace,paths


def camera(cam):
    cam.lookat[:] = [-.08,0,.13]
    cam.azimuth,cam.elevation,cam.distance = 90,-7,.49


def viewer(arm, q, trace, variant):
    if "." in __package__:
        from ..viewer_context import native_viewer
    else:
        from viewer_context import native_viewer
    data = mj.MjData(arm)
    data.qpos[:] = q
    mj.mj_forward(arm,data)
    with native_viewer(arm,data,show_left_ui=False,show_right_ui=False) as gui:
        camera(gui.cam)
        gui.opt.geomgroup[3:] = 0
        gui.set_texts((None,None,"OFFLINE   |   measured start","No actuator access"))
        gui.sync()
        time.sleep(.9)
        start = time.monotonic()
        for row in trace:
            if not gui.is_running():
                return
            time.sleep(max(0.,start+6.*row[0]-time.monotonic()))
            with gui.lock():
                data.qpos[:] = row[2:]
                data.time = row[0]
                mj.mj_forward(arm,data)
            gui.set_texts((None,None,f"OFFLINE   |   armType {variant}   |   6x slower",
                           f"J4 {np.rad2deg(row[5]):+.2f}   J7 {np.rad2deg(row[8]):+.2f} deg"))
            gui.sync()
        time.sleep(1.)


def plot(destination, arm, q, zero, trace, paths, variant):
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    ink,teal,orange,red = "#152637","#007268","#aa5400","#ad3036"
    fig = Figure(figsize=(14,7.35),facecolor="#ffffff")
    def label(x,y,text,size=13,color=ink):
        fig.text(x,y,text,fontproperties=font,fontsize=size,color=color,va="center")
    label(.035,.937,"Z1   /   实测起点与两种回位目标",23)
    label(.65,.933,f"离线仿真    ·    armType {variant} 示例    ·    设备版本未知",12,teal)
    data = mj.MjData(arm)
    cam,opt = mj.MjvCamera(),mj.MjvOption()
    camera(cam)
    opt.geomgroup[3:] = 0
    audit = paths["tests"]
    measured = min(paths["initial_gap_mm"].values())
    gap = min(audit["vendor_"+str(variant)]["fcl"]["min_gap_mm"].values())
    hit = audit["zero"]["fcl"]
    views = [(q,"①   被动反馈",f"所查网格最小间距 {measured:.2f} mm",ink),
             (trace[-1,2:],"②   厂商回位终点",f"路径最小间距 {gap:.2f} mm",orange),
             (zero,"③   六轴全零，保持夹爪",f"网格相交 {hit['intersecting_samples']} / {hit['samples']} 帧",red)]
    with mj.Renderer(arm,height=288,width=540) as renderer:
        for i,(pose,title,metric,color) in enumerate(views):
            x = .035+.318*i
            data.qpos[:] = pose
            mj.mj_forward(arm,data)
            renderer.update_scene(data,camera=cam,scene_option=opt)
            panel = fig.add_axes([x,.519,.295,.30])
            panel.imshow(renderer.render())
            panel.set_axis_off()
            label(x,.861,title,15,color)
            label(x,.482,metric,14,color)
            label(x,.438,"   ".join(f"J{k+1} {np.rad2deg(pose[k]):+.2f}°" for k in [2,3,6]),11)
    ax = fig.add_axes([.064,.118,.525,.22])
    for k,c in [(2,teal),(3,"#245892"),(6,orange)]:
        ax.plot(trace[:,0]*1e3,np.rad2deg(trace[:,2+k]),lw=2.5,color=c,label=f"J{k+1}")
        ax.scatter([0],[np.rad2deg(q[k])],color=c,s=25)
    ax.legend(frameon=False,ncol=3,loc="lower right")
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.2)
    ax.set_ylabel("deg")
    ax.set_xlabel("ms",labelpad=-1)
    label(.035,.376,"厂商参考曲线    /    圆点为实测起点",14)
    label(.637,.376,"读图说明",14)
    label(.637,.307,"曲线来自隔离运行的宇树状态机，使用理想反馈。",12)
    label(.637,.244,"间距只检查 link02 与腕部、夹爪的五对网格。",12)
    label(.637,.181,"两条回位路径均触发 MuJoCo 凸包预检。",12,red)
    label(.637,.118,"本图不代表实物间距或真机执行结果。",12)
    fig.savefig(destination,dpi=145)


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--variant",type=int,choices=(36,37,38),default=38)
    p.add_argument("--render",type=Path,help="输出离线对照图，省略时使用原生 Viewer")
    args = p.parse_args(argv)
    q,zero,trace,paths = load(args.input,args.variant)
    arm = model()
    if args.render:
        if args.render.suffix.lower()!=".png" or args.render.exists():
            p.error("请指定新的 PNG 输出路径")
        plot(args.render,arm,q,zero,trace,paths,args.variant)
    else:
        viewer(arm,q,trace,args.variant)


if __name__=="__main__":
    main()
