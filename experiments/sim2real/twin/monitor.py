"""Native MuJoCo with OpenMV overlay. Only the receiver in passive.py opens devices."""
import argparse
from contextlib import ExitStack, nullcontext
from itertools import islice
import json
from pathlib import Path
import sys
from time import monotonic, sleep

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

if "." in __package__:
    from ..scene import build
    from ..viewer_context import native_viewer
    from ..parcel_scene import show_parcel
else:
    from scene import build
    from viewer_context import native_viewer
    from parcel_scene import show_parcel

from .passive import latest, logged, stream
from .rig import move_mat, set_projection
from .tabletop import Tabletop


def recording(directory):
    """Replay only local frame names from the recording. No device fallback."""
    root = Path(directory)
    rows = json.loads((root/"frames.json").read_text())["rows"]
    stamp = -np.inf
    for row in rows:
        if not np.isfinite(row["t"]) or row["t"] <= stamp:
            raise ValueError("录像时间戳不连续")
        stamp = row["t"]
        name = Path(row["file"])
        if name.name!=str(name) or name.suffix!=".png":
            raise ValueError("录像帧文件名异常")
        bgr = cv2.imread(str(root/name))
        if bgr is None or bgr.shape!=(480,640,3):
            raise ValueError(f"需要 640×480 的记录帧 {name}")
        yield bgr[:,:,::-1].copy(),row


class Mirror:
    def __init__(self, layout):
        self.model = build(lab_layout=layout)
        self.data = mj.MjData(self.model)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = (0,1,1)
        for name in ("yellow_cube","parcel_box"):
            self.model.geom(name).group[0] = 5
        self.opt.sitegroup[:] = 0
        for i in range(4):
            self.model.geom(f"camera_frustum_{i}").rgba[3] = 0.
        self.last = None
        m = self.model
        self.mat_ids = [i for i in range(m.ngeom) if m.geom_bodyid[i]==0 and m.geom_group[i]==4
                        and m.geom(i).name in ("operation_table_sketch","board_case","")]
        self.mat_default = m.geom_pos[self.mat_ids].copy(),m.geom_rgba[self.mat_ids,3].copy()
        self.arm_ids = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(
            ("link0","gripper"))]
        self.default_alpha = m.geom_rgba[self.arm_ids,3].copy()

    def set_table(self, table):
        m = self.model
        if table.alignment is not None:
            set_projection(m,table.camera)
        if table.mat is None:
            m.geom_rgba[self.mat_ids,3] = 0.
        else:
            m.geom_pos[self.mat_ids],m.geom_rgba[self.mat_ids,3] = self.mat_default
            move_mat(m,table.mat)

    def update(self, row, scene=None):
        """Display all seven measured values without overwriting limits or sending commands."""
        m,d = self.model,self.data
        m.geom_rgba[self.arm_ids,3] = self.default_alpha if row["q"] is not None else 0.
        if row["q"] is not None:
            q = np.asarray(row["q"],float)
            if q.shape!=(7,) or not np.isfinite(q).all():
                raise ValueError("无效的七轴反馈")
            d.qpos[:] = q
            self.last = q.copy()
        show_parcel(m,d,scene)
        mj.mj_forward(m,d)
        if row["q"] is None or row.get("posture") is None:
            return None
        # The SDK reports xyz at the hinge, orientation before the finger rotates.
        pose = np.asarray(row["posture"])
        if pose.shape != (6,) or not np.isfinite(pose).all():
            return None
        orientation = Rotation.from_matrix(d.body("gripperStator").xmat.reshape(3,3))
        err = (orientation.inv()*Rotation.from_euler("xyz",pose[:3])).magnitude()
        return dict(hinge_mm=float(np.linalg.norm(d.body("gripperMover").xpos-pose[3:])*1000),
                    orientation_deg=float(np.rad2deg(err)))

    def render(self, camera="openmv_fit"):
        with mj.Renderer(self.model,height=480,width=640) as renderer:
            renderer.update_scene(self.data,camera=camera,scene_option=self.opt)
            return renderer.render().copy()


def overlay(view, image, scale, *, fixed=False):
    """Display the USB stream in the native renderer. No second serial reader."""
    if not scale:
        view.clear_images()
        return
    vp = view.viewport
    width = min(640,int(min(vp.width*scale,vp.height*1.1)))//4*4
    if width<16:
        return
    height = width*3//4
    bottom = max(4,vp.height-height-46) if fixed else 4
    viewport = mj.MjrRect(vp.left+4,vp.bottom+bottom,width,height)
    view.set_images((viewport,cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)))


def annotated(rgb,scene):
    """Keep captured pixels unmodified. Grey predictions have no measurement."""
    out = rgb.copy()
    for line in scene["edges"].values():
        a,b = np.rint(line).astype(int)
        cv2.line(out,a,b,(60,222,222),1,cv2.LINE_AA)
    for obj in scene["objects"]:
        key = obj["id"]
        x,y,u,v = np.rint(obj["bbox_xyxy"]).astype(int)
        color = (80,245,130) if obj["measured"] else (205,205,205)
        cv2.rectangle(out,(x,y),(u,v),color,1,cv2.LINE_AA)
        label = key+"."+str(obj["generation"])+(" est" if obj["measured"] else " hold")
        cv2.putText(out,label,(x,max(14,y-6)),0,.47,color,1,cv2.LINE_AA)
        det = scene["observations"].get(key,{})
        if obj["measured"] and "uv" in det:
            for pt in det["uv"][det["visible"]]:
                cv2.circle(out,np.rint(pt).astype(int),2,(255,99,82),-1,cv2.LINE_AA)
    warning = "Estimated | control OFF" if scene["fixed_reference"] else "CHECK CAMERA | no scene"
    if scene.get("alignment"):
        holes = scene["alignment"]["holes_uv"] if scene["alignment"].get("accepted") else []
        for uv in holes:
            cv2.circle(out,np.rint(uv).astype(int),3,(246,206,58),1,cv2.LINE_AA)
        if scene["fixed_reference"]:
            warning = f"PnP {len(holes)} holes | control OFF"
    cv2.rectangle(out,(0,0),(290,28),(15,19,23),-1)
    cv2.putText(out,warning,(8,20),0,.54,(255,210,95),1,cv2.LINE_AA)
    return out


def run(args):
    cv2.setNumThreads(1)
    mirror = Mirror(args.layout)
    table = None if args.raw else Tabletop(mirror.model,args.layout,intrinsics=args.intrinsics,
                                           align_fixture=args.align_fixture,grid_only=bool(args.align_fixture))
    if table:
        set_projection(mirror.model,table.camera)
    else:
        mirror.model.geom_rgba[mirror.mat_ids,3] = 0.
    view = None
    start = None
    menu = dict(done=False,picture=1,fixed=args.camera_view)
    def key(k):
        if k in (ord("q"),ord("Q")):
            menu["done"] = True
        if k in (ord("i"),ord("I")):
            menu["picture"] = (menu["picture"]+1)%3
        if k in (ord("c"),ord("C")):
            menu["fixed"] = not menu["fixed"]
    n = paired = 0
    with ExitStack() as resources:
        if not args.headless:
            # Warm up the viewer before reading USB. Until the first pair arrives,
            # neither the unmeasured arm nor the old drawing of the mat is visible.
            mirror.model.geom_rgba[mirror.mat_ids,3] = 0.
            mirror.update(dict(q=None))
            view = resources.enter_context(native_viewer(mirror.model,mirror.data,key_callback=key,
                                           show_left_ui=False,show_right_ui=False))
            with view.lock():
                view.cam.lookat[:] = [.165,-.08,.04]
                view.cam.distance = 1.66
                view.cam.azimuth,view.cam.elevation = -48,-30
                view.opt.geomgroup[:] = mirror.opt.geomgroup
                view.opt.sitegroup[:] = mirror.opt.sitegroup
            view.set_texts((None,None,"Waiting for camera and encoders","Q quit"))
            view.sync()
        chat = None
        preview = None
        if args.chat:
            from .dialogue import Dialogue
            chat = resources.enter_context(Dialogue(args.model))
        if args.preview:
            from .preview import Preview
            preview = Preview(viewer=not args.headless,source=str(args.input or "openmv"))
            resources.callback(preview.close)
            print("预演已开启。独立 MuJoCo 只使用当前布局，不会向实机发送动作。",flush=True)
        if args.input:
            frames = recording(args.input)
            if args.frames:
                frames = islice(frames,args.frames)
        else:
            frames,meta = resources.enter_context(stream(port=args.port,restart=args.restart_camera,
                                                          camera_only=args.camera_only,reuse_only=args.reuse_camera))
            # A finite recording counts camera samples, even if a slow render
            # skips some of them. Live use without recording counts displays.
            if args.record:
                frames = logged(islice(frames,args.frames),meta,args.record)
            frames = resources.enter_context(latest(frames,meta))
            if args.frames and not args.record:
                frames = islice(frames,args.frames)
        paused = False
        for rgb,row in frames:
            n += 1
            ok = row["q"] is not None
            paired += int(ok)
            if args.input and not args.headless:
                if start is None:
                    start = monotonic()-row["t"]
                sleep(max(0.,min(.5,start+row["t"]-monotonic())))
            scene = table.update(rgb,row["t"]) if table else None
            if chat:
                last_image = rgb
                chat.tick(rgb,scene)
                if chat.closed:
                    break
                if preview is not None:
                    preview.step(chat,rgb,row,scene,table)
            if scene is not None:
                rgb = annotated(rgb,scene)
            if ok and paired==1:
                from .commission import startup_report, startup_text
                try:
                    print(startup_text(startup_report(mirror.model,row["q"])),flush=True)
                except (OSError,ValueError) as exc:
                    print("只读镜像。首帧无法用于回位筛查",exc,flush=True)
            if view is not None and (not view.is_running() or menu["done"]):
                break
            with (view.lock() if view is not None else nullcontext()):
                if table:
                    mirror.set_table(table)
                error = mirror.update(row,scene)
                if ok and paired==1 and error is not None:
                    print("与同包姿态的差值",error,flush=True)
                if view is None:
                    continue
                # Hide the arm on a missing pairing. Do not substitute previous measurements.
                view.opt.geomgroup[0] = view.opt.geomgroup[2] = int(ok)
                view.cam.type = (mj.mjtCamera.mjCAMERA_FIXED if menu["fixed"]
                                 else mj.mjtCamera.mjCAMERA_FREE)
                view.cam.fixedcamid = mirror.model.camera("openmv_fit").id if menu["fixed"] else -1
            status = (f"J7 {np.rad2deg(row['q'][6]):+.2f} deg  |  dt {row['age_ms']:+.1f} ms"
                      if ok else "NO MATCHED ENCODERS")
            title = "REPLAY" if args.input else "READ ONLY"
            view.set_texts((None,None,f"{title}   {status}",f"I image  C camera  Q quit  #{n}"))
            overlay(view,rgb,(0.,.32,.56)[menu["picture"]],fixed=menu["fixed"])
            view.sync()
        else:
            # Recorded clips may be shorter than model startup or a virtual trial.
            # Keep a labelled still for interactive inspection. Never feed the
            # still back to the tracker, count it as a new frame or fake a gesture.
            paused = bool(n and args.input and chat and not args.frames and sys.stdin.isatty())
        if paused:
            print("录像已结束，可继续对最后一帧提问。静帧不能触发手势，输入 exit 退出。",flush=True)
        while paused and not menu["done"] and (view is None or view.is_running()):
            chat.tick(last_image,scene)
            if chat.closed:
                break
            if preview is not None:
                preview.step(chat,last_image,row,scene,table,still=True)
            if view is not None:
                with view.lock():
                    view.cam.type = (mj.mjtCamera.mjCAMERA_FIXED if menu["fixed"]
                                     else mj.mjtCamera.mjCAMERA_FREE)
                    view.cam.fixedcamid = mirror.model.camera("openmv_fit").id if menu["fixed"] else -1
                view.set_texts((None,None,"REPLAY PAUSED  |  last recorded frame","Q quit"))
                overlay(view,rgb,(0.,.32,.56)[menu["picture"]],fixed=menu["fixed"])
                view.sync()
            sleep(.05)
    if args.record:
        print(f"已保存 {meta.get('frames',0)} 张原图，配对 {meta.get('paired',0)} 张，"
              f"显示队列替换 {meta['superseded']} 张")
    print(f"前台处理 {n} 张图像，匹配 {paired} 帧反馈，未发送机械臂指令")
    return n,paired


def main(argv=None):
    p = argparse.ArgumentParser(description="只读 OpenMV + Z1 原生 MuJoCo 观察器。I 调画面，C 切换机位，Q 退出。")
    p.add_argument("--layout",type=Path,default=Path(__file__).resolve().parents[1]/"lab_layout.json")
    p.add_argument("--input",type=Path,help="回放已录制的目录，不访问设备")
    p.add_argument("--headless",action="store_true")
    p.add_argument("--camera-view",action="store_true",help="直接查看相机估计视角")
    p.add_argument("--chat",action="store_true",help="并行加载本地 Qwen，在终端对话或检查意图，不执行")
    p.add_argument("--preview",action="store_true",help="开启对话，并在独立的 MuJoCo 中预演已确认目标")
    p.add_argument("--model",choices=("2b","4b"),default="4b")
    p.add_argument("--intrinsics",type=Path,help="旋转 180° 后对应的 VGA 标定文件，含 size/K/D")
    p.add_argument("--raw",action="store_true",help="只看原图和反馈，跳过桌面检测")
    p.add_argument("--frames",type=int,default=0,help="0 表示持续观察")
    p.add_argument("--port",default="/dev/ttyACM0")
    p.add_argument("--restart-camera",action="store_true",help="替换当前 RAM 脚本为 VGA 采集")
    p.add_argument("--reuse-camera",action="store_true",help="只读取现有 VGA 流，无图像则退出")
    p.add_argument("--align-fixture",action=argparse.BooleanOptionalAction,default=None,
                   help="用底座与固定孔阵更新相机位姿。现场观察默认启用")
    p.add_argument("--camera-only",action="store_true",help="不打开 Z1 反馈端口")
    p.add_argument("--record",type=Path,help="保存有限帧到一个新目录")
    args = p.parse_args(argv)
    if args.align_fixture is None:
        args.align_fixture = not args.raw and not args.input
    args.chat = args.chat or args.preview
    if args.chat and args.raw:
        p.error("只读对话需要开启场景跟踪")
    if args.frames<0 or (args.record and not args.frames):
        p.error("采集录像需要指定正数 --frames")
    if args.input and (args.record or args.camera_only or args.restart_camera or args.reuse_camera):
        p.error("回放和现场采集不能同时进行")
    if args.raw and args.align_fixture:
        p.error("原始画面模式不做背景校核")
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        if exc.errno==98:
            raise SystemExit("8072 已被占用。先关闭其他读取 Z1 的窗口，或用 --camera-only。") from exc
        raise SystemExit(f"无法开始观察。请确认 OpenMV 串口可用并断开 IDE。{exc}") from exc
    except (ValueError,TimeoutError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__=="__main__":
    main()
