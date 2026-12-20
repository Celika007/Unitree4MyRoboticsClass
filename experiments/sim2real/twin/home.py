"""Receive or replay Z1 encoders and audit return postures. Never sends commands."""
import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .commission import (CONFIG, RATE, PathCheck, model, read, receive, save, start_flat,
                         startup_report, startup_text, stationary)
from .rig import LAYOUT
if "." in __package__:
    from ..scene import DESCRIPTION
else:
    from scene import DESCRIPTION


CONTROLLER = CONFIG.parents[1]
SOURCE = Path(__file__).with_name("offline_home.cpp")
LOGS = LAYOUT.parent/"logs/explicit/home"
VARIANTS = (36,37,38)
PAIRS = ("link04","link05","link06","gripperStator","gripperMover")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, cwd, stdin=None):
    proc = subprocess.run(args,cwd=cwd,input=stdin,capture_output=True,text=True,timeout=60)
    if proc.returncode:
        raise ValueError(f"{Path(args[0]).name} 退出码 {proc.returncode}。{proc.stderr[-600:]}")
    return proc.stdout


def controller_paths(q):
    """Compile the vendor FSM against memory I/O. Require a dedicated network namespace."""
    library = CONTROLLER/"lib"/f"libZ1_{platform.machine()}.so"
    if not library.is_file():
        raise ValueError(f"未找到平台控制库 {library}")
    with TemporaryDirectory(prefix="z1-home-") as directory:
        root = Path(directory)
        config,build = root/"config",root/"build"
        config.mkdir()
        build.mkdir()
        for name in ("config.xml","savedArmStates.csv"):
            shutil.copyfile(CONFIG.with_name(name),config/name)
        run(["g++","-std=c++14","-O1","-pthread","-DBOOST_BIND_GLOBAL_PLACEHOLDERS",
             "-I/usr/include/eigen3","-I"+str(CONTROLLER/"include"),str(SOURCE),
             "-Wl,-rpath,"+str(library.parent),str(library),"-o","offline"],build)
        metadata = dict(library=library.name,library_sha256=digest(library),
                        cpp_sha256=digest(SOURCE),config_sha256=digest(config/"config.xml"),
                        states_sha256=digest(config/"savedArmStates.csv"),
                        network="isolated",feedback="ideal_previous_reference",dt_s=.004)
        paths = {}
        for variant in VARIANTS:
            text = run(["unshare","--user","--map-root-user","--net","--","./offline"],build,
                       " ".join(map(str,[*q,variant]))+"\n")
            data = np.array([[float(v) for v in line.split()[1:]]
                             for line in text.splitlines() if line.startswith("ref ")])
            if (data.ndim!=2 or data.shape[1]!=9 or len(data)<2 or not np.isfinite(data).all()
                    or np.any(np.diff(data[:,0])<=0) or np.any(data[:-1,1]!=14) or data[-1,1]!=2):
                raise ValueError(f"离线状态机 {variant} 的时序或状态不一致")
            paths[str(variant)] = data
    return metadata,paths


def start_flat_sensitivity(mesh, q):
    """One-axis perturbations, bounded by URDF limits. No model of hardware error."""
    flat = np.r_[start_flat(),q[6]]
    rows = []
    for index,offsets in ((2,(-.35,0.,.1,.2,.25,.28)),(3,(-.35,0.,.1,.25,.5,1.))):
        for delta in offsets:
            pose = flat.copy()
            pose[index] += np.deg2rad(delta)
            lo,hi = mesh.data.model.actuator_ctrlrange[index]
            if lo<=pose[index]<=hi:
                gaps = mesh.gaps(pose)
                rows.append(dict(joint=f"J{index+1}",offset_deg=delta,
                                 value_deg=float(np.rad2deg(pose[index])),
                                 min_gap_mm=float(min(gaps)),closest=PAIRS[int(np.argmin(gaps))]))
    return rows


class FoldMeshes:
    """Independent triangle checks for the long boom and nonadjacent distal links."""
    def __init__(self, arm):
        import fcl
        self.fcl = fcl
        self.data = mj.MjData(arm)
        self.meshes = {}
        self.hashes = {}
        dtype = [("n","<f4",3),("v","<f4",(3,3)),("attr","<u2")]
        for name in ("link02",*PAIRS):
            path = DESCRIPTION/"meshes/collision"/("z1_"+name[0].upper()+name[1:]+".STL")
            self.hashes[name] = digest(path)
            faces = np.fromfile(path,dtype=dtype,offset=84)["v"]
            count = int.from_bytes(path.read_bytes()[80:84],"little")
            if not count or len(faces)!=count or not np.isfinite(faces).all():
                raise ValueError(f"无效的 STL 数据 {name}")
            mesh = fcl.BVHModel()
            mesh.beginModel(count,3*count)
            mesh.addSubModel(faces.reshape(-1,3).astype(float),
                             np.arange(3*count,dtype="i").reshape(-1,3))
            mesh.endModel()
            self.meshes[name] = fcl.CollisionObject(mesh)

    def gaps(self, pose):
        d = self.data
        d.qpos[:] = pose
        mj.mj_forward(d.model,d)
        for name,obj in self.meshes.items():
            body = d.body(name)
            obj.setTransform(self.fcl.Transform(body.xmat.reshape(3,3),body.xpos))
        base = self.meshes["link02"]
        gaps = []
        for name in PAIRS:
            other = self.meshes[name]
            if self.fcl.collide(base,other):
                gaps.append(0.)
            else:
                gap = self.fcl.distance(base,other)*1000
                if not np.isfinite(gap) or gap<0:
                    raise ValueError("网格间距求解失败")
                gaps.append(gap)
        return np.asarray(gaps)

    def inspect(self, path):
        values = np.asarray([self.gaps(pose) for pose in path])
        hits = np.flatnonzero(np.min(values,axis=1)<=0)
        return dict(samples=len(path),intersecting_samples=len(hits),
                    first_hit_index=int(hits[0]) if len(hits) else None,
                    min_gap_mm=dict(zip(PAIRS,values.min(axis=0).tolist())),
                    endpoint_gap_mm=dict(zip(PAIRS,values[-1].tolist())))


def analyze(arm, poses, seconds, meshes, initial):
    """Compare contact screens without waiving either or asserting hardware clearance."""
    path = PathCheck(arm)
    baseline = path.contacts(initial)
    # A measured J7 above nominal zero can be clamped by the FSM on its
    # very first tick. Preserve the discontinuity. Its duration is unknown.
    jump = poses[0]-initial
    first = None
    peaks = {}
    for i,pose in enumerate(poses):
        for pair,depth in path.contacts(pose).items():
            name = path.pair_name(pair)
            peaks[name] = max(peaks.get(name,0.),depth*1000.)
            if first is None and depth>baseline.get(pair,0.)+.002:
                first = dict(index=i,pair=name,depth_mm=depth*1000.)
    speed = np.abs(np.diff(poses,axis=0))/np.diff(seconds)[:,None]
    return dict(fcl=meshes.inspect(poses),mujoco_peak_depth_mm=peaks,
                first_reference_jump_deg=np.rad2deg(jump),
                first_reference_mismatch=bool(np.max(np.abs(jump))>1e-6),
                first_mujoco_block=first,duration_s=float(seconds[-1]-seconds[0]),
                interval_max_ms=float(np.max(np.diff(seconds))*1000.),
                peak_reference_deg_s=np.rad2deg(speed.max(axis=0)),
                mean_travel_deg_s=np.rad2deg(np.abs(np.diff(poses,axis=0)).sum(axis=0)/
                                             (seconds[-1]-seconds[0])),
                exceeds_project_rate=bool(np.any(speed>RATE+1e-8)),
                endpoint_deg=np.rad2deg(poses[-1]),gripper_change_deg=float(
                    np.rad2deg(poses[-1,6]-initial[6])))


def verify_paths(arm, q, out):
    metadata,paths = controller_paths(q)
    mesh = FoldMeshes(arm)
    checks = dict(backend=metadata,mesh_sha256=mesh.hashes,
                  fcl_version=mesh.fcl.__version__,mujoco_version=mj.__version__,
                  watched_body="link02",initial_gap_mm=dict(zip(PAIRS,mesh.gaps(q).tolist())),
                  project_speed_deg_s=float(np.rad2deg(RATE)),tests={},
                  start_flat_perturbations=start_flat_sensitivity(mesh,q))
    # Reproduce the per-axis rate limiter. Neither direct path is sent.
    for name,values in (("zero",np.zeros(6)),("startFlat",start_flat())):
        change = np.r_[values, q[6]]-q
        count = max(1,int(np.ceil(np.max(np.abs(change))/(RATE*.004))))
        t = .004*np.arange(count+1)
        travel = RATE*t[:,None]
        poses = q+np.clip(change,-travel,travel)
        checks["tests"][name] = analyze(arm,poses,t,mesh,q)
    for variant,rows in paths.items():
        data = analyze(arm,rows[:,2:],rows[:,0],mesh,q)
        data["ends_at_startFlat"] = bool(np.allclose(rows[-1,2:8],start_flat(),atol=1e-6,rtol=0))
        data["next_state"] = int(rows[-1,1])
        checks["tests"]["vendor_"+variant] = data
    np.savez_compressed(out/"reference.npz",**paths)
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--listen",action="store_true",help="只收本机 8072 上的被动反馈，结束后释放端口")
    src.add_argument("--input",type=Path,help="离线读取 frames.json 目录或七轴反馈 JSON")
    parser.add_argument("--verify",action="store_true",help="离线运行宇树回位状态机和 STL 网格检查")
    parser.add_argument("--out",type=Path,help="新建报告目录，已有目录不覆盖")
    args = parser.parse_args(argv)
    out = args.out or LOGS/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    try:
        if out.exists():
            raise ValueError("报告目录已存在，请另选目录")
        arm = model()
        if args.listen:
            rows = receive()
            sampled = False
        else:
            data = read(args.input/"frames.json" if args.input.is_dir() else args.input)
            sampled = isinstance(data,dict) and "rows" in data
            rows = data["rows"] if sampled else data
        q = stationary(rows,camera_replay=sampled)
        report = startup_report(arm,q)
        report.update(samples=len(rows),camera_sampled_replay=sampled,source=str(args.input or "listen"),
                      config_collision=ET.parse(CONFIG).findtext("collision/open"),
                      first_arrival_ns=rows[0]["arrival_ns"],last_arrival_ns=rows[-1]["arrival_ns"])
        out.mkdir(parents=True)
        if args.listen:
            save(out/"feedback.json",rows)
        save(out/"startup.json",report)
        print(startup_text(report))
        print("报告目录",out)
        if args.verify:
            checks = verify_paths(arm,q,out)
            checks.update(control_valid=False,hardware_commands=0,arm_version=None)
            save(out/"paths.json",checks)
            for key,values in checks["tests"].items():
                gap = min(values["fcl"]["min_gap_mm"].values())
                print(key,"臂杆所查网格最小间距 %.3f mm"%gap,
                      "J7 变化 %+.3f°"%values["gripper_change_deg"],
                      "超出项目限速" if values["exceeds_project_rate"] else "项目限速内",
                      "首个参考与编码器不一致" if values["first_reference_mismatch"] else "")
    except (OSError,ValueError,ImportError,subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
