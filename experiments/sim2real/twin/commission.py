"""Offline and live-read preflight for a folded, empty Z1 gripper. No command sender."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

if "." in __package__:
    from ..chat_control import PathCheck
    from ..link import FEEDBACK_TOLERANCE, RATE, validate_target
    from ..scene import build, NAMES
else:
    from chat_control import PathCheck
    from link import FEEDBACK_TOLERANCE, RATE, validate_target
    from scene import build, NAMES

from .evaluate import save
from .status import CONFIG, receive, start_flat, stationary
from .rig import LAYOUT, read


def model():
    arm = build(lab_layout=LAYOUT,hardware_guard=True)
    order = [arm.joint(i).name for i in range(arm.njnt)]
    if (order!=NAMES or arm.nq!=7 or arm.nu!=7 or
            not np.array_equal(arm.actuator_trnid[:,0],np.arange(7))):
        raise ValueError("关节与执行器顺序不符")
    return arm


def checked_pose(arm, q):
    q = np.asarray(q,dtype=float)
    limits = arm.actuator_ctrlrange
    if (q.shape!=(7,) or not np.isfinite(q).all() or
            np.any(q<limits[:,0]-FEEDBACK_TOLERANCE) or np.any(q>limits[:,1]+FEEDBACK_TOLERANCE)):
        raise ValueError("编码器不在允许的起始范围")
    return q.copy()


def startup_report(arm, q):
    """Compare two hypothetical six-axis targets. Neither is a command or a calibration."""
    q = checked_pose(arm,q)
    path = PathCheck(arm)
    def depths(pose):
        return {path.pair_name(k):v*1000 for k,v in path.contacts(pose).items()}

    contacts = depths(q)
    if not np.array_equal(path.data.qpos,q):
        raise ValueError("MuJoCo 未同步全部七个编码器")
    report = dict(measured_deg=np.rad2deg(q).tolist(),tcp_m=path.data.site("tcp").xpos.tolist(),
                  initial_qpos_exact=True,baseline_mm=contacts,hardware_commands=0,
                  arm_version=None,control_valid=False,targets={})
    for name,values in (("startFlat",start_flat()),("zero",np.zeros(6))):
        target = np.r_[values,q[6]]
        try:
            details,error = path.check(q,target),None
        except ValueError as exc:
            details,error = None,str(exc)
        report["targets"][name] = dict(target_deg=np.rad2deg(target).tolist(),
            delta_deg=np.rad2deg(target-q).tolist(),endpoint_mm=depths(target),
            path=details,blocked_reason=error,gripper="hold_measured")
    return report


def startup_text(report):
    values = "  ".join(f"J{i+1} {v:+.2f}°" for i,v in enumerate(report["measured_deg"]))
    results = "  ".join(name+(" 路径受阻" if target["blocked_reason"] else " 完成模型筛查")
                        for name,target in report["targets"].items())
    return f"七轴同步  {values}\n{results}  只读预检，夹爪按实测值保持，未回位。"


def preflight(arm, q):
    """Plan only +5 degrees of opening, with all other signed encoders unchanged."""
    q = checked_pose(arm,q)
    limits = arm.actuator_ctrlrange
    end = q.copy()
    end[6] -= np.deg2rad(5.)
    validate_target(end,q,limits)
    path = PathCheck(arm)
    check = path.check(q,end)
    start = path.contacts(q)
    if not np.array_equal(path.data.qpos,q):
        raise ValueError("初始姿态未一一对应")
    tcp = path.data.site("tcp").xpos.copy()
    # The closed folded arm's two convex-hull contacts are reported explicitly.
    # Do not hide a contact at the hand, a table or any newly intersecting pair.
    pairs = {}
    for pair,depth in start.items():
        name = path.pair_name(pair)
        bodies = {arm.body(int(arm.geom_bodyid[i])).name for i in pair}
        if bodies not in ({"link00","link01"},{"link02","link04"}):
            raise ValueError("非折叠基线接触 "+name)
        pairs[name] = depth*1000
    # Recheck all 4 ms reference increments, with the physical desk guard present.
    n = int(round(np.max(np.abs(end-q))/RATE/.004))
    for pose in np.linspace(q,end,n+1):
        contacts = path.contacts(pose)
        if not np.array_equal(pose[:6],q[:6]) or any(
                k not in start or v>start[k]+1.e-7 for k,v in contacts.items()):
            raise ValueError("发现额外或加深的模型接触")
    report = dict(preflight="joint_only",initial_deg=np.rad2deg(q),target_deg=np.rad2deg(end),
                  signed_change_deg=np.rad2deg(end-q),nominal_limits_deg=np.rad2deg(limits),
                  near_boundary=[name for i,name in enumerate(NAMES) if not limits[i,0]<=q[i]<=limits[i,1]],
                  path=check,dense_samples=n+1,baseline_depths_mm=pairs,tcp_m=tcp,
                  firmware_collision_config=ET.parse(CONFIG).findtext("collision/open"),
                  tcp_after_m=path.data.site("tcp").xpos.copy(),initial_qpos_exact=True,
                  rate_deg_s=float(np.rad2deg(RATE)),vision_used_for_control=False,
                  mechanical_clearance_verified=False,hardware_commands=0)
    return end,report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,help="已有录像目录。不指定时只接收 8072 的本机状态")
    p.add_argument("--out",type=Path)
    args = p.parse_args(argv)
    if args.out and args.out.exists():
        p.error("输出文件已存在，请另选路径")
    arm = model()
    rows = receive() if not args.input else read(args.input/"frames.json")["rows"]
    if any(r.get("q") is None or not r.get("arrival_ns") for r in rows):
        p.error("记录缺少有效编码器配对")
    try:
        q = stationary(rows,camera_replay=args.input is not None)
        _,result = preflight(arm,q)
        result.update(source=str(args.input or "receive_only"),samples=len(rows),
                      first_deg=np.rad2deg(rows[0]["q"]),arrival_ns=rows[-1]["arrival_ns"])
    except ValueError as exc:
        p.error(str(exc))
    if args.out:
        save(args.out,result)
    print("只读预检，无下发。起始关节角 (°)",np.round(result["initial_deg"],4))
    print("J7 预估目标 (°)",round(result["target_deg"][6],4),"路径采样",result["dense_samples"])
    print("标称边界外",result["near_boundary"],"凸包基线 (mm)",result["baseline_depths_mm"],
          "配置文件碰撞检测",result["firmware_collision_config"])


if __name__=="__main__":
    main()
