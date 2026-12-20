"""Read the physical Z1 controller's SDK stream without starting a simulator or moving."""
import argparse
import csv
import errno
from itertools import islice
import json
from pathlib import Path
import time

import numpy as np

from .passive import Feedback


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT/"开发工具/z1_controller-master/config/config.xml"
PASSIVE = 1


def stationary(records, *, camera_replay=False):
    """Validate distinct packets. Image-sampled archives may omit intervening packets."""
    if len(records)<6:
        raise ValueError("至少需要六个独立的连续被动反馈包")
    if any(type(r.get("arrival_ns")) is not int or r["arrival_ns"]<=0 for r in records):
        raise ValueError("反馈缺少内核时间戳")
    stamps = np.array([r["arrival_ns"] for r in records],dtype=np.int64)
    q = np.array([r.get("q") for r in records],float)
    if (q.shape!=(len(records),7) or not np.isfinite(q).all() or
            any(type(r.get("mode")) is not int or r["mode"]!=PASSIVE for r in records)):
        raise ValueError("需要完整的被动模式七轴反馈")
    max_gap = 250_000_000 if camera_replay else 190_000_000
    if not (np.all(np.diff(stamps)>0) and np.max(np.diff(stamps))<max_gap and
            stamps[-1]-stamps[0]>400_000_000):
        raise ValueError("连接未稳定，反馈时间间隔异常")
    if np.max(np.ptp(q,axis=0))>np.deg2rad(.05):
        raise ValueError("初始姿态未静止")
    return q[-1].copy()


def start_flat(path=CONFIG.with_name("savedArmStates.csv")):
    with path.open(encoding="utf-8") as stream:
        entries = [[x.strip() for x in row[1:]] for row in csv.reader(stream)
                   if row and row[0].strip()=="startFlat"]
    if len(entries)!=1:
        raise ValueError("厂商配置中应有唯一的 startFlat")
    values = entries[0]
    if values and not values[-1]:
        values.pop()
    target = np.asarray(values,float)
    if target.shape!=(6,) or not np.isfinite(target).all():
        raise ValueError("startFlat 应包含六个有限的关节角")
    return target


def receive(seconds=1.):
    receiver = Feedback()
    try:
        start = time.monotonic()
        while time.monotonic()-start<seconds:
            receiver.drain()
            time.sleep(.008)
        receiver.drain()
        rows = [dict(arrival_ns=t,q=q,mode=m,posture=p,j7_tau_nm=tau,j7_speed_rad_s=speed)
                for t,q,m,p,tau,speed in receiver.history]
        if (not rows or not 0 <= time.time_ns()-rows[-1]["arrival_ns"] < 150_000_000 or
                any(k!="valid" and c for k,c in receiver.counts.items())):
            raise ValueError("反馈缺失、过期或包含异常状态")
        return rows
    finally:
        receiver.close()


def report(rows):
    if not rows:
        raise ValueError("未收到真实反馈")
    q = np.array([r["q"] for r in rows],float)
    t = np.asarray([r["arrival_ns"] for r in rows],np.int64)
    if (q.shape!=(len(rows),7) or not np.isfinite(q).all() or
            np.any(t<=0) or not np.all(np.diff(t)>0)):
        raise ValueError("无效的关节反馈或时间戳")
    try:
        stationary(rows)
        reason = None
    except ValueError as exc:
        reason = str(exc)
    reference = np.rad2deg(start_flat())
    degrees = np.rad2deg(q)
    return dict(source="127.0.0.1:8071",samples=len(rows),mode=rows[-1]["mode"],
                modes=sorted({r["mode"] for r in rows}),last_deg=degrees[-1].tolist(),
                spread_deg=np.ptp(degrees,axis=0).tolist(),last_ns=int(t[-1]),
                interval_max_ms=float(np.max(np.diff(t))*.000001) if len(rows)>1 else None,
                passive_stable=reason is None,reason=reason,start_flat_deg=reference.tolist(),
                deviation_deg=(degrees[-1,:6]-reference).tolist(),motion_authorized=False,
                j7_tau_nm=rows[-1].get("j7_tau_nm"),j7_speed_rad_s=rows[-1].get("j7_speed_rad_s"),
                sent_packets=0,arm_version=None)


def camera_report(frames):
    """Physical RGB and matching feedback, using only vendor kinematic frames."""
    from .payload import PayloadObserver
    from .tabletop import Tabletop
    table = Tabletop(None,grid_only=True)
    observer = PayloadObserver()
    measured = {key:0 for key in table.tracks}
    accepted,errors,records = [],[],[]
    last = None
    for rgb,row in frames:
        scene = table.update(rgb,row["t"])
        fit = scene["alignment"]
        if fit["accepted"]:
            accepted.append(len(fit["hole_ids"]))
            errors.append(fit["grid_rms_px"])
        items = [o for o in scene["objects"] if o["measured"]]
        for item in items:
            measured[item["id"]] += 1
        paired = row.get("q") is not None
        last = dict(paired=paired,age_ms=row.get("age_ms"),alignment=fit["reason"],
                    payload=observer.update(rgb,scene,table.camera,row),
                    shift_px=fit["shift_px"],objects=items)
        if paired:
            last.update(q_deg=np.rad2deg(row["q"]).tolist(),mode=row["mode"],
                        j7_tau_nm=row.get("j7_tau_nm"), j7_speed_rad_s=row.get("j7_speed_rad_s"))
        records.append(paired)
    if last is None:
        raise ValueError("没有收到 OpenMV 图像")
    return dict(frames=len(records),paired=sum(records),reference_valid=len(accepted),
                hole_count_range=[min(accepted),max(accepted)] if accepted else None,
                median_grid_rms_px=float(np.median(errors)) if errors else None,
                measured=measured,last=last,control_valid=False,calibrated=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Z1 真机七轴检查，仅读取本机状态端口")
    parser.add_argument("--out",type=Path,help="将本次检查保存为新 JSON 文件")
    parser.add_argument("--camera",action="store_true",help="附查已在运行的 OpenMV VGA 图像流")
    args = parser.parse_args(argv)
    try:
        camera = None
        if args.camera:
            from .passive import stream
            with stream(reuse_only=True) as (frames,_):
                camera = camera_report(islice(frames,12))
        result = report(receive())
        if camera is not None:
            result["openmv"] = camera
        if args.out:
            with args.out.open("x",encoding="utf-8") as f:
                json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
                f.write("\n")
    except OSError as exc:
        if exc.errno==errno.EADDRINUSE:
            parser.error("8072 已被使用，请保留原客户端，勿并行控制。")
        parser.error(str(exc))
    except ValueError as exc:
        parser.error(str(exc))
    mode = {1:"PASSIVE",2:"JOINTCTRL",14:"BACKTOSTART"}.get(result["mode"],str(result["mode"]))
    print(f'实机只读  {result["samples"]} 帧  {mode}  已释放 8072  发送 0 包')
    print(" ".join(f"J{i+1} {q:+.3f}°" for i,q in enumerate(result["last_deg"])))
    if result.get("j7_tau_nm") is not None:
        print(f'J7 反馈力矩 {result["j7_tau_nm"]:+.3f} N·m')
    print("J1–J6 实测减 startFlat（度）",np.round(result["deviation_deg"],3))
    if camera is not None:
        print("黄块随动证据",camera["last"]["payload"]["state"])
        print(f'OpenMV  配对 {camera["paired"]}/{camera["frames"]}  '
              f'固定参考有效 {camera["reference_valid"]}  强观测 {camera["measured"]}')
        if not camera["last"]["paired"] or camera["last"]["alignment"]!="optical_table_pnp":
            print("末帧缺少反馈或相机参考，勿使用其定位结果。")
            raise SystemExit(1)
    if not result["passive_stable"]:
        print(result["reason"])
        raise SystemExit(1)
    print(f'被动静止  最大角度波动 {max(result["spread_deg"]):.4f}°  未执行回位')


if __name__=="__main__":
    main()
